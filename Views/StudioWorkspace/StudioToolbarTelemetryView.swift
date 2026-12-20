// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Darwin
import IOKit
import SwiftUI

// MARK: - Live System Telemetry Monitor (CPU + Apple Silicon GPU + App RAM)

@MainActor
@Observable
final class SystemTelemetryMonitor {
    static let shared = SystemTelemetryMonitor()

    /// One sample a second: the sparklines show the last minute.
    private static let historyLength = 60

    private(set) var cpuHistory: [Double] = Array(repeating: 0, count: historyLength)
    private(set) var gpuHistory: [Double] = Array(repeating: 0, count: historyLength)
    private(set) var cpuPercent: Double = 0
    private(set) var gpuPercent: Double = 0
    private(set) var appMemoryMB: Double = 0

    @ObservationIgnored private var timer: Timer?
    @ObservationIgnored private var sampleTask: Task<Void, Never>?
    @ObservationIgnored private var prevCPUTicks: (user: UInt64, sys: UInt64, idle: UInt64, nice: UInt64)?

    private init() {}

    func setMonitoring(_ enabled: Bool) {
        if enabled {
            start()
        } else {
            timer?.invalidate()
            timer = nil
            sampleTask?.cancel()
            sampleTask = nil
        }
    }

    func start() {
        guard timer == nil else { return }
        sampleOnce()
        timer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.sampleOnce()
            }
        }
    }

    private func sampleOnce() {
        // Avoid overlapping polls; run Mach/IOKit syscalls off @MainActor.
        guard sampleTask == nil else { return }
        let prevTicks = prevCPUTicks
        let fallbackCPU = cpuPercent
        let fallbackMem = appMemoryMB
        sampleTask = Task { [weak self] in
            let sample = await Task.detached(priority: .utility) {
                let (cpu, nextTicks) = Self.readHostCPUPercent(prev: prevTicks, fallback: fallbackCPU)
                let gpu = Self.readAppleGPUUtilizationPercent()
                let mem = Self.readProcessResidentMemoryMB(fallback: fallbackMem)
                return (cpu, nextTicks, gpu, mem)
            }.value
            guard let self else { return }
            self.sampleTask = nil
            guard !Task.isCancelled else { return }
            self.prevCPUTicks = sample.1
            self.cpuPercent = sample.0
            self.gpuPercent = sample.2
            self.appMemoryMB = sample.3

            self.cpuHistory.append(sample.0)
            if self.cpuHistory.count > Self.historyLength {
                self.cpuHistory.removeFirst(self.cpuHistory.count - Self.historyLength)
            }
            self.gpuHistory.append(sample.2)
            if self.gpuHistory.count > Self.historyLength {
                self.gpuHistory.removeFirst(self.gpuHistory.count - Self.historyLength)
            }
        }
    }

    /// Reads total system CPU utilization (0..100) via Mach `host_processor_info`.
    private nonisolated static func readHostCPUPercent(
        prev: (user: UInt64, sys: UInt64, idle: UInt64, nice: UInt64)?,
        fallback: Double
    ) -> (Double, (user: UInt64, sys: UInt64, idle: UInt64, nice: UInt64)?) {
        var numCPUs: natural_t = 0
        var cpuInfo: processor_info_array_t?
        var numCPUInfo: mach_msg_type_number_t = 0

        let kr = host_processor_info(
            mach_host_self(),
            PROCESSOR_CPU_LOAD_INFO,
            &numCPUs,
            &cpuInfo,
            &numCPUInfo
        )
        guard kr == KERN_SUCCESS, let info = cpuInfo else { return (fallback, prev) }
        defer {
            let byteCount = vm_size_t(numCPUInfo) * vm_size_t(MemoryLayout<integer_t>.stride)
            vm_deallocate(mach_task_self_, vm_address_t(bitPattern: info), byteCount)
        }

        var user: UInt64 = 0
        var sys: UInt64 = 0
        var idle: UInt64 = 0
        var nice: UInt64 = 0
        let stride = Int(CPU_STATE_MAX)
        for i in 0..<Int(numCPUs) {
            let base = i * stride
            user += UInt64(bitPattern: Int64(info[base + Int(CPU_STATE_USER)]))
            sys  += UInt64(bitPattern: Int64(info[base + Int(CPU_STATE_SYSTEM)]))
            idle += UInt64(bitPattern: Int64(info[base + Int(CPU_STATE_IDLE)]))
            nice += UInt64(bitPattern: Int64(info[base + Int(CPU_STATE_NICE)]))
        }

        let next = (user, sys, idle, nice)
        guard let prev else { return (0, next) }
        let dUser = user &- prev.user
        let dSys  = sys  &- prev.sys
        let dIdle = idle &- prev.idle
        let dNice = nice &- prev.nice
        let total = dUser + dSys + dIdle + dNice
        guard total > 0 else { return (0, next) }
        return (min(100, max(0, Double(dUser + dSys + dNice) * 100.0 / Double(total))), next)
    }

    /// Reads Apple Silicon Metal GPU utilization (0..100) via IOKit `IOAccelerator` `PerformanceStatistics`.
    private nonisolated static func readAppleGPUUtilizationPercent() -> Double {
        var iterator: io_iterator_t = 0
        guard let matching = IOServiceMatching("IOAccelerator") else { return 0 }
        let kr = IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator)
        guard kr == KERN_SUCCESS else { return 0 }
        defer { IOObjectRelease(iterator) }

        var maxUtil: Double = 0
        while true {
            let service = IOIteratorNext(iterator)
            if service == 0 { break }
            defer { IOObjectRelease(service) }

            var propsRef: Unmanaged<CFMutableDictionary>?
            if IORegistryEntryCreateCFProperties(service, &propsRef, kCFAllocatorDefault, 0) == KERN_SUCCESS,
               let dict = propsRef?.takeRetainedValue() as? [String: Any],
               let stats = dict["PerformanceStatistics"] as? [String: Any] {
                if let util = stats["Device Utilization %"] as? NSNumber {
                    maxUtil = max(maxUtil, util.doubleValue)
                } else if let util = stats["Renderer Utilization %"] as? NSNumber {
                    maxUtil = max(maxUtil, util.doubleValue)
                }
            }
        }
        return min(100, max(0, maxUtil))
    }

    /// Reads resident memory footprint of Druse (MB) via Mach `task_vm_info`.
    private nonisolated static func readProcessResidentMemoryMB(fallback: Double) -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return fallback }
        return Double(info.phys_footprint) / (1024.0 * 1024.0)
    }
}

// MARK: - Toolbar Live Telemetry & Customizable Status Strip

/// Compact, customizable toolbar telemetry bar replacing the old Classic/Studio switcher:
/// shows real-time CPU & Metal GPU sparklines, app RAM, and active complex/pose summary.
/// Every module can be toggled in-place via the customize popover (persisted in `@AppStorage`).
struct StudioToolbarTelemetryView: View {
    /// Width the toolbar can give the whole bar. The pills take what they need and the sparklines
    /// grow into the rest.
    let availableWidth: CGFloat

    @Environment(AppViewModel.self) private var viewModel

    @AppStorage("toolbar.showCPU") private var showCPU = true
    @AppStorage("toolbar.showGPU") private var showGPU = true
    @AppStorage("toolbar.showRAM") private var showRAM = true
    @AppStorage("toolbar.showStructure") private var showStructure = true

    @State private var showCustomizePopover = false
    /// Measured width of everything in the bar except the sparklines.
    @State private var widthWithoutSparklines: CGFloat = 0

    private let monitor = SystemTelemetryMonitor.shared

    private static let sparklineWidths: ClosedRange<CGFloat> = 34...120

    private var sparklineCount: Int { (showCPU ? 1 : 0) + (showGPU ? 1 : 0) }

    private var sparklineWidth: CGFloat {
        guard sparklineCount > 0, widthWithoutSparklines > 0 else { return Self.sparklineWidths.lowerBound }
        let share = (availableWidth - widthWithoutSparklines) / CGFloat(sparklineCount)
        return min(max(share, Self.sparklineWidths.lowerBound), Self.sparklineWidths.upperBound)
    }

    var body: some View {
        HStack(spacing: DS.Space.s) {
            if showStructure {
                structurePill
            }

            if showCPU || showGPU || showRAM {
                HStack(spacing: DS.Space.s) {
                    if showCPU {
                        sparklineMetric(
                            label: "CPU",
                            percent: monitor.cpuPercent,
                            samples: monitor.cpuHistory,
                            tint: DS.Color.info
                        )
                    }
                    if showCPU && showGPU {
                        Divider().frame(height: 14)
                    }
                    if showGPU {
                        sparklineMetric(
                            label: "GPU",
                            percent: monitor.gpuPercent,
                            samples: monitor.gpuHistory,
                            tint: DS.Color.success
                        )
                    }
                    if (showCPU || showGPU) && showRAM {
                        Divider().frame(height: 14)
                    }
                    if showRAM {
                        HStack(spacing: 4) {
                            Text("RAM")
                                .font(.system(size: 10, weight: .bold))
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .fixedSize()
                            Text(formatRAM(monitor.appMemoryMB))
                                .font(DS.Font.monoSmall.weight(.semibold))
                                .monospacedDigit()
                                .lineLimit(1)
                                .fixedSize()
                        }
                        .fixedSize()
                    }
                }
                .padding(.horizontal, 14)
                .frame(height: 28)
                .fixedSize()
                .background(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(DS.Color.controlFill)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(DS.Color.hairline, lineWidth: 0.75)
                )
            }

            Button {
                showCustomizePopover.toggle()
            } label: {
                Image(systemName: "slider.horizontal.2.square")
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
                    .frame(width: 24, height: 24)
            }
            .buttonStyle(.plain)
            .help("Customize toolbar telemetry widgets")
            .popover(isPresented: $showCustomizePopover, arrowEdge: .bottom) {
                customizePopover
            }
        }
        .fixedSize()
        .onGeometryChange(for: CGFloat.self, of: \.size.width) { _, width in
            let rest = width - CGFloat(sparklineCount) * sparklineWidth
            if abs(rest - widthWithoutSparklines) > 1 { widthWithoutSparklines = rest }
        }
        .onChange(of: showCPU || showGPU || showRAM, initial: true) { _, visible in
            monitor.setMonitoring(visible)
        }
        .onDisappear { monitor.setMonitoring(false) }
    }

    @ViewBuilder
    private var structurePill: some View {
        let prot = viewModel.molecules.protein
        let lig = viewModel.molecules.ligand
        let bestPose = viewModel.docking.dockingResults.first

        HStack(spacing: DS.Space.s) {
            if let prot {
                HStack(spacing: 4) {
                    Circle().fill(DS.Color.protein).frame(width: 6, height: 6)
                    Text(prot.name)
                        .font(.system(size: 11, weight: .semibold))
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .frame(maxWidth: 120)
                        .help(prot.name)
                }
            }
            if prot != nil && lig != nil {
                Text("·").foregroundStyle(.tertiary)
            }
            if let lig {
                HStack(spacing: 4) {
                    Circle().fill(DS.Color.ligand).frame(width: 6, height: 6)
                    Text(lig.name)
                        .font(.system(size: 11, weight: .medium))
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .frame(maxWidth: 120)
                        .help(lig.name)
                }
            }
            if let bestPose {
                Text("·").foregroundStyle(.tertiary)
                Text(String(format: "%.2f %@", bestPose.energy, viewModel.docking.resultScoringMethod.unitLabel))
                    .font(DS.Font.monoSmall.weight(.semibold))
                    .foregroundStyle(DS.Color.success)
                    .lineLimit(1)
                    .fixedSize()
            }
            if prot == nil && lig == nil {
                HStack(spacing: 5) {
                    Image(systemName: "cpu.fill")
                        .font(.system(size: 10))
                        .foregroundStyle(DS.Color.accent)
                    Text("Apple Silicon")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .fixedSize()
                }
            }
        }
        .padding(.horizontal, 12)
        .frame(height: 28)
        .fixedSize()
        .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(DS.Color.controlFill))
        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(DS.Color.hairline, lineWidth: 0.75))
    }

    private func sparklineMetric(label: String, percent: Double, samples: [Double], tint: Color) -> some View {
        HStack(spacing: 5) {
            Text(label)
                .font(.system(size: 10, weight: .bold))
                .foregroundStyle(tint)
                .lineLimit(1)
                .fixedSize()

            DSSparkline(samples: samples, range: 0...100, tint: tint)
                .frame(width: sparklineWidth, height: 16)

            Text(String(format: "%2.0f%%", percent))
                .font(DS.Font.monoSmall.weight(.semibold))
                .monospacedDigit()
                .lineLimit(1)
                .frame(minWidth: 28, alignment: .trailing)
                .fixedSize()
        }
        .fixedSize()
    }

    private var customizePopover: some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            Text("Toolbar Widgets")
                .font(DS.Font.sectionTitle)
            Text("Choose which live monitors appear in the top toolbar.")
                .font(DS.Font.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            Divider()

            Toggle("Active Complex / Best Pose", isOn: $showStructure)
            Toggle("Real-Time CPU Load Graph", isOn: $showCPU)
            Toggle("Real-Time Metal GPU Load Graph", isOn: $showGPU)
            Toggle("App Memory Footprint (RAM)", isOn: $showRAM)
        }
        .font(DS.Font.secondary)
        .padding(DS.Space.l)
        .frame(width: 250)
    }

    private func formatRAM(_ mb: Double) -> String {
        if mb >= 1024 {
            return String(format: "%.1f GB", mb / 1024.0)
        }
        return String(format: "%.0f MB", mb)
    }
}
