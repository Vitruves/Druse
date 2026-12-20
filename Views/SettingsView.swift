// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

enum AppTheme: String, CaseIterable {
    case auto = "Auto"     // rawValues are persisted in "appTheme"; keep them stable
    case light = "Light"
    case dark = "Dark"

    var title: String {
        switch self {
        case .auto: "Automatic"
        case .light: "Light"
        case .dark: "Dark"
        }
    }

    var colorScheme: ColorScheme? {
        switch self {
        case .auto: nil
        case .light: .light
        case .dark: .dark
        }
    }

    var icon: String {
        switch self {
        case .auto: "circle.lefthalf.filled"
        case .light: "sun.max"
        case .dark: "moon"
        }
    }
}

struct SettingsView: View {
    @AppStorage("appTheme") private var appTheme: String = AppTheme.auto.rawValue
    @AppStorage("toolbar.showCPU") private var toolbarShowCPU: Bool = true
    @AppStorage("toolbar.showGPU") private var toolbarShowGPU: Bool = true
    @AppStorage("toolbar.showRAM") private var toolbarShowRAM: Bool = true
    @AppStorage("toolbar.showStructure") private var toolbarShowStructure: Bool = true
    @AppStorage("ui.confirmBeforeDocking") private var confirmBeforeDocking: Bool = true
    @AppStorage("ui.docking.advancedExpanded") private var dockingAdvancedExpanded: Bool = false
    @Environment(AppViewModel.self) private var viewModel
    @Bindable private var settings = AppSettings.shared

    // Logging settings (local state synced with LogSettings)
    @AppStorage("logFileEnabled") private var logFileEnabled: Bool = true
    @AppStorage("logFileDirectory") private var logFileDirectory: String = LogSettings.defaultLogDirectory
    @AppStorage("logFileRetentionDays") private var logFileRetentionDays: Int = 7

    private var selectedTheme: AppTheme {
        AppTheme(rawValue: appTheme) ?? .auto
    }

    var body: some View {
        TabView {
            Tab("General", systemImage: "gearshape") {
                generalPane
            }
            Tab("Viewport", systemImage: "cube.transparent") {
                viewportPane
            }
            Tab("Docking", systemImage: "arrow.down.right.and.arrow.up.left") {
                dockingPane
            }
            Tab("Logging", systemImage: "doc.text.magnifyingglass") {
                loggingPane
            }
            Tab("Performance", systemImage: "cpu") {
                PerformanceSettingsPane()
            }
            Tab("Terminal & CLI", systemImage: "apple.terminal") {
                TerminalCLISettingsPane()
            }
            Tab("Drusio", systemImage: "sparkles") {
                AssistantSettingsPane()
            }
        }
        .frame(width: Self.paneSize.width, height: Self.paneSize.height)
    }

    /// One size for every tab, so switching tabs never makes the window jump; longer panes scroll.
    static let paneSize = CGSize(width: 620, height: 520)

    // MARK: - General

    private var generalPane: some View {
        Form {
            Section {
                Picker("Appearance", selection: $appTheme) {
                    ForEach(AppTheme.allCases, id: \.rawValue) { theme in
                        Label(theme.title, systemImage: theme.icon)
                            .tag(theme.rawValue)
                    }
                }
                .pickerStyle(.segmented)
            } footer: {
                Text(themeDescription)
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }

            Section {
                Toggle("Active Complex / Best Pose Pill", isOn: $toolbarShowStructure)
                Toggle("Real-Time CPU Load Graph", isOn: $toolbarShowCPU)
                Toggle("Real-Time Metal GPU Load Graph", isOn: $toolbarShowGPU)
                Toggle("App Memory Footprint (RAM)", isOn: $toolbarShowRAM)
            } header: {
                Text("Toolbar Widgets")
            } footer: {
                Text("Customize the live hardware telemetry graphs and status pills displayed in the top toolbar.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }

            Section {
                FolderSettingRow(title: "PDB download cache", path: $settings.pdbCacheDirectory,
                                 defaultPath: AppSettings.defaultPDBCacheDirectory)
                FolderSettingRow(title: "Project folder", path: $settings.defaultProjectDirectory,
                                 defaultPath: AppSettings.defaultProjectDirectoryPath)
            } header: {
                Text("Folders")
            } footer: {
                Text("Downloaded PDB entries are kept for 7 days. Save Project starts in the project folder.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .settingsPane()
    }

    // MARK: - Viewport

    private var viewportPane: some View {
        Form {
            Section {
                LabeledContent("Gradient intensity") {
                    Slider(value: Binding(
                        get: { viewModel.workspace.backgroundOpacity },
                        set: {
                            viewModel.workspace.backgroundOpacity = $0
                            viewModel.renderer?.backgroundOpacity = $0
                        }
                    ), in: 0...1)
                }
                LabeledContent("Surface opacity") {
                    Slider(value: Binding(
                        get: { viewModel.workspace.surfaceOpacity },
                        set: {
                            viewModel.workspace.surfaceOpacity = $0
                            viewModel.renderer?.surfaceOpacity = $0
                        }
                    ), in: 0.1...1)
                }
            } header: {
                Text("Background & Surface")
            } footer: {
                Text("Set the gradient to 0 for a plain white (light) or black (dark) backdrop, useful for figures.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }

            Section("Grid Box") {
                LabeledContent("Line thickness") {
                    HStack(spacing: DS.Space.m) {
                        Slider(value: Binding(
                            get: { viewModel.workspace.gridLineWidth },
                            set: {
                                viewModel.workspace.gridLineWidth = $0
                                viewModel.renderer?.gridLineWidth = $0
                            }
                        ), in: 1...8, step: 0.5)
                        Text(String(format: "%.1f", viewModel.workspace.gridLineWidth))
                            .font(DS.Font.monoSmall)
                            .monospacedDigit()
                            .frame(width: 30, alignment: .trailing)
                    }
                }

                ColorPicker("Color", selection: Binding(
                    get: {
                        let c = viewModel.workspace.gridColor
                        return Color(.sRGB, red: Double(c.x), green: Double(c.y), blue: Double(c.z), opacity: Double(c.w))
                    },
                    set: { newColor in
                        if let components = NSColor(newColor).usingColorSpace(.deviceRGB) {
                            viewModel.workspace.gridColor = SIMD4<Float>(
                                Float(components.redComponent),
                                Float(components.greenComponent),
                                Float(components.blueComponent),
                                Float(components.alphaComponent)
                            )
                        }
                    }
                ), supportsOpacity: true)
            }
        }
        .settingsPane()
    }

    // MARK: - Docking

    private var dockingPane: some View {
        Form {
            Section {
                Toggle("Confirm before docking", isOn: $confirmBeforeDocking)
            } header: {
                Text("Running")
            } footer: {
                Text("Shows a review sheet with the protein, ligands, site and method before each run. Turn off to start docking straight from Run.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }

            Section {
                Toggle("Show advanced settings", isOn: $dockingAdvancedExpanded)
            } header: {
                Text("Docking Step")
            } footer: {
                Text("Opens the Docking step with its Advanced section expanded. Expanding or collapsing it in the step changes this setting too.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .settingsPane()
    }

    // MARK: - Logging

    private var loggingPane: some View {
        Form {
            Section {
                Toggle("Write logs to file", isOn: $logFileEnabled)
                    .onChange(of: logFileEnabled) { _, enabled in
                        LogSettings.isFileLoggingEnabled = enabled
                        if enabled {
                            ActivityLog.shared.startFileLogging()
                        } else {
                            ActivityLog.shared.stopFileLogging()
                        }
                    }
            } header: {
                Text("File Logging")
            } footer: {
                Text("Each session creates a timestamped log file with all console output.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }

            Section("Log Directory") {
                HStack {
                    TextField("Path", text: $logFileDirectory)
                        .textFieldStyle(.roundedBorder)
                        .font(DS.Font.mono)
                        .labelsHidden()
                        .onChange(of: logFileDirectory) { _, newPath in
                            LogSettings.logDirectory = newPath
                        }
                    Button("Choose…") { chooseLogDirectory() }
                }

                HStack(spacing: DS.Space.l) {
                    Button("Reset to Default") {
                        logFileDirectory = LogSettings.defaultLogDirectory
                        LogSettings.logDirectory = LogSettings.defaultLogDirectory
                    }
                    Button("Open in Finder") {
                        ActivityLog.shared.revealLogDirectoryInFinder()
                    }
                }
                .controlSize(.small)

                if let url = ActivityLog.shared.currentLogFileURL {
                    LabeledContent {
                        Button("Reveal") { ActivityLog.shared.revealLogInFinder() }
                            .controlSize(.small)
                    } label: {
                        Label {
                            Text("Current: \(url.lastPathComponent)")
                                .font(DS.Font.monoSmall)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        } icon: {
                            Image(systemName: "doc.text")
                                .foregroundStyle(DS.Color.success)
                        }
                    }
                }
            }

            Section {
                NumberStepperRow(title: "Keep logs for", value: $logFileRetentionDays, range: 1...90,
                                 unit: logFileRetentionDays == 1 ? "day" : "days")
                    .onChange(of: logFileRetentionDays) { _, days in
                        LogSettings.retentionDays = days
                    }

                LabeledContent {
                    Button("Prune Old Logs Now") {
                        Task.detached(priority: .utility) {
                            LogSettings.pruneOldLogs()
                        }
                        viewModel.log.info("Pruned log files older than \(logFileRetentionDays) day(s)", category: .system)
                    }
                    .controlSize(.small)
                } label: {
                    logDirectoryStats
                }
            } header: {
                Text("Retention")
            } footer: {
                Text("Log files older than this are deleted automatically on launch.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .settingsPane()
    }

    // MARK: - Helpers

    private var themeDescription: String {
        switch selectedTheme {
        case .auto: "Follows your macOS system appearance."
        case .light: "Always use the light appearance."
        case .dark: "Always use the dark appearance."
        }
    }

    @ViewBuilder
    private var logDirectoryStats: some View {
        let dir = URL(fileURLWithPath: LogSettings.logDirectory, isDirectory: true)
        let files = (try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.fileSizeKey],
            options: .skipsHiddenFiles
        ))?.filter { $0.pathExtension == "log" } ?? []

        let totalSize = files.compactMap {
            try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize
        }.reduce(0, +)

        HStack(spacing: DS.Space.xs) {
            Text("\(files.count) log file\(files.count == 1 ? "" : "s")")
                .foregroundStyle(.secondary)
            Text("(\(ByteSize.string(totalSize)))")
                .foregroundStyle(.tertiary)
        }
        .font(DS.Font.secondary)
        .monospacedDigit()
    }

    private func chooseLogDirectory() {
        let panel = NSOpenPanel()
        panel.title = "Choose Log Directory"
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.directoryURL = URL(fileURLWithPath: logFileDirectory)
        if panel.runModal() == .OK, let url = panel.url {
            logFileDirectory = url.path
            LogSettings.logDirectory = url.path
            // Restart file logging with new path
            ActivityLog.shared.startFileLogging()
        }
    }
}

// MARK: - Folders

/// A folder path with Choose… and Reset buttons (General ▸ Folders).
private struct FolderSettingRow: View {
    let title: String
    @Binding var path: String
    let defaultPath: String

    var body: some View {
        LabeledContent(title) {
            HStack {
                Text((path as NSString).abbreviatingWithTildeInPath)
                    .font(DS.Font.monoSmall)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Button("Choose…") { choose() }
                Button("Reset") { path = defaultPath }
                    .disabled(path == defaultPath)
            }
            .controlSize(.small)
        }
    }

    private func choose() {
        let panel = NSOpenPanel()
        panel.title = title
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.directoryURL = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        if panel.runModal() == .OK, let url = panel.url {
            path = url.path
        }
    }
}

// MARK: - Performance

/// CPU core budget (applied to the C++ core and parallel Swift work) and read-only machine info.
private struct PerformanceSettingsPane: View {
    @Bindable private var settings = AppSettings.shared
    private let machine = MachineInfo.current

    var body: some View {
        Form {
            Section {
                LabeledContent("CPU cores") {
                    HStack(spacing: DS.Space.m) {
                        Slider(value: Binding(
                            get: { Double(settings.maxCPUCores) },
                            set: { settings.maxCPUCores = AppSettings.clampCores(Int($0.rounded())) }
                        ), in: 1...Double(max(AppSettings.availableCores, 2)), step: 1)
                        Stepper(value: $settings.maxCPUCores, in: 1...AppSettings.availableCores) {
                            Text("\(settings.maxCPUCores) of \(AppSettings.availableCores)")
                                .font(DS.Font.monoSmall)
                                .monospacedDigit()
                        }
                    }
                }
                LabeledContent("In effect") {
                    Text("\(settings.appliedThreadLimit) threads")
                        .font(DS.Font.monoSmall)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
                LabeledContent("Default") {
                    if settings.maxCPUCores == AppSettings.defaultCPUCores {
                        Label("\(AppSettings.defaultCPUCores) cores (in use)", systemImage: "checkmark")
                            .font(DS.Font.secondary)
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    } else {
                        Button("Use \(AppSettings.defaultCPUCores) Cores") {
                            settings.maxCPUCores = AppSettings.defaultCPUCores
                        }
                        .controlSize(.small)
                    }
                }
            } header: {
                Text("CPU")
            } footer: {
                Text("Caps RDKit/TBB ligand preparation, GFN2-xTB, OpenMM and parallel batch work. The default keeps one performance core free for the interface. Terminal runs can override it with 'druse --cores N'.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }

            Section("This Mac") {
                LabeledContent("Processor", value: machine.cpuSummary)
                LabeledContent("GPU", value: machine.gpuSummary)
                LabeledContent("Memory", value: machine.memorySummary)
            }
        }
        .settingsPane()
    }
}

// MARK: - Terminal & CLI (Console + Command Line + Shell Completions)

/// Combined Terminal & CLI pane: in-app console preferences, `druse` CLI installation,
/// shell PATH diagnostics, and per-shell tab completions in one grouped Form.
private struct TerminalCLISettingsPane: View {
    @Environment(AppViewModel.self) private var viewModel
    @Bindable private var settings = AppSettings.shared
    private let installer = CommandLineInstaller.current
    private let shell = CommandLineInstaller.loginShell

    @State private var userStatus: CommandLineInstaller.ToolStatus = .notInstalled
    @State private var systemStatus: CommandLineInstaller.ToolStatus = .notInstalled
    /// nil until the login shell has reported its PATH.
    @State private var shellPath: [String]?
    @State private var cliMessage: (text: String, isError: Bool)?

    @State private var scripts: [CompletionShell: String] = [:]
    @State private var completionStatuses: [CompletionShell: CommandLineInstaller.CompletionStatus] = [:]
    @State private var completionError: String?

    var body: some View {
        Form {
            Section {
                NumberStepperRow(title: "History length", value: $settings.consoleHistoryLength,
                                 range: AppSettings.historyLengthRange, step: 50, unit: "commands")
                Toggle("Suggest completions while typing", isOn: $settings.consoleAutosuggestions)
                Picker("Headless log level", selection: $settings.headlessLogLevel) {
                    ForEach(LogVerbosity.allCases, id: \.self) { level in
                        Text(level.rawValue).tag(level)
                    }
                }
            } header: {
                Text("In-App Console & Headless Runs")
            } footer: {
                Text("Tab completes commands, subcommands and options; ↑ and ↓ walk history, ⌃R searches it. Headless log level sets stderr verbosity for 'druse' runs (override with --log-level).")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }

            Section {
                locationRow(.user, title: "For me", subtitle: "~/.local/bin — no password needed", status: userStatus)
                locationRow(.system, title: "For all users", subtitle: "/usr/local/bin — asks for an administrator password", status: systemStatus)
                if let cliMessage {
                    Text(cliMessage.text)
                        .font(DS.Font.caption)
                        .foregroundStyle(cliMessage.isError ? DS.Color.danger : DS.Color.success)
                        .textSelection(.enabled)
                }
            } header: {
                Text("Command Line Tool (druse)")
            } footer: {
                Text("Runs DruseScript from a terminal without opening a window: 'druse script.druse', 'druse dock scoring=vina', or 'druse' alone for an interactive prompt.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }

            if let shell {
                Section("Shell PATH") {
                    pathStatus(shell)
                }
            }

            Section {
                ForEach(CompletionShell.allCases, id: \.self) { completionShell in
                    shellRow(completionShell)
                }
                if let completionError {
                    Text(completionError)
                        .font(DS.Font.caption)
                        .foregroundStyle(DS.Color.danger)
                }
            } header: {
                Text("Shell Tab Completions")
            } footer: {
                Text("Completes commands, subcommands, options, values, cached PDBs, saved ligands and files — dynamically updated whenever Druse adds new commands.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .settingsPane()
        .task {
            refreshCompletions()
            await refreshCLI()
        }
    }

    @ViewBuilder
    private func locationRow(_ location: CommandLineInstaller.Location, title: String, subtitle: String,
                             status: CommandLineInstaller.ToolStatus) -> some View {
        LabeledContent {
            HStack {
                switch status {
                case .notInstalled:
                    Button("Install") { performCLI { try installCLI(location) } }
                case .installed:
                    Button("Uninstall") { performCLI { try installer.uninstall(from: location) } }
                case .stale:
                    Button("Update") { performCLI { try installCLI(location) } }
                    Button("Uninstall") { performCLI { try installer.uninstall(from: location) } }
                case .foreign:
                    EmptyView()
                }
            }
            .controlSize(.small)
        } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                Text(subtitle).font(DS.Font.caption).foregroundStyle(.secondary)
                cliStatusLabel(status, path: installer.toolURL(for: location).path)
            }
        }
    }

    private func cliStatusLabel(_ status: CommandLineInstaller.ToolStatus, path: String) -> some View {
        let (text, color): (String, Color) = switch status {
        case .notInstalled: ("Not installed", .secondary)
        case .installed: ("Installed: \(path)", DS.Color.success)
        case .stale(let appPath): ("Points to another Druse.app (\(appPath))", DS.Color.warning)
        case .foreign: ("\(path) exists but was not installed by Druse", DS.Color.warning)
        }
        return Text(text).font(DS.Font.caption).foregroundStyle(color).lineLimit(2)
    }

    @ViewBuilder
    private func pathStatus(_ shell: CompletionShell) -> some View {
        let directory = installer.directory(for: .user)
        if let shellPath {
            if shellPath.contains(directory.path) {
                Label("\(installer.displayPath(directory)) is in your \(shell.displayName) PATH", systemImage: "checkmark.circle")
                    .foregroundStyle(DS.Color.success)
            } else {
                let setup = installer.pathSetup(for: shell, directory: directory)
                VStack(alignment: .leading, spacing: DS.Space.s) {
                    Label("\(installer.displayPath(directory)) is not in your \(shell.displayName) PATH. Add this line (\(setup.file)):",
                          systemImage: "exclamationmark.triangle")
                        .foregroundStyle(DS.Color.warning)
                    CopyableCommand(text: setup.line)
                }
            }
        } else {
            Label("Checking your \(shell.displayName) PATH…", systemImage: "hourglass")
                .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder
    private func shellRow(_ shell: CompletionShell) -> some View {
        let status = completionStatuses[shell] ?? .notInstalled
        VStack(alignment: .leading, spacing: DS.Space.s) {
            LabeledContent {
                HStack {
                    switch status {
                    case .notInstalled:
                        Button("Install") { performCompletion { try installCompletion(shell) } }
                    case .current:
                        Button("Uninstall") { performCompletion { try installer.uninstallCompletions(for: shell) } }
                    case .outdated:
                        Button("Update") { performCompletion { try installCompletion(shell) } }
                        Button("Uninstall") { performCompletion { try installer.uninstallCompletions(for: shell) } }
                    case .foreign:
                        EmptyView()
                    }
                }
                .controlSize(.small)
            } label: {
                VStack(alignment: .leading, spacing: 2) {
                    Text(shell.displayName + (shell == CommandLineInstaller.loginShell ? " (your shell)" : ""))
                    Text(installer.displayPath(installer.completionURL(for: shell)))
                        .font(DS.Font.monoSmall)
                        .foregroundStyle(.secondary)
                    Text(completionStatusText(status))
                        .font(DS.Font.caption)
                        .foregroundStyle(status == .current ? DS.Color.success : status == .outdated ? DS.Color.warning : .secondary)
                }
            }
            if status == .current || status == .outdated, let hint = installer.completionSetupHint(for: shell) {
                Text(hint)
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
        }
    }

    private func completionStatusText(_ status: CommandLineInstaller.CompletionStatus) -> String {
        switch status {
        case .notInstalled: "Not installed"
        case .current: "Installed"
        case .outdated: "Installed, from an older Druse: update it"
        case .foreign: "Another file is there (not generated by Druse); left alone"
        }
    }

    private func installCLI(_ location: CommandLineInstaller.Location) throws {
        switch location {
        case .user: try installer.installForUser()
        case .system: try installer.installForAllUsers()
        }
    }

    private func performCLI(_ action: () throws -> Void) {
        do {
            try action()
            cliMessage = ("Done.", false)
        } catch {
            cliMessage = (error.localizedDescription, true)
        }
        Task { await refreshCLI() }
    }

    private func refreshCLI() async {
        userStatus = installer.status(at: .user)
        systemStatus = installer.status(at: .system)
        if let shell {
            shellPath = await CommandLineInstaller.shellPATH(for: shell)
        }
    }

    private func installCompletion(_ shell: CompletionShell) throws {
        try installer.installCompletions(for: shell, script: scripts[shell] ?? "")
    }

    private func performCompletion(_ action: () throws -> Void) {
        do {
            try action()
            completionError = nil
        } catch {
            completionError = error.localizedDescription
        }
        refreshCompletions()
    }

    private func refreshCompletions() {
        if scripts.isEmpty {
            let completions = ShellCompletions(viewModel: viewModel)
            scripts = Dictionary(uniqueKeysWithValues: CompletionShell.allCases.map { ($0, completions.script(for: $0)) })
        }
        completionStatuses = Dictionary(uniqueKeysWithValues: CompletionShell.allCases.map {
            ($0, installer.completionStatus(for: $0, script: scripts[$0] ?? ""))
        })
    }
}

/// A shell line in monospace with a Copy button.
private struct CopyableCommand: View {
    let text: String

    var body: some View {
        HStack {
            Text(text)
                .font(DS.Font.monoSmall)
                .textSelection(.enabled)
                .lineLimit(2)
            Spacer()
            Button("Copy") {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(text, forType: .string)
            }
            .controlSize(.small)
        }
    }
}

/// A labelled number: the label on the left, then an editable field, a stepper and the unit,
/// so the value scans in its own column instead of being buried in the label.
private struct NumberStepperRow: View {
    let title: String
    @Binding var value: Int
    let range: ClosedRange<Int>
    var step = 1
    let unit: String

    var body: some View {
        LabeledContent(title) {
            HStack(spacing: DS.Space.s) {
                TextField(title, value: Binding(
                    get: { value },
                    set: { value = min(max($0, range.lowerBound), range.upperBound) }
                ), format: .number.grouping(.never))
                    .labelsHidden()
                    .multilineTextAlignment(.trailing)
                    .monospacedDigit()
                    .frame(width: DS.Size.numberField)
                Stepper(title, value: $value, in: range, step: step)
                    .labelsHidden()
                Text(unit)
                    .foregroundStyle(.secondary)
                    .frame(minWidth: 64, alignment: .leading)
            }
        }
    }
}

private extension View {
    /// Grouped form filling the fixed-size Settings window (it scrolls when a pane is taller).
    func settingsPane() -> some View {
        formStyle(.grouped)
    }
}

// MARK: - AI Assistant (MLX)

/// Settings pane for Drusio: choose between the local Apple Silicon MLX response model or an
/// OpenAI-compatible external API provider (such as OpenRouter), plus local help-sheet indexing
/// and cache controls.
private struct AssistantSettingsPane: View {
    @Environment(AssistantSession.self) private var assistant
    @State private var cacheBytes: Int64 = 0
    @State private var cacheMessage: String?
    @State private var showAPIKey = false
    @State private var isTestingConnection = false
    @State private var connectionTestMessage: (text: String, isError: Bool)?

    var body: some View {
        @Bindable var assistantBindable = assistant

        Form {
            Section {
                Picker("Response engine", selection: $assistantBindable.responseBackend) {
                    ForEach(AssistantResponseBackend.allCases) { backend in
                        Text(backend.displayName).tag(backend)
                    }
                }
                .pickerStyle(.segmented)

                if assistant.responseBackend == .localMLX {
                    let hw = AssistantHardwareProfile.current
                    let rec = AssistantModelPreset.recommended(for: hw)

                    Picker("Profile", selection: $assistantBindable.selectedPreset) {
                        ForEach(AssistantModelPreset.allCases) { preset in
                            let suffix = preset == rec ? " · Recommended" : ""
                            Text("\(preset.displayName) · \(preset.sizeLabel)\(suffix)")
                                .tag(preset)
                        }
                    }

                    Text(assistant.selectedPreset.summary)
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)

                    LabeledContent("This Mac") {
                        Text("\(hw.summaryLabel) → \(rec.displayName)")
                            .font(DS.Font.caption)
                            .foregroundStyle(.secondary)
                    }

                    LabeledContent("Package status") {
                        let cached = AssistantModelStorage.isCachedLocally(assistant.selectedPreset.rawValue)
                        Label(
                            cached ? "Installed locally" : "Downloads as package",
                            systemImage: cached ? "checkmark.circle.fill" : "arrow.down.circle"
                        )
                        .font(DS.Font.secondary)
                        .foregroundStyle(cached ? DS.Color.success : .secondary)
                    }

                    LabeledContent("Want stronger answers for free?") {
                        Button("Set Up Free OpenRouter…") {
                            assistant.apiProvider = .openRouter
                            assistant.useOpenRouterFreeFallback = true
                            assistant.responseBackend = .externalAPI
                        }
                        .controlSize(.small)
                    }
                } else {
                    Picker("Provider", selection: $assistantBindable.apiProvider) {
                        ForEach(AssistantAPIProvider.allCases) { provider in
                            Text(provider.displayName).tag(provider)
                        }
                    }
                    .onChange(of: assistant.apiProvider) { _, _ in
                        connectionTestMessage = nil
                    }

                    Text(assistant.apiProvider.summary)
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)

                    if assistant.apiProvider == .openRouter {
                        VStack(alignment: .leading, spacing: DS.Space.xs) {
                            Label("Boost Drusio for Free (No Credit Card Required)", systemImage: "sparkles")
                                .font(DS.Font.secondary.weight(.semibold))
                                .foregroundStyle(DS.Color.accent)
                            Text("Using a free OpenRouter API key unlocks much stronger cloud models at $0/token and sends full .md help sheets instead of short excerpts — dramatically improving Drusio's accuracy and multi-step DruseScript generation.")
                                .font(DS.Font.caption)
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                            Text("1. Create a free account at openrouter.ai (no credit card needed)\n2. Open openrouter.ai/keys and click Create Key\n3. Paste your sk-or-v1-… key below")
                                .font(DS.Font.caption)
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                            HStack(spacing: DS.Space.m) {
                                Link(destination: OpenRouterFreeCatalog.signupURL) {
                                    Label("Sign Up Free (No Card)", systemImage: "arrow.up.right.square")
                                        .font(DS.Font.caption.weight(.medium))
                                }
                                Link(destination: OpenRouterFreeCatalog.keysPortalURL) {
                                    Label("Get OpenRouter API Key", systemImage: "key")
                                        .font(DS.Font.caption.weight(.medium))
                                }
                            }
                            .padding(.top, 2)
                        }
                        .padding(.vertical, DS.Space.xs)
                    }

                    if assistant.apiProvider == .custom {
                        LabeledContent("Endpoint URL") {
                            TextField(
                                "https://openrouter.ai/api/v1/chat/completions",
                                text: $assistantBindable.apiCustomBaseURL
                            )
                            .textFieldStyle(.roundedBorder)
                            .font(DS.Font.monoSmall)
                            .labelsHidden()
                            .onChange(of: assistant.apiCustomBaseURL) { _, _ in
                                connectionTestMessage = nil
                            }
                        }
                    } else {
                        LabeledContent("Endpoint") {
                            Text(assistant.apiProvider.defaultEndpoint)
                                .font(DS.Font.monoSmall)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .textSelection(.enabled)
                        }
                    }

                    LabeledContent("API key") {
                        HStack(spacing: DS.Space.xs) {
                            Group {
                                if showAPIKey {
                                    TextField(assistant.apiProvider.keyPlaceholder, text: $assistantBindable.apiKey)
                                } else {
                                    SecureField(assistant.apiProvider.keyPlaceholder, text: $assistantBindable.apiKey)
                                }
                            }
                            .textFieldStyle(.roundedBorder)
                            .font(DS.Font.monoSmall)
                            .labelsHidden()
                            .onChange(of: assistant.apiKey) { _, _ in
                                connectionTestMessage = nil
                            }

                            Button {
                                showAPIKey.toggle()
                            } label: {
                                Image(systemName: showAPIKey ? "eye.slash" : "eye")
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.borderless)
                            .help(showAPIKey ? "Hide API key" : "Show API key")

                            if !assistant.apiKey.isEmpty {
                                Button {
                                    assistant.apiKey = ""
                                    connectionTestMessage = nil
                                } label: {
                                    Image(systemName: "xmark.circle.fill")
                                        .foregroundStyle(.secondary)
                                }
                                .buttonStyle(.borderless)
                                .help("Clear API key")
                            }
                        }
                    }

                    if assistant.apiProvider == .openRouter {
                        Toggle("Use free models automatically (with fallback)", isOn: $assistantBindable.useOpenRouterFreeFallback)
                            .onChange(of: assistant.useOpenRouterFreeFallback) { _, _ in
                                connectionTestMessage = nil
                            }
                    }

                    if assistant.isUsingOpenRouterFreeFallback {
                        LabeledContent("Fallback chain") {
                            VStack(alignment: .trailing, spacing: 2) {
                                Text(OpenRouterFreeCatalog.fallbackModels.joined(separator: " → "))
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                                    .multilineTextAlignment(.trailing)
                                Text("Verified $0 on launch · auto-falls back to local MLX if offline or down")
                                    .font(DS.Font.caption)
                                    .foregroundStyle(.tertiary)
                            }
                        }
                    } else {
                        LabeledContent("Model name") {
                            TextField(assistant.apiProvider.modelPlaceholder, text: $assistantBindable.apiModelName)
                                .textFieldStyle(.roundedBorder)
                                .font(DS.Font.monoSmall)
                                .labelsHidden()
                                .onChange(of: assistant.apiModelName) { _, _ in
                                    connectionTestMessage = nil
                                }
                        }
                    }

                    LabeledContent("Connection") {
                        HStack(spacing: DS.Space.s) {
                            if isTestingConnection || assistant.isProbingFreeModels {
                                ProgressView()
                                    .controlSize(.small)
                                Text(assistant.isUsingOpenRouterFreeFallback ? "Probing free models…" : "Testing…")
                                    .font(DS.Font.secondary)
                                    .foregroundStyle(.secondary)
                            } else if let validationError = assistant.externalAPIConfig.validationError {
                                Label(validationError, systemImage: "exclamationmark.triangle.fill")
                                    .font(DS.Font.caption)
                                    .foregroundStyle(DS.Color.warning)
                                    .lineLimit(2)
                            } else if let result = connectionTestMessage {
                                Label(result.text, systemImage: result.isError ? "xmark.circle.fill" : "checkmark.circle.fill")
                                    .font(DS.Font.caption)
                                    .foregroundStyle(result.isError ? DS.Color.danger : DS.Color.success)
                                    .lineLimit(2)
                            } else if assistant.isUsingOpenRouterFreeFallback, let probe = assistant.openRouterFreeProbe {
                                Label(
                                    probe.statusSummary,
                                    systemImage: probe.hasHealthyFreeModel ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                                )
                                .font(DS.Font.caption)
                                .foregroundStyle(probe.hasHealthyFreeModel ? DS.Color.success : DS.Color.warning)
                                .lineLimit(2)
                            } else {
                                Label("Configured", systemImage: "checkmark.circle")
                                    .font(DS.Font.secondary)
                                    .foregroundStyle(DS.Color.success)
                            }

                            Button(assistant.isUsingOpenRouterFreeFallback ? "Verify Free Models" : "Test") {
                                runConnectionTest()
                            }
                            .controlSize(.small)
                            .disabled(isTestingConnection || assistant.isProbingFreeModels || !assistant.externalAPIConfig.isConfigured)
                        }
                    }
                }
            } header: {
                Text("Drusio Intelligence")
            } footer: {
                if assistant.responseBackend == .localMLX {
                    Text("Drusio automatically picks Compact on lower-memory Macs and Standard on Pro, Max, and Ultra Macs (≥ 24 GB RAM). You can also switch to External API with a free OpenRouter key (no credit card required) for much stronger responses.")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                } else {
                    Text("External and OpenRouter :free models receive complete .md help sheets instead of short excerpts, while Druse's local help index and DruseScript validator stay active. Your API key is stored locally on this Mac with private 0600 permissions.")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                }
            }

            Section {
                LabeledContent("Help index package") {
                    let cached = AssistantModelStorage.isCachedLocally(AssistantModelPreset.routerModelID)
                    Text("\(AssistantModelPreset.routerSizeLabel) · \(cached ? "Installed locally" : "Downloads as package")")
                        .font(DS.Font.secondary)
                        .foregroundStyle(cached ? DS.Color.success : .secondary)
                }
            } header: {
                Text("Documentation Index")
            } footer: {
                Text("A lightweight local search index scans Druse's 25 built-in help sheets (CLI, parameters, Drusio setup, option guides, troubleshooting, and interpretation). Local MLX models receive focused excerpts; external and free API models receive the full matched .md sheets.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }

            Section {
                Toggle("Download Drusio packages on first launch", isOn: $assistantBindable.autoDownloadPackagesOnLaunch)
                Toggle("Preload models into memory when opening Drusio", isOn: $assistantBindable.autoPreloadOnOpen)
                Toggle("Share current workspace state (protein, ligand, pocket, poses)", isOn: $assistantBindable.includeWorkspaceContext)

                if assistant.isDownloadingPackages {
                    LabeledContent("Package download") {
                        HStack(spacing: DS.Space.s) {
                            ProgressView(value: assistant.packageDownloadProgress)
                                .frame(width: 110)
                            Text("\(Int((assistant.packageDownloadProgress * 100).rounded()))%")
                                .font(DS.Font.monoSmall)
                                .monospacedDigit()
                            Button("Pause") { assistant.cancelPackageDownload() }
                                .controlSize(.small)
                        }
                    }
                } else if !assistant.hasAllPackagesCached {
                    LabeledContent("Packages") {
                        Button(assistant.isUsingExternalAPI ? "Download Help Index" : "Download Packages Now") {
                            assistant.downloadPackagesNow()
                        }
                        .controlSize(.small)
                    }
                }

                LabeledContent("Engine") {
                    HStack(spacing: DS.Space.s) {
                        Text(assistant.activeEngineStatusText)
                            .font(DS.Font.secondary)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        if assistant.engineState.isReady || assistant.engineState.isLoading {
                            Button("Unload") { assistant.unloadModels() }
                                .controlSize(.small)
                        } else {
                            Button("Load Now") { assistant.preload(force: true) }
                                .controlSize(.small)
                        }
                    }
                }
            } header: {
                Text("Behavior & Packages")
            }

            Section {
                LabeledContent("App cache") {
                    HStack(spacing: DS.Space.s) {
                        Text(ByteSize.string(Int(cacheBytes)))
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.secondary)
                        Button("Clear Cache") {
                            assistant.unloadModels()
                            do {
                                try AssistantModelStorage.clearAppCache()
                                cacheBytes = AssistantModelStorage.appCacheByteSize()
                                cacheMessage = "Cleared Drusio package cache."
                            } catch {
                                cacheMessage = error.localizedDescription
                            }
                        }
                        .controlSize(.small)
                        .disabled(cacheBytes == 0)
                    }
                }
                if let cacheMessage {
                    Text(cacheMessage)
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                }
            } header: {
                Text("Storage")
            } footer: {
                Text("Downloaded Drusio packages are stored locally for offline use.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .settingsPane()
        .onAppear {
            cacheBytes = AssistantModelStorage.appCacheByteSize()
        }
    }

    private func runConnectionTest() {
        isTestingConnection = true
        connectionTestMessage = nil
        Task {
            defer { isTestingConnection = false }
            do {
                let result = try await assistant.testExternalAPIConnection()
                let short = AssistantExternalAPIConfig.shortBadge(for: result.model)
                if result.latencySeconds > 0 {
                    let ms = Int((result.latencySeconds * 1000).rounded())
                    connectionTestMessage = ("Connected · \(short) (\(ms) ms)", false)
                } else {
                    connectionTestMessage = ("Free model ready · \(short)", false)
                }
            } catch {
                connectionTestMessage = (error.localizedDescription, true)
            }
        }
    }
}
