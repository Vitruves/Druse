// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

/// Minimal, non-redundant bottom console strip for Druse Studio:
/// exposes only the DruseScript Terminal and Activity Logs (Ligands, Poses and Sequence
/// live cleanly in their dedicated left-rail modals).
struct StudioBottomDockView: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(ConsoleSession.self) private var session
    @Environment(\.openWindow) private var openWindow

    @Binding var isExpanded: Bool
    @Binding var selectedTab: BottomPanel
    @Binding var dockHeight: Double

    @State private var logState = LogPanelState()
    @State private var dragStartHeight: Double? = nil

    private static let heightRange: ClosedRange<CGFloat> = 110...520

    var body: some View {
        VStack(spacing: 0) {
            Divider()

            if isExpanded {
                Color.clear
                    .frame(height: 5)
                    .contentShape(Rectangle())
                    .pointerStyle(.frameResize(position: .top))
                    .gesture(
                        DragGesture(minimumDistance: 1, coordinateSpace: .global)
                            .onChanged { value in
                                let start = dragStartHeight ?? dockHeight
                                dragStartHeight = start
                                let next = CGFloat(start) - value.translation.height
                                dockHeight = Double(min(max(next, Self.heightRange.lowerBound), Self.heightRange.upperBound))
                            }
                            .onEnded { _ in dragStartHeight = nil }
                    )
            }

            HStack(spacing: DS.Space.xs) {
                ForEach(BottomPanel.allCases, id: \.self) { tab in
                    let isSelected = isExpanded && selectedTab == tab
                    Button {
                        if tab == .terminal && session.isDetached {
                            openWindow(id: ConsoleWindow.id)
                        } else if isExpanded && selectedTab == tab {
                            isExpanded = false
                        } else {
                            selectedTab = tab
                            isExpanded = true
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: tab.systemImage)
                                .font(.system(size: 10.5))
                            Text(tab.title)
                                .font(DS.Font.secondary.weight(isSelected ? .semibold : .medium))
                        }
                        .padding(.horizontal, DS.Space.s)
                        .padding(.vertical, 3)
                        .foregroundStyle(isSelected ? DS.Color.accent : .secondary)
                        .background(
                            RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous)
                                .fill(isSelected ? DS.Color.accentSoft : Color.clear)
                        )
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("studio.bottom.\(tab.rawValue)")
                }

                Spacer()

                Text(viewModel.workspace.statusMessage)
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)

                if isExpanded && selectedTab == .terminal && !session.isDetached {
                    Button {
                        openWindow(id: ConsoleWindow.id)
                    } label: {
                        Image(systemName: "macwindow")
                            .font(.system(size: 10.5))
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .help("Detach Terminal into its own window")
                }

                Button {
                    if selectedTab == .terminal && session.isDetached { selectedTab = .logs }
                    isExpanded.toggle()
                } label: {
                    Image(systemName: isExpanded ? "chevron.down" : "chevron.up")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.plain)
                .help(isExpanded ? "Collapse console" : "Expand console")
            }
            .padding(.horizontal, DS.Space.m)
            .frame(height: 26)

            if isExpanded {
                Divider()
                Group {
                    switch selectedTab {
                    case .terminal:
                        if !session.isDetached { ConsoleView(session: session) }
                    case .logs:
                        LogPanelView(state: logState, threshold: session.logLevel)
                    }
                }
                .frame(height: min(max(CGFloat(dockHeight), Self.heightRange.lowerBound), Self.heightRange.upperBound))
            }
        }
        .onChange(of: session.isDetached) { _, detached in
            if detached && selectedTab == .terminal { isExpanded = false }
        }
        .background(.ultraThinMaterial)
    }
}
