// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

extension LogLevel {
    /// Design-system tone for log icons (readable in Light and Dark).
    var dsColor: Color {
        switch self {
        case .info:    .secondary
        case .success: DS.Color.success
        case .warning: DS.Color.warning
        case .error:   DS.Color.danger
        case .debug:   DS.Color.pocket
        }
    }
}

/// The two surfaces of the bottom panel: the DruseScript terminal and the `ActivityLog` entries.
enum BottomPanel: String, CaseIterable, Sendable {
    case terminal
    case logs

    /// `@AppStorage` key of the surface last shown (the panel's visibility is `ui.consoleOpen`).
    static let storageKey = "ui.bottomPanel"

    var title: String {
        switch self {
        case .terminal:  "Terminal"
        case .logs:      "Logs"
        }
    }

    var systemImage: String {
        switch self {
        case .terminal:  "terminal"
        case .logs:      "list.bullet.rectangle"
        }
    }

    /// Menu shortcut, as shown in help tags (View ▸ Show Terminal / Logs).
    var shortcut: String {
        switch self {
        case .terminal:  "⌃`"
        case .logs:      "⇧⌘Y"
        }
    }
}

/// Writes plain text to the system pasteboard.
func copyToPasteboard(_ text: String) {
    let pasteboard = NSPasteboard.general
    pasteboard.clearContents()
    pasteboard.writeObjects([text as NSString])
}

