// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import SwiftUI

/// Native AppKit non-blocking, draggable, resizable floating tool panel for Druse Studio.
///
/// Replaces modal `.sheet` presentation so users can freely move any tool window
/// (e.g. Site Finder / Pocket Detection, Protein Prep, Pharmacophore Designer, Results)
/// aside while interacting with, rotating, and inspecting the live 3D Metal viewport.
struct StudioFloatingPanelHost<Content: View>: NSViewRepresentable {
    @Binding var activeModal: StudioToolModal?
    let contentBuilder: (StudioToolModal) -> Content

    func makeCoordinator() -> Coordinator {
        Coordinator(activeModalBinding: $activeModal)
    }

    func makeNSView(context: Context) -> NSView {
        let anchor = NSView(frame: .zero)
        context.coordinator.anchorView = anchor
        return anchor
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        context.coordinator.anchorView = nsView
        context.coordinator.activeModalBinding = $activeModal
        context.coordinator.sync(modal: activeModal, contentBuilder: contentBuilder)
    }

    static func dismantleNSView(_ nsView: NSView, coordinator: Coordinator) {
        coordinator.teardown()
    }

    @MainActor
    final class Coordinator: NSObject, NSWindowDelegate {
        weak var anchorView: NSView?
        var activeModalBinding: Binding<StudioToolModal?>

        private var panel: StudioToolNSPanel?
        private var currentModal: StudioToolModal?
        private var savedFrames: [StudioToolModal: NSRect] = [:]
        private var parentCloseObserver: NSObjectProtocol?
        private var keyWindowObserver: NSObjectProtocol?
        private weak var observedParentWindow: NSWindow?

        init(activeModalBinding: Binding<StudioToolModal?>) {
            self.activeModalBinding = activeModalBinding
        }

        func sync<V: View>(modal: StudioToolModal?, contentBuilder: (StudioToolModal) -> V) {
            // Observe parent window close so the floating panel never outlives its workspace.
            if let parent = anchorView?.window, parent !== observedParentWindow {
                if let obs = parentCloseObserver {
                    NotificationCenter.default.removeObserver(obs)
                }
                observedParentWindow = parent
                parentCloseObserver = NotificationCenter.default.addObserver(
                    forName: NSWindow.willCloseNotification,
                    object: parent,
                    queue: .main
                ) { [weak self] _ in
                    MainActor.assumeIsolated {
                        self?.teardown()
                    }
                }
            }

            // Observe key-window changes so secondary windows (e.g. Interaction Diagram,
            // Drusio, Settings, QSAR) always appear IN FRONT of the floating tool panel instead
            // of getting trapped behind it.
            if keyWindowObserver == nil {
                keyWindowObserver = NotificationCenter.default.addObserver(
                    forName: NSWindow.didBecomeKeyNotification,
                    object: nil,
                    queue: .main
                ) { [weak self] note in
                    let becameKey = note.object as? NSWindow
                    MainActor.assumeIsolated {
                        self?.updatePanelLevel(forKeyWindow: becameKey)
                    }
                }
            }

            guard let modal else {
                hidePanel()
                return
            }

            // If the exact same modal is already visible, do NOT replace the hosting view
            // (preserving internal @State, Ketcher drawings, scroll offsets, and focus).
            if currentModal == modal, let existing = panel, existing.isVisible {
                return
            }

            // Save previous modal's dragged position before switching.
            if let prev = currentModal, let existing = panel, existing.isVisible {
                savedFrames[prev] = existing.frame
            }

            currentModal = modal
            let screen = anchorView?.window?.screen?.visibleFrame ?? NSScreen.main?.visibleFrame
                ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
            let ideal = savedFrames[modal]?.size ?? modal.modalSize
            let size = CGSize(width: min(ideal.width, screen.width - 24),
                              height: min(ideal.height, screen.height - 24))

            let hosting = NSHostingController(
                rootView: contentBuilder(modal)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .toolbar(.hidden, for: .windowToolbar)
                    .ignoresSafeArea(.container, edges: .top)
            )
            // The panel owns its frame. Expanding an option must only resize the scrollable content.
            hosting.sizingOptions = []
            hosting.view.translatesAutoresizingMaskIntoConstraints = true
            hosting.view.autoresizingMask = [.width, .height]

            let p: StudioToolNSPanel
            if let existing = panel {
                p = existing
            } else {
                p = StudioToolNSPanel(
                    contentRect: NSRect(origin: .zero, size: size),
                    styleMask: [.titled, .resizable, .fullSizeContentView],
                    backing: .buffered,
                    defer: false
                )
                p.delegate = self
                p.titleVisibility = .hidden
                p.titlebarAppearsTransparent = true
                p.standardWindowButton(.closeButton)?.isHidden = true
                p.standardWindowButton(.miniaturizeButton)?.isHidden = true
                p.standardWindowButton(.zoomButton)?.isHidden = true
                p.isFloatingPanel = true
                p.level = .floating
                p.hidesOnDeactivate = true
                p.becomesKeyOnlyIfNeeded = false
                p.isMovableByWindowBackground = true
                p.isReleasedWhenClosed = false
                p.hasShadow = true
                p.backgroundColor = .windowBackgroundColor
                p.collectionBehavior = [.moveToActiveSpace, .fullScreenAuxiliary]
                p.onEscape = { [weak self] in
                    self?.dismissFromPanel()
                }
                panel = p
            }

            p.minSize = NSSize(
                width: min(size.width, modal == .plif ? 600 : 560),
                height: min(size.height, modal == .plif ? 500 : 460)
            )
            p.appearance = NSApp.appearance ?? anchorView?.window?.effectiveAppearance
            p.title = modal.rawValue
            p.contentViewController = hosting

            // Restore user's dragged position or compute a smart initial placement.
            let targetOrigin = preferredOrigin(for: modal, size: size, screenFrame: screen)
            p.level = .floating
            p.setFrame(NSRect(origin: targetOrigin, size: size), display: true)
            p.makeKeyAndOrderFront(nil)
        }

        private func updatePanelLevel(forKeyWindow keyWindow: NSWindow?) {
            guard let panel, panel.isVisible, let keyWindow else { return }
            if keyWindow === panel || keyWindow === observedParentWindow {
                if panel.level != .floating {
                    panel.level = .floating
                }
            } else {
                // Another Druse window (Interaction Diagram, Settings, Drusio, etc.) is active:
                // drop to normal window level so it freely comes in front of this tool panel.
                if panel.level != .normal {
                    panel.level = .normal
                }
                keyWindow.orderFront(nil)
            }
        }

        private func preferredOrigin(for modal: StudioToolModal, size: CGSize, screenFrame: NSRect) -> NSPoint {
            let parentFrame = anchorView?.window?.frame
            var origin: NSPoint
            if let saved = savedFrames[modal] {
                origin = saved.origin
            } else if let pf = parentFrame {
                // Always open every modal centered over the main workspace window.
                origin = NSPoint(
                    x: pf.midX - size.width * 0.5,
                    y: pf.midY - size.height * 0.5
                )
            } else {
                origin = NSPoint(
                    x: screenFrame.midX - size.width * 0.5,
                    y: screenFrame.midY - size.height * 0.5
                )
            }

            // Clamp neatly inside the visible screen frame.
            let clampedX = min(max(origin.x, screenFrame.minX + 12), max(screenFrame.minX + 12, screenFrame.maxX - size.width - 12))
            let clampedY = min(max(origin.y, screenFrame.minY + 12), max(screenFrame.minY + 12, screenFrame.maxY - size.height - 12))
            return NSPoint(x: clampedX, y: clampedY)
        }

        private func hidePanel() {
            if let prev = currentModal, let existing = panel, existing.isVisible {
                savedFrames[prev] = existing.frame
            }
            currentModal = nil
            panel?.orderOut(nil)
            panel?.contentViewController = nil
        }

        private func dismissFromPanel() {
            hidePanel()
            if activeModalBinding.wrappedValue != nil {
                activeModalBinding.wrappedValue = nil
            }
        }

        func windowWillClose(_ notification: Notification) {
            if activeModalBinding.wrappedValue != nil {
                activeModalBinding.wrappedValue = nil
            }
        }

        func teardown() {
            if let obs = parentCloseObserver {
                NotificationCenter.default.removeObserver(obs)
                parentCloseObserver = nil
            }
            if let obs = keyWindowObserver {
                NotificationCenter.default.removeObserver(obs)
                keyWindowObserver = nil
            }
            panel?.delegate = nil
            panel?.orderOut(nil)
            panel?.close()
            panel = nil
            currentModal = nil
        }
    }
}

/// Custom NSPanel subclass supporting Escape-to-close while remaining movable & key-capable.
private final class StudioToolNSPanel: NSPanel {
    var onEscape: (() -> Void)?

    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }

    // Block embedded window-style views (QSARWindow, InteractionDiagramWindow) from
    // mounting an NSToolbar on top of the panel header.
    override var toolbar: NSToolbar? {
        get { nil }
        set { super.toolbar = nil }
    }

    override func cancelOperation(_ sender: Any?) {
        onEscape?()
    }
}

/// Subtle visual drag-grip pill shown in the top-left of every Studio floating panel header,
/// signalling that the user can drag the panel anywhere to inspect the live 3D viewport underneath.
struct StudioDragGripBadge: View {
    var body: some View {
        VStack(spacing: 2.5) {
            ForEach(0..<3, id: \.self) { _ in
                HStack(spacing: 2.5) {
                    Circle().fill(Color.secondary.opacity(0.45)).frame(width: 2.5, height: 2.5)
                    Circle().fill(Color.secondary.opacity(0.45)).frame(width: 2.5, height: 2.5)
                }
            }
        }
        .padding(.horizontal, 3)
        .padding(.vertical, 4)
        .help("Drag header to move window freely over the 3D viewport")
    }
}
