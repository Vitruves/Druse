// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import WebKit

// MARK: - Chemical Structure Drawer (Ketcher)

/// Embeds the Ketcher chemical structure editor in a WKWebView.
///
/// Communication:
/// - Ketcher posts `{ eventType: "init" }` when ready.
/// - Swift calls `ketcher.getSmiles()` / `ketcher.getSmarts()` / `ketcher.setMolecule()` via JS.
/// - An `onStructureChanged` callback fires whenever the user draws or modifies a structure.
///
/// Usage:
/// ```swift
/// ChemDrawerView(initialSmiles: "c1ccccc1", mode: .scaffold) { smiles, smarts in
///     print(smiles, smarts)
/// }
/// ```
/// Lightweight handle letting a parent view flush the latest Ketcher drawing
/// on demand (e.g. when the user clicks "Use Structure" within the 800 ms poll window).
@MainActor
final class ChemDrawerController {
    weak var coordinator: ChemDrawerView.Coordinator?

    func getStructure() async -> (smiles: String, smarts: String) {
        guard let coordinator else { return ("", "") }
        return await coordinator.getStructure()
    }
}

struct ChemDrawerView: NSViewRepresentable {
    /// Optional SMILES to pre-load into the editor.
    var initialSmiles: String?

    /// Controls which format to export.
    enum Mode {
        /// General molecule drawing — exports SMILES.
        case molecule
        /// Scaffold / query drawing — exports SMARTS.
        case scaffold
    }

    var mode: Mode = .molecule

    /// Optional handle for on-demand structure export.
    var controller: ChemDrawerController? = nil

    /// Called when the drawn structure changes. Provides (smiles, smarts).
    var onStructureChanged: ((String, String) -> Void)?

    /// Called when the drawn structure changes, with the raw mol block included.
    /// Unlike `onStructureChanged`, this preserves R-group / attachment-point
    /// information that is lost by Ketcher's `getSmiles()` on aromatic atoms.
    /// Used by the scaffold analog generator.
    var onScaffoldChanged: ((_ smiles: String, _ smarts: String, _ molfile: String) -> Void)?

    func makeNSView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        config.preferences.setValue(true, forKey: "allowFileAccessFromFileURLs")

        let handler = context.coordinator
        config.userContentController.add(handler, name: "ketcherReady")
        config.userContentController.add(handler, name: "ketcherChanged")

        // Inject a bridge script that:
        // 1. Listens for Ketcher init event and notifies Swift.
        // 2. Polls for structure changes (Ketcher has no built-in onChange callback).
        let bridgeScript = WKUserScript(source: Self.bridgeJS, injectionTime: .atDocumentEnd, forMainFrameOnly: true)
        config.userContentController.addUserScript(bridgeScript)

        let webView = WKWebView(frame: .zero, configuration: config)
        webView.setValue(false, forKey: "drawsBackground")
        handler.webView = webView

        // Load the local Ketcher standalone build
        if let ketcherURL = Bundle.main.url(forResource: "index", withExtension: "html",
                                             subdirectory: "standalone") {
            webView.loadFileURL(ketcherURL, allowingReadAccessTo: ketcherURL.deletingLastPathComponent())
        }

        return webView
    }

    func updateNSView(_ webView: WKWebView, context: Context) {
        context.coordinator.mode = mode
        context.coordinator.onStructureChanged = onStructureChanged
        context.coordinator.onScaffoldChanged = onScaffoldChanged
        controller?.coordinator = context.coordinator
        // If initialSmiles changed after Ketcher is ready, reload
        if let smiles = initialSmiles, smiles != context.coordinator.lastLoadedSmiles,
           context.coordinator.isReady {
            context.coordinator.setMolecule(smiles)
        }
    }

    func makeCoordinator() -> Coordinator {
        let c = Coordinator(initialSmiles: initialSmiles, mode: mode, onChanged: onStructureChanged)
        c.onScaffoldChanged = onScaffoldChanged
        controller?.coordinator = c
        return c
    }

    // MARK: - Coordinator

    @MainActor
    final class Coordinator: NSObject, WKScriptMessageHandler {
        weak var webView: WKWebView?
        var mode: Mode
        var onStructureChanged: ((String, String) -> Void)?
        var onScaffoldChanged: ((String, String, String) -> Void)?
        var isReady = false
        var lastLoadedSmiles: String?
        private let initialSmiles: String?

        init(initialSmiles: String?, mode: Mode, onChanged: ((String, String) -> Void)?) {
            self.initialSmiles = initialSmiles
            self.mode = mode
            self.onStructureChanged = onChanged
        }

        func userContentController(_ userContentController: WKUserContentController,
                                   didReceive message: WKScriptMessage) {
            switch message.name {
            case "ketcherReady":
                isReady = true
                if let smiles = initialSmiles, !smiles.isEmpty {
                    setMolecule(smiles)
                }

            case "ketcherChanged":
                guard let body = message.body as? [String: String] else { return }
                let smiles = body["smiles"] ?? ""
                let smarts = body["smarts"] ?? ""
                let molfile = body["molfile"] ?? ""
                // Track what Ketcher reported so updateNSView won't echo it back via setMolecule()
                lastLoadedSmiles = smiles
                onStructureChanged?(smiles, smarts)
                onScaffoldChanged?(smiles, smarts, molfile)

            default:
                break
            }
        }

        func setMolecule(_ smiles: String) {
            lastLoadedSmiles = smiles
            let escaped = smiles.replacingOccurrences(of: "\\", with: "\\\\")
                                .replacingOccurrences(of: "'", with: "\\'")
            webView?.evaluateJavaScript("""
                (async () => {
                    try { await window.ketcher.setMolecule('\(escaped)'); } catch(e) { console.error(e); }
                })();
            """)
        }

        /// Retrieve the current structure directly from Ketcher, awaiting JS promises
        /// so strokes made within the 800 ms polling window are never missed.
        func getStructure() async -> (smiles: String, smarts: String) {
            guard isReady, let wv = webView else { return ("", "") }
            do {
                let result = try await wv.callAsyncJavaScript("""
                    try {
                        const smiles = await window.ketcher.getSmiles();
                        let smarts = '';
                        try { smarts = await window.ketcher.getSmarts(); } catch(e) {}
                        return JSON.stringify({ smiles: smiles || '', smarts: smarts || '' });
                    } catch(e) {
                        return JSON.stringify({ smiles: '', smarts: '' });
                    }
                """, arguments: [:], in: nil, contentWorld: .page)
                if let json = result as? String,
                   let data = json.data(using: .utf8),
                   let dict = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
                    return (dict["smiles"] ?? "", dict["smarts"] ?? "")
                }
            } catch {
                // Caller falls back to last polled values
            }
            return ("", "")
        }

        /// Completion-based convenience wrapper for `getStructure()`.
        func getStructure(completion: @escaping @MainActor (String, String) -> Void) {
            Task { @MainActor in
                let result = await getStructure()
                completion(result.smiles, result.smarts)
            }
        }
    }

    // MARK: - Bridge JavaScript

    /// JS injected into Ketcher's page to bridge with Swift via WKScriptMessageHandler.
    private static let bridgeJS = """
    (function() {
        // Wait for Ketcher to fire the init event
        window.addEventListener('message', function(event) {
            if (event.data && event.data.eventType === 'init') {
                window.webkit.messageHandlers.ketcherReady.postMessage('ready');
                startPolling();
            }
        });

        // Also check if ketcher is already available (in case init fired before our listener)
        let initCheck = setInterval(function() {
            if (window.ketcher) {
                clearInterval(initCheck);
                window.webkit.messageHandlers.ketcherReady.postMessage('ready');
                startPolling();
            }
        }, 200);

        // Poll for changes every 800ms — Ketcher lacks an onChange callback.
        // We ratchet on (smiles + molfile) so R-group / attachment-point edits
        // that don't alter the SMILES still fire a change event (needed by the
        // scaffold analog generator, which relies on the molfile).
        let lastKey = '';
        function startPolling() {
            clearInterval(initCheck);
            setInterval(async function() {
                try {
                    if (!window.ketcher) return;
                    const smiles = await window.ketcher.getSmiles();
                    let molfile = '';
                    try { molfile = await window.ketcher.getMolfile(); } catch(e) {}
                    const key = smiles + '\\u0001' + molfile;
                    if (key !== lastKey) {
                        lastKey = key;
                        let smarts = '';
                        try { smarts = await window.ketcher.getSmarts(); } catch(e) {}
                        window.webkit.messageHandlers.ketcherChanged.postMessage({
                            smiles: smiles,
                            smarts: smarts,
                            molfile: molfile
                        });
                    }
                } catch(e) {}
            }, 800);
        }
    })();
    """;
}

// MARK: - Standalone Drawer Sheet

/// A modal sheet wrapping ChemDrawerView with confirm/cancel buttons.
/// Used from both the pharmacophore editor and the ligand database.
struct ChemDrawerSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var colorScheme

    let title: String
    let initialSmiles: String
    let mode: ChemDrawerView.Mode
    let onConfirm: (String, String) -> Void

    @State private var controller = ChemDrawerController()
    @State private var currentSmiles: String = ""
    @State private var currentSmarts: String = ""
    @State private var isConfirming: Bool = false
    @State private var emptyWarning: Bool = false

    var body: some View {
        DSSheetScaffold(
            title: title,
            subtitle: mode == .scaffold
                ? "Sketch a query scaffold or substructure; SMARTS is exported automatically."
                : "Sketch or edit a 2D chemical structure; SMILES updates live below.",
            systemImage: "pencil.and.outline"
        ) {
            VStack(spacing: DS.Space.m) {
                // Framed Ketcher canvas (clean paper border in Dark Mode so the light sketcher sits neatly)
                let frameShape = RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
                ChemDrawerView(
                    initialSmiles: initialSmiles.isEmpty ? nil : initialSmiles,
                    mode: mode,
                    controller: controller
                ) { smiles, smarts in
                    currentSmiles = smiles
                    currentSmarts = smarts
                    if !smiles.isEmpty { emptyWarning = false }
                }
                .background(Color.white)
                .clipShape(frameShape)
                .overlay(
                    frameShape.strokeBorder(
                        colorScheme == .dark ? Color.white.opacity(0.16) : DS.Color.hairline,
                        lineWidth: 1
                    )
                )
                .shadow(color: .black.opacity(colorScheme == .dark ? 0.35 : 0.06), radius: 8, y: 2)
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                // Live SMILES / SMARTS caption bar
                HStack(spacing: DS.Space.m) {
                    if emptyWarning {
                        Label("Draw at least one atom before confirming.", systemImage: "exclamationmark.triangle.fill")
                            .font(DS.Font.secondary)
                            .foregroundStyle(DS.Color.warning)
                    } else if currentSmiles.isEmpty {
                        Text("Ketcher 2D Editor · Draw a structure to generate SMILES")
                            .font(DS.Font.secondary)
                            .foregroundStyle(.secondary)
                    } else {
                        HStack(spacing: DS.Space.xs) {
                            Text("SMILES")
                                .font(DS.Font.eyebrow)
                                .tracking(0.6)
                                .foregroundStyle(.tertiary)
                            Text(currentSmiles)
                                .font(DS.Font.monoSmall)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .textSelection(.enabled)
                                .help(currentSmiles)
                        }
                    }

                    Spacer(minLength: DS.Space.m)

                    if mode == .scaffold && !currentSmarts.isEmpty {
                        HStack(spacing: DS.Space.xs) {
                            Text("SMARTS")
                                .font(DS.Font.eyebrow)
                                .tracking(0.6)
                                .foregroundStyle(.tertiary)
                            Text(currentSmarts)
                                .font(DS.Font.monoSmall)
                                .foregroundStyle(DS.Color.pocket)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .textSelection(.enabled)
                                .frame(maxWidth: 280, alignment: .trailing)
                                .help(currentSmarts)
                        }
                    }
                }
                .padding(.horizontal, DS.Space.m)
                .padding(.vertical, DS.Space.s)
                .background(
                    RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                        .fill(DS.Color.cardFill)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                        .strokeBorder(DS.Color.hairline, lineWidth: 0.5)
                )
            }
            .padding(.horizontal, DS.Space.xl)
            .padding(.bottom, DS.Space.m)
        } footer: {
            Button("Cancel") { dismiss() }
                .keyboardShortcut(.cancelAction)
            Button(mode == .scaffold ? "Use as Scaffold" : "Use Structure") {
                confirmStructure()
            }
            .buttonStyle(.borderedProminent)
            .keyboardShortcut(.defaultAction)
            .disabled(isConfirming)
        }
        .frame(minWidth: 920, minHeight: 680)
        .onAppear {
            currentSmiles = initialSmiles
        }
    }

    private func confirmStructure() {
        guard !isConfirming else { return }
        isConfirming = true
        Task {
            let live = await controller.getStructure()
            let finalSmiles = live.smiles.isEmpty ? currentSmiles : live.smiles
            let finalSmarts = live.smarts.isEmpty ? currentSmarts : live.smarts
            isConfirming = false
            guard !finalSmiles.isEmpty else {
                emptyWarning = true
                return
            }
            onConfirm(finalSmiles, finalSmarts)
            dismiss()
        }
    }
}
