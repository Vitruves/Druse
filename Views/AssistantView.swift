// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import SwiftUI

/// Embedded and detached AI Assistant chat powered natively by Apple Silicon MLX:
///   1. `mlx-community/LFM2.5-ColBERT-350M-8bit` (`MLXEmbedders`) retrieves the top 1–2 relevant
///      bundled Druse help sheets via late-interaction MaxSim (with on-demand 2-hop lookup).
///   2. Selected `MLXLLM` (default `Qwen3.5-4B-MLX-nvfp4`) answers with XGrammar-constrained JSON,
///      producing verified, one-click runnable DruseScript & headless CLI commands.
struct AssistantView: View {
    @Bindable var session: AssistantSession

    @Environment(ConsoleSession.self) private var consoleSession
    @Environment(\.openWindow) private var openWindow
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @AppStorage("ui.consoleOpen") private var showConsole = false
    @AppStorage(BottomPanel.storageKey) private var bottomPanel = BottomPanel.terminal
    @FocusState private var isInputFocused: Bool

    private static let starterPrompts: [(title: String, icon: String, prompt: String)] = [
        (
            "Redock 1HSG + Drusina",
            "arrow.down.right.and.arrow.up.left",
            "Write a complete DruseScript to fetch 1HSG, prepare the protein at pH 7.4 without waters, fit the box around the crystal ligand, dock with Drusina (standard), check redocking RMSD, and export the top complex to PDB."
        ),
        (
            "Vina vs Drusina vs PIGNet2",
            "function",
            "What is the difference between Vina, Drusina, DrusML1, and PIGNet2 in Druse, and when should I use each?"
        ),
        (
            "QSAR on ChEMBL EGFR",
            "waveform.path.ecg",
            "Prepare a CLI DruseScript to fetch IC50 bioactivities for EGFR (CHEMBL203) from ChEMBL, train a GPU XGBoost QSAR model with 5-fold scaffold split, and predict aspirin."
        ),
        (
            "PLIF Filtering & CSV",
            "barcode.viewfinder",
            "How do I compute PLIF fingerprints on my docked poses, filter poses interacting with A:ASP189 (ionic) and A:SER195 (hba), and export to CSV?"
        )
    ]

    var body: some View {
        VStack(spacing: 0) {
            statusHeader
            Divider()
            transcriptArea
            Divider()
            composerBar
        }
        .background(DS.Color.canvasBackground.opacity(0.6))
        .background(
            AssistantClipboardKeyBridge(
                onFallbackPaste: { pasted in
                    guard isInputFocused, !pasted.isEmpty else { return false }
                    session.draftInput += pasted
                    return true
                },
                onFallbackCopy: {
                    guard let last = session.messages.last(where: { $0.role == .assistant }) else { return false }
                    let text = last.copyableText
                    guard !text.isEmpty else { return false }
                    copyToPasteboard(text)
                    return true
                }
            )
            .allowsHitTesting(false)
        )
        .onAppear {
            session.onChatOpened()
        }
    }

    /// Runs a generated script in the DruseScript terminal and brings that terminal into view.
    private func runInTerminal(_ script: String) {
        session.runScriptInTerminal(script) {
            if consoleSession.isDetached {
                openWindow(id: ConsoleWindow.id)
            } else {
                bottomPanel = .terminal
                showConsole = true
            }
        }
    }

    // MARK: - Header (Model status + progress + quick controls)

    private var statusHeader: some View {
        HStack(spacing: DS.Space.m) {
            statusDot

            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: DS.Space.xs) {
                    Text("Drusio")
                        .font(DS.Font.secondary.weight(.semibold))
                    HStack(spacing: 3) {
                        if session.isExternalAPICurrentlyActive {
                            Image(systemName: "cloud")
                                .font(.system(size: 8.5, weight: .semibold))
                        }
                        Text(session.activeModelBadge)
                    }
                    .font(DS.Font.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(Capsule().fill(DS.Color.controlFill))
                }
                Text(headerSubtitle)
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            if session.isDownloadingPackages {
                progressIndicator(session.packageDownloadProgress)
            } else if case .loadingResponseModel(_, let progress, _) = session.engineState {
                progressIndicator(progress)
            } else if case .loadingRouter(let progress, _) = session.engineState {
                progressIndicator(progress)
            } else if case .indexingSheets(let progress) = session.engineState {
                progressIndicator(progress)
            } else if case .warmingGrammar = session.engineState {
                ProgressView().controlSize(.mini)
            } else if session.isGenerating {
                ProgressView().controlSize(.mini)
            }

            Spacer(minLength: DS.Space.s)

            Menu {
                Section("Local (Apple Silicon)") {
                    ForEach(AssistantModelPreset.allCases) { preset in
                        Button {
                            session.responseBackend = .localMLX
                            session.selectedPreset = preset
                        } label: {
                            HStack {
                                Text("\(preset.displayName) (\(preset.sizeLabel))")
                                if !session.isUsingExternalAPI && preset == session.selectedPreset {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                }
                Section("External API") {
                    Button {
                        session.responseBackend = .externalAPI
                    } label: {
                        HStack {
                            let label = session.isUsingOpenRouterFreeFallback
                                ? "OpenRouter Free · \(session.externalAPIConfig.shortBadge)"
                                : (session.apiModelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                    ? session.apiProvider.displayName
                                    : "\(session.apiProvider.displayName) · \(session.externalAPIConfig.shortBadge)")
                            Text(label)
                            if session.isUsingExternalAPI {
                                Image(systemName: "checkmark")
                            }
                        }
                    }
                    SettingsLink {
                        Text("Configure API Key & Model…")
                    }
                }
                Divider()
                if session.engineState.isReady || session.engineState.isLoading {
                    Button("Unload Drusio from Memory", role: .destructive) {
                        session.unloadModels()
                    }
                } else {
                    Button("Load Drusio Now") {
                        session.preload(force: true)
                    }
                }
            } label: {
                Label(
                    session.isUsingExternalAPI ? session.apiProvider.displayName : "Profile",
                    systemImage: session.isUsingExternalAPI ? "cloud" : "cpu"
                )
                .font(DS.Font.caption.weight(.medium))
            }
            .menuStyle(.borderlessButton)
            .fixedSize()
            .help("Switch Drusio model backend, profile, or manage memory")

            if session.isUsingExternalAPI && !session.externalAPIConfig.isConfigured {
                SettingsLink {
                    Text("Configure")
                }
                .controlSize(.mini)
                .buttonStyle(.borderedProminent)
            } else if case .failed = session.engineState {
                Button("Retry") {
                    session.preload(force: true)
                }
                .controlSize(.mini)
                .buttonStyle(.borderedProminent)
            } else if !session.isUsingExternalAPI, case .unloaded = session.engineState {
                Button("Load") {
                    session.preload(force: true)
                }
                .controlSize(.mini)
                .buttonStyle(.bordered)
            }

            if !session.messages.isEmpty {
                Button {
                    session.clearConversation()
                } label: {
                    Image(systemName: "trash")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help("Clear conversation")
            }
        }
        .padding(.horizontal, DS.Space.m)
        .padding(.vertical, DS.Space.xs)
        .background(DS.Color.cardFill)
    }

    private var headerSubtitle: String {
        if let phase = session.activePhaseText { return phase }
        if session.isDownloadingPackages {
            let pct = Int((session.packageDownloadProgress * 100).rounded())
            return pct > 0 ? "Downloading packages (\(pct)%)…" : "Downloading packages…"
        }
        return session.activeEngineStatusText
    }

    private var statusDot: some View {
        let color: Color = if session.isDownloadingPackages {
            DS.Color.warning
        } else if session.isUsingExternalAPI {
            if !session.externalAPIConfig.isConfigured {
                DS.Color.warning
            } else if session.engineState.isLoading {
                DS.Color.warning
            } else if case .failed = session.engineState {
                DS.Color.danger
            } else {
                DS.Color.success
            }
        } else {
            switch session.engineState {
            case .ready: DS.Color.success
            case .loadingRouter, .indexingSheets, .loadingResponseModel, .warmingGrammar: DS.Color.warning
            case .failed: DS.Color.danger
            case .unloaded: .secondary
            }
        }
        return Circle()
            .fill(color)
            .frame(width: 7, height: 7)
    }

    @ViewBuilder
    private func progressIndicator(_ value: Double) -> some View {
        if value > 0 && value < 1 {
            ProgressView(value: value)
                .progressViewStyle(.linear)
                .frame(width: 96)
        } else {
            ProgressView()
                .controlSize(.mini)
        }
    }

    // MARK: - Transcript

    private var transcriptArea: some View {
        ScrollViewReader { proxy in
            ScrollView {
                if session.messages.isEmpty {
                    emptyState
                } else {
                    LazyVStack(alignment: .leading, spacing: DS.Space.m) {
                        ForEach(session.messages) { msg in
                            AssistantMessageRow(
                                message: msg,
                                onRunInTerminal: runInTerminal,
                                onSaveScript: { session.saveScriptToFile($0) }
                            )
                            .id(msg.id)
                        }
                        if session.isGenerating {
                            generatingBubble
                                .id("assistant.generating")
                        }
                    }
                    .padding(DS.Space.m)
                }
            }
            .onChange(of: session.messages.count) { _, _ in
                if let lastID = session.messages.last?.id {
                    withAnimation(DS.Motion.respecting(reduceMotion, DS.Motion.snappy)) {
                        proxy.scrollTo(lastID, anchor: .bottom)
                    }
                }
            }
            .onChange(of: session.isGenerating) { _, active in
                if active {
                    proxy.scrollTo("assistant.generating", anchor: .bottom)
                }
            }
        }
    }

    private var emptyState: some View {
        VStack(alignment: .leading, spacing: DS.Space.m) {
            HStack(spacing: DS.Space.s) {
                Image(systemName: "sparkles")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(DS.Color.accent)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Drusio")
                        .font(DS.Font.sectionTitle)
                    Text(
                        session.isExternalAPICurrentlyActive
                            ? "Ask questions about Druse, or generate verified DruseScript & CLI workflows via \(session.apiProvider.displayName) with full help documentation."
                            : "Ask questions about Druse, or generate verified DruseScript & CLI workflows locally on Apple Silicon."
                    )
                    .font(DS.Font.secondary)
                    .foregroundStyle(.secondary)
                }
            }

            LazyVGrid(columns: [GridItem(.adaptive(minimum: 210), spacing: DS.Space.s)], spacing: DS.Space.s) {
                ForEach(Self.starterPrompts, id: \.title) { starter in
                    Button {
                        session.ask(starter.prompt)
                    } label: {
                        HStack(spacing: DS.Space.s) {
                            Image(systemName: starter.icon)
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(DS.Color.accent)
                                .frame(width: 18)
                            Text(starter.title)
                                .font(DS.Font.secondary.weight(.medium))
                                .foregroundStyle(.primary)
                                .lineLimit(1)
                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, DS.Space.m)
                        .padding(.vertical, DS.Space.s)
                        .background(
                            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                                .fill(DS.Color.controlFill)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                                .strokeBorder(DS.Color.hairline, lineWidth: 0.75)
                        )
                    }
                    .buttonStyle(.plain)
                    .disabled(session.isGenerating)
                }
            }
        }
        .padding(DS.Space.l)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var generatingBubble: some View {
        HStack(alignment: .top, spacing: DS.Space.s) {
            ProgressView()
                .controlSize(.small)
                .padding(.top, 2)
            VStack(alignment: .leading, spacing: DS.Space.xs) {
                Text(session.activePhaseText ?? "Thinking…")
                    .font(DS.Font.secondary.weight(.medium))
                    .foregroundStyle(.secondary)
                if !session.streamingPreview.isEmpty {
                    Text(session.streamingPreview)
                        .font(DS.Font.monoSmall)
                        .foregroundStyle(.tertiary)
                        .lineLimit(3)
                }
            }
            Spacer(minLength: 0)
        }
        .padding(DS.Space.m)
        .background(
            RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
                .fill(DS.Color.cardFill)
        )
    }

    // MARK: - Composer

    private var composerBar: some View {
        HStack(spacing: DS.Space.s) {
            TextField(
                "Ask Drusio about Druse or request a DruseScript / CLI pipeline…",
                text: $session.draftInput,
                axis: .vertical
            )
            .textFieldStyle(.plain)
            .font(DS.Font.body)
            .lineLimit(1...4)
            .focused($isInputFocused)
            .onSubmit {
                session.sendDraft()
            }
            .padding(.horizontal, DS.Space.m)
            .padding(.vertical, DS.Space.s)
            .background(
                RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                    .fill(DS.Color.controlFill)
            )
            .overlay(
                RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                    .strokeBorder(isInputFocused ? DS.Color.accent.opacity(0.6) : DS.Color.hairline, lineWidth: 0.8)
            )
            .accessibilityIdentifier("assistant.input")

            if session.isGenerating {
                Button {
                    session.cancelGeneration()
                } label: {
                    Image(systemName: "stop.fill")
                        .font(.system(size: 11, weight: .semibold))
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(.borderedProminent)
                .tint(DS.Color.danger)
                .help("Cancel generation")
            } else {
                Button {
                    session.sendDraft()
                } label: {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 12, weight: .bold))
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(.borderedProminent)
                .disabled(session.draftInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .help("Send (Return)")
                .accessibilityIdentifier("assistant.send")
            }
        }
        .padding(.horizontal, DS.Space.m)
        .padding(.vertical, DS.Space.s)
    }
}

// MARK: - Message Bubble

private struct AssistantMessageRow: View {
    let message: AssistantChatMessage
    let onRunInTerminal: (String) -> Void
    let onSaveScript: (String) -> Void

    @State private var copiedMessage = false
    @State private var copiedScript = false
    @State private var copiedCLI = false

    var body: some View {
        switch message.role {
        case .user:
            HStack {
                Spacer(minLength: 48)
                Text(message.text)
                    .font(DS.Font.body)
                    .foregroundStyle(DS.Color.accentOnFill)
                    .textSelection(.enabled)
                    .padding(.horizontal, DS.Space.m)
                    .padding(.vertical, DS.Space.s)
                    .background(
                        RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
                            .fill(DS.Color.accent)
                    )
                    .contextMenu {
                        Button("Copy Message") { copyToPasteboard(message.text) }
                    }
            }

        case .error:
            HStack(spacing: DS.Space.s) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(DS.Color.danger)
                Text(message.text)
                    .font(DS.Font.secondary)
                    .foregroundStyle(DS.Color.danger)
                    .textSelection(.enabled)
                Spacer(minLength: 0)
            }
            .padding(DS.Space.m)
            .background(
                RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
                    .fill(DS.Color.danger.opacity(0.10))
            )
            .contextMenu {
                Button("Copy Error") { copyToPasteboard(message.text) }
            }

        case .assistant:
            VStack(alignment: .leading, spacing: DS.Space.s) {
                metadataHeader

                if !message.text.isEmpty {
                    AssistantMarkdownView(text: message.text)
                }

                if let structured = message.structured, !structured.commands.isEmpty {
                    scriptCard(structured)
                }

                if let structured = message.structured, !structured.cliCommand.isEmpty {
                    cliCommandBar(structured.cliCommand)
                }
            }
            .padding(DS.Space.m)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
                    .fill(DS.Color.cardFill)
            )
            .overlay(
                RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
                    .strokeBorder(DS.Color.hairline, lineWidth: 0.75)
            )
            .contextMenu {
                Button("Copy Answer") { copyToPasteboard(message.copyableText) }
                if let structured = message.structured, !structured.commands.isEmpty {
                    Button("Copy DruseScript") { copyToPasteboard(structured.runnableScript) }
                }
                if let structured = message.structured, !structured.effectiveCLICommand.isEmpty {
                    Button("Copy CLI Command") { copyToPasteboard(structured.effectiveCLICommand) }
                }
            }
        }
    }

    private var metadataHeader: some View {
        HStack(spacing: DS.Space.xs) {
            Image(systemName: "sparkles")
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(DS.Color.accent)

            Text("Drusio")
                .font(DS.Font.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            if let badge = message.modelBadge, !badge.isEmpty {
                Text(badge)
                    .font(DS.Font.caption)
                    .foregroundStyle(.tertiary)
            }

            Spacer(minLength: 0)

            Button {
                copyToPasteboard(message.copyableText)
                copiedMessage = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copiedMessage = false }
            } label: {
                Label(copiedMessage ? "Copied" : "Copy", systemImage: copiedMessage ? "checkmark" : "doc.on.doc")
                    .font(DS.Font.caption.weight(.medium))
            }
            .controlSize(.mini)
            .buttonStyle(.bordered)
            .fixedSize()
            .help("Copy Drusio's response")
        }
    }

    private func scriptCard(_ structured: AssistantStructuredResponse) -> some View {
        let scriptText = structured.runnableScript
        return VStack(alignment: .leading, spacing: DS.Space.xs) {
            HStack(spacing: DS.Space.s) {
                Label("DruseScript", systemImage: "terminal")
                    .font(DS.Font.caption.weight(.semibold))
                    .foregroundStyle(.secondary)

                if let val = message.validation {
                    if val.isValid {
                        Label("Verified (\(val.statementCount) cmd\(val.statementCount == 1 ? "" : "s"))", systemImage: "checkmark.seal.fill")
                            .font(DS.Font.caption.weight(.medium))
                            .foregroundStyle(DS.Color.success)
                    } else {
                        Label("\(val.issues.count) syntax note\(val.issues.count == 1 ? "" : "s")", systemImage: "exclamationmark.triangle.fill")
                            .font(DS.Font.caption.weight(.medium))
                            .foregroundStyle(DS.Color.warning)
                    }
                }

                Spacer(minLength: 0)
            }

            HStack(spacing: DS.Space.xs) {
                Button {
                    copyToPasteboard(scriptText)
                    copiedScript = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copiedScript = false }
                } label: {
                    Label(copiedScript ? "Copied" : "Copy", systemImage: copiedScript ? "checkmark" : "doc.on.doc")
                        .font(DS.Font.caption.weight(.medium))
                }
                .controlSize(.mini)
                .buttonStyle(.bordered)
                .fixedSize()

                Button {
                    onSaveScript(scriptText)
                } label: {
                    Label("Save .druse", systemImage: "square.and.arrow.down")
                        .font(DS.Font.caption.weight(.medium))
                }
                .controlSize(.mini)
                .buttonStyle(.bordered)
                .fixedSize()

                Spacer(minLength: 0)

                Button {
                    onRunInTerminal(scriptText)
                } label: {
                    Label("Run in Terminal", systemImage: "play.fill")
                        .font(DS.Font.caption.weight(.semibold))
                }
                .controlSize(.mini)
                .buttonStyle(.borderedProminent)
                .fixedSize()
            }

            ScrollView(.horizontal, showsIndicators: false) {
                Text(scriptText)
                    .font(DS.Font.mono)
                    .foregroundStyle(.primary)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(DS.Space.s)
            .background(
                RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                    .fill(Color(nsColor: TerminalStyle.background).opacity(0.65))
            )

            if let val = message.validation, !val.issues.isEmpty {
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(val.issues) { issue in
                        Text("Line \(issue.line): \(issue.message)")
                            .font(DS.Font.caption)
                            .foregroundStyle(DS.Color.warning)
                    }
                }
                .padding(.top, 2)
            }
        }
        .padding(DS.Space.s)
        .background(
            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                .fill(DS.Color.controlFill.opacity(0.5))
        )
        .overlay(
            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                .strokeBorder(DS.Color.hairline, lineWidth: 0.75)
        )
    }

    private func cliCommandBar(_ cli: String) -> some View {
        HStack(spacing: DS.Space.s) {
            Text("CLI")
                .font(DS.Font.caption.weight(.bold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 5)
                .padding(.vertical, 1)
                .background(RoundedRectangle(cornerRadius: DS.Radius.xs).fill(DS.Color.controlFill))
            Text(cli)
                .font(DS.Font.monoSmall)
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .textSelection(.enabled)
            Spacer(minLength: 0)
            Button {
                copyToPasteboard(cli)
                copiedCLI = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copiedCLI = false }
            } label: {
                Label(copiedCLI ? "Copied" : "Copy", systemImage: copiedCLI ? "checkmark" : "doc.on.doc")
                    .font(DS.Font.caption.weight(.medium))
            }
            .controlSize(.mini)
            .buttonStyle(.bordered)
            .fixedSize()
            .help("Copy headless CLI command")
        }
        .padding(.horizontal, DS.Space.s)
        .padding(.vertical, DS.Space.xs)
        .background(
            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                .fill(DS.Color.controlFill.opacity(0.45))
        )
    }
}

private extension AssistantChatMessage {
    var copyableText: String {
        if let structured, !structured.commands.isEmpty {
            if text.isEmpty { return structured.runnableScript }
            return "\(text)\n\n\(structured.runnableScript)"
        }
        return text
    }
}

// MARK: - Rich Markdown Renderer for Drusio Answers

/// Renders Markdown blocks (headings, bullet/numbered lists, fenced code blocks, and inline
/// bold/italic/code/links) cleanly with full text selection enabled.
private struct AssistantMarkdownView: View {
    let text: String

    private enum Block: Identifiable {
        case heading(id: Int, level: Int, content: String)
        case bullet(id: Int, marker: String, content: String)
        case codeBlock(id: Int, code: String)
        case paragraph(id: Int, content: String)

        var id: Int {
            switch self {
            case .heading(let id, _, _),
                 .bullet(let id, _, _),
                 .codeBlock(let id, _),
                 .paragraph(let id, _):
                return id
            }
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(Self.parseBlocks(from: text)) { block in
                switch block {
                case .heading(_, let level, let content):
                    inlineMarkdownText(content)
                        .font(level <= 2 ? DS.Font.sectionTitle : DS.Font.body.weight(.semibold))
                        .foregroundStyle(.primary)
                        .padding(.top, 2)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)

                case .bullet(_, let marker, let content):
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(marker)
                            .font(DS.Font.body.weight(.semibold))
                            .foregroundStyle(.secondary)
                            .frame(minWidth: marker == "•" ? 10 : 18, alignment: .trailing)
                        inlineMarkdownText(content)
                            .font(DS.Font.body)
                            .foregroundStyle(.primary)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                    }

                case .codeBlock(_, let code):
                    ScrollView(.horizontal, showsIndicators: false) {
                        Text(code)
                            .font(DS.Font.mono)
                            .foregroundStyle(.primary)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(DS.Space.s)
                    .background(
                        RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                            .fill(Color(nsColor: TerminalStyle.background).opacity(0.65))
                    )

                case .paragraph(_, let content):
                    inlineMarkdownText(content)
                        .font(DS.Font.body)
                        .foregroundStyle(.primary)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func inlineMarkdownText(_ raw: String) -> Text {
        let options = AttributedString.MarkdownParsingOptions(
            allowsExtendedAttributes: false,
            interpretedSyntax: .inlineOnlyPreservingWhitespace,
            failurePolicy: .returnPartiallyParsedIfPossible
        )
        if let attributed = try? AttributedString(markdown: raw, options: options) {
            return Text(attributed)
        }
        return Text(raw)
    }

    private static func parseBlocks(from source: String) -> [Block] {
        let lines = source.replacingOccurrences(of: "\r\n", with: "\n")
            .components(separatedBy: "\n")
        var blocks: [Block] = []
        var nextID = 0

        var inCodeBlock = false
        var codeLines: [String] = []
        var paragraphLines: [String] = []

        func flushParagraph() {
            let joined = paragraphLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if !joined.isEmpty {
                blocks.append(.paragraph(id: nextID, content: joined))
                nextID += 1
            }
            paragraphLines.removeAll()
        }

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            if trimmed.hasPrefix("```") {
                if inCodeBlock {
                    blocks.append(.codeBlock(id: nextID, code: codeLines.joined(separator: "\n")))
                    nextID += 1
                    codeLines.removeAll()
                    inCodeBlock = false
                } else {
                    flushParagraph()
                    inCodeBlock = true
                }
                continue
            }

            if inCodeBlock {
                codeLines.append(line)
                continue
            }

            if trimmed.isEmpty {
                flushParagraph()
                continue
            }

            if trimmed.hasPrefix("### ") {
                flushParagraph()
                blocks.append(.heading(id: nextID, level: 3, content: String(trimmed.dropFirst(4))))
                nextID += 1
            } else if trimmed.hasPrefix("## ") {
                flushParagraph()
                blocks.append(.heading(id: nextID, level: 2, content: String(trimmed.dropFirst(3))))
                nextID += 1
            } else if trimmed.hasPrefix("# ") {
                flushParagraph()
                blocks.append(.heading(id: nextID, level: 1, content: String(trimmed.dropFirst(2))))
                nextID += 1
            } else if trimmed.hasPrefix("- ") || trimmed.hasPrefix("* ") {
                flushParagraph()
                blocks.append(.bullet(id: nextID, marker: "•", content: String(trimmed.dropFirst(2))))
                nextID += 1
            } else if let dotRange = trimmed.range(of: #"^\d+\.\s+"#, options: .regularExpression) {
                flushParagraph()
                let num = String(trimmed[dotRange]).trimmingCharacters(in: .whitespaces)
                let rest = String(trimmed[dotRange.upperBound...])
                blocks.append(.bullet(id: nextID, marker: num, content: rest))
                nextID += 1
            } else {
                paragraphLines.append(line)
            }
        }

        if inCodeBlock, !codeLines.isEmpty {
            blocks.append(.codeBlock(id: nextID, code: codeLines.joined(separator: "\n")))
        } else {
            flushParagraph()
        }

        return blocks
    }
}

// MARK: - Popover & Window Clipboard Key Bridge (⌘C / ⌘V / ⌘X / ⌘A / ⌘Z)

/// Ensures standard macOS Edit shortcuts (⌘C, ⌘V, ⌘X, ⌘A, ⌘Z) work reliably inside SwiftUI
/// `.popover` panels as well as the bottom dock and detached Drusio window.
private struct AssistantClipboardKeyBridge: NSViewRepresentable {
    let onFallbackPaste: (String) -> Bool
    let onFallbackCopy: () -> Bool

    func makeNSView(context: Context) -> BridgeView {
        let view = BridgeView()
        view.onFallbackPaste = onFallbackPaste
        view.onFallbackCopy = onFallbackCopy
        return view
    }

    func updateNSView(_ nsView: BridgeView, context: Context) {
        nsView.onFallbackPaste = onFallbackPaste
        nsView.onFallbackCopy = onFallbackCopy
    }

    static func dismantleNSView(_ nsView: BridgeView, coordinator: ()) {
        nsView.teardownMonitor()
    }

    final class BridgeView: NSView {
        var onFallbackPaste: ((String) -> Bool)?
        var onFallbackCopy: (() -> Bool)?
        nonisolated(unsafe) private var keyMonitor: Any?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            teardownMonitor()
            guard let hostWindow = window else { return }

            // Popover windows on macOS often stay non-key until explicitly activated.
            let isPopover = String(describing: type(of: hostWindow)).contains("Popover")
            if isPopover {
                DispatchQueue.main.async { [weak hostWindow] in
                    hostWindow?.makeKey()
                }
            }

            keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
                guard let self, let currentWindow = self.window, event.window === currentWindow else {
                    return event
                }
                let mods = event.modifierFlags.intersection([.command, .control, .option, .shift])
                guard mods == .command, let key = event.charactersIgnoringModifiers?.lowercased() else {
                    return event
                }

                // Restrict to popover windows or when focus is inside the Drusio view subtree.
                let windowIsPopover = String(describing: type(of: currentWindow)).contains("Popover")
                let focusInAssistant: Bool = {
                    guard let responderView = currentWindow.firstResponder as? NSView,
                          let root = self.superview
                    else { return false }
                    return responderView.isDescendant(of: root)
                }()
                guard windowIsPopover || focusInAssistant else { return event }

                switch key {
                case "v":
                    if NSApp.sendAction(#selector(NSText.paste(_:)), to: nil, from: nil) {
                        return nil
                    }
                    if let str = NSPasteboard.general.string(forType: .string),
                       self.onFallbackPaste?(str) == true {
                        return nil
                    }
                    return event

                case "c":
                    if NSApp.sendAction(#selector(NSText.copy(_:)), to: nil, from: nil) {
                        return nil
                    }
                    if self.onFallbackCopy?() == true {
                        return nil
                    }
                    return event

                case "x":
                    return NSApp.sendAction(#selector(NSText.cut(_:)), to: nil, from: nil) ? nil : event

                case "a":
                    return NSApp.sendAction(#selector(NSText.selectAll(_:)), to: nil, from: nil) ? nil : event

                case "z":
                    return NSApp.sendAction(Selector(("undo:")), to: nil, from: nil) ? nil : event

                default:
                    return event
                }
            }
        }

        func teardownMonitor() {
            if let monitor = keyMonitor {
                NSEvent.removeMonitor(monitor)
                keyMonitor = nil
            }
        }

        deinit {
            if let monitor = keyMonitor {
                NSEvent.removeMonitor(monitor)
            }
        }
    }
}

// MARK: - Detachable Window

/// The Assistant chat in its own floating window, sharing the same `AssistantSession` as the
/// bottom panel (mirroring `ConsoleWindow`).
struct AssistantWindow: View {
    static let id = "assistant"

    @Environment(AssistantSession.self) private var assistantSession
    @Environment(\.dismissWindow) private var dismissWindow
    @AppStorage("ui.showDrusioAvatar") private var showDrusioAvatar = true

    var body: some View {
        Group {
            if assistantSession.isDetached {
                AssistantView(session: assistantSession)
            } else {
                Color.clear
            }
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button {
                    showDrusioAvatar = true
                    dismissWindow(id: Self.id)
                } label: {
                    Label("Return to Drusio Bubble", systemImage: "sparkles")
                }
                .help("Close this window and show the floating Drusio avatar in the main window")
            }
        }
        .onAppear {
            assistantSession.isDetached = true
            assistantSession.onChatOpened()
        }
        .onDisappear {
            assistantSession.isDetached = false
        }
    }
}
