// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import Foundation
import Observation
import UniformTypeIdentifiers

/// One chat bubble in the Druse Assistant conversation.
struct AssistantChatMessage: Identifiable, Sendable {
    enum Role: Sendable {
        case user
        case assistant
        case error
    }

    let id = UUID()
    let timestamp = Date()
    let role: Role
    var text: String
    var structured: AssistantStructuredResponse?
    var validation: AssistantScriptValidation?
    var routedTopics: [AssistantDocTopic] = []
    var usedDeciderModel: Bool = false
    var routingSeconds: Double?
    var generationSeconds: Double?
    var generatedTokens: Int?
    var modelBadge: String?
    var rawJSON: String?
}

/// Shared observable state for the Druse AI Assistant (bottom panel tab and detachable window).
/// Created once by `DruseApp` so chat history and loaded MLX models persist across panel toggles.
@Observable
@MainActor
final class AssistantSession {
    static let modelPresetDefaultsKey = "assistant.modelPreset"
    static let includeWorkspaceDefaultsKey = "assistant.includeWorkspaceContext"
    static let autoPreloadDefaultsKey = "assistant.autoPreloadOnOpen"
    static let autoDownloadOnLaunchDefaultsKey = "assistant.autoDownloadPackagesOnLaunch"
    static let responseBackendDefaultsKey = "assistant.responseBackend"
    static let apiProviderDefaultsKey = "assistant.apiProvider"
    static let apiCustomBaseURLDefaultsKey = "assistant.apiCustomBaseURL"
    static let apiModelNameDefaultsKey = "assistant.apiModelName"
    static let openRouterFreeFallbackDefaultsKey = "assistant.openRouterFreeFallback"

    private(set) var messages: [AssistantChatMessage] = []
    private(set) var engineState: AssistantEngineState = .unloaded {
        didSet {
            if engineState.isReady, !oldValue.isReady { react(.greeting) }
        }
    }
    private(set) var isGenerating = false
    @ObservationIgnored private var generationID: Int = 0
    /// Live phase text while answering ("Routing help sheets with ColBERT-350M…", "Generating JSON…").
    private(set) var activePhaseText: String?
    /// Live JSON preview length / partial answer while streaming.
    private(set) var streamingPreview: String = ""

    /// First-launch background package download state (downloads weights to disk without using GPU RAM).
    private(set) var isDownloadingPackages = false
    private(set) var packageDownloadProgress: Double = 0
    private(set) var packageDownloadLabel: String?
    private var didCheckLaunchDownload = false

    /// The avatar's short-lived reaction to an outcome (or a preview), until `react` lets it lapse.
    private var reaction: AssistantExpression?
    /// The avatar's act for the documentation the current question was routed to.
    private var topicExpression: AssistantExpression?

    /// Live status of OpenRouter `:free` models verified for $0 pricing & liveness on launch.
    private(set) var openRouterFreeProbe: OpenRouterFreeProbeResult?
    private(set) var isProbingFreeModels = false

    /// Draft text preserved across hiding/showing the bottom panel.
    var draftInput: String = ""

    /// True while Drusio is shown in its own detached window (`AssistantWindow`).
    var isDetached = false

    /// True when the required local MLX packages are already on disk (help index only when
    /// an external API is active and healthy).
    var hasAllPackagesCached: Bool {
        let routerCached = AssistantModelStorage.isCachedLocally(AssistantModelPreset.routerModelID)
        if isExternalAPICurrentlyActive {
            return routerCached
        }
        return routerCached && AssistantModelStorage.isCachedLocally(selectedPreset.rawValue)
    }

    var isUsingExternalAPI: Bool {
        responseBackend == .externalAPI
    }

    var isUsingOpenRouterFreeFallback: Bool {
        isUsingExternalAPI && apiProvider == .openRouter && useOpenRouterFreeFallback
    }

    /// True when requests should route to the external API right now (becomes false when
    /// OpenRouter free auto-mode detects offline status or unavailable/paid free models so
    /// Drusio falls back seamlessly to the local Apple Silicon MLX model).
    var isExternalAPICurrentlyActive: Bool {
        guard isUsingExternalAPI else { return false }
        if isUsingOpenRouterFreeFallback {
            if let probe = openRouterFreeProbe {
                if !probe.isOnline { return false }
                if probe.authError == nil && probe.prioritizedModels.isEmpty { return false }
            }
            return !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        return true
    }

    var externalAPIConfig: AssistantExternalAPIConfig {
        AssistantExternalAPIConfig(
            provider: apiProvider,
            customBaseURL: apiCustomBaseURL,
            apiKey: apiKey,
            modelName: apiModelName,
            useOpenRouterFreeFallback: apiProvider == .openRouter && useOpenRouterFreeFallback,
            fallbackModels: openRouterFreeProbe?.prioritizedModels ?? OpenRouterFreeCatalog.fallbackModels
        )
    }

    /// Config passed to the engine (`nil` means use local Apple Silicon MLX).
    var effectiveExternalAPIConfig: AssistantExternalAPIConfig? {
        isExternalAPICurrentlyActive ? externalAPIConfig : nil
    }

    /// Short badge displayed in the Drusio chat header and message metadata.
    var activeModelBadge: String {
        if let ext = effectiveExternalAPIConfig {
            return ext.shortBadge
        }
        return selectedPreset.shortBadge
    }

    /// Human-readable status line for Settings and the Drusio chat header.
    var activeEngineStatusText: String {
        if isUsingExternalAPI {
            if isProbingFreeModels {
                return "Checking free OpenRouter models…"
            }
            if isUsingOpenRouterFreeFallback, let probe = openRouterFreeProbe, !isExternalAPICurrentlyActive {
                return probe.statusSummary
            }
            switch engineState {
            case .loadingRouter, .indexingSheets:
                return engineState.statusText
            case .failed(let message):
                return message
            case .ready(_, let routerLoaded):
                if let err = externalAPIConfig.validationError {
                    return err
                }
                if isUsingOpenRouterFreeFallback, let probe = openRouterFreeProbe {
                    return probe.statusSummary
                }
                return routerLoaded
                    ? "Ready · \(apiProvider.displayName)"
                    : "Ready · \(apiProvider.displayName) (keyword help search)"
            case .unloaded, .loadingResponseModel, .warmingGrammar:
                if let err = externalAPIConfig.validationError {
                    return err
                }
                if isUsingOpenRouterFreeFallback, let probe = openRouterFreeProbe {
                    return probe.statusSummary
                }
                return "Ready · \(apiProvider.displayName)"
            }
        }
        return engineState.statusText
    }

    var responseBackend: AssistantResponseBackend {
        didSet {
            UserDefaults.standard.set(responseBackend.rawValue, forKey: Self.responseBackendDefaultsKey)
            guard oldValue != responseBackend else { return }
            preloadTask?.cancel()
            if responseBackend == .externalAPI {
                Task { [weak self] in
                    guard let self else { return }
                    await self.engine.unloadLocalLLM()
                    self.syncExternalAPIState()
                    if self.isUsingOpenRouterFreeFallback,
                       !self.apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    {
                        self.probeOpenRouterFreeModelsNow()
                    }
                }
            } else {
                if case .ready(let loadedID, _) = engineState, loadedID.hasPrefix("api:") {
                    engineState = .unloaded
                } else if case .failed = engineState {
                    engineState = .unloaded
                }
            }
        }
    }

    var apiProvider: AssistantAPIProvider {
        didSet {
            UserDefaults.standard.set(apiProvider.rawValue, forKey: Self.apiProviderDefaultsKey)
            if isUsingExternalAPI {
                syncExternalAPIState()
                if isUsingOpenRouterFreeFallback,
                   !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                {
                    probeOpenRouterFreeModelsNow()
                }
            }
        }
    }

    var useOpenRouterFreeFallback: Bool {
        didSet {
            UserDefaults.standard.set(useOpenRouterFreeFallback, forKey: Self.openRouterFreeFallbackDefaultsKey)
            if isUsingExternalAPI {
                syncExternalAPIState()
                if isUsingOpenRouterFreeFallback,
                   !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                {
                    probeOpenRouterFreeModelsNow()
                }
            }
        }
    }

    var apiCustomBaseURL: String {
        didSet {
            UserDefaults.standard.set(apiCustomBaseURL, forKey: Self.apiCustomBaseURLDefaultsKey)
            if isUsingExternalAPI { syncExternalAPIState() }
        }
    }

    var apiModelName: String {
        didSet {
            UserDefaults.standard.set(apiModelName, forKey: Self.apiModelNameDefaultsKey)
            if isUsingExternalAPI { syncExternalAPIState() }
        }
    }

    var apiKey: String {
        didSet {
            AssistantAPIKeyStore.save(apiKey)
            openRouterFreeProbe = nil
            if isUsingExternalAPI { syncExternalAPIState() }
        }
    }

    var selectedPreset: AssistantModelPreset {
        didSet {
            UserDefaults.standard.set(selectedPreset.rawValue, forKey: Self.modelPresetDefaultsKey)
            if oldValue != selectedPreset, !isUsingExternalAPI, engineState.isReady || engineState.isLoading {
                preloadTask?.cancel()
                preload(force: true)
            }
        }
    }

    var includeWorkspaceContext: Bool {
        didSet {
            UserDefaults.standard.set(includeWorkspaceContext, forKey: Self.includeWorkspaceDefaultsKey)
        }
    }

    var autoPreloadOnOpen: Bool {
        didSet {
            UserDefaults.standard.set(autoPreloadOnOpen, forKey: Self.autoPreloadDefaultsKey)
        }
    }

    var autoDownloadPackagesOnLaunch: Bool {
        didSet {
            UserDefaults.standard.set(autoDownloadPackagesOnLaunch, forKey: Self.autoDownloadOnLaunchDefaultsKey)
        }
    }

    @ObservationIgnored private let engine = MLXAssistantEngine()
    @ObservationIgnored private weak var viewModel: AppViewModel?
    @ObservationIgnored private weak var consoleSession: ConsoleSession?
    @ObservationIgnored private var packageDownloadTask: Task<Void, Never>?
    @ObservationIgnored private var preloadTask: Task<Void, Never>?
    @ObservationIgnored private var generationTask: Task<Void, Never>?
    @ObservationIgnored private var reactionTask: Task<Void, Never>?
    @ObservationIgnored private var freeProbeTask: Task<Void, Never>?

    init(viewModel: AppViewModel, consoleSession: ConsoleSession) {
        self.viewModel = viewModel
        self.consoleSession = consoleSession

        let savedRaw = UserDefaults.standard.string(forKey: Self.modelPresetDefaultsKey)
        self.selectedPreset = AssistantModelPreset.resolve(savedRawValue: savedRaw)
            ?? .recommendedForCurrentHardware

        let savedBackend = UserDefaults.standard.string(forKey: Self.responseBackendDefaultsKey)
        self.responseBackend = savedBackend.flatMap(AssistantResponseBackend.init(rawValue:)) ?? .localMLX

        let savedProvider = UserDefaults.standard.string(forKey: Self.apiProviderDefaultsKey)
        self.apiProvider = savedProvider.flatMap(AssistantAPIProvider.init(rawValue:)) ?? .openRouter

        self.apiCustomBaseURL = UserDefaults.standard.string(forKey: Self.apiCustomBaseURLDefaultsKey) ?? ""
        let savedModelName = UserDefaults.standard.string(forKey: Self.apiModelNameDefaultsKey) ?? ""
        self.apiModelName = savedModelName
        self.apiKey = AssistantAPIKeyStore.load()
        if UserDefaults.standard.object(forKey: Self.openRouterFreeFallbackDefaultsKey) == nil {
            self.useOpenRouterFreeFallback = savedModelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        } else {
            self.useOpenRouterFreeFallback = UserDefaults.standard.bool(forKey: Self.openRouterFreeFallbackDefaultsKey)
        }

        if UserDefaults.standard.object(forKey: Self.includeWorkspaceDefaultsKey) == nil {
            self.includeWorkspaceContext = true
        } else {
            self.includeWorkspaceContext = UserDefaults.standard.bool(forKey: Self.includeWorkspaceDefaultsKey)
        }

        if UserDefaults.standard.object(forKey: Self.autoPreloadDefaultsKey) == nil {
            self.autoPreloadOnOpen = true
        } else {
            self.autoPreloadOnOpen = UserDefaults.standard.bool(forKey: Self.autoPreloadDefaultsKey)
        }

        if UserDefaults.standard.object(forKey: Self.autoDownloadOnLaunchDefaultsKey) == nil {
            self.autoDownloadPackagesOnLaunch = true
        } else {
            self.autoDownloadPackagesOnLaunch = UserDefaults.standard.bool(forKey: Self.autoDownloadOnLaunchDefaultsKey)
        }
    }

    // MARK: - First-Launch Package Download ("Downloading packages")

    /// Triggered once when Druse opens: downloads Drusio's required MLX model packages to disk
    /// in the background (with zero GPU memory used) if they are not already cached locally, and
    /// verifies OpenRouter `:free` model pricing/availability when OpenRouter free mode is active.
    func startFirstLaunchPackageDownloadIfNeeded() {
        guard !didCheckLaunchDownload else { return }
        didCheckLaunchDownload = true
        if isUsingOpenRouterFreeFallback,
           !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            probeOpenRouterFreeModelsNow()
        }
        guard autoDownloadPackagesOnLaunch, !hasAllPackagesCached else { return }
        downloadPackagesNow()
    }

    /// Checks Internet reachability, confirms $0 pricing on OpenRouter's live catalog, and probes
    /// the curated free fallback chain (`z-ai/glm-5.3:free` → `nvidia/nemotron-3.5-lightning:free`
    /// → `liquid/lfm-3-1.7b:free`). Falls back automatically to local MLX if offline or down.
    func probeOpenRouterFreeModelsNow() {
        let key = apiKey
        freeProbeTask?.cancel()
        isProbingFreeModels = true
        freeProbeTask = Task { [weak self] in
            guard let self else { return }
            let result = await AssistantExternalAPIClient.probeOpenRouterFreeModels(apiKey: key)
            guard !Task.isCancelled else { return }
            self.openRouterFreeProbe = result
            self.isProbingFreeModels = false
            self.syncExternalAPIState()
            if result.hasHealthyFreeModel, let selected = result.selectedModel {
                ActivityLog.shared.info(
                    "[Drusio] OpenRouter free model verified: \(selected)",
                    category: .network
                )
            } else if !result.isOnline {
                ActivityLog.shared.info(
                    "[Drusio] Offline — falling back to local Apple Silicon model.",
                    category: .network
                )
            } else if let authErr = result.authError {
                ActivityLog.shared.warn("[Drusio] OpenRouter auth error: \(authErr)", category: .network)
            } else {
                ActivityLog.shared.info(
                    "[Drusio] OpenRouter free models unavailable — falling back to local Apple Silicon model.",
                    category: .network
                )
            }
        }
    }

    func downloadPackagesNow() {
        guard !isDownloadingPackages, !hasAllPackagesCached else { return }
        let preset = selectedPreset
        let includeResponseModel = !isExternalAPICurrentlyActive
        let logLabel = includeResponseModel ? preset.displayName : "Help Index"
        isDownloadingPackages = true
        packageDownloadProgress = 0
        packageDownloadLabel = "Downloading Drusio packages…"
        ActivityLog.shared.info("[Drusio] Downloading packages (\(logLabel))…", category: .network)

        packageDownloadTask?.cancel()
        packageDownloadTask = Task { [weak self] in
            guard let self else { return }
            defer {
                self.isDownloadingPackages = false
                self.packageDownloadLabel = nil
            }
            do {
                try await self.engine.downloadPackages(
                    preset: preset,
                    includeResponseModel: includeResponseModel
                ) { [weak self] fraction, label in
                    Task { @MainActor in
                        self?.packageDownloadProgress = fraction
                        self?.packageDownloadLabel = label
                    }
                }
                self.packageDownloadProgress = 1.0
                ActivityLog.shared.success("[Drusio] Packages ready (\(logLabel)).", category: .system)
                self.react(.greeting)
            } catch is CancellationError {
                ActivityLog.shared.info("[Drusio] Package download paused.", category: .network)
            } catch {
                ActivityLog.shared.warn("[Drusio] Package download failed: \(error.localizedDescription)", category: .network)
            }
        }
    }

    func cancelPackageDownload() {
        packageDownloadTask?.cancel()
        isDownloadingPackages = false
        packageDownloadLabel = nil
    }

    // MARK: - Lifecycle (Auto-load on chat open)

    /// Called when the Assistant chat surface opens. Preloads the response model and ColBERT-350M router
    /// immediately on a background executor so the first question responds without waiting.
    func onChatOpened() {
        guard autoPreloadOnOpen else { return }
        preload(force: false)
    }

    func preload(force: Bool) {
        let externalConfig = effectiveExternalAPIConfig
        let targetID = externalConfig.map(MLXAssistantEngine.externalModelStateID(for:)) ?? selectedPreset.rawValue
        if !force {
            if case .ready(let loadedID, _) = engineState, loadedID == targetID {
                return
            }
            if engineState.isLoading { return }
        }
        preloadTask?.cancel()
        let preset = selectedPreset
        let activeDownload = packageDownloadTask
        preloadTask = Task { [weak self] in
            guard let self else { return }
            if let activeDownload {
                await activeDownload.value
            }
            guard !Task.isCancelled else { return }
            do {
                try await self.engine.preload(
                    preset: preset,
                    externalAPIConfig: externalConfig
                ) { [weak self] state in
                    Task { @MainActor in
                        self?.engineState = state
                    }
                }
            } catch is CancellationError {
                // Ignored when switching presets or unloading
            } catch {
                self.engineState = .failed(error.localizedDescription)
            }
        }
    }

    func testExternalAPIConnection() async throws -> AssistantExternalAPITestResult {
        if isUsingOpenRouterFreeFallback {
            let result = await AssistantExternalAPIClient.probeOpenRouterFreeModels(apiKey: apiKey)
            openRouterFreeProbe = result
            syncExternalAPIState()
            if !result.isOnline {
                throw DruseAssistantError.externalAPIInvalidResponse("No Internet connection — Drusio will use the local model.")
            }
            if let authErr = result.authError {
                throw DruseAssistantError.externalAPIRequestFailed(statusCode: 401, message: authErr)
            }
            guard let model = result.selectedModel else {
                throw DruseAssistantError.externalAPIInvalidResponse(
                    result.confirmedFreeModels.isEmpty
                        ? "None of the fallback models are currently $0 on OpenRouter — falling back to local MLX."
                        : "All free fallback models are currently unavailable — falling back to local MLX."
                )
            }
            return AssistantExternalAPITestResult(model: model, latencySeconds: 0)
        }
        return try await AssistantExternalAPIClient.testConnection(config: externalAPIConfig)
    }

    private func syncExternalAPIState() {
        if isUsingOpenRouterFreeFallback, !isExternalAPICurrentlyActive {
            if case .ready(let loadedID, _) = engineState, loadedID.hasPrefix("api:") {
                engineState = .unloaded
            }
            return
        }
        let config = externalAPIConfig
        if let err = config.validationError {
            if case .loadingRouter = engineState { return }
            if case .indexingSheets = engineState { return }
            engineState = .failed(err)
        } else {
            let routerLoaded: Bool
            if case .ready(_, let loaded) = engineState {
                routerLoaded = loaded
            } else {
                routerLoaded = false
            }
            if case .loadingRouter = engineState { return }
            if case .indexingSheets = engineState { return }
            engineState = .ready(
                modelID: MLXAssistantEngine.externalModelStateID(for: config),
                routerLoaded: routerLoaded
            )
        }
    }

    func unloadModels() {
        generationTask?.cancel()
        preloadTask?.cancel()
        isGenerating = false
        activePhaseText = nil
        streamingPreview = ""
        Task {
            await engine.unload()
            engineState = .unloaded
        }
    }

    // MARK: - Avatar

    /// What the 3D avatar shows. While answering it thinks until the first token streams (folded up
    /// if `foldsWhenThinking`), then writes; otherwise it follows the engine's state (asleep while
    /// unloaded, listening while a draft is being typed). A `lively` avatar also acts out the routed
    /// topic and reacts to how each answer turned out.
    func expression(lively: Bool, foldsWhenThinking: Bool) -> AssistantExpression {
        if isGenerating {
            if streamingPreview.isEmpty { return foldsWhenThinking ? .concentrating : .thinking }
            return lively ? topicExpression ?? .writing : .writing
        }
        if isDownloadingPackages { return .waking }
        if lively, let reaction { return reaction }
        switch engineState {
        case .unloaded: return draftInput.isEmpty ? .idle : .listening
        case .loadingRouter, .indexingSheets, .loadingResponseModel, .warmingGrammar: return .waking
        case .failed: return .dismayed
        case .ready: return draftInput.isEmpty ? .idle : .listening
        }
    }

    /// Drusio's one-line status or suggestion for the next step, from what the workspace holds.
    var hint: String? {
        if isDownloadingPackages {
            let pct = Int((packageDownloadProgress * 100).rounded())
            return pct > 0
                ? "Downloading Drusio packages (\(pct)%)…"
                : "Downloading Drusio packages…"
        }
        guard let vm = viewModel else { return nil }
        if vm.molecules.protein == nil {
            return "Hi, I'm Drusio! Need a structure? Ask me how to fetch or import one."
        }
        if !vm.molecules.proteinPrepared {
            return "Your protein is not prepared yet. Ask Drusio which options fit."
        }
        if vm.docking.detectedPockets.isEmpty {
            return "Next: the binding site. Ask Drusio how to find the pocket."
        }
        if vm.molecules.ligand == nil, vm.ligandDB.entries.isEmpty {
            return "Add a ligand to dock. Drusio can explain import and preparation."
        }
        if vm.docking.dockingResults.isEmpty {
            return "Ready to dock. Ask Drusio for a docking script."
        }
        return "Docking finished. Ask Drusio to interpret the poses."
    }

    /// Plays `expression` once, then lets the avatar return to what the session's state calls for.
    private func react(_ expression: AssistantExpression) {
        reactionTask?.cancel()
        reaction = expression
        reactionTask = Task { [weak self] in
            try? await Task.sleep(for: expression.playDuration)
            guard !Task.isCancelled else { return }
            self?.reaction = nil
        }
    }

    // MARK: - Asking & Streaming

    func sendDraft() {
        let prompt = draftInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !isGenerating else { return }
        draftInput = ""
        ask(prompt)
    }

    func ask(_ question: String) {
        let trimmed = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isGenerating else { return }

        let priorHistory = buildHistoryTurns()
        messages.append(AssistantChatMessage(role: .user, text: trimmed))

        isGenerating = true
        activePhaseText = "Searching Druse help sheets…"
        streamingPreview = ""
        topicExpression = nil

        let workspaceSummary = includeWorkspaceContext ? buildWorkspaceSummary() : nil
        let preset = selectedPreset
        let externalConfig = effectiveExternalAPIConfig

        generationID &+= 1
        let runID = generationID
        generationTask?.cancel()
        generationTask = Task { [weak self] in
            guard let self else { return }
            defer {
                if self.generationID == runID {
                    self.isGenerating = false
                    self.activePhaseText = nil
                    self.streamingPreview = ""
                }
            }
            do {
                // Ensure launch probe has run once if in OpenRouter free fallback mode
                var resolvedExternalConfig = externalConfig
                if self.isUsingOpenRouterFreeFallback,
                   self.openRouterFreeProbe == nil,
                   !self.apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                {
                    self.activePhaseText = "Checking free OpenRouter models…"
                    let probe = await AssistantExternalAPIClient.probeOpenRouterFreeModels(apiKey: self.apiKey)
                    guard !Task.isCancelled, self.generationID == runID else { return }
                    self.openRouterFreeProbe = probe
                    self.syncExternalAPIState()
                    resolvedExternalConfig = self.effectiveExternalAPIConfig
                }

                let result = try await self.engine.ask(
                    question: trimmed,
                    history: priorHistory,
                    workspaceSummary: workspaceSummary,
                    preset: preset,
                    externalAPIConfig: resolvedExternalConfig,
                    onState: { [weak self] state in
                        Task { @MainActor in
                            guard let self, self.generationID == runID else { return }
                            self.engineState = state
                        }
                    },
                    onEvent: { [weak self] event in
                        Task { @MainActor in
                            guard let self, self.generationID == runID else { return }
                            switch event {
                            case .routing:
                                self.activePhaseText = "Searching Druse help sheets…"
                            case .routed(let decision):
                                let names = decision.selectedTopics.map(\.title).joined(separator: ", ")
                                self.activePhaseText = "Writing answer (\(names))…"
                                self.topicExpression = decision.selectedTopics.first
                                    .flatMap { AssistantExpression(topicID: $0.id) }
                            case .fetchingMoreDocs(let query):
                                self.activePhaseText = "Looking up \(query)…"
                                self.streamingPreview = ""
                            case .generating:
                                self.activePhaseText = "Writing answer…"
                            case .tokenDelta(let delta):
                                self.streamingPreview += delta
                            }
                        }
                    }
                )
                guard !Task.isCancelled, self.generationID == runID else { return }

                let validation: AssistantScriptValidation? = result.response.commands.isEmpty
                    ? nil
                    : AssistantScriptValidator.validate(commands: result.response.commands)

                let actualBadge = result.modelID == preset.rawValue
                    ? preset.shortBadge
                    : AssistantExternalAPIConfig.shortBadge(for: result.modelID)

                let reply = AssistantChatMessage(
                    role: .assistant,
                    text: result.response.answer,
                    structured: result.response,
                    validation: validation,
                    routedTopics: result.routing.selectedTopics,
                    usedDeciderModel: result.routing.usedDeciderModel,
                    routingSeconds: result.routing.routingSeconds,
                    generationSeconds: result.generationSeconds,
                    generatedTokens: result.generatedTokens,
                    modelBadge: actualBadge,
                    rawJSON: result.rawJSON
                )
                self.messages.append(reply)
                self.react(validation.map { $0.isValid ? .proud : .doubtful } ?? .happy)
            } catch is CancellationError {
                // User cancelled
            } catch {
                guard self.generationID == runID else { return }
                self.messages.append(AssistantChatMessage(
                    role: .error,
                    text: error.localizedDescription
                ))
                self.react(.dismayed)
            }
        }
    }

    func cancelGeneration() {
        if isGenerating { react(.startled) }
        generationID &+= 1
        generationTask?.cancel()
        isGenerating = false
        activePhaseText = nil
        streamingPreview = ""
    }

    func clearConversation() {
        cancelGeneration()
        messages.removeAll()
    }

    // MARK: - Actions on Generated Scripts

    /// Runs the generated DruseScript commands directly in the app's `ConsoleSession`.
    func runScriptInTerminal(_ script: String, onOpenTerminal: () -> Void) {
        guard let consoleSession else { return }
        onOpenTerminal()
        Task {
            await consoleSession.submit(script)
        }
    }

    /// Saves a generated DruseScript to a `.druse` file chosen by the user.
    func saveScriptToFile(_ script: String) {
        let panel = NSSavePanel()
        panel.title = "Save DruseScript"
        panel.allowedContentTypes = [UTType(filenameExtension: "druse") ?? .plainText]
        panel.nameFieldStringValue = "assistant_workflow.druse"
        panel.canCreateDirectories = true
        panel.begin { response in
            guard response == .OK, let url = panel.url else { return }
            try? (script + "\n").write(to: url, atomically: true, encoding: .utf8)
        }
    }

    // MARK: - Helpers

    private func buildHistoryTurns() -> [AssistantHistoryTurn] {
        messages.compactMap { msg in
            switch msg.role {
            case .user:
                return AssistantHistoryTurn(role: .user, content: msg.text)
            case .assistant:
                if let s = msg.structured, !s.commands.isEmpty {
                    return AssistantHistoryTurn(
                        role: .assistant,
                        content: "\(s.answer)\nScript:\n\(s.runnableScript)"
                    )
                }
                return AssistantHistoryTurn(role: .assistant, content: msg.text)
            case .error:
                return nil
            }
        }
    }

    private func buildWorkspaceSummary() -> String? {
        guard let vm = viewModel else { return nil }
        var lines: [String] = []
        if let protein = vm.molecules.protein {
            let chains = protein.chainIDs.joined(separator: ",")
            let prepLabel = vm.molecules.proteinPrepared ? "prepared" : "unprepared"
            lines.append("Loaded protein: \(protein.name) (\(protein.atomCount) atoms, chains: \(chains), \(prepLabel))")
        } else {
            lines.append("Loaded protein: none")
        }
        if let lig = vm.molecules.ligand {
            let smi = lig.smiles.map { " SMILES=\($0)" } ?? ""
            lines.append("Active ligand: \(lig.name)\(smi)")
        } else {
            lines.append("Active ligand: none")
        }
        let dbCount = vm.ligandDB.entries.count
        if dbCount > 0 {
            lines.append("Ligand Database entries: \(dbCount)")
        }
        if !vm.docking.detectedPockets.isEmpty {
            lines.append("Detected pockets: \(vm.docking.detectedPockets.count)")
        }
        if !vm.docking.dockingResults.isEmpty {
            let best = vm.docking.dockingResults.first?.energy ?? 0
            lines.append("Docking results: \(vm.docking.dockingResults.count) poses (best: \(String(format: "%.2f", best)) kcal/mol)")
        }
        return lines.joined(separator: "\n")
    }

    // MARK: - Post-Analysis 2F: Pose Diagnosis & Lead-Opt Suggestion Prompt

    /// Collect structured energy hotspots, BUPA findings, PLIF contacts and 3D exit vectors
    /// for the active pose and ask the local MLX Assistant for medicinal-chemistry guidance
    /// plus runnable `leadopt` DruseScript commands.
    func diagnoseActivePoseAndSuggestEdits() {
        guard let vm = viewModel, !isGenerating else { return }
        let poseIdx = vm.docking.activePoseIndex
        guard let breakdown = vm.analyzePoseEnergyBreakdown(pose: poseIdx) else { return }

        let topStab = breakdown.topStabilizingResidues.prefix(5)
            .map { "\($0.displayLabel) (\(String(format: "%+.2f", $0.total)))" }
            .joined(separator: ", ")
        let topDestab = breakdown.topDestabilizingResidues.prefix(3)
            .map { "\($0.displayLabel) (\(String(format: "%+.2f", $0.total)))" }
            .joined(separator: ", ")
        let bupaText = breakdown.bupas.prefix(5)
            .map { "\($0.side.rawValue) \($0.label) [\($0.role.rawValue), \(Int($0.buriedness * 100))% buried]" }
            .joined(separator: "; ")

        vm.refreshLeadOptExitVectors()
        let openVectors = vm.leadOpt.exitVectors.filter { $0.clearanceClass != .blocked }.prefix(5)
            .map { "site \($0.id + 1) (\($0.atomLabel), \(String(format: "%.1f", $0.clearanceAngstrom)) Å, \($0.polarityLabel))" }
            .joined(separator: "; ")

        let comp = breakdown.complementarity
        let prompt = """
        Diagnose \(breakdown.poseLabel) and suggest concrete Lead Optimization edits in DruseScript:
        - Stabilizing residues (kcal/mol): \(topStab.isEmpty ? "none" : topStab)
        - Destabilizing residues: \(topDestab.isEmpty ? "none" : topDestab)
        - BUPA (buried unsatisfied polar atoms): \(bupaText.isEmpty ? "none" : bupaText)
        - Pocket fit: ΔSASA \(String(format: "%.0f", comp.deltaSASA)) Å² (\(Int(comp.buriedFraction * 100))% buried), shape fit \(Int(comp.shapeComplementarity * 100))%, unfilled cavity \(String(format: "%.0f", comp.unfilledSubpocketVolume)) Å³
        - Open 3D exit vectors: \(openVectors.isEmpty ? "not computed" : openVectors)
        Explain what limits affinity or selectivity and give a short runnable `leadopt` command sequence.
        """
        ask(prompt)
    }
}
