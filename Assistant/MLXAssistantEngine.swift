// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Accelerate
import Foundation
import HuggingFace
import MLX
import MLXEmbedders
import MLXGuidedGeneration
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

/// Lifecycle state of the native MLX Assistant engine.
enum AssistantEngineState: Sendable, Equatable {
    case unloaded
    case loadingRouter(progress: Double, detail: String)
    case indexingSheets(progress: Double)
    case loadingResponseModel(modelName: String, progress: Double, detail: String)
    case warmingGrammar
    case ready(modelID: String, routerLoaded: Bool)
    case failed(String)

    var isLoading: Bool {
        switch self {
        case .loadingRouter, .indexingSheets, .loadingResponseModel, .warmingGrammar: true
        default: false
        }
    }

    var isReady: Bool {
        if case .ready = self { return true }
        return false
    }

    var statusText: String {
        switch self {
        case .unloaded:
            "Idle — loads when Drusio opens"
        case .loadingRouter(let progress, let detail):
            progress > 0 && progress < 1
                ? "\(detail) (\(Int(progress * 100))%)"
                : detail
        case .indexingSheets(let progress):
            "Indexing Druse help sheets (\(Int(progress * 100))%)…"
        case .loadingResponseModel(let name, let progress, let detail):
            progress > 0 && progress < 1
                ? "\(detail) · Drusio \(name) (\(Int(progress * 100))%)"
                : "\(detail) · Drusio \(name)…"
        case .warmingGrammar:
            "Preparing Drusio…"
        case .ready:
            "Ready"
        case .failed(let message):
            "Error: \(message)"
        }
    }
}

/// Progress updates emitted while answering a user question.
enum AssistantGenerationEvent: Sendable {
    case routing
    case routed(AssistantRoutingDecision)
    case fetchingMoreDocs(query: String)
    case generating
    case tokenDelta(String)
}

/// Complete result of an Assistant turn.
struct AssistantTurnResult: Sendable {
    let response: AssistantStructuredResponse
    let routing: AssistantRoutingDecision
    let generationSeconds: Double
    let generatedTokens: Int
    let modelID: String
    let rawJSON: String
}

/// Compact prior conversation turn passed into the LLM prompt.
struct AssistantHistoryTurn: Sendable {
    let role: Role
    let content: String

    enum Role: Sendable {
        case user
        case assistant
    }
}

/// Pre-encoded L2-normalized ColBERT passage matrix stored in memory and cached on disk.
private struct ColBERTPassageIndex: Codable, Sendable {
    struct Entry: Codable, Sendable {
        let topicID: String
        let text: String
        let tokenCount: Int
        let dim: Int
        /// Row-major L2-normalized float32 embeddings (`tokenCount * dim`).
        let vectors: [Float]
    }

    let digest: String
    let modelID: String
    let entries: [Entry]
}

/// Native Apple Silicon MLX inference actor powering Drusio:
///   Stage 1: `mlx-community/LFM2.5-ColBERT-350M-8bit` (`MLXEmbedders`, ~376 MB) retrieves the
///            top 4 diversified help-sheet passages (~1,400 tokens across up to 3 sheets) via
///            late-interaction MaxSim (~200 ms, cached index + multi-clause compound splitting).
///   Stage 2: Selected `MLXLLM` generates a strictly valid JSON object constrained by
///            `MLXGuidedGeneration` (XGrammar JSON Schema). If the model needs additional context,
///            it returns `kind = "need_docs"` with a concise `search_query` and Stage 1 fetches
///            2 additional passages automatically (max 1 follow-up hop).
actor MLXAssistantEngine {
    private let downloader = DruseHubDownloader()
    private var knowledgeBase: AssistantKnowledgeBase?

    private var routerContainer: EmbedderModelContainer?
    private var passageIndex: ColBERTPassageIndex?
    private var routerLoadAttempted = false

    private var llmContainer: ModelContainer?
    private var loadedModelPreset: AssistantModelPreset?

    private var grammarTokenizer: GrammarTokenizer?
    private var compiledConstraint: GrammarConstraint?
    private var finalConstraint: GrammarConstraint?

    static func externalModelStateID(for config: AssistantExternalAPIConfig) -> String {
        "api:\(config.provider.rawValue):\(config.effectivePrimaryModelName)"
    }

    /// Downloads Drusio's required MLX packages (ColBERT-350M router, plus the selected response
    /// LLM when using the local backend) to local disk without loading weights into GPU memory.
    func downloadPackages(
        preset: AssistantModelPreset,
        includeResponseModel: Bool = true,
        onProgress: @Sendable @escaping (Double, String) -> Void
    ) async throws {
        let patterns = ["*.safetensors", "*.json", "*.model", "*.tiktoken", "*.txt"]
        let routerID = AssistantModelPreset.routerModelID
        let routerCached = AssistantModelStorage.isCachedLocally(routerID)
        let llmCached = !includeResponseModel || AssistantModelStorage.isCachedLocally(preset.rawValue)

        if routerCached && llmCached {
            onProgress(1.0, "Drusio packages ready")
            return
        }

        // Weight progress roughly by file size (ColBERT 0.38 GB ~ 15%, LLM 2.0-2.4 GB ~ 85%)
        let routerWeight: Double = (!routerCached && !llmCached) ? 0.15 : (routerCached ? 0.0 : 1.0)
        let llmWeight: Double = 1.0 - routerWeight

        if !routerCached {
            onProgress(0.0, "Downloading Drusio packages…")
            _ = try await downloader.download(
                id: routerID,
                revision: nil,
                matching: patterns,
                useLatest: false,
                progressHandler: { progress in
                    let f = progress.fractionCompleted.isFinite ? min(max(progress.fractionCompleted, 0), 1) : 0
                    onProgress(f * routerWeight, "Downloading Drusio packages…")
                }
            )
            try Task.checkCancellation()
        }

        if includeResponseModel && !llmCached {
            onProgress(routerWeight, "Downloading Drusio \(preset.shortBadge)…")
            _ = try await downloader.download(
                id: preset.rawValue,
                revision: nil,
                matching: patterns,
                useLatest: false,
                progressHandler: { progress in
                    let f = progress.fractionCompleted.isFinite ? min(max(progress.fractionCompleted, 0), 1) : 0
                    onProgress(routerWeight + f * llmWeight, "Downloading Drusio packages…")
                }
            )
            try Task.checkCancellation()
        }

        onProgress(1.0, "Drusio packages ready")
    }

    /// Ensures the `LFM2.5-ColBERT-350M-8bit` router (plus its cached help-sheet index) and — when
    /// running locally — the selected MLX response LLM are loaded in unified memory.
    func preload(
        preset: AssistantModelPreset,
        externalAPIConfig: AssistantExternalAPIConfig? = nil,
        onState: @Sendable @escaping (AssistantEngineState) -> Void
    ) async throws {
        if knowledgeBase == nil {
            knowledgeBase = try AssistantKnowledgeBase.loadBundled()
        }
        guard let kb = knowledgeBase else {
            throw DruseAssistantError.documentationMissing
        }

        // Keep MLX buffer cache bounded so Druse's Metal 3D renderer & docking kernels have headroom.
        Memory.cacheLimit = 512 * 1024 * 1024

        let tokenizerLoader = #huggingFaceTokenizerLoader()

        // 1. Load local response LLM (or free it when an external API replaces the internal model)
        if externalAPIConfig != nil {
            unloadLocalLLM()
        } else if llmContainer == nil || loadedModelPreset != preset {
            unloadLocalLLM()

            let isLocal = AssistantModelStorage.isCachedLocally(preset.rawValue)
            let verb = isLocal ? "Loading from disk" : "Downloading"
            onState(.loadingResponseModel(modelName: preset.shortBadge, progress: 0, detail: verb))

            let container = try await LLMModelFactory.shared.loadContainer(
                from: downloader,
                using: tokenizerLoader,
                configuration: ModelConfiguration(id: preset.rawValue),
                useLatest: false,
                progressHandler: { progress in
                    let fraction = progress.fractionCompleted.isFinite ? progress.fractionCompleted : 0
                    onState(.loadingResponseModel(
                        modelName: preset.shortBadge,
                        progress: fraction,
                        detail: verb
                    ))
                }
            )
            try Task.checkCancellation()
            llmContainer = container
            loadedModelPreset = preset

            // Pre-warm XGrammar JSON Schema compilers (Hop 1 allows need_docs; Hop 2 forces final answer/script)
            onState(.warmingGrammar)
            let (gTok, constraint, finalC) = try await container.perform { context in
                let tokenizer = context.tokenizer
                let extracted = TokenizerVocabExtractor.extractForGrammar(from: tokenizer)
                let gTokenizer = try GrammarTokenizer(
                    vocab: extracted.vocab,
                    vocabType: extracted.vocabType,
                    eosTokenId: Int32(tokenizer.eosTokenId ?? 0)
                )
                let gConstraint = try GrammarConstraint(
                    tokenizer: gTokenizer,
                    jsonSchema: AssistantStructuredResponse.jsonSchema,
                    fastForward: true,
                    hostTokenizer: tokenizer
                )
                let gFinalConstraint = try GrammarConstraint(
                    tokenizer: gTokenizer,
                    jsonSchema: AssistantStructuredResponse.finalJsonSchema,
                    fastForward: true,
                    hostTokenizer: tokenizer
                )
                return (gTokenizer, gConstraint, gFinalConstraint)
            }
            grammarTokenizer = gTok
            compiledConstraint = constraint
            finalConstraint = finalC
        }

        // 2. Load LFM2.5-ColBERT-350M-8bit router (~376 MB) & load/build help-sheet embedding index
        if routerContainer == nil {
            routerLoadAttempted = true
            let routerID = AssistantModelPreset.routerModelID
            let isLocal = AssistantModelStorage.isCachedLocally(routerID)
            let label = isLocal ? "Loading local help index…" : "Downloading help index…"
            onState(.loadingRouter(progress: 0, detail: label))
            do {
                let embedder = try await EmbedderModelFactory.shared.loadContainer(
                    from: downloader,
                    using: tokenizerLoader,
                    configuration: ModelConfiguration(id: routerID),
                    useLatest: false,
                    progressHandler: { progress in
                        let fraction = progress.fractionCompleted.isFinite ? progress.fractionCompleted : 0
                        onState(.loadingRouter(progress: fraction, detail: label))
                    }
                )
                try Task.checkCancellation()
                routerContainer = embedder
            } catch is CancellationError {
                routerLoadAttempted = false
                throw CancellationError()
            } catch {
                // Keep response LLM / external API usable with deterministic keyword fallback if offline
                routerContainer = nil
            }
        }

        if let router = routerContainer, passageIndex == nil {
            passageIndex = try await loadOrBuildPassageIndex(
                knowledgeBase: kb,
                router: router,
                onState: onState
            )
        }

        if let apiConfig = externalAPIConfig {
            if let validationError = apiConfig.validationError {
                onState(.failed(validationError))
            } else {
                onState(.ready(
                    modelID: Self.externalModelStateID(for: apiConfig),
                    routerLoaded: routerContainer != nil && passageIndex != nil
                ))
            }
        } else {
            onState(.ready(modelID: preset.rawValue, routerLoaded: routerContainer != nil && passageIndex != nil))
        }
    }

    /// Unloads only the local response LLM (used when switching to an external API provider).
    func unloadLocalLLM() {
        llmContainer = nil
        grammarTokenizer = nil
        compiledConstraint = nil
        finalConstraint = nil
        loadedModelPreset = nil
        Memory.clearCache()
    }

    /// Unloads both models and clears the MLX Metal allocator cache to free unified memory.
    func unload() {
        llmContainer = nil
        routerContainer = nil
        passageIndex = nil
        routerLoadAttempted = false
        grammarTokenizer = nil
        compiledConstraint = nil
        finalConstraint = nil
        loadedModelPreset = nil
        Memory.clearCache()
    }

    /// Routes help sheets with `LFM2.5-ColBERT-350M-8bit`, then runs either XGrammar-constrained
    /// local MLX generation or an OpenAI-compatible external API completion.
    /// If the model emits `kind = "need_docs"` with a `search_query`, fetches missing sheet(s) from
    /// ColBERT and runs one final answer pass.
    func ask(
        question: String,
        history: [AssistantHistoryTurn],
        workspaceSummary: String?,
        preset: AssistantModelPreset,
        externalAPIConfig: AssistantExternalAPIConfig? = nil,
        onState: @Sendable @escaping (AssistantEngineState) -> Void,
        onEvent: @Sendable @escaping (AssistantGenerationEvent) -> Void
    ) async throws -> AssistantTurnResult {
        if let apiConfig = externalAPIConfig {
            if let validationError = apiConfig.validationError {
                onState(.failed(validationError))
                throw DruseAssistantError.externalAPINotConfigured(validationError)
            }
            if knowledgeBase == nil || (routerContainer == nil && !routerLoadAttempted) {
                try await preload(preset: preset, externalAPIConfig: apiConfig, onState: onState)
            }
        } else if llmContainer == nil || loadedModelPreset != preset {
            try await preload(preset: preset, externalAPIConfig: nil, onState: onState)
        }
        guard let kb = knowledgeBase else {
            throw DruseAssistantError.documentationMissing
        }
        if externalAPIConfig == nil && llmContainer == nil {
            throw DruseAssistantError.modelNotLoaded
        }

        // Hop 1: Local MLX uses top 4 short ColBERT passages (~1,400 tokens across up to 3 sheets);
        // external cloud / free API models receive up to 4 full `.md` help sheets directly.
        onEvent(.routing)
        let useFullMarkdownSheets = externalAPIConfig != nil
        let hop1 = await routeDocumentation(
            query: question,
            knowledgeBase: kb,
            excludingIndices: [],
            excludingTopicIDs: [],
            maxChunks: 4,
            maxPerSheet: useFullMarkdownSheets ? 1 : 2,
            expandClauses: true
        )
        var routing = hop1.decision
        var chunks = useFullMarkdownSheets ? [] : hop1.chunks
        try Task.checkCancellation()
        onEvent(.routed(routing))

        // Generate Hop 1 response (with automatic local MLX fallback if OpenRouter free chain fails)
        onEvent(.generating)
        var totalTokens = 0
        let genStart = ContinuousClock.now
        var activeExternalConfig = externalAPIConfig
        var usedModelID = externalAPIConfig?.effectivePrimaryModelName ?? preset.rawValue

        var passResult: (structured: AssistantStructuredResponse, rawJSON: String, tokens: Int)
        if let apiConfig = activeExternalConfig {
            do {
                let apiPass = try await runExternalAPIPass(
                    question: question,
                    history: history,
                    selectedTopics: routing.selectedTopics,
                    retrievedChunks: [],
                    workspaceSummary: workspaceSummary,
                    allowDocLookup: true,
                    config: apiConfig,
                    kb: kb,
                    onEvent: onEvent
                )
                passResult = (apiPass.structured, apiPass.rawJSON, apiPass.tokens)
                usedModelID = apiPass.usedModel
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                // In OpenRouter free fallback mode, fall back seamlessly to local Apple Silicon MLX
                // if all free models are down or connectivity dropped (except explicit auth errors).
                let isAuthError: Bool
                if case let apiErr as DruseAssistantError = error,
                   case .externalAPIRequestFailed(let code, _) = apiErr,
                   (code == 401 || code == 403)
                {
                    isAuthError = true
                } else {
                    isAuthError = false
                }
                guard apiConfig.isUsingFreeFallback, !isAuthError else {
                    throw error
                }
                activeExternalConfig = nil
                usedModelID = preset.rawValue
                if llmContainer == nil || loadedModelPreset != preset {
                    try await preload(preset: preset, externalAPIConfig: nil, onState: onState)
                }
                guard let container = llmContainer else {
                    throw error
                }
                chunks = hop1.chunks
                onEvent(.generating)
                passResult = try await runLLMPass(
                    question: question,
                    history: history,
                    selectedTopics: routing.selectedTopics,
                    retrievedChunks: chunks,
                    workspaceSummary: workspaceSummary,
                    allowDocLookup: true,
                    preset: preset,
                    container: container,
                    kb: kb,
                    onEvent: onEvent
                )
            }
        } else if let container = llmContainer {
            passResult = try await runLLMPass(
                question: question,
                history: history,
                selectedTopics: routing.selectedTopics,
                retrievedChunks: chunks,
                workspaceSummary: workspaceSummary,
                allowDocLookup: true,
                preset: preset,
                container: container,
                kb: kb,
                onEvent: onEvent
            )
        } else {
            throw DruseAssistantError.modelNotLoaded
        }
        totalTokens += passResult.tokens

        // Hop 2 (optional): If the LLM requested extra docs via `search_query`, query ColBERT again
        if passResult.structured.kind == .needDocs, !passResult.structured.searchQuery.isEmpty {
            let followUpQuery = passResult.structured.searchQuery
            onEvent(.fetchingMoreDocs(query: followUpQuery))

            let hop2FullSheets = activeExternalConfig != nil
            let hop2 = await routeDocumentation(
                query: followUpQuery,
                knowledgeBase: kb,
                excludingIndices: hop1.usedIndices,
                excludingTopicIDs: hop2FullSheets ? Set(routing.selectedTopics.map(\.id)) : [],
                maxChunks: 2,
                maxPerSheet: hop2FullSheets ? 1 : 2,
                expandClauses: false
            )
            try Task.checkCancellation()

            var seenTopicIDs = Set(routing.selectedTopics.map(\.id))
            var combinedTopics = routing.selectedTopics
            for topic in hop2.decision.selectedTopics where seenTopicIDs.insert(topic.id).inserted {
                combinedTopics.append(topic)
            }
            var mergedScores = routing.topicProbabilities
            for (k, v) in hop2.decision.topicProbabilities {
                mergedScores[k] = max(mergedScores[k] ?? 0, v)
            }
            routing = AssistantRoutingDecision(
                selectedTopics: combinedTopics,
                topicProbabilities: mergedScores,
                needsScriptProbability: routing.needsScriptProbability,
                routingSeconds: routing.routingSeconds + hop2.decision.routingSeconds,
                usedDeciderModel: routing.usedDeciderModel || hop2.decision.usedDeciderModel
            )
            if !hop2FullSheets {
                chunks += hop2.chunks
            }
            onEvent(.routed(routing))
            onEvent(.generating)

            if let apiConfig = activeExternalConfig {
                let apiPass = try await runExternalAPIPass(
                    question: question,
                    history: history,
                    selectedTopics: combinedTopics,
                    retrievedChunks: [],
                    workspaceSummary: workspaceSummary,
                    allowDocLookup: false,
                    config: apiConfig,
                    kb: kb,
                    onEvent: onEvent
                )
                passResult = (apiPass.structured, apiPass.rawJSON, apiPass.tokens)
                usedModelID = apiPass.usedModel
            } else if let container = llmContainer {
                passResult = try await runLLMPass(
                    question: question,
                    history: history,
                    selectedTopics: combinedTopics,
                    retrievedChunks: chunks,
                    workspaceSummary: workspaceSummary,
                    allowDocLookup: false,
                    preset: preset,
                    container: container,
                    kb: kb,
                    onEvent: onEvent
                )
            } else {
                throw DruseAssistantError.modelNotLoaded
            }
            totalTokens += passResult.tokens
        }

        try Task.checkCancellation()
        let elapsed = durationSeconds(genStart.duration(to: ContinuousClock.now))

        return AssistantTurnResult(
            response: passResult.structured,
            routing: routing,
            generationSeconds: elapsed,
            generatedTokens: totalTokens,
            modelID: usedModelID,
            rawJSON: passResult.rawJSON
        )
    }

    // MARK: - External API Generation Pass (OpenAI-Compatible)

    private func runExternalAPIPass(
        question: String,
        history: [AssistantHistoryTurn],
        selectedTopics: [AssistantDocTopic],
        retrievedChunks: [String],
        workspaceSummary: String?,
        allowDocLookup: Bool,
        config: AssistantExternalAPIConfig,
        kb: AssistantKnowledgeBase,
        onEvent: @Sendable @escaping (AssistantGenerationEvent) -> Void
    ) async throws -> (structured: AssistantStructuredResponse, rawJSON: String, tokens: Int, usedModel: String) {
        let userPrompt = kb.buildUserPrompt(
            question: question,
            selectedTopics: selectedTopics,
            retrievedChunks: retrievedChunks.isEmpty ? nil : retrievedChunks,
            workspaceSummary: workspaceSummary,
            allowDocLookup: allowDocLookup
        )

        var messages: [AssistantExternalAPIClient.ChatMessagePayload] = [
            .init(role: "system", content: AssistantKnowledgeBase.systemPrompt)
        ]
        for turn in history.suffix(6) {
            switch turn.role {
            case .user:
                messages.append(.init(role: "user", content: turn.content))
            case .assistant:
                messages.append(.init(role: "assistant", content: turn.content))
            }
        }
        messages.append(.init(role: "user", content: userPrompt))

        let (rawText, tokenCount, usedModel) = try await AssistantExternalAPIClient.complete(
            messages: messages,
            config: config,
            onTokenDelta: { delta in
                onEvent(.tokenDelta(delta))
            }
        )

        let structured = AssistantStructuredResponse.parseExternal(from: rawText)
        return (structured, rawText, tokenCount, usedModel)
    }

    // MARK: - LLM Generation Pass (XGrammar JSON Constrained)

    private func runLLMPass(
        question: String,
        history: [AssistantHistoryTurn],
        selectedTopics: [AssistantDocTopic],
        retrievedChunks: [String],
        workspaceSummary: String?,
        allowDocLookup: Bool,
        preset: AssistantModelPreset,
        container: ModelContainer,
        kb: AssistantKnowledgeBase,
        onEvent: @Sendable @escaping (AssistantGenerationEvent) -> Void
    ) async throws -> (structured: AssistantStructuredResponse, rawJSON: String, tokens: Int) {
        let userPrompt = kb.buildUserPrompt(
            question: question,
            selectedTopics: selectedTopics,
            retrievedChunks: retrievedChunks.isEmpty ? nil : retrievedChunks,
            workspaceSummary: workspaceSummary,
            allowDocLookup: allowDocLookup
        )

        var chat: [Chat.Message] = [.system(AssistantKnowledgeBase.systemPrompt)]
        for turn in history.suffix(4) {
            switch turn.role {
            case .user:
                chat.append(.user(turn.content))
            case .assistant:
                chat.append(.assistant(turn.content))
            }
        }
        chat.append(.user(userPrompt))

        var additionalContext: [String: any Sendable]? = nil
        if preset.supportsDisableThinking {
            additionalContext = ["enable_thinking": false]
        }

        let userInput = UserInput(chat: chat, additionalContext: additionalContext)
        let savedTokenizer = grammarTokenizer
        let savedConstraint = allowDocLookup ? compiledConstraint : (finalConstraint ?? compiledConstraint)

        let (rawJSON, tokenCount): (String, Int) = try await container.perform { context in
            let lmInput = try await context.processor.prepare(input: userInput)
            let params = GenerateParameters(
                maxTokens: 900,
                temperature: 0.15,
                topP: 0.9,
                repetitionPenalty: 1.05,
                repetitionContextSize: 32
            )

            if let gTokenizer = savedTokenizer, let constraint = savedConstraint {
                let turnConstraint = try constraint.freshMatcher()
                var collected = ""
                let count = try GuidedGenerationLoop.run(
                    input: lmInput,
                    context: context,
                    constraint: turnConstraint,
                    maxTokens: 900,
                    vocabSize: gTokenizer.vocabSize,
                    completionReserve: 64,
                    logitProcessor: params.processor(),
                    logitSampler: params.sampler()
                ) { delta in
                    if Task.isCancelled { return false }
                    collected += delta
                    onEvent(.tokenDelta(delta))
                    return true
                }
                return (collected, count)
            }

            var collected = ""
            var count = 0
            let stream = try MLXLMCommon.generate(
                input: lmInput,
                parameters: params,
                context: context
            )
            for await event in stream {
                if Task.isCancelled { break }
                if let chunk = event.chunk {
                    collected += chunk
                    count += 1
                    onEvent(.tokenDelta(chunk))
                }
            }
            return (collected, count)
        }

        let structured = try AssistantStructuredResponse.parse(from: rawJSON)
        return (structured, rawJSON, tokenCount)
    }

    // MARK: - Stage 1: LFM2.5-ColBERT-350M-8bit Late-Interaction Chunk Retrieval

    private func routeDocumentation(
        query: String,
        knowledgeBase kb: AssistantKnowledgeBase,
        excludingIndices: Set<Int>,
        excludingTopicIDs: Set<String> = [],
        maxChunks: Int,
        maxPerSheet: Int,
        expandClauses: Bool
    ) async -> (decision: AssistantRoutingDecision, chunks: [String], usedIndices: Set<Int>) {
        let start = ContinuousClock.now
        var sheetScores: [String: Double] = [:]
        var usedRouter = false
        var selectedChunks: [String] = []
        var usedIndices: Set<Int> = []
        var orderedTopicIDs: [String] = []

        if let router = routerContainer, let index = passageIndex {
            let queries = expandClauses ? AssistantKnowledgeBase.queryClauses(for: query) : [query]
            var qVecs: [(vectors: [Float], tokenCount: Int, dim: Int)] = []
            for q in queries {
                if let vec = try? await encodeColBERT(text: "[Q] " + q, maxTokens: 64, using: router) {
                    qVecs.append(vec)
                }
            }

            if !qVecs.isEmpty {
                usedRouter = true
                var scoredPassages: [(idx: Int, topicID: String, text: String, score: Double)] = []
                scoredPassages.reserveCapacity(index.entries.count)

                for (idx, entry) in index.entries.enumerated() {
                    guard !excludingIndices.contains(idx),
                          !excludingTopicIDs.contains(entry.topicID)
                    else { continue }
                    var bestScore = -Double.greatestFiniteMagnitude
                    for qVec in qVecs {
                        let s = normalizedMaxSim(
                            query: qVec.vectors, qLen: qVec.tokenCount,
                            doc: entry.vectors, dLen: entry.tokenCount,
                            dim: entry.dim
                        )
                        if s > bestScore { bestScore = s }
                    }
                    scoredPassages.append((idx, entry.topicID, entry.text, bestScore))
                    if let prev = sheetScores[entry.topicID] {
                        if bestScore > prev { sheetScores[entry.topicID] = bestScore }
                    } else {
                        sheetScores[entry.topicID] = bestScore
                    }
                }

                scoredPassages.sort { $0.score > $1.score }
                var perSheetCount: [String: Int] = [:]
                for item in scoredPassages where selectedChunks.count < maxChunks {
                    let count = perSheetCount[item.topicID, default: 0]
                    guard count < maxPerSheet else { continue }
                    perSheetCount[item.topicID] = count + 1
                    selectedChunks.append(item.text)
                    usedIndices.insert(item.idx)
                    if !orderedTopicIDs.contains(item.topicID) {
                        orderedTopicIDs.append(item.topicID)
                    }
                }
            }
        }

        let topicsByID = Dictionary(uniqueKeysWithValues: kb.topics.map { ($0.id, $0) })
        let selectedTopics: [AssistantDocTopic]
        if !orderedTopicIDs.isEmpty {
            selectedTopics = orderedTopicIDs.compactMap { topicsByID[$0] }
        } else {
            selectedTopics = kb.selectTopics(
                for: query,
                deciderProbabilities: sheetScores,
                excluding: excludingTopicIDs,
                maxTopics: max(2, maxChunks)
            )
        }

        let elapsed = durationSeconds(start.duration(to: ContinuousClock.now))
        let decision = AssistantRoutingDecision(
            selectedTopics: selectedTopics,
            topicProbabilities: sheetScores,
            needsScriptProbability: 0.5,
            routingSeconds: elapsed,
            usedDeciderModel: usedRouter
        )
        return (decision, selectedChunks, usedIndices)
    }

    /// Loads cached ColBERT help-sheet chunk embeddings from disk (keyed by sheet SHA-256) or
    /// computes them once on Metal GPU and caches them for instant subsequent chat opens.
    private func loadOrBuildPassageIndex(
        knowledgeBase kb: AssistantKnowledgeBase,
        router: EmbedderModelContainer,
        onState: @Sendable @escaping (AssistantEngineState) -> Void
    ) async throws -> ColBERTPassageIndex {
        let digest = kb.contentDigest()
        let cacheURL = AssistantModelStorage.appCacheDirectory
            .appendingPathComponent("colbert_chunks_v2_\(digest).json")

        if let data = try? Data(contentsOf: cacheURL),
           let cached = try? JSONDecoder().decode(ColBERTPassageIndex.self, from: data),
           cached.digest == digest,
           cached.modelID == AssistantModelPreset.routerModelID,
           !cached.entries.isEmpty
        {
            return cached
        }

        let passages = kb.colbertPassages()
        var entries: [ColBERTPassageIndex.Entry] = []
        entries.reserveCapacity(passages.count)

        onState(.indexingSheets(progress: 0))
        for (idx, passage) in passages.enumerated() {
            try Task.checkCancellation()
            let encoded = try await encodeColBERT(text: "[D] " + passage.text, maxTokens: 511, using: router)
            entries.append(ColBERTPassageIndex.Entry(
                topicID: passage.topicID,
                text: passage.text,
                tokenCount: encoded.tokenCount,
                dim: encoded.dim,
                vectors: encoded.vectors
            ))
            onState(.indexingSheets(progress: Double(idx + 1) / Double(max(passages.count, 1))))
        }

        let index = ColBERTPassageIndex(
            digest: digest,
            modelID: AssistantModelPreset.routerModelID,
            entries: entries
        )
        try? FileManager.default.createDirectory(
            at: AssistantModelStorage.appCacheDirectory,
            withIntermediateDirectories: true
        )
        if let encodedData = try? JSONEncoder().encode(index) {
            try? encodedData.write(to: cacheURL, options: .atomic)
        }
        return index
    }

    /// Encodes text through `LFM2BidirectionalModel` (ColBERT head) into per-token L2-normalized 128-d vectors.
    private func encodeColBERT(
        text: String,
        maxTokens: Int,
        using router: EmbedderModelContainer
    ) async throws -> (vectors: [Float], tokenCount: Int, dim: Int) {
        try await router.perform { context in
            var ids = context.tokenizer.encode(text: text, addSpecialTokens: true)
            if ids.count > maxTokens {
                ids = Array(ids.prefix(maxTokens))
            }
            let input = MLXArray(ids.map { Int32($0) }).reshaped(1, ids.count)
            let output = context.model(input, positionIds: nil, tokenTypeIds: nil, attentionMask: nil)
            // Per-token L2 normalization matching ColBERT late interaction
            guard let rawHidden = output.hiddenStates else {
                throw DruseAssistantError.modelNotLoaded
            }
            let hidden = rawHidden.asType(.float32)  // (1, L, 128)
            let norms = MLX.sqrt(MLX.sum(hidden * hidden, axis: -1, keepDims: true))
            let normalized = hidden / MLX.maximum(norms, MLXArray(Float(1e-12)))
            let squeezed = normalized.squeezed(axis: 0)  // (L, 128)
            squeezed.eval()
            let tokenCount = squeezed.dim(0)
            let dim = squeezed.dim(1)
            return (squeezed.asArray(Float.self), tokenCount, dim)
        }
    }

    /// Computes ColBERT MaxSim normalized by query token length: `(1 / Lq) * Σ_i max_j (q_i · d_j)`.
    private func normalizedMaxSim(
        query: [Float], qLen: Int,
        doc: [Float], dLen: Int,
        dim: Int
    ) -> Double {
        guard qLen > 0, dLen > 0, dim > 0 else { return 0 }
        // Fast BLAS SGEMM: sims = query (qLen × dim) · doc^T (dim × dLen) -> (qLen × dLen)
        var sims = [Float](repeating: 0, count: qLen * dLen)
        query.withUnsafeBufferPointer { qPtr in
            doc.withUnsafeBufferPointer { dPtr in
                sims.withUnsafeMutableBufferPointer { sPtr in
                    cblas_sgemm(
                        CblasRowMajor,
                        CblasNoTrans,
                        CblasTrans,
                        Int32(qLen),
                        Int32(dLen),
                        Int32(dim),
                        1.0,
                        qPtr.baseAddress,
                        Int32(dim),
                        dPtr.baseAddress,
                        Int32(dim),
                        0.0,
                        sPtr.baseAddress,
                        Int32(dLen)
                    )
                }
            }
        }

        var sumMax: Double = 0
        for i in 0 ..< qLen {
            let rowStart = i * dLen
            var rowMax: Float = -Float.greatestFiniteMagnitude
            for j in 0 ..< dLen {
                let v = sims[rowStart + j]
                if v > rowMax { rowMax = v }
            }
            sumMax += Double(rowMax)
        }
        return sumMax / Double(qLen)
    }

    private func durationSeconds(_ duration: Duration) -> Double {
        let comps = duration.components
        return Double(comps.seconds) + Double(comps.attoseconds) * 1e-18
    }
}
