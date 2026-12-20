// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Selects which engine generates Drusio's responses.
/// Local help-sheet retrieval (ColBERT-350M / keyword fallback) and DruseScript validation stay
/// active regardless of the response backend.
enum AssistantResponseBackend: String, CaseIterable, Identifiable, Sendable {
    case localMLX = "local_mlx"
    case externalAPI = "external_api"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .localMLX: "Local (Apple Silicon)"
        case .externalAPI: "External API"
        }
    }
}

/// Supported OpenAI-compatible external model providers for Drusio responses.
enum AssistantAPIProvider: String, CaseIterable, Identifiable, Sendable {
    case openRouter = "openrouter"
    case openAI = "openai"
    case mistral = "mistral"
    case groq = "groq"
    case custom = "custom"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .openRouter: "OpenRouter"
        case .openAI: "OpenAI"
        case .mistral: "Mistral"
        case .groq: "Groq"
        case .custom: "Custom (OpenAI-compatible)"
        }
    }

    var defaultEndpoint: String {
        switch self {
        case .openRouter: "https://openrouter.ai/api/v1/chat/completions"
        case .openAI: "https://api.openai.com/v1/chat/completions"
        case .mistral: "https://api.mistral.ai/v1/chat/completions"
        case .groq: "https://api.groq.com/openai/v1/chat/completions"
        case .custom: ""
        }
    }

    var modelPlaceholder: String {
        switch self {
        case .openRouter: "anthropic/claude-sonnet-4"
        case .openAI: "gpt-4.1-mini"
        case .mistral: "mistral-medium-latest"
        case .groq: "llama-3.3-70b-versatile"
        case .custom: "model-name"
        }
    }

    var keyPlaceholder: String {
        switch self {
        case .openRouter: "sk-or-v1-…"
        case .openAI: "sk-…"
        case .mistral: "API key"
        case .groq: "gsk_…"
        case .custom: "API key (optional for local servers)"
        }
    }

    var summary: String {
        switch self {
        case .openRouter:
            "Unlock much stronger cloud models for free (no credit card required) with an OpenRouter API key, or use any paid model."
        case .openAI:
            "Calls OpenAI's Chat Completions API directly."
        case .mistral:
            "Calls Mistral AI's Chat Completions API directly."
        case .groq:
            "Calls Groq's OpenAI-compatible Chat Completions API."
        case .custom:
            "Any OpenAI-compatible /chat/completions endpoint (Together, Fireworks, Ollama, LM Studio, vLLM, etc.)."
        }
    }

    var requiresAPIKey: Bool {
        self != .custom
    }
}

/// Curated OpenRouter `:free` models verified for $0 pricing and probed for availability on launch.
enum OpenRouterFreeCatalog {
    static let modelsEndpoint = URL(string: "https://openrouter.ai/api/v1/models")!
    static let signupURL = URL(string: "https://openrouter.ai")!
    static let keysPortalURL = URL(string: "https://openrouter.ai/keys")!

    /// Priority-ordered free models probed at launch and tried sequentially on failure.
    static let fallbackModels: [String] = [
        "z-ai/glm-5.3:free",
        "nvidia/nemotron-3.5-lightning:free",
        "liquid/lfm-3-1.7b:free"
    ]

    private struct ModelsListEnvelope: Decodable {
        struct Entry: Decodable {
            struct Pricing: Decodable {
                let prompt: FlexibleDecimal?
                let completion: FlexibleDecimal?
            }
            let id: String
            let pricing: Pricing?
        }
        let data: [Entry]
    }

    private struct FlexibleDecimal: Decodable {
        let value: Double

        init(from decoder: Decoder) throws {
            let c = try decoder.singleValueContainer()
            if let num = try? c.decode(Double.self) {
                value = num
            } else if let str = try? c.decode(String.self),
                      let parsed = Double(str.trimmingCharacters(in: .whitespacesAndNewlines))
            {
                value = parsed
            } else {
                value = .nan
            }
        }
    }

    /// Returns the subset of `candidates` (preserving priority order) confirmed free (`prompt == 0`
    /// and `completion == 0`) in OpenRouter's `/api/v1/models` catalog.
    static func filterConfirmedFreeModels(
        from modelsData: Data,
        candidates: [String] = fallbackModels
    ) -> [String] {
        guard let envelope = try? JSONDecoder().decode(ModelsListEnvelope.self, from: modelsData) else {
            return []
        }
        let byID = Dictionary(uniqueKeysWithValues: envelope.data.map { ($0.id, $0) })
        return candidates.filter { modelID in
            guard let entry = byID[modelID],
                  let prompt = entry.pricing?.prompt?.value,
                  let completion = entry.pricing?.completion?.value,
                  prompt.isFinite, completion.isFinite
            else {
                return false
            }
            return prompt == 0 && completion == 0
        }
    }
}

/// Snapshot of the launch-time (or manual) OpenRouter free-tier pricing & liveness probe.
struct OpenRouterFreeProbeResult: Sendable, Equatable {
    let isOnline: Bool
    let confirmedFreeModels: [String]
    let selectedModel: String?
    let unavailableModels: [String]
    let authError: String?

    var hasHealthyFreeModel: Bool {
        isOnline && authError == nil && selectedModel != nil
    }

    /// Ordered fallback list starting with the verified live model followed by remaining confirmed free models.
    var prioritizedModels: [String] {
        guard isOnline, authError == nil else { return [] }
        var ordered: [String] = []
        if let selectedModel {
            ordered.append(selectedModel)
        }
        for model in confirmedFreeModels where !ordered.contains(model) {
            ordered.append(model)
        }
        return ordered
    }

    var statusSummary: String {
        if !isOnline {
            return "Offline — using local Apple Silicon model"
        }
        if let authError {
            return authError
        }
        if let selected = selectedModel {
            let short = AssistantExternalAPIConfig.shortBadge(for: selected)
            if unavailableModels.isEmpty {
                return "Free model active: \(short)"
            }
            return "Free fallback active: \(short)"
        }
        if confirmedFreeModels.isEmpty {
            return "Free models unavailable or no longer $0 — using local model"
        }
        return "All free models currently down — using local model"
    }
}

/// Snapshot of the external API configuration passed to the assistant engine.
struct AssistantExternalAPIConfig: Sendable, Equatable {
    let provider: AssistantAPIProvider
    let customBaseURL: String
    let apiKey: String
    let modelName: String
    let useOpenRouterFreeFallback: Bool
    let fallbackModels: [String]

    init(
        provider: AssistantAPIProvider,
        customBaseURL: String,
        apiKey: String,
        modelName: String,
        useOpenRouterFreeFallback: Bool = false,
        fallbackModels: [String] = []
    ) {
        self.provider = provider
        self.customBaseURL = customBaseURL
        self.apiKey = apiKey
        self.modelName = modelName
        self.useOpenRouterFreeFallback = useOpenRouterFreeFallback
        self.fallbackModels = fallbackModels
    }

    var trimmedAPIKey: String {
        apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var trimmedModelName: String {
        modelName.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var trimmedCustomBaseURL: String {
        customBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var isUsingFreeFallback: Bool {
        provider == .openRouter && useOpenRouterFreeFallback
    }

    /// Ordered list of model IDs to attempt for a completion.
    var candidateModels: [String] {
        if isUsingFreeFallback {
            let list = fallbackModels.isEmpty ? OpenRouterFreeCatalog.fallbackModels : fallbackModels
            return list
        }
        let name = trimmedModelName
        return name.isEmpty ? [] : [name]
    }

    var effectivePrimaryModelName: String {
        candidateModels.first ?? trimmedModelName
    }

    /// Resolves the final `/chat/completions` URL, normalizing base URLs for custom endpoints.
    var resolvedEndpointURL: URL? {
        let raw = provider == .custom ? trimmedCustomBaseURL : provider.defaultEndpoint
        return Self.normalizeCompletionsURL(raw)
    }

    static func normalizeCompletionsURL(_ raw: String) -> URL? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let url = URL(string: trimmed),
              let scheme = url.scheme?.lowercased(),
              (scheme == "https" || scheme == "http"),
              let host = url.host, !host.isEmpty
        else {
            return nil
        }

        let cleanPath = url.path.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        if cleanPath.hasSuffix("chat/completions") {
            return url
        }

        var components = URLComponents(url: url, resolvingAgainstBaseURL: false)
        if cleanPath.isEmpty {
            components?.path = "/v1/chat/completions"
        } else if cleanPath == "v1" || cleanPath.hasSuffix("/v1") {
            components?.path = "/\(cleanPath)/chat/completions"
        } else {
            components?.path = "/\(cleanPath)/chat/completions"
        }
        return components?.url
    }

    var validationError: String? {
        if resolvedEndpointURL == nil {
            return provider == .custom
                ? "Enter a valid http(s) endpoint URL."
                : "Invalid endpoint URL."
        }
        if provider.requiresAPIKey && trimmedAPIKey.isEmpty {
            return "Enter your \(provider.displayName) API key."
        }
        if !isUsingFreeFallback && trimmedModelName.isEmpty {
            return "Enter a model name (e.g. \(provider.modelPlaceholder))."
        }
        return nil
    }

    var isConfigured: Bool {
        validationError == nil
    }

    var isOpenRouterEndpoint: Bool {
        if provider == .openRouter { return true }
        return resolvedEndpointURL?.host?.lowercased().contains("openrouter.ai") == true
    }

    /// Compact badge for the chat header and assistant replies.
    var shortBadge: String {
        let name = effectivePrimaryModelName
        guard !name.isEmpty else { return provider.displayName }
        return Self.shortBadge(for: name)
    }

    static func shortBadge(for modelID: String) -> String {
        let trimmed = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "API" }
        let leaf = trimmed.split(separator: "/").last.map(String.init) ?? trimmed
        let withoutTag = leaf.split(separator: ":").first.map(String.init) ?? leaf
        if withoutTag.count <= 26 {
            return withoutTag
        }
        return String(withoutTag.prefix(25)) + "…"
    }
}

/// Persists the external provider API key in a user-private (`0600`) file under Application Support
/// so it is kept out of `UserDefaults` preference plists and never triggers macOS ad-hoc Keychain prompts.
enum AssistantAPIKeyStore {
    static var defaultFileURL: URL {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support", isDirectory: true)
        return appSupport
            .appendingPathComponent("com.druse.app", isDirectory: true)
            .appendingPathComponent("assistant_api_key", isDirectory: false)
    }

    static func load(from url: URL = defaultFileURL) -> String {
        guard let raw = try? String(contentsOf: url, encoding: .utf8) else { return "" }
        return raw.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func save(_ key: String, to url: URL = defaultFileURL) {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        let fm = FileManager.default
        if trimmed.isEmpty {
            try? fm.removeItem(at: url)
            return
        }
        let dir = url.deletingLastPathComponent()
        try? fm.createDirectory(
            at: dir,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        let data = Data(trimmed.utf8)
        if (try? data.write(to: url, options: .atomic)) != nil {
            try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        }
    }
}

// MARK: - OpenAI-Compatible Chat Completions Client

struct AssistantExternalAPITestResult: Sendable {
    let model: String
    let latencySeconds: Double
}

enum AssistantExternalAPIClient {
    private static let streamingSession: URLSession = {
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 180
        return URLSession(configuration: config)
    }()

    private static let testSession: URLSession = {
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 12
        config.timeoutIntervalForResource = 20
        return URLSession(configuration: config)
    }()

    struct ChatMessagePayload: Encodable, Sendable {
        let role: String
        let content: String
    }

    private struct ResponseFormatPayload: Encodable, Sendable {
        let type: String
    }

    private struct RequestPayload: Encodable, Sendable {
        let model: String
        let messages: [ChatMessagePayload]
        let temperature: Double
        let max_tokens: Int
        let stream: Bool
        let response_format: ResponseFormatPayload?
    }

    private struct StreamChunkEnvelope: Decodable {
        struct Choice: Decodable {
            struct Delta: Decodable {
                let content: String?
            }
            let delta: Delta?
        }
        struct Usage: Decodable {
            let completion_tokens: Int?
        }
        let choices: [Choice]?
        let usage: Usage?
    }

    private struct NonStreamEnvelope: Decodable {
        struct Choice: Decodable {
            struct Message: Decodable {
                let content: String?
            }
            let message: Message?
        }
        struct Usage: Decodable {
            let completion_tokens: Int?
        }
        let model: String?
        let choices: [Choice]?
        let usage: Usage?
    }

    private struct APIErrorEnvelope: Decodable {
        struct Detail: Decodable {
            let message: String?
            let type: String?
        }
        let error: Detail?
        let message: String?
    }

    /// Streams a completion from an OpenAI-compatible Chat Completions endpoint (e.g. OpenRouter).
    /// When `config.candidateModels` has multiple models (OpenRouter free fallback chain), retries
    /// the next model if the current one is unavailable/rate-limited before emitting text.
    /// Attempts `response_format: { "type": "json_object" }` first; if the provider/model rejects
    /// `response_format` with a 400/422 error, automatically retries once without it.
    static func complete(
        messages: [ChatMessagePayload],
        config: AssistantExternalAPIConfig,
        onTokenDelta: @Sendable @escaping (String) -> Void
    ) async throws -> (text: String, tokens: Int, usedModel: String) {
        if let err = config.validationError {
            throw DruseAssistantError.externalAPINotConfigured(err)
        }
        guard let url = config.resolvedEndpointURL else {
            throw DruseAssistantError.externalAPINotConfigured("Invalid endpoint URL.")
        }
        let candidates = config.candidateModels
        guard !candidates.isEmpty else {
            throw DruseAssistantError.externalAPINotConfigured("No model configured.")
        }

        var lastError: Error?
        for (idx, modelID) in candidates.enumerated() {
            try Task.checkCancellation()
            do {
                let result = try await completeSingleModel(
                    url: url,
                    modelID: modelID,
                    messages: messages,
                    config: config,
                    onTokenDelta: onTokenDelta
                )
                return (result.text, result.tokens, modelID)
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                lastError = error
                // Stop immediately on auth errors (invalid key) or when no fallbacks remain
                if case let apiErr as DruseAssistantError = error,
                   case .externalAPIRequestFailed(let code, _) = apiErr,
                   (code == 401 || code == 403)
                {
                    throw error
                }
                if idx + 1 < candidates.count {
                    continue
                }
            }
        }

        throw lastError ?? DruseAssistantError.externalAPIInvalidResponse("All configured models failed.")
    }

    private static func completeSingleModel(
        url: URL,
        modelID: String,
        messages: [ChatMessagePayload],
        config: AssistantExternalAPIConfig,
        onTokenDelta: @Sendable @escaping (String) -> Void
    ) async throws -> (text: String, tokens: Int) {
        do {
            return try await performCompletion(
                url: url,
                modelID: modelID,
                messages: messages,
                config: config,
                useJSONResponseFormat: true,
                onTokenDelta: onTokenDelta
            )
        } catch let error as DruseAssistantError {
            if case .externalAPIRequestFailed(let code, let detail) = error,
               (code == 400 || code == 422),
               Self.isResponseFormatRejection(detail)
            {
                return try await performCompletion(
                    url: url,
                    modelID: modelID,
                    messages: messages,
                    config: config,
                    useJSONResponseFormat: false,
                    onTokenDelta: onTokenDelta
                )
            }
            throw error
        }
    }

    /// Checks Internet reachability, confirms via OpenRouter's live `/api/v1/models` catalog that
    /// each candidate is still priced at $0, and probes availability in priority order when an API
    /// key is present so downed free models (such as `z-ai/glm-5.3:free`) are bypassed automatically.
    static func probeOpenRouterFreeModels(
        apiKey: String,
        candidates: [String] = OpenRouterFreeCatalog.fallbackModels
    ) async -> OpenRouterFreeProbeResult {
        var catalogRequest = URLRequest(url: OpenRouterFreeCatalog.modelsEndpoint)
        catalogRequest.httpMethod = "GET"
        catalogRequest.setValue("application/json", forHTTPHeaderField: "Accept")
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedKey.isEmpty {
            catalogRequest.setValue("Bearer \(trimmedKey)", forHTTPHeaderField: "Authorization")
        }

        let catalogData: Data
        do {
            let (data, response) = try await testSession.data(for: catalogRequest)
            guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
                return OpenRouterFreeProbeResult(
                    isOnline: false,
                    confirmedFreeModels: [],
                    selectedModel: nil,
                    unavailableModels: [],
                    authError: nil
                )
            }
            catalogData = data
        } catch {
            return OpenRouterFreeProbeResult(
                isOnline: false,
                confirmedFreeModels: [],
                selectedModel: nil,
                unavailableModels: [],
                authError: nil
            )
        }

        let confirmedFree = OpenRouterFreeCatalog.filterConfirmedFreeModels(
            from: catalogData,
            candidates: candidates
        )
        guard !confirmedFree.isEmpty else {
            return OpenRouterFreeProbeResult(
                isOnline: true,
                confirmedFreeModels: [],
                selectedModel: nil,
                unavailableModels: [],
                authError: nil
            )
        }

        // Without an API key we can report online + pricing status, but cannot probe inference.
        guard !trimmedKey.isEmpty else {
            return OpenRouterFreeProbeResult(
                isOnline: true,
                confirmedFreeModels: confirmedFree,
                selectedModel: nil,
                unavailableModels: [],
                authError: nil
            )
        }

        var unavailable: [String] = []
        for modelID in confirmedFree {
            if Task.isCancelled { break }
            let probeConfig = AssistantExternalAPIConfig(
                provider: .openRouter,
                customBaseURL: "",
                apiKey: trimmedKey,
                modelName: modelID
            )
            do {
                _ = try await testConnection(config: probeConfig)
                return OpenRouterFreeProbeResult(
                    isOnline: true,
                    confirmedFreeModels: confirmedFree,
                    selectedModel: modelID,
                    unavailableModels: unavailable,
                    authError: nil
                )
            } catch let error as DruseAssistantError {
                if case .externalAPIRequestFailed(let code, let message) = error, (code == 401 || code == 403) {
                    return OpenRouterFreeProbeResult(
                        isOnline: true,
                        confirmedFreeModels: confirmedFree,
                        selectedModel: nil,
                        unavailableModels: unavailable,
                        authError: message
                    )
                }
                unavailable.append(modelID)
            } catch {
                unavailable.append(modelID)
            }
        }

        return OpenRouterFreeProbeResult(
            isOnline: true,
            confirmedFreeModels: confirmedFree,
            selectedModel: nil,
            unavailableModels: unavailable,
            authError: nil
        )
    }

    /// Verifies that the configured endpoint, API key, and model respond to a minimal request.
    static func testConnection(config: AssistantExternalAPIConfig) async throws -> AssistantExternalAPITestResult {
        if let err = config.validationError {
            throw DruseAssistantError.externalAPINotConfigured(err)
        }
        guard let url = config.resolvedEndpointURL else {
            throw DruseAssistantError.externalAPINotConfigured("Invalid endpoint URL.")
        }
        let targetModel = config.effectivePrimaryModelName
        guard !targetModel.isEmpty else {
            throw DruseAssistantError.externalAPINotConfigured("No model configured.")
        }

        let payload = RequestPayload(
            model: targetModel,
            messages: [ChatMessagePayload(role: "user", content: "Reply with OK.")],
            temperature: 0.0,
            max_tokens: 16,
            stream: false,
            response_format: nil
        )
        let request = try buildRequest(url: url, payload: payload, config: config, streaming: false)
        let start = ContinuousClock.now
        let (data, response) = try await testSession.data(for: request)
        let comps = start.duration(to: ContinuousClock.now).components
        let latency = Double(comps.seconds) + Double(comps.attoseconds) * 1e-18

        guard let http = response as? HTTPURLResponse else {
            throw DruseAssistantError.externalAPIInvalidResponse("Unexpected non-HTTP response.")
        }
        guard (200...299).contains(http.statusCode) else {
            let detail = extractErrorMessage(from: data) ?? HTTPURLResponse.localizedString(forStatusCode: http.statusCode)
            throw DruseAssistantError.externalAPIRequestFailed(
                statusCode: http.statusCode,
                message: "\(config.provider.displayName): \(detail)"
            )
        }

        let decoded = try? JSONDecoder().decode(NonStreamEnvelope.self, from: data)
        let resolvedModel = decoded?.model?.trimmingCharacters(in: .whitespacesAndNewlines)
        return AssistantExternalAPITestResult(
            model: (resolvedModel?.isEmpty == false ? resolvedModel! : targetModel),
            latencySeconds: latency
        )
    }

    // MARK: - Internal Helpers

    private static func performCompletion(
        url: URL,
        modelID: String,
        messages: [ChatMessagePayload],
        config: AssistantExternalAPIConfig,
        useJSONResponseFormat: Bool,
        onTokenDelta: @Sendable @escaping (String) -> Void
    ) async throws -> (text: String, tokens: Int) {
        let payload = RequestPayload(
            model: modelID,
            messages: messages,
            temperature: 0.15,
            max_tokens: 2048,
            stream: true,
            response_format: useJSONResponseFormat ? ResponseFormatPayload(type: "json_object") : nil
        )
        let request = try buildRequest(url: url, payload: payload, config: config, streaming: true)
        let (bytes, response) = try await streamingSession.bytes(for: request)

        guard let http = response as? HTTPURLResponse else {
            throw DruseAssistantError.externalAPIInvalidResponse("Unexpected non-HTTP response.")
        }

        if !(200...299).contains(http.statusCode) {
            var errorBody = Data()
            for try await byte in bytes {
                errorBody.append(byte)
                if errorBody.count >= 16_384 { break }
            }
            let detail = extractErrorMessage(from: errorBody) ?? HTTPURLResponse.localizedString(forStatusCode: http.statusCode)
            throw DruseAssistantError.externalAPIRequestFailed(
                statusCode: http.statusCode,
                message: "\(config.provider.displayName): \(detail)"
            )
        }

        let contentType = http.value(forHTTPHeaderField: "Content-Type")?.lowercased() ?? ""
        if contentType.contains("application/json") {
            var body = Data()
            for try await byte in bytes {
                try Task.checkCancellation()
                body.append(byte)
            }
            guard let decoded = try? JSONDecoder().decode(NonStreamEnvelope.self, from: body),
                  let content = decoded.choices?.first?.message?.content,
                  !content.isEmpty
            else {
                throw DruseAssistantError.externalAPIInvalidResponse("Provider returned an empty response.")
            }
            onTokenDelta(content)
            let tokens = decoded.usage?.completion_tokens ?? max(1, content.count / 4)
            return (content, tokens)
        }

        var collected = ""
        var chunkCount = 0
        var reportedTokens: Int?

        for try await rawLine in bytes.lines {
            try Task.checkCancellation()
            let parsed = parseSSELine(rawLine)
            switch parsed {
            case .ignore:
                continue
            case .done:
                break
            case .delta(let text, let usageTokens):
                if let usageTokens { reportedTokens = usageTokens }
                if !text.isEmpty {
                    collected += text
                    chunkCount += 1
                    onTokenDelta(text)
                }
            }
            if case .done = parsed { break }
        }

        let trimmed = collected.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw DruseAssistantError.externalAPIInvalidResponse("Provider closed the stream without returning text.")
        }
        return (collected, reportedTokens ?? max(1, chunkCount))
    }

    private static func buildRequest(
        url: URL,
        payload: RequestPayload,
        config: AssistantExternalAPIConfig,
        streaming: Bool
    ) throws -> URLRequest {
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(streaming ? "text/event-stream" : "application/json", forHTTPHeaderField: "Accept")
        let key = config.trimmedAPIKey
        if !key.isEmpty {
            request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
        if config.isOpenRouterEndpoint {
            request.setValue("https://github.com/vitruves/Druse", forHTTPHeaderField: "HTTP-Referer")
            request.setValue("Druse", forHTTPHeaderField: "X-Title")
        }
        request.httpBody = try JSONEncoder().encode(payload)
        return request
    }

    enum SSEEvent: Equatable, Sendable {
        case ignore
        case done
        case delta(text: String, usageTokens: Int?)
    }

    static func parseSSELine(_ line: String) -> SSEEvent {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("data:") else { return .ignore }
        let payload = String(trimmed.dropFirst("data:".count)).trimmingCharacters(in: .whitespaces)
        if payload.isEmpty { return .ignore }
        if payload == "[DONE]" { return .done }
        guard let data = payload.data(using: .utf8),
              let envelope = try? JSONDecoder().decode(StreamChunkEnvelope.self, from: data)
        else {
            return .ignore
        }
        let delta = envelope.choices?.first?.delta?.content ?? ""
        let usage = envelope.usage?.completion_tokens
        if delta.isEmpty && usage == nil { return .ignore }
        return .delta(text: delta, usageTokens: usage)
    }

    static func extractErrorMessage(from data: Data) -> String? {
        if let decoded = try? JSONDecoder().decode(APIErrorEnvelope.self, from: data) {
            if let msg = decoded.error?.message?.trimmingCharacters(in: .whitespacesAndNewlines), !msg.isEmpty {
                return msg
            }
            if let msg = decoded.message?.trimmingCharacters(in: .whitespacesAndNewlines), !msg.isEmpty {
                return msg
            }
        }
        if let raw = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            return String(raw.prefix(240))
        }
        return nil
    }

    static func isResponseFormatRejection(_ message: String) -> Bool {
        let lower = message.lowercased()
        return lower.contains("response_format")
            || lower.contains("json_object")
            || lower.contains("json mode")
            || lower.contains("structured output")
    }
}
