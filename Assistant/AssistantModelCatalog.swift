// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import HuggingFace
import IOKit
import Metal
import MLXLMCommon

/// Detects Apple Silicon unified memory and GPU core count so Drusio automatically picks the
/// best local MLX model for the user's Mac on first launch.
struct AssistantHardwareProfile: Sendable, Equatable {
    let ramGB: Int
    let gpuCores: Int
    let gpuName: String

    static let current: AssistantHardwareProfile = {
        let bytes = ProcessInfo.processInfo.physicalMemory
        let ramGB = max(1, Int((Double(bytes) / 1_073_741_824.0).rounded()))
        let gpuName = MTLCreateSystemDefaultDevice()?.name ?? "Apple Silicon"
        let gpuCores = detectAppleGPUCoreCount()
        return AssistantHardwareProfile(ramGB: ramGB, gpuCores: gpuCores, gpuName: gpuName)
    }()

    /// True on higher-memory / higher-core Apple Silicon Macs (Pro, Max, Ultra, or ≥ 24 GB RAM
    /// with ≥ 14 GPU cores) where Qwen3.5-4B NVFP4 runs effortlessly alongside 3D rendering.
    var supportsFourBillionDefault: Bool {
        ramGB >= 32 || (ramGB >= 24 && gpuCores >= 14)
    }

    var summaryLabel: String {
        if gpuCores > 0 {
            return "\(gpuName) · \(ramGB) GB RAM · \(gpuCores)-core GPU"
        }
        return "\(gpuName) · \(ramGB) GB RAM"
    }

    private static func detectAppleGPUCoreCount() -> Int {
        guard let matching = IOServiceMatching("AGXAccelerator") else { return 0 }
        var iterator: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator) == KERN_SUCCESS else {
            return 0
        }
        defer { IOObjectRelease(iterator) }
        while case let service = IOIteratorNext(iterator), service != 0 {
            defer { IOObjectRelease(service) }
            if let prop = IORegistryEntryCreateCFProperty(service, "gpu-core-count" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue() {
                if let num = prop as? NSNumber {
                    return num.intValue
                }
            }
        }
        return 0
    }
}

/// Curated MLX response models selectable in Drusio (Druse's local Apple Silicon AI Assistant).
/// Automatically selects `Qwen3.5-2B-MLX-8bit` on lower-RAM / base-GPU Macs and
/// `Qwen3.5-4B-MLX-nvfp4` on higher-RAM / Pro-Max-Ultra Macs, paired with
/// `mlx-community/LFM2.5-ColBERT-350M-8bit` for help-sheet chunk retrieval.
enum AssistantModelPreset: String, CaseIterable, Identifiable, Sendable {
    case qwen35_4b_nvfp4 = "MercuriusDream/Qwen3.5-4B-MLX-nvfp4"
    case qwen35_2b_8bit = "mlx-community/Qwen3.5-2B-MLX-8bit"
    case qwen25_3b_4bit = "mlx-community/Qwen2.5-3B-Instruct-4bit"
    case qwen35_4b_8bit = "mlx-community/Qwen3.5-4B-MLX-8bit"
    case llama32_3b_4bit = "mlx-community/Llama-3.2-3B-Instruct-4bit"
    case mistralNemo_3bit = "mlx-community/Mistral-Nemo-Instruct-2407-3bit"
    case gptOss_20b_q4 = "mlx-community/gpt-oss-20b-MXFP4-Q4"

    /// Hardware-adaptive default for the current Mac.
    static var recommendedForCurrentHardware: AssistantModelPreset {
        recommended(for: .current)
    }

    static func recommended(for hardware: AssistantHardwareProfile) -> AssistantModelPreset {
        hardware.supportsFourBillionDefault ? .qwen35_4b_nvfp4 : .qwen35_2b_8bit
    }

    static var defaultPreset: AssistantModelPreset { recommendedForCurrentHardware }
    static let routerModelID = "mlx-community/LFM2.5-ColBERT-350M-8bit"
    static let routerSizeLabel = "380 MB"

    /// Migrates legacy saved raw values cleanly.
    static func resolve(savedRawValue: String?) -> AssistantModelPreset? {
        guard let raw = savedRawValue, !raw.isEmpty else { return nil }
        if let direct = AssistantModelPreset(rawValue: raw) { return direct }
        if raw == "mlx-community/Qwen3.5-2B-8bit" { return .qwen35_2b_8bit }
        return nil
    }

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .qwen35_4b_nvfp4: "Drusio Standard"
        case .qwen35_2b_8bit:  "Drusio Compact"
        case .qwen25_3b_4bit:  "Drusio Fast"
        case .qwen35_4b_8bit:  "Drusio Precision"
        case .llama32_3b_4bit: "Drusio Lite"
        case .mistralNemo_3bit: "Drusio Extended"
        case .gptOss_20b_q4:   "Drusio Max"
        }
    }

    var shortBadge: String {
        switch self {
        case .qwen35_4b_nvfp4: "Standard"
        case .qwen35_2b_8bit:  "Compact"
        case .qwen25_3b_4bit:  "Fast"
        case .qwen35_4b_8bit:  "Precision"
        case .llama32_3b_4bit: "Lite"
        case .mistralNemo_3bit: "Extended"
        case .gptOss_20b_q4:   "Max"
        }
    }

    var sizeLabel: String {
        switch self {
        case .qwen35_4b_nvfp4: "2.4 GB"
        case .qwen35_2b_8bit:  "2.0 GB"
        case .qwen25_3b_4bit:  "1.8 GB"
        case .qwen35_4b_8bit:  "5.2 GB"
        case .llama32_3b_4bit: "1.8 GB"
        case .mistralNemo_3bit: "5.4 GB"
        case .gptOss_20b_q4:   "11.2 GB"
        }
    }

    var recommendedRAMGB: Int {
        switch self {
        case .qwen35_4b_nvfp4: 24
        case .qwen35_2b_8bit:  8
        case .qwen25_3b_4bit:  8
        case .qwen35_4b_8bit:  24
        case .llama32_3b_4bit: 8
        case .mistralNemo_3bit: 24
        case .gptOss_20b_q4:   32
        }
    }

    var summary: String {
        switch self {
        case .qwen35_4b_nvfp4:
            "Balanced depth and speed for Pro, Max, and Ultra Macs (≥ 24 GB RAM)."
        case .qwen35_2b_8bit:
            "Fast, low-memory profile tailored for 8–16 GB Apple Silicon Macs."
        case .qwen25_3b_4bit:
            "Fastest response profile for quick DruseScript generation."
        case .qwen35_4b_8bit:
            "Higher-precision profile for complex workflows on high-memory Macs."
        case .llama32_3b_4bit:
            "Lightweight alternative profile (~1.8 GB)."
        case .mistralNemo_3bit:
            "Extended-capacity profile for 24 GB+ Macs."
        case .gptOss_20b_q4:
            "Maximum-capacity profile for 32 GB+ Macs."
        }
    }

    /// True for Qwen3 / Qwen3.5 families whose chat template supports `enable_thinking: false`.
    var supportsDisableThinking: Bool {
        switch self {
        case .qwen35_4b_nvfp4, .qwen35_4b_8bit, .qwen35_2b_8bit: true
        case .qwen25_3b_4bit, .llama32_3b_4bit, .mistralNemo_3bit, .gptOss_20b_q4: false
        }
    }
}

/// Resolves MLX model directories from:
/// 1. An optional bundled directory inside `Druse.app/Contents/Resources/MLXModels/<org>--<repo>`
/// 2. The standard Hugging Face Hub cache (`~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/...`)
/// 3. The app's dedicated download cache via `HuggingFace.HubClient`
enum AssistantModelStorage {
    static var appCacheDirectory: URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return caches.appendingPathComponent("com.druse.app/MLXModels", isDirectory: true)
    }

    static var huggingFaceHubCacheDirectory: URL {
        if let custom = ProcessInfo.processInfo.environment["HF_HUB_CACHE"], !custom.isEmpty {
            return URL(fileURLWithPath: (custom as NSString).expandingTildeInPath, isDirectory: true)
        }
        if let hfHome = ProcessInfo.processInfo.environment["HF_HOME"], !hfHome.isEmpty {
            return URL(fileURLWithPath: (hfHome as NSString).expandingTildeInPath, isDirectory: true)
                .appendingPathComponent("hub", isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub", isDirectory: true)
    }

    /// Returns a complete local model snapshot directory if already bundled or cached on disk.
    static func localSnapshotURL(for modelID: String) -> URL? {
        let fm = FileManager.default
        let sanitized = modelID.replacingOccurrences(of: "/", with: "--")

        // 1. Optional bundled weights in Druse.app/Contents/Resources/MLXModels/
        if let bundled = Bundle.main.resourceURL?
            .appendingPathComponent("MLXModels/\(sanitized)", isDirectory: true),
           isCompleteModelDirectory(bundled, fileManager: fm)
        {
            return bundled
        }

        // 2. Standard Hugging Face Hub cache (~/.cache/huggingface/hub/models--<org>--<repo>/)
        let hfRepoDir = huggingFaceHubCacheDirectory
            .appendingPathComponent("models--\(sanitized)", isDirectory: true)
        if let snap = resolveHFSnapshot(in: hfRepoDir, fileManager: fm) {
            return snap
        }

        // 3. Druse app cache (if downloaded by HubClient into our cache)
        let appRepoDir = appCacheDirectory
            .appendingPathComponent("models--\(sanitized)", isDirectory: true)
        if let snap = resolveHFSnapshot(in: appRepoDir, fileManager: fm) {
            return snap
        }

        let directAppDir = appCacheDirectory.appendingPathComponent(sanitized, isDirectory: true)
        if isCompleteModelDirectory(directAppDir, fileManager: fm) {
            return directAppDir
        }

        return nil
    }

    /// Returns whether a model is already cached locally (no network download needed).
    static func isCachedLocally(_ modelID: String) -> Bool {
        localSnapshotURL(for: modelID) != nil
    }

    /// Approximate disk usage (bytes) of all locally cached Assistant models in Druse's app cache.
    static func appCacheByteSize() -> Int64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: appCacheDirectory,
            includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else { return 0 }
        var total: Int64 = 0
        for case let url as URL in enumerator {
            guard let vals = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
                  vals.isRegularFile == true,
                  let size = vals.fileSize
            else { continue }
            total += Int64(size)
        }
        return total
    }

    static func clearAppCache() throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: appCacheDirectory.path) {
            try fm.removeItem(at: appCacheDirectory)
        }
    }

    private static func resolveHFSnapshot(in repoDir: URL, fileManager fm: FileManager) -> URL? {
        let snapshotsDir = repoDir.appendingPathComponent("snapshots", isDirectory: true)
        // Prefer refs/main commit hash when available
        let mainRef = repoDir.appendingPathComponent("refs/main")
        if let rev = try? String(contentsOf: mainRef, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !rev.isEmpty
        {
            let candidate = snapshotsDir.appendingPathComponent(rev, isDirectory: true)
            if isCompleteModelDirectory(candidate, fileManager: fm) {
                return candidate
            }
        }
        guard let children = try? fm.contentsOfDirectory(
            at: snapshotsDir,
            includingPropertiesForKeys: [.contentModificationDateKey],
            options: [.skipsHiddenFiles]
        ) else { return nil }
        for dir in children where isCompleteModelDirectory(dir, fileManager: fm) {
            return dir
        }
        return nil
    }

    private static func isCompleteModelDirectory(_ dir: URL, fileManager fm: FileManager) -> Bool {
        guard fm.fileExists(atPath: dir.appendingPathComponent("config.json").path) else {
            return false
        }
        guard let items = try? fm.contentsOfDirectory(atPath: dir.path) else { return false }
        let hasWeights = items.contains { $0.hasSuffix(".safetensors") }
        let hasTokenizer = items.contains("tokenizer.json") || items.contains("tokenizer.model")
        return hasWeights && hasTokenizer
    }
}

/// `MLXLMCommon.Downloader` backed by local bundled/HF-cached snapshots first, falling back to
/// `HuggingFace.HubClient` with live download progress reporting.
struct DruseHubDownloader: MLXLMCommon.Downloader, Sendable {
    private let hubClient: HubClient

    init() {
        let cache = HubCache(cacheDirectory: AssistantModelStorage.appCacheDirectory)
        self.hubClient = HubClient(cache: cache)
    }

    func download(
        id: String,
        revision: String?,
        matching patterns: [String],
        useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {
        if !useLatest, let local = AssistantModelStorage.localSnapshotURL(for: id) {
            let done = Progress(totalUnitCount: 1)
            done.completedUnitCount = 1
            progressHandler(done)
            return local
        }
        guard let repoID = HuggingFace.Repo.ID(rawValue: id) else {
            throw DruseAssistantError.invalidModelID(id)
        }
        let rev = revision ?? "main"
        return try await hubClient.downloadSnapshot(
            of: repoID,
            revision: rev,
            matching: patterns,
            progressHandler: { progress in
                progressHandler(progress)
            }
        )
    }
}

enum DruseAssistantError: LocalizedError, Sendable {
    case invalidModelID(String)
    case modelNotLoaded
    case documentationMissing
    case invalidJSONResponse(String)
    case externalAPINotConfigured(String)
    case externalAPIRequestFailed(statusCode: Int, message: String)
    case externalAPIInvalidResponse(String)
    case cancelled

    var errorDescription: String? {
        switch self {
        case .invalidModelID(let id):
            "Invalid Hugging Face model ID '\(id)'."
        case .modelNotLoaded:
            "Assistant model is not loaded yet."
        case .documentationMissing:
            "Bundled Druse Assistant documentation could not be found."
        case .invalidJSONResponse(let detail):
            "Assistant returned malformed JSON: \(detail)"
        case .externalAPINotConfigured(let detail):
            "External API is not configured: \(detail)"
        case .externalAPIRequestFailed(let code, let message):
            "External API error (\(code)): \(message)"
        case .externalAPIInvalidResponse(let detail):
            "External API returned an unexpected response: \(detail)"
        case .cancelled:
            "Generation cancelled."
        }
    }
}
