// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import XCTest
@testable import Druse

final class AssistantTests: XCTestCase {

    func testBundledKnowledgeBaseLoadsAllTopics() throws {
        let kb = try AssistantKnowledgeBase.loadBundled()
        XCTAssertEqual(kb.topics.count, 29)
        XCTAssertTrue(kb.topics.contains { $0.id == "drusio_assistant" })
        XCTAssertTrue(kb.topics.contains { $0.id == "drusescript_recipes" })
        XCTAssertTrue(kb.topics.contains { $0.id == "studio_workspace_ui" })
        XCTAssertTrue(kb.topics.contains { $0.id == "sketcher_pharmacophore_2d" })
        XCTAssertTrue(kb.topics.contains { $0.id == "apple_silicon_performance" })
        for topic in kb.topics {
            let text = kb.documentationBlock(for: [topic])
            XCTAssertFalse(text.isEmpty, "Expected non-empty markdown for topic \(topic.id)")
        }
    }

    func testHybridTopicRoutingCombinesDeciderAndKeywords() throws {
        let kb = try AssistantKnowledgeBase.loadBundled()
        let selected = kb.selectTopics(
            for: "Fetch 1HSG, prep without waters, dock with drusina, check rmsd and export complex",
            deciderProbabilities: [
                "prep_cleanup_repair": 0.84,
                "dock_core_algorithms": 0.83,
                "interpret_poses_validity": 0.78,
                "visualization_export": 0.75
            ],
            maxTopics: 2
        )
        let ids = Set(selected.map(\.id))
        XCTAssertTrue(ids.contains("prep_cleanup_repair"))
        XCTAssertTrue(ids.contains("dock_core_algorithms"))
        XCTAssertEqual(selected.count, 2)

        // Second-hop exclusion must not return already-loaded sheets
        let hop2 = kb.selectTopics(
            for: "check rmsd and export complex",
            deciderProbabilities: [
                "prep_cleanup_repair": 0.84,
                "dock_core_algorithms": 0.83,
                "interpret_poses_validity": 0.82,
                "visualization_export": 0.80
            ],
            excluding: ids,
            maxTopics: 2
        )
        XCTAssertFalse(hop2.contains { ids.contains($0.id) })
        XCTAssertTrue(hop2.contains { $0.id == "interpret_poses_validity" })
    }

    func testColBERTPassagesAndDigestAreDeterministic() throws {
        let kb = try AssistantKnowledgeBase.loadBundled()
        let digest1 = kb.contentDigest()
        let digest2 = kb.contentDigest()
        XCTAssertEqual(digest1.count, 16)
        XCTAssertEqual(digest1, digest2)

        let passages = kb.colbertPassages()
        XCTAssertGreaterThanOrEqual(passages.count, kb.topics.count)
        let coveredIDs = Set(passages.map(\.topicID))
        XCTAssertEqual(coveredIDs.count, kb.topics.count)
    }

    func testStructuredResponseParsesNeedDocsSearchQuery() throws {
        let raw = """
        {"kind":"need_docs","answer":"","commands":[],"cli_command":"","search_query":"PLIF filter and CSV export options"}
        """
        let parsed = try AssistantStructuredResponse.parse(from: raw)
        XCTAssertEqual(parsed.kind, .needDocs)
        XCTAssertEqual(parsed.searchQuery, "PLIF filter and CSV export options")
        XCTAssertTrue(parsed.commands.isEmpty)
        XCTAssertEqual(parsed.effectiveCLICommand, "")
    }

    func testStructuredResponseStripsLeadingDruseFromCommands() throws {
        let raw = """
        {"kind":"script","answer":"QSAR pipeline","commands":["druse qsar fetch chembl CHEMBL203","qsar train model=xgb"],"cli_command":""}
        """
        let parsed = try AssistantStructuredResponse.parse(from: raw)
        XCTAssertEqual(parsed.commands, ["qsar fetch chembl CHEMBL203", "qsar train model=xgb"])
    }

    func testHardwareAdaptivePresetSelection() {
        let baseMac = AssistantHardwareProfile(ramGB: 16, gpuCores: 10, gpuName: "Apple M3")
        XCTAssertEqual(AssistantModelPreset.recommended(for: baseMac), .qwen35_2b_8bit)

        let m2Air = AssistantHardwareProfile(ramGB: 24, gpuCores: 10, gpuName: "Apple M2")
        XCTAssertEqual(AssistantModelPreset.recommended(for: m2Air), .qwen35_2b_8bit)

        let proMac = AssistantHardwareProfile(ramGB: 24, gpuCores: 16, gpuName: "Apple M4 Pro")
        XCTAssertEqual(AssistantModelPreset.recommended(for: proMac), .qwen35_4b_nvfp4)

        let maxMac = AssistantHardwareProfile(ramGB: 64, gpuCores: 40, gpuName: "Apple M3 Max")
        XCTAssertEqual(AssistantModelPreset.recommended(for: maxMac), .qwen35_4b_nvfp4)
    }

    func testMultiClauseQuerySplittingForCompoundPrompts() {
        let simple = AssistantKnowledgeBase.queryClauses(for: "Why is DrusML1 -92?")
        XCTAssertEqual(simple.count, 1)

        let compound = AssistantKnowledgeBase.queryClauses(
            for: "Dock acrylamide covalently onto A:CYS145 of 6LU7, then compute PLIF fingerprints and export to CSV"
        )
        XCTAssertGreaterThanOrEqual(compound.count, 3)
    }

    func testStructuredResponseParsesStrictAndFencedJSON() throws {
        let strict = """
        {"kind":"script","answer":"Docking pipeline","commands":["fetch 1HSG","prep waters=remove"],"cli_command":""}
        """
        let parsed = try AssistantStructuredResponse.parse(from: strict)
        XCTAssertEqual(parsed.kind, .script)
        XCTAssertEqual(parsed.commands, ["fetch 1HSG", "prep waters=remove"])
        XCTAssertEqual(parsed.effectiveCLICommand, "druse -c 'fetch 1HSG; prep waters=remove'")

        let fenced = """
        <think>reasoning</think>
        ```json
        {"kind":"answer","answer":"Drusina adds 14 terms.","commands":[],"cli_command":""}
        ```
        """
        let parsed2 = try AssistantStructuredResponse.parse(from: fenced)
        XCTAssertEqual(parsed2.kind, .answer)
        XCTAssertTrue(parsed2.commands.isEmpty)
        XCTAssertEqual(parsed2.effectiveCLICommand, "")
    }

    func testEveryBundledTopicHasAnAvatarExpression() throws {
        let kb = try AssistantKnowledgeBase.loadBundled()
        for topic in kb.topics {
            XCTAssertNotNil(AssistantExpression(topicID: topic.id), "No avatar expression for topic \(topic.id)")
        }
        XCTAssertEqual(AssistantExpression(topicID: "dock_core_algorithms"), .docking)
        XCTAssertNil(AssistantExpression(topicID: "unknown_topic"))
    }

    func testAvatarFidgetsWhileRestingThenDozes() {
        XCTAssertEqual(AssistantExpression.resting(after: 2).expression, .idle)
        let glance = AssistantExpression.resting(after: 40)
        XCTAssertEqual(glance.expression, .lookingAround)
        XCTAssertEqual(glance.time, 1, accuracy: 1e-9)
        XCTAssertEqual(AssistantExpression.resting(after: 52).expression, .stretching)
        XCTAssertEqual(AssistantExpression.resting(after: 300).expression, .dozing)
    }

    func testAvatarPosesAreFiniteAndTurnsTakeTheShortWay() {
        for expression in AssistantExpression.allCases {
            for time in [0, 0.35, 1.7, 3600.2] {
                let pose = expression.pose(at: time)
                let values = pose.shards.flatMap { [$0.slide, $0.rise, $0.lean, $0.twist, $0.swing, $0.scale] }
                    + [pose.crownSpin, pose.scale, pose.coreSpin, pose.coreScale, pose.glow, pose.eyeOpen, pose.eyeSize]
                XCTAssertTrue(values.allSatisfy(\.isFinite), "\(expression) at \(time)s")
                XCTAssertGreaterThan(pose.eyeOpen, 0, "\(expression) at \(time)s")
            }
        }

        // From 3 rad to −3 rad the short way is forwards through π, not back through zero.
        var pose = AssistantAvatarPose()
        pose.crownSpin = 3
        var target = AssistantAvatarPose()
        target.crownSpin = -3
        pose.approach(target, fraction: 0.5)
        XCTAssertEqual(abs(pose.crownSpin), .pi, accuracy: 1e-3)
    }

    func testAvatarOrbitKeepsACrystalAtItsRadiusFromTheCore() {
        var pose = AssistantAvatarPose()
        pose.orbit(2, radius: 2.5, inclination: 1, node: 0.6, along: 1.9)
        let inPlane = AssistantAvatarPose.restRadii[2] + pose.shards[2].slide
        XCTAssertEqual(hypot(inPlane, pose.shards[2].rise), 2.5, accuracy: 1e-4)
        XCTAssertGreaterThan(pose.shards[2].rise, 0)
    }

    @MainActor
    func testScriptValidatorAcceptsValidDruseScriptAndFlagsInvalidOptions() {
        let valid = AssistantScriptValidator.validate(commands: [
            "fetch 1HSG chains=A,B waters=remove",
            "prep ph=7.4 charges=gasteiger",
            "pocket detect method=ligand",
            "dock scoring=drusina preset=standard",
            "rmsd reference top=5",
            "export complex 1 best_complex.pdb"
        ])
        XCTAssertTrue(valid.isValid, "Unexpected issues: \(valid.issues)")
        XCTAssertEqual(valid.statementCount, 6)

        let invalid = AssistantScriptValidator.validate(commands: [
            "dock method=drusina",
            "nonexistentcmd foo=bar"
        ])
        XCTAssertFalse(invalid.isValid)
        XCTAssertEqual(invalid.issues.count, 2)
    }

    func testExternalAPIConfigValidationAndEndpointNormalization() {
        let missingKey = AssistantExternalAPIConfig(
            provider: .openRouter,
            customBaseURL: "",
            apiKey: "   ",
            modelName: "anthropic/claude-sonnet-4"
        )
        XCTAssertFalse(missingKey.isConfigured)
        XCTAssertNotNil(missingKey.validationError)

        let missingModel = AssistantExternalAPIConfig(
            provider: .openRouter,
            customBaseURL: "",
            apiKey: "sk-or-v1-test",
            modelName: ""
        )
        XCTAssertFalse(missingModel.isConfigured)
        XCTAssertNotNil(missingModel.validationError)

        let validOpenRouter = AssistantExternalAPIConfig(
            provider: .openRouter,
            customBaseURL: "",
            apiKey: "sk-or-v1-test",
            modelName: "anthropic/claude-sonnet-4:beta"
        )
        XCTAssertTrue(validOpenRouter.isConfigured)
        XCTAssertTrue(validOpenRouter.isOpenRouterEndpoint)
        XCTAssertEqual(validOpenRouter.resolvedEndpointURL?.absoluteString, "https://openrouter.ai/api/v1/chat/completions")
        XCTAssertEqual(validOpenRouter.shortBadge, "claude-sonnet-4")

        // Custom OpenAI-compatible server (e.g. local Ollama) may omit API key
        let localCustom = AssistantExternalAPIConfig(
            provider: .custom,
            customBaseURL: "http://localhost:11434/v1",
            apiKey: "",
            modelName: "qwen3:14b"
        )
        XCTAssertTrue(localCustom.isConfigured)
        XCTAssertEqual(localCustom.resolvedEndpointURL?.absoluteString, "http://localhost:11434/v1/chat/completions")
        XCTAssertEqual(
            AssistantExternalAPIConfig.normalizeCompletionsURL("https://openrouter.ai/api/v1")?.absoluteString,
            "https://openrouter.ai/api/v1/chat/completions"
        )
        XCTAssertEqual(
            AssistantExternalAPIConfig.normalizeCompletionsURL("https://example.com")?.absoluteString,
            "https://example.com/v1/chat/completions"
        )
        XCTAssertNil(AssistantExternalAPIConfig.normalizeCompletionsURL("not-a-url"))
    }

    func testExternalAPIKeyStorePersistsWithPrivatePermissions() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("druse-key-test-\(UUID().uuidString)", isDirectory: true)
        let file = dir.appendingPathComponent("assistant_api_key")
        defer { try? FileManager.default.removeItem(at: dir) }

        XCTAssertEqual(AssistantAPIKeyStore.load(from: file), "")
        AssistantAPIKeyStore.save("  sk-or-v1-secret  ", to: file)
        XCTAssertEqual(AssistantAPIKeyStore.load(from: file), "sk-or-v1-secret")

        let attrs = try FileManager.default.attributesOfItem(atPath: file.path)
        let perms = (attrs[.posixPermissions] as? NSNumber)?.intValue
        XCTAssertEqual(perms, 0o600)

        AssistantAPIKeyStore.save("", to: file)
        XCTAssertEqual(AssistantAPIKeyStore.load(from: file), "")
        XCTAssertFalse(FileManager.default.fileExists(atPath: file.path))
    }

    func testExternalAPISSEParsingAndLenientResponseFallback() {
        XCTAssertEqual(AssistantExternalAPIClient.parseSSELine(": openrouter keepalive"), .ignore)
        XCTAssertEqual(AssistantExternalAPIClient.parseSSELine("data: [DONE]"), .done)

        let chunk = #"data: {"choices":[{"delta":{"content":"Hello"}}],"usage":{"completion_tokens":12}}"#
        XCTAssertEqual(
            AssistantExternalAPIClient.parseSSELine(chunk),
            .delta(text: "Hello", usageTokens: 12)
        )

        let errJSON = Data(#"{"error":{"message":"Invalid API key"}}"#.utf8)
        XCTAssertEqual(AssistantExternalAPIClient.extractErrorMessage(from: errJSON), "Invalid API key")
        XCTAssertTrue(AssistantExternalAPIClient.isResponseFormatRejection("response_format json_object is not supported"))

        let missingKind = #"{"answer":"Use Drusina for redocking.","commands":["dock scoring=drusina"]}"#
        let parsedJSON = AssistantStructuredResponse.parseExternal(from: missingKind)
        XCTAssertEqual(parsedJSON.kind, .script)
        XCTAssertEqual(parsedJSON.commands, ["dock scoring=drusina"])

        let plain = "<think>internal</think>\nUse `prep waters=remove` before docking."
        let parsedPlain = AssistantStructuredResponse.parseExternal(from: plain)
        XCTAssertEqual(parsedPlain.kind, .answer)
        XCTAssertEqual(parsedPlain.answer, "Use `prep waters=remove` before docking.")
        XCTAssertTrue(parsedPlain.commands.isEmpty)
    }

    func testOpenRouterFreeCatalogFiltersOnlyZeroCostModelsInPriorityOrder() throws {
        let catalogJSON = Data("""
        {
          "data": [
            {"id": "liquid/lfm-3-1.7b:free", "pricing": {"prompt": "0", "completion": "0.0"}},
            {"id": "z-ai/glm-5.3:free", "pricing": {"prompt": "0.000001", "completion": "0"}},
            {"id": "nvidia/nemotron-3.5-lightning:free", "pricing": {"prompt": 0, "completion": 0}}
          ]
        }
        """.utf8)

        let confirmed = OpenRouterFreeCatalog.filterConfirmedFreeModels(from: catalogJSON)
        XCTAssertEqual(confirmed, [
            "nvidia/nemotron-3.5-lightning:free",
            "liquid/lfm-3-1.7b:free"
        ])

        let probe = OpenRouterFreeProbeResult(
            isOnline: true,
            confirmedFreeModels: confirmed,
            selectedModel: "liquid/lfm-3-1.7b:free",
            unavailableModels: ["nvidia/nemotron-3.5-lightning:free"],
            authError: nil
        )
        XCTAssertTrue(probe.hasHealthyFreeModel)
        XCTAssertEqual(probe.prioritizedModels, [
            "liquid/lfm-3-1.7b:free",
            "nvidia/nemotron-3.5-lightning:free"
        ])

        let offline = OpenRouterFreeProbeResult(
            isOnline: false,
            confirmedFreeModels: [],
            selectedModel: nil,
            unavailableModels: [],
            authError: nil
        )
        XCTAssertFalse(offline.hasHealthyFreeModel)
        XCTAssertTrue(offline.prioritizedModels.isEmpty)

        let freeConfig = AssistantExternalAPIConfig(
            provider: .openRouter,
            customBaseURL: "",
            apiKey: "sk-or-v1-test",
            modelName: "",
            useOpenRouterFreeFallback: true,
            fallbackModels: probe.prioritizedModels
        )
        XCTAssertTrue(freeConfig.isConfigured)
        XCTAssertTrue(freeConfig.isUsingFreeFallback)
        XCTAssertEqual(freeConfig.candidateModels, probe.prioritizedModels)
        XCTAssertEqual(freeConfig.shortBadge, "lfm-3-1.7b")
    }

    func testBuildUserPromptUsesFullMarkdownSheetsWhenChunksAreNil() throws {
        let kb = try AssistantKnowledgeBase.loadBundled()
        let drusioTopic = try XCTUnwrap(kb.topics.first { $0.id == "drusio_assistant" })

        let fullPrompt = kb.buildUserPrompt(
            question: "How do I get a free OpenRouter API key?",
            selectedTopics: [drusioTopic],
            retrievedChunks: nil,
            workspaceSummary: nil,
            allowDocLookup: true
        )
        XCTAssertTrue(fullPrompt.contains("[DRUSE HELP DOCUMENTATION]"))
        XCTAssertTrue(fullPrompt.contains("openrouter.ai/keys"))
        XCTAssertTrue(fullPrompt.contains("z-ai/glm-5.3:free"))

        let excerptPrompt = kb.buildUserPrompt(
            question: "How do I get a free OpenRouter API key?",
            selectedTopics: [drusioTopic],
            retrievedChunks: ["short excerpt"],
            workspaceSummary: nil,
            allowDocLookup: true
        )
        XCTAssertTrue(excerptPrompt.contains("[DRUSE HELP EXCERPTS]"))
    }
}
