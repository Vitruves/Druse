// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Structured JSON output enforced via `MLXGuidedGeneration` (XGrammar JSON Schema).
/// Supports a 2-hop router flow: if the response LLM lacks a help sheet, it emits
/// `kind = "need_docs"` with a concise `search_query` for `LFM2.5-ColBERT-350M-8bit`.
struct AssistantStructuredResponse: Codable, Sendable, Equatable {
    enum Kind: String, Codable, Sendable {
        case answer
        case script
        case needDocs = "need_docs"
    }

    let kind: Kind
    let answer: String
    let commands: [String]
    let cliCommand: String
    let searchQuery: String

    enum CodingKeys: String, CodingKey {
        case kind
        case answer
        case commands
        case cliCommand = "cli_command"
        case searchQuery = "search_query"
    }

    init(
        kind: Kind,
        answer: String,
        commands: [String],
        cliCommand: String,
        searchQuery: String = ""
    ) {
        self.kind = kind
        self.answer = answer
        self.commands = commands
        self.cliCommand = cliCommand
        self.searchQuery = searchQuery
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        answer = try c.decodeIfPresent(String.self, forKey: .answer) ?? ""
        commands = try c.decodeIfPresent([String].self, forKey: .commands) ?? []
        cliCommand = try c.decodeIfPresent(String.self, forKey: .cliCommand) ?? ""
        searchQuery = try c.decodeIfPresent(String.self, forKey: .searchQuery) ?? ""
        if let decodedKind = try c.decodeIfPresent(Kind.self, forKey: .kind) {
            kind = decodedKind
        } else if !searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            kind = .needDocs
        } else {
            kind = commands.isEmpty ? .answer : .script
        }
    }

    /// Strict JSON Schema compiled into an XGrammar constraint by `MLXGuidedGeneration`
    /// for Hop 1 (allows `"need_docs"` + `"search_query"` to query ColBERT on demand).
    static let jsonSchema: String = """
    {
      "type": "object",
      "properties": {
        "kind": {
          "type": "string",
          "enum": ["answer", "script", "need_docs"]
        },
        "answer": {
          "type": "string"
        },
        "commands": {
          "type": "array",
          "items": {
            "type": "string"
          }
        },
        "cli_command": {
          "type": "string"
        },
        "search_query": {
          "type": "string"
        }
      },
      "required": ["kind", "answer", "commands", "cli_command", "search_query"],
      "additionalProperties": false
    }
    """

    /// Final-hop JSON Schema (disallows `"need_docs"` so Hop 2 always returns `"answer"` or `"script"`).
    static let finalJsonSchema: String = """
    {
      "type": "object",
      "properties": {
        "kind": {
          "type": "string",
          "enum": ["answer", "script"]
        },
        "answer": {
          "type": "string"
        },
        "commands": {
          "type": "array",
          "items": {
            "type": "string"
          }
        },
        "cli_command": {
          "type": "string"
        },
        "search_query": {
          "type": "string"
        }
      },
      "required": ["kind", "answer", "commands", "cli_command", "search_query"],
      "additionalProperties": false
    }
    """

    /// Parses raw model output into `AssistantStructuredResponse`, tolerating accidental
    /// markdown fences or leading/trailing whitespace if guided generation was bypassed.
    static func parse(from rawText: String) throws -> AssistantStructuredResponse {
        var trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)

        // Strip any stray <think>...</think> block if a non-Qwen3.5 reasoning model emitted one
        if let thinkEnd = trimmed.range(of: "</think>") {
            trimmed = String(trimmed[thinkEnd.upperBound...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }

        if trimmed.hasPrefix("```") {
            let lines = trimmed.components(separatedBy: .newlines)
            let stripped = lines.dropFirst().dropLast(lines.last?.trimmingCharacters(in: .whitespaces) == "```" ? 1 : 0)
            trimmed = stripped.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        }

        if let data = trimmed.data(using: .utf8),
           let decoded = try? JSONDecoder().decode(AssistantStructuredResponse.self, from: data)
        {
            return decoded.normalized()
        }

        if let open = trimmed.firstIndex(of: "{"),
           let close = trimmed.lastIndex(of: "}"),
           open < close
        {
            let slice = String(trimmed[open...close])
            if let data = slice.data(using: .utf8),
               let decoded = try? JSONDecoder().decode(AssistantStructuredResponse.self, from: data)
            {
                return decoded.normalized()
            }
        }

        throw DruseAssistantError.invalidJSONResponse(String(trimmed.prefix(200)))
    }

    /// Lenient parser for external API providers that may occasionally return plain prose instead
    /// of strictly adhering to the JSON schema.
    static func parseExternal(from rawText: String) -> AssistantStructuredResponse {
        if let parsed = try? parse(from: rawText) {
            return parsed
        }
        var cleaned = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        if let thinkEnd = cleaned.range(of: "</think>") {
            cleaned = String(cleaned[thinkEnd.upperBound...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return AssistantStructuredResponse(
            kind: .answer,
            answer: cleaned,
            commands: [],
            cliCommand: "",
            searchQuery: ""
        )
    }

    /// Cleans up command array elements (splits accidental `;` or multi-line entries cleanly).
    func normalized() -> AssistantStructuredResponse {
        let trimmedSearch = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        if kind == .needDocs && !trimmedSearch.isEmpty {
            return AssistantStructuredResponse(
                kind: .needDocs,
                answer: answer.trimmingCharacters(in: .whitespacesAndNewlines),
                commands: [],
                cliCommand: "",
                searchQuery: trimmedSearch
            )
        }
        let cleanedCommands = commands
            .flatMap { $0.components(separatedBy: .newlines) }
            .map { line -> String in
                var trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.hasPrefix("druse ") {
                    trimmed = String(trimmed.dropFirst("druse ".count))
                        .trimmingCharacters(in: .whitespaces)
                }
                return trimmed
            }
            .filter { !$0.isEmpty }
        let effectiveKind: Kind = cleanedCommands.isEmpty ? .answer : .script
        return AssistantStructuredResponse(
            kind: effectiveKind,
            answer: answer.trimmingCharacters(in: .whitespacesAndNewlines),
            commands: cleanedCommands,
            cliCommand: cliCommand.trimmingCharacters(in: .whitespacesAndNewlines),
            searchQuery: ""
        )
    }

    /// Joined multi-line DruseScript ready to execute in `ConsoleSession` or save as `.druse`.
    var runnableScript: String {
        commands.joined(separator: "\n")
    }

    /// Auto-synthesized headless CLI invocation if the model did not provide one explicitly.
    var effectiveCLICommand: String {
        if !cliCommand.isEmpty { return cliCommand }
        guard !commands.isEmpty else { return "" }
        let inline = commands
            .filter { !$0.hasPrefix("#") }
            .joined(separator: "; ")
        guard !inline.isEmpty else { return "" }
        let escaped = inline.replacingOccurrences(of: "'", with: "'\\''")
        return "druse -c '\(escaped)'"
    }
}

// MARK: - Live DruseScript Validation

/// Result of checking a generated DruseScript against Druse's real parser & command registry.
struct AssistantScriptValidation: Sendable, Equatable {
    struct Issue: Identifiable, Sendable, Equatable {
        let id = UUID()
        let line: Int
        let command: String
        let message: String
    }

    let statementCount: Int
    let issues: [Issue]

    var isValid: Bool { statementCount > 0 && issues.isEmpty }
}

enum AssistantScriptValidator {
    /// Parses and statically binds every command line against `DruseInterpreter.registry()`
    /// without executing anything.
    @MainActor
    static func validate(commands: [String]) -> AssistantScriptValidation {
        let source = commands.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !source.isEmpty else {
            return AssistantScriptValidation(statementCount: 0, issues: [])
        }

        let parsed: [ScriptStatement]
        switch DruseScriptParser.parse(source) {
        case .success(let statements):
            parsed = statements
        case .failure(let syntaxError):
            return AssistantScriptValidation(
                statementCount: 0,
                issues: [
                    AssistantScriptValidation.Issue(
                        line: syntaxError.location.line,
                        command: source,
                        message: syntaxError.message
                    )
                ]
            )
        }

        let registry = DruseInterpreter.registry()
        let commandsByName = Dictionary(uniqueKeysWithValues: registry.map { ($0.name, $0) })
        let baseDir = FileManager.default.homeDirectoryForCurrentUser

        var issues: [AssistantScriptValidation.Issue] = []
        var validCount = 0

        for statement in parsed {
            switch statement {
            case .assignment:
                validCount += 1
            case .command(let cmd):
                guard let spec = commandsByName[cmd.verb] else {
                    issues.append(.init(
                        line: cmd.location.line,
                        command: cmd.source,
                        message: "Unknown command '\(cmd.verb)'."
                    ))
                    continue
                }
                // Skip strict value-type binding when the line uses $variables (substituted at runtime)
                if cmd.source.contains("$") {
                    validCount += 1
                    continue
                }
                do {
                    _ = try ConsoleBinder.bind(cmd, to: spec, baseDirectory: baseDir)
                    validCount += 1
                } catch let error as ConsoleError {
                    let firstLine = error.message.components(separatedBy: .newlines).first ?? error.message
                    issues.append(.init(
                        line: cmd.location.line,
                        command: cmd.source,
                        message: firstLine
                    ))
                } catch {
                    issues.append(.init(
                        line: cmd.location.line,
                        command: cmd.source,
                        message: error.localizedDescription
                    ))
                }
            }
        }

        return AssistantScriptValidation(statementCount: validCount + issues.count, issues: issues)
    }
}
