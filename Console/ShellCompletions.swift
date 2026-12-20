// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

// MARK: - Shell completion scripts & dynamic CLI completer
//
// `druse --completions fish|zsh|bash` prints a thin completion script for the `druse` terminal
// command. Instead of baking a static table that goes stale whenever a command or option is
// added, the installed script delegates live to `druse --complete <shell> -- <words…>`.
//
// `druse --complete` runs in ~75 ms without creating an `AppViewModel` or window: it reads
// `HeadlessCLI.flags`, `DruseInterpreter.registry()` and lightweight on-disk caches (cached
// PDB IDs, saved Ligand Database entries, files in the working directory) through the exact
// same `ConsoleCompleter` engine that powers the in-app console and headless REPL.
//
// Adding any new command, subcommand, option, choice or completion hint therefore updates
// zsh, bash, fish, the headless REPL and the in-app console automatically in lockstep.

/// The shells `druse --completions` can generate a script for.
enum CompletionShell: String, CaseIterable, Sendable {
    case fish, zsh, bash

    var displayName: String {
        switch self {
        case .fish: "fish"
        case .zsh: "zsh"
        case .bash: "bash"
        }
    }
}

/// One candidate returned by `CLICompleter` for a shell's Tab completion.
struct CLICompletionCandidate: Equatable, Sendable {
    /// Text to insert for the current shell token.
    let word: String
    /// One-line description shown by zsh and fish.
    let summary: String
    /// True when the shell must not append a trailing space (`option=`, `folder/`, comma prefix).
    let noSpace: Bool
}

/// Computes terminal shell completions for `druse <args…>` from `HeadlessCLI.flags`,
/// `DruseInterpreter.registry()`, the working directory and lightweight disk caches.
struct CLICompleter {
    let commands: [ConsoleCommand]
    let directory: URL
    var snapshot: ConsoleCompletionSnapshot = .empty

    /// Computes completion candidates for `current` given the `preceding` shell words after `druse`.
    func complete(preceding: [String], current: String) -> [CLICompletionCandidate] {
        // 1. Value of a preceding CLI flag (`--log-level <Tab>`, `-c "..."`, etc.).
        if let prev = preceding.last, !hasCommandWord(beforeLastIn: preceding),
           let flagCandidates = flagValueCompletions(for: prev, current: current) {
            return flagCandidates
        }

        // 2. Partition preceding words into CLI flags vs positional command/script words.
        var commandWords: [String] = []
        var usedFlags = Set<String>()
        var skipNext = false
        let valueTakingFlags = Set(HeadlessCLI.flags.filter { $0.valueName != nil }.flatMap(\.names))
        let verbSet = Set(commands.map { $0.name.lowercased() })

        for token in preceding {
            if skipNext {
                skipNext = false
                continue
            }
            if let first = commandWords.first, !isScriptWord(first, verbs: verbSet) {
                commandWords.append(token)
                continue
            }
            if token == "--headless" { continue }
            if valueTakingFlags.contains(token) {
                usedFlags.insert(token)
                skipNext = true
            } else if token.hasPrefix("-") {
                usedFlags.insert(token)
            } else {
                commandWords.append(token)
            }
        }

        // 3. Before any command verb (or after a `.druse` script path): CLI flags + commands + `.druse` files.
        if commandWords.isEmpty {
            if current.hasPrefix("-") {
                return cliFlagCompletions(current: current, usedFlags: usedFlags)
            }
            let lower = current.lowercased()
            var results = commands.filter { $0.name.hasPrefix(lower) }.map {
                CLICompletionCandidate(word: $0.name, summary: $0.summary, noSpace: false)
            }
            let scripts = scriptPathCompletions(current: current)
            // Keep `.druse` scripts and folders alongside matching commands (or alone if typing a path).
            if results.isEmpty || current.contains("/") || current.hasPrefix(".") || current.hasPrefix("~") {
                results += scripts
            } else {
                results += scripts.filter { $0.word.lowercased().hasSuffix(".druse") }
            }
            return deduplicated(results)
        }

        if isScriptWord(commandWords[0], verbs: verbSet) {
            return cliFlagCompletions(current: current, usedFlags: usedFlags)
        }

        // 4. Inside a DruseScript command (`druse dock …`, `druse ligand show …`).
        if current.hasPrefix("-") {
            let label = commandWords.prefix(2).joined(separator: " ")
            return [
                CLICompletionCandidate(word: "--help", summary: "Show help for '\(label)'", noSpace: false),
                CLICompletionCandidate(word: "-h", summary: "Show help for '\(label)'", noSpace: false)
            ].filter { $0.word.hasPrefix(current) }
        }

        return commandLineCompletions(words: commandWords, current: current)
    }

    /// Formats candidates into the tab-separated wire format expected by the shell wrapper scripts.
    static func format(_ candidates: [CLICompletionCandidate], for shell: CompletionShell) -> String {
        candidates.map { item in
            let summary = sanitize(item.summary)
            switch shell {
            case .fish:
                return "\(item.word)\t\(summary)"
            case .zsh:
                let flag = item.noSpace ? "nospace" : ""
                return "\(item.word)\t\(summary)\t\(flag)"
            case .bash:
                let escaped = item.word.replacingOccurrences(of: " ", with: "\\ ")
                let flag = item.noSpace ? "nospace" : ""
                return "\(escaped)\t\(summary)\t\(flag)"
            }
        }.joined(separator: "\n") + (candidates.isEmpty ? "" : "\n")
    }

    // MARK: - Helpers

    /// True if a DruseScript command verb already appeared before the final element of `preceding`.
    private func hasCommandWord(beforeLastIn preceding: [String]) -> Bool {
        guard preceding.count > 1 else { return false }
        let valueTakingFlags = Set(HeadlessCLI.flags.filter { $0.valueName != nil }.flatMap(\.names))
        let verbSet = Set(commands.map { $0.name.lowercased() })
        var skip = false
        for token in preceding.dropLast() {
            if skip { skip = false; continue }
            if valueTakingFlags.contains(token) { skip = true; continue }
            if token.hasPrefix("-") { continue }
            if !isScriptWord(token, verbs: verbSet) { return true }
        }
        return false
    }

    private func isScriptWord(_ word: String, verbs: Set<String>) -> Bool {
        if word.lowercased().hasSuffix(".druse") || word.contains("/") { return true }
        guard !verbs.contains(word.lowercased()) else { return false }
        var isDir: ObjCBool = false
        let path = ConsoleBinder.resolvePath(word, relativeTo: directory).path
        return FileManager.default.fileExists(atPath: path, isDirectory: &isDir) && !isDir.boolValue
    }

    /// Completions for the value following a CLI flag (`--log-level`, `--cores`, `--completions`, `--var`, `-c`).
    private func flagValueCompletions(for flagName: String, current: String) -> [CLICompletionCandidate]? {
        let lower = current.lowercased()
        switch flagName {
        case "-c", "-e", "--eval":
            let completer = ConsoleCompleter(commands: commands, variables: [:], directory: directory, snapshot: snapshot)
            return completer.completions(for: current).map { item in
                let applied = item.applied(to: current)
                let noSpace = !applied.hasSuffix(" ")
                let word = noSpace ? applied : String(applied.dropLast())
                return CLICompletionCandidate(word: word, summary: item.summary, noSpace: noSpace)
            }

        case "--var":
            if let eq = current.firstIndex(of: "=") {
                let key = String(current[..<eq]).lowercased()
                let value = String(current[current.index(after: eq)...])
                if key == SessionVariable.onError {
                    return ["stop", "continue"]
                        .filter { $0.hasPrefix(value.lowercased()) }
                        .map { CLICompletionCandidate(word: "\(key)=\($0)", summary: "Script error policy", noSpace: false) }
                }
                if key == SessionVariable.scriptDirectory {
                    let completer = ConsoleCompleter(commands: commands, variables: [:], directory: directory, snapshot: snapshot)
                    let synthetic = "set script_dir=\(value)"
                    let start = synthetic.index(synthetic.startIndex, offsetBy: "set ".count)
                    return completer.completions(for: synthetic).map { item in
                        let raw = String(item.applied(to: synthetic)[start...])
                        let noSpace = !raw.hasSuffix(" ")
                        let cleaned = Self.unquoteShellToken(noSpace ? raw : String(raw.dropLast()))
                        return CLICompletionCandidate(word: cleaned, summary: item.summary, noSpace: noSpace)
                    }
                }
                return []
            }
            return [
                CLICompletionCandidate(word: "onerror=", summary: "stop or continue on failed statements", noSpace: true),
                CLICompletionCandidate(word: "script_dir=", summary: "Base folder for relative paths", noSpace: true)
            ].filter { $0.word.hasPrefix(lower) }

        case "--log-level":
            return LogVerbosity.allCases
                .filter { $0.rawValue.hasPrefix(lower) }
                .map { CLICompletionCandidate(word: $0.rawValue, summary: $0.summary, noSpace: false) }

        case "--cores":
            return (1...AppSettings.availableCores)
                .map(String.init)
                .filter { $0.hasPrefix(current) }
                .map { CLICompletionCandidate(word: $0, summary: "CPU core\($0 == "1" ? "" : "s")", noSpace: false) }

        case "--completions":
            return CompletionShell.allCases
                .filter { $0.rawValue.hasPrefix(lower) }
                .map { CLICompletionCandidate(word: $0.rawValue, summary: "Print \($0.displayName) completion script", noSpace: false) }

        default:
            return nil
        }
    }

    private func cliFlagCompletions(current: String, usedFlags: Set<String>) -> [CLICompletionCandidate] {
        let repeatable: Set<String> = ["--var", "-c", "-e", "--eval"]
        var results: [CLICompletionCandidate] = []
        for flag in HeadlessCLI.flags {
            let isRepeatable = flag.names.contains(where: repeatable.contains)
            if !isRepeatable && flag.names.contains(where: usedFlags.contains) { continue }
            for name in flag.names where name.hasPrefix(current) {
                results.append(CLICompletionCandidate(word: name, summary: flag.summary, noSpace: false))
            }
        }
        return results
    }

    private func scriptPathCompletions(current: String) -> [CLICompletionCandidate] {
        let syntheticCommand = ConsoleCommand(
            name: "__script__",
            summary: "",
            forms: [ConsoleForm(path: [], summary: "", arguments: [
                ConsoleParameter(name: "file", type: .path, summary: "DruseScript file",
                                 completion: .path(extensions: ["druse"]))
            ]) { _ in }]
        )
        let completer = ConsoleCompleter(commands: [syntheticCommand], variables: [:], directory: directory)
        let encoded = Self.encodeCurrentWord(current)
        let line = "__script__ " + encoded
        let tokenStart = line.index(line.startIndex, offsetBy: "__script__ ".count)
        return completer.completions(for: line).map { item in
            let applied = item.applied(to: line)
            let raw = String(applied[tokenStart...])
            let noSpace = !raw.hasSuffix(" ")
            let trimmed = noSpace ? raw : String(raw.dropLast())
            return CLICompletionCandidate(
                word: Self.unquoteShellToken(trimmed),
                summary: item.summary,
                noSpace: noSpace
            )
        }
    }

    /// Rebuilds the DruseScript line from shell words and converts `ConsoleCompleter` results back to shell tokens.
    private func commandLineCompletions(words: [String], current: String) -> [CLICompletionCandidate] {
        let prefix = DruseScriptQuoting.statement(fromShellWords: words)
        let encodedCurrent = Self.encodeCurrentWord(current)
        let line = prefix + " " + encodedCurrent
        let tokenStart = line.index(line.startIndex, offsetBy: prefix.count + 1)

        let completer = ConsoleCompleter(
            commands: commands,
            variables: [:],
            directory: directory,
            snapshot: snapshot
        )
        let items = completer.completions(for: line)
        let results = items.map { item -> CLICompletionCandidate in
            let applied = item.applied(to: line)
            let raw = tokenStart <= applied.endIndex ? String(applied[tokenStart...]) : item.text
            let noSpace = !raw.hasSuffix(" ")
            let trimmed = noSpace ? raw : String(raw.dropLast())
            return CLICompletionCandidate(
                word: Self.unquoteShellToken(trimmed),
                summary: item.summary,
                noSpace: noSpace
            )
        }
        return deduplicated(results)
    }

    /// Encodes the partial shell word so `ConsoleCompleter`'s line scanner treats it as a single word
    /// even when it contains spaces (e.g. `my\ protein.pdb` unquoted by the shell into `my protein.pdb`).
    private static func encodeCurrentWord(_ current: String) -> String {
        guard !current.isEmpty else { return "" }
        if let eq = current.firstIndex(of: "="), eq != current.startIndex {
            let key = current[..<eq]
            let val = String(current[current.index(after: eq)...])
            if val.contains(where: { $0.isWhitespace || $0 == ";" || $0 == "\"" }) {
                return String(key) + "=\"" + escape(val)
            }
            return current
        }
        if current.contains(where: { $0.isWhitespace || $0 == ";" || $0 == "\"" }) {
            return "\"" + escape(current)
        }
        return current
    }

    private static func escape(_ text: String) -> String {
        text.replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
    }

    /// Removes DruseScript double-quotes around a word or option value so the shell applies its own quoting.
    private static func unquoteShellToken(_ token: String) -> String {
        if let eq = token.firstIndex(of: "="), eq != token.startIndex {
            let key = String(token[...eq])
            let value = String(token[token.index(after: eq)...])
            return key + unquotePiece(value)
        }
        return unquotePiece(token)
    }

    private static func unquotePiece(_ text: String) -> String {
        guard text.hasPrefix("\"") else { return text }
        var body = String(text.dropFirst())
        if body.hasSuffix("\"") { body.removeLast() }
        var out = ""
        var i = body.startIndex
        while i < body.endIndex {
            let c = body[i]
            if c == "\\", body.index(after: i) < body.endIndex {
                i = body.index(after: i)
                switch body[i] {
                case "t": out.append("\t")
                case "n": out.append("\n")
                default: out.append(body[i])
                }
            } else {
                out.append(c)
            }
            i = body.index(after: i)
        }
        return out
    }

    private func deduplicated(_ items: [CLICompletionCandidate]) -> [CLICompletionCandidate] {
        var seen = Set<String>()
        return items.filter { seen.insert($0.word).inserted }
    }

    private static func sanitize(_ text: String) -> String {
        text.replacingOccurrences(of: "\t", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\r", with: " ")
    }
}

// MARK: - Shell completion script generator

/// Generates dynamic, auto-updating shell completion scripts for `druse` (fish, zsh, bash).
///
/// The generated scripts call `druse --complete <shell> -- …` live at Tab time, so they stay
/// automatically up to date whenever commands, subcommands, options or flags are added to Druse.
struct ShellCompletions {

    /// Builds the generator from a command registry (kept for API compatibility with `SettingsCommands`).
    init(commands: [ConsoleCommand] = []) {}

    /// Builds the generator from a view model (kept for API compatibility with `SettingsView`).
    @MainActor
    init(viewModel: AppViewModel) {}

    /// The completion script for `shell`, ready to be written to the shell's completion directory.
    func script(for shell: CompletionShell) -> String {
        switch shell {
        case .fish: fishScript()
        case .zsh: zshScript()
        case .bash: bashScript()
        }
    }

    /// Text every generated script carries in its header; `CommandLineInstaller` only replaces or
    /// removes completion files that contain it, so a hand-written script is never touched.
    static let signature = "# druse shell completions, generated by Druse"

    private var header: String {
        Self.signature + " (dynamic — updates automatically when Druse adds commands).\n"
            + "# Powered by 'druse --complete <shell>'. Re-install only if the completion protocol changes."
    }

    // MARK: - fish

    private func fishScript() -> String {
        """
        \(header)
        # Install: druse cli completions install shell=fish
        #   or:    druse --completions fish > ~/.config/fish/completions/druse.fish

        function __druse_complete --description 'Dynamic Tab completions from druse'
            set -l tokens (commandline -opc)
            set -l cmd $tokens[1]
            test -z "$cmd"; and set cmd druse
            set -e tokens[1]
            set -l cur (commandline -ct)
            $cmd --complete fish -- $tokens $cur 2>/dev/null
        end

        complete -c druse -e
        complete -c druse -f -a '(__druse_complete)'

        """
    }

    // MARK: - zsh

    private func zshScript() -> String {
        """
        #compdef druse
        \(header)
        # Install: druse cli completions install shell=zsh
        #   or:    druse --completions zsh > ~/.zfunc/_druse

        _druse() {
            local cmd=${words[1]:-druse}
            local -a cmd_words spaced nospaced
            cmd_words=("${(@)words[2,CURRENT]}")
            local out word desc flag escaped
            out=$("$cmd" --complete zsh -- "${cmd_words[@]}" 2>/dev/null) || return
            while IFS=$'\\t' read -r word desc flag; do
                [[ -z $word ]] && continue
                escaped=${word//:/\\:}
                if [[ $flag == *nospace* ]]; then
                    nospaced+=("${escaped}:${desc}")
                else
                    spaced+=("${escaped}:${desc}")
                fi
            done <<< "$out"
            (( ${#spaced} )) && _describe -t commands 'druse' spaced
            (( ${#nospaced} )) && _describe -t options 'druse option' nospaced -S ''
        }

        if [[ $funcstack[1] == _druse ]]; then
            _druse "$@"
        else
            compdef _druse druse
        fi

        """
    }

    // MARK: - bash

    private func bashScript() -> String {
        """
        \(header)
        # Install: druse cli completions install shell=bash
        #   or:    druse --completions bash > ~/.local/share/bash-completion/completions/druse
        # Works with macOS bash 3.2 and bash 4/5.

        _druse() {
            COMPREPLY=()
            local line=${COMP_LINE:0:$COMP_POINT}
            local cur=''
            [[ $line == *[[:space:]] ]] || cur=${line##*[[:space:]]}
            local -a tokens
            read -r -a tokens <<< "${line%"$cur"}"
            local cmd=${tokens[0]:-druse}
            tokens=("${tokens[@]:1}")
            local strip=''
            if [[ $COMP_WORDBREAKS == *=* && $cur == *=* ]]; then
                strip=${cur%"${cur##*=}"}
            fi
            local word desc flag has_nospace=0
            while IFS=$'\\t' read -r word desc flag; do
                [[ -z $word ]] && continue
                COMPREPLY+=("${word#"$strip"}")
                [[ $flag == *nospace* ]] && has_nospace=1
            done < <("$cmd" --complete bash -- ${tokens[@]+"${tokens[@]}"} "$cur" 2>/dev/null)
            if (( has_nospace )) && type compopt >/dev/null 2>&1; then
                compopt -o nospace
            fi
        }

        complete -F _druse druse

        """
    }
}

/// A console output that drops everything: used when an interpreter is built only to inspect its
/// command registry.
final class DiscardingConsoleOutput: ConsoleOutput {
    func emit(_ kind: ConsoleOutputKind, _ text: String) {}
}
