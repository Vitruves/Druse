// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Darwin

// MARK: - Headless DruseScript runner
//
// `Druse --headless script.druse`, `Druse --headless -c "cmd; cmd"` (alias `--eval`), `Druse --headless <command>
// [args…]` (one statement given as shell words), or `Druse --headless` reading stdin (an interactive prompt with
// line editing, history and described Tab completion on a terminal; one script otherwise). `-i` keeps the prompt
// open after a script, `-c` or command, with everything it loaded. `Druse --completions <shell>` prints a thin
// dynamic shell completion script powered by `Druse --complete <shell> -- <words…>`.
// Runs on the main actor with no SwiftUI scene and no Dock icon.
// Exit codes: 0 success, 1 a command failed, 2 usage or syntax error, 130 interrupted.

/// The command-line flags of headless mode: the single source for `--help` and dynamic shell completions.
enum HeadlessCLI {
    /// One command-line flag: its names, value placeholder, completion values and summary.
    struct Flag: Sendable {
        let names: [String]
        /// Placeholder of the value the flag takes; nil for switches.
        let valueName: String?
        /// Values offered by shell completion (empty: free text).
        var valueChoices: [String] = []
        let summary: String
    }

    static let flags: [Flag] = [
        Flag(names: ["-c", "-e", "--eval"], valueName: "source",
             summary: "Run the given statements (';' or newline separated)"),
        Flag(names: ["-i", "--interactive"], valueName: nil,
             summary: "After the script, -c or command, stay in the interactive prompt with its state"),
        Flag(names: ["--var"], valueName: "name=value",
             summary: "Predefine $name (repeatable)"),
        Flag(names: ["--cores"], valueName: "N",
             valueChoices: (1...AppSettings.availableCores).map(String.init),
             summary: "CPU cores for this run (overrides Settings ▸ Performance)"),
        Flag(names: ["--log-level"], valueName: "level",
             valueChoices: LogVerbosity.allCases.map(\.rawValue),
             summary: "Activity log mirrored to stderr (default from Settings, normally warn)"),
        Flag(names: ["--echo"], valueName: nil,
             summary: "Echo each statement to stderr before running it"),
        Flag(names: ["--completions"], valueName: "shell",
             valueChoices: CompletionShell.allCases.map(\.rawValue),
             summary: "Print the dynamic shell completion script for fish, zsh or bash"),
        Flag(names: ["-V", "--version"], valueName: nil,
             summary: "Print the Druse version and build number"),
        Flag(names: ["-h", "--help"], valueName: nil,
             summary: "Show this help (or use 'druse <command> --help')")
    ]

    /// Formatted version string shared by `--version` and the `version` command.
    static var versionString: String {
        let info = Bundle.main.infoDictionary
        let version = info?["CFBundleShortVersionString"] as? String ?? "dev"
        let build = info?["CFBundleVersion"] as? String ?? "0"
        return "Druse \(version) (build \(build))"
    }

    /// The `--help` text: invocation forms, the two modes, every command by category, the flags,
    /// examples and exit codes.
    @MainActor
    static func usage(style: ConsoleTextStyle) -> String {
        var lines = [style.command("druse") + " — run Druse from the terminal: DruseScript commands, no window",
                     style.dim("('druse' is 'Druse.app/Contents/MacOS/Druse --headless')")]

        lines += ["", style.heading("Usage")]
        lines += style.columns([
            ("druse", "Open the interactive prompt (REPL) with Tab completion & history"),
            ("druse <command> [args…] [key=value…]", "Run one command, then exit (add '--help' for command details)"),
            ("druse <script.druse>", "Run a script file, then exit"),
            ("druse -c \"command; command\"", "Run inline statements, then exit"),
            ("druse -i <script | -c \"…\" | command>", "Run first, then open the prompt with everything it loaded"),
            ("… | druse   or   druse -", "Run the statements read from stdin, then exit")
        ], label: style.command)

        lines += ["", style.heading("Modes")]
        lines += style.columns([
            ("One-shot", "A command, script, -c or piped stdin. Each run starts from an empty session and exits "
             + "when done, so load, prepare and dock in the same script or -c. Results go to stdout; errors, "
             + "warnings and progress to stderr, so output can be piped or redirected."),
            ("Interactive", "'druse' alone on a terminal, or -i. A 'druse›' prompt keeps the session between "
             + "statements, with line editing, history (~/.druse/console_history) and context-aware Tab "
             + "completion (commands, options, ligands, chains, residues, pockets, files). "
             + "Ctrl-C cancels the running command; Ctrl-D or 'exit' leaves.")
        ], label: style.heading)
        lines.append("")
        lines += style.paragraph("The first word is a script when it ends in .druse, contains a '/', or names an "
                                 + "existing file that is not a command; otherwise it is a command and the "
                                 + "remaining words form one statement.", indent: 2)

        lines += ["", style.heading("Commands") + style.dim("   'druse help <command>' or 'druse <command> --help' for details")]
        lines += ConsoleHelp.commandList(DruseInterpreter.registry(), style: style, indent: 2)

        lines += ["", style.heading("Options")]
        lines += style.columns(flags.map { flag in
            let names = flag.names.joined(separator: ", ")
            return (flag.valueName.map { "\(names) <\($0)>" } ?? names, flag.summary)
        }, label: style.command)

        lines += ["", style.heading("Examples")]
        let examples = [
            ("druse dock --help", "Every docking option, with types, defaults and examples"),
            ("""
             druse -c 'fetch 1HSG; prep; pocket detect
                       ligand smiles "CC(=O)Oc1ccccc1C(=O)O" name=aspirin
                       dock; export results results.csv'
             """, "Full pipeline in one run: fetch, prepare, find the pocket, dock aspirin, write the ranking"),
            ("druse screen.druse --var library=hits.smi --cores 8", "A script with $library predefined, on 8 cores"),
            ("druse -i -c 'fetch 1HSG; prep'", "Prepare a protein, then explore it interactively at the prompt"),
            ("druse cli completions install",
             "Install auto-updating Tab completions for your shell (fish, zsh or bash)")
        ]
        for (example, note) in examples {
            lines += example.split(separator: "\n").map { "  " + style.command(String($0)) }
            lines += style.paragraph(note, indent: 6)
        }

        lines += ["", style.heading("Exit codes")]
        lines += style.columns([
            ("0", "success"),
            ("1", "a command failed"),
            ("2", "usage or syntax error (nothing ran)"),
            ("130", "interrupted with Ctrl-C")
        ], label: style.command)
        lines += style.paragraph("With -i, the exit code is that of the interactive session (normally 0).", indent: 2)
        return lines.joined(separator: "\n")
    }
}

/// Runs DruseScript without a window: parses the flags, feeds the interpreter, writes output to stdout/stderr and exits with a status code.
@MainActor
final class HeadlessRunner: ConsoleOutput {

    /// Process exit statuses documented in `--help`.
    enum ExitCode {
        static let success: Int32 = 0
        static let failure: Int32 = 1
        static let usage: Int32 = 2
        static let interrupted: Int32 = 130
    }

    /// Where the statements come from.
    private enum Source {
        case file(String)
        case eval(String)
        /// Shell words after the options: a script path or a single statement (resolved at run time).
        case words([String])
        case stdin
    }

    /// The parsed command-line options of one run.
    private struct Options {
        var source: Source = .stdin
        var variables: [String: String] = [:]
        /// nil: the Settings default (`AppSettings.headlessLogLevel`).
        var logLevel: LogVerbosity?
        var cores: Int?
        var echo = false
        /// `-i`: open the interactive prompt once the source has run.
        var interactive = false
    }

    /// What the command line asks for: a run, help, version, completions, dynamic complete, or a usage error.
    private enum ParseOutcome {
        case run(Options)
        case help
        case version
        case completions(CompletionShell)
        case complete(CompletionShell, preceding: [String], current: String)
        case usageError(String, hint: String? = nil)
    }

    /// True when the launch arguments ask for headless mode instead of the GUI.
    nonisolated static func isRequested(by arguments: [String]) -> Bool {
        let headlessFlags: Set<String> = [
            "--headless", "-c", "-e", "--eval", "-i", "--interactive",
            "--completions", "--complete", "-h", "--help", "-V", "--version"
        ]
        return arguments.contains(where: headlessFlags.contains)
    }

    /// Parses the arguments, handles fast-path queries (`--help`, `--version`, `--completions`, `--complete`)
    /// without constructing an `AppViewModel`, or schedules the run on the main actor.
    static func start(arguments: [String]) -> Never {
        switch parse(arguments) {
        case .help:
            writeLine(HeadlessCLI.usage(style: .terminal(STDOUT_FILENO)), to: .standardOutput)
            exit(ExitCode.success)
        case .version:
            writeLine(HeadlessCLI.versionString, to: .standardOutput)
            exit(ExitCode.success)
        case .completions(let shell):
            write(ShellCompletions(commands: DruseInterpreter.registry()).script(for: shell), to: .standardOutput)
            exit(ExitCode.success)
        case .complete(let shell, let preceding, let current):
            let directory = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
            let completer = CLICompleter(
                commands: DruseInterpreter.registry(),
                directory: directory,
                snapshot: ConsoleCompletionSnapshot.forTerminalShell()
            )
            let candidates = completer.complete(preceding: preceding, current: current)
            write(CLICompleter.format(candidates, for: shell), to: .standardOutput)
            exit(ExitCode.success)
        case .usageError(let message, let hint):
            let style = ConsoleTextStyle.terminal(STDERR_FILENO)
            var out = style.error("error:") + " \(message)"
            if let hint { out += "\n" + style.dim("hint: \(hint)") }
            out += "\n" + style.dim("Run 'druse -h' for usage, or 'druse help' for DruseScript commands.")
            writeLine(out, to: .standardError)
            exit(ExitCode.usage)
        case .run(let options):
            // Line-buffer C stdio so `print` from engine code interleaves in order with our
            // unbuffered FileHandle writes when stdout is a pipe or file.
            setvbuf(stdout, nil, _IOLBF, 0)
            // A Foundation run loop can service main-actor jobs and timers
            // without registering an application with the window server.
            let runner = HeadlessRunner(options: options)
            Task { @MainActor in
                runner.terminate(await runner.execute())
            }
            RunLoop.main.add(NSMachPort(), forMode: .default)
            while true { RunLoop.main.run() }
        }
    }

    private let options: Options
    private let viewModel = AppViewModel()
    private var interpreter: DruseInterpreter?
    private var interruptSource: DispatchSourceSignal?
    /// Set by the first Ctrl-C while a statement runs; a second one exits.
    private var interrupted = false
    /// Present while the interactive prompt is active, so the terminal can be restored on exit.
    private var lineEditor: TerminalLineEditor?
    /// True while a live status line is drawn on stderr (see `progress(_:)`).
    private var progressShown = false
    /// Last error emitted during one-shot execution, to attach session-mode hints when helpful.
    private var lastErrorMessage: String?

    private init(options: Options) {
        self.options = options
    }

    // MARK: - ConsoleOutput

    /// Help and other formatted text go to stdout: coloured and wrapped when it is a terminal.
    var textStyle: ConsoleTextStyle { .terminal(STDOUT_FILENO) }

    /// Decoration of the prompt, errors, warnings and echoed statements, which go to stderr.
    private var stderrStyle: ConsoleTextStyle { .terminal(STDERR_FILENO) }

    func emit(_ kind: ConsoleOutputKind, _ text: String) {
        clearProgressLine()
        switch kind {
        case .input:
            if options.echo { Self.writeLine(stderrStyle.dim("druse› \(text)"), to: .standardError) }
        case .output:
            Self.writeLine(text, to: .standardOutput)
        case .success:
            Self.writeLine(textStyle.success(text), to: .standardOutput)
        case .warning:
            Self.writeLine(stderrStyle.warning("warning:") + " " + text, to: .standardError)
        case .error:
            lastErrorMessage = text
            Self.writeLine(stderrStyle.error("error:") + " " + text, to: .standardError)
        }
    }

    /// Live status line on an interactive stderr: redrawn in place with a carriage return and
    /// erase-line, cut to the terminal width so it never wraps. Pipes and files get nothing, so
    /// logs and captured output stay free of control characters.
    func progress(_ text: String?) {
        guard Self.stderrIsTerminal else { return }
        guard let text, !text.isEmpty else {
            clearProgressLine()
            return
        }
        let width = ConsoleTextStyle.columns(of: STDERR_FILENO)
        let line = text.count >= width ? String(text.prefix(max(width - 2, 1))) + "…" : text
        Self.write("\r\u{1B}[2K" + line, to: .standardError)
        progressShown = true
    }

    /// Erases the live status line before anything else is written to the terminal.
    private func clearProgressLine() {
        guard progressShown else { return }
        progressShown = false
        Self.write("\r\u{1B}[2K", to: .standardError)
    }

    private nonisolated static let stderrIsTerminal = isatty(STDERR_FILENO) != 0

    // MARK: - Execution

    /// Applies the options (cores, log level, variables) and runs the source; returns the exit code.
    private func execute() async -> Int32 {
        let settings = AppSettings.shared
        settings.applyHeadlessLogVerbosity(options.logLevel ?? settings.headlessLogLevel)
        if let cores = options.cores {
            settings.overrideCores(forSession: cores)
        } else {
            settings.applyThreadLimits()
        }
        DruseApp.logThreadLimit(viewModel)

        let interpreter = DruseInterpreter(viewModel: viewModel, output: self, mode: .headless)
        interpreter.variables.merge(options.variables) { _, new in new }
        self.interpreter = interpreter
        installInterruptHandler()

        if case .stdin = options.source {
            return await runStandardInput()
        }
        lastErrorMessage = nil
        let code = await runSource()
        if code != ExitCode.success, !options.interactive, let err = lastErrorMessage, Self.isMissingStateError(err) {
            Self.writeLine(
                stderrStyle.dim("tip: each 'druse <command>' runs in a fresh session. Chain steps with: ")
                    + stderrStyle.command("druse -c 'fetch 1HSG; prep; pocket detect; dock'")
                    + stderrStyle.dim("  or start an interactive prompt with: ")
                    + stderrStyle.command("druse"),
                to: .standardError
            )
        }
        guard options.interactive else { return code }
        interrupted = false
        return await runStandardInput()
    }

    /// Detects errors caused by running a stateful command alone in a fresh one-shot CLI process.
    private static func isMissingStateError(_ message: String) -> Bool {
        let lower = message.lowercased()
        let markers = [
            "no protein loaded", "load a protein first", "load a reference protein first",
            "no active ligand", "no ligand loaded", "load or build a ligand first",
            "no pocket selected", "select or detect a pocket first", "no docking box",
            "no docking results", "no batch results", "no screening hits",
            "ligand database is empty", "no analogs", "no reference",
            "no active qsar dataset", "no trained qsar model"
        ]
        return markers.contains { lower.contains($0) }
    }

    /// Runs the script, `-c` source or command given on the command line; returns its exit code.
    private func runSource() async -> Int32 {
        switch options.source {
        case .eval(let source):
            return await runScript(source, origin: "<eval>")
        case .file(let path):
            return await runFile(path)
        case .words(let words):
            if Self.isScriptPath(words[0]) {
                guard words.count == 1 else {
                    emit(.error, "only one script can be given (got '\(words[1])' after \(words[0]))")
                    return ExitCode.usage
                }
                return await runFile(words[0])
            }
            return await runScript(DruseScriptQuoting.statement(fromShellWords: words), origin: "<args>")
        case .stdin:
            return await runStandardInput()
        }
    }

    /// The interactive prompt on a terminal; otherwise all of stdin run as one script.
    private func runStandardInput() async -> Int32 {
        if isatty(STDIN_FILENO) != 0 {
            return await runREPL()
        }
        return await runScript(await Self.readStandardInput(), origin: "<stdin>")
    }

    /// Runs a script file with its folder as `script_dir`.
    private func runFile(_ path: String) async -> Int32 {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        guard let source = try? String(contentsOf: url, encoding: .utf8) else {
            var message = "cannot read script '\(path)'"
            let dir = url.deletingLastPathComponent()
            if let files = try? FileManager.default.contentsOfDirectory(atPath: dir.path) {
                let scripts = files.filter { $0.lowercased().hasSuffix(".druse") }
                if let hint = ConsoleSuggest.closest(url.lastPathComponent.lowercased(), in: scripts.map { $0.lowercased() }),
                   let original = scripts.first(where: { $0.lowercased() == hint }) {
                    message += " — did you mean '\(original)'?"
                } else if !scripts.isEmpty {
                    message += " (scripts here: \(scripts.sorted().prefix(5).joined(separator: ", ")))"
                }
            }
            emit(.error, message)
            return ExitCode.usage
        }
        interpreter?.variables["script_dir"] = url.deletingLastPathComponent().path
        return await runScript(source, origin: url.lastPathComponent)
    }

    /// Whether the first word is a script rather than a command: it ends in `.druse`, contains a
    /// `/`, or names an existing file that is not a command verb (so `druse status` in a folder
    /// holding a file called `status` still runs the command).
    private static func isScriptPath(_ word: String) -> Bool {
        if word.lowercased().hasSuffix(".druse") || word.contains("/") { return true }
        guard !commandVerbs.contains(word.lowercased()) else { return false }
        var isDirectory: ObjCBool = false
        let exists = FileManager.default.fileExists(atPath: (word as NSString).expandingTildeInPath, isDirectory: &isDirectory)
        return exists && !isDirectory.boolValue
    }

    /// Names of every registered command, for telling a command word from a script file.
    private static let commandVerbs = Set(DruseInterpreter.registry().map { $0.name.lowercased() })

    /// Syntax errors are reported (exit 2) before anything runs, so a typo on line 40
    /// never leaves a half-executed script behind.
    private func runScript(_ source: String, origin: String) async -> Int32 {
        if case .failure(let error) = DruseScriptParser.parse(source) {
            emit(.error, "\(origin):\(error)")
            return ExitCode.usage
        }
        guard let interpreter else { return ExitCode.failure }
        let succeeded = await interpreter.run(source, origin: origin)
        if interrupted { return ExitCode.interrupted }
        return succeeded ? ExitCode.success : ExitCode.failure
    }

    /// Interactive prompt on a terminal, with readline editing, persisted history, dynamic context prompt
    /// and described Tab completion.
    private func runREPL() async -> Int32 {
        guard let interpreter else { return ExitCode.failure }
        interpreter.isInteractiveREPL = true

        let historyURL = AppSettings.shellHome.appendingPathComponent(".druse/console_history")
        let historyLimit = AppSettings.shared.consoleHistoryLength
        let replHistory = ConsoleHistory(defaultsKey: nil, limit: historyLimit)
        if let saved = try? String(contentsOf: historyURL, encoding: .utf8) {
            for line in saved.components(separatedBy: .newlines) where !line.trimmingCharacters(in: .whitespaces).isEmpty && !line.hasPrefix("_HiStOrY_V2_") {
                replHistory.record(line)
            }
        }
        interpreter.history = replHistory
        interpreter.onClear = {
            if Self.stderrIsTerminal {
                Self.write("\u{1B}[2J\u{1B}[H", to: .standardError)
            }
        }

        writeBanner()
        lineEditor = TerminalLineEditor.make(
            historyFile: historyURL,
            historyLength: historyLimit
        ) { line in
            DispatchQueue.main.sync {
                MainActor.assumeIsolated { interpreter.completionCandidates(for: line) }
            }
        }
        while let source = await readStatement() {
            let trimmed = source.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            if trimmed == "exit" || trimmed == "quit" { break }
            replHistory.record(trimmed)
            if case .failure(let error) = DruseScriptParser.parse(source) {
                emit(.error, "\(error)")
                continue
            }
            _ = await interpreter.run(source, origin: "<stdin>")
            if trimmed == "history clear" {
                try? FileManager.default.removeItem(at: historyURL)
            }
            interrupted = false
        }
        Self.writeLine("", to: .standardError)
        return ExitCode.success
    }

    /// Plain-text prompt showing the loaded protein/ligand (no ANSI escapes so libedit column math stays exact).
    private func replPrompt() -> String {
        var tags: [String] = []
        if let protein = viewModel.molecules.protein?.name, !protein.isEmpty {
            tags.append(protein.count > 16 ? String(protein.prefix(15)) + "…" : protein)
        }
        if let ligand = viewModel.molecules.ligand?.name, !ligand.isEmpty {
            tags.append(ligand.count > 16 ? String(ligand.prefix(15)) + "…" : ligand)
        }
        if tags.isEmpty { return "druse› " }
        return "druse [\(tags.joined(separator: " · "))]› "
    }

    /// Greeting of the interactive prompt (on stderr, so stdout carries only command output).
    /// The prompt itself stays uncoloured: macOS's libedit prints every escape sequence of a
    /// prompt before its text, so colours would not land where they belong.
    private func writeBanner() {
        let style = stderrStyle
        let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String
        Self.writeLine(style.heading("Druse" + (version.map { " " + $0 } ?? "")) + style.dim(" — interactive DruseScript"),
                       to: .standardError)
        Self.writeLine(style.dim("Type ") + style.command("help") + style.dim(" for commands, ")
                       + style.command("<cmd> --help") + style.dim(" for details, ")
                       + style.command("apropos <word>") + style.dim(" to search."), to: .standardError)
        Self.writeLine(style.dim("Tab completes commands, options, ligands, chains, residues, pockets & files · ")
                       + style.command("status") + style.dim(" inspects workspace · Ctrl-D or ")
                       + style.command("exit") + style.dim(" quits."), to: .standardError)
    }

    /// One logical statement from the terminal: lines ending in `\` continue on the next line.
    /// Returns nil at end of input (Ctrl-D).
    private func readStatement() async -> String? {
        var lines: [String] = []
        while true {
            let prompt = lines.isEmpty ? replPrompt() : "   … "
            guard let line = await readLine(prompt: prompt) else {
                return lines.isEmpty ? nil : lines.joined(separator: "\n")
            }
            lines.append(line)
            if !line.hasSuffix("\\") { return lines.joined(separator: "\n") }
        }
    }

    /// Blocking reads happen off the main thread so MainActor work and Ctrl-C keep being serviced.
    private func readLine(prompt: String) async -> String? {
        let editor = lineEditor
        return await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                if let editor {
                    continuation.resume(returning: editor.readLine(prompt: prompt))
                } else {
                    Self.write(prompt, to: .standardError)
                    continuation.resume(returning: Swift.readLine(strippingNewline: true))
                }
            }
        }
    }

    // MARK: - Interrupts

    /// Routes SIGINT to `handleInterrupt` instead of killing the process.
    private func installInterruptHandler() {
        signal(SIGINT, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        source.setEventHandler { [weak self] in
            MainActor.assumeIsolated { self?.handleInterrupt() }
        }
        source.resume()
        interruptSource = source
    }

    /// First Ctrl-C cancels the running command; a second one exits with code 130.
    private func handleInterrupt() {
        guard let interpreter, interpreter.isRunning, !interrupted else {
            terminate(ExitCode.interrupted)
        }
        interrupted = true
        interpreter.cancel()
        Self.writeLine("\ninterrupted: cancelling (press Ctrl-C again to exit)", to: .standardError)
    }

    /// Clears the progress line, restores the terminal, shuts the activity log down and exits with the given code.
    private func terminate(_ code: Int32) -> Never {
        clearProgressLine()
        lineEditor?.restoreTerminal()
        ActivityLog.shared.shutdown()
        exit(code)
    }

    // MARK: - Argument parsing

    /// Parses the launch arguments; flags may come before or after a script path.
    private static func parse(_ arguments: [String]) -> ParseOutcome {
        // Fast-path: `druse --complete <shell> -- <preceding…> <current>`
        if let completeIndex = arguments.firstIndex(of: "--complete") {
            let after = arguments[(completeIndex + 1)...]
            guard let shellArg = after.first, let shell = CompletionShell(rawValue: shellArg.lowercased()) else {
                return .usageError("--complete expects fish, zsh or bash")
            }
            var rest = Array(after.dropFirst())
            if rest.first == "--" { rest.removeFirst() }
            if rest.isEmpty {
                return .complete(shell, preceding: [], current: "")
            }
            return .complete(shell, preceding: Array(rest.dropLast()), current: rest.last ?? "")
        }

        var options = Options()
        var words: [String] = []
        var evalSources: [String] = []
        var readsStdin = false
        var index = 0

        func nextValue() -> String? {
            index += 1
            return index < arguments.count ? arguments[index] : nil
        }

        while index < arguments.count {
            let argument = arguments[index]
            // After a command word, everything belongs to the statement (`druse dock scoring=vina`,
            // `druse dock --help`); after a script path, CLI flags such as `--log-level` may still follow.
            if let first = words.first, !isScriptPath(first) {
                words.append(argument)
                index += 1
                continue
            }
            switch argument {
            case "--headless":
                break
            case "-h", "--help":
                return .help
            case "-V", "--version":
                return .version
            case "--echo":
                options.echo = true
            case "-i", "--interactive":
                options.interactive = true
            case "--completions":
                guard let name = nextValue() else {
                    let shellName = CommandLineInstaller.loginShell?.rawValue ?? "zsh"
                    return .usageError("--completions expects fish, zsh or bash",
                                       hint: "try 'druse --completions \(shellName)' or install automatically with 'druse cli completions install'")
                }
                guard let shell = CompletionShell(rawValue: name.lowercased()) else {
                    var msg = "--completions expects fish, zsh or bash (got '\(name)')"
                    if let hint = ConsoleSuggest.closest(name.lowercased(), in: CompletionShell.allCases.map(\.rawValue)) {
                        msg += " — did you mean '\(hint)'?"
                    }
                    return .usageError(msg, hint: "or install automatically with 'druse cli completions install'")
                }
                return .completions(shell)
            case "-c", "-e", "--eval":
                guard let source = nextValue() else {
                    return .usageError("\(argument) needs DruseScript statements",
                                       hint: "example: druse -c 'fetch 1HSG; prep; status'")
                }
                evalSources.append(source)
            case "--var":
                guard let assignment = nextValue(),
                      let equals = assignment.firstIndex(of: "="),
                      equals != assignment.startIndex else {
                    return .usageError("--var expects name=value",
                                       hint: "example: druse script.druse --var ph=7.4 --var ligand=aspirin")
                }
                options.variables[String(assignment[..<equals])] = String(assignment[assignment.index(after: equals)...])
            case "--cores":
                guard let text = nextValue(), let cores = Int(text), cores >= 1 else {
                    return .usageError("--cores expects a whole number of at least 1 (this Mac has \(AppSettings.availableCores) cores)",
                                       hint: "example: druse --cores \(min(4, AppSettings.availableCores)) script.druse")
                }
                options.cores = cores
            case "--log-level":
                guard let name = nextValue() else {
                    return .usageError("--log-level expects debug, info, warn, error or none",
                                       hint: "example: druse --log-level info script.druse")
                }
                guard let level = LogVerbosity(name: name) else {
                    var msg = "--log-level expects debug, info, warn, error or none (got '\(name)')"
                    if let hint = ConsoleSuggest.closest(name.lowercased(), in: LogVerbosity.allCases.map(\.rawValue)) {
                        msg += " — did you mean '\(hint)'?"
                    }
                    return .usageError(msg)
                }
                options.logLevel = level
            case "-":
                guard !readsStdin else { return .usageError("only one script can be given") }
                readsStdin = true
            default:
                if argument.hasPrefix("-NS") || argument.hasPrefix("-Apple") {
                    // Cocoa user-default overrides added by Xcode/launchd (e.g. -NSDocumentRevisionsDebugMode YES).
                    index += 1
                } else if argument.hasPrefix("-") {
                    let allFlags = HeadlessCLI.flags.flatMap(\.names)
                    var msg = "unknown option '\(argument)'"
                    if let hint = ConsoleSuggest.closest(argument.lowercased(), in: allFlags) {
                        msg += " — did you mean '\(hint)'?"
                    }
                    let bare = String(argument.drop { $0 == "-" }).lowercased()
                    let extraHint = commandVerbs.contains(bare)
                        ? "'\(bare)' is a DruseScript command — run 'druse \(bare)' without dashes"
                        : nil
                    return .usageError(msg, hint: extraHint)
                } else if readsStdin {
                    return .usageError("give either '-' (stdin) or a script/command, not both")
                } else {
                    words.append(argument)
                }
            }
            index += 1
        }

        switch (words.isEmpty, evalSources.isEmpty) {
        case (false, false):
            return .usageError("give either a script/command or --eval, not both",
                               hint: "combine commands inside one -c: druse -c 'cmd1; cmd2'")
        case (false, true):
            options.source = .words(words)
        case (true, false):
            guard !readsStdin else { return .usageError("give either '-' (stdin) or --eval, not both") }
            options.source = .eval(evalSources.joined(separator: "\n"))
        case (true, true):
            options.source = .stdin
        }
        return .run(options)
    }

    // MARK: - Standard streams

    private nonisolated static func write(_ text: String, to handle: FileHandle) {
        handle.write(Data(text.utf8))
    }

    private nonisolated static func writeLine(_ text: String, to handle: FileHandle) {
        write(text + "\n", to: handle)
    }

    /// Reads all of stdin off the main thread, for piped scripts.
    private nonisolated static func readStandardInput() async -> String {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let data = FileHandle.standardInput.readDataToEndOfFile()
                continuation.resume(returning: String(decoding: data, as: UTF8.self))
            }
        }
    }
}

// MARK: - Shell words → DruseScript

/// Rebuilds DruseScript source from words the shell has already split and unquoted
/// (`druse load "my protein.pdb" name=x`), re-quoting the ones the parser would otherwise split.
enum DruseScriptQuoting {

    /// One statement: the verb as typed, each other word quoted when needed; `key=value` words keep
    /// their key bare so they still bind as options.
    static func statement(fromShellWords words: [String]) -> String {
        guard let verb = words.first else { return "" }
        let rest = words.dropFirst().map { word -> String in
            if let equals = word.firstIndex(of: "="), isOptionKey(word[..<equals]) {
                let value = String(word[word.index(after: equals)...])
                return String(word[...equals]) + (needsQuoting(value) ? quoted(value) : value)
            }
            return needsQuoting(word) ? quoted(word) : word
        }
        return ([verb] + rest).joined(separator: " ")
    }

    private static func isOptionKey(_ key: Substring) -> Bool {
        guard let first = key.first, first.isLetter || first == "_" else { return false }
        return key.allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" }
    }

    private static func needsQuoting(_ word: String) -> Bool {
        word.isEmpty || word.hasPrefix("#")
            || word.contains { $0.isWhitespace || $0 == ";" || $0 == "\"" || $0 == "\\" }
    }

    /// Writes a shell word as a DruseScript string literal, so a command given as shell words re-parses to the same words.
    private static func quoted(_ word: String) -> String {
        var result = "\""
        for character in word {
            switch character {
            case "\\": result += "\\\\"
            case "\"": result += "\\\""
            case "\n": result += "\\n"
            case "\t": result += "\\t"
            default: result.append(character)
            }
        }
        return result + "\""
    }
}

// MARK: - Terminal line editing

/// Line editing for the headless prompt on a terminal: cursor movement and the usual Emacs keys,
/// ↑/↓ and Ctrl-R history persisted in `~/.druse/console_history`, and rich described Tab completion
/// from the command registry and live workspace state.
///
/// It drives the readline-compatible API of macOS's libedit (`/usr/lib/libedit.3.dylib`, part of
/// every macOS install), resolved with `dlopen` so the app links nothing extra and no bridging
/// header is needed. libedit reads `~/.editrc` (prefix bindings with `druse:`). When the library
/// cannot be loaded, `make` returns nil and the REPL falls back to plain line reads.
///
/// All libedit calls, including the completion callback, happen on the one background thread that
/// is inside `readLine`; reads are strictly sequential.
final class TerminalLineEditor: @unchecked Sendable {
    private typealias ReadlineFunction = @convention(c) (UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>?
    private typealias HistoryFileFunction = @convention(c) (UnsafePointer<CChar>?) -> Int32
    private typealias StifleFunction = @convention(c) (Int32) -> Void
    private typealias VoidFunction = @convention(c) () -> Void
    private typealias CompletionFunction = @convention(c) (UnsafePointer<CChar>?, Int32, Int32)
        -> UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?

    private static let maxDisplayedCandidates = 24

    private let readlineFunction: ReadlineFunction
    private let addHistory: HistoryFileFunction
    private let writeHistory: HistoryFileFunction
    private let forcedUpdateDisplay: VoidFunction?
    private let lineBuffer: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>
    private let historyPath: String
    private let completer: @Sendable (String) -> [ConsoleCompletion]
    private var savedTerminal = termios()

    /// The editor the C completion callback reports to (a C function pointer cannot capture).
    nonisolated(unsafe) private static var active: TerminalLineEditor?

    /// Loads libedit and configures completion and history; nil when libedit is unavailable.
    /// `completer` maps the line up to the cursor to structured `ConsoleCompletion` candidates;
    /// it is called on the reading thread.
    static func make(historyFile: URL, historyLength: Int,
                     completer: @escaping @Sendable (String) -> [ConsoleCompletion]) -> TerminalLineEditor? {
        guard let handle = dlopen("/usr/lib/libedit.3.dylib", RTLD_NOW) else { return nil }
        func symbol<T>(_ name: String, as type: T.Type) -> T? {
            dlsym(handle, name).map { unsafeBitCast($0, to: type) }
        }
        func variable<T>(_ name: String, as type: T.Type) -> UnsafeMutablePointer<T>? {
            dlsym(handle, name)?.assumingMemoryBound(to: type)
        }
        guard let readline = symbol("readline", as: ReadlineFunction.self),
              let addHistory = symbol("add_history", as: HistoryFileFunction.self),
              let readHistory = symbol("read_history", as: HistoryFileFunction.self),
              let writeHistory = symbol("write_history", as: HistoryFileFunction.self),
              let stifle = symbol("stifle_history", as: StifleFunction.self),
              let usingHistory = symbol("using_history", as: VoidFunction.self),
              let lineBuffer = variable("rl_line_buffer", as: UnsafeMutablePointer<CChar>?.self),
              let attempted = variable("rl_attempted_completion_function", as: CompletionFunction?.self) else {
            return nil
        }
        let forcedUpdate = symbol("rl_forced_update_display", as: VoidFunction.self)
        let editor = TerminalLineEditor(
            readline: readline, addHistory: addHistory, writeHistory: writeHistory,
            forcedUpdateDisplay: forcedUpdate, lineBuffer: lineBuffer,
            historyPath: historyFile.path, completer: completer
        )
        tcgetattr(STDIN_FILENO, &editor.savedTerminal)
        active = editor
        // libedit measures the prompt and input by the C locale's character set: use the
        // terminal's (UTF-8) so '›' and non-ASCII paths take one column each.
        setlocale(LC_CTYPE, "")

        variable("rl_readline_name", as: UnsafeMutablePointer<CChar>?.self)?.pointee = strdup("druse")
        // Words break only at blanks and ';' so `key=value` and paths complete as one word.
        variable("rl_completer_word_break_characters", as: UnsafeMutablePointer<CChar>?.self)?.pointee = strdup(" \t;")
        variable("rl_basic_word_break_characters", as: UnsafeMutablePointer<CChar>?.self)?.pointee = strdup(" \t;")
        // Candidates carry their own trailing space ("load ") or none ("method="); no filename fallback.
        variable("rl_completion_append_character", as: Int32.self)?.pointee = 0
        variable("rl_attempted_completion_over", as: Int32.self)?.pointee = 1
        // The prompt and editing go to stderr so stdout stays clean for command output.
        variable("rl_outstream", as: UnsafeMutablePointer<FILE>?.self)?.pointee = stderr
        attempted.pointee = { text, start, end in
            TerminalLineEditor.active?.complete(
                word: text.map { String(cString: $0) } ?? "",
                start: Int(start),
                cursor: Int(end)
            )
        }

        usingHistory()
        try? FileManager.default.createDirectory(at: historyFile.deletingLastPathComponent(),
                                                 withIntermediateDirectories: true)
        _ = readHistory(historyFile.path)
        stifle(Int32(historyLength))
        return editor
    }

    private init(readline: ReadlineFunction, addHistory: HistoryFileFunction, writeHistory: HistoryFileFunction,
                 forcedUpdateDisplay: VoidFunction?,
                 lineBuffer: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>, historyPath: String,
                 completer: @escaping @Sendable (String) -> [ConsoleCompletion]) {
        self.readlineFunction = readline
        self.addHistory = addHistory
        self.writeHistory = writeHistory
        self.forcedUpdateDisplay = forcedUpdateDisplay
        self.lineBuffer = lineBuffer
        self.historyPath = historyPath
        self.completer = completer
    }

    /// Reads one edited line (blocking); nil at end of input. Non-blank lines join the history.
    func readLine(prompt: String) -> String? {
        guard let raw = readlineFunction(prompt) else { return nil }
        defer { free(raw) }
        let line = String(cString: raw)
        if !line.trimmingCharacters(in: .whitespaces).isEmpty {
            _ = addHistory(raw)
            _ = writeHistory(historyPath)
        }
        return line
    }

    /// Puts the terminal back in the mode it had before editing (for exits from inside a read).
    func restoreTerminal() {
        tcsetattr(STDIN_FILENO, TCSANOW, &savedTerminal)
    }

    /// Builds readline's match array for the word being completed, using UTF-8 byte offsets and
    /// displaying a clean two-column described menu when multiple candidates cannot extend further.
    private func complete(word: String, start: Int, cursor: Int) -> UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>? {
        guard let rawBuffer = lineBuffer.pointee else { return nil }
        let buffer = String(cString: rawBuffer)
        let utf8 = buffer.utf8
        let clampedEnd = max(0, min(cursor, utf8.count))
        let clampedStart = max(0, min(start, clampedEnd))
        let endIdx = utf8.index(utf8.startIndex, offsetBy: clampedEnd)
        let startIdx = utf8.index(utf8.startIndex, offsetBy: clampedStart)
        let line = String(buffer[..<endIdx])
        let prefixBeforeStart = String(buffer[..<startIdx])

        let rawItems = completer(line)
        guard !rawItems.isEmpty else { return nil }

        // Compute the exact text libedit should substitute for bytes `start..<cursor`.
        var seen = Set<String>()
        var resolved: [(insertion: String, item: ConsoleCompletion)] = []
        for item in rawItems {
            let applied = item.applied(to: line)
            let replacement: String
            if applied.hasPrefix(prefixBeforeStart) {
                replacement = String(applied.dropFirst(prefixBeforeStart.count))
            } else if applied.count >= prefixBeforeStart.count,
                      applied.prefix(prefixBeforeStart.count).lowercased() == prefixBeforeStart.lowercased() {
                replacement = String(applied.dropFirst(prefixBeforeStart.count))
            } else {
                continue
            }
            if seen.insert(replacement).inserted {
                resolved.append((replacement, item))
            }
        }
        guard !resolved.isEmpty else { return nil }

        // Single match: complete directly!
        if resolved.count == 1 {
            return makeMatchArray([resolved[0].insertion])
        }

        // Multiple matches: if they share a common prefix longer than what is typed, extend to it first.
        let common = resolved.dropFirst().reduce(resolved[0].insertion) { acc, next in
            Self.commonPrefix(acc, next.insertion)
        }
        if common.count > word.count && common.lowercased().hasPrefix(word.lowercased()) {
            return makeMatchArray([common])
        }

        // Already at the common prefix: print a styled, described candidate table and redraw the prompt.
        if let forcedUpdateDisplay {
            displayDescribedCandidates(resolved.map(\.item))
            forcedUpdateDisplay()
            return nil
        }
        // Fallback if rl_forced_update_display is unavailable.
        let entries = [common.trimmingCharacters(in: .whitespaces)] + resolved.map(\.insertion)
        return makeMatchArray(entries)
    }

    /// Prints an aligned two-column table of candidates with descriptions to stderr.
    private func displayDescribedCandidates(_ items: [ConsoleCompletion]) {
        let style = ConsoleTextStyle.terminal(STDERR_FILENO)
        let shown = Array(items.prefix(Self.maxDisplayedCandidates))
        let rows = shown.map { ($0.display, $0.summary) }
        var lines = [""]
        let width = min(28, shown.map(\.display.count).max() ?? 0)
        for (item, row) in zip(shown, rows) {
            let label = row.0.count > width ? row.0 : row.0.padding(toLength: width, withPad: " ", startingAt: 0)
            let styledLabel: String = switch item.kind {
            case .command, .subcommand: style.command(label)
            case .option: style.warning(label)
            case .ligand, .structure: style.success(label)
            case .variable: style.heading(label)
            case .value, .path: style.heading(label)
            }
            let maxDesc = max(20, ConsoleTextStyle.columns(of: STDERR_FILENO) - width - 6)
            let desc = row.1.count > maxDesc ? String(row.1.prefix(maxDesc - 1)) + "…" : row.1
            lines.append("  " + styledLabel + "  " + style.dim(desc))
        }
        if items.count > shown.count {
            lines.append("  " + style.dim("… \(items.count - shown.count) more (type more letters to narrow)"))
        }
        lines.append("")
        FileHandle.standardError.write(Data(lines.joined(separator: "\n").utf8))
    }

    /// Allocates a malloc'd NULL-terminated C string array for libedit (which frees both).
    private func makeMatchArray(_ entries: [String]) -> UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>? {
        let size = MemoryLayout<UnsafeMutablePointer<CChar>?>.stride * (entries.count + 1)
        guard let raw = malloc(size) else { return nil }
        let matches = raw.bindMemory(to: UnsafeMutablePointer<CChar>?.self, capacity: entries.count + 1)
        for (index, entry) in entries.enumerated() { matches[index] = strdup(entry) }
        matches[entries.count] = nil
        return matches
    }

    /// Case-preserving common prefix of two strings.
    private static func commonPrefix(_ a: String, _ b: String) -> String {
        var result = ""
        for (ca, cb) in zip(a, b) {
            if ca == cb {
                result.append(ca)
            } else {
                break
            }
        }
        return result
    }
}
