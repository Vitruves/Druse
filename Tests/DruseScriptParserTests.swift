// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import XCTest
@testable import Druse

/// DruseScript lexer/parser tests — pure Foundation, no GPU, no app state.
final class DruseScriptParserTests: XCTestCase {

    // MARK: - Helpers

    private func statements(_ source: String, file: StaticString = #filePath, line: UInt = #line) -> [ScriptStatement] {
        switch DruseScriptParser.parse(source) {
        case .success(let statements): return statements
        case .failure(let error):
            XCTFail("unexpected syntax error \(error)", file: file, line: line)
            return []
        }
    }

    private func commands(_ source: String, file: StaticString = #filePath, line: UInt = #line) -> [ScriptCommand] {
        statements(source, file: file, line: line).compactMap {
            if case .command(let command) = $0 { return command }
            return nil
        }
    }

    private func syntaxError(_ source: String, file: StaticString = #filePath, line: UInt = #line) -> ScriptSyntaxError? {
        if case .failure(let error) = DruseScriptParser.parse(source) { return error }
        XCTFail("expected a syntax error for \(source.debugDescription)", file: file, line: line)
        return nil
    }

    private func loc(_ line: Int, _ column: Int) -> ScriptLocation { ScriptLocation(line: line, column: column) }

    // MARK: - Commands

    func testCommandWithArgumentsAndOptions() {
        let parsed = commands("Dock run Exhaustiveness=8 out=\"my file.sdf\"")
        XCTAssertEqual(parsed.count, 1)
        let command = parsed[0]
        XCTAssertEqual(command.verb, "dock")
        XCTAssertEqual(command.location, loc(1, 1))
        XCTAssertEqual(command.arguments, [ScriptWord(text: "run", isQuoted: false, location: loc(1, 6))])
        XCTAssertEqual(command.options["exhaustiveness"], ScriptWord(text: "8", isQuoted: false, location: loc(1, 25)))
        XCTAssertEqual(command.options["out"], ScriptWord(text: "my file.sdf", isQuoted: true, location: loc(1, 31)))
        XCTAssertEqual(command.source, "Dock run Exhaustiveness=8 out=\"my file.sdf\"")
    }

    func testLastDuplicateOptionWins() {
        XCTAssertEqual(commands("dock seeds=1 SEEDS=2").first?.options["seeds"]?.text, "2")
    }

    func testStatementSeparatorsCommentsAndBlankLines() {
        let parsed = commands("\n# header\nload pdb 1HSG   # trailing comment\nprepare; dock run;;\r\nstatus")
        XCTAssertEqual(parsed.map(\.verb), ["load", "prepare", "dock", "status"])
        XCTAssertEqual(parsed[0].source, "load pdb 1HSG")
        XCTAssertEqual(parsed[1].location, loc(4, 1))
        XCTAssertEqual(parsed[2].location, loc(4, 10))
        XCTAssertEqual(parsed[3].location, loc(5, 1))
    }

    func testHashInsideWordIsNotAComment() {
        XCTAssertEqual(commands("echo a#b").first?.arguments.map(\.text), ["a#b"])
    }

    func testQuotedStringsAndEscapes() {
        let command = commands("echo \"a\\\"b\\\\c\" \"tab\\there\" bare").first
        XCTAssertEqual(command?.arguments.map(\.text), ["a\"b\\c", "tab\there", "bare"])
        XCTAssertEqual(command?.arguments.map(\.isQuoted), [true, true, false])
    }

    func testQuotedWordIsNotAnOption() {
        let command = commands("echo \"a=b\"").first
        XCTAssertEqual(command?.options.isEmpty, true)
        XCTAssertEqual(command?.arguments.first?.text, "a=b")
    }

    func testVariablesStayVerbatim() {
        let command = commands("load $file name=${target} \"$quoted\"").first
        XCTAssertEqual(command?.arguments.map(\.text), ["$file", "$quoted"])
        XCTAssertEqual(command?.options["name"]?.text, "${target}")
    }

    func testLineContinuation() {
        let command = commands("dock run \\\n    seeds=3").first
        XCTAssertEqual(command?.arguments.map(\.text), ["run"])
        XCTAssertEqual(command?.options["seeds"]?.location, loc(2, 11))
        XCTAssertFalse(command?.source.contains("\\") ?? true)
    }

    // MARK: - Assignments

    func testAssignmentForms() {
        let parsed = statements("set x = 5\nset y=\"a b\"\nset z= 3\nset w =4\nset _a1=$x")
        XCTAssertEqual(parsed, [
            .assignment(name: "x", value: ScriptWord(text: "5", isQuoted: false, location: loc(1, 9)), location: loc(1, 1)),
            .assignment(name: "y", value: ScriptWord(text: "a b", isQuoted: true, location: loc(2, 7)), location: loc(2, 1)),
            .assignment(name: "z", value: ScriptWord(text: "3", isQuoted: false, location: loc(3, 8)), location: loc(3, 1)),
            .assignment(name: "w", value: ScriptWord(text: "4", isQuoted: false, location: loc(4, 8)), location: loc(4, 1)),
            .assignment(name: "_a1", value: ScriptWord(text: "$x", isQuoted: false, location: loc(5, 9)), location: loc(5, 1)),
        ])
    }

    func testSetIsCaseInsensitiveAndAllowsEmptyQuotedValue() {
        XCTAssertEqual(statements("SET name = \"\""), [
            .assignment(name: "name", value: ScriptWord(text: "", isQuoted: true, location: loc(1, 12)), location: loc(1, 1)),
        ])
    }

    func testAssignmentWithSpaceOnlyBeforeEqualsAndQuotedValue() {
        XCTAssertEqual(statements("set x =\"a b\""), [
            .assignment(name: "x", value: ScriptWord(text: "a b", isQuoted: true, location: loc(1, 8)), location: loc(1, 1)),
        ])
        XCTAssertNotNil(syntaxError("echo =\"a b\""))
    }

    func testVectorRequiresThreeFiniteComponents() throws {
        func vector(_ text: String) throws -> ConsoleValue {
            try ConsoleBinder.convert(ScriptWord(text: text, isQuoted: false, location: loc(1, 1)),
                                      as: .vec3, name: "center", baseDirectory: FileManager.default.temporaryDirectory)
        }
        guard case .vec3(let center) = try vector("-1.5, 0,2e1") else { return XCTFail("expected a vector") }
        XCTAssertEqual(center, SIMD3(-1.5, 0, 20))
        for invalid in [",1,2,3", "1,,2,3", "1,2,3,", "1,nan,3", "1,2,inf", "1e99,2,3"] {
            XCTAssertThrowsError(try vector(invalid), invalid)
        }
    }

    func testUnquotedSMILESStaysPositional() {
        XCTAssertEqual(statements("ligand smiles CC(=O)O name=acid"), [
            .command(ScriptCommand(
                verb: "ligand",
                arguments: [
                    ScriptWord(text: "smiles", isQuoted: false, location: loc(1, 8)),
                    ScriptWord(text: "CC(=O)O", isQuoted: false, location: loc(1, 15)),
                ],
                options: ["name": ScriptWord(text: "acid", isQuoted: false, location: loc(1, 28))],
                location: loc(1, 1), source: "ligand smiles CC(=O)O name=acid")),
        ])
    }

    // MARK: - Errors

    func testErrors() {
        let cases: [(String, ScriptLocation, String)] = [
            ("echo \"abc", loc(1, 6), "unterminated string"),
            ("echo =3", loc(1, 6), "'=' without an option name"),
            ("echo key=", loc(1, 10), "missing value for option 'key'"),
            ("set", loc(1, 1), "'set' needs a variable name"),
            ("set x", loc(1, 5), "expected '='"),
            ("set x =", loc(1, 5), "missing value"),
            ("set 1x = 3", loc(1, 5), "invalid variable name '1x'"),
            ("set x = 1 2", loc(1, 11), "after the value"),
            ("set \"x\" = 1", loc(1, 5), "must not be quoted"),
            ("echo a\\b", loc(1, 7), "stray '\\'"),
            ("echo trailing \\", loc(1, 15), "end of input"),
            ("echo \"a\"b", loc(1, 9), "after a closing quote"),
            ("echo a\"b\"", loc(1, 7), "inside a word"),
            ("echo \"bad \\q\"", loc(1, 11), "invalid escape"),
            ("\"dock\" run", loc(1, 1), "expected a command name"),
            ("x=1", loc(1, 1), "expected a command name"),
            ("help\n  echo \"open", loc(2, 8), "unterminated string"),
        ]
        for (source, location, fragment) in cases {
            guard let error = syntaxError(source) else { continue }
            XCTAssertEqual(error.location, location, "location for \(source.debugDescription)")
            XCTAssertTrue(error.message.contains(fragment), "\(source.debugDescription): \(error.message)")
        }
    }

    func testEmptySourceParsesToNothing() {
        XCTAssertEqual(statements(""), [])
        XCTAssertEqual(statements("  # just a comment\n\n"), [])
    }

    // MARK: - Session settings syntax

    func testSessionSettingAssignments() {
        XCTAssertEqual(statements("set onerror=continue\nset onerror = stop"), [
            .assignment(name: "onerror", value: ScriptWord(text: "continue", isQuoted: false, location: loc(1, 13)), location: loc(1, 1)),
            .assignment(name: "onerror", value: ScriptWord(text: "stop", isQuoted: false, location: loc(2, 15)), location: loc(2, 1)),
        ])
    }

    func testLogLevelIsAnOrdinaryCommand() {
        let command = commands("log level warn").first
        XCTAssertEqual(command?.verb, "log")
        XCTAssertEqual(command?.arguments.map(\.text), ["level", "warn"])
    }

    // MARK: - Highlighting

    private func spans(_ source: String) -> [(ScriptHighlightKind, String)] {
        DruseScriptHighlighter.highlight(source).map { ($0.kind, String(source[$0.range])) }
    }

    func testHighlightCommandWordsOptionsAndComments() {
        let result = spans("dock run seeds=3 out=\"a b.sdf\" # note")
        XCTAssertEqual(result.map(\.0), [.verb, .argument, .optionKey, .punctuation, .optionValue,
                                         .optionKey, .punctuation, .string, .comment])
        XCTAssertEqual(result.map(\.1), ["dock", "run", "seeds", "=", "3", "out", "=", "\"a b.sdf\"", "# note"])
    }

    func testHighlightVariablesInsideWordsAndStrings() {
        let result = spans("echo $ph \"at ${target}\"")
        XCTAssertEqual(result.filter { $0.0 == .variable }.map(\.1), ["$ph", "${target}"])
    }

    func testHighlightNewStatementAfterSemicolonAndNewline() {
        let verbs = spans("load a; prepare\nstatus").filter { $0.0 == .verb }.map(\.1)
        XCTAssertEqual(verbs, ["load", "prepare", "status"])
    }

    func testHighlightToleratesUnterminatedString() {
        let result = spans("echo \"open")
        XCTAssertEqual(result.last?.0, .string)
        XCTAssertEqual(result.last?.1, "\"open")
    }

    func testHighlightHashInsideWordIsNotAComment() {
        XCTAssertEqual(spans("echo a#b").map(\.0), [.verb, .argument])
    }

    // MARK: - Completion

    /// A tiny registry with a subcommand tree, options, choices and a path argument.
    @MainActor
    private func completer(variables: [String: String] = [:], directory: URL = FileManager.default.temporaryDirectory) -> ConsoleCompleter {
        let commands = [
            ConsoleCommand(name: "dock", summary: "Dock", forms: [
                ConsoleForm(path: [], summary: "Run docking",
                            options: [ConsoleParameter(name: "search", type: .choice(["ga", "remc"]), summary: "Search"),
                                      ConsoleParameter(name: "seeds", type: .int, summary: "Seeds")]) { _ in },
                ConsoleForm(path: ["stop"], summary: "Stop docking") { _ in },
            ]),
            ConsoleCommand(name: "help", summary: "Help", forms: [
                ConsoleForm(path: [], summary: "Show help",
                            arguments: [ConsoleParameter(name: "topic", type: .string, summary: "Topic",
                                                         isOptional: true, isVariadic: true)]) { _ in },
            ]),
            ConsoleCommand(name: "load", summary: "Load", forms: [
                ConsoleForm(path: [], summary: "Load a file",
                            arguments: [ConsoleParameter(name: "file", type: .path, summary: "File")]) { _ in },
            ]),
        ]
        return ConsoleCompleter(commands: commands, variables: variables, directory: directory)
    }

    @MainActor
    func testCompletesCommandNames() {
        let result = completer().completions(for: "do")
        XCTAssertEqual(result.map(\.text), ["dock "])
        XCTAssertEqual(result.first?.kind, .command)
        XCTAssertEqual(result.first?.applied(to: "do"), "dock ")
    }

    @MainActor
    func testCompletesSubcommandsAndOptions() {
        let result = completer().completions(for: "dock ")
        XCTAssertEqual(result.map(\.display), ["stop", "search=", "seeds="])
        XCTAssertEqual(result.map(\.kind), [.subcommand, .option, .option])
        XCTAssertEqual(completer().completions(for: "dock seeds=2 s").map(\.display), ["stop", "search="])
    }

    @MainActor
    func testCompletesChoiceValues() {
        let result = completer().completions(for: "dock search=r")
        XCTAssertEqual(result.map { $0.applied(to: "dock search=r") }, ["dock search=remc "])
        XCTAssertEqual(result.first?.kind, .value)
    }

    @MainActor
    func testCompletesVariablesAndStatementsAfterSemicolon() {
        let completer = completer(variables: ["ligand": "x.sdf", "lig2": "y"])
        XCTAssertEqual(completer.completions(for: "load ${li").map(\.text), ["${lig2}", "${ligand}"])
        XCTAssertEqual(completer.completions(for: "status; do").map { $0.applied(to: "status; do") }, ["status; dock "])
        XCTAssertTrue(completer.completions(for: "dock # se").isEmpty)
    }

    @MainActor
    func testCompletesPaths() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory.appendingPathComponent("sub dir"), withIntermediateDirectories: true)
        try Data().write(to: directory.appendingPathComponent("ligand.sdf"))
        defer { try? FileManager.default.removeItem(at: directory) }
        let completer = completer(directory: directory)
        XCTAssertEqual(completer.completions(for: "load li").map(\.text), ["ligand.sdf "])
        XCTAssertEqual(completer.completions(for: "load su").map(\.text), ["\"sub dir/"])
    }

    @MainActor
    func testCompletedPathsRoundTripThroughParser() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let folder = "sub\tfolder"
        let filename = "a\"b\\c\nfile"
        let nested = directory.appendingPathComponent(folder)
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data().write(to: nested.appendingPathComponent(filename))

        let completer = completer(directory: directory)
        let partial = "load su"
        let folderLine = try XCTUnwrap(completer.completions(for: partial).first).applied(to: partial)
        let fileLine = try XCTUnwrap(completer.completions(for: folderLine).first).applied(to: folderLine)
        XCTAssertEqual(commands(fileLine).first?.arguments.map(\.text), [folder + "/" + filename])
    }

    @MainActor
    func testHelpTopicCompletesCommandsAndSubcommands() {
        XCTAssertEqual(completer().completions(for: "help d").map { $0.applied(to: "help d") }, ["help dock "])
        XCTAssertEqual(completer().completions(for: "help dock ").map(\.display), ["stop"])
    }

    @MainActor
    func testCommandBoundary() {
        XCTAssertTrue(completer().isAtCommandBoundary("dock "))
        XCTAssertFalse(completer().isAtCommandBoundary("dock"))
        XCTAssertFalse(completer().isAtCommandBoundary("nosuch "))
        XCTAssertFalse(completer().isAtCommandBoundary("load file.pdb "))
    }

    // MARK: - Dynamic domain & CLI completions

    @MainActor
    private func sampleSnapshot() -> ConsoleCompletionSnapshot {
        var snap = ConsoleCompletionSnapshot()
        snap.proteinName = "1HSG"
        snap.chains = [
            .init(value: "A", summary: "protein, 99 residues"),
            .init(value: "B", summary: "protein, 99 residues")
        ]
        snap.residues = [
            .init(label: "A:ASP25", chainID: "A", name: "ASP", sequenceNumber: 25,
                  isWater: false, isRotatable: true, isInPocket: true, isCovalentTarget: false,
                  atomNames: ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"], summary: "pocket, 8 atoms"),
            .init(label: "A:CYS145", chainID: "A", name: "CYS", sequenceNumber: 145,
                  isWater: false, isRotatable: true, isInPocket: true, isCovalentTarget: true,
                  atomNames: ["N", "CA", "SG"], summary: "pocket, 6 atoms"),
            .init(label: "B:HOH301", chainID: "B", name: "HOH", sequenceNumber: 301,
                  isWater: true, isRotatable: false, isInPocket: false, isCovalentTarget: false,
                  atomNames: ["O"], summary: "water, 1 atoms")
        ]
        snap.ligands = [
            .init(name: "aspirin", isEnumerated: false, parentName: nil, isPrepared: true,
                  summary: "active · 5 conf · CC(=O)Oc1ccccc1C(=O)O",
                  forms: [.init(value: "1", summary: "aspirin_1 (Parent, 98%)"),
                          .init(value: "2", summary: "aspirin_2 (Prot1, 2%)")]),
            .init(name: "Imatinib", isEnumerated: false, parentName: nil, isPrepared: true,
                  summary: "10 conf")
        ]
        snap.pockets = [.init(value: "1", summary: "* 420 Å³, druggability 0.91, 24 res")]
        snap.subsets = [.init(value: "catalytic", summary: "6 residues")]
        snap.poses = [.init(value: "1", summary: "-9.40 kcal/mol, cluster 0"),
                      .init(value: "2", summary: "-8.90 kcal/mol, cluster 1")]
        snap.cachedPDBs = [.init(value: "1HSG", summary: "cached PDB structure")]
        snap.covalentReactions = [.init(value: "auto", summary: "Auto-detect"),
                                  .init(value: "michael_acrylamide", summary: "Acrylamide (CYS)")]
        snap.functionalGroups = [.init(value: "F", summary: "Fluoro"),
                                 .init(value: "Cl", summary: "Chloro"),
                                 .init(value: "CF3", summary: "Trifluoromethyl")]
        return snap
    }

    @MainActor
    func testDynamicDomainCompletionsForLigandsProteinsChainsResiduesAndAtoms() {
        let registry = DruseInterpreter.registry()
        let comp = ConsoleCompleter(
            commands: registry,
            variables: ["ph": "7.4", "target": "1HSG"],
            directory: FileManager.default.temporaryDirectory,
            snapshot: sampleSnapshot(),
            includeREPLCommands: true
        )

        // Ligands (case-insensitive + sibling form=)
        XCTAssertEqual(comp.completions(for: "ligand show asp").map(\.display), ["aspirin"])
        XCTAssertEqual(comp.completions(for: "ligand show ima").map(\.display), ["Imatinib"])
        XCTAssertEqual(comp.completions(for: "ligand use aspirin form=").map(\.display), ["1", "2"])

        // Comma-separated batch ligands
        let batch = comp.completions(for: "dock batch ligands=aspirin,i")
        XCTAssertEqual(batch.map { $0.applied(to: "dock batch ligands=aspirin,i") }, ["dock batch ligands=aspirin,Imatinib"])

        // Cached PDBs
        XCTAssertEqual(comp.completions(for: "fetch 1h").map(\.display), ["1HSG"])

        // Chains & comma-separated chains
        XCTAssertEqual(comp.completions(for: "chain remove ").map(\.display), ["A", "B"])
        XCTAssertEqual(comp.completions(for: "load 1hsg.pdb chains=A,").map(\.display), ["B"])

        // Residues & sibling atom= completion
        XCTAssertEqual(comp.completions(for: "dock covalent residue=").map(\.display), ["A:CYS145"])
        XCTAssertEqual(comp.completions(for: "constraint add donor residue=A:ASP25 atom=OD").map(\.display), ["OD1", "OD2"])

        // PLIF residue:bit completion
        let plifBits = comp.completions(for: "plif filter A:ASP25:io")
        XCTAssertEqual(plifBits.map(\.display), ["A:ASP25:ionic"])

        // Pockets, subsets, poses, unset variables, REPL exit
        XCTAssertEqual(comp.completions(for: "pocket select ").map(\.display), ["1"])
        XCTAssertEqual(comp.completions(for: "subset select ca").map(\.display), ["catalytic"])
        XCTAssertEqual(comp.completions(for: "results show ").map(\.display), ["1", "2"])
        XCTAssertEqual(comp.completions(for: "unset p").map(\.display), ["ph"])
        XCTAssertTrue(comp.completions(for: "ex").map(\.display).contains("exit"))

        // Comma-separated functional groups and edit families
        let groups = comp.completions(for: "leadopt set groups=F,C")
        XCTAssertEqual(groups.map(\.display), ["Cl", "CF3"])
        XCTAssertEqual(comp.completions(for: "leadopt set edits=scan,s").map(\.display), ["swap"])
    }

    @MainActor
    func testCLICompleterHandlesFlagsMultiPositionalInlineEvalAndHelp() {
        let registry = DruseInterpreter.registry()
        let cli = CLICompleter(
            commands: registry,
            directory: FileManager.default.temporaryDirectory,
            snapshot: sampleSnapshot()
        )

        // CLI flags & flag values
        XCTAssertTrue(cli.complete(preceding: [], current: "--lo").contains { $0.word == "--log-level" })
        XCTAssertEqual(cli.complete(preceding: ["--log-level"], current: "i").map(\.word), ["info"])
        XCTAssertEqual(cli.complete(preceding: ["--completions"], current: "z").map(\.word), ["zsh"])

        // Multi-positional arguments (`select within 5 of ligand`)
        XCTAssertEqual(cli.complete(preceding: ["select", "within", "5"], current: "").map(\.word), ["of"])
        XCTAssertEqual(cli.complete(preceding: ["select", "within", "5", "of"], current: "li").map(\.word), ["ligand"])

        // Dynamic ligand & PDB completion in shell
        XCTAssertEqual(cli.complete(preceding: ["fetch"], current: "1h").map(\.word), ["1HSG"])
        XCTAssertEqual(cli.complete(preceding: ["ligand", "show"], current: "asp").map(\.word), ["aspirin"])

        // `--help` on any command
        XCTAssertTrue(cli.complete(preceding: ["dock"], current: "--h").contains { $0.word == "--help" })

        // Inline `-c` statement completion
        let inline = cli.complete(preceding: ["-c"], current: "fetch 1HSG; dock scoring=v")
        XCTAssertEqual(inline.map(\.word), ["fetch 1HSG; dock scoring=vina"])
    }

    @MainActor
    func testShellCompletionsEmitDynamicAutoUpdatingScripts() {
        let generator = ShellCompletions(commands: DruseInterpreter.registry())
        for shell in CompletionShell.allCases {
            let script = generator.script(for: shell)
            XCTAssertTrue(script.contains(ShellCompletions.signature), shell.rawValue)
            XCTAssertTrue(script.contains("--complete \(shell.rawValue)"), shell.rawValue)
        }
    }

    @MainActor
    func testBinderErrorGuidance() throws {
        let registry = DruseInterpreter.registry()
        let dock = try XCTUnwrap(registry.first { $0.name == "dock" })
        let ligand = try XCTUnwrap(registry.first { $0.name == "ligand" })
        let tmp = FileManager.default.temporaryDirectory

        // Cross-form option hint (`dock gfn2=on` -> suggests `dock set gfn2=on`)
        let crossFormCmd = try XCTUnwrap(commands("dock gfn2=on").first)
        XCTAssertThrowsError(try ConsoleBinder.bind(crossFormCmd, to: dock, baseDirectory: tmp)) { error in
            let msg = (error as? ConsoleError)?.message ?? ""
            XCTAssertTrue(msg.contains("dock set"), msg)
        }

        // Unix `--scoring` hint
        let dashCmd = try XCTUnwrap(commands("dock --scoring vina").first)
        XCTAssertThrowsError(try ConsoleBinder.bind(dashCmd, to: dock, baseDirectory: tmp)) { error in
            let msg = (error as? ConsoleError)?.message ?? ""
            XCTAssertTrue(msg.contains("scoring="), msg)
        }

        // Spaced `=` hint (`dock scoring = vina`)
        let spacedCmd = try XCTUnwrap(commands("dock scoring = vina").first)
        XCTAssertThrowsError(try ConsoleBinder.bind(spacedCmd, to: dock, baseDirectory: tmp)) { error in
            let msg = (error as? ConsoleError)?.message ?? ""
            XCTAssertTrue(msg.contains("scoring=vina"), msg)
        }

        // Missing required argument shows live available ligands
        let missingLig = try XCTUnwrap(commands("ligand show").first)
        XCTAssertThrowsError(try ConsoleBinder.bind(missingLig, to: ligand, baseDirectory: tmp, snapshot: sampleSnapshot())) { error in
            let msg = (error as? ConsoleError)?.message ?? ""
            XCTAssertTrue(msg.contains("aspirin"), msg)
            XCTAssertTrue(msg.contains("help ligand show"), msg)
        }
    }
}
