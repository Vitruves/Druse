// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import XCTest
@testable import Druse

/// The Lead Opt analog engine: token-level SMILES editing, the group catalogue choices and the
/// property ranking. Pure logic plus RDKit validation — no GPU and no app state.
final class AnalogEditEngineTests: XCTestCase {

    // MARK: - Helpers

    private func generate(
        _ smiles: String,
        families: Set<AnalogEditFamily> = Set(AnalogEditFamily.allCases),
        groups: Set<String> = FunctionalGroupCatalog.defaultAllowIDs,
        excluding denied: Set<String> = [],
        keepScaffold: Bool = true,
        count: Int = 200,
        direction: AnalogPropertyDirection = AnalogPropertyDirection(),
        file: StaticString = #filePath, line: UInt = #line
    ) async throws -> AnalogEditOutcome {
        let graph = try XCTUnwrap(SMILESAtomGraph(smiles), "unparseable reference \(smiles)", file: file, line: line)
        let request = AnalogEditRequest(
            reference: graph, count: count, minSimilarity: 0, keepScaffold: keepScaffold, families: families,
            allowedGroupIDs: groups, deniedGroupIDs: denied, direction: direction
        )
        return await AnalogEditEngine.generate(request) { _ in }
    }

    private func labels(_ outcome: AnalogEditOutcome) -> [String] { outcome.analogs.map(\.label) }

    // MARK: - SMILES atom graph

    func testTokenizerReadsTwoLetterBracketAndAromaticAtoms() throws {
        let graph = try XCTUnwrap(SMILESAtomGraph("CC(Cl)[C@H](Br)c1ccccc1"))
        XCTAssertEqual(graph.atoms.map(\.symbol), ["C", "C", "Cl", "C", "Br", "c", "c", "c", "c", "c", "c"])
        XCTAssertEqual(graph.atoms.map(\.isBracket), [false, false, false, true, false] + Array(repeating: false, count: 6))
        XCTAssertEqual(graph.parents[2], 1, "a branch hangs on the atom before its parenthesis")
        XCTAssertEqual(graph.parents[5], 3, "the atom after a closed branch continues the branch point")
    }

    func testTokenizerRejectsMalformedSMILES() {
        for smiles in ["C(C", "CC)", "C1CC", "CX", "[C"] {
            XCTAssertNil(SMILESAtomGraph(smiles), smiles)
        }
    }

    func testRingMembershipSeparatesRingFromChainBonds() throws {
        let graph = try XCTUnwrap(SMILESAtomGraph("Cc1ccccc1CC"))
        XCTAssertEqual(graph.inRing, [false] + Array(repeating: true, count: 6) + [false, false])
        XCTAssertFalse(graph.isRingBond(0, 1), "the methyl bond is not in the ring")
        XCTAssertTrue(graph.isRingBond(1, 6), "the ring-closing bond is")
    }

    func testRingLabelsIgnoreBracketAtomDigits() {
        XCTAssertEqual(SMILESAtomGraph.ringLabels(in: "c1ccc2ccccc2c1"), [1, 2])
        XCTAssertEqual(SMILESAtomGraph.ringLabels(in: "C%12CCCC%12"), [12])
        XCTAssertEqual(SMILESAtomGraph.ringLabels(in: "[NH3+]CC[13CH2]C1CC1"), [1], "digits inside brackets are charges and counts")
    }

    func testRenumberingMovesLabelsClearOfTheHost() {
        XCTAssertEqual(SMILESAtomGraph.renumberingRingLabels(in: "c1ccccc1", avoiding: [1]), "c2ccccc2")
        XCTAssertEqual(SMILESAtomGraph.renumberingRingLabels(in: "c1ccccc1", avoiding: []), "c1ccccc1")
        XCTAssertEqual(SMILESAtomGraph.renumberingRingLabels(in: "c1ccc2ccccc2c1", avoiding: [1, 2]), "c3ccc4ccccc4c3")
        XCTAssertEqual(SMILESAtomGraph.renumberingRingLabels(in: "C%10CCCC%10", avoiding: Set(1...10)), "C%11CCCC%11")
    }

    func testAttachingToNextAtomMovesTheChainIntoABranch() {
        XCTAssertEqual(SMILESAtomGraph.attachingToNextAtom("C(C)C"), "C(C)(C)")
        XCTAssertEqual(SMILESAtomGraph.attachingToNextAtom("OC"), "O(C)")
        XCTAssertEqual(SMILESAtomGraph.attachingToNextAtom("C#N"), "C(#N)")
        XCTAssertEqual(SMILESAtomGraph.attachingToNextAtom("F"), "F")
        XCTAssertEqual(SMILESAtomGraph.attachingToNextAtom("c1ccccc1"), "c1(ccccc1)")
    }

    // MARK: - Swap

    func testSwapSpliceKeepsRingLabelsOfTheHostApart() async throws {
        // Toluene written ring-first has ring label 1 open where the methyl hangs. A phenyl spliced
        // in with its own label 1 would close the host ring on the new atom instead of building biphenyl.
        let outcome = try await generate("c1ccc(C)cc1", families: [.swap], groups: ["Ph"])
        let biphenyl = try XCTUnwrap(outcome.analogs.first)
        XCTAssertEqual(biphenyl.label, "Me→Ph")
        XCTAssertEqual(biphenyl.descriptors.rings, 2)
        XCTAssertEqual(biphenyl.descriptors.heavyAtomCount, 12)
    }

    func testSwapReplacesAndRemovesALeadingSubstituent() async throws {
        let outcome = try await generate("Cc1ccccc1", families: [.swap], groups: ["H", "F"])
        XCTAssertEqual(Set(labels(outcome)), ["Me→H", "Me→F"])
        XCTAssertEqual(outcome.analogs.first { $0.label == "Me→H" }?.smiles, "c1ccccc1")
        XCTAssertEqual(outcome.analogs.first { $0.label == "Me→F" }?.smiles, "Fc1ccccc1")
    }

    func testSwapNamesALeadingSubstituentByItsCatalogueGroup() async throws {
        // "CO" at the start of anisole reads backwards: it is a methoxy, not carbon-oxygen.
        let outcome = try await generate("COc1ccccc1", families: [.swap], groups: ["F"])
        XCTAssertEqual(outcome.analogs.first { $0.smiles == "Fc1ccccc1" }?.label, "OMe→F")
    }

    func testSwapNeverBondsTwoHeteroatoms() async throws {
        let outcome = try await generate("CN(C)C", families: [.swap], groups: ["F", "Cl", "OH", "NH2", "Et"])
        XCTAssertFalse(outcome.analogs.isEmpty)
        for analog in outcome.analogs {
            for smarts in ["[#7]-[F,Cl,Br,I]", "[#7]-[#8]", "[#7]-[#7]"] {
                XCTAssertFalse(RDKitBridge.containsSubstructure(smiles: analog.smiles, smarts: smarts),
                               "\(analog.smiles) bonds two heteroatoms (\(smarts))")
            }
        }
    }

    func testSwapKeepsASulfonylToNitrogenBond() async throws {
        let outcome = try await generate("CN(C)C", families: [.swap], groups: ["SO2Me"])
        XCTAssertTrue(outcome.analogs.contains { RDKitBridge.containsSubstructure(smiles: $0.smiles, smarts: "[#7]S(=O)(=O)C") })
    }

    func testKeepScaffoldProtectsRingSubstituents() async throws {
        let biphenyl = "c1ccc(-c2ccccc2)cc1"
        let kept = try await generate(biphenyl, families: [.swap], groups: ["H"], keepScaffold: true)
        XCTAssertEqual(kept.candidateCount, 0, "no substituent without ring atoms")

        let released = try await generate(biphenyl, families: [.swap], groups: ["H"], keepScaffold: false)
        let benzene = try XCTUnwrap(released.analogs.first)
        XCTAssertEqual(benzene.smiles, "c1ccccc1")
        XCTAssertEqual(benzene.descriptors.rings, 1)
    }

    func testRemovalLeavesBracketAtomsAlone() async throws {
        // Dropping a substituent from [C@H] would leave its explicit hydrogen count short, so only
        // the whole side chain, which hangs on an aromatic carbon, may go.
        let bracket = try await generate("C[C@H](N)c1ccccc1", families: [.swap], groups: ["H"])
        XCTAssertEqual(bracket.analogs.map(\.smiles), ["c1ccccc1"])

        let plain = try await generate("CC(N)c1ccccc1", families: [.swap], groups: ["H"])
        XCTAssertEqual(Set(plain.analogs.map(\.smiles)), ["C(N)c1ccccc1", "CCc1ccccc1", "c1ccccc1"])
    }

    // MARK: - Scan

    func testScanAddsEachAllowedGroupOnAromaticCarbon() async throws {
        let outcome = try await generate("c1ccccc1", families: [.scan], groups: ["F", "Cl"])
        XCTAssertEqual(Set(outcome.analogs.map(\.smiles)).count, 2, "every position of benzene is equivalent")
        for analog in outcome.analogs {
            XCTAssertEqual(analog.descriptors.heavyAtomCount, 7)
            XCTAssertTrue(analog.label.hasPrefix("+"), analog.label)
        }
    }

    func testScanPutsTheBranchAfterTheRingMarkers() async throws {
        // A branch written before the ring label ("c(F)1ccccc1") is not the molecule it looks like.
        let outcome = try await generate("c1ccccc1", families: [.scan], groups: ["F"])
        XCTAssertEqual(outcome.analogs.map(\.smiles), ["c1(F)ccccc1"])
    }

    // MARK: - Exclude list

    func testExcludedGroupsAreDropped() async throws {
        let all = try await generate("c1ccccc1", families: [.scan], groups: ["F", "Cl"])
        XCTAssertEqual(all.analogs.count, 2)

        let withoutFluorine = try await generate("c1ccccc1", families: [.scan], groups: ["F", "Cl"], excluding: ["F"])
        XCTAssertEqual(withoutFluorine.analogs.map(\.label).filter { $0.hasPrefix("+Cl") }.count, 1)
        XCTAssertFalse(withoutFluorine.analogs.contains { $0.label.hasPrefix("+F") })
        XCTAssertEqual(withoutFluorine.excludedCount, 1)
    }

    func testAGroupTheReferenceAlreadyCarriesIsNotExcluded() async throws {
        let outcome = try await generate("Fc1ccccc1", families: [.scan], groups: ["Cl"], excluding: ["F"])
        XCTAssertEqual(outcome.excludedCount, 0)
        XCTAssertEqual(outcome.analogs.count, 3, "ortho, meta and para chlorofluorobenzene")
    }

    // MARK: - Bioisosteres

    func testBioisosteresSwapAtomsAndGroups() async throws {
        let outcome = try await generate("CC(=O)Nc1ccccc1", families: [.bioisostere])
        let byLabel = Dictionary(outcome.analogs.map { ($0.label, $0.smiles) }, uniquingKeysWith: { first, _ in first })
        XCTAssertEqual(byLabel["O→S"], "CC(=S)Nc1ccccc1")
        XCTAssertEqual(byLabel["NH→O"], "CC(=O)Oc1ccccc1")
        XCTAssertEqual(byLabel["CO→SO2"], "CS(=O)(=O)Nc1ccccc1")
    }

    func testRingAtomBioisosteresNeedKeepScaffoldOff() async throws {
        let kept = try await generate("CC(=O)Nc1ccccc1", families: [.bioisostere], keepScaffold: true)
        XCTAssertFalse(labels(kept).contains { $0.hasPrefix("CH→N") })

        let released = try await generate("CC(=O)Nc1ccccc1", families: [.bioisostere], keepScaffold: false)
        let pyridines = released.analogs.filter { $0.label.hasPrefix("CH→N") }
        XCTAssertFalse(pyridines.isEmpty)
        XCTAssertTrue(pyridines.allSatisfy { RDKitBridge.containsSubstructure(smiles: $0.smiles, smarts: "n") })
    }

    // MARK: - Pool

    func testEveryFamilyIsRepresentedInAShortList() async throws {
        let outcome = try await generate("CC(=O)Nc1ccc(C)cc1", keepScaffold: false, count: 9)
        XCTAssertEqual(outcome.analogs.count, 9)
        XCTAssertTrue(labels(outcome).contains { $0.hasPrefix("+") }, "a scan")
        XCTAssertTrue(labels(outcome).contains { $0.contains("→") && !$0.hasPrefix("+") }, "a swap or bioisostere")
    }

    func testLabelsAreUniqueAcrossSites() async throws {
        let outcome = try await generate("CC(=O)Nc1ccc(C)cc1Cl", keepScaffold: false)
        XCTAssertGreaterThan(outcome.analogs.count, 20)
        XCTAssertEqual(Set(labels(outcome)).count, outcome.analogs.count)
    }

    func testNoEditFamilyMeansNoCandidates() async throws {
        let outcome = try await generate("c1ccccc1", families: [])
        XCTAssertEqual(outcome.candidateCount, 0)
        XCTAssertTrue(outcome.analogs.isEmpty)
    }

    // MARK: - Property direction

    func testPolarityDirectionRanksTheMostPolarEditsFirst() async throws {
        let reference = try XCTUnwrap(RDKitBridge.computeDescriptors(smiles: "CCc1ccccc1"))
        let outcome = try await generate("CCc1ccccc1", groups: ["F", "OH", "NH2", "Me", "Et", "Ph"], count: 8,
                                         direction: AnalogPropertyDirection(polarity: 1))
        XCTAssertEqual(outcome.analogs.count, 8)
        // Alignment counts a polarity change of 25 Å² as full marks; beyond that edits tie.
        let scaled = outcome.analogs.map { min(25, $0.descriptors.tpsa - reference.tpsa) }
        XCTAssertTrue(zip(scaled, scaled.dropFirst()).allSatisfy { $0 >= $1 }, "\(scaled)")
        XCTAssertGreaterThanOrEqual(try XCTUnwrap(scaled.first), 20)
    }

    func testSizeDirectionPrefersSmallerAnalogsWhenNegative() async throws {
        let reference = try XCTUnwrap(RDKitBridge.computeDescriptors(smiles: "CCCc1ccccc1"))
        let outcome = try await generate("CCCc1ccccc1", groups: ["H", "F", "Me", "Et", "Ph"], count: 4,
                                         direction: AnalogPropertyDirection(size: -1))
        let top = try XCTUnwrap(outcome.analogs.first)
        XCTAssertLessThan(top.descriptors.molecularWeight, reference.molecularWeight)
    }

    func testDirectionIsNeutralBelowTheThreshold() {
        XCTAssertTrue(AnalogPropertyDirection().isNeutral)
        XCTAssertTrue(AnalogPropertyDirection(polarity: 0.004).isNeutral)
        XCTAssertFalse(AnalogPropertyDirection(size: -0.5).isNeutral)
    }

    func testAlignmentMeasuresDescriptorChanges() throws {
        let reference = try XCTUnwrap(RDKitBridge.computeDescriptors(smiles: "c1ccccc1"))
        let phenol = try XCTUnwrap(RDKitBridge.computeDescriptors(smiles: "Oc1ccccc1"))
        XCTAssertGreaterThan(AnalogPropertyDirection(polarity: 1).alignment(of: phenol, over: reference), 0.5)
        XCTAssertLessThan(AnalogPropertyDirection(polarity: -1).alignment(of: phenol, over: reference), -0.5)
        XCTAssertGreaterThan(AnalogPropertyDirection(lipophilicity: -1).alignment(of: phenol, over: reference), 0)
    }

    // MARK: - Scaffold generator

    func testScaffoldDecorationDoesNotCloseTheScaffoldRingWithAGroupRing() throws {
        var config = ScaffoldGeneratorConfig()
        config.mode = .rgroupDecoration
        config.allowedGroupIDs = ["Ph"]
        config.minSimilarity = 0
        let analogs = try ScaffoldAnalogGenerator.generate(scaffoldSmiles: "c1ccc(*)cc1", config: config)
        let biphenyl = try XCTUnwrap(analogs.first)
        XCTAssertEqual(biphenyl.descriptors.rings, 2)
        XCTAssertEqual(biphenyl.descriptors.heavyAtomCount, 12)
    }
}
