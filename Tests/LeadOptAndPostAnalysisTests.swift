// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
@testable import Druse

final class LeadOptAndPostAnalysisTests: XCTestCase {

    // MARK: - 1C: PAINS / Brenk / QED / SA Score & New Edit Families

    func testMedChemProfileDetectsPAINSAndComputesQEDAndSAScore() throws {
        // Aspirin: clean drug-like molecule, easy to synthesize
        let aspirin = try XCTUnwrap(RDKitBridge.computeMedChemProfile(smiles: "CC(=O)Oc1ccccc1C(=O)O"))
        XCTAssertEqual(aspirin.painsCount, 0)
        XCTAssertGreaterThan(aspirin.qed, 0.4)
        XCTAssertLessThanOrEqual(aspirin.qed, 1.0)
        XCTAssertGreaterThanOrEqual(aspirin.saScore, 1.0)
        XCTAssertLessThan(aspirin.saScore, 4.0)

        // Rhodanine motif: classic PAINS alert
        let rhodanine = try XCTUnwrap(RDKitBridge.computeMedChemProfile(smiles: "O=C1NC(=S)SC1=Cc2ccccc2"))
        XCTAssertGreaterThan(rhodanine.painsCount, 0, "Rhodanine-ene should trigger RDKit PAINS")
    }

    func testFluorineScanAndEscapeFlatnessGenerateValidAnalogs() async throws {
        let graph = try XCTUnwrap(SMILESAtomGraph("CCc1ccccc1"))
        let fReq = AnalogEditRequest(
            reference: graph, count: 30, minSimilarity: 0, keepScaffold: true,
            families: [.fluorineScan], allowedGroupIDs: FunctionalGroupCatalog.defaultAllowIDs,
            deniedGroupIDs: [], direction: AnalogPropertyDirection()
        )
        let fOut = await AnalogEditEngine.generate(fReq) { _ in }
        XCTAssertTrue(fOut.analogs.contains { $0.label.hasPrefix("+F") })
        XCTAssertTrue(fOut.analogs.contains { $0.label.hasPrefix("+Me") })

        let eReq = AnalogEditRequest(
            reference: graph, count: 30, minSimilarity: 0, keepScaffold: false,
            families: [.escapeFlatness], allowedGroupIDs: FunctionalGroupCatalog.defaultAllowIDs,
            deniedGroupIDs: [], direction: AnalogPropertyDirection()
        )
        let eOut = await AnalogEditEngine.generate(eReq) { _ in }
        XCTAssertTrue(eOut.analogs.contains { $0.label.contains("Ph→BCP") || $0.label.contains("Ph→cPr") })
        if let bcp = eOut.analogs.first(where: { $0.label.contains("Ph→BCP") }) {
            XCTAssertGreaterThan(bcp.descriptors.fractionCSP3, 0.5)
        }
    }

    // MARK: - 2A & 2B: Per-Residue Breakdown, BUPA & ΔSASA

    func testEnergyBreakdownAndBUPADetection() {
        // Synthetic pocket: hydrophobic cage surrounding a ligand with one buried carbonyl O (no HBD partner!)
        var protAtoms: [Atom] = []
        var resAtomIndices: [Int] = []
        let cageOffsets: [SIMD3<Float>] = [
            SIMD3(3.5, 0, 0), SIMD3(-3.5, 0, 0), SIMD3(0, 3.5, 0), SIMD3(0, -3.5, 0),
            SIMD3(0, 0, 3.5), SIMD3(0, 0, -3.5), SIMD3(2.8, 2.5, 0), SIMD3(-2.8, -2.5, 0),
            SIMD3(2.8, 0, 2.5), SIMD3(-2.8, 0, -2.5), SIMD3(0, 2.8, 2.5), SIMD3(0, -2.8, -2.5)
        ]
        for (i, pos) in cageOffsets.enumerated() {
            protAtoms.append(Atom(id: i, element: .C, position: pos, name: "CG",
                                  residueName: "LEU", residueSeq: 10 + i, chainID: "A"))
            resAtomIndices.append(i)
        }
        let residues = resAtomIndices.map { idx in
            Residue(id: idx, name: "LEU", sequenceNumber: 10 + idx, chainID: "A", atomIndices: [idx])
        }

        // Formaldehyde-like C=O buried inside the hydrophobic cage -> O has no donor partner => BUPA!
        let ligAtoms = [
            Atom(id: 0, element: .C, position: SIMD3(-0.6, 0, 0), name: "C1"),
            Atom(id: 1, element: .O, position: SIMD3(0.6, 0, 0), name: "O1")
        ]
        let ligBonds = [Bond(id: 0, atomIndex1: 0, atomIndex2: 1, order: .double)]
        let report = PoseEnergyBreakdownAnalyzer.analyze(
            proteinAtoms: protAtoms,
            proteinResidues: residues,
            ligandHeavyAtoms: ligAtoms,
            ligandHeavyPositions: ligAtoms.map(\.position),
            ligandBonds: ligBonds,
            poseLabel: "pose 1",
            burialThreshold: 0.65
        )

        XCTAssertFalse(report.residueContributions.isEmpty)
        XCTAssertGreaterThan(report.complementarity.deltaSASA, 30.0)
        XCTAssertGreaterThan(report.complementarity.buriedFraction, 0.5)
        XCTAssertTrue(report.bupas.contains { $0.side == BUPAFinding.Side.ligand && $0.atomIndex == 1 },
                      "Buried carbonyl O surrounded solely by hydrophobic carbons must be flagged as a BUPA")
    }

    // MARK: - 1B: 3D Exit-Vector Clearance & Polarity

    func testExitVectorAnalyzerDistinguishesOpenVsBlockedVectors() throws {
        // Benzene in XY plane centered at origin; block +X side with a protein wall, leave -X open
        let graph = try XCTUnwrap(SMILESAtomGraph("c1ccccc1"))
        let r: Float = 1.4
        let angles: [Float] = (0..<6).map { Float($0) * (Float.pi / 3.0) }
        let ligAtoms = angles.enumerated().map { idx, ang in
            Atom(id: idx, element: .C, position: SIMD3(cos(ang) * r, sin(ang) * r, 0), name: "C\(idx + 1)")
        }
        let ligBonds = (0..<6).map { i in Bond(id: i, atomIndex1: i, atomIndex2: (i + 1) % 6, order: .aromatic) }

        // Protein wall right next to atom 0 at (+3.6, 0, 0)
        let protAtoms = [
            Atom(id: 0, element: .C, position: SIMD3(3.6, 0.0, 0.0), name: "CB", residueName: "ALA", residueSeq: 50, chainID: "A"),
            Atom(id: 1, element: .C, position: SIMD3(3.6, 0.8, 0.0), name: "CG", residueName: "ALA", residueSeq: 50, chainID: "A"),
            Atom(id: 2, element: .C, position: SIMD3(3.6, -0.8, 0.0), name: "CD", residueName: "ALA", residueSeq: 50, chainID: "A"),
            Atom(id: 3, element: .C, position: SIMD3(3.6, 0.0, 0.8), name: "CE", residueName: "ALA", residueSeq: 50, chainID: "A"),
            Atom(id: 4, element: .C, position: SIMD3(3.6, 0.0, -0.8), name: "CZ", residueName: "ALA", residueSeq: 50, chainID: "A")
        ]

        let vectors = ExitVectorAnalyzer.analyze(
            graph: graph,
            ligandHeavyAtoms: ligAtoms,
            ligandHeavyPositions: ligAtoms.map(\.position),
            ligandBonds: ligBonds,
            proteinAtoms: protAtoms
        )
        XCTAssertEqual(vectors.count, 6)
        let blockedSite = try XCTUnwrap(vectors.first { $0.id == 0 })
        let openSite = try XCTUnwrap(vectors.first { $0.id == 3 })
        XCTAssertLessThan(blockedSite.clearanceAngstrom, 2.5)
        XCTAssertGreaterThan(openSite.clearanceAngstrom, 6.0)
    }

    // MARK: - 2E: Enrichment, Consensus, Efficiency & Diversity

    func testEnrichmentMetricsPerfectSeparation() throws {
        var items: [(name: String, score: Float, isActive: Bool)] = []
        for i in 0..<10 { items.append(("Act\(i)", -10.0 - Float(i) * 0.1, true)) }
        for i in 0..<90 { items.append(("Dec\(i)", -5.0 + Float(i) * 0.05, false)) }

        let metrics = try XCTUnwrap(ScreeningPostAnalyzer.computeEnrichment(items: items))
        XCTAssertEqual(metrics.rocAUC, 1.0, accuracy: 1e-6)
        XCTAssertEqual(metrics.prAUC, 1.0, accuracy: 1e-6)
        XCTAssertEqual(metrics.bedroc20, 1.0, accuracy: 1e-4)
        XCTAssertEqual(metrics.ef10, 10.0, accuracy: 1e-4)
    }

    func testConsensusAndApparentAffinityAndDiversity() {
        let ligands = [
            (id: "A", name: "LigA", scores: ["Drusina": Float(-9.0), "GBVI/WSA": Float(-8.5)]),
            (id: "B", name: "LigB", scores: ["Drusina": Float(-9.5), "GBVI/WSA": Float(-4.0)]),
            (id: "C", name: "LigC", scores: ["Drusina": Float(-6.0), "GBVI/WSA": Float(-5.0)])
        ]
        let zRanked = ScreeningPostAnalyzer.computeConsensus(ligands: ligands, methods: ["Drusina", "GBVI/WSA"], mode: .zScore)
        XCTAssertEqual(zRanked.first?.id, "A")

        let eff = ScreeningPostAnalyzer.efficiencyMetrics(score: -10.0, heavyAtoms: 25, logP: 2.5, formPopulation: 0.01)
        XCTAssertEqual(eff.ligandEfficiency, 0.4, accuracy: 1e-4)
        XCTAssertNotNil(eff.apparentAffinity)
        // 1% population penalty ≈ -0.5925 * ln(0.01) ≈ +2.73 kcal/mol
        XCTAssertEqual(eff.statePenalty ?? 0, 2.728, accuracy: 0.05)

        let cross = ScreeningPostAnalyzer.buildCrossDockingMatrix(scoresByTarget: [
            "T1": ["L1": -10.5, "L2": -7.0],
            "T2": ["L1": -8.0, "L2": -9.5]
        ])
        XCTAssertEqual(cross.first?.ligandName, "L1")
        XCTAssertEqual(cross.first?.bestTarget, "T1")
        XCTAssertEqual(cross.first?.selectivityMargin ?? 0, 2.5, accuracy: 1e-4)
    }

    // MARK: - 2F: Reproducible HTML & Markdown Report Export

    func testReportExporterProducesHTMLAndMarkdown() {
        let emptyReport = PoseAnalysisReport(
            poseLabel: "pose 1", mode: .drusina, residueContributions: [], ligandContributions: [], bupas: [],
            complementarity: PocketComplementarity(
                ligandFreeSASA: 400, ligandComplexSASA: 100, deltaSASA: 300, buriedFraction: 0.75,
                buriedApolarSASA: 220, buriedPolarSASA: 80, shapeComplementarity: 0.68,
                unfilledSubpocketVolume: 45, unfilledProbePositions: []
            )
        )
        let input = AnalysisReportInput(
            receptorName: "3RZE", ligandName: "Doxepin", ligandSMILES: "CN(C)CCC=C1c2ccccc2COc2ccccc12",
            prepPH: 7.4, scoringMethod: .drusina, poseRank: 1, result: nil,
            breakdown: emptyReport, plifBits: [], stability: nil, svgDepiction: nil,
            druseScriptSnippet: "fetch 3rze; dock", generatedAt: Date()
        )
        let html = AnalysisReportExporter.render(input, format: .html)
        let md = AnalysisReportExporter.render(input, format: .markdown)
        XCTAssertTrue(html.contains("<!DOCTYPE html>"))
        XCTAssertTrue(html.contains("3RZE"))
        XCTAssertTrue(md.contains("# Druse Docking & Post-Analysis Report"))
        XCTAssertTrue(md.contains("fetch 3rze; dock"))
    }
}
