// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import XCTest
@testable import Druse

final class MOEParityDockingTests: XCTestCase {

    // MARK: - Jalon 1: Kabsch Alignment, Triangle Matcher & Template Docking

    func testKabschAlignmentRecoversExactRotationAndTranslation() throws {
        let src: [SIMD3<Float>] = [
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(2.5, 0, 0),
            SIMD3<Float>(0.5, 3.0, 0),
            SIMD3<Float>(1.0, 1.0, 2.2)
        ]
        let trueRot = simd_normalize(simd_quatf(angle: 1.15, axis: simd_normalize(SIMD3<Float>(1, -2, 0.5))))
        let trueTrans = SIMD3<Float>(7.2, -3.4, 12.8)
        let dst = src.map { trueRot.act($0) + trueTrans }

        let aligned = try XCTUnwrap(TriangleMatcher.kabschAlignment(source: src, target: dst))
        XCTAssertLessThan(aligned.rmsd, 1e-4)
        for i in src.indices {
            let mapped = aligned.rotation.act(src[i]) + aligned.translation
            XCTAssertLessThan(simd_distance(mapped, dst[i]), 1e-3)
        }
    }

    func testTemplateMCSMatchesCoreAtomsAndBuildsTetherConstraints() throws {
        // Benzene core shared between toluene (template) and phenol (ligand)
        let tmplMol = try XCTUnwrap(RDKitBridge.prepareLigand(smiles: "Cc1ccccc1", name: "toluene").molecule)
        let ligMol = try XCTUnwrap(RDKitBridge.prepareLigand(smiles: "Oc1ccccc1", name: "phenol").molecule)

        var cfg = TemplateDockingConfig()
        cfg.mode = .tethered
        cfg.templateAtoms = tmplMol.atoms
        cfg.templateBonds = tmplMol.bonds
        cfg.templateName = "toluene"
        cfg.tetherForceConstant = 12.0
        cfg.flatBottomRadius = 0.4

        let heavyLig = ligMol.atoms.filter { $0.element != .H }
        let centroid = heavyLig.reduce(SIMD3<Float>.zero) { $0 + $1.position } / Float(heavyLig.count)
        let match = try XCTUnwrap(TemplateDockingHelper.match(
            ligandName: "phenol",
            ligandAtoms: ligMol.atoms,
            ligandBonds: ligMol.bonds,
            centroid: centroid,
            config: cfg
        ))
        XCTAssertGreaterThanOrEqual(match.pairs.count, 6)

        let constraints = TemplateDockingHelper.buildTetherConstraints(match: match, config: cfg)
        XCTAssertEqual(constraints.count, match.pairs.count)
        XCTAssertTrue(constraints.allSatisfy { $0.ligandAtomIndex != nil && abs($0.distanceThreshold - 0.4) < 1e-4 })
    }

    func testHardCoreTorsionFilterFreezesInternalCoreBonds() {
        let edges = [
            TorsionEdge(atom1: 0, atom2: 1, movingStart: 0, movingCount: 2),
            TorsionEdge(atom1: 1, atom2: 2, movingStart: 2, movingCount: 2),
            TorsionEdge(atom1: 2, atom2: 3, movingStart: 4, movingCount: 1)
        ]
        let core: Set<Int> = [0, 1, 2]
        let filtered = TemplateDockingHelper.filterTorsionsForHardCore(edges: edges, matchedHeavyIndices: core)
        XCTAssertEqual(filtered.count, 1)
        XCTAssertEqual(filtered[0].atom1, 2)
        XCTAssertEqual(filtered[0].atom2, 3)
    }

    // MARK: - Jalon 2: Metal Joint Complex GBSA Analytical Gradients & Refinement

    func testComplexGBSAAnalyticalGradientsMatchFiniteDifferences() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let refiner = ComplexRefiner(device: device) else {
            throw XCTSkip("Metal device unavailable")
        }

        // Build a compact charged receptor-ligand test system (bonded + angle + torsion + Coulomb + LJ + OBC-II GBSA)
        let protAtoms: [Atom] = [
            Atom(id: 0, element: .C, position: SIMD3<Float>(0.0, 0.0, 0.0), name: "CA", residueName: "ASP", residueSeq: 10, chainID: "A", charge: 0.1),
            Atom(id: 1, element: .C, position: SIMD3<Float>(1.52, 0.0, 0.0), name: "CB", residueName: "ASP", residueSeq: 10, chainID: "A", charge: -0.05),
            Atom(id: 2, element: .C, position: SIMD3<Float>(2.28, 1.32, 0.0), name: "CG", residueName: "ASP", residueSeq: 10, chainID: "A", charge: 0.799),
            Atom(id: 3, element: .O, position: SIMD3<Float>(3.52, 1.35, 0.2), name: "OD1", residueName: "ASP", residueSeq: 10, chainID: "A", charge: -0.801),
            Atom(id: 4, element: .O, position: SIMD3<Float>(1.65, 2.40, -0.2), name: "OD2", residueName: "ASP", residueSeq: 10, chainID: "A", charge: -0.801)
        ]
        let protBonds: [Bond] = [
            Bond(id: 0, atomIndex1: 0, atomIndex2: 1, order: .single),
            Bond(id: 1, atomIndex1: 1, atomIndex2: 2, order: .single),
            Bond(id: 2, atomIndex1: 2, atomIndex2: 3, order: .double),
            Bond(id: 3, atomIndex1: 2, atomIndex2: 4, order: .single)
        ]
        let ligAtoms: [Atom] = [
            Atom(id: 0, element: .N, position: SIMD3<Float>(6.3, 1.5, 0.3), name: "N1", residueName: "LIG", charge: 0.65, formalCharge: 1),
            Atom(id: 1, element: .C, position: SIMD3<Float>(7.75, 1.6, 0.2), name: "C1", residueName: "LIG", charge: 0.20),
            Atom(id: 2, element: .C, position: SIMD3<Float>(8.4, 2.95, 0.5), name: "C2", residueName: "LIG", charge: 0.15),
            Atom(id: 3, element: .C, position: SIMD3<Float>(9.9, 3.05, 0.1), name: "C3", residueName: "LIG", charge: 0.0)
        ]
        let ligBonds: [Bond] = [
            Bond(id: 0, atomIndex1: 0, atomIndex2: 1, order: .single),
            Bond(id: 1, atomIndex1: 1, atomIndex2: 2, order: .single),
            Bond(id: 2, atomIndex1: 2, atomIndex2: 3, order: .single)
        ]

        var cfg = ComplexRefinementConfig()
        cfg.mode = .inducedFit
        cfg.useGBSA = true
        cfg.sidechainTetherK = 1.5
        cfg.backboneTetherK = 10.0

        // Slightly perturb ligand pose so bond/angle/torsion/tether/GBSA gradients are all non-zero
        let dockedPos = ligAtoms.map { $0.position + SIMD3<Float>(0.12, -0.08, 0.05) }
        let sys = try XCTUnwrap(ComplexForceFieldBuilder.build(
            proteinAtoms: protAtoms,
            proteinBonds: protBonds,
            ligandHeavyAtoms: ligAtoms,
            ligandHeavyBonds: ligBonds,
            dockedLigandPositions: dockedPos,
            ligandRotors: 1,
            config: cfg
        ))

        let check = try XCTUnwrap(refiner.verifyAnalyticalGradients(system: sys, useGBSA: true, epsilon: 2e-3, maxAtomsToCheck: 8))
        XCTAssertLessThan(check.maxRelError, 0.03, "Analytical GPU gradient diverged from finite differences (maxAbs=\(check.maxAbsError), maxRel=\(check.maxRelError))")

        let out = try XCTUnwrap(refiner.refine(system: sys, maxIterations: 60, useGBSA: true))
        XCTAssertLessThanOrEqual(out.finalTotalEnergy, out.initialTotalEnergy + 1e-3)
        XCTAssertTrue(out.gbwsaScore.isFinite)
    }

    // MARK: - Jalon 3: Covalent Docking, Displaceable Waters & Receptor Ensemble

    func testCovalentReactionLibraryPreparesAcrylamideAndHaloacetamideAdducts() throws {
        // 1. Michael acceptor acrylamide (bond order C=C -> C-C)
        let rxnAcryl = try XCTUnwrap(CovalentReactionLibrary.reaction(id: "michael_acrylamide"))
        let acryl = try XCTUnwrap(RDKitBridge.prepareCovalentAdduct(
            ligandSmilesOrMol: "C=CC(=O)Nc1ccccc1",
            isMolBlock: false,
            name: "acryl",
            warheadSmarts: rxnAcryl.warheadSMARTS,
            reactiveMatchIndex: rxnAcryl.reactiveMatchIndex,
            partnerMatchIndex: rxnAcryl.partnerMatchIndex,
            leavingGroupMatchIndex: rxnAcryl.leavingGroupMatchIndex,
            breakRingBond: rxnAcryl.breakRingBond
        ))
        XCTAssertGreaterThanOrEqual(acryl.reactiveHeavyIndex, 0)
        XCTAssertEqual(acryl.molecule.atoms.filter { $0.element != .H }.count, 11)

        // 2. Alpha-chloroacetamide SN2 (Cl leaving group removed!)
        let rxnHalo = try XCTUnwrap(CovalentReactionLibrary.reaction(id: "haloacetamide"))
        let halo = try XCTUnwrap(RDKitBridge.prepareCovalentAdduct(
            ligandSmilesOrMol: "ClCC(=O)Nc1ccccc1",
            isMolBlock: false,
            name: "halo",
            warheadSmarts: rxnHalo.warheadSMARTS,
            reactiveMatchIndex: rxnHalo.reactiveMatchIndex,
            partnerMatchIndex: rxnHalo.partnerMatchIndex,
            leavingGroupMatchIndex: rxnHalo.leavingGroupMatchIndex,
            breakRingBond: rxnHalo.breakRingBond
        ))
        let heavyHalo = halo.molecule.atoms.filter { $0.element != .H }
        XCTAssertFalse(heavyHalo.contains { $0.element == .Cl }, "Chloride leaving group must be removed in covalent adduct")
        XCTAssertGreaterThanOrEqual(halo.reactiveHeavyIndex, 0)
    }

    func testDisplaceableWaterEvaluationRewardsBridgeAndPenalizesClash() {
        let water = DisplaceableWater(
            id: 0, chainID: "A", residueSeq: 501,
            oxygenPosition: SIMD3<Float>(0, 0, 0),
            proteinHBondCount: 2, buriedness: 0.7, displacementPenalty: 1.35
        )
        let ligAtom = [Atom(id: 0, element: .O, position: .zero, name: "O1", residueName: "LIG")]

        // Case A: Bridging H-bond at 2.9 Å -> negative stabilizing correction
        let bridgeEval = WaterDockingAnalyzer.evaluatePose(
            ligandHeavyAtoms: ligAtom,
            ligandPositions: [SIMD3<Float>(2.9, 0, 0)],
            waters: [water]
        )
        XCTAssertEqual(bridgeEval.bridgingCount, 1)
        XCTAssertLessThan(bridgeEval.netEnergyCorrection, 0)

        // Case B: Steric displacement at 1.2 Å -> positive displacement cost
        let dispEval = WaterDockingAnalyzer.evaluatePose(
            ligandHeavyAtoms: ligAtom,
            ligandPositions: [SIMD3<Float>(1.2, 0, 0)],
            waters: [water]
        )
        XCTAssertEqual(dispEval.displacedWaterIDs, [0])
        XCTAssertGreaterThan(dispEval.netEnergyCorrection, 1.0)
    }

    func testReceptorEnsembleBoltzmannAggregation() {
        let energies: [Float] = [-10.0, -7.0, -6.5]
        let best = ReceptorEnsembleLoader.aggregateScore(energiesByReceptor: energies, mode: .best)
        let boltz = ReceptorEnsembleLoader.aggregateScore(energiesByReceptor: energies, mode: .boltzmann)
        XCTAssertEqual(best, -10.0, accuracy: 1e-4)
        XCTAssertGreaterThan(boltz, -10.0)
        XCTAssertLessThan(boltz, -9.0)
    }

    // MARK: - Jalon 4: Metal Vacant Coordination Sites, Stereoisomers & Coupled Protonation

    func testMetalCoordinationAnalyzerFindsFourthTetrahedralZnSite() throws {
        // Ideal tetrahedral Zn(His)3 at origin with 3 occupied vertices at 2.05 Å
        let s: Float = 2.05 / sqrt(3.0)
        let atoms: [Atom] = [
            Atom(id: 0, element: .Zn, position: .zero, name: "ZN", residueName: "ZN", residueSeq: 300, chainID: "A", formalCharge: 2, isHetAtom: true),
            Atom(id: 1, element: .N, position: SIMD3<Float>( s,  s,  s), name: "NE2", residueName: "HIS", residueSeq: 94, chainID: "A"),
            Atom(id: 2, element: .N, position: SIMD3<Float>( s, -s, -s), name: "NE2", residueName: "HIS", residueSeq: 96, chainID: "A"),
            Atom(id: 3, element: .N, position: SIMD3<Float>(-s,  s, -s), name: "ND1", residueName: "HIS", residueSeq: 119, chainID: "A")
        ]
        let sites = MetalCoordinationAnalyzer.analyze(proteinAtoms: atoms)
        XCTAssertEqual(sites.count, 1)
        let zn = try XCTUnwrap(sites.first)
        XCTAssertEqual(zn.geometry, .tetrahedral)
        XCTAssertEqual(zn.coordinatingAtoms.count, 3)
        XCTAssertEqual(zn.vacantSites.count, 1)
        let expectedFourth = SIMD3<Float>(-s, -s, s)
        XCTAssertLessThan(simd_distance(zn.vacantSites[0], expectedFourth), 0.05)
    }

    func testStereoisomerEnumerationExpandsUnassignedChiralCenters() {
        // 2,3-dihydroxybutanoic acid with 2 unassigned stereocenters -> 4 stereoisomers
        let isomers = RDKitBridge.enumerateStereoisomers(smiles: "CC(O)C(O)C(=O)O", onlyUnassigned: true, maxIsomers: 16)
        XCTAssertEqual(isomers.count, 4)
        XCTAssertEqual(Set(isomers).count, 4)
    }

    func testCoupledProtonationOptimizesActiveSiteComplex() throws {
        // Two nearby carboxylates + anionic ligand near an ASP at pH 5.5 -> favors neutral ASH protonation
        let protAtoms: [Atom] = [
            Atom(id: 0, element: .C, position: SIMD3<Float>(0, 0, 0), name: "CG", residueName: "ASP", residueSeq: 25, chainID: "A"),
            Atom(id: 1, element: .O, position: SIMD3<Float>(1.2, 0, 0), name: "OD1", residueName: "ASP", residueSeq: 25, chainID: "A"),
            Atom(id: 2, element: .O, position: SIMD3<Float>(0, 1.2, 0), name: "OD2", residueName: "ASP", residueSeq: 25, chainID: "A")
        ]
        let ligAtoms: [Atom] = [
            Atom(id: 0, element: .O, position: SIMD3<Float>(3.0, 0.5, 0), name: "O1", residueName: "LIG", charge: -1.0, formalCharge: -1)
        ]
        let report = try XCTUnwrap(CoupledProtonationOptimizer.optimize(
            proteinAtoms: protAtoms,
            ligandName: "anion",
            ligandAtoms: ligAtoms,
            ligandBonds: [],
            ligandSMILES: nil,
            pH: 5.0
        ))
        XCTAssertEqual(report.residueShifts.first?.toState, "ASH")
        XCTAssertGreaterThan(report.stabilizationVsUncoupledKcal, 0)
    }

    // MARK: - Jalon 5: PLIF Analyzer

    func testPLIFComputesExpectedBitsTanimotoFilteringAndExports() {
        let protAtoms: [Atom] = [
            Atom(id: 0, element: .O, position: SIMD3<Float>(0, 0, 0), name: "OD1", residueName: "ASP", residueSeq: 189, chainID: "A"),
            Atom(id: 1, element: .O, position: SIMD3<Float>(4.0, 0, 0), name: "O", residueName: "MET", residueSeq: 793, chainID: "A"),
            Atom(id: 2, element: .C, position: SIMD3<Float>(0, 4.0, 0), name: "CD1", residueName: "LEU", residueSeq: 718, chainID: "A")
        ]
        let ligAtoms: [Atom] = [
            Atom(id: 0, element: .N, position: .zero, name: "N1", residueName: "LIG", charge: 0.8, formalCharge: 1),
            Atom(id: 1, element: .C, position: .zero, name: "C1", residueName: "LIG", charge: 0.0)
        ]
        let fp1 = PLIFAnalyzer.computeFingerprint(
            proteinAtoms: protAtoms,
            ligandHeavyAtoms: ligAtoms,
            ligandPositions: [SIMD3<Float>(2.9, 0, 0), SIMD3<Float>(0.5, 2.5, 0)],
            poseIndex: 0,
            ligandName: "hit1",
            score: -9.1
        )
        XCTAssertTrue(fp1.bits.contains(PLIFBitKey(chainID: "A", residueName: "ASP", residueSeq: 189, bit: .ionic)))
        XCTAssertTrue(fp1.bits.contains(PLIFBitKey(chainID: "A", residueName: "ASP", residueSeq: 189, bit: .scHBondAcceptor)))
        XCTAssertTrue(fp1.bits.contains(PLIFBitKey(chainID: "A", residueName: "LEU", residueSeq: 718, bit: .hydrophobic)))
        XCTAssertEqual(PLIFAnalyzer.tanimoto(fp1.bits, fp1.bits), 1.0, accuracy: 1e-5)

        let filtered = PLIFAnalyzer.filter([fp1], specs: ["A:ASP189:ionic", "LEU718:hydro"], matchAll: true)
        XCTAssertEqual(filtered.count, 1)

        let clusters = PLIFAnalyzer.cluster([fp1], tanimotoThreshold: 0.7)
        XCTAssertEqual(clusters.count, 1)

        let csv = PLIFAnalyzer.exportCSV([fp1])
        XCTAssertTrue(csv.contains("A:ASP189:ionic"))
        let json = PLIFAnalyzer.exportJSON([fp1])
        XCTAssertTrue(json.contains("A:ASP189:ionic"))
    }

    // MARK: - Native Metal 3D Engine (FastDG + MMFF94.metal)

    func testMetalFastDGGeneratesValidAchiralAndChiralConformers() throws {
        let aspirin = try XCTUnwrap(RDKitBridge.benchmark3DGen(
            smiles: "CC(=O)Oc1ccccc1C(=O)O",
            numConformers: 8
        ))
        XCTAssertEqual(aspirin.metalValid, 8)
        XCTAssertEqual(aspirin.rdkitValid, 8)

        let sIbuprofen = try XCTUnwrap(RDKitBridge.benchmark3DGen(
            smiles: "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1",
            numConformers: 8
        ))
        XCTAssertGreaterThan(sIbuprofen.metalValid, 0)
        XCTAssertEqual(sIbuprofen.rdkitValid, 8)
    }
}
