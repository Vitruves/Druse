// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import XCTest
@testable import Druse

final class PoseStabilityMDTests: XCTestCase {

    private func makePocketAndLigand() -> (
        proteinAtoms: [Atom],
        proteinBonds: [Bond],
        ligandAtoms: [Atom],
        ligandBonds: [Bond]
    ) {
        // Compact pocket with backbone anchors + mobile ASP/SER sidechains forming a binding site
        let proteinAtoms: [Atom] = [
            // ASP 10 (negatively charged sidechain near ligand N1)
            Atom(id: 0, element: .N, position: SIMD3<Float>(-1.2, 0.0, 0.0), name: "N", residueName: "ASP", residueSeq: 10, chainID: "A", charge: -0.416),
            Atom(id: 1, element: .C, position: SIMD3<Float>(0.0, 0.0, 0.0), name: "CA", residueName: "ASP", residueSeq: 10, chainID: "A", charge: 0.034),
            Atom(id: 2, element: .C, position: SIMD3<Float>(0.5, -1.4, 0.0), name: "C", residueName: "ASP", residueSeq: 10, chainID: "A", charge: 0.597),
            Atom(id: 3, element: .O, position: SIMD3<Float>(0.0, -2.5, 0.0), name: "O", residueName: "ASP", residueSeq: 10, chainID: "A", charge: -0.568),
            Atom(id: 4, element: .C, position: SIMD3<Float>(1.52, 0.0, 0.0), name: "CB", residueName: "ASP", residueSeq: 10, chainID: "A", charge: -0.05),
            Atom(id: 5, element: .C, position: SIMD3<Float>(2.28, 1.32, 0.0), name: "CG", residueName: "ASP", residueSeq: 10, chainID: "A", charge: 0.799),
            Atom(id: 6, element: .O, position: SIMD3<Float>(3.52, 1.35, 0.2), name: "OD1", residueName: "ASP", residueSeq: 10, chainID: "A", charge: -0.801),
            Atom(id: 7, element: .O, position: SIMD3<Float>(1.65, 2.40, -0.2), name: "OD2", residueName: "ASP", residueSeq: 10, chainID: "A", charge: -0.801),
            // LEU 20 hydrophobic wall on opposite side of ligand
            Atom(id: 8, element: .C, position: SIMD3<Float>(11.0, 4.0, 0.0), name: "CA", residueName: "LEU", residueSeq: 20, chainID: "A", charge: 0.034),
            Atom(id: 9, element: .C, position: SIMD3<Float>(9.8, 3.2, 0.4), name: "CB", residueName: "LEU", residueSeq: 20, chainID: "A", charge: -0.10),
            Atom(id: 10, element: .C, position: SIMD3<Float>(9.2, 1.8, 0.2), name: "CG", residueName: "LEU", residueSeq: 20, chainID: "A", charge: 0.0)
        ]
        let proteinBonds: [Bond] = [
            Bond(id: 0, atomIndex1: 0, atomIndex2: 1, order: .single),
            Bond(id: 1, atomIndex1: 1, atomIndex2: 2, order: .single),
            Bond(id: 2, atomIndex1: 2, atomIndex2: 3, order: .double),
            Bond(id: 3, atomIndex1: 1, atomIndex2: 4, order: .single),
            Bond(id: 4, atomIndex1: 4, atomIndex2: 5, order: .single),
            Bond(id: 5, atomIndex1: 5, atomIndex2: 6, order: .double),
            Bond(id: 6, atomIndex1: 5, atomIndex2: 7, order: .single),
            Bond(id: 7, atomIndex1: 8, atomIndex2: 9, order: .single),
            Bond(id: 8, atomIndex1: 9, atomIndex2: 10, order: .single)
        ]

        // Small cationic ligand positioned nicely in the pocket
        let ligandAtoms: [Atom] = [
            Atom(id: 0, element: .N, position: SIMD3<Float>(5.5, 1.8, 0.2), name: "N1", residueName: "LIG", charge: 0.65, formalCharge: 1),
            Atom(id: 1, element: .C, position: SIMD3<Float>(6.95, 1.9, 0.1), name: "C1", residueName: "LIG", charge: 0.20),
            Atom(id: 2, element: .C, position: SIMD3<Float>(7.5, 3.3, 0.3), name: "C2", residueName: "LIG", charge: 0.15),
            Atom(id: 3, element: .C, position: SIMD3<Float>(6.4, 4.3, 0.2), name: "C3", residueName: "LIG", charge: 0.0)
        ]
        let ligandBonds: [Bond] = [
            Bond(id: 0, atomIndex1: 0, atomIndex2: 1, order: .single),
            Bond(id: 1, atomIndex1: 1, atomIndex2: 2, order: .single),
            Bond(id: 2, atomIndex1: 2, atomIndex2: 3, order: .single)
        ]

        return (proteinAtoms, proteinBonds, ligandAtoms, ligandBonds)
    }

    func testOpenMMResolvesCPUPlatformWhenAvailable() throws {
        guard druse_openmm_available() else {
            throw XCTSkip("OpenMM not compiled in this build")
        }
        XCTAssertEqual(
            PoseStabilityAnalyzer.openMMPlatformName,
            "CPU",
            "OpenMM should load libOpenMMCPU.dylib instead of falling back to single-threaded Reference"
        )
    }

    func testMetalStabilityMDRunsWithGBSAAndFastImplicit() throws {
        guard PoseStabilityAnalyzer.isMetalAvailable else {
            throw XCTSkip("Metal device unavailable")
        }
        let data = makePocketAndLigand()
        let ligPos = data.ligandAtoms.map(\.position)

        for useGBSA in [true, false] {
            let result = PoseStabilityAnalyzer.runStabilityMD(
                proteinAtoms: data.proteinAtoms,
                proteinBonds: data.proteinBonds,
                ligandHeavyAtoms: data.ligandAtoms,
                ligandHeavyPositions: ligPos,
                ligandBonds: data.ligandBonds,
                poseLabel: "Pose 1",
                ligandName: "LIG",
                durationPs: 10.0,
                temperatureK: 300.0,
                numFrames: 10,
                useGBSA: useGBSA,
                backend: .metal
            )
            let report = try result.get()
            XCTAssertEqual(report.backendName, "Metal GPU")
            XCTAssertEqual(report.frames.count, 10)
            XCTAssertEqual(report.frameLigandPositions.count, 10)
            XCTAssertTrue(report.meanRMSD.isFinite && report.meanRMSD >= 0)
            XCTAssertTrue(report.frames.allSatisfy { $0.potentialEnergyKcal.isFinite && $0.rmsdAngstrom.isFinite })

            // Verify ligand covalent bond lengths stay physically intact throughout dynamics
            let lastPos = try XCTUnwrap(report.frameLigandPositions.last)
            for b in data.ligandBonds {
                let d0 = simd_distance(ligPos[b.atomIndex1], ligPos[b.atomIndex2])
                let dFinal = simd_distance(lastPos[b.atomIndex1], lastPos[b.atomIndex2])
                XCTAssertLessThan(abs(dFinal - d0), 0.35, "Ligand bond stretched excessively in Metal MD (useGBSA=\(useGBSA))")
            }
        }
    }

    func testMetalStabilityMDIsDeterministic() throws {
        guard PoseStabilityAnalyzer.isMetalAvailable else {
            throw XCTSkip("Metal device unavailable")
        }
        let data = makePocketAndLigand()
        let ligPos = data.ligandAtoms.map(\.position)

        let r1 = try PoseStabilityAnalyzer.runStabilityMD(
            proteinAtoms: data.proteinAtoms,
            proteinBonds: data.proteinBonds,
            ligandHeavyAtoms: data.ligandAtoms,
            ligandHeavyPositions: ligPos,
            ligandBonds: data.ligandBonds,
            poseLabel: "Pose 1",
            ligandName: "LIG",
            durationPs: 5.0,
            temperatureK: 300.0,
            numFrames: 8,
            useGBSA: true,
            backend: .metal
        ).get()

        let r2 = try PoseStabilityAnalyzer.runStabilityMD(
            proteinAtoms: data.proteinAtoms,
            proteinBonds: data.proteinBonds,
            ligandHeavyAtoms: data.ligandAtoms,
            ligandHeavyPositions: ligPos,
            ligandBonds: data.ligandBonds,
            poseLabel: "Pose 1",
            ligandName: "LIG",
            durationPs: 5.0,
            temperatureK: 300.0,
            numFrames: 8,
            useGBSA: true,
            backend: .metal
        ).get()

        XCTAssertEqual(r1.frames.count, r2.frames.count)
        for i in r1.frames.indices {
            XCTAssertEqual(r1.frames[i].rmsdAngstrom, r2.frames[i].rmsdAngstrom, accuracy: 1e-4)
        }
    }

    func testOpenMMStabilityMDUsesCPUPlatform() throws {
        guard druse_openmm_available() else {
            throw XCTSkip("OpenMM not compiled in this build")
        }
        let data = makePocketAndLigand()
        let ligPos = data.ligandAtoms.map(\.position)

        let report = try PoseStabilityAnalyzer.runStabilityMD(
            proteinAtoms: data.proteinAtoms,
            proteinBonds: data.proteinBonds,
            ligandHeavyAtoms: data.ligandAtoms,
            ligandHeavyPositions: ligPos,
            ligandBonds: data.ligandBonds,
            poseLabel: "Pose 1",
            ligandName: "LIG",
            durationPs: 5.0,
            temperatureK: 300.0,
            numFrames: 8,
            useGBSA: true,
            backend: .openMM
        ).get()

        XCTAssertEqual(report.backendName, "OpenMM CPU")
        XCTAssertEqual(report.frames.count, 8)
        XCTAssertTrue(report.frames.allSatisfy { $0.potentialEnergyKcal.isFinite && $0.rmsdAngstrom.isFinite })
    }
}
