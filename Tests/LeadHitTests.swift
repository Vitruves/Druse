// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import simd
import XCTest
@testable import Druse

/// Hit criteria of the Lead Opt step: gain over the reference in the scoring convention, the
/// minimum-gain and growth limits, and the "hits only" list. Pure state logic.
final class LeadHitTests: XCTestCase {

    // MARK: - Helpers

    private func result(energy: Float) -> DockingResult {
        DockingResult(id: 1, pose: DockPoseSwift(translation: .zero, rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), torsions: []),
                      energy: energy, stericEnergy: 0, hydrophobicEnergy: 0, hbondEnergy: 0,
                      torsionPenalty: 0, generation: 1, transformedAtomPositions: [])
    }

    /// A Vina state whose reference scored `reference` kcal/mol.
    private func state(reference: Float? = -8.0) -> LeadOptimizationState {
        var state = LeadOptimizationState()
        state.scoringMethod = .vina
        state.referenceResult = reference.map(result(energy:))
        return state
    }

    private func analog(_ name: String, score: Float?, status: LeadOptAnalog.Status = .docked,
                        deltaMW: Float = 0, deltaLogP: Float = 0) -> LeadOptAnalog {
        LeadOptAnalog(id: UUID(), name: name, smiles: "C", bestScore: score, deltaMW: deltaMW, deltaLogP: deltaLogP, status: status)
    }

    // MARK: - Gain

    func testGainFollowsTheScoringConvention() {
        XCTAssertEqual(ScoringMethod.vina.improvement(of: -9, over: -8), 1)
        XCTAssertEqual(ScoringMethod.vina.improvement(of: -7, over: -8), -1)
        XCTAssertEqual(ScoringMethod.drusML1.improvement(of: -7.5, over: -7.0), 0.5)
        XCTAssertTrue(ScoringMethod.vina.ranks(-9, before: -8))
        XCTAssertFalse(ScoringMethod.drusML1.ranks(-6.5, before: -7.0))
    }

    func testGainNeedsBothScores() {
        XCTAssertEqual(state().gain(of: analog("a", score: -9.5)), 1.5)
        XCTAssertNil(state().gain(of: analog("a", score: nil)))
        XCTAssertNil(state(reference: nil).gain(of: analog("a", score: -9.5)), "an undocked reference has nothing to beat")
    }

    // MARK: - Verdict

    func testVerdictAppliesTheMinimumGain() {
        var lead = state()
        lead.minGain = 0.5
        XCTAssertEqual(lead.verdict(of: analog("better", score: -8.7)), .hit)
        XCTAssertEqual(lead.verdict(of: analog("exact", score: -8.5)), .hit, "a gain equal to the minimum counts")
        XCTAssertEqual(lead.verdict(of: analog("slight", score: -8.2)), .belowGain)
        XCTAssertEqual(lead.verdict(of: analog("worse", score: -7.0)), .belowGain)
    }

    func testZeroMinimumGainStillNeedsAnImprovement() {
        var lead = state()
        lead.minGain = 0
        XCTAssertEqual(lead.verdict(of: analog("tie", score: -8.0)), .belowGain)
        XCTAssertEqual(lead.verdict(of: analog("tiny", score: -8.01)), .hit)
    }

    func testGrowthLimitsOnlyApplyWhenSwitchedOn() {
        var lead = state()
        let heavy = analog("heavy", score: -9.5, deltaMW: 80)
        let greasy = analog("greasy", score: -9.5, deltaLogP: 1.6)
        let lean = analog("lean", score: -9.5, deltaMW: 30, deltaLogP: 0.4)

        XCTAssertEqual(lead.verdict(of: heavy), .hit)
        lead.limitGrowth = true
        lead.maxDeltaMW = 50
        lead.maxDeltaLogP = 1.0
        XCTAssertEqual(lead.verdict(of: heavy), .overLimit)
        XCTAssertEqual(lead.verdict(of: greasy), .overLimit)
        XCTAssertEqual(lead.verdict(of: lean), .hit)
    }

    func testOnlyDockedAnalogsAreJudged() {
        let lead = state()
        XCTAssertNil(lead.verdict(of: analog("pending", score: -9.5, status: .generated)))
        XCTAssertNil(lead.verdict(of: analog("filtered", score: -9.5, status: .filtered)))
        XCTAssertNil(lead.verdict(of: analog("no pose", score: nil)))
        XCTAssertNil(state(reference: nil).verdict(of: analog("a", score: -9.5)))
    }

    // MARK: - Listing

    func testHitsOnlyKeepsTheHitsAndTheSelectedRow() {
        var lead = state()
        lead.analogs = [analog("a", score: -9.5), analog("b", score: -7.0), analog("c", score: -8.9), analog("d", score: nil, status: .generated)]
        XCTAssertEqual(lead.hitCount, 2)
        XCTAssertEqual(lead.listedAnalogs.map(\.index), [0, 1, 2, 3], "everything is listed until hits only is on")

        lead.hitsOnly = true
        XCTAssertEqual(lead.listedAnalogs.map(\.index), [0, 2])
        lead.selectedAnalogIndex = 1
        XCTAssertEqual(lead.listedAnalogs.map(\.index), [0, 1, 2], "the selected analog never vanishes")
    }

    func testHitsOnlyWaitsUntilThereIsSomethingToJudge() {
        var lead = state()
        lead.hitsOnly = true
        lead.analogs = [analog("a", score: nil, status: .generated), analog("b", score: nil, status: .generated)]
        XCTAssertEqual(lead.listedAnalogs.count, 2, "nothing docked yet: the Hits card is hidden, so the list must not be")

        lead.analogs.append(analog("c", score: -9.5))
        XCTAssertEqual(lead.listedAnalogs.map(\.index), [2])

        var undocked = state(reference: nil)
        undocked.hitsOnly = true
        undocked.analogs = [analog("d", score: -9.5)]
        XCTAssertEqual(undocked.listedAnalogs.count, 1, "an unscored reference has nothing to beat, so no analog is hidden")
    }

    func testResetParametersRestoresEditsAndHitCriteria() {
        var lead = state()
        lead.editFamilies = [.scan]
        lead.allowedGroupIDs = ["F"]
        lead.deniedGroupIDs = ["NO2"]
        lead.minGain = 2
        lead.limitGrowth = true
        lead.hitsOnly = true
        lead.resetParameters()
        XCTAssertEqual(lead.editFamilies, Set(AnalogEditFamily.allCases))
        XCTAssertEqual(lead.allowedGroupIDs, FunctionalGroupCatalog.defaultAllowIDs)
        XCTAssertTrue(lead.deniedGroupIDs.isEmpty)
        XCTAssertEqual(lead.minGain, 0.5)
        XCTAssertFalse(lead.limitGrowth)
        XCTAssertFalse(lead.hitsOnly)
        XCTAssertNotNil(lead.referenceResult, "the reference survives a reset")
    }
}
