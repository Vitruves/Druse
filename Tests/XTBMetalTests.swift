// SPDX-License-Identifier: Apache-2.0
import XCTest
import Metal
@testable import Druse

final class XTBMetalTests: XCTestCase {
    @MainActor private func accelerator() throws -> XTBMetalAccelerator {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        return try XCTUnwrap(XTBMetalAccelerator.shared)
    }

    private let elements: [Int32] = [6, 8, 7, 16, 1, 1]
    private let coordinates = [0.0, 0, 0, 3.125, 0.125, 0, -0.5, 3.25, 0,
                               1, 0.25, 4.25, -2.25, -1.375, 0, -0.5, -2, 1]

    @MainActor func testD4AndCNIncludeTheCoordinationDerivative() throws {
        let gpu = try accelerator()
        let n = elements.count
        let z = elements
        let positions = coordinates
        func evaluate(_ xyz: [Double], gradient: UnsafeMutablePointer<Double>?) -> Double {
            var cn = [Double](repeating: .nan, count: n)
            gpu.computeCN(positions: xyz, Z: z, natom: n, cnOut: &cn)
            for i in 0..<n {
                var ref = 0.0
                for j in 0..<n where i != j {
                    let r2 = (0..<3).reduce(0.0) { sum, d in
                        let v = xyz[3*i+d] - xyz[3*j+d]
                        return sum + v*v
                    }
                    let radii = druse_xtb_pair_parameters(z[i]).covRadius + druse_xtb_pair_parameters(z[j]).covRadius
                    ref += 1 / (1 + exp(-16 * (4/3.0 * Double(radii) / sqrt(r2) - 1)))
                }
                XCTAssertEqual(cn[i], ref, accuracy: 3e-6)
            }
            return gpu.computeD4Dispersion(positions: xyz, Z: z, natom: n, cn: cn, gradient: gradient)
        }
        var gradient = [Double](repeating: 0.125, count: positions.count)
        let energy = evaluate(positions, gradient: &gradient)
        let angstroms = positions.map { Float($0 * 0.529177210903) }
        let reference = druse_xtb_compute_d4_dispersion(angstroms, z, Int32(n))
        XCTAssertEqual(energy, Double(reference), accuracy: 2e-8)
        XCTAssertEqual(evaluate(positions, gradient: nil), energy, accuracy: 1e-8)
        let h = 0.002
        for k in positions.indices {
            var plus = positions, minus = positions
            plus[k] += h
            minus[k] -= h
            let fd = (evaluate(plus, gradient: nil) - evaluate(minus, gradient: nil)) / (2*h)
            XCTAssertEqual(gradient[k] - 0.125, fd, accuracy: 3e-6, "component \(k)")
        }
    }

    @MainActor func testSolvationSingleIonAndOverlappingSpheres() throws {
        let gpu = try accelerator()
        let r = Double(druse_xtb_pair_parameters(8).vdwRadius)
        let probe: Float = 2.5
        let offset: Float = 0.125
        let gamma: Float = 2e-6
        var derivative = [Double](repeating: 1, count: 3)
        let ion = gpu.computeSolvation(positions: [0,0,0], Z: [8], natom: 1, charges: [-1],
                                       probeRadBohr: probe, offsetBohr: offset, bornScale: 0.8,
                                       keps: 1, gamma: gamma, gradient: &derivative)
        let area = 4 * Double.pi * pow(r + Double(probe), 2)
        XCTAssertEqual(ion, -0.5/(r-Double(offset)) + Double(gamma)*area, accuracy: 1e-7)
        XCTAssertEqual(derivative, [1,1,1])

        // Use a non-default scale to exercise the fully contained and
        // partially overlapping descreening regions as well as separated atoms.
        for separation in [0.75, 4.25, 11.0, 15.0] {
            func energy(_ x: Double, _ gradient: UnsafeMutablePointer<Double>?) -> Double {
                gpu.computeSolvation(positions: [0,0,0, x,0,0], Z: [1,19], natom: 2,
                                     charges: [-0.5,0.75], probeRadBohr: probe, offsetBohr: offset,
                                     bornScale: 0.9, keps: 0.9, gamma: gamma, gradient: gradient)
            }
            var g = [Double](repeating: 0, count: 6)
            XCTAssertTrue(energy(separation, &g).isFinite)
            let h = 0.01
            let fd = (energy(separation+h, nil) - energy(separation-h, nil)) / (2*h)
            XCTAssertEqual(g[3], fd, accuracy: 3e-6, "separation \(separation)")
            XCTAssertEqual(g[0], -g[3], accuracy: 1e-7)
        }
    }

    @MainActor func testRepulsionIsTranslationInvariantAcrossPartialThreadgroups() throws {
        let gpu = try accelerator()
        for n in [2, 63, 64, 65, 129, 321] {
            let z = (0..<n).map { elements[$0 % elements.count] }
            var xyz: [Double] = []
            for i in 0..<n {
                xyz += [Double(i%8)*3.125, Double((i/8)%8)*3.25, Double(i/64)*3.375]
            }
            var g = [Double](repeating: 0, count: xyz.count)
            let e = gpu.computeRepulsion(positions: xyz, Z: z, natom: n, gradient: &g)
            let shifted = xyz.map { $0 + 1_000_000_000 }
            var g2 = [Double](repeating: 0, count: xyz.count)
            let e2 = gpu.computeRepulsion(positions: shifted, Z: z, natom: n, gradient: &g2)
            XCTAssertTrue(e.isFinite && e > 0)
            XCTAssertEqual(e, e2)
            XCTAssertEqual(g, g2)
            for d in 0..<3 {
                let net = stride(from: d, to: g.count, by: 3).reduce(0.0) { $0 + g[$1] }
                XCTAssertEqual(net, 0, accuracy: 2e-6)
            }
        }
    }

    @MainActor func testConcurrentSubmissionsKeepScratchBuffersIsolated() async throws {
        let gpu = try accelerator()
        let xyz = coordinates
        let z = elements
        let expected = gpu.computeRepulsion(positions: xyz, Z: z, natom: z.count, gradient: nil)
        await withTaskGroup(of: Double.self) { group in
            for i in 0..<48 {
                group.addTask {
                    if i.isMultiple(of: 2) {
                        var cn = [Double](repeating: 0, count: z.count)
                        gpu.computeCN(positions: xyz, Z: z, natom: z.count, cnOut: &cn)
                        if !cn.allSatisfy({ $0.isFinite && $0 > 0 }) { return .nan }
                    }
                    return gpu.computeRepulsion(positions: xyz, Z: z, natom: z.count, gradient: nil)
                }
            }
            for await energy in group { XCTAssertEqual(energy, expected) }
        }
    }

    @MainActor func testInvalidInputCannotPartiallyAccumulateAGradient() throws {
        let gpu = try accelerator()
        let sentinel = [Double](repeating: 42, count: 6)
        var g = sentinel
        for invalid in [Int32(-1), 0, 119] {
            let z: [Int32] = [6,invalid]
            let xyz: [Double] = [0,0,0, 3,0,0]
            XCTAssertTrue(gpu.computeRepulsion(positions: xyz, Z: z, natom: 2, gradient: &g).isNaN)
            XCTAssertEqual(g, sentinel)
            XCTAssertTrue(druse_xtb_compute_d4_dispersion(xyz.map(Float.init), z, 2).isNaN)
        }
        let invalid: [Double] = [0,0,0, 0,0,.infinity]
        XCTAssertTrue(gpu.computeRepulsion(positions: invalid, Z: [6,6], natom: 2, gradient: &g).isNaN)
        XCTAssertEqual(g, sentinel)
        let failure = try XCTUnwrap(druse_xtb_compute_gradient(invalid.map(Float.init), [6,6], 2, 0, 50,
                                                               druse_xtb_solvent_water()))
        defer { druse_xtb_free_gradient_result(failure) }
        XCTAssertFalse(failure.pointee.success)
    }
}

final class XTBSolverTests: XCTestCase {
    func testFractionalShellOccupationsPreserveChargeAcrossAPIs() throws {
        for center: Int32 in [7,15] {
            let z: [Int32] = [center,1,1,1]
            let xyz: [Float] = center == 7
                ? [0,0,0.115, 0,0.94,-0.25, 0.812,-0.47,-0.25, -0.812,-0.47,-0.25]
                : [0,0,0.225, 0,1.2,-0.55, 1.04,-0.6,-0.55, -1.04,-0.6,-0.55]
            let charges = try XCTUnwrap(druse_xtb_compute_charges(xyz, z, 4, 0, 50))
            defer { druse_xtb_free_result(charges) }
            let gradient = try XCTUnwrap(druse_xtb_compute_gradient(xyz, z, 4, 0, 50, druse_xtb_solvent_none()))
            defer { druse_xtb_free_gradient_result(gradient) }
            XCTAssertTrue(charges.pointee.success && charges.pointee.converged)
            XCTAssertTrue(gradient.pointee.success && gradient.pointee.converged)
            XCTAssertEqual(charges.pointee.scfIterations, gradient.pointee.scfIterations)
            XCTAssertEqual(charges.pointee.totalEnergy, gradient.pointee.totalEnergy, accuracy: 1e-6)
            let q = try XCTUnwrap(charges.pointee.charges)
            let qg = try XCTUnwrap(gradient.pointee.charges)
            XCTAssertEqual((0..<4).map { q[$0] }, (0..<4).map { qg[$0] })
            XCTAssertEqual((0..<4).reduce(Float(0)) { $0 + q[$1] }, 0, accuracy: 1e-6)
        }
    }

    func testFrozenAtomAndRestraintAreRespectedAtStepLimitAndConvergence() throws {
        let start: [Float] = [1,2,3, 2.05,2,3]
        let z: [Int32] = [1,1]
        let gas = druse_xtb_solvent_none()
        let initial = try XCTUnwrap(druse_xtb_compute_energy(start, z, 2, 0, 50, gas))
        defer { druse_xtb_free_energy_result(initial) }
        XCTAssertTrue(initial.pointee.converged)
        let spring: Float = 0.025
        for steps: Int32 in [1, 25] {
            let result = try XCTUnwrap(druse_xtb_optimize_geometry(
                start, z, 2, 0, gas, DRUSE_XTB_OPT_TIGHT, steps, [true,false], start, spring
            ))
            defer { druse_xtb_free_opt_result(result) }
            XCTAssertTrue(result.pointee.success)
            XCTAssertEqual(result.pointee.converged, steps == 25)
            XCTAssertLessThanOrEqual(result.pointee.optimizationSteps, steps)
            XCTAssertLessThan(result.pointee.totalEnergy, initial.pointee.totalEnergy)
            let p = try XCTUnwrap(result.pointee.optimizedPositions)
            XCTAssertEqual(Array(UnsafeBufferPointer(start: p, count: 3)), Array(start.prefix(3)))
            let check = try XCTUnwrap(druse_xtb_compute_gradient(p, z, 2, 0, 50, gas))
            defer { druse_xtb_free_gradient_result(check) }
            XCTAssertTrue(check.pointee.converged)
            let g = try XCTUnwrap(check.pointee.gradient)
            var objective = check.pointee.totalEnergy
            var normSquared: Float = 0
            for k in 3..<6 {
                let dr = p[k] - start[k]
                objective += 0.5 * spring * dr * dr
                let component = g[k] + spring * dr * 0.5291772
                normSquared += component * component
            }
            XCTAssertEqual(result.pointee.totalEnergy, objective, accuracy: 1e-6)
            XCTAssertEqual(result.pointee.finalGradientNorm, sqrt(normSquared), accuracy: 1e-6)
        }
    }

    func testIterationLimitAndInvalidInputsAreReported() throws {
        let xyz: [Float] = [0,0,0, 0.74,0,0]
        let z: [Int32] = [1,1]
        let gas = druse_xtb_solvent_none()
        let limited = try XCTUnwrap(druse_xtb_compute_charges(xyz, z, 2, 0, 1))
        defer { druse_xtb_free_result(limited) }
        XCTAssertTrue(limited.pointee.success)
        XCTAssertFalse(limited.pointee.converged)
        XCTAssertEqual(limited.pointee.scfIterations, 1)
        let invalid = try XCTUnwrap(druse_xtb_compute_gradient(xyz, z, 2, 0, 0, gas))
        defer { druse_xtb_free_gradient_result(invalid) }
        XCTAssertFalse(invalid.pointee.success)
        let frozen = try XCTUnwrap(druse_xtb_optimize_geometry(
            xyz, z, 2, 0, gas, DRUSE_XTB_OPT_NORMAL, 5, [true,true], nil, 0
        ))
        defer { druse_xtb_free_opt_result(frozen) }
        XCTAssertFalse(frozen.pointee.success)
        XCTAssertNil(frozen.pointee.optimizedPositions)
        var solvent = druse_xtb_solvent_water()
        solvent.dielectricConstant = 0
        let bad = try XCTUnwrap(druse_xtb_compute_energy(xyz, z, 2, 0, 50, solvent))
        defer { druse_xtb_free_energy_result(bad) }
        XCTAssertFalse(bad.pointee.success)
    }
}
