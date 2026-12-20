// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import simd
import Foundation
import QuartzCore

final class Camera {
    // Arcball state. Setting any of it directly (a drag, a scroll, a script) ends a flight in
    // progress, so manual control always wins over an eased move.
    var orientation: Quat = .identity { didSet { endFlightUnlessStepping() } }
    var target: SIMD3<Float> = .zero { didSet { endFlightUnlessStepping() } }
    var distance: Float = 15.0 { didSet { endFlightUnlessStepping() } }

    // Projection
    var fovY: Float = Float.pi / 4.0   // 45 degrees
    var aspectRatio: Float = 1.5
    var nearPlane: Float = 0.1
    var farPlane: Float = 500.0
    /// Radius of the last sphere passed to `fitToSphere`; extends the far plane so
    /// large assemblies (radius > ~120 Å) and zoomed-out views are not depth-clipped.
    private var fitRadius: Float = 0

    // Interaction state
    private var dragStartOrientation: Quat = .identity
    private var dragStartTarget: SIMD3<Float> = .zero
    private var dragStartPoint: SIMD2<Float> = .zero
    private var isDragging = false
    private var isPanning = false

    // Flights: eased moves of the whole placement, timed on the wall clock so they last the
    // same on a 60 Hz and a 120 Hz display.
    private struct Placement {
        var orientation: Quat
        var target: SIMD3<Float>
        var distance: Float
    }
    private struct Flight {
        let from: Placement
        let to: Placement
        /// Radius of the sphere being framed, adopted as `fitRadius` on arrival.
        let fitRadius: Float?
        let start: CFTimeInterval
    }
    private static let flightDuration: CFTimeInterval = 0.4
    private var flight: Flight?
    private var isStepping = false
    var isAnimating: Bool { flight != nil }

    // MARK: - Computed Matrices

    var eyePosition: SIMD3<Float> {
        let forward = orientation.rotate(SIMD3<Float>(0, 0, 1))
        return target + forward * distance
    }

    var viewMatrix: float4x4 {
        let eye = eyePosition
        let up = orientation.rotate(SIMD3<Float>(0, 1, 0))
        return Mat4.lookAt(eye: eye, center: target, up: up)
    }

    /// Right-handed perspective projection with Metal's [0, 1] clip-space depth range
    /// (see `Mat4.perspective`); the far plane grows so the whole fitted scene stays in front of it.
    var projectionMatrix: float4x4 {
        Mat4.perspective(fovY: fovY, aspect: aspectRatio, near: nearPlane,
                         far: max(farPlane, distance + 2.0 * fitRadius))
    }

    var rightVector: SIMD3<Float> {
        orientation.rotate(SIMD3<Float>(1, 0, 0))
    }

    var upVector: SIMD3<Float> {
        orientation.rotate(SIMD3<Float>(0, 1, 0))
    }

    // MARK: - Rotation (Arcball)

    /// Whether the current drag is a Z-roll (Ctrl+drag) vs normal XY orbit.
    private var isZRoll = false

    func beginRotation(at screenPoint: SIMD2<Float>, zRoll: Bool = false) {
        flight = nil  // grabbing the view stops it where it is
        isDragging = true
        isZRoll = zRoll
        dragStartOrientation = orientation
        dragStartPoint = screenPoint
    }

    func updateRotation(to screenPoint: SIMD2<Float>, viewportSize: SIMD2<Float>) {
        guard isDragging else { return }

        if isZRoll {
            // Ctrl+drag: rotate around the view axis (Z-roll / spin).
            // Angle is determined by the angular change of the cursor position
            // relative to the viewport center.
            let center = viewportSize * 0.5
            let startVec = dragStartPoint - center
            let currVec = screenPoint - center

            let startAngle = atan2(startVec.y, startVec.x)
            let currAngle = atan2(currVec.y, currVec.x)
            let rollAngle = currAngle - startAngle

            let viewForward = dragStartOrientation.rotate(SIMD3<Float>(0, 0, 1))
            let rotRoll = Quat.fromAxisAngle(viewForward, angle: rollAngle)
            orientation = (rotRoll * dragStartOrientation).normalized
        } else {
            // Normal drag: turntable-style orbit
            let delta = screenPoint - dragStartPoint
            let sensitivity: Float = 5.0 / max(viewportSize.x, viewportSize.y)

            let angleX = delta.x * sensitivity
            let angleY = delta.y * sensitivity

            // - Horizontal drag: orbit around global Y (keeps "up" consistent)
            // - Vertical drag: orbit around camera's local right axis (prevents gimbal lock)
            let rotYaw = Quat.fromAxisAngle(SIMD3<Float>(0, 1, 0), angle: -angleX)
            let cameraRight = dragStartOrientation.rotate(SIMD3<Float>(1, 0, 0))
            let rotPitch = Quat.fromAxisAngle(cameraRight, angle: -angleY)

            orientation = (rotYaw * rotPitch * dragStartOrientation).normalized
        }
    }

    func endRotation() {
        isDragging = false
        isZRoll = false
    }

    // MARK: - Pan

    func beginPan(at screenPoint: SIMD2<Float>) {
        flight = nil
        isPanning = true
        dragStartTarget = target
        dragStartPoint = screenPoint
    }

    func updatePan(to screenPoint: SIMD2<Float>, viewportSize: SIMD2<Float>) {
        guard isPanning else { return }
        let delta = screenPoint - dragStartPoint
        let sensitivity = distance * tanf(fovY * 0.5) * 2.0 / viewportSize.y

        let right = rightVector
        let up = upVector
        let offset = right * (-delta.x * sensitivity) + up * (delta.y * sensitivity)
        target = dragStartTarget + offset
    }

    func endPan() {
        isPanning = false
    }

    // MARK: - Zoom

    func zoom(by delta: Float) {
        // Exponential zoom stays strictly positive and symmetric even on large trackpad deltas.
        let clamped = max(-8.0, min(8.0, delta))
        distance = max(0.5, distance * expf(-clamped * 0.1))
    }

    func pinchZoom(magnification: Float) {
        distance = max(0.5, distance / max(magnification, 0.1))
    }

    // MARK: - Focus

    /// Frames a sphere, facing it from the default orientation unless `keepingOrientation`.
    /// Returns the distance it is framed from, which an animated fit only reaches on landing.
    @discardableResult
    func fitToSphere(center: SIMD3<Float>, radius: Float, keepingOrientation: Bool = false, animated: Bool = false) -> Float {
        let end = Placement(orientation: keepingOrientation ? destination.orientation : .identity,
                            target: center,
                            distance: max(radius / sinf(fovY * 0.5) * 1.2, 2.0))
        move(to: end, fitRadius: radius, animated: animated)
        return end.distance
    }

    /// Re-centres on a point without turning or zooming.
    func focusOnPoint(_ point: SIMD3<Float>, animated: Bool) {
        var end = destination
        end.target = point
        move(to: end, fitRadius: nil, animated: animated)
    }

    /// Jumps to the end of a flight in progress, for callers that read or change the placement
    /// (scripted rotations and zooms, snapshots) and need it to be final.
    func settle() {
        update(at: .infinity)
    }

    // MARK: - Flights

    /// Where the camera is heading: the end of the flight in progress, else where it is. A new
    /// move starts from here, so a focus requested mid-flight keeps that flight's turn and zoom.
    private var destination: Placement {
        flight?.to ?? Placement(orientation: orientation, target: target, distance: distance)
    }

    private func move(to end: Placement, fitRadius newFitRadius: Float?, animated: Bool) {
        guard animated else {
            apply(end)
            flight = nil
            if let newFitRadius { fitRadius = newFitRadius }
            return
        }
        // Keep the far plane behind both scenes until the flight lands.
        if let newFitRadius { fitRadius = max(fitRadius, newFitRadius) }
        flight = Flight(from: Placement(orientation: orientation, target: target, distance: distance),
                        to: end, fitRadius: newFitRadius, start: CACurrentMediaTime())
    }

    /// Advances a flight in progress to `now`.
    func update(at now: CFTimeInterval) {
        guard let flight else { return }
        let t = Float(min(max((now - flight.start) / Self.flightDuration, 0), 1))
        let eased = t * t * (3 - 2 * t)
        apply(Placement(
            orientation: Quat.slerp(flight.from.orientation, flight.to.orientation, eased),
            target: simd_mix(flight.from.target, flight.to.target, SIMD3(repeating: eased)),
            // Geometric, so the zoom advances evenly on screen.
            distance: flight.from.distance * powf(flight.to.distance / flight.from.distance, eased)))
        if t >= 1 {
            self.flight = nil
            if let landed = flight.fitRadius { fitRadius = landed }
        }
    }

    private func apply(_ placement: Placement) {
        isStepping = true
        orientation = placement.orientation
        target = placement.target
        distance = placement.distance
        isStepping = false
    }

    private func endFlightUnlessStepping() {
        if !isStepping { flight = nil }
    }

    // MARK: - Ray Casting (for picking)

    func screenToWorldRay(screenPoint: SIMD2<Float>, viewportSize: SIMD2<Float>) -> (origin: SIMD3<Float>, direction: SIMD3<Float>) {
        // Convert screen coordinates to NDC x/y [-1, 1]
        let ndc = SIMD2<Float>(
            (2.0 * screenPoint.x / viewportSize.x) - 1.0,
            1.0 - (2.0 * screenPoint.y / viewportSize.y) // flip Y
        )

        // Unproject near and far points
        let invProj = projectionMatrix.inverse
        let invView = viewMatrix.inverse

        // Metal clip-space depth: 0 at the near plane, 1 at the far plane
        let nearNDC = SIMD4<Float>(ndc.x, ndc.y,  0.0, 1.0)
        let farNDC  = SIMD4<Float>(ndc.x, ndc.y,  1.0, 1.0)

        var nearView = invProj * nearNDC
        nearView /= nearView.w
        var farView = invProj * farNDC
        farView /= farView.w

        let nearWorld = invView * nearView
        let farWorld  = invView * farView

        let origin = SIMD3<Float>(nearWorld.x, nearWorld.y, nearWorld.z)
        let far3   = SIMD3<Float>(farWorld.x, farWorld.y, farWorld.z)
        let direction = simd_normalize(far3 - origin)

        return (origin, direction)
    }
}
