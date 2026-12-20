// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

/// Where every part of the avatar sits at one instant. Lengths are in model units (the logo's
/// 1024-point canvas divided by 100); angles are in radians.
struct AssistantAvatarPose {
    /// One of the seven crystals lining the pocket.
    struct Shard {
        /// Outward offset from its place in the logo.
        var slide: Float = 0
        /// Offset out of the ring's plane, towards the viewer.
        var rise: Float = 0
        /// How far the tip is raised towards the viewer; at π/2 it points straight out of the screen.
        var lean: Float = AssistantAvatarPose.restLean
        /// Roll about the crystal's long axis.
        var twist: Float = 0
        /// Clockwise offset around the ring.
        var swing: Float = 0
        var scale: Float = 1
    }

    static let restLean: Float = 0.18
    /// Slot of each crystal, clockwise from 12 o'clock, starting just past the pocket mouth.
    static let slotAngles: [Float] = [90, 135, 180, 225, 270, 315, 0].map { $0 * .pi / 180 }
    /// The empty slot the ligand enters through.
    static let mouthAngle: Float = .pi / 4
    /// From a crystal's tip to its widest point, which is where it is held.
    static let crystalTipLength: Float = 1.33
    /// Distance from the core to each crystal's widest point in the logo, in `slotAngles` order.
    static let restRadii: [Float] = [1.76, 1.64, 1.50, 1.70, 1.58, 1.72, 1.60].map { $0 + crystalTipLength }

    /// Unit vector on screen (x right, y up) for a clockwise angle from 12 o'clock.
    static func direction(_ angle: Float) -> SIMD2<Float> { [sin(angle), cos(angle)] }

    var shards = [Shard](repeating: Shard(), count: slotAngles.count)
    /// Clockwise turn of the whole ring of crystals.
    var crownSpin: Float = 0
    /// Turn of the whole model: x nods forward, y turns to the viewer's right, z rolls anticlockwise.
    var tilt = SIMD3<Float>()
    var offset = SIMD3<Float>()
    var scale: Float = 1
    var coreOffset = SIMD3<Float>()
    /// Clockwise turn of the hexagonal core; the eye does not turn with it.
    var coreSpin: Float = 0
    var coreScale: Float = 1
    /// Brightness of the core and of the light it throws on the crystals.
    var glow: Float = 0.6
    /// Offset of the eye ring on the core's face.
    var gaze = SIMD2<Float>()
    /// 1 is a round eye, 0 a closed one.
    var eyeOpen: Float = 1
    var eyeSize: Float = 1
    /// Anticlockwise slant of a narrowed eye.
    var eyeTilt: Float = 0

    /// Moves `fraction` of the way to `target`. Turns take the short way round, so leaving a long
    /// spin never unwinds it.
    mutating func approach(_ target: AssistantAvatarPose, fraction: Float) {
        func mix(_ value: inout Float, _ goal: Float) {
            value += (goal - value) * fraction
        }
        func turn(_ value: inout Float, _ goal: Float) {
            value = wrappedAngle(value + wrappedAngle(goal - value) * fraction)
        }
        for i in shards.indices {
            mix(&shards[i].slide, target.shards[i].slide)
            mix(&shards[i].rise, target.shards[i].rise)
            mix(&shards[i].lean, target.shards[i].lean)
            turn(&shards[i].twist, target.shards[i].twist)
            turn(&shards[i].swing, target.shards[i].swing)
            mix(&shards[i].scale, target.shards[i].scale)
        }
        turn(&crownSpin, target.crownSpin)
        turn(&tilt.x, target.tilt.x)
        turn(&tilt.y, target.tilt.y)
        turn(&tilt.z, target.tilt.z)
        offset += (target.offset - offset) * fraction
        mix(&scale, target.scale)
        coreOffset += (target.coreOffset - coreOffset) * fraction
        turn(&coreSpin, target.coreSpin)
        mix(&coreScale, target.coreScale)
        mix(&glow, target.glow)
        gaze += (target.gaze - gaze) * fraction
        mix(&eyeOpen, target.eyeOpen)
        mix(&eyeSize, target.eyeSize)
        mix(&eyeTilt, target.eyeTilt)
    }

    /// Puts crystal `index` on a circle of `radius` round the core. The circle is tipped out of the
    /// ring's plane by `inclination` about the in-plane axis at clockwise angle `node`, and `along`
    /// is the crystal's angle on it from that axis. The tip keeps pointing at the core.
    mutating func orbit(_ index: Int, radius: Float, inclination: Float, node: Float, along: Float) {
        let inPlane = radius * SIMD2(cos(along), sin(along) * cos(inclination))
        let rise = radius * sin(along) * sin(inclination)
        shards[index].swing = node + atan2(inPlane.y, inPlane.x) - Self.slotAngles[index]
        shards[index].slide = simd_length(inPlane) - Self.restRadii[index]
        shards[index].rise = rise
        shards[index].lean = -atan2(rise, simd_length(inPlane))
    }
}

// MARK: - Choreography

extension AssistantExpression {
    /// The pose `time` seconds after the expression started.
    func pose(at time: TimeInterval) -> AssistantAvatarPose {
        typealias Pose = AssistantAvatarPose
        var p = Pose()
        let t = max(time, 0)
        let mouth = Pose.direction(Pose.mouthAngle)

        switch self {
        case .asleep:
            // The geode is shut: crystals folded over a dim core, breathing slowly.
            let breath = wave(t, period: 4.6)
            for i in p.shards.indices {
                p.shards[i] = Pose.Shard(slide: -1.05, lean: 1.12 + 0.04 * breath, scale: 0.9)
            }
            p.tilt = [0.22, 0, 0.14]
            p.offset.y = -0.2
            p.scale = 0.92 + 0.02 * breath
            p.coreScale = 0.9
            p.glow = 0.14 + 0.06 * breath
            p.eyeOpen = 0.06

        case .idle:
            let breath = wave(t, period: 4.2)
            for i in p.shards.indices {
                p.shards[i].lean += 0.05 * wave(t, period: 4.2, phase: Double(i) / 7)
            }
            p.tilt = [0.07 * wave(t, period: 7, phase: 0.2), 0.26 * wave(t, period: 9), 0]
            p.offset.y = 0.09 * wave(t, period: 5.3)
            p.scale = 1 + 0.015 * breath
            p.glow = 0.58 + 0.07 * breath
            p.eyeOpen = 1 - 0.94 * bump(loop(t, 4.4), start: 4.05, length: 0.32)

        case .lookingAround:
            // One glance to the right, one to the left, then home.
            let sweep = wave(t, period: 3)
            for i in p.shards.indices {
                p.shards[i].lean += 0.22 * max(0, sweep * Pose.direction(Pose.slotAngles[i]).x)
            }
            p.tilt = [0.05, 0.42 * sweep, 0.06 * sweep]
            p.offset.y = 0.05
            p.gaze = [0.17 * sweep, 0.03]
            p.eyeSize = 1.12
            p.glow = 0.65

        case .stretching:
            // A wave runs once round the ring: each crystal reaches out towards the viewer in turn.
            for i in p.shards.indices {
                let reach = bump(t, start: 0.25 * Double(i), length: 1.5)
                p.shards[i].slide = 0.55 * reach
                p.shards[i].rise = 0.7 * reach
                p.shards[i].lean -= 0.3 * reach
                p.shards[i].scale = 1 + 0.12 * reach
            }
            let whole = bump(t, start: 0, length: 3.2)
            p.tilt = [-0.12 * whole, 0, 0.1 * wave(t, period: 3.2)]
            p.scale = 1 + 0.05 * whole
            p.glow = 0.6 + 0.15 * whole
            p.eyeOpen = 1 - 0.75 * whole

        case .dozing:
            let breath = wave(t, period: 5.5)
            for i in p.shards.indices {
                p.shards[i].slide = -0.45
                p.shards[i].lean = 0.62 + 0.05 * breath
            }
            p.tilt = [0.26 + 0.08 * breath, 0.1, 0.12]
            p.offset.y = -0.12
            p.scale = 0.96 + 0.015 * breath
            p.glow = 0.32 + 0.06 * breath
            p.gaze = [0, -0.05]
            p.eyeOpen = 0.28 + 0.1 * wave(t, period: 11)
            p.eyeSize = 0.95

        case .waking:
            // The shut geode opens crystal by crystal while the crown turns like a spinner.
            for i in p.shards.indices {
                let open = 0.5 + 0.5 * wave(t, period: 2.1, phase: -Double(i) / 7)
                p.shards[i].slide = -0.85 + 0.75 * open
                p.shards[i].lean = 1 - 0.75 * open
            }
            p.crownSpin = spin(t, rate: 0.9)
            p.scale = 0.96
            p.glow = 0.38 + 0.16 * wave(t, period: 1.05)
            p.eyeOpen = 0.45 + 0.3 * wave(t, period: 1.4)
            p.eyeSize = 0.9

        case .greeting:
            // A settling bounce while the crystal beside the mouth waves hello.
            let settle = Float(exp(-1.6 * t))
            let waving = bump(t, start: 0.15, length: 2)
            p.shards[0].slide = 0.4 * waving
            p.shards[0].lean -= 0.35 * waving
            p.shards[0].swing = 0.3 * waving * wave(t, period: 0.42)
            p.tilt.z = 0.14
            p.offset.y = 0.45 * abs(wave(t, period: 0.9)) * settle
            p.scale = 1 + 0.1 * settle
            p.glow = 0.9
            p.gaze = [0.05, 0.03]
            p.eyeSize = 1.2

        case .listening:
            // The crystals draw back into a distant, slowly turning halo and leave the stage to the
            // gem, which comes forward with its eye on the text field below.
            let away = ramp(t, start: 0, length: 0.8)
            for i in p.shards.indices {
                p.shards[i].slide = 2.2 * away
                p.shards[i].rise = -10 * away
                p.shards[i].scale = 1 - 0.35 * away
            }
            p.crownSpin = spin(t, rate: 0.3)
            p.tilt.x = 0.12 + 0.04 * wave(t, period: 1.5)
            p.coreOffset.z = 2.4 * away
            p.coreScale = 1 + 0.1 * away
            p.glow = 0.75
            p.gaze = [0, -0.13]
            p.eyeSize = 1.22

        case .thinking:
            // The crystals leave the ring and circle the core on two tilted orbits turning opposite
            // ways, passing in front of the gem and behind it.
            let enter = ramp(t, start: 0, length: 0.7)
            for i in p.shards.indices {
                let inner = i.isMultiple(of: 2)
                let node: Float = inner ? 0.6 : 2.2
                p.orbit(
                    i,
                    radius: Pose.restRadii[i] + ((inner ? 2.45 : 3.45) - Pose.restRadii[i]) * enter,
                    inclination: (inner ? 1 : -0.9) * enter,
                    node: node,
                    along: Pose.slotAngles[i] - node + spin(t, rate: inner ? 1.9 : -1.4)
                )
                p.shards[i].scale = 1 - 0.38 * enter
            }
            p.tilt = [-0.08, 0.16, 0.1]
            p.coreScale = 1 + 0.05 * wave(t, period: 1.24)
            p.glow = 0.62 + 0.18 * wave(t, period: 1.24)
            p.gaze = [-0.1, 0.13]
            p.eyeOpen = 0.82
            p.eyeSize = 0.92

        case .concentrating:
            // Thinking folded up: the crystals close over the gem and turn slowly while it pulses inside.
            let pulse = wave(t, period: 1.3)
            for i in p.shards.indices {
                p.shards[i] = Pose.Shard(slide: -1, lean: 1.05 + 0.05 * pulse, scale: 0.92)
            }
            p.crownSpin = spin(t, rate: 0.7)
            p.scale = 0.95
            p.coreScale = 0.95 + 0.05 * pulse
            p.glow = 0.7 + 0.3 * pulse
            p.eyeOpen = 0.12

        case .writing:
            // Crystals tap in turn like keys while the eye reads along the line being written.
            for i in p.shards.indices {
                let tap = bump(loop(t + 0.84 * Double((i * 3) % 7) / 7, 0.84), start: 0, length: 0.24)
                p.shards[i].slide = -0.3 * tap
                p.shards[i].lean += 0.14 * tap
            }
            let line = Float(loop(t, 1.5) / 1.5)
            p.tilt = [0.06, 0.08 * (line - 0.5), 0]
            p.glow = 0.72 + 0.12 * wave(t, period: 0.28)
            p.gaze = [0.26 * line - 0.13, -0.03]

        case .docking:
            // The logo's story on a loop: the ligand comes out through the mouth towards the viewer,
            // tries an orientation, dives back in, and the pocket closes on it.
            let cycle = loop(t, 3)
            let away = ramp(cycle, start: 0, length: 0.7) - ramp(cycle, start: 1.5, length: 0.6)
            let grip = bump(cycle, start: 2, length: 0.8)
            for i in p.shards.indices {
                p.shards[i].slide = -0.32 * grip
                p.shards[i].lean += 0.35 * grip
            }
            p.shards[0].swing = 0.2 * away
            p.shards[6].swing = -0.2 * away
            p.coreOffset = SIMD3(mouth * 2.2 * away, 2.8 * away)
            p.coreSpin = 2 * .pi * ramp(cycle, start: 0.6, length: 1)
            p.coreScale = 1 - 0.15 * away
            p.glow = 0.65 + 0.6 * grip
            p.gaze = -0.1 * away * mouth
            p.eyeSize = 1 + 0.2 * grip

        case .preparing:
            // One crystal at a time is pulled out, turned over and set back, like a residue being repaired.
            let turn = t / 0.7
            let active = Int(turn) % p.shards.count
            let progress = turn - floor(turn)
            let work = bump(progress, start: 0, length: 1)
            let toward = Pose.direction(Pose.slotAngles[active])
            p.shards[active].slide = 0.45 * work
            p.shards[active].twist = 2 * .pi * ramp(progress, start: 0.1, length: 0.8)
            p.shards[active].scale = 1 + 0.1 * work
            p.tilt = [-0.1 * toward.y, 0.12 * toward.x, 0]
            p.glow = 0.62 + 0.12 * work
            p.gaze = 0.13 * toward

        case .scanningPocket:
            // The mouth widens and the core comes up to it to peer out.
            p.shards[0].swing = 0.3
            p.shards[1].swing = 0.12
            p.shards[5].swing = -0.12
            p.shards[6].swing = -0.3
            let across = SIMD2<Float>(mouth.y, -mouth.x)
            p.tilt = [-0.12, 0.2, 0]
            p.coreOffset = SIMD3(mouth * (1 + 0.3 * wave(t, period: 2.4)), 0.35)
            p.glow = 0.75
            p.gaze = 0.08 * mouth + 0.1 * wave(t, period: 1.3) * across
            p.eyeSize = 1.1

        case .screening:
            // The ring tips over and whirls round the gem like a gyroscope, candidates streaming past
            // in front of it and behind; the core jumps at each hit.
            let enter = ramp(t, start: 0, length: 0.6)
            let hit = bump(loop(t, 0.9), start: 0, length: 0.32)
            for i in p.shards.indices {
                p.orbit(
                    i,
                    radius: 3.1,
                    inclination: 1.15 * enter,
                    node: .pi / 2,
                    along: Pose.slotAngles[i] - .pi / 2 + spin(t, rate: 3)
                )
                p.shards[i].scale = 0.85
            }
            p.coreOffset.z = 0.55 * hit
            p.coreScale = 1 + 0.12 * hit
            p.glow = 0.6 + 0.55 * hit
            p.gaze.x = 0.08 * wave(t, period: 0.9)
            p.eyeOpen = 0.75
            p.eyeSize = 0.92

        case .designing:
            // One crystal after another is lifted out of the ring and held up in front of the gem,
            // turned over and resized: swapping a substituent.
            let turn = t / 1.2
            let active = (Int(turn) * 3) % p.shards.count
            let progress = turn - floor(turn)
            let lifted = bump(progress, start: 0, length: 1)
            p.shards[active].slide = -0.9 * lifted
            p.shards[active].rise = 3.4 * lifted
            p.shards[active].lean -= 0.45 * lifted
            p.shards[active].twist = 2 * .pi * ramp(progress, start: 0.15, length: 0.6)
            p.shards[active].scale = 1 + 0.3 * lifted * wave(progress, period: 1)
            p.tilt.z = 0.08 * wave(t, period: 2.4)
            p.coreSpin = spin(t, rate: 0.5)
            p.glow = 0.66
            p.gaze = 0.14 * Pose.direction(Pose.slotAngles[active])

        case .analyzing:
            // The ring tips back like a tabletop and the crystals stand on end, rising and falling as
            // the bars of a chart while a narrowed eye sweeps over them.
            for i in p.shards.indices {
                p.shards[i].slide = -0.35
                p.shards[i].rise = 0.55 + 0.6 * wave(t, period: 0.9 + 0.17 * Double(i), phase: 0.3 * Double(i))
                p.shards[i].lean = 1.35
            }
            p.tilt = [-0.6, 0.3 * wave(t, period: 6), 0]
            p.glow = 0.66
            p.gaze = 0.1 * Pose.direction(spin(t, rate: 1.5))
            p.eyeOpen = 0.55

        case .presenting:
            // A turntable, so the model shows off its depth.
            for i in p.shards.indices {
                p.shards[i].lean = 0.32
            }
            p.tilt = [0.22, spin(t, rate: 1.4), 0]
            p.offset.y = 0.06 * wave(t, period: 2.2)
            p.glow = 0.82
            p.eyeSize = 1.15

        case .proud:
            // Bursts open, turns a somersault and settles glowing; the wide half-shut eye is its smile.
            let burst = Float(exp(-2.6 * t) * cos(2 * .pi * 1.6 * t))
            for i in p.shards.indices {
                p.shards[i].slide = 0.75 * burst
                p.shards[i].lean -= 0.3 * burst
            }
            p.tilt.x = 2 * .pi * ramp(t, start: 0.1, length: 0.9) - 0.1
            p.offset.y = 0.5 * bump(t, start: 0, length: 0.7)
            p.scale = 1 + 0.12 * Float(exp(-2 * t))
            p.glow = 0.85 + 0.5 * Float(exp(-1.5 * t))
            p.eyeOpen = 0.5
            p.eyeSize = 1.3

        case .happy:
            // Two quick nods.
            let nod = bump(t, start: 0.1, length: 0.55) + bump(t, start: 0.75, length: 0.55)
            for i in p.shards.indices {
                p.shards[i].lean += 0.1 * wave(t, period: 0.6, phase: Double(i) / 7)
            }
            p.tilt = [0.3 * nod, 0, 0.08]
            p.offset.y = -0.08 * nod
            p.glow = 0.85
            p.eyeOpen = 1 - 0.5 * nod
            p.eyeSize = 1.12

        case .doubtful:
            // Head cocked, the left side sagging, a slanted side-eye.
            for i in 3...5 {
                p.shards[i].slide = -0.22
                p.shards[i].lean = 0.5
            }
            p.crownSpin = 0.07 * wave(t, period: 1.3)
            p.tilt = [0.05, -0.18, 0.3]
            p.coreOffset.x = 0.05 * wave(t, period: 2.6)
            p.glow = 0.45
            p.gaze = [0.11, -0.04]
            p.eyeOpen = 0.42
            p.eyeSize = 1.05
            p.eyeTilt = 0.4

        case .dismayed:
            // Shakes its head, then slumps with its crystals sagging and the core flickering.
            let shake = Float(exp(-2.4 * t))
            for i in p.shards.indices {
                p.shards[i].slide = -0.28 + 0.1 * shake * wave(t, period: 0.11, phase: 0.37 * Double(i))
                p.shards[i].lean = 0.5
                p.shards[i].swing = 0.12 * sin(Pose.slotAngles[i])
            }
            p.tilt = [0.28, 0.4 * shake * wave(t, period: 0.3), 0]
            p.offset.y = -0.18
            p.scale = 0.94
            p.glow = 0.24 + 0.12 * bump(loop(t, 1.9), start: 0, length: 0.12)
            p.gaze = [0, -0.12]
            p.eyeOpen = 0.5
            p.eyeSize = 0.82

        case .startled:
            // Recoils with every crystal on end, then eases back.
            let jolt = Float(exp(-3 * t))
            for i in p.shards.indices {
                p.shards[i].slide = 0.65 * jolt
                p.shards[i].lean -= 0.35 * jolt
                p.shards[i].twist = 0.3 * jolt * wave(t, period: 0.09, phase: 0.4 * Double(i))
            }
            p.offset = [0, 0.2 * jolt, -1.1 * jolt]
            p.glow = 0.6 + 0.5 * jolt
            p.eyeSize = 1 + 0.35 * jolt
        }
        return p
    }
}

/// Folds an angle into −π…π.
private func wrappedAngle(_ angle: Float) -> Float {
    let turn = angle.truncatingRemainder(dividingBy: 2 * .pi)
    if turn > .pi { return turn - 2 * .pi }
    if turn < -.pi { return turn + 2 * .pi }
    return turn
}

/// Angle reached after `t` seconds at `rate` radians per second.
private func spin(_ t: Double, rate: Double) -> Float {
    Float((t * rate).truncatingRemainder(dividingBy: 2 * .pi))
}

/// Sine in −1…1 with `period` seconds per cycle; `phase` is in cycles.
private func wave(_ t: Double, period: Double, phase: Double = 0) -> Float {
    Float(sin(2 * .pi * (t / period + phase)))
}

/// Smooth rise and fall, 0 → 1 → 0, over `start ..< start + length`.
private func bump(_ t: Double, start: Double, length: Double) -> Float {
    let x = (t - start) / length
    guard x > 0, x < 1 else { return 0 }
    let s = sin(.pi * x)
    return Float(s * s)
}

/// Smooth step from 0 to 1 over `start ..< start + length`.
private func ramp(_ t: Double, start: Double, length: Double) -> Float {
    let x = min(max((t - start) / length, 0), 1)
    return Float(x * x * (3 - 2 * x))
}

/// `t` folded into `0 ..< period`.
private func loop(_ t: Double, _ period: Double) -> Double {
    t.truncatingRemainder(dividingBy: period)
}
