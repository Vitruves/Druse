// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SceneKit
import SwiftUI

/// The Assistant's animated 3D avatar: the Druse logo's crystals and core, floating on whatever is behind it.
struct AssistantAvatarView: NSViewRepresentable {
    let expression: AssistantExpression
    let tint: AssistantAvatarTint
    /// Whether a resting avatar also glances about, stretches and dozes off, or only breathes.
    let fidgets: Bool

    func makeNSView(context: Context) -> AssistantAvatarSCNView {
        let view = AssistantAvatarSCNView(frame: .zero, options: nil)
        view.backgroundColor = .clear
        view.antialiasingMode = .multisampling4X
        return view
    }

    func updateNSView(_ view: AssistantAvatarSCNView, context: Context) {
        view.isAnimated = !context.environment.accessibilityReduceMotion
        view.fidgets = fidgets
        view.model.tint = tint
        view.expression = expression
        view.ensureAnimationRunning()
    }
}

/// Crystal colours the avatar can wear, named after the minerals they recall. The core stays orange.
enum AssistantAvatarTint: String, CaseIterable, Identifiable {
    case aquamarine, amethyst, emerald, roseQuartz, smokyQuartz

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .aquamarine: "Aquamarine"
        case .amethyst: "Amethyst"
        case .emerald: "Emerald"
        case .roseQuartz: "Rose Quartz"
        case .smokyQuartz: "Smoky Quartz"
        }
    }

    /// Colour of a lit facet; aquamarine is the logo's own.
    fileprivate var crystalColor: NSColor {
        switch self {
        case .aquamarine: NSColor(srgbHex: 0x5FD3DF)
        case .amethyst: NSColor(srgbHex: 0xA98BEB)
        case .emerald: NSColor(srgbHex: 0x4FD08C)
        case .roseQuartz: NSColor(srgbHex: 0xF29BB8)
        case .smokyQuartz: NSColor(srgbHex: 0xA9B4BE)
        }
    }
}

/// Hosts the avatar scene and steps its pose on every display refresh.
final class AssistantAvatarSCNView: SCNView {
    var expression = AssistantExpression.idle {
        didSet {
            guard expression != oldValue else { return }
            started = CACurrentMediaTime()
            updateFrameRate()
            if !isAnimated { showStill() }
        }
    }

    /// False under Reduce Motion: each expression is then shown as one still pose.
    var isAnimated = true {
        didSet {
            if isAnimated != oldValue { updateDisplayLink() }
        }
    }

    var fidgets = true

    let model = AssistantAvatarModel()
    private var displayLink: CADisplayLink?
    private var started = CACurrentMediaTime()
    private var lastStep: CFTimeInterval?

    override init(frame: NSRect, options: [String: Any]? = nil) {
        super.init(frame: frame, options: options)
        scene = model.scene
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) is not supported")
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateDisplayLink()
    }

    /// The link retains its target, so it only lives while the view is in a window.
    private func updateDisplayLink() {
        displayLink?.invalidate()
        displayLink = nil
        lastStep = nil
        rendersContinuously = false
        guard window != nil else { return }
        if isAnimated {
            // Keep rendersContinuously = false so SceneKit only draws when step() updates the pose,
            // instead of running an extra 120 FPS continuous 4× MSAA render loop while idle.
            displayLink = displayLink(target: self, selector: #selector(step))
            updateFrameRate()
            displayLink?.add(to: .main, forMode: .common)
        } else {
            showStill()
        }
    }

    private func updateFrameRate() {
        if expression == .idle {
            displayLink?.preferredFrameRateRange = CAFrameRateRange(minimum: 15, maximum: 24, preferred: 24)
        } else {
            displayLink?.preferredFrameRateRange = CAFrameRateRange(minimum: 30, maximum: 60, preferred: 60)
        }
    }

    func ensureAnimationRunning() {
        if isAnimated, window != nil, displayLink == nil {
            updateDisplayLink()
        }
    }

    private func showStill() {
        model.show(expression.pose(at: 0.6), blend: 1)
        needsDisplay = true
    }

    @objc private func step(_ link: CADisplayLink) {
        let now = CACurrentMediaTime()
        let elapsed = now - started
        let (shown, time) = expression == .idle && fidgets
            ? AssistantExpression.resting(after: elapsed)
            : (expression, elapsed)
        // The first frame snaps to the pose; later ones trail it with an 80 ms time constant.
        let blend = lastStep.map { 1 - exp(-min(now - $0, 0.1) / 0.08) } ?? 1
        lastStep = now
        model.show(shown.pose(at: time), blend: Float(blend))
        needsDisplay = true
    }
}

/// The Druse logo as a 3D model: seven crystals around the pocket and the hexagonal ligand at its
/// centre, without the icon's dark body. One unit is 100 points of the logo's 1024-point canvas.
@MainActor
final class AssistantAvatarModel {
    let scene = SCNScene()

    var tint = AssistantAvatarTint.aquamarine {
        didSet {
            if tint != oldValue { applyTint() }
        }
    }

    /// The logo's kite, seen from its widest point: the tip inwards, 0.51 to the back, 1.02 to each side.
    private static let crystalBack: Float = 0.51
    private static let crystalHalfWidth: Float = 1.02
    private static let crystalHalfDepth: Float = 0.42
    private static let coreRadius: Float = 0.86
    private static let coreFaceRadius: Float = 0.76
    private static let coreHalfDepth: Float = 0.26

    private let body = SCNNode()
    private let crown = SCNNode()
    private var slots: [SCNNode] = []
    private var crystals: [SCNNode] = []
    private let core = SCNNode()
    private let gem = SCNNode()
    private let eye = SCNNode()
    private let coreLight = SCNLight()
    private let crystalMaterial = SCNMaterial()
    private let gemMaterial = SCNMaterial()
    /// What is on screen: it trails the pose each expression asks for.
    private var pose = AssistantAvatarPose()

    init() {
        buildCrown()
        buildCore()
        buildStage()
        apply()
    }

    /// Moves the model `blend` of the way from where it is to `target`.
    func show(_ target: AssistantAvatarPose, blend: Float) {
        pose.approach(target, fraction: blend)
        apply()
    }

    /// The glint is the crystal colour washed towards white, as the logo's is.
    private func applyTint() {
        crystalMaterial.diffuse.contents = tint.crystalColor
        crystalMaterial.specular.contents = tint.crystalColor.blended(withFraction: 0.6, of: .white)
    }

    private func buildCrown() {
        crystalMaterial.lightingModel = .blinn
        crystalMaterial.shininess = 0.35
        applyTint()

        // An elongated octahedron: the logo's kite with a ridge raised on both faces.
        let tip = SIMD3<Float>(0, -AssistantAvatarPose.crystalTipLength, 0)
        let back = SIMD3<Float>(0, Self.crystalBack, 0)
        let left = SIMD3<Float>(-Self.crystalHalfWidth, 0, 0)
        let right = SIMD3<Float>(Self.crystalHalfWidth, 0, 0)
        let front = SIMD3<Float>(0, 0, Self.crystalHalfDepth)
        let rear = SIMD3<Float>(0, 0, -Self.crystalHalfDepth)
        let geometry = facetedGeometry([
            [tip, left, front], [tip, front, right], [back, front, left], [back, right, front],
            [tip, rear, left], [tip, right, rear], [back, left, rear], [back, rear, right],
        ])
        geometry.materials = [crystalMaterial]

        for _ in AssistantAvatarPose.slotAngles {
            let slot = SCNNode()
            let crystal = SCNNode(geometry: geometry)
            slot.addChildNode(crystal)
            crown.addChildNode(slot)
            slots.append(slot)
            crystals.append(crystal)
        }
        body.addChildNode(crown)
    }

    private func buildCore() {
        gemMaterial.lightingModel = .blinn
        gemMaterial.diffuse.contents = NSColor(srgbHex: 0xF08A24)
        gemMaterial.emission.contents = NSColor(srgbHex: 0xF08A24)
        gemMaterial.specular.contents = NSColor(srgbHex: 0xFFF1D6)
        gemMaterial.shininess = 0.3

        // A cut hexagonal gem, flat edge up like the logo's ligand: a girdle bevelled to a face on each side.
        func hexagon(radius: Float, z: Float) -> [SIMD3<Float>] {
            (0..<6).map { SIMD3(AssistantAvatarPose.direction((30 + 60 * Float($0)) * .pi / 180) * radius, z) }
        }
        let girdle = hexagon(radius: Self.coreRadius, z: 0)
        var triangles: [[SIMD3<Float>]] = []
        for z in [Self.coreHalfDepth, -Self.coreHalfDepth] {
            let face = hexagon(radius: Self.coreFaceRadius, z: z)
            for i in 0..<6 {
                let j = (i + 1) % 6
                triangles.append([[0, 0, z], face[i], face[j]])
                triangles.append([face[i], girdle[i], girdle[j]])
                triangles.append([face[i], girdle[j], face[j]])
            }
        }
        gem.geometry = facetedGeometry(triangles)
        gem.geometry?.materials = [gemMaterial]

        // The logo's ring, lying on the gem's front face, doubles as the eye.
        let ringMaterial = SCNMaterial()
        ringMaterial.lightingModel = .constant
        ringMaterial.diffuse.contents = NSColor(srgbHex: 0xFFF1D6)
        let ring = SCNTube(innerRadius: 0.39, outerRadius: 0.49, height: 0.04)
        ring.materials = [ringMaterial]
        let ringNode = SCNNode(geometry: ring)
        ringNode.simdEulerAngles.x = .pi / 2
        eye.addChildNode(ringNode)

        // The core lights the crystals from inside the pocket.
        coreLight.type = .omni
        coreLight.color = NSColor(srgbHex: 0xFFA94D)
        coreLight.attenuationStartDistance = 0.5
        coreLight.attenuationEndDistance = 4.2
        let lightNode = SCNNode()
        lightNode.light = coreLight
        lightNode.simdPosition.z = 0.9

        core.addChildNode(gem)
        core.addChildNode(eye)
        core.addChildNode(lightNode)
        body.addChildNode(core)
    }

    /// Camera and lights stay fixed while the model moves under them. The key light falls from the
    /// upper left, as on the icon.
    private func buildStage() {
        let camera = SCNCamera()
        camera.fieldOfView = 30
        let cameraNode = SCNNode()
        cameraNode.camera = camera
        cameraNode.simdPosition.z = 17

        let ambient = SCNLight()
        ambient.type = .ambient
        ambient.color = NSColor(srgbHex: 0x7CBCCA)
        ambient.intensity = 800
        let ambientNode = SCNNode()
        ambientNode.light = ambient

        let key = SCNLight()
        key.type = .directional
        key.color = NSColor(srgbHex: 0xFFE2D0)
        key.intensity = 1100
        let keyNode = SCNNode()
        keyNode.light = key
        keyNode.simdPosition = [-7, 7, 4]
        keyNode.simdLook(at: .zero)

        for node in [body, cameraNode, ambientNode, keyNode] {
            scene.rootNode.addChildNode(node)
        }
    }

    private func apply() {
        body.simdPosition = pose.offset
        body.simdScale = SIMD3(repeating: pose.scale)
        body.simdOrientation = simd_quatf(angle: pose.tilt.x, axis: [1, 0, 0])
            * simd_quatf(angle: pose.tilt.y, axis: [0, 1, 0])
            * simd_quatf(angle: pose.tilt.z, axis: [0, 0, 1])
        crown.simdEulerAngles.z = -pose.crownSpin

        for (i, shard) in pose.shards.enumerated() {
            slots[i].simdEulerAngles.z = -(AssistantAvatarPose.slotAngles[i] + shard.swing)
            let crystal = crystals[i]
            crystal.simdPosition = [0, AssistantAvatarPose.restRadii[i] + shard.slide, shard.rise]
            // The tip sits at −y, so a negative turn about x raises it towards the viewer.
            crystal.simdOrientation = simd_quatf(angle: -shard.lean, axis: [1, 0, 0])
                * simd_quatf(angle: shard.twist, axis: [0, 1, 0])
            crystal.simdScale = SIMD3(repeating: shard.scale)
        }

        core.simdPosition = pose.coreOffset
        core.simdScale = SIMD3(repeating: pose.coreScale)
        gem.simdEulerAngles.z = -pose.coreSpin
        eye.simdPosition = SIMD3(pose.gaze, Self.coreHalfDepth + 0.03)
        eye.simdScale = [pose.eyeSize, pose.eyeSize * pose.eyeOpen, 1]
        eye.simdEulerAngles.z = pose.eyeTilt
        gemMaterial.emission.intensity = CGFloat(pose.glow)
        coreLight.intensity = CGFloat(3200 * pose.glow)
    }
}

/// A flat-shaded mesh: each triangle gets its own vertices and its face normal, so facets stay as
/// crisp as the logo's. The shape must be convex around the origin; triangles are wound to face away from it.
private func facetedGeometry(_ triangles: [[SIMD3<Float>]]) -> SCNGeometry {
    var positions: [SCNVector3] = []
    var normals: [SCNVector3] = []
    for triangle in triangles {
        var (a, b, c) = (triangle[0], triangle[1], triangle[2])
        var normal = simd_normalize(simd_cross(b - a, c - a))
        if simd_dot(normal, a + b + c) < 0 {
            swap(&b, &c)
            normal = -normal
        }
        positions += [a, b, c].map { SCNVector3($0) }
        normals += [SCNVector3](repeating: SCNVector3(normal), count: 3)
    }
    let element = SCNGeometryElement(indices: (0..<Int32(positions.count)).map { $0 }, primitiveType: .triangles)
    return SCNGeometry(
        sources: [SCNGeometrySource(vertices: positions), SCNGeometrySource(normals: normals)],
        elements: [element]
    )
}

private extension NSColor {
    convenience init(srgbHex hex: UInt32) {
        self.init(
            srgbRed: CGFloat((hex >> 16) & 0xFF) / 255,
            green: CGFloat((hex >> 8) & 0xFF) / 255,
            blue: CGFloat(hex & 0xFF) / 255,
            alpha: 1
        )
    }
}
