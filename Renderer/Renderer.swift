// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import MetalKit
import simd

@MainActor
final class Renderer: NSObject {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let library: MTLLibrary
    let camera = Camera()

    // Pipeline states
    private var backgroundPipeline: MTLRenderPipelineState!
    private var atomPipeline: MTLRenderPipelineState!
    private var bondPipeline: MTLRenderPipelineState!
    private var ribbonPipeline: MTLRenderPipelineState!
    private var ribbonClippedPipeline: MTLRenderPipelineState!
    private var interactionLinePipeline: MTLRenderPipelineState!

    // Depth stencil states
    private var depthStateDisabled: MTLDepthStencilState!
    private var depthStateReadWrite: MTLDepthStencilState!
    private var depthStateReadOnly: MTLDepthStencilState!
    private var depthStateSurfaceColor: MTLDepthStencilState!

    // Triple-buffered uniforms to avoid CPU-GPU race on shared memory
    private static let maxFramesInFlight = 3
    private var uniformBuffers: [MTLBuffer] = []
    private var currentUniformBufferIndex = 0
    private let frameSemaphore = DispatchSemaphore(value: maxFramesInFlight)
    private var atomInstanceBuffer: MTLBuffer?
    private var bondInstanceBuffer: MTLBuffer?
    private var atomInstanceCount: Int = 0
    private var bondInstanceCount: Int = 0
    private var atomInstanceCapacity: Int = 0   // pooled capacity (in instance count)
    private var bondInstanceCapacity: Int = 0

    // Ribbon buffers
    private var ribbonVertexBuffer: MTLBuffer?
    private var ribbonIndexBuffer: MTLBuffer?
    private var ribbonIndexCount: Int = 0

    // Ribbon CA control points for hit-testing in ribbon mode
    // Each entry: (position, originalProteinAtomID)
    private var ribbonCAControlPoints: [(position: SIMD3<Float>, atomID: Int)] = []
    private var ribbonCAPositions: [SIMD3<Float>] = []

    // Interaction line buffers
    private var interactionLineBuffer: MTLBuffer?
    private var interactionLineCount: Int = 0
    private var constraintIndicatorBuffer: MTLBuffer?
    private var constraintIndicatorCount: Int = 0
    private var exitVectorBuffer: MTLBuffer?
    private var exitVectorLineCount: Int = 0

    // Grid box wireframe
    private var gridBoxPipeline: MTLRenderPipelineState!
    private var gridBoxVertexBuffer: MTLBuffer?
    private var gridBoxVertexCount: Int = 0

    // Molecular surface
    private var surfacePipeline: MTLRenderPipelineState!
    private var surfaceClippedPipeline: MTLRenderPipelineState!
    private var surfaceDepthOnlyPipeline: MTLRenderPipelineState!
    private var surfaceDepthOnlyClippedPipeline: MTLRenderPipelineState!
    private var surfaceVertexBuffer: MTLBuffer?
    private var surfaceIndexBuffer: MTLBuffer?
    private var surfaceIndexCount: Int = 0

    // Ghost ligand (live docking preview — does not mutate active ligand)
    private var ghostAtomBuffer: MTLBuffer?
    private var ghostBondBuffer: MTLBuffer?
    private var ghostAtomCount: Int = 0
    private var ghostBondCount: Int = 0

    // GPU object-ID picking (renders atom IDs to an off-screen R32Uint texture)
    private var pickPipeline: MTLRenderPipelineState!
    private var pickTexture: MTLTexture?
    private var pickDepthTexture: MTLTexture?
    private var pickTextureWidth: Int = 0
    private var pickTextureHeight: Int = 0

    // State
    var selectedAtomIndex: Int = -1 {
        didSet {
            if selectedAtomIndex >= 0, selectedAtomIndex != oldValue { flashSelection() }
            setNeedsRedraw()
        }
    }
    var selectedResidueAtomIndices: Set<Int> = [] {
        didSet {
            if !selectedResidueAtomIndices.isEmpty, selectedResidueAtomIndices != oldValue { flashSelection() }
            setNeedsRedraw()
        }
    }
    var renderMode: RenderMode = .ballAndStick { didSet { setNeedsRedraw() } }
    var ligandRenderMode: RenderMode? { didSet { setNeedsRedraw() } }
    var lightingMode: Int32 = 0 { didSet { setNeedsRedraw() } } // 0 = uniform, 1 = directional
    /// Dim geometry behind the view centre, so the far side of the scene recedes.
    var depthCueing = true { didSet { setNeedsRedraw() } }
    var themeMode: Int32 = 0 { didSet { setNeedsRedraw() } }    // 0 = dark, 1 = light
    var backgroundOpacity: Float = 1.0 { didSet { setNeedsRedraw() } }
    var surfaceOpacity: Float = 0.85 { didSet { setNeedsRedraw() } }
    var gridLineWidth: Float = 2.5 { didSet { setNeedsRedraw() } }

    // Z-slab clipping
    var enableClipping: Bool = false { didSet { setNeedsRedraw() } }
    var clipNearZ: Float = 0 { didSet { setNeedsRedraw() } }    // view-space distance from camera to near clip (legacy/fallback)
    var clipFarZ: Float = 100 { didSet { setNeedsRedraw() } }   // view-space distance from camera to far clip (legacy/fallback)

    // Object-space slab clipping (zoom-invariant)
    var slabCenter: SIMD3<Float>? = nil { didSet { setNeedsRedraw() } }
    var slabHalfThickness: Float = 10.0 { didSet { setNeedsRedraw() } }
    var slabOffset: Float = 0.0 { didSet { setNeedsRedraw() } }

    // Ligand Focus color overrides (set from AppViewModel based on WorkspaceState.colorScheme)
    /// When set, protein atoms use this uniform color instead of element colors
    var uniformProteinColor: SIMD3<Float>? = nil { didSet { setNeedsRedraw() } }
    /// When set, ligand carbon atoms use this color (e.g., gold/yellow for Ligand Focus)
    var ligandCarbonColor: SIMD3<Float>? = nil { didSet { setNeedsRedraw() } }
    /// Number of protein atoms in the current data (used to distinguish protein vs ligand)
    var proteinAtomCount: Int = 0 { didSet { setNeedsRedraw() } }
    /// Per-chain color map for chain-colored mode (protein atoms only; ligand keeps CPK)
    var chainColorMap: [String: SIMD3<Float>] = [:] { didSet { setNeedsRedraw() } }
    /// Per-chain coloring scope. If a chain id is in `chainColorMap` but its
    /// scope is `.carbonsOnly` (or simply present in this set), the override
    /// applies only to carbons; heteroatoms keep their element colors.
    var chainColorCarbonsOnly: Set<String> = [] { didSet { setNeedsRedraw() } }
    /// Per-atom color overrides (indexed by `Atom.id` in the combined protein+ligand scene),
    /// used by post-analysis energy contribution maps (green stabilizing ↔ red destabilizing).
    var perAtomColorOverrides: [Int: SIMD4<Float>] = [:]

    func updatePerAtomColorOverrides(_ overrides: [Int: SIMD4<Float>]) {
        perAtomColorOverrides = overrides
        rebuildInstanceBuffers()
        setNeedsRedraw()
    }
    /// When true, `ligandCarbonColor` is applied only to carbons (default).
    /// When false, it paints the whole ligand uniformly.
    var ligandColorCarbonsOnly: Bool = true { didSet { setNeedsRedraw() } }

    /// Whether a ligand is currently visible (controls interaction lines and grid visibility)
    var ligandVisible: Bool = true { didSet { setNeedsRedraw() } }

    // On-demand rendering: weak ref to the MTKView so we can request redraws
    weak var mtkView: MTKView?
    private var redrawScheduled = false
    private var animationDisplayLink: CADisplayLink?
    /// When true, on-demand and direct Metal redraws are skipped so GPU cores stay dedicated to docking.
    var isRenderingSuspended = false {
        didSet {
            if isRenderingSuspended {
                stopAnimationDisplayLink()
            } else if oldValue {
                setNeedsRedraw()
            }
        }
    }

    private final class DisplayLinkProxy: NSObject {
        weak var renderer: Renderer?
        init(_ renderer: Renderer) { self.renderer = renderer }
        @objc func tick(_ link: CADisplayLink) {
            MainActor.assumeIsolated {
                guard let renderer else {
                    link.invalidate()
                    return
                }
                renderer.handleAnimationTick()
            }
        }
    }

    private func startAnimationDisplayLinkIfNeeded() {
        guard animationDisplayLink == nil, !isRenderingSuspended, let view = mtkView else { return }
        let link = view.displayLink(target: DisplayLinkProxy(self), selector: #selector(DisplayLinkProxy.tick(_:)))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: 30, maximum: 60, preferred: 60)
        link.add(to: .main, forMode: .common)
        animationDisplayLink = link
    }

    private func stopAnimationDisplayLink() {
        animationDisplayLink?.invalidate()
        animationDisplayLink = nil
    }

    private func handleAnimationTick() {
        guard !isRenderingSuspended, let view = mtkView else {
            stopAnimationDisplayLink()
            return
        }
        view.draw()
    }

    /// Request a new frame. Call after any state change that affects the rendered image.
    /// Draws directly on the next main-queue turn (coalescing bursts of changes) instead of
    /// `needsDisplay = true`: with a paused MTKView that relies on the display cycle, which
    /// is not reliably triggered for changes made outside a view update (same reason the
    /// mouse handlers in MetalMTKView call `draw()` directly).
    func setNeedsRedraw() {
        guard !isRenderingSuspended, mtkView != nil, !redrawScheduled else { return }
        redrawScheduled = true
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.redrawScheduled = false
            guard !self.isRenderingSuspended else { return }
            self.mtkView?.draw()
        }
    }

    // MARK: - Timed transitions

    /// Whether timed transitions may run: they need a live view to draw their frames, and the
    /// user's consent to motion. Without either, every change lands at once.
    private var allowsMotion: Bool {
        mtkView != nil && !isRenderingSuspended && !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
    }

    /// What the timed transitions contribute to one frame. `settled` is the scene at rest,
    /// which offscreen snapshots render.
    private struct FrameMotion {
        var selectionFlash: Float = 0   // 1 → 0 after the selection changes
        var ribbonReveal: Float = 1     // 0 → 1 from the first frame that shows the ribbon
        var surfaceReveal: Float = 1    // 0 → 1 from the first frame that shows the surface
        static let settled = FrameMotion()
    }

    private var selectionFlash = TimedRamp(duration: 0.45)
    private var ribbonReveal = TimedRamp(duration: 0.25)
    private var surfaceReveal = TimedRamp(duration: 0.3)
    private var ribbonWasDrawn = false
    private var surfaceWasDrawn = false

    private var isMotionRunning: Bool {
        selectionFlash.isRunning || ribbonReveal.isRunning || surfaceReveal.isRunning
    }

    private func flashSelection() {
        if allowsMotion { selectionFlash.begin() }
    }

    /// Advances the transitions to `now` for the frame about to be drawn on screen.
    private func stepMotion(at now: CFTimeInterval) -> FrameMotion {
        // A layer fades in on the first frame that shows it, whichever updates led there.
        let showsRibbon = ribbonIndexCount > 0
        let showsSurface = surfaceIndexCount > 0
        if allowsMotion {
            if showsRibbon && !ribbonWasDrawn { ribbonReveal.begin() }
            if showsSurface && !surfaceWasDrawn { surfaceReveal.begin() }
        }
        ribbonWasDrawn = showsRibbon
        surfaceWasDrawn = showsSurface

        var motion = FrameMotion.settled
        if let progress = selectionFlash.progress(at: now) { motion.selectionFlash = 1 - progress }
        if let progress = ribbonReveal.progress(at: now) { motion.ribbonReveal = progress }
        if let progress = surfaceReveal.progress(at: now) { motion.surfaceReveal = progress }
        return motion
    }

    // Molecule data (set from AppViewModel)
    private var currentAtoms: [Atom] = []
    private var currentAtomPositions: [SIMD3<Float>] = []
    private var currentBonds: [Bond] = []

    // All molecule atom positions for camera fitting (independent of render mode filtering)
    private var allMoleculePositions: [SIMD3<Float>] = []

    /// Bounding sphere of the scene, for camera fitting and the depth-cue range. Prefers
    /// `allMoleculePositions`, which still holds the protein atoms in ribbon mode.
    private var sceneBounds: (center: SIMD3<Float>, radius: Float)? {
        if let cachedSceneBounds { return cachedSceneBounds }
        let positions = allMoleculePositions.isEmpty ? currentAtomPositions : allMoleculePositions
        guard !positions.isEmpty else { return nil }
        let center = centroid(positions)
        let bounds = (center: center, radius: boundingRadius(positions: positions, center: center))
        cachedSceneBounds = bounds
        return bounds
    }
    private var cachedSceneBounds: (center: SIMD3<Float>, radius: Float)?

    /// Attachment formats and MSAA sample count the pipelines were built for. Offscreen
    /// snapshots render into textures of exactly these formats so the same pipelines apply.
    private let colorPixelFormat: MTLPixelFormat
    private let depthPixelFormat: MTLPixelFormat
    private let sampleCount: Int

    init?(mtkView: MTKView) {
        guard let device = mtkView.device ?? MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let lib = device.makeDefaultLibrary()
        else {
            return nil
        }
        self.device = device
        self.commandQueue = queue
        self.library = lib
        self.colorPixelFormat = mtkView.colorPixelFormat
        self.depthPixelFormat = mtkView.depthStencilPixelFormat
        self.sampleCount = mtkView.sampleCount

        super.init()

        mtkView.device = device
        buildPipelines(mtkView: mtkView)
        buildDepthStencilStates()
        buildBuffers()
    }

    // MARK: - Pipeline Construction

    private func buildPipelines(mtkView: MTKView) {
        let colorFormat = mtkView.colorPixelFormat
        let depthFormat = mtkView.depthStencilPixelFormat
        let sampleCount = mtkView.sampleCount

        // Background pipeline (no depth write)
        do {
            let desc = MTLRenderPipelineDescriptor()
            desc.label = "Background"
            desc.vertexFunction = library.makeFunction(name: "backgroundVertex")
            desc.fragmentFunction = library.makeFunction(name: "backgroundFragment")
            desc.colorAttachments[0].pixelFormat = colorFormat
            desc.depthAttachmentPixelFormat = depthFormat
            desc.rasterSampleCount = sampleCount
            backgroundPipeline = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            fatalError("Failed to create background pipeline: \(error)")
        }

        // Atom pipeline (impostor spheres, depth write from fragment)
        do {
            let desc = MTLRenderPipelineDescriptor()
            desc.label = "Atoms"
            desc.vertexFunction = library.makeFunction(name: "atomVertex")
            desc.fragmentFunction = library.makeFunction(name: "atomFragment")
            desc.colorAttachments[0].pixelFormat = colorFormat
            desc.depthAttachmentPixelFormat = depthFormat
            desc.rasterSampleCount = sampleCount
            atomPipeline = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            fatalError("Failed to create atom pipeline: \(error)")
        }

        // Bond pipeline (impostor cylinders, depth write from fragment)
        do {
            let desc = MTLRenderPipelineDescriptor()
            desc.label = "Bonds"
            desc.vertexFunction = library.makeFunction(name: "bondVertex")
            desc.fragmentFunction = library.makeFunction(name: "bondFragment")
            desc.colorAttachments[0].pixelFormat = colorFormat
            desc.depthAttachmentPixelFormat = depthFormat
            desc.rasterSampleCount = sampleCount
            bondPipeline = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            fatalError("Failed to create bond pipeline: \(error)")
        }

        // Ribbon pipelines (clipping off -> no discard_fragment -> preserves TBDR HSR; clipping on -> slab discard)
        do {
            let noClipConst = MTLFunctionConstantValues()
            var clipOff = false
            noClipConst.setConstantValue(&clipOff, type: .bool, index: 0)

            let clipConst = MTLFunctionConstantValues()
            var clipOn = true
            clipConst.setConstantValue(&clipOn, type: .bool, index: 0)

            let desc = MTLRenderPipelineDescriptor()
            desc.label = "Ribbon"
            desc.vertexFunction = library.makeFunction(name: "ribbonVertex")
            desc.fragmentFunction = try library.makeFunction(name: "ribbonFragment", constantValues: noClipConst)
            desc.colorAttachments[0].pixelFormat = colorFormat
            desc.depthAttachmentPixelFormat = depthFormat
            desc.rasterSampleCount = sampleCount
            ribbonPipeline = try device.makeRenderPipelineState(descriptor: desc)

            desc.label = "RibbonClipped"
            desc.fragmentFunction = try library.makeFunction(name: "ribbonFragment", constantValues: clipConst)
            ribbonClippedPipeline = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            fatalError("Failed to create ribbon pipeline: \(error)")
        }

        // Interaction line pipeline (dashed lines between ligand and protein)
        do {
            let desc = MTLRenderPipelineDescriptor()
            desc.label = "InteractionLines"
            desc.vertexFunction = library.makeFunction(name: "interactionLineVertex")
            desc.fragmentFunction = library.makeFunction(name: "interactionLineFragment")
            desc.colorAttachments[0].pixelFormat = colorFormat
            // Enable alpha blending for translucent lines
            desc.colorAttachments[0].isBlendingEnabled = true
            desc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            desc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            desc.depthAttachmentPixelFormat = depthFormat
            desc.rasterSampleCount = sampleCount
            interactionLinePipeline = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            fatalError("Failed to create interaction line pipeline: \(error)")
        }

        // Grid box wireframe pipeline (line primitives for docking grid visualization)
        do {
            let desc = MTLRenderPipelineDescriptor()
            desc.label = "GridBox"
            desc.vertexFunction = library.makeFunction(name: "gridBoxVertex")
            desc.fragmentFunction = library.makeFunction(name: "gridBoxFragment")
            desc.colorAttachments[0].pixelFormat = colorFormat
            desc.colorAttachments[0].isBlendingEnabled = true
            desc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            desc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            desc.depthAttachmentPixelFormat = depthFormat
            desc.rasterSampleCount = sampleCount
            gridBoxPipeline = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            fatalError("Failed to create grid box pipeline: \(error)")
        }

        // Molecular surface pipelines (clipping off -> preserves TBDR HSR; clipping on -> slab discard)
        do {
            let noClipConst = MTLFunctionConstantValues()
            var clipOff = false
            noClipConst.setConstantValue(&clipOff, type: .bool, index: 0)

            let clipConst = MTLFunctionConstantValues()
            var clipOn = true
            clipConst.setConstantValue(&clipOn, type: .bool, index: 0)

            let desc = MTLRenderPipelineDescriptor()
            desc.label = "MolecularSurface"
            desc.vertexFunction = library.makeFunction(name: "surfaceVertex")
            desc.fragmentFunction = try library.makeFunction(name: "surfaceFragment", constantValues: noClipConst)
            desc.colorAttachments[0].pixelFormat = colorFormat
            desc.colorAttachments[0].isBlendingEnabled = true
            desc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            desc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            desc.depthAttachmentPixelFormat = depthFormat
            desc.rasterSampleCount = sampleCount
            surfacePipeline = try device.makeRenderPipelineState(descriptor: desc)

            desc.label = "MolecularSurfaceClipped"
            desc.fragmentFunction = try library.makeFunction(name: "surfaceFragment", constantValues: clipConst)
            surfaceClippedPipeline = try device.makeRenderPipelineState(descriptor: desc)

            // Depth pre-pass pipelines for order-independent translucent molecular surfaces
            desc.colorAttachments[0].writeMask = []
            desc.colorAttachments[0].isBlendingEnabled = false
            desc.label = "MolecularSurfaceDepthOnly"
            desc.fragmentFunction = try library.makeFunction(name: "surfaceFragment", constantValues: noClipConst)
            surfaceDepthOnlyPipeline = try device.makeRenderPipelineState(descriptor: desc)

            desc.label = "MolecularSurfaceDepthOnlyClipped"
            desc.fragmentFunction = try library.makeFunction(name: "surfaceFragment", constantValues: clipConst)
            surfaceDepthOnlyClippedPipeline = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            fatalError("Failed to create molecular surface pipeline: \(error)")
        }

        // GPU pick pipeline (non-MSAA, writes atom ID to R32Uint texture)
        do {
            let desc = MTLRenderPipelineDescriptor()
            desc.label = "AtomPick"
            desc.vertexFunction = library.makeFunction(name: "atomVertex")
            desc.fragmentFunction = library.makeFunction(name: "atomPickFragment")
            desc.colorAttachments[0].pixelFormat = .r32Uint
            desc.depthAttachmentPixelFormat = .depth32Float
            desc.rasterSampleCount = 1  // no MSAA for pick buffer
            pickPipeline = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            fatalError("Failed to create pick pipeline: \(error)")
        }
    }

    private func buildDepthStencilStates() {
        // No depth test/write (for background)
        let disabledDesc = MTLDepthStencilDescriptor()
        disabledDesc.depthCompareFunction = .always
        disabledDesc.isDepthWriteEnabled = false
        depthStateDisabled = device.makeDepthStencilState(descriptor: disabledDesc)

        // Standard depth test + write (for atoms, bonds)
        let rwDesc = MTLDepthStencilDescriptor()
        rwDesc.depthCompareFunction = .less
        rwDesc.isDepthWriteEnabled = true
        depthStateReadWrite = device.makeDepthStencilState(descriptor: rwDesc)

        // Depth test without depth write (for translucent lines/grid overlays)
        let roDesc = MTLDepthStencilDescriptor()
        roDesc.depthCompareFunction = .less
        roDesc.isDepthWriteEnabled = false
        depthStateReadOnly = device.makeDepthStencilState(descriptor: roDesc)

        // Second pass of translucent molecular surface: shade only the front-most surface depth
        let surfColorDesc = MTLDepthStencilDescriptor()
        surfColorDesc.depthCompareFunction = .lessEqual
        surfColorDesc.isDepthWriteEnabled = false
        depthStateSurfaceColor = device.makeDepthStencilState(descriptor: surfColorDesc)
    }

    private func buildBuffers() {
        uniformBuffers = (0..<Self.maxFramesInFlight).map { i in
            let buf = device.makeBuffer(length: MemoryLayout<Uniforms>.stride, options: .storageModeShared)!
            buf.label = "Uniforms[\(i)]"
            return buf
        }
    }

    // MARK: - Update Molecule Data

    func updateMoleculeData(atoms: [Atom], bonds: [Bond]) {
        currentAtoms = atoms
        currentAtomPositions = atoms.map(\.position)
        currentBonds = bonds
        cachedSceneBounds = nil
        rebuildInstanceBuffers()
        setNeedsRedraw()
    }

    /// Store all molecule atom positions for camera fitting, independent of render mode.
    /// Call this from AppViewModel before fitToContent() so ribbon mode still centers correctly.
    func updateAllMoleculePositions(_ positions: [SIMD3<Float>]) {
        allMoleculePositions = positions
        cachedSceneBounds = nil
    }

    /// Colour an atom is drawn in: its element colour unless an override applies.
    private func displayColor(of atom: Atom) -> SIMD4<Float> {
        if let overrideColor = perAtomColorOverrides[atom.id] {
            return overrideColor
        }
        let isProteinAtom = atom.id < proteinAtomCount
        if !chainColorMap.isEmpty, isProteinAtom {
            // Per-chain coloring mode (carbons-only by default; heteroatoms keep CPK)
            if let chainColor = chainColorMap[atom.chainID] {
                let carbonsOnly = chainColorCarbonsOnly.contains(atom.chainID)
                if !carbonsOnly || atom.element == .C {
                    return SIMD4<Float>(chainColor.x, chainColor.y, chainColor.z, 1.0)
                }
            }
        } else if isProteinAtom, let protColor = uniformProteinColor {
            return SIMD4<Float>(protColor.x, protColor.y, protColor.z, 1.0)
        } else if !isProteinAtom, let ligCarbon = ligandCarbonColor,
                  !ligandColorCarbonsOnly || atom.element == .C {
            return SIMD4<Float>(ligCarbon.x, ligCarbon.y, ligCarbon.z, 1.0)
        }
        return atom.element.color
    }

    /// Sphere instances for `atoms` in the current render modes, colours and selection.
    private func makeAtomInstances(_ atoms: [Atom]) -> [AtomInstance] {
        let protAtomScale = renderMode.atomRadiusScale
        let ligAtomScale = (ligandRenderMode ?? renderMode).atomRadiusScale
        return atoms.map { atom in
            var flags: Int32 = 0
            if atom.id == selectedAtomIndex { flags |= 1 }
            if selectedResidueAtomIndices.contains(atom.id) { flags |= 2 }
            let atomScale = atom.id < proteinAtomCount ? protAtomScale : ligAtomScale
            return AtomInstance(
                position: atom.position,
                radius: atom.element.vdwRadius * atomScale,
                color: displayColor(of: atom),
                atomIndex: Int32(atom.id),
                flags: flags,
                formalCharge: Int32(atom.formalCharge),
                _pad1: 0
            )
        }
    }

    private func rebuildInstanceBuffers() {
        let atomInstances = makeAtomInstances(currentAtoms)
        atomInstanceCount = atomInstances.count
        if atomInstanceCount > 0 {
            let size = atomInstanceCount * MemoryLayout<AtomInstance>.stride
            // Allocate a fresh immutable buffer on each update so in-flight GPU frames
            // never race with CPU overwrites on shared memory.
            let buf = device.makeBuffer(bytes: atomInstances, length: size, options: .storageModeShared)
            buf?.label = "AtomInstances"
            atomInstanceBuffer = buf
            atomInstanceCapacity = atomInstanceCount
        } else {
            atomInstanceBuffer = nil
            atomInstanceCapacity = 0
        }

        guard renderMode.bondRadiusScale > 0 || (ligandRenderMode ?? renderMode).bondRadiusScale > 0 else {
            bondInstanceCount = 0
            return
        }

        let bondInstances = makeBondInstances(atoms: currentAtoms, bonds: currentBonds)
        bondInstanceCount = bondInstances.count
        if bondInstanceCount > 0 {
            let size = bondInstanceCount * MemoryLayout<BondInstance>.stride
            let buf = device.makeBuffer(bytes: bondInstances, length: size, options: .storageModeShared)
            buf?.label = "BondInstances"
            bondInstanceBuffer = buf
            bondInstanceCapacity = bondInstanceCount
        } else {
            bondInstanceBuffer = nil
            bondInstanceCapacity = 0
        }
    }

    /// Cylinder instances for `bonds` (indices into `atoms`) in the current render modes and colours.
    private func makeBondInstances(atoms: [Atom], bonds: [Bond]) -> [BondInstance] {
        let protBondScale = renderMode.bondRadiusScale
        let ligBondScale = (ligandRenderMode ?? renderMode).bondRadiusScale
        var bondInstances: [BondInstance] = []
        bondInstances.reserveCapacity(bonds.count * 2) // headroom for double/triple bonds

        for bond in bonds {
            guard bond.atomIndex1 < atoms.count,
                  bond.atomIndex2 < atoms.count else { continue }

            let a1 = atoms[bond.atomIndex1]
            let a2 = atoms[bond.atomIndex2]

            let cA = displayColor(of: a1)
            let cB = displayColor(of: a2)

            // Use ligand scale if either atom is a ligand atom
            let isLigandBond = a1.id >= proteinAtomCount || a2.id >= proteinAtomCount
            let bondScale = isLigandBond ? ligBondScale : protBondScale
            if bondScale <= 0 { continue }

            switch bond.order {
            case .single:
                let r = bond.order.displayRadius * bondScale
                bondInstances.append(BondInstance(
                    positionA: a1.position, radiusA: r,
                    positionB: a2.position, radiusB: r,
                    colorA: cA, colorB: cB
                ))

            case .aromatic:
                // Solid cylinder + thinner parallel cylinder ("1.5 bond")
                let bondVec = a2.position - a1.position
                let bondLen = simd_length(bondVec)
                let r = BondOrder.single.displayRadius * bondScale
                let rThin = r * 0.55  // thinner secondary cylinder
                guard bondLen > 0.01 else {
                    bondInstances.append(BondInstance(
                        positionA: a1.position, radiusA: r,
                        positionB: a2.position, radiusB: r,
                        colorA: cA, colorB: cB
                    ))
                    continue
                }
                let bondDir = bondVec / bondLen
                let ref: SIMD3<Float> = abs(bondDir.y) < 0.99
                    ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
                let perp = simd_normalize(simd_cross(bondDir, ref))
                let separation: Float = r * 1.3

                // Primary solid cylinder (offset slightly)
                let offA = perp * (-separation * 0.5)
                bondInstances.append(BondInstance(
                    positionA: a1.position + offA, radiusA: r,
                    positionB: a2.position + offA, radiusB: r,
                    colorA: cA, colorB: cB
                ))
                // Secondary thinner cylinder (aromatic partial bond)
                let offB = perp * (separation * 0.5)
                bondInstances.append(BondInstance(
                    positionA: a1.position + offB, radiusA: rThin,
                    positionB: a2.position + offB, radiusB: rThin,
                    colorA: cA, colorB: cB
                ))

            case .double:
                // Two parallel cylinders offset perpendicular to the bond axis
                let bondVec = a2.position - a1.position
                let bondLen = simd_length(bondVec)
                let r = bond.order.displayRadius * bondScale
                guard bondLen > 0.01 else {
                    bondInstances.append(BondInstance(
                        positionA: a1.position, radiusA: r,
                        positionB: a2.position, radiusB: r,
                        colorA: cA, colorB: cB
                    ))
                    continue
                }
                let bondDir = bondVec / bondLen
                let ref: SIMD3<Float> = abs(bondDir.y) < 0.99
                    ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
                let perp = simd_normalize(simd_cross(bondDir, ref))
                let separation: Float = r * 1.4  // gap between cylinder centers

                for sign: Float in [-1.0, 1.0] {
                    let off = perp * (sign * separation * 0.5)
                    bondInstances.append(BondInstance(
                        positionA: a1.position + off, radiusA: r,
                        positionB: a2.position + off, radiusB: r,
                        colorA: cA, colorB: cB
                    ))
                }

            case .triple:
                // Three parallel cylinders: one centered, two offset
                let bondVec = a2.position - a1.position
                let bondLen = simd_length(bondVec)
                let r = bond.order.displayRadius * bondScale
                guard bondLen > 0.01 else {
                    bondInstances.append(BondInstance(
                        positionA: a1.position, radiusA: r,
                        positionB: a2.position, radiusB: r,
                        colorA: cA, colorB: cB
                    ))
                    continue
                }
                let bondDir = bondVec / bondLen
                let ref: SIMD3<Float> = abs(bondDir.y) < 0.99
                    ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
                let perp = simd_normalize(simd_cross(bondDir, ref))
                let separation: Float = r * 1.5  // gap from center to outer cylinder

                // Center cylinder
                bondInstances.append(BondInstance(
                    positionA: a1.position, radiusA: r,
                    positionB: a2.position, radiusB: r,
                    colorA: cA, colorB: cB
                ))
                // Two outer cylinders
                for sign: Float in [-1.0, 1.0] {
                    let off = perp * (sign * separation)
                    bondInstances.append(BondInstance(
                        positionA: a1.position + off, radiusA: r,
                        positionB: a2.position + off, radiusB: r,
                        colorA: cA, colorB: cB
                    ))
                }
            }
        }

        return bondInstances
    }

    // MARK: - Reusable GPU Buffer Upload

    /// Allocates a fresh immutable shared `MTLBuffer` populated with `elements`.
    /// Because Metal command buffers retain referenced buffers until GPU completion,
    /// replacing the buffer reference eliminates CPU–GPU data races across in-flight frames.
    private func uploadReusableBuffer<T>(
        _ buffer: inout MTLBuffer?,
        from elements: [T],
        label: String
    ) {
        guard !elements.isEmpty else { return }
        let byteCount = elements.count * MemoryLayout<T>.stride
        let fresh: MTLBuffer? = elements.withUnsafeBytes { raw in
            guard let src = raw.baseAddress else { return nil }
            return device.makeBuffer(bytes: src, length: byteCount, options: .storageModeShared)
        }
        fresh?.label = label
        buffer = fresh
    }

    // MARK: - Ribbon Mesh

    func updateRibbonMesh(vertices: [RibbonVertex], indices: [UInt32]) {
        guard !vertices.isEmpty, !indices.isEmpty else {
            ribbonIndexCount = 0
            setNeedsRedraw()
            return
        }

        uploadReusableBuffer(&ribbonVertexBuffer, from: vertices, label: "RibbonVertices")
        uploadReusableBuffer(&ribbonIndexBuffer, from: indices, label: "RibbonIndices")

        ribbonIndexCount = indices.count
        setNeedsRedraw()
    }

    func updateRibbonCAControlPoints(_ points: [(position: SIMD3<Float>, atomID: Int)]) {
        ribbonCAControlPoints = points
        ribbonCAPositions = points.map(\.position)
    }

    func clearRibbonMesh() {
        ribbonVertexBuffer = nil
        ribbonIndexBuffer = nil
        ribbonIndexCount = 0
        ribbonCAControlPoints = []
        ribbonCAPositions = []
        setNeedsRedraw()
    }

    // MARK: - Interaction Lines

    func updateInteractionLines(_ interactions: [MolecularInteraction]) {
        guard !interactions.isEmpty else {
            interactionLineCount = 0
            setNeedsRedraw()
            return
        }

        let lines: [InteractionLineVertex] = interactions.map { inter in
            InteractionLineVertex(
                positionA: inter.ligandPosition,
                positionB: inter.proteinPosition,
                color: inter.type.color,
                dashLength: 0.15,
                interactionType: Int32(inter.type.rawValue),
                _pad0: 0, _pad1: 0
            )
        }

        interactionLineCount = lines.count
        uploadReusableBuffer(&interactionLineBuffer, from: lines, label: "InteractionLines")
        setNeedsRedraw()
    }

    func clearInteractionLines() {
        interactionLineCount = 0
        setNeedsRedraw()
    }

    // MARK: - Constraint Indicators

    /// Render pharmacophore constraints as colored lines from source atom to target position.
    /// Uses the same InteractionLineVertex pipeline but with solid lines (dashLength = 0).
    func updateConstraintIndicators(_ constraints: [PharmacophoreConstraintDef], protein: [Atom], ligand: [Atom]) {
        guard !constraints.isEmpty else {
            constraintIndicatorBuffer = nil
            constraintIndicatorCount = 0
            setNeedsRedraw()
            return
        }

        var lines: [InteractionLineVertex] = []
        for constraint in constraints where constraint.isEnabled {
            let color = constraint.interactionType.color
            // Draw a line from the source atom to each target position
            let sourcePos: SIMD3<Float>?
            if let index = constraint.proteinAtomIndex, protein.indices.contains(index) {
                sourcePos = protein[index].position
            } else if let index = constraint.ligandAtomIndex, ligand.indices.contains(index) {
                sourcePos = ligand[index].position
            } else {
                sourcePos = nil
            }

            for targetPos in constraint.targetPositions {
                guard let sourcePos, sourcePos != targetPos else {
                    // A spatial target without a source needs a visible marker, not a zero-length line.
                    for axis in 0..<3 {
                        var arm = SIMD3<Float>.zero
                        arm[axis] = 0.45
                        lines.append(InteractionLineVertex(
                            positionA: targetPos - arm, positionB: targetPos + arm,
                            color: color, dashLength: 0,
                            interactionType: Int32(constraint.interactionType.gpuType), _pad0: 0, _pad1: 0))
                    }
                    continue
                }
                lines.append(InteractionLineVertex(
                    positionA: sourcePos,
                    positionB: targetPos,
                    color: color,
                    dashLength: constraint.strength.isHard ? 0.0 : 0.1,  // solid for hard, dashed for soft
                    interactionType: Int32(constraint.interactionType.gpuType),
                    _pad0: 0, _pad1: 0
                ))
            }
        }

        constraintIndicatorCount = lines.count
        if !lines.isEmpty {
            uploadReusableBuffer(&constraintIndicatorBuffer, from: lines, label: "ConstraintIndicators")
        }
        setNeedsRedraw()
    }

    func clearConstraintIndicators() {
        constraintIndicatorCount = 0
        setNeedsRedraw()
    }

    // MARK: - 3D Exit-Vector Arrows (Lead Opt 1B)

    /// Render 3D exit-vector arrows (shaft + 2-segment arrowhead) from replaceable ligand atoms
    /// pointing into the receptor pocket, colored by clearance class / BUPA proximity / selection.
    func updateExitVectorIndicators(_ sites: [ExitVectorSite], selectedAtoms: Set<Int>) {
        let visible = sites.filter { $0.clearanceClass != .blocked || selectedAtoms.contains($0.id) }
        guard !visible.isEmpty else {
            exitVectorBuffer = nil
            exitVectorLineCount = 0
            setNeedsRedraw()
            return
        }

        var lines: [InteractionLineVertex] = []
        lines.reserveCapacity(visible.count * 3)

        for site in visible {
            let isSelected = selectedAtoms.contains(site.id)
            let len = max(1.1, min(3.4, site.clearanceAngstrom * 0.55))
            let start = site.origin + site.direction * 0.45
            let tip = start + site.direction * len

            let color: SIMD4<Float>
            if isSelected {
                color = SIMD4<Float>(0.10, 0.85, 1.00, 1.0) // bright cyan (targeted)
            } else if site.nearbyProteinBUPA != nil {
                color = SIMD4<Float>(0.90, 0.35, 0.95, 1.0) // magenta (BUPA-facing polar opportunity)
            } else if site.clearanceClass == .open {
                color = SIMD4<Float>(0.18, 0.86, 0.46, 1.0) // emerald green (open ≥ 3.8 Å)
            } else {
                color = SIMD4<Float>(0.95, 0.72, 0.18, 1.0) // amber (tight 2.2–3.8 Å)
            }

            // Shaft
            lines.append(InteractionLineVertex(
                positionA: start, positionB: tip,
                color: color, dashLength: 0.0, interactionType: 0, _pad0: 0, _pad1: 0
            ))

            // 2-segment arrowhead barbs
            let ref: SIMD3<Float> = abs(site.direction.y) < 0.9 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)
            let ortho = simd_normalize(simd_cross(site.direction, ref))
            let headLen: Float = 0.42
            let headWidth: Float = 0.24
            let barbA = tip - site.direction * headLen + ortho * headWidth
            let barbB = tip - site.direction * headLen - ortho * headWidth
            lines.append(InteractionLineVertex(
                positionA: tip, positionB: barbA,
                color: color, dashLength: 0.0, interactionType: 0, _pad0: 0, _pad1: 0
            ))
            lines.append(InteractionLineVertex(
                positionA: tip, positionB: barbB,
                color: color, dashLength: 0.0, interactionType: 0, _pad0: 0, _pad1: 0
            ))
        }

        exitVectorLineCount = lines.count
        uploadReusableBuffer(&exitVectorBuffer, from: lines, label: "ExitVectorArrows")
        setNeedsRedraw()
    }

    func clearExitVectorIndicators() {
        exitVectorBuffer = nil
        exitVectorLineCount = 0
        setNeedsRedraw()
    }

    // MARK: - Ghost Ligand Pose (translucent docking preview)

    /// Update the ghost ligand overlay with a docked pose.
    /// Rendered as translucent spheres/bonds so the original ligand position is preserved.
    func updateGhostPose(atoms: [Atom], bonds: [Bond]) {
        guard !atoms.isEmpty else { clearGhostPose(); return }

        let ghostAlpha: Float = 1.0
        let atomScale: Float = RenderMode.ballAndStick.atomRadiusScale

        let atomInstances: [AtomInstance] = atoms.map { atom in
            var color = atom.element.color
            color.w = ghostAlpha
            return AtomInstance(
                position: atom.position,
                radius: atom.element.vdwRadius * atomScale,
                color: color,
                atomIndex: Int32(atom.id),
                flags: 0,
                formalCharge: Int32(atom.formalCharge), _pad1: 0
            )
        }

        ghostAtomCount = atomInstances.count
        uploadReusableBuffer(&ghostAtomBuffer, from: atomInstances, label: "GhostAtomInstances")

        let bondScale = RenderMode.ballAndStick.bondRadiusScale
        var bondInstances: [BondInstance] = []
        bondInstances.reserveCapacity(bonds.count * 2)

        for bond in bonds {
            guard bond.atomIndex1 < atoms.count, bond.atomIndex2 < atoms.count else { continue }
            let a1 = atoms[bond.atomIndex1]
            let a2 = atoms[bond.atomIndex2]
            var c1 = a1.element.color; c1.w = ghostAlpha
            var c2 = a2.element.color; c2.w = ghostAlpha
            let r = bond.order.displayRadius * bondScale

            switch bond.order {
            case .single, .aromatic:
                bondInstances.append(BondInstance(
                    positionA: a1.position, radiusA: r,
                    positionB: a2.position, radiusB: r,
                    colorA: c1, colorB: c2
                ))
            case .double:
                let bondVec = a2.position - a1.position
                let bondLen = simd_length(bondVec)
                guard bondLen > 0.01 else {
                    bondInstances.append(BondInstance(
                        positionA: a1.position, radiusA: r,
                        positionB: a2.position, radiusB: r,
                        colorA: c1, colorB: c2
                    ))
                    continue
                }
                let bondDir = bondVec / bondLen
                let ref: SIMD3<Float> = abs(bondDir.y) < 0.99
                    ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
                let perp = simd_normalize(simd_cross(bondDir, ref))
                let sep: Float = r * 1.4
                for sign: Float in [-1.0, 1.0] {
                    let off = perp * (sign * sep * 0.5)
                    bondInstances.append(BondInstance(
                        positionA: a1.position + off, radiusA: r,
                        positionB: a2.position + off, radiusB: r,
                        colorA: c1, colorB: c2
                    ))
                }
            case .triple:
                let bondVec = a2.position - a1.position
                let bondLen = simd_length(bondVec)
                guard bondLen > 0.01 else {
                    bondInstances.append(BondInstance(
                        positionA: a1.position, radiusA: r,
                        positionB: a2.position, radiusB: r,
                        colorA: c1, colorB: c2
                    ))
                    continue
                }
                let bondDir = bondVec / bondLen
                let ref: SIMD3<Float> = abs(bondDir.y) < 0.99
                    ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
                let perp = simd_normalize(simd_cross(bondDir, ref))
                let sep: Float = r * 1.5
                bondInstances.append(BondInstance(
                    positionA: a1.position, radiusA: r,
                    positionB: a2.position, radiusB: r,
                    colorA: c1, colorB: c2
                ))
                for sign: Float in [-1.0, 1.0] {
                    let off = perp * (sign * sep)
                    bondInstances.append(BondInstance(
                        positionA: a1.position + off, radiusA: r,
                        positionB: a2.position + off, radiusB: r,
                        colorA: c1, colorB: c2
                    ))
                }
            }
        }

        ghostBondCount = bondInstances.count
        if ghostBondCount > 0 {
            uploadReusableBuffer(&ghostBondBuffer, from: bondInstances, label: "GhostBondInstances")
        }
        setNeedsRedraw()
    }

    func clearGhostPose() {
        ghostAtomCount = 0
        ghostBondCount = 0
        setNeedsRedraw()
    }

    // MARK: - Grid Box Wireframe

    func updateGridBox(center: SIMD3<Float>, halfSize: SIMD3<Float>, color: SIMD4<Float>) {
        let c = center
        let h = halfSize
        let corners = [
            c + SIMD3<Float>(-h.x, -h.y, -h.z),
            c + SIMD3<Float>( h.x, -h.y, -h.z),
            c + SIMD3<Float>( h.x,  h.y, -h.z),
            c + SIMD3<Float>(-h.x,  h.y, -h.z),
            c + SIMD3<Float>(-h.x, -h.y,  h.z),
            c + SIMD3<Float>( h.x, -h.y,  h.z),
            c + SIMD3<Float>( h.x,  h.y,  h.z),
            c + SIMD3<Float>(-h.x,  h.y,  h.z)
        ]
        let edges: [(Int, Int)] = [
            (0,1),(1,2),(2,3),(3,0),  // bottom face
            (4,5),(5,6),(6,7),(7,4),  // top face
            (0,4),(1,5),(2,6),(3,7)   // vertical edges
        ]

        var vertices: [GridBoxVertex] = []
        vertices.reserveCapacity(24)
        for (a, b) in edges {
            vertices.append(GridBoxVertex(position: corners[a], color: color))
            vertices.append(GridBoxVertex(position: corners[b], color: color))
        }

        gridBoxVertexCount = vertices.count
        uploadReusableBuffer(&gridBoxVertexBuffer, from: vertices, label: "GridBoxVertices")
        setNeedsRedraw()
    }

    func clearGridBox() {
        gridBoxVertexCount = 0
        setNeedsRedraw()
    }

    // MARK: - Molecular Surface

    func updateSurfaceMesh(_ result: SurfaceResult) {
        surfaceVertexBuffer = result.vertexBuffer
        surfaceIndexBuffer = result.indexBuffer
        surfaceIndexCount = result.indexCount
        setNeedsRedraw()
    }

    func clearSurfaceMesh() {
        surfaceVertexBuffer = nil
        surfaceIndexBuffer = nil
        surfaceIndexCount = 0
        setNeedsRedraw()
    }

    // MARK: - Draw

    func draw(in view: MTKView) {
        guard !isRenderingSuspended else { return }
        // Wait for a frame slot (triple-buffered)
        frameSemaphore.wait()

        let now = CACurrentMediaTime()
        camera.update(at: now)
        let motion = stepMotion(at: now)

        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let descriptor = view.currentRenderPassDescriptor
        else {
            frameSemaphore.signal()
            return
        }

        // Signal semaphore when GPU finishes this frame
        commandBuffer.addCompletedHandler { [semaphore = frameSemaphore] _ in
            semaphore.signal()
        }

        // MSAA: resolve directly to drawable without writing the 4x MSAA tile back to DRAM
        // (Apple Silicon TBDR: avoids ~95 MB/frame wasted writeback on Retina displays).
        descriptor.colorAttachments[0].storeAction = view.sampleCount > 1 ? .multisampleResolve : .store
        descriptor.depthAttachment.storeAction = .dontCare
        let viewportSize = SIMD2<Float>(Float(view.drawableSize.width), Float(view.drawableSize.height))
        guard encodeScene(into: commandBuffer, descriptor: descriptor, viewportSize: viewportSize, motion: motion) else {
            // Commit the empty buffer so its completion handler returns the frame slot;
            // otherwise three consecutive failures would deadlock the main thread on wait().
            commandBuffer.commit()
            return
        }

        if let drawable = view.currentDrawable {
            commandBuffer.present(drawable)
        }
        commandBuffer.commit()

        // Drive active camera/reveal transitions via a vsync-paced CADisplayLink while keeping
        // MTKView paused/on-demand (toggling MTKView.isPaused inside draw() is unreliable on macOS).
        if camera.isAnimating || isMotionRunning {
            startAnimationDisplayLinkIfNeeded()
        } else {
            stopAnimationDisplayLink()
        }
    }

    /// Encodes one frame of the scene into `descriptor`'s attachments (on screen or offscreen).
    /// The caller owns the frame slot and commits `commandBuffer`; returns false when no encoder
    /// could be created.
    private func encodeScene(into commandBuffer: MTLCommandBuffer,
                             descriptor: MTLRenderPassDescriptor,
                             viewportSize: SIMD2<Float>,
                             motion: FrameMotion) -> Bool {
        // Rotate uniform buffer index
        currentUniformBufferIndex = (currentUniformBufferIndex + 1) % Self.maxFramesInFlight
        let uniformBuffer = uniformBuffers[currentUniformBufferIndex]

        descriptor.colorAttachments[0].loadAction = .clear
        let clearColor: MTLClearColor
        if backgroundOpacity <= 0.01 {
            clearColor = themeMode == 1
                ? MTLClearColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0)
                : MTLClearColor(red: 0.0, green: 0.0, blue: 0.0, alpha: 1.0)
        } else {
            clearColor = themeMode == 1
                ? MTLClearColor(red: 0.96, green: 0.96, blue: 0.98, alpha: 1.0)
                : MTLClearColor(red: 0.08, green: 0.09, blue: 0.12, alpha: 1.0)
        }
        descriptor.colorAttachments[0].clearColor = clearColor

        // Update uniforms into the current ring buffer slot
        var uniforms = makeUniforms(viewportSize: viewportSize, motion: motion)
        uniformBuffer.contents().copyMemory(from: &uniforms, byteCount: MemoryLayout<Uniforms>.stride)

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
            return false
        }
        // The cull mode stays at the encoder's default, none: ribbons and surfaces are
        // two-sided, and culling back faces would drop every impostor quad.

        // 1. Background gradient (skip fullscreen quad when clearColor is already exact plain bg)
        if backgroundOpacity > 0.01 {
            encoder.setRenderPipelineState(backgroundPipeline)
            encoder.setDepthStencilState(depthStateDisabled)
            encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        }

        // 2. Opaque Ribbon first (standard mesh without fragment depth writes -> populates depth
        //    buffer with full TBDR HSR before heavy ray-traced atom/bond impostors run).
        if ribbonIndexCount > 0, let vertBuf = ribbonVertexBuffer, let idxBuf = ribbonIndexBuffer {
            encoder.setRenderPipelineState(enableClipping ? ribbonClippedPipeline : ribbonPipeline)
            encoder.setDepthStencilState(depthStateReadWrite)
            encoder.setVertexBuffer(vertBuf, offset: 0, index: Int(BufferIndexVertices.rawValue))
            encoder.setVertexBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.drawIndexedPrimitives(
                type: .triangle,
                indexCount: ribbonIndexCount,
                indexType: .uint32,
                indexBuffer: idxBuf,
                indexBufferOffset: 0
            )
        }

        // 3. Atoms (impostor spheres)
        if atomInstanceCount > 0, let atomBuf = atomInstanceBuffer {
            encoder.setRenderPipelineState(atomPipeline)
            encoder.setDepthStencilState(depthStateReadWrite)
            encoder.setVertexBuffer(atomBuf, offset: 0, index: Int(BufferIndexInstances.rawValue))
            encoder.setVertexBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: atomInstanceCount)
        }

        // 4. Bonds (impostor cylinders — 14-vertex closed bounding box strip)
        if bondInstanceCount > 0, let bondBuf = bondInstanceBuffer {
            encoder.setRenderPipelineState(bondPipeline)
            encoder.setDepthStencilState(depthStateReadWrite)
            encoder.setVertexBuffer(bondBuf, offset: 0, index: Int(BufferIndexInstances.rawValue))
            encoder.setVertexBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 14, instanceCount: bondInstanceCount)
        }

        // 4b. Live docking ligand — rendered as standard opaque ball-and-stick
        //     BEFORE translucent surface so it participates in depth buffer normally
        //     and translucent surfaces blend on top of it correctly.
        if ghostAtomCount > 0, let ghostAtomBuf = ghostAtomBuffer {
            encoder.setRenderPipelineState(atomPipeline)
            encoder.setDepthStencilState(depthStateReadWrite)
            encoder.setVertexBuffer(ghostAtomBuf, offset: 0, index: Int(BufferIndexInstances.rawValue))
            encoder.setVertexBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: ghostAtomCount)
        }
        if ghostBondCount > 0, let ghostBondBuf = ghostBondBuffer {
            encoder.setRenderPipelineState(bondPipeline)
            encoder.setDepthStencilState(depthStateReadWrite)
            encoder.setVertexBuffer(ghostBondBuf, offset: 0, index: Int(BufferIndexInstances.rawValue))
            encoder.setVertexBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 14, instanceCount: ghostBondCount)
        }

        // 5. Interaction lines (dashed billboard quads, between ligand and protein atoms)
        // Show when the ligand is visible (post-docking) OR when the ghost pose is active (live docking)
        if interactionLineCount > 0, let lineBuf = interactionLineBuffer, (ligandVisible || ghostAtomCount > 0) {
            encoder.setRenderPipelineState(interactionLinePipeline)
            encoder.setDepthStencilState(depthStateReadOnly)
            encoder.setVertexBuffer(lineBuf, offset: 0, index: Int(BufferIndexInstances.rawValue))
            encoder.setVertexBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: interactionLineCount)
        }

        // 5b. Constraint indicators (same pipeline as interaction lines)
        if constraintIndicatorCount > 0, let cstBuf = constraintIndicatorBuffer {
            encoder.setRenderPipelineState(interactionLinePipeline)
            encoder.setDepthStencilState(depthStateReadOnly)
            encoder.setVertexBuffer(cstBuf, offset: 0, index: Int(BufferIndexInstances.rawValue))
            encoder.setVertexBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: constraintIndicatorCount)
        }

        // 5c. 3D Exit-vector arrows (Lead Opt 1B)
        if exitVectorLineCount > 0, let evBuf = exitVectorBuffer {
            encoder.setRenderPipelineState(interactionLinePipeline)
            encoder.setDepthStencilState(depthStateReadOnly)
            encoder.setVertexBuffer(evBuf, offset: 0, index: Int(BufferIndexInstances.rawValue))
            encoder.setVertexBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: exitVectorLineCount)
        }

        // 6. Grid box wireframe (docking pocket visualization — thick quads)
        if gridBoxVertexCount > 0, let boxBuf = gridBoxVertexBuffer {
            encoder.setRenderPipelineState(gridBoxPipeline)
            encoder.setDepthStencilState(depthStateReadOnly)
            encoder.setVertexBuffer(boxBuf, offset: 0, index: Int(BufferIndexVertices.rawValue))
            encoder.setVertexBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            // 6 vertices per edge (2 triangles), gridBoxVertexCount/2 edges
            let edgeCount = gridBoxVertexCount / 2
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: edgeCount * 6)
        }

        // 7. Molecular surface (triangle mesh from marching cubes)
        // Use a two-pass depth pre-pass when translucent to eliminate order-dependent popping/double-blending.
        if surfaceIndexCount > 0, let vertBuf = surfaceVertexBuffer, let idxBuf = surfaceIndexBuffer {
            let effectiveOpacity = surfaceOpacity * motion.surfaceReveal
            encoder.setVertexBuffer(vertBuf, offset: 0, index: Int(BufferIndexVertices.rawValue))
            encoder.setVertexBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: Int(BufferIndexUniforms.rawValue))
            if effectiveOpacity < 0.99 {
                encoder.setRenderPipelineState(enableClipping ? surfaceDepthOnlyClippedPipeline : surfaceDepthOnlyPipeline)
                encoder.setDepthStencilState(depthStateReadWrite)
                encoder.drawIndexedPrimitives(
                    type: .triangle,
                    indexCount: surfaceIndexCount,
                    indexType: .uint32,
                    indexBuffer: idxBuf,
                    indexBufferOffset: 0
                )
                encoder.setRenderPipelineState(enableClipping ? surfaceClippedPipeline : surfacePipeline)
                encoder.setDepthStencilState(depthStateSurfaceColor)
                encoder.drawIndexedPrimitives(
                    type: .triangle,
                    indexCount: surfaceIndexCount,
                    indexType: .uint32,
                    indexBuffer: idxBuf,
                    indexBufferOffset: 0
                )
            } else {
                encoder.setRenderPipelineState(enableClipping ? surfaceClippedPipeline : surfacePipeline)
                encoder.setDepthStencilState(depthStateReadWrite)
                encoder.drawIndexedPrimitives(
                    type: .triangle,
                    indexCount: surfaceIndexCount,
                    indexType: .uint32,
                    indexBuffer: idxBuf,
                    indexBufferOffset: 0
                )
            }
        }

        encoder.endEncoding()
        return true
    }

    // MARK: - Offscreen Snapshot

    /// Largest snapshot edge in pixels (Metal's 2D texture limit on Apple silicon).
    static let maxSnapshotSide = 16384

    /// Captures the current viewport at 1× point resolution (capped at 1600 px) for the
    /// blurred fast-docking backdrop before suspending live Metal rendering.
    func captureViewportSnapshot() -> CGImage? {
        guard let view = mtkView else { return nil }
        let rawWidth = view.bounds.width
        let rawHeight = view.bounds.height
        guard rawWidth >= 1, rawHeight >= 1 else { return nil }
        let maxEdge: CGFloat = 1600
        let scale = min(1.0, maxEdge / max(rawWidth, rawHeight))
        let width = max(1, Int((rawWidth * scale).rounded()))
        let height = max(1, Int((rawHeight * scale).rounded()))
        return snapshot(width: width, height: height)
    }

    /// Renders the current scene, from the current camera, offscreen at `width`×`height` pixels
    /// (same MSAA and shading as the viewport) and returns it as an sRGB image. Used by the
    /// console's `view snapshot`; works without a window. Nil when the size is out of range or
    /// the GPU resources cannot be created.
    func snapshot(width: Int, height: Int) -> CGImage? {
        let sides = 1...Self.maxSnapshotSide
        guard sides.contains(width), sides.contains(height) else { return nil }

        let resolveDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: colorPixelFormat, width: width, height: height, mipmapped: false)
        resolveDescriptor.usage = .renderTarget
        resolveDescriptor.storageMode = .shared
        guard let resolved = device.makeTexture(descriptor: resolveDescriptor) else { return nil }

        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: depthPixelFormat, width: width, height: height, mipmapped: false)
        depthDescriptor.usage = .renderTarget
        depthDescriptor.storageMode = .private
        depthDescriptor.textureType = sampleCount > 1 ? .type2DMultisample : .type2D
        depthDescriptor.sampleCount = sampleCount
        guard let depth = device.makeTexture(descriptor: depthDescriptor) else { return nil }

        let pass = MTLRenderPassDescriptor()
        if sampleCount > 1 {
            let msaaDescriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: colorPixelFormat, width: width, height: height, mipmapped: false)
            msaaDescriptor.usage = .renderTarget
            msaaDescriptor.storageMode = .private
            msaaDescriptor.textureType = .type2DMultisample
            msaaDescriptor.sampleCount = sampleCount
            guard let msaa = device.makeTexture(descriptor: msaaDescriptor) else { return nil }
            pass.colorAttachments[0].texture = msaa
            pass.colorAttachments[0].resolveTexture = resolved
            pass.colorAttachments[0].storeAction = .multisampleResolve
        } else {
            pass.colorAttachments[0].texture = resolved
            pass.colorAttachments[0].storeAction = .store
        }
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1.0
        pass.depthAttachment.storeAction = .dontCare

        frameSemaphore.wait()
        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            frameSemaphore.signal()
            return nil
        }
        commandBuffer.addCompletedHandler { [semaphore = frameSemaphore] _ in
            semaphore.signal()
        }
        // A snapshot shows the scene at rest: the camera where it is heading, no transition midway.
        camera.settle()
        // The snapshot's aspect ratio applies to this frame only; the viewport keeps its own.
        let viewportAspect = camera.aspectRatio
        let encoded = encodeScene(into: commandBuffer, descriptor: pass,
                                  viewportSize: SIMD2<Float>(Float(width), Float(height)),
                                  motion: .settled)
        camera.aspectRatio = viewportAspect
        commandBuffer.commit()
        guard encoded else { return nil }
        commandBuffer.waitUntilCompleted()
        guard commandBuffer.status == .completed else { return nil }

        let bytesPerRow = width * 4
        var pixels = [UInt8](repeating: 0, count: bytesPerRow * height)
        pixels.withUnsafeMutableBytes { buffer in
            resolved.getBytes(buffer.baseAddress!, bytesPerRow: bytesPerRow,
                              from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        }
        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
              let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        return CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        )
    }

    /// A renderer that is not attached to any window, configured like the viewport
    /// (BGRA8, 32-bit depth, 4× MSAA). Headless runs use it for `view snapshot`.
    static func makeWindowless() -> Renderer? {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        let view = MTKView(frame: CGRect(x: 0, y: 0, width: 800, height: 600), device: device)
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.sampleCount = 4
        return Renderer(mtkView: view)
    }

    private func makeUniforms(viewportSize: SIMD2<Float>, motion: FrameMotion) -> Uniforms {
        if viewportSize.x > 0, viewportSize.y > 0 {
            camera.aspectRatio = viewportSize.x / viewportSize.y
        }

        var uniforms = Uniforms()
        uniforms.modelMatrix = Mat4.identity
        uniforms.viewMatrix = camera.viewMatrix
        uniforms.projectionMatrix = camera.projectionMatrix
        uniforms.normalMatrix = Mat4.normalMatrix(camera.viewMatrix)
        uniforms.cameraPosition = camera.eyePosition
        // Pre-transform directional light into view space once per frame
        // (avoids a 4x4 matrix multiply + normalize in every fragment shader pixel).
        let worldLightDir = simd_normalize(SIMD3<Float>(0.5, 1.0, 0.8))
        let viewLight4 = uniforms.viewMatrix * SIMD4<Float>(worldLightDir.x, worldLightDir.y, worldLightDir.z, 0.0)
        uniforms.lightDirection = simd_normalize(SIMD3<Float>(viewLight4.x, viewLight4.y, viewLight4.z))
        uniforms.lightColor = SIMD3<Float>(1.0, 0.98, 0.95)
        uniforms.ambientIntensity = 0.18
        uniforms.selectionFlash = motion.selectionFlash
        uniforms.selectedAtomIndex = Int32(selectedAtomIndex)
        uniforms.atomRadiusScale = renderMode.atomRadiusScale
        uniforms.bondRadiusScale = renderMode.bondRadiusScale
        uniforms.lightingMode = lightingMode
        if enableClipping {
            // Anchor slab on the explicit slabCenter (set when focusing a pocket)
            // or fall back to the camera's look-at point so the slab is always
            // anchored to whatever the user is looking at — independent of any
            // pocket selection. This makes thickness/offset sliders meaningful
            // even when no pocket is set.
            let center = slabCenter ?? camera.target
            let viewPos = camera.viewMatrix * SIMD4<Float>(center.x, center.y, center.z, 1.0)
            let centerZ = -viewPos.z  // camera looks down -Z, so negate
            let offsetCenterZ = centerZ + slabOffset
            uniforms.clipNearZ = max(offsetCenterZ - slabHalfThickness, 0.1)
            uniforms.clipFarZ = offsetCenterZ + slabHalfThickness
            uniforms.enableClipping = 1
        } else {
            uniforms.enableClipping = 0
        }
        uniforms.themeMode = themeMode
        uniforms.backgroundOpacity = backgroundOpacity
        // Never exactly 0: the surface shader reads that as "use the per-vertex alpha".
        uniforms.surfaceOpacity = max(surfaceOpacity * motion.surfaceReveal, 0.001)
        uniforms.gridLineWidth = gridLineWidth
        uniforms.ribbonReveal = motion.ribbonReveal
        uniforms.viewportSize = viewportSize

        if depthCueing, let scene = sceneBounds {
            // From the view centre, so whatever the camera looks at stays crisp, to the far
            // side of the scene (or of the clipping slab). Close up, it completes within one
            // camera distance instead, so the walls of a pocket still read against its floor.
            let start = camera.distance
            let sceneCenterInView = uniforms.viewMatrix * SIMD4<Float>(scene.center, 1)
            var end = -sceneCenterInView.z + scene.radius
            if enableClipping { end = min(end, uniforms.clipFarZ) }
            let span = max(min(end - start, start), Self.depthCueMinSpan)
            uniforms.depthCueStart = start
            uniforms.depthCueInvSpan = 1 / span
            uniforms.depthCueStrength = Self.depthCueStrength
        }

        return uniforms
    }

    /// Share of their brightness the farthest atoms lose: enough to read depth, little enough
    /// that they stay solid and keep their colour.
    private static let depthCueStrength: Float = 0.25
    /// The cue never completes over less depth than this (Å), so a target near the back of
    /// the scene does not darken abruptly.
    private static let depthCueMinSpan: Float = 8

    // MARK: - Atom Picking (GPU object-ID buffer)

    /// Pick an atom by rendering atom IDs to an off-screen R32Uint texture and
    /// reading back the pixel at the click location. O(1) on the CPU, pixel-perfect.
    func pickAtom(at screenPoint: SIMD2<Float>, viewportSize: SIMD2<Float>) -> Int? {
        guard atomInstanceCount > 0, let atomBuf = atomInstanceBuffer else { return nil }

        let width = Int(viewportSize.x)
        let height = Int(viewportSize.y)
        guard width > 0, height > 0 else { return nil }

        let px = Int(screenPoint.x)
        let py = Int(screenPoint.y)
        guard px >= 0, px < width, py >= 0, py < height else { return nil }

        // Recreate pick textures if viewport size changed
        if width != pickTextureWidth || height != pickTextureHeight {
            rebuildPickTextures(width: width, height: height)
        }
        guard let pickTex = pickTexture, let pickDepthTex = pickDepthTexture else { return nil }

        // Render atom IDs into the pick texture (non-MSAA, single pass, on-demand)
        let passDesc = MTLRenderPassDescriptor()
        passDesc.colorAttachments[0].texture = pickTex
        passDesc.colorAttachments[0].loadAction = .clear
        passDesc.colorAttachments[0].storeAction = .store
        passDesc.colorAttachments[0].clearColor = MTLClearColor(red: Double(0xFFFFFFFF), green: 0, blue: 0, alpha: 0)
        passDesc.depthAttachment.texture = pickDepthTex
        passDesc.depthAttachment.loadAction = .clear
        passDesc.depthAttachment.storeAction = .dontCare
        passDesc.depthAttachment.clearDepth = 1.0

        guard let cmdBuf = commandQueue.makeCommandBuffer(),
              let encoder = cmdBuf.makeRenderCommandEncoder(descriptor: passDesc)
        else { return nil }

        encoder.setRenderPipelineState(pickPipeline)
        encoder.setDepthStencilState(depthStateReadWrite)
        // Only the clicked pixel is read back: restrict rasterization to it so the
        // ray-sphere fragment work is O(atoms covering 1 px) instead of full-screen.
        encoder.setScissorRect(MTLScissorRect(x: px, y: py, width: 1, height: 1))
        // The camera or viewport may have changed since the last frame. Do not write to
        // a frame buffer that the GPU may still be reading.
        var pickUniforms = makeUniforms(viewportSize: viewportSize, motion: .settled)
        encoder.setVertexBuffer(atomBuf, offset: 0, index: Int(BufferIndexInstances.rawValue))
        encoder.setVertexBytes(&pickUniforms, length: MemoryLayout<Uniforms>.stride, index: Int(BufferIndexUniforms.rawValue))
        encoder.setFragmentBytes(&pickUniforms, length: MemoryLayout<Uniforms>.stride, index: Int(BufferIndexUniforms.rawValue))
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: atomInstanceCount)
        encoder.endEncoding()

        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()

        // Read back the single pixel at the click location
        var pixelValue: UInt32 = 0xFFFFFFFF
        pickTex.getBytes(&pixelValue,
                         bytesPerRow: width * MemoryLayout<UInt32>.stride,
                         from: MTLRegion(origin: MTLOrigin(x: px, y: py, z: 0),
                                         size: MTLSize(width: 1, height: 1, depth: 1)),
                         mipmapLevel: 0)

        // 0xFFFFFFFF = background (no hit)
        guard pixelValue != 0xFFFFFFFF else { return nil }
        return Int(pixelValue)
    }

    /// Create or resize the off-screen pick textures.
    private func rebuildPickTextures(width: Int, height: Int) {
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Uint, width: width, height: height, mipmapped: false)
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared
        pickTexture = device.makeTexture(descriptor: colorDesc)
        pickTexture?.label = "PickBuffer"

        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
        depthDesc.usage = .renderTarget
        depthDesc.storageMode = .private
        pickDepthTexture = device.makeTexture(descriptor: depthDesc)
        pickDepthTexture?.label = "PickDepth"

        pickTextureWidth = width
        pickTextureHeight = height
    }

    // MARK: - Ribbon Residue Picking (via CA control points)

    /// Active view-space depth range [minDepth, maxDepth] matching the shader's near/far and Z-slab clipping.
    private func activeViewDepthRange() -> (minDepth: Float, maxDepth: Float) {
        if enableClipping {
            let center = slabCenter ?? camera.target
            let viewPos = camera.viewMatrix * SIMD4<Float>(center.x, center.y, center.z, 1.0)
            let offsetCenterZ = -viewPos.z + slabOffset
            return (max(offsetCenterZ - slabHalfThickness, camera.nearPlane), offsetCenterZ + slabHalfThickness)
        }
        return (camera.nearPlane, camera.farPlane)
    }

    private func viewMatrixZRow() -> [Float] {
        let vm = camera.viewMatrix
        return [vm.columns.0.z, vm.columns.1.z, vm.columns.2.z, vm.columns.3.z]
    }

    /// Pick a residue in ribbon mode by testing against CA atom positions (respecting Z-slab clipping).
    /// Returns the original protein atom ID of the nearest CA atom, or nil.
    func pickRibbonResidue(at screenPoint: SIMD2<Float>, viewportSize: SIMD2<Float>) -> Int? {
        guard !ribbonCAPositions.isEmpty else { return nil }
        let (rayOrigin, rayDir) = camera.screenToWorldRay(screenPoint: screenPoint, viewportSize: viewportSize)
        let hitRadius: Float = 2.0
        let (minD, maxD) = activeViewDepthRange()
        let vzRow = viewMatrixZRow()

        let idx: Int32 = ribbonCAPositions.withUnsafeBytes { raw in
            guard let ptr = raw.bindMemory(to: Float.self).baseAddress else { return -1 }
            return vzRow.withUnsafeBufferPointer { vzPtr in
                druse_neon_ray_spheres_closest_clipped(
                    ptr, 4, ribbonCAPositions.count,
                    rayOrigin.x, rayOrigin.y, rayOrigin.z,
                    rayDir.x, rayDir.y, rayDir.z,
                    hitRadius,
                    vzPtr.baseAddress,
                    minD, maxD
                )
            }
        }
        return idx >= 0 ? ribbonCAControlPoints[Int(idx)].atomID : nil
    }

    // MARK: - World to Screen Projection

    /// Find all atom IDs whose screen projection falls within a given rectangle (respecting Z-slab & frustum).
    /// `rectMin` and `rectMax` are in screen-space pixel coordinates.
    /// In ribbon mode, also includes CA control points so backbone residues
    /// can be box-selected even though their atoms aren't in the live buffer.
    func atomsInRect(rectMin: SIMD2<Float>, rectMax: SIMD2<Float>, viewportSize: SIMD2<Float>) -> [Int] {
        var result: [Int] = []
        let viewProj = camera.projectionMatrix * camera.viewMatrix
        let (minD, maxD) = activeViewDepthRange()
        let vzRow = viewMatrixZRow()
        var vpMat: [Float] = [
            viewProj.columns.0.x, viewProj.columns.0.y, viewProj.columns.0.z, viewProj.columns.0.w,
            viewProj.columns.1.x, viewProj.columns.1.y, viewProj.columns.1.z, viewProj.columns.1.w,
            viewProj.columns.2.x, viewProj.columns.2.y, viewProj.columns.2.z, viewProj.columns.2.w,
            viewProj.columns.3.x, viewProj.columns.3.y, viewProj.columns.3.z, viewProj.columns.3.w
        ]

        if !currentAtomPositions.isEmpty {
            var hitIdx = [Int32](repeating: 0, count: currentAtomPositions.count)
            let nHits = currentAtomPositions.withUnsafeBytes { raw in
                vpMat.withUnsafeBufferPointer { mPtr in
                    vzRow.withUnsafeBufferPointer { vzPtr in
                        hitIdx.withUnsafeMutableBufferPointer { outPtr in
                            druse_neon_points_in_rect_clipped(
                                raw.bindMemory(to: Float.self).baseAddress, 4, currentAtomPositions.count,
                                mPtr.baseAddress, vzPtr.baseAddress, minD, maxD,
                                viewportSize.x, viewportSize.y,
                                rectMin.x, rectMin.y, rectMax.x, rectMax.y,
                                outPtr.baseAddress
                            )
                        }
                    }
                }
            }
            result.reserveCapacity(nHits + ribbonCAPositions.count)
            for k in 0..<nHits {
                result.append(currentAtoms[Int(hitIdx[k])].id)
            }
        }

        if !ribbonCAPositions.isEmpty {
            var hitIdx = [Int32](repeating: 0, count: ribbonCAPositions.count)
            let nHits = ribbonCAPositions.withUnsafeBytes { raw in
                vpMat.withUnsafeBufferPointer { mPtr in
                    vzRow.withUnsafeBufferPointer { vzPtr in
                        hitIdx.withUnsafeMutableBufferPointer { outPtr in
                            druse_neon_points_in_rect_clipped(
                                raw.bindMemory(to: Float.self).baseAddress, 4, ribbonCAPositions.count,
                                mPtr.baseAddress, vzPtr.baseAddress, minD, maxD,
                                viewportSize.x, viewportSize.y,
                                rectMin.x, rectMin.y, rectMax.x, rectMax.y,
                                outPtr.baseAddress
                            )
                        }
                    }
                }
            }
            for k in 0..<nHits {
                result.append(ribbonCAControlPoints[Int(hitIdx[k])].atomID)
            }
        }
        return result
    }

    // MARK: - Fit Camera

    // `animated` flies the camera there when motion is allowed. Framing asked for by the user
    // on a scene already on screen is animated; framing content that was just loaded is not.

    func fitToContent(animated: Bool = false) {
        guard let scene = sceneBounds else { return }
        camera.fitToSphere(center: scene.center, radius: max(scene.radius, 2.0), animated: animated && allowsMotion)
        setNeedsRedraw()
    }

    /// Fit camera to a specific set of world-space positions (e.g., a selection).
    /// `keepingOrientation` moves and zooms without turning the view.
    func fitToPositions(_ positions: [SIMD3<Float>], keepingOrientation: Bool = false, animated: Bool = false) {
        guard !positions.isEmpty else { return }
        let c = centroid(positions)
        let r = boundingRadius(positions: positions, center: c)
        camera.fitToSphere(center: c, radius: max(r, 2.0), keepingOrientation: keepingOrientation,
                           animated: animated && allowsMotion)
        setNeedsRedraw()
    }

    /// Re-centre the camera on a point without turning or zooming.
    func focusOnPoint(_ point: SIMD3<Float>) {
        camera.focusOnPoint(point, animated: allowsMotion)
        setNeedsRedraw()
    }

    /// Focus camera on a pocket and set Z-clipping slab to frame it.
    /// Stores pocket center in object space so slab stays correct when zooming.
    func focusOnPocket(center: SIMD3<Float>, halfExtent: SIMD3<Float>) {
        let pocketRadius = max(halfExtent.x, max(halfExtent.y, halfExtent.z))
        let camDist = camera.fitToSphere(center: center, radius: max(pocketRadius + 4.0, 6.0), animated: allowsMotion)

        // Store object-space pocket center for zoom-invariant slab clipping
        slabCenter = center
        slabHalfThickness = pocketRadius + 6.0
        slabOffset = 0.0

        // Also update legacy clip values for backward compat / fallback
        clipNearZ = max(camDist - slabHalfThickness, 0.5)
        clipFarZ = camDist + slabHalfThickness
    }
}

/// A one-shot ramp from 0 to 1 over a fixed duration on the wall clock, eased in and out.
/// The viewport draws on demand, so a ramp also says whether it still needs frames.
private struct TimedRamp {
    let duration: CFTimeInterval
    private var start: CFTimeInterval?

    init(duration: CFTimeInterval) {
        self.duration = duration
    }

    var isRunning: Bool { start != nil }

    mutating func begin() {
        start = CACurrentMediaTime()
    }

    /// Eased progress at `now`, or nil when idle. Reports 1 once, then goes idle.
    mutating func progress(at now: CFTimeInterval) -> Float? {
        guard let start else { return nil }
        let t = Float(min(max((now - start) / duration, 0), 1))
        if t >= 1 { self.start = nil }
        return t * t * (3 - 2 * t)
    }
}
