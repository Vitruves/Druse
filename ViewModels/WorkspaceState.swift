// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import MetalKit

/// UI/rendering/selection/surface state extracted from AppViewModel.
/// `@Observable` reference type so SwiftUI tracks access per leaf property rather than
/// invalidating every view when an unrelated workspace field changes.
@Observable
final class WorkspaceState {
    // Render state
    var renderMode: RenderMode = .ballAndStick
    var showHydrogens: Bool = true
    var showProtein: Bool = true
    var showLigand: Bool = true
    var hiddenChainIDs: Set<String> = []
    var useDirectionalLighting: Bool = false
    /// Dim geometry behind the view centre, so the far side of the scene recedes.
    var depthCueing: Bool = true

    /// Which residue side chains to show as ball-and-stick in ribbon mode.
    var sideChainDisplay: SideChainDisplay = .none

    /// Uniform protein coloring: when set, all protein atoms use this color
    /// so the ligand "pops" visually in the binding site.
    var uniformProteinColor: SIMD3<Float>? = nil

    /// A nil override follows the global scheme, including gold in Ligand Focus.
    var ligandCarbonColor: SIMD3<Float>? = nil
    var effectiveLigandCarbonColor: SIMD3<Float>? {
        ligandCarbonColor ?? colorScheme.ligandCarbon
    }
    static let cpkCarbon = SIMD3(Element.C.color.x, Element.C.color.y, Element.C.color.z)
    static let focusGold = SIMD3<Float>(0.85, 0.78, 0.20)

    /// Predefined color schemes
    enum MoleculeColorScheme: String, CaseIterable {
        case element = "Element (CPK)"
        case ligandFocus = "Ligand Focus"   // yellow carbons, gray protein
        case chainColored = "Chain Colored"

        var proteinColor: SIMD3<Float>? {
            switch self {
            case .element: return nil
            case .ligandFocus: return SIMD3<Float>(0.65, 0.65, 0.65) // light gray
            case .chainColored: return nil
            }
        }
        var ligandCarbon: SIMD3<Float>? {
            switch self {
            case .element: return nil
            case .ligandFocus: return WorkspaceState.focusGold
            case .chainColored: return nil
            }
        }

        /// 10-color palette for per-chain coloring (wraps for >10 chains).
        static let chainPalette: [SIMD3<Float>] = [
            SIMD3<Float>(0.35, 0.55, 0.85),  // blue
            SIMD3<Float>(0.85, 0.40, 0.40),  // red
            SIMD3<Float>(0.40, 0.75, 0.45),  // green
            SIMD3<Float>(0.80, 0.65, 0.30),  // gold
            SIMD3<Float>(0.65, 0.40, 0.80),  // purple
            SIMD3<Float>(0.30, 0.75, 0.75),  // teal
            SIMD3<Float>(0.85, 0.55, 0.30),  // orange
            SIMD3<Float>(0.65, 0.65, 0.65),  // gray
            SIMD3<Float>(0.80, 0.45, 0.65),  // pink
            SIMD3<Float>(0.50, 0.70, 0.35),  // lime
        ]
    }
    var colorScheme: MoleculeColorScheme = .element

    // Z-slab clipping
    var enableClipping: Bool = false
    var clipNearZ: Float = 0
    var clipFarZ: Float = 100

    // Object-space slab clipping (zoom-invariant)
    var slabThickness: Float = 20
    var slabOffset: Float = 0

    // Molecular surface
    var showSurface: Bool = false
    var surfaceType: SurfaceFieldType = .connolly
    var surfaceColorMode: SurfaceColorMode = .uniform
    var surfaceOpacity: Float = 0.85
    var surfaceProbeRadius: Float = 1.4  // Å — water probe radius (1.4 default, increase for ligand-accessible view)
    var surfaceGridSpacing: Float = 0.5  // Å — finer = more detail but slower
    var isGeneratingSurface: Bool = false
    var surfaceGenerator: SurfaceGenerator?
    var surfaceLegend: SurfaceLegend?

    // Background
    var backgroundOpacity: Float = 1.0   // 0 = fully transparent gradient → white, 1 = normal

    // Grid box
    var gridLineWidth: Float = 2.5       // screen-space pixels
    var gridColor: SIMD4<Float> = SIMD4<Float>(0.2, 1.0, 0.4, 0.8)

    /// Per-chain display color mode. Default = `.chainDefault` (palette color).
    enum ChainColorMode: Equatable {
        case cpk           // element colors (C=gray, N=blue, O=red, S=yellow)
        case chainDefault  // chain palette color (distinct per chain)
        case custom        // user-chosen uniform color (stored in chainColorOverrides)
    }
    var chainColorModes: [String: ChainColorMode] = [:]

    // Per-chain custom color overrides (chain ID → SIMD3 RGB)
    // Only used when chainColorModes[id] == .custom
    var chainColorOverrides: [String: SIMD3<Float>] = [:]

    /// Scope of a chain/ligand color override: paint all atoms uniformly,
    /// or only carbons (heteroatoms keep CPK colors). Matches PyMOL/ChimeraX
    /// "color carbons by chain" convention.
    enum ChainColorScope: Equatable {
        case carbonsOnly
        case allAtoms
    }
    /// Per-chain coloring scope. Missing entry = `.carbonsOnly` (default).
    var chainColorScopes: [String: ChainColorScope] = [:]
    /// Whether the ligand color override applies only to carbons (default true).
    var ligandColorCarbonsOnly: Bool = true

    /// Ligand render mode override: allows ligand to render differently from the global protein mode.
    /// nil = follow global renderMode, otherwise uses this specific mode for the ligand.
    var ligandRenderMode: RenderMode? = nil

    /// Effective ligand mode used by the renderer and UI.
    /// In ribbon mode, ligand defaults to ball-and-stick instead of inheriting ribbon.
    var effectiveLigandRenderMode: RenderMode {
        ligandRenderMode ?? (renderMode == .ribbon ? .ballAndStick : renderMode)
    }

    // Selection
    enum SelectionMode: String, CaseIterable, Sendable {
        case atom = "Atom"
        case residue = "Residue"
    }
    var selectionMode: SelectionMode = .residue
    var selectedAtomIndex: Int? = nil
    var selectedAtomIndices: Set<Int> = []
    var selectedResidueIndices: Set<Int> = []
    var hiddenAtomIndices: Set<Int> = []

    // Residue subsets (user-defined groups)
    var residueSubsets: [ResidueSubset] = []

    // Ligand conformers (synced from database when available)
    struct Conformer {
        var atoms: [Atom]
        var bonds: [Bond]
        var energy: Double
    }
    var ligandConformers: [Conformer] = []
    var activeConformerIndex: Int = 0

    // Pharmacophore constraint sheet
    var showingConstraintSheet: Bool = false
    var constraintSheetContext: ConstraintSheetContext?

    // Status
    var statusMessage: String = "Ready"

    /// Navigation request from view models to ContentView. Bumped to ask
    /// the pipeline tab to switch (e.g. "Optimize" jumps to Lead Opt).
    var requestedTab: SidebarTab? = nil
    var requestedTabToken: Int = 0

    /// `.druse` scripts opened from outside the app (`open -a Druse script.druse`), waiting for
    /// the terminal to run them in order.
    var pendingScripts: [URL] = []

    // Loading state
    var isLoading: Bool = false
    var loadingMessage: String = ""

    // Search state
    var searchResults: [PDBSearchResult] = []
    var isSearching: Bool = false
}
