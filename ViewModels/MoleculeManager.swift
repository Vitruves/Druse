// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

/// Molecule loading, preparation, and editing state extracted from AppViewModel.
/// `@Observable` reference type so SwiftUI tracks access per leaf property.
@Observable
final class MoleculeManager {
    /// Notified when `surfaceMolecule` identity changes (protein or fallback ligand replaced).
    @ObservationIgnored var onSurfaceMoleculeChanged: (() -> Void)?

    // Molecules
    var protein: Molecule? {
        didSet {
            if (oldValue ?? ligand) !== (protein ?? ligand) {
                onSurfaceMoleculeChanged?()
            }
        }
    }
    var ligand: Molecule? {
        didSet {
            if (protein ?? oldValue) !== (protein ?? ligand) {
                onSurfaceMoleculeChanged?()
            }
        }
    }

    /// Show the receptor surface in a complex, or the ligand's surface in a ligand-only scene.
    var surfaceMolecule: Molecule? { protein ?? ligand }

    // Preparation state
    var preparationReport: ProteinPreparation.PreparationReport?
    var protonationPH: Float = 7.4
    var isMinimizing: Bool = false
    /// Tracks whether the user has actively run any preparation step (not just loaded a protein).
    var proteinPrepared: Bool = false

    // Raw PDB content (cached for C++ protein prep)
    var rawPDBContent: String?

    // Bridging waters: residue keys (chainID_seq) the user chose to retain
    var keptWaterKeys: Set<String> = []
    var pocketWaterRadius: Float = 5.0  // Å around pocket center for auto-retention
}
