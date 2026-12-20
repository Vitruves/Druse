// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Feature Type

/// Types of pharmacophore features, mapping to both RDKit detection families
/// and the existing ConstraintInteractionType for GPU enforcement.
enum PharmacophoreFeatureType: String, CaseIterable, Sendable {
    case donor = "H-Bond Donor"
    case acceptor = "H-Bond Acceptor"
    case hydrophobic = "Hydrophobic"
    case aromatic = "Aromatic"
    case positiveIonizable = "Positive Ionizable"
    case negativeIonizable = "Negative Ionizable"

    /// Map from C enum DrusePharmacophoreType
    init?(cType: Int32) {
        switch cType {
        case 0: self = .donor
        case 1: self = .acceptor
        case 2: self = .hydrophobic
        case 3: self = .aromatic
        case 4: self = .positiveIonizable
        case 5: self = .negativeIonizable
        default: return nil
        }
    }

    /// Convert to ConstraintInteractionType for GPU enforcement
    var constraintInteractionType: ConstraintInteractionType {
        switch self {
        case .donor:             return .hbondDonor
        case .acceptor:          return .hbondAcceptor
        case .hydrophobic:       return .hydrophobic
        case .aromatic:          return .piStacking
        case .positiveIonizable: return .saltBridge
        case .negativeIonizable: return .saltBridge
        }
    }

    var icon: String {
        switch self {
        case .donor:             return "arrow.up.right.circle"
        case .acceptor:          return "arrow.down.left.circle"
        case .hydrophobic:       return "drop.circle"
        case .aromatic:          return "circle.hexagongrid"
        case .positiveIonizable: return "plus.circle"
        case .negativeIonizable: return "minus.circle"
        }
    }

    var color: SIMD4<Float> {
        switch self {
        case .donor:             return SIMD4<Float>(1.0, 0.6, 0.1, 1.0)   // orange
        case .acceptor:          return SIMD4<Float>(0.1, 0.8, 0.9, 1.0)   // cyan
        case .hydrophobic:       return SIMD4<Float>(0.6, 0.6, 0.2, 1.0)   // olive
        case .aromatic:          return SIMD4<Float>(0.6, 0.3, 0.9, 1.0)   // purple
        case .positiveIonizable: return SIMD4<Float>(0.2, 0.4, 1.0, 1.0)   // blue
        case .negativeIonizable: return SIMD4<Float>(0.9, 0.2, 0.2, 1.0)   // red
        }
    }
}
