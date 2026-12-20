// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
@preconcurrency import CoreML
import simd

// MARK: - ADMET Prediction

/// Multi-model ADMET prediction using CoreML.
/// Each property has its own lightweight GNN model.
@MainActor
final class ADMETPredictor {

    struct ADMETResult: Sendable {
        var logP: Float?
        var logD74: Float?
        var aqueousSolubility: Float?     // log S
        var cyp2d6Inhibition: Float?      // probability
        var cyp3a4Inhibition: Float?      // probability
        var hergLiability: Float?         // probability
        var bbbPermeability: Float?       // probability
        var metabolicStability: Float?    // probability of being stable
        var lipinski: Bool = false
        var veber: Bool = false
        var drugLikeness: Float = 0       // 0-1 composite score
    }

    private var models: [String: MLModel] = [:]

    /// Load all ADMET models from bundle.
    func loadModels() {
        let modelNames = [
            "ADMET_LogP", "ADMET_LogD", "ADMET_Solubility",
            "ADMET_CYP2D6", "ADMET_CYP3A4", "ADMET_hERG",
            "ADMET_BBB", "ADMET_MetabolicStability"
        ]

        let config = MLModelConfiguration()
        config.computeUnits = .all

        for name in modelNames {
            if let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") {
                do {
                    models[name] = try MLModel(contentsOf: url, configuration: config)
                } catch {
                    ActivityLog.shared.warn("[ADMET] Failed to load \(name): \(error)", category: .system)
                }
            }
        }

        if !models.isEmpty {
            ActivityLog.shared.info("[ADMET] Loaded \(models.count) ADMET models", category: .system)
        }
    }

    /// Whether any ADMET models are available.
    var isAvailable: Bool { !models.isEmpty }

    /// Predict ADMET properties from SMILES (uses RDKit descriptors as fallback).
    func predict(smiles: String) async -> ADMETResult {
        var result = ADMETResult()
        let activeModels = self.models

        // Compute RDKit descriptors and Morgan fingerprint ONCE off the main actor.
        let needsFP = !activeModels.isEmpty
        let (desc, fp) = await Task.detached(priority: .userInitiated) { () -> (LigandDescriptors?, [Float]) in
            let d = RDKitBridge.computeDescriptors(smiles: smiles)
            let bits = needsFP ? RDKitBridge.morganFingerprint(smiles: smiles, radius: 2, nBits: 2048) : []
            return (d, bits)
        }.value

        if let d = desc {
            result.lipinski = d.lipinski
            result.veber = d.veber

            // Composite drug-likeness score
            var score: Float = 0
            if d.molecularWeight <= 500 { score += 0.2 }
            if d.logP <= 5.0 && d.logP >= -1.0 { score += 0.2 }
            if d.hbd <= 5 { score += 0.15 }
            if d.hba <= 10 { score += 0.15 }
            if d.rotatableBonds <= 10 { score += 0.15 }
            if d.tpsa >= 20 && d.tpsa <= 140 { score += 0.15 }
            result.drugLikeness = score

            // Use computed LogP as fallback
            result.logP = d.logP
        }

        // Run all loaded ADMET CoreML models concurrently using direct float32 dataPointer writes.
        guard !activeModels.isEmpty, !fp.isEmpty else {
            return result
        }

        let predictions = await withTaskGroup(of: (String, Float?).self) { group in
            for (name, model) in activeModels {
                group.addTask {
                    let val = await Self.runSingleOutput(model: model, fingerprint: fp, smiles: smiles)
                    return (name, val)
                }
            }
            var map = [String: Float]()
            for await (name, val) in group {
                if let val { map[name] = val }
            }
            return map
        }

        if let v = predictions["ADMET_LogP"]               { result.logP = v }
        if let v = predictions["ADMET_LogD"]               { result.logD74 = v }
        if let v = predictions["ADMET_Solubility"]         { result.aqueousSolubility = v }
        if let v = predictions["ADMET_CYP2D6"]             { result.cyp2d6Inhibition = v }
        if let v = predictions["ADMET_CYP3A4"]             { result.cyp3a4Inhibition = v }
        if let v = predictions["ADMET_hERG"]               { result.hergLiability = v }
        if let v = predictions["ADMET_BBB"]                { result.bbbPermeability = v }
        if let v = predictions["ADMET_MetabolicStability"] { result.metabolicStability = v }

        return result
    }

    /// Run a single-output ML model with precomputed 2048-bit Morgan fingerprint via direct dataPointer copy.
    private nonisolated static func runSingleOutput(model: MLModel, fingerprint fp: [Float], smiles: String) async -> Float? {
        do {
            let fpArray = try MLMultiArray(shape: [1, 2048], dataType: .float32)
            let dst = fpArray.dataPointer.bindMemory(to: Float.self, capacity: 2048)
            let count = min(fp.count, 2048)
            fp.withUnsafeBufferPointer { src in
                if let base = src.baseAddress {
                    dst.update(from: base, count: count)
                }
            }
            if count < 2048 {
                for i in count..<2048 { dst[i] = 0 }
            }

            let provider = try MLDictionaryFeatureProvider(dictionary: ["fingerprint": fpArray])
            let result = try await model.prediction(from: provider)

            if let output = result.featureValue(for: "output")?.multiArrayValue {
                return output[0].floatValue
            }
        } catch {
            // Non-fatal per-model inference error
        }
        return nil
    }
}

// MARK: - Pocket Detector CoreML Inference

/// 3D U-Net pocket detector (v4 Residual SE-UNet3D with 14-channel trilinear voxelization,
/// multi-tile sliding window for large proteins, and probability-weighted clustering;
/// retains backward compatibility with legacy 10-channel v3 models).
@MainActor
final class PocketDetectorInference {

    private var model: MLModel?
    private var isLoaded = false
    private var pocketThreshold: Float = 0.40  // overridden from model metadata
    private var peakThreshold: Float = 0.50    // v5 center-heatmap 3D NMS peak threshold
    private var peakNmsAng: Float = 9.0        // v5 3D NMS minimum peak separation (Å)
    private var rankGamma: Float = 1.0         // v5 peak confidence exponent
    private var modelVersion: Int = 3
    private var gridSize: Int = 64
    private var nChannels: Int = 10
    private var nOutputs: Int = 1
    private var resolution: Float = 1.0  // Angstroms per voxel

    // Kyte-Doolittle hydrophobicity scale (normalized by /4.5, matching training)
    private nonisolated static let hydrophobicity: [String: Float] = [
        "ALA":  1.8 / 4.5, "ARG": -4.5 / 4.5, "ASN": -3.5 / 4.5, "ASP": -3.5 / 4.5,
        "CYS":  2.5 / 4.5, "GLU": -3.5 / 4.5, "GLN": -3.5 / 4.5, "GLY": -0.4 / 4.5,
        "HIS": -3.2 / 4.5, "ILE":  4.5 / 4.5, "LEU":  3.8 / 4.5, "LYS": -3.9 / 4.5,
        "MET":  1.9 / 4.5, "PHE":  2.8 / 4.5, "PRO": -1.6 / 4.5, "SER": -0.8 / 4.5,
        "THR": -0.7 / 4.5, "TRP": -0.9 / 4.5, "TYR": -1.3 / 4.5, "VAL":  4.2 / 4.5,
    ]

    // Legacy v3 partial charges at pH 7.4
    private nonisolated static let partialCharges: [String: [String: Float]] = [
        "ASP": ["OD1": -0.5, "OD2": -0.5],
        "GLU": ["OE1": -0.5, "OE2": -0.5],
        "LYS": ["NZ": 1.0],
        "ARG": ["NH1": 0.33, "NH2": 0.33, "NE": 0.33],
        "HIS": ["ND1": 0.25, "NE2": 0.25],
    ]

    // v4 fallback pH 7.4 positive/negative charge magnitudes (scaled /2.0, matching training)
    private nonisolated static let fallbackPosCharges: [String: [String: Float]] = [
        "LYS": ["NZ": 0.50],
        "ARG": ["NH1": 0.167, "NH2": 0.167, "NE": 0.167],
        "HIS": ["ND1": 0.125, "NE2": 0.125],
    ]
    private nonisolated static let fallbackNegCharges: [String: [String: Float]] = [
        "ASP": ["OD1": 0.25, "OD2": 0.25],
        "GLU": ["OE1": 0.25, "OE2": 0.25],
    ]

    private nonisolated static let waterResidues: Set<String> = ["HOH", "WAT", "DOD", "H2O"]
    private nonisolated static let cappingResidues: Set<String> = ["ACE", "NME"]
    private nonisolated static let backboneAtoms: Set<String> = ["N", "CA", "C", "O", "OXT"]
    private nonisolated static let metalElements: Set<Element> = [
        .Na, .K, .Mg, .Ca, .Zn, .Fe, .Mn, .Co, .Ni, .Cu,
    ]
    private nonisolated static let metalDefaultCharges: [String: Int] = [
        "NA": 1, "K": 1, "CU1": 1,
        "MG": 2, "CA": 2, "ZN": 2, "FE": 2, "MN": 2, "CO": 2, "NI": 2, "CU": 2,
        "FE2": 2, "MG2": 2, "CA2": 2, "ZN2": 2, "MN2": 2, "CO2": 2, "NI2": 2, "CU2": 2,
    ]
    private nonisolated static let aromaticCofactors: Set<String> = [
        "HEM", "HEC", "HEA", "NAD", "NADP", "NDP", "NAI", "FAD", "FMN",
        "ATP", "ADP", "AMP", "GTP", "GDP", "GMP", "PLP", "SAM", "SAH",
    ]

    // Aromatic ring atoms per standard residue (exact match to training)
    private nonisolated static let aromaticAtomSets: [String: Set<String>] = [
        "PHE": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
        "TYR": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
        "TRP": ["CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
        "HIS": ["CG", "ND1", "CD2", "CE1", "NE2"],
    ]

    // H-bond donor atoms (backbone N except PRO, plus side-chain donors)
    private nonisolated static let hbondDonorAtoms: [String: Set<String>] = [
        "SER": ["OG"], "THR": ["OG1"], "TYR": ["OH"], "CYS": ["SG"],
        "ASN": ["ND2"], "GLN": ["NE2"], "TRP": ["NE1"],
        "LYS": ["NZ"], "ARG": ["NH1", "NH2", "NE"], "HIS": ["ND1", "NE2"],
    ]

    // H-bond acceptor atoms (backbone O/OXT, plus side-chain acceptors)
    private nonisolated static let hbondAcceptorAtoms: [String: Set<String>] = [
        "SER": ["OG"], "THR": ["OG1"], "TYR": ["OH"], "CYS": ["SG"],
        "ASN": ["OD1"], "ASP": ["OD1", "OD2"], "GLN": ["OE1"], "GLU": ["OE1", "OE2"],
        "HIS": ["ND1", "NE2"], "MET": ["SD"],
    ]

    /// Load the PocketDetector CoreML model from the app bundle.
    func loadModel() {
        guard let modelURL = Bundle.main.url(forResource: "PocketDetector", withExtension: "mlmodelc") else {
            ActivityLog.shared.warn("[PocketDetector] Model not found in bundle — geometric detection only", category: .system)
            return
        }

        do {
            let config = MLModelConfiguration()
            config.computeUnits = .all
            let loaded = try MLModel(contentsOf: modelURL, configuration: config)
            model = loaded
            isLoaded = true

            // Inspect input & output shapes reliably
            if let shape = loaded.modelDescription.inputDescriptionsByName["voxel_grid"]?.multiArrayConstraint?.shape,
               shape.count == 5 {
                nChannels = shape[1].intValue
                gridSize = shape[2].intValue
            }
            if let outShape = loaded.modelDescription.outputDescriptionsByName["pocket_probability"]?.multiArrayConstraint?.shape,
               outShape.count == 5 {
                nOutputs = outShape[1].intValue
            } else {
                nOutputs = 1
            }

            let meta = loaded.modelDescription.metadata
            if let userMeta = meta[.creatorDefinedKey] as? [String: String] {
                if let verStr = userMeta["model_version"], let v = Int(verStr) {
                    modelVersion = v
                } else {
                    modelVersion = (nChannels >= 16) ? 5 : ((nChannels >= 14) ? 4 : 3)
                }
                if let resStr = userMeta["resolution"], let r = Float(resStr) {
                    resolution = r
                }
                if let threshStr = userMeta["pocket_threshold"], let t = Float(threshStr) {
                    pocketThreshold = (modelVersion >= 4) ? t : max(t, 0.01)
                } else {
                    pocketThreshold = (modelVersion >= 5) ? 0.55 : ((modelVersion >= 4) ? 0.40 : 0.01)
                }
                if let pStr = userMeta["peak_threshold"], let pt = Float(pStr) {
                    peakThreshold = pt
                }
                if let nStr = userMeta["peak_nms_ang"], let na = Float(nStr) {
                    peakNmsAng = na
                }
                if let gStr = userMeta["rank_gamma"], let g = Float(gStr) {
                    rankGamma = g
                }
                if let oStr = userMeta["n_outputs"], let o = Int(oStr) {
                    nOutputs = o
                }
            } else {
                modelVersion = (nChannels >= 16) ? 5 : ((nChannels >= 14) ? 4 : 3)
                if let threshStr = meta[MLModelMetadataKey(rawValue: "pocket_threshold")] as? String,
                   let thresh = Float(threshStr) {
                    pocketThreshold = thresh
                } else {
                    pocketThreshold = (modelVersion >= 4) ? 0.40 : 0.01
                }
            }

            ActivityLog.shared.info(
                "[PocketDetector] v\(modelVersion) loaded (3D U-Net, \(nChannels)ch→\(nOutputs)ch \(gridSize)³ @ \(String(format: "%.2f", resolution))Å, thr=\(String(format: "%.4f", pocketThreshold)))",
                category: .system
            )
        } catch {
            ActivityLog.shared.error("[PocketDetector] Failed to load model: \(error)", category: .system)
        }
    }

    /// Whether the ML model is available.
    var isAvailable: Bool { isLoaded && model != nil }

    /// Detect binding pockets using the 3D U-Net model.
    /// Returns BindingPocket array sorted by druggability, compatible with geometric detection results.
    func detectPockets(protein: Molecule) async -> [BindingPocket] {
        guard let model else {
            ActivityLog.shared.warn("[PocketDetector] detectPockets: model not loaded", category: .dock)
            return []
        }

        let version = modelVersion
        let gs = gridSize
        let ch = nChannels
        let outCh = nOutputs
        let res = resolution
        let threshold = pocketThreshold
        let pThr = peakThreshold
        let pNms = peakNmsAng
        let rGamma = rankGamma
        let residueSnapshot = protein.residues
        let allAtoms = protein.atoms

        if version >= 5 && ch == 16 && outCh >= 2 {
            return await detectPocketsV5(
                model: model,
                allAtoms: allAtoms,
                residues: residueSnapshot,
                gridSize: gs,
                resolution: res,
                cavThreshold: threshold,
                peakThreshold: pThr,
                peakNmsAng: pNms,
                rankGamma: rGamma
            )
        }

        if version >= 4 && ch == 14 {
            return await detectPocketsV4(
                model: model,
                allAtoms: allAtoms,
                residues: residueSnapshot,
                gridSize: gs,
                resolution: res,
                threshold: threshold
            )
        }

        // Legacy v3 10-channel path
        let heavyAtoms = allAtoms.filter { $0.element != .H && !$0.isHetAtom }
        guard heavyAtoms.count >= 10 else {
            ActivityLog.shared.warn("[PocketDetector] detectPockets: too few heavy atoms (\(heavyAtoms.count))", category: .dock)
            return []
        }

        let (voxelGrid, center) = await Task.detached(priority: .userInitiated) {
            Self.voxelizeProteinV3(heavyAtoms: heavyAtoms, gridSize: gs, resolution: res)
        }.value

        do {
            let provider = try MLDictionaryFeatureProvider(dictionary: ["voxel_grid": voxelGrid])
            let result = try await model.prediction(from: provider)
            guard let probGrid = result.featureValue(for: "pocket_probability")?.multiArrayValue else {
                ActivityLog.shared.error("[PocketDetector] Missing 'pocket_probability' in model output", category: .dock)
                return []
            }
            return await Task.detached(priority: .userInitiated) {
                let pocketPoints = Self.extractPocketPointsV3(
                    probGrid: probGrid, center: center, gridSize: gs, resolution: res, threshold: threshold
                )
                guard !pocketPoints.isEmpty else { return [] }
                return Self.clusterIntoPocketsV3(
                    pocketPoints, residues: residueSnapshot, atoms: allAtoms, resolution: res
                )
            }.value
        } catch {
            ActivityLog.shared.warn("[PocketDetector] Inference failed: \(error)", category: .dock)
            return []
        }
    }

    // MARK: - v4 Pipeline (14-Channel Trilinear + Multi-Tile + Probability-Weighted Clustering)

    private func detectPocketsV4(
        model: MLModel,
        allAtoms: [Atom],
        residues: [Residue],
        gridSize gs: Int,
        resolution res: Float,
        threshold: Float
    ) async -> [BindingPocket] {
        let includedAtoms = Self.filterProteinAtomsV4(allAtoms)
        guard includedAtoms.count >= 10 else {
            ActivityLog.shared.warn("[PocketDetector] detectPockets: too few protein atoms (\(includedAtoms.count))", category: .dock)
            return []
        }

        // Precompute atom features and tile centers off the main actor
        let prep = await Task.detached(priority: .userInitiated) { () -> ([SIMD3<Float>], [Float], [SIMD3<Float>]) in
            let positions = includedAtoms.map(\.position)
            let features = Self.computeAtomFeaturesV4(includedAtoms)
            let tiles = Self.computeTileCentersV4(positions: positions)
            return (positions, features, tiles)
        }.value

        let positions = prep.0
        let features = prep.1
        let tileCenters = prep.2

        // Run CoreML inference per tile
        var tileProbs: [[Float]] = []
        tileProbs.reserveCapacity(tileCenters.count)
        let voxCount = gs * gs * gs

        do {
            for tileCenter in tileCenters {
                let voxelGrid = await Task.detached(priority: .userInitiated) {
                    Self.voxelizeTrilinearV4(
                        positions: positions, features: features,
                        center: tileCenter, gridSize: gs, resolution: res
                    )
                }.value

                let provider = try MLDictionaryFeatureProvider(dictionary: ["voxel_grid": voxelGrid])
                let result = try await model.prediction(from: provider)
                guard let probGrid = result.featureValue(for: "pocket_probability")?.multiArrayValue else {
                    ActivityLog.shared.error("[PocketDetector] Missing 'pocket_probability' in model output", category: .dock)
                    return []
                }

                var probs = [Float](repeating: 0, count: voxCount)
                if probGrid.dataType == .float16 {
                    let src = probGrid.dataPointer.bindMemory(to: Float16.self, capacity: voxCount)
                    for i in 0..<voxCount { probs[i] = Float(src[i]) }
                } else {
                    let src = probGrid.dataPointer.bindMemory(to: Float.self, capacity: voxCount)
                    for i in 0..<voxCount { probs[i] = src[i] }
                }
                tileProbs.append(probs)
            }
        } catch {
            ActivityLog.shared.warn("[PocketDetector] Inference failed: \(error)", category: .dock)
            return []
        }

        // Merge tiles, cluster 26-connected components, and rank by ML confidence
        return await Task.detached(priority: .userInitiated) {
            Self.extractAndClusterV4(
                tileProbs: tileProbs,
                tileCenters: tileCenters,
                includedAtoms: includedAtoms,
                allAtoms: allAtoms,
                residues: residues,
                gridSize: gs,
                resolution: res,
                threshold: threshold
            )
        }.value
    }

    /// Filter receptor heavy atoms for v4: standard ATOMs + ACE/NME caps + structural metals +
    /// catalytic cofactors/PTMs. Strictly excludes hydrogens, waters, and unknown HETATM ligands.
    nonisolated static func filterProteinAtomsV4(_ atoms: [Atom]) -> [Atom] {
        atoms.filter { atom in
            guard atom.element != .H else { return false }
            let res = atom.residueName.trimmingCharacters(in: .whitespaces).uppercased()
            if waterResidues.contains(res) { return false }
            if !atom.isHetAtom { return true }
            if cappingResidues.contains(res) { return true }
            if ProteinPreparation.isStructuralMetalIon(atom) { return true }
            if ProteinPreparation.cofactorAndPTMResidueNames.contains(res) { return true }
            return false
        }
    }

    nonisolated private static func normalizeResidue(_ raw: String) -> String {
        switch raw {
        case "HID", "HIE", "HIP", "HSD", "HSE", "HSP": return "HIS"
        case "CYX", "CYM": return "CYS"
        case "ASH": return "ASP"
        case "GLH": return "GLU"
        case "LYN": return "LYS"
        default: return raw
        }
    }

    /// Compute flat [N * 14] per-atom feature array matching train_pocket_v4.py bit-for-bit.
    nonisolated static func computeAtomFeaturesV4(_ atoms: [Atom]) -> [Float] {
        let n = atoms.count
        var feats = [Float](repeating: 0, count: n * 14)
        let hasStdFormalCharge = atoms.contains { !$0.isHetAtom && $0.formalCharge != 0 }

        for i in 0..<n {
            let atom = atoms[i]
            let base = i * 14
            let resRaw = atom.residueName.trimmingCharacters(in: .whitespaces).uppercased()
            let atomName = atom.name.trimmingCharacters(in: .whitespaces).uppercased()
            let res = normalizeResidue(resRaw)

            let isMetal: Bool
            let isCofactor: Bool
            if atom.isHetAtom {
                if cappingResidues.contains(resRaw) {
                    isMetal = false
                    isCofactor = false
                } else if ProteinPreparation.isStructuralMetalIon(atom) {
                    isMetal = true
                    isCofactor = false
                } else if ProteinPreparation.cofactorAndPTMResidueNames.contains(resRaw) {
                    if metalElements.contains(atom.element) {
                        isMetal = true
                        isCofactor = false
                    } else {
                        isMetal = false
                        isCofactor = true
                    }
                } else {
                    isMetal = false
                    isCofactor = false
                }
            } else {
                isMetal = metalElements.contains(atom.element)
                isCofactor = false
            }

            // Ch 0: all_atom
            feats[base + 0] = 1.0
            // Ch 1-4: element
            switch atom.element {
            case .C: feats[base + 1] = 1.0
            case .N: feats[base + 2] = 1.0
            case .O: feats[base + 3] = 1.0
            default:
                if !isMetal { feats[base + 4] = 1.0 }
            }
            // Ch 5: structural metal ion
            if isMetal { feats[base + 5] = 1.0 }
            // Ch 6: cofactor / PTM
            if isCofactor { feats[base + 6] = 1.0 }
            // Ch 7: protein backbone
            if !atom.isHetAtom && backboneAtoms.contains(atomName) {
                feats[base + 7] = 1.0
            }
            // Ch 8: hydrophobicity
            if !atom.isHetAtom {
                feats[base + 8] = hydrophobicity[res] ?? 0.0
            }
            // Ch 9-10: positive & negative charge (respects Druse pH 7.4 formal charges)
            if isMetal {
                let q = atom.formalCharge > 0 ? atom.formalCharge : (metalDefaultCharges[resRaw] ?? 2)
                feats[base + 9] = min(Float(q), 2.0) / 2.0
            } else if hasStdFormalCharge {
                if atom.formalCharge > 0 {
                    feats[base + 9] = min(Float(atom.formalCharge), 2.0) / 2.0
                } else if atom.formalCharge < 0 {
                    feats[base + 10] = min(Float(-atom.formalCharge), 2.0) / 2.0
                }
            } else {
                if !atom.isHetAtom {
                    if let pq = fallbackPosCharges[res]?[atomName] { feats[base + 9] = pq }
                    if let nq = fallbackNegCharges[res]?[atomName] { feats[base + 10] = nq }
                } else if atom.formalCharge != 0 {
                    if atom.formalCharge > 0 {
                        feats[base + 9] = min(Float(atom.formalCharge), 2.0) / 2.0
                    } else {
                        feats[base + 10] = min(Float(-atom.formalCharge), 2.0) / 2.0
                    }
                }
            }
            // Ch 11: aromatic
            if !atom.isHetAtom {
                if aromaticAtomSets[res]?.contains(atomName) == true {
                    feats[base + 11] = 1.0
                }
            } else if isCofactor && (atom.element == .C || atom.element == .N) && aromaticCofactors.contains(resRaw) {
                feats[base + 11] = 0.5
            }
            // Ch 12: H-bond donor
            if !atom.isHetAtom {
                let isBB = (atomName == "N" && res != "PRO")
                let isSC = hbondDonorAtoms[res]?.contains(atomName) == true
                if isBB || isSC {
                    if !(hasStdFormalCharge && atom.formalCharge < 0 && atom.element == .S) {
                        feats[base + 12] = 1.0
                    }
                }
            } else if isCofactor && (atom.element == .N || atom.element == .O) {
                feats[base + 12] = 0.5
            }
            // Ch 13: H-bond acceptor
            if !atom.isHetAtom {
                let isBB = (atomName == "O" || atomName == "OXT")
                let isSC = hbondAcceptorAtoms[res]?.contains(atomName) == true
                if isBB || isSC {
                    feats[base + 13] = 1.0
                }
            } else if isCofactor && (atom.element == .N || atom.element == .O) {
                feats[base + 13] = 1.0
            }
        }
        return feats
    }

    /// Compute overlapping 64³ tile centers covering arbitrarily large proteins (single tile if span ≤ 58 Å).
    nonisolated static func computeTileCentersV4(
        positions: [SIMD3<Float>],
        singleSpan: Float = 58.0,
        stride: Float = 42.0,
        maxTiles: Int = 8
    ) -> [SIMD3<Float>] {
        guard !positions.isEmpty else { return [.zero] }
        var bbMin = positions[0]
        var bbMax = positions[0]
        var sum = SIMD3<Float>.zero
        for p in positions {
            bbMin = simd_min(bbMin, p)
            bbMax = simd_max(bbMax, p)
            sum += p
        }
        let centroid = sum / Float(positions.count)
        let span = bbMax - bbMin
        if max(span.x, max(span.y, span.z)) <= singleSpan {
            return [centroid]
        }

        func axisCoords(minV: Float, maxV: Float, spanV: Float, centV: Float) -> [Float] {
            if spanV <= singleSpan { return [centV] }
            let n = min(3, max(2, Int(ceilf((spanV - 20.0) / stride))))
            let lo = minV + 26.0
            let hi = maxV - 26.0
            if hi <= lo { return [(minV + maxV) * 0.5] }
            return (0..<n).map { i in lo + (hi - lo) * Float(i) / Float(n - 1) }
        }

        let xs = axisCoords(minV: bbMin.x, maxV: bbMax.x, spanV: span.x, centV: centroid.x)
        let ys = axisCoords(minV: bbMin.y, maxV: bbMax.y, spanV: span.y, centV: centroid.y)
        let zs = axisCoords(minV: bbMin.z, maxV: bbMax.z, spanV: span.z, centV: centroid.z)

        var centers: [(SIMD3<Float>, Int)] = []
        for cx in xs {
            for cy in ys {
                for cz in zs {
                    let c = SIMD3<Float>(cx, cy, cz)
                    var count = 0
                    for p in positions {
                        let d = simd_abs(p - c)
                        if d.x <= 32.0 && d.y <= 32.0 && d.z <= 32.0 {
                            count += 1
                        }
                    }
                    if count > 0 {
                        centers.append((c, count))
                    }
                }
            }
        }
        guard !centers.isEmpty else { return [centroid] }
        if centers.count > maxTiles {
            centers.sort { $0.1 > $1.1 }
            centers = Array(centers.prefix(maxTiles))
        }
        return centers.map(\.0)
    }

    /// Trilinearly splat 14-channel atom features onto a [1, 14, G, G, G] Float16 MLMultiArray.
    nonisolated static func voxelizeTrilinearV4(
        positions: [SIMD3<Float>],
        features: [Float],
        center: SIMD3<Float>,
        gridSize gs: Int = 64,
        resolution res: Float = 1.0
    ) -> MLMultiArray {
        let ch = 14
        let strideC = gs * gs * gs
        let strideX = gs * gs
        let strideY = gs
        let half = Float(gs) * res * 0.5
        let invRes = 1.0 / res
        let gsF = Float(gs)

        var accum = [Float](repeating: 0, count: ch * strideC)

        for i in 0..<positions.count {
            let p = positions[i]
            let fx = (p.x - center.x + half) * invRes - 0.5
            let fy = (p.y - center.y + half) * invRes - 0.5
            let fz = (p.z - center.z + half) * invRes - 0.5
            guard fx > -1.0, fx < gsF, fy > -1.0, fy < gsF, fz > -1.0, fz < gsF else { continue }

            let x0 = Int(floorf(fx))
            let y0 = Int(floorf(fy))
            let z0 = Int(floorf(fz))
            let dx = fx - Float(x0)
            let dy = fy - Float(y0)
            let dz = fz - Float(z0)
            let wx0 = 1.0 - dx, wx1 = dx
            let wy0 = 1.0 - dy, wy1 = dy
            let wz0 = 1.0 - dz, wz1 = dz
            let fBase = i * ch

            for ox in 0...1 {
                let ix = x0 + ox
                guard ix >= 0 && ix < gs else { continue }
                let wx = (ox == 0) ? wx0 : wx1
                let ixOff = ix * strideX
                for oy in 0...1 {
                    let iy = y0 + oy
                    guard iy >= 0 && iy < gs else { continue }
                    let wxy = wx * ((oy == 0) ? wy0 : wy1)
                    let ixyOff = ixOff + iy * strideY
                    for oz in 0...1 {
                        let iz = z0 + oz
                        guard iz >= 0 && iz < gs else { continue }
                        let w = wxy * ((oz == 0) ? wz0 : wz1)
                        let sIdx = ixyOff + iz
                        for c in 0..<ch {
                            let fv = features[fBase + c]
                            if fv != 0 {
                                accum[c * strideC + sIdx] += fv * w
                            }
                        }
                    }
                }
            }
        }

        let grid = try! MLMultiArray(
            shape: [1, NSNumber(value: ch), NSNumber(value: gs), NSNumber(value: gs), NSNumber(value: gs)],
            dataType: .float16
        )
        let ptr = grid.dataPointer.bindMemory(to: Float16.self, capacity: ch * strideC)
        for idx in 0..<(ch * strideC) {
            ptr[idx] = Float16(accum[idx])
        }
        return grid
    }

    /// Merge tile probabilities, run 26-connected voxel clustering, compute probability-weighted
    /// centroids, measure geometric cavity properties, and rank by ML confidence.
    nonisolated private static func extractAndClusterV4(
        tileProbs: [[Float]],
        tileCenters: [SIMD3<Float>],
        includedAtoms: [Atom],
        allAtoms: [Atom],
        residues: [Residue],
        gridSize gs: Int,
        resolution res: Float,
        threshold: Float
    ) -> [BindingPocket] {
        guard !tileProbs.isEmpty else { return [] }
        let half = Float(gs) * res * 0.5

        let merged: [Float]
        let dx: Int, dy: Int, dz: Int
        let origin: SIMD3<Float>

        if tileProbs.count == 1 {
            merged = tileProbs[0]
            dx = gs; dy = gs; dz = gs
            origin = tileCenters[0] - SIMD3<Float>(repeating: half)
        } else {
            let origins = tileCenters.map { $0 - SIMD3<Float>(repeating: half) }
            var gMin = origins[0]
            var gMax = origins[0] + SIMD3<Float>(repeating: Float(gs) * res)
            for o in origins {
                gMin = simd_min(gMin, o)
                gMax = simd_max(gMax, o + SIMD3<Float>(repeating: Float(gs) * res))
            }
            origin = SIMD3<Float>(floorf(gMin.x), floorf(gMin.y), floorf(gMin.z))
            let ceilMax = SIMD3<Float>(ceilf(gMax.x), ceilf(gMax.y), ceilf(gMax.z))
            dx = max(gs, Int(ceilMax.x - origin.x))
            dy = max(gs, Int(ceilMax.y - origin.y))
            dz = max(gs, Int(ceilMax.z - origin.z))

            var buf = [Float](repeating: 0, count: dx * dy * dz)
            var taper1d = [Float](repeating: 1.0, count: gs)
            for k in 0..<gs {
                let edgeD = Float(min(k, gs - 1 - k))
                taper1d[k] = min(max((edgeD + 1.0) / 5.0, 0.25), 1.0)
            }

            let mStrideX = dy * dz
            let mStrideY = dz
            let tStrideX = gs * gs
            let tStrideY = gs

            for tIdx in 0..<tileProbs.count {
                let o = origins[tIdx]
                let ox = Int(roundf(o.x - origin.x))
                let oy = Int(roundf(o.y - origin.y))
                let oz = Int(roundf(o.z - origin.z))
                let probs = tileProbs[tIdx]
                for x in 0..<gs {
                    let gx = ox + x
                    guard gx >= 0 && gx < dx else { continue }
                    let tx = taper1d[x]
                    for y in 0..<gs {
                        let gy = oy + y
                        guard gy >= 0 && gy < dy else { continue }
                        let txy = tx * taper1d[y]
                        let mBase = gx * mStrideX + gy * mStrideY + oz
                        let tBase = x * tStrideX + y * tStrideY
                        for z in 0..<gs {
                            let gz = oz + z
                            guard gz >= 0 && gz < dz else { continue }
                            let val = probs[tBase + z] * txy * taper1d[z]
                            if val > buf[mBase + z] {
                                buf[mBase + z] = val
                            }
                        }
                    }
                }
            }
            merged = buf
        }

        // Find max prob and apply threshold with adaptive fallback
        var maxP: Float = 0
        var aboveCount = 0
        for p in merged {
            if p > maxP { maxP = p }
            if p >= threshold { aboveCount += 1 }
        }
        guard maxP > 0.02 else { return [] }
        let effThreshold = (aboveCount >= 3) ? threshold : max(maxP * 0.5, 0.02)

        // Collect active voxels and run 26-connected BFS on the integer voxel grid
        let mStrideX = dy * dz
        let mStrideY = dz
        var activeCoords: [SIMD3<Int32>] = []
        var activeProbs: [Float] = []
        var coordToIdx: [SIMD3<Int32>: Int] = [:]

        for x in 0..<dx {
            let xOff = x * mStrideX
            for y in 0..<dy {
                let xyOff = xOff + y * mStrideY
                for z in 0..<dz {
                    let p = merged[xyOff + z]
                    if p >= effThreshold {
                        let key = SIMD3<Int32>(Int32(x), Int32(y), Int32(z))
                        coordToIdx[key] = activeCoords.count
                        activeCoords.append(key)
                        activeProbs.append(p)
                    }
                }
            }
        }
        guard activeCoords.count >= 3 else { return [] }

        var visited = [Bool](repeating: false, count: activeCoords.count)
        var clusters: [[Int]] = []
        for start in 0..<activeCoords.count {
            guard !visited[start] else { continue }
            visited[start] = true
            var queue = [start]
            var qIdx = 0
            while qIdx < queue.count {
                let cur = queue[qIdx]; qIdx += 1
                let c = activeCoords[cur]
                for nx in Int32(-1)...1 {
                    for ny in Int32(-1)...1 {
                        for nz in Int32(-1)...1 {
                            if nx == 0 && ny == 0 && nz == 0 { continue }
                            let nb = c &+ SIMD3<Int32>(nx, ny, nz)
                            if let j = coordToIdx[nb], !visited[j] {
                                visited[j] = true
                                queue.append(j)
                            }
                        }
                    }
                }
            }
            if queue.count >= 3 {
                clusters.append(queue)
            }
        }
        guard !clusters.isEmpty else { return [] }

        // Convert active voxel centers to world coordinates (matching +0.5 voxel-center convention)
        let worldPositions: [SIMD3<Float>] = activeCoords.map { c in
            SIMD3<Float>(
                (Float(c.x) + 0.5) * res + origin.x,
                (Float(c.y) + 0.5) * res + origin.y,
                (Float(c.z) + 0.5) * res + origin.z
            )
        }

        // Measure geometric cavity buriedness against all included receptor atoms (including metals/cofactors)
        let receptorPositions = includedAtoms.map(\.position)
        let receptorElements = includedAtoms.map(\.element)
        let buriedScores = BindingSiteDetector.cavityBuriedness(
            points: worldPositions, positions: receptorPositions, elements: receptorElements
        )

        var atomResidueMap: [Int: Int] = [:]
        atomResidueMap.reserveCapacity(allAtoms.count)
        for (resIdx, residue) in residues.enumerated() {
            for atomIdx in residue.atomIndices {
                atomResidueMap[atomIdx] = resIdx
            }
        }

        let contactDistance: Float = 4.5
        let contactDistSq = contactDistance * contactDistance
        let voxelVol = res * res * res

        var pockets: [BindingPocket] = []
        for members in clusters {
            // Quadratic probability-weighted centroid for precise active-site localization
            var weightedSum = SIMD3<Float>.zero
            var sumW: Float = 0
            var clusterPos: [SIMD3<Float>] = []
            clusterPos.reserveCapacity(members.count)

            for m in members {
                let p = activeProbs[m]
                let w = p * p
                let wp = worldPositions[m]
                weightedSum += wp * w
                sumW += w
                clusterPos.append(wp)
            }
            guard sumW > 1e-6 else { continue }
            let center = weightedSum / sumW
            let mlConfidence = log1pf(sumW)

            var maxExt = SIMD3<Float>.zero
            for p in clusterPos {
                maxExt = simd_max(maxExt, simd_abs(p - center))
            }
            let halfSize = simd_max(
                maxExt + SIMD3<Float>(repeating: 4.0),
                SIMD3<Float>(repeating: 7.5)
            )

            let emptyScores = members.compactMap { buriedScores[$0] }
            let volume: Float
            let buriedness: Float
            if !emptyScores.isEmpty {
                volume = Float(emptyScores.count) * voxelVol
                buriedness = emptyScores.reduce(0, +) / Float(emptyScores.count)
            } else {
                // Tight cavity where voxel centers fall near vdW boundary: fall back to cluster voxel count
                volume = Float(members.count) * voxelVol
                buriedness = 0.5
            }

            let searchRadius = max(maxExt.x, max(maxExt.y, maxExt.z)) + contactDistance
            let searchRadiusSq = searchRadius * searchRadius
            var pocketAtomIndices: [Int] = []
            pocketAtomIndices.reserveCapacity(64)

            for atomIndex in allAtoms.indices {
                let atom = allAtoms[atomIndex]
                if atom.element == .H { continue }
                if atom.isHetAtom {
                    let rn = atom.residueName.trimmingCharacters(in: .whitespaces).uppercased()
                    if waterResidues.contains(rn) { continue }
                    if !cappingResidues.contains(rn) &&
                       !ProteinPreparation.isStructuralMetalIon(atom) &&
                       !ProteinPreparation.cofactorAndPTMResidueNames.contains(rn) {
                        continue
                    }
                }
                if simd_distance_squared(atom.position, center) > searchRadiusSq { continue }
                for cp in clusterPos {
                    if simd_distance_squared(atom.position, cp) <= contactDistSq {
                        pocketAtomIndices.append(atomIndex)
                        break
                    }
                }
            }

            var residueSet = Set<Int>()
            var polarCount = 0
            var hydrophobicCount = 0
            for atomIndex in pocketAtomIndices {
                let atom = allAtoms[atomIndex]
                if let resIdx = atomResidueMap[atomIndex],
                   resIdx >= 0, resIdx < residues.count,
                   residues[resIdx].isStandard {
                    residueSet.insert(resIdx)
                }
                if atom.element == .N || atom.element == .O { polarCount += 1 }
                if atom.element == .C || atom.element == .S { hydrophobicCount += 1 }
            }

            let totalPocketAtoms = max(Float(pocketAtomIndices.count), 1)
            let polarity = Float(polarCount) / totalPocketAtoms
            let hydrophobicityFrac = Float(hydrophobicCount) / totalPocketAtoms
            let localPolarity: Float = pocketAtomIndices.isEmpty
                ? 0.5
                : min(max((polarity + (1.0 - hydrophobicityFrac)) * 0.5, 0.0), 1.0)

            var pocket = BindingPocket(
                id: pockets.count,
                center: center,
                size: halfSize,
                volume: volume,
                buriedness: buriedness,
                polarity: localPolarity,
                druggability: 0,
                residueIndices: Array(residueSet).sorted(),
                probePositions: clusterPos,
                mlConfidence: mlConfidence
            )
            pocket.druggability = PocketSelectionHeuristics.score(pocket, method: .ml)
            pockets.append(pocket)
        }

        // Rank by ML confidence (with druggability tie-breaker) and assign sequential IDs
        pockets.sort {
            let lhsConf = $0.mlConfidence ?? 0
            let rhsConf = $1.mlConfidence ?? 0
            if lhsConf != rhsConf { return lhsConf > rhsConf }
            return $0.druggability > $1.druggability
        }
        return pockets.enumerated().map { idx, p in
            BindingPocket(
                id: idx,
                center: p.center,
                size: p.size,
                volume: p.volume,
                buriedness: p.buriedness,
                polarity: p.polarity,
                druggability: p.druggability,
                residueIndices: p.residueIndices,
                probePositions: p.probePositions,
                mlConfidence: p.mlConfidence
            )
        }
    }

    // MARK: - v5 Pipeline (16-Channel 80 Å FOV + Dual-Head Cavity & Center Heatmap + 3D NMS Splitting)

    private func detectPocketsV5(
        model: MLModel,
        allAtoms: [Atom],
        residues: [Residue],
        gridSize gs: Int,
        resolution res: Float,
        cavThreshold: Float,
        peakThreshold: Float,
        peakNmsAng: Float,
        rankGamma: Float
    ) async -> [BindingPocket] {
        let includedAtoms = Self.filterProteinAtomsV4(allAtoms)
        guard includedAtoms.count >= 10 else {
            ActivityLog.shared.warn("[PocketDetector] detectPockets: too few protein atoms (\(includedAtoms.count))", category: .dock)
            return []
        }

        let prep = await Task.detached(priority: .userInitiated) { () -> ([SIMD3<Float>], [Float], [SIMD3<Float>]) in
            let positions = includedAtoms.map(\.position)
            let features = Self.computeAtomFeaturesV5(includedAtoms)
            let tiles = Self.computeTileCentersV5(positions: positions, gridSize: gs, resolution: res)
            return (positions, features, tiles)
        }.value

        let positions = prep.0
        let features = prep.1
        let tileCenters = prep.2

        var tileCavProbs: [[Float]] = []
        var tileCtrProbs: [[Float]] = []
        tileCavProbs.reserveCapacity(tileCenters.count)
        tileCtrProbs.reserveCapacity(tileCenters.count)
        let voxCount = gs * gs * gs

        do {
            for tileCenter in tileCenters {
                let voxelGrid = await Task.detached(priority: .userInitiated) {
                    Self.voxelizeTrilinearV5(
                        positions: positions, features: features,
                        center: tileCenter, gridSize: gs, resolution: res
                    )
                }.value

                let provider = try MLDictionaryFeatureProvider(dictionary: ["voxel_grid": voxelGrid])
                let result = try await model.prediction(from: provider)
                guard let probGrid = result.featureValue(for: "pocket_probability")?.multiArrayValue else {
                    ActivityLog.shared.error("[PocketDetector] Missing 'pocket_probability' in v5 output", category: .dock)
                    return []
                }

                var cav = [Float](repeating: 0, count: voxCount)
                var ctr = [Float](repeating: 0, count: voxCount)
                let totalOut = voxCount * 2
                if probGrid.dataType == .float16 {
                    let src = probGrid.dataPointer.bindMemory(to: Float16.self, capacity: totalOut)
                    for i in 0..<voxCount {
                        cav[i] = Float(src[i])
                        ctr[i] = Float(src[voxCount + i])
                    }
                } else {
                    let src = probGrid.dataPointer.bindMemory(to: Float.self, capacity: totalOut)
                    for i in 0..<voxCount {
                        cav[i] = src[i]
                        ctr[i] = src[voxCount + i]
                    }
                }
                tileCavProbs.append(cav)
                tileCtrProbs.append(ctr)
            }
        } catch {
            ActivityLog.shared.warn("[PocketDetector] v5 inference failed: \(error)", category: .dock)
            return []
        }

        return await Task.detached(priority: .userInitiated) {
            Self.extractAndClusterV5(
                tileCavProbs: tileCavProbs,
                tileCtrProbs: tileCtrProbs,
                tileCenters: tileCenters,
                includedAtoms: includedAtoms,
                allAtoms: allAtoms,
                residues: residues,
                gridSize: gs,
                resolution: res,
                cavThreshold: cavThreshold,
                peakThreshold: peakThreshold,
                peakNmsAng: peakNmsAng,
                rankGamma: rankGamma
            )
        }.value
    }

    /// Compute flat [N * 16] per-atom features for v5: 14 chemical channels (identical to v4) +
    /// 2 rotation-invariant geometric burial/concavity channels (neighbor counts within 6 Å and 10 Å).
    nonisolated static func computeAtomFeaturesV5(_ atoms: [Atom]) -> [Float] {
        let n = atoms.count
        let base14 = computeAtomFeaturesV4(atoms)
        var feats = [Float](repeating: 0, count: n * 16)

        // Build O(N) 10 Å spatial hash grid for exact neighbor counts within 6 Å and 10 Å
        let cellSize: Float = 10.0
        let invCell: Float = 1.0 / cellSize
        var grid: [SIMD3<Int32>: [Int]] = [:]
        grid.reserveCapacity(n / 2 + 16)
        var positions = [SIMD3<Float>]()
        positions.reserveCapacity(n)
        var cellKeys = [SIMD3<Int32>]()
        cellKeys.reserveCapacity(n)

        for i in 0..<n {
            let p = atoms[i].position
            positions.append(p)
            let key = SIMD3<Int32>(
                Int32(floorf(p.x * invCell)),
                Int32(floorf(p.y * invCell)),
                Int32(floorf(p.z * invCell))
            )
            cellKeys.append(key)
            grid[key, default: []].append(i)
        }

        let r6Sq: Float = 36.0
        let r10Sq: Float = 100.0
        for i in 0..<n {
            let dstBase = i * 16
            let srcBase = i * 14
            for c in 0..<14 {
                feats[dstBase + c] = base14[srcBase + c]
            }
            let pi = positions[i]
            let ck = cellKeys[i]
            var cnt6 = 0
            var cnt10 = 0
            for dx in Int32(-1)...1 {
                for dy in Int32(-1)...1 {
                    for dz in Int32(-1)...1 {
                        let nbKey = ck &+ SIMD3<Int32>(dx, dy, dz)
                        guard let bucket = grid[nbKey] else { continue }
                        for j in bucket where j != i {
                            let d2 = simd_distance_squared(pi, positions[j])
                            if d2 <= r10Sq {
                                cnt10 += 1
                                if d2 <= r6Sq {
                                    cnt6 += 1
                                }
                            }
                        }
                    }
                }
            }
            feats[dstBase + 14] = min(Float(cnt6) / 30.0, 1.0)
            feats[dstBase + 15] = min(Float(cnt10) / 100.0, 1.0)
        }
        return feats
    }

    /// Resolution-aware overlapping tile centers for v5 (80 Å FOV @ 1.25 Å: single tile if span ≤ 74 Å).
    nonisolated static func computeTileCentersV5(
        positions: [SIMD3<Float>],
        gridSize gs: Int = 64,
        resolution res: Float = 1.25,
        singleSpan: Float = 74.0,
        stride: Float = 54.0,
        maxTiles: Int = 8
    ) -> [SIMD3<Float>] {
        guard !positions.isEmpty else { return [.zero] }
        var bbMin = positions[0]
        var bbMax = positions[0]
        var sum = SIMD3<Float>.zero
        for p in positions {
            bbMin = simd_min(bbMin, p)
            bbMax = simd_max(bbMax, p)
            sum += p
        }
        let centroid = sum / Float(positions.count)
        let span = bbMax - bbMin
        if max(span.x, max(span.y, span.z)) <= singleSpan {
            return [centroid]
        }

        let box = Float(gs) * res
        let halfBox = box * 0.5
        let margin = box * 0.40

        func axisCoords(minV: Float, maxV: Float, spanV: Float, centV: Float) -> [Float] {
            if spanV <= singleSpan { return [centV] }
            let n = min(3, max(2, Int(ceilf((spanV - 26.0) / stride))))
            let lo = minV + margin
            let hi = maxV - margin
            if hi <= lo { return [(minV + maxV) * 0.5] }
            return (0..<n).map { i in lo + (hi - lo) * Float(i) / Float(n - 1) }
        }

        let xs = axisCoords(minV: bbMin.x, maxV: bbMax.x, spanV: span.x, centV: centroid.x)
        let ys = axisCoords(minV: bbMin.y, maxV: bbMax.y, spanV: span.y, centV: centroid.y)
        let zs = axisCoords(minV: bbMin.z, maxV: bbMax.z, spanV: span.z, centV: centroid.z)

        var centers: [(SIMD3<Float>, Int)] = []
        for cx in xs {
            for cy in ys {
                for cz in zs {
                    let c = SIMD3<Float>(cx, cy, cz)
                    var count = 0
                    for p in positions {
                        let d = simd_abs(p - c)
                        if d.x <= halfBox && d.y <= halfBox && d.z <= halfBox {
                            count += 1
                        }
                    }
                    if count > 0 {
                        centers.append((c, count))
                    }
                }
            }
        }
        guard !centers.isEmpty else { return [centroid] }
        if centers.count > maxTiles {
            centers.sort { $0.1 > $1.1 }
            centers = Array(centers.prefix(maxTiles))
        }
        return centers.map(\.0)
    }

    /// Trilinearly splat 16-channel v5 atom features onto [1, 16, G, G, G] Float16 MLMultiArray.
    nonisolated static func voxelizeTrilinearV5(
        positions: [SIMD3<Float>],
        features: [Float],
        center: SIMD3<Float>,
        gridSize gs: Int = 64,
        resolution res: Float = 1.25
    ) -> MLMultiArray {
        let ch = 16
        let strideC = gs * gs * gs
        let strideX = gs * gs
        let strideY = gs
        let half = Float(gs) * res * 0.5
        let invRes = 1.0 / res
        let gsF = Float(gs)

        var accum = [Float](repeating: 0, count: ch * strideC)

        for i in 0..<positions.count {
            let p = positions[i]
            let fx = (p.x - center.x + half) * invRes - 0.5
            let fy = (p.y - center.y + half) * invRes - 0.5
            let fz = (p.z - center.z + half) * invRes - 0.5
            guard fx > -1.0, fx < gsF, fy > -1.0, fy < gsF, fz > -1.0, fz < gsF else { continue }

            let x0 = Int(floorf(fx))
            let y0 = Int(floorf(fy))
            let z0 = Int(floorf(fz))
            let dx = fx - Float(x0)
            let dy = fy - Float(y0)
            let dz = fz - Float(z0)
            let wx0 = 1.0 - dx, wx1 = dx
            let wy0 = 1.0 - dy, wy1 = dy
            let wz0 = 1.0 - dz, wz1 = dz
            let fBase = i * ch

            for ox in 0...1 {
                let ix = x0 + ox
                guard ix >= 0 && ix < gs else { continue }
                let wx = (ox == 0) ? wx0 : wx1
                let ixOff = ix * strideX
                for oy in 0...1 {
                    let iy = y0 + oy
                    guard iy >= 0 && iy < gs else { continue }
                    let wxy = wx * ((oy == 0) ? wy0 : wy1)
                    let ixyOff = ixOff + iy * strideY
                    for oz in 0...1 {
                        let iz = z0 + oz
                        guard iz >= 0 && iz < gs else { continue }
                        let w = wxy * ((oz == 0) ? wz0 : wz1)
                        let sIdx = ixyOff + iz
                        for c in 0..<ch {
                            let fv = features[fBase + c]
                            if fv != 0 {
                                accum[c * strideC + sIdx] += fv * w
                            }
                        }
                    }
                }
            }
        }

        let grid = try! MLMultiArray(
            shape: [1, NSNumber(value: ch), NSNumber(value: gs), NSNumber(value: gs), NSNumber(value: gs)],
            dataType: .float16
        )
        let ptr = grid.dataPointer.bindMemory(to: Float16.self, capacity: ch * strideC)
        for idx in 0..<(ch * strideC) {
            ptr[idx] = Float16(accum[idx])
        }
        return grid
    }

    /// Dual-head v5 tile merging, 26-connected clustering, 3D NMS peak-seeded blob splitting,
    /// center-heatmap-weighted centroids, and peak+support ranking.
    nonisolated private static func extractAndClusterV5(
        tileCavProbs: [[Float]],
        tileCtrProbs: [[Float]],
        tileCenters: [SIMD3<Float>],
        includedAtoms: [Atom],
        allAtoms: [Atom],
        residues: [Residue],
        gridSize gs: Int,
        resolution res: Float,
        cavThreshold: Float,
        peakThreshold: Float,
        peakNmsAng: Float,
        rankGamma: Float
    ) -> [BindingPocket] {
        guard !tileCavProbs.isEmpty else { return [] }
        let half = Float(gs) * res * 0.5
        let box = Float(gs) * res

        let cavMerged: [Float]
        let ctrMerged: [Float]
        let dx: Int, dy: Int, dz: Int
        let origin: SIMD3<Float>

        if tileCavProbs.count == 1 {
            cavMerged = tileCavProbs[0]
            ctrMerged = tileCtrProbs[0]
            dx = gs; dy = gs; dz = gs
            origin = tileCenters[0] - SIMD3<Float>(repeating: half)
        } else {
            let origins = tileCenters.map { $0 - SIMD3<Float>(repeating: half) }
            var gMin = origins[0]
            var gMax = origins[0] + SIMD3<Float>(repeating: box)
            for o in origins {
                gMin = simd_min(gMin, o)
                gMax = simd_max(gMax, o + SIMD3<Float>(repeating: box))
            }
            origin = SIMD3<Float>(
                floorf(gMin.x / res) * res,
                floorf(gMin.y / res) * res,
                floorf(gMin.z / res) * res
            )
            dx = max(gs, Int(ceilf((gMax.x - origin.x) / res)))
            dy = max(gs, Int(ceilf((gMax.y - origin.y) / res)))
            dz = max(gs, Int(ceilf((gMax.z - origin.z) / res)))

            var cavBuf = [Float](repeating: 0, count: dx * dy * dz)
            var ctrBuf = [Float](repeating: 0, count: dx * dy * dz)
            var taper1d = [Float](repeating: 1.0, count: gs)
            for k in 0..<gs {
                let edgeD = Float(min(k, gs - 1 - k))
                taper1d[k] = min(max((edgeD + 1.0) / 5.0, 0.25), 1.0)
            }

            let mStrideX = dy * dz
            let mStrideY = dz
            let tStrideX = gs * gs
            let tStrideY = gs

            for tIdx in 0..<tileCavProbs.count {
                let o = origins[tIdx]
                let ox = Int(roundf((o.x - origin.x) / res))
                let oy = Int(roundf((o.y - origin.y) / res))
                let oz = Int(roundf((o.z - origin.z) / res))
                let cProbs = tileCavProbs[tIdx]
                let hProbs = tileCtrProbs[tIdx]
                for x in 0..<gs {
                    let gx = ox + x
                    guard gx >= 0 && gx < dx else { continue }
                    let tx = taper1d[x]
                    for y in 0..<gs {
                        let gy = oy + y
                        guard gy >= 0 && gy < dy else { continue }
                        let txy = tx * taper1d[y]
                        let mBase = gx * mStrideX + gy * mStrideY + oz
                        let tBase = x * tStrideX + y * tStrideY
                        for z in 0..<gs {
                            let gz = oz + z
                            guard gz >= 0 && gz < dz else { continue }
                            let w = txy * taper1d[z]
                            let cv = cProbs[tBase + z] * w
                            let hv = hProbs[tBase + z] * w
                            if cv > cavBuf[mBase + z] { cavBuf[mBase + z] = cv }
                            if hv > ctrBuf[mBase + z] { ctrBuf[mBase + z] = hv }
                        }
                    }
                }
            }
            cavMerged = cavBuf
            ctrMerged = ctrBuf
        }

        // Threshold cavity map with adaptive fallback
        var maxP: Float = 0
        var aboveCount = 0
        for p in cavMerged {
            if p > maxP { maxP = p }
            if p >= cavThreshold { aboveCount += 1 }
        }
        guard maxP > 0.02 else { return [] }
        let effThreshold = (aboveCount >= 3) ? cavThreshold : max(maxP * 0.5, 0.02)

        let mStrideX = dy * dz
        let mStrideY = dz
        var activeCoords: [SIMD3<Int32>] = []
        var activeCav: [Float] = []
        var activeCtr: [Float] = []
        var coordToIdx: [SIMD3<Int32>: Int] = [:]

        for x in 0..<dx {
            let xOff = x * mStrideX
            for y in 0..<dy {
                let xyOff = xOff + y * mStrideY
                for z in 0..<dz {
                    let p = cavMerged[xyOff + z]
                    if p >= effThreshold {
                        let key = SIMD3<Int32>(Int32(x), Int32(y), Int32(z))
                        coordToIdx[key] = activeCoords.count
                        activeCoords.append(key)
                        activeCav.append(p)
                        activeCtr.append(ctrMerged[xyOff + z])
                    }
                }
            }
        }
        guard activeCoords.count >= 3 else { return [] }

        // 26-connected BFS
        var visited = [Bool](repeating: false, count: activeCoords.count)
        var rawClusters: [[Int]] = []
        for start in 0..<activeCoords.count {
            guard !visited[start] else { continue }
            visited[start] = true
            var queue = [start]
            var qIdx = 0
            while qIdx < queue.count {
                let cur = queue[qIdx]; qIdx += 1
                let c = activeCoords[cur]
                for nx in Int32(-1)...1 {
                    for ny in Int32(-1)...1 {
                        for nz in Int32(-1)...1 {
                            if nx == 0 && ny == 0 && nz == 0 { continue }
                            let nb = c &+ SIMD3<Int32>(nx, ny, nz)
                            if let j = coordToIdx[nb], !visited[j] {
                                visited[j] = true
                                queue.append(j)
                            }
                        }
                    }
                }
            }
            if queue.count >= 3 {
                rawClusters.append(queue)
            }
        }
        guard !rawClusters.isEmpty else { return [] }

        // Peak-seeded Voronoi splitting of merged cavities using 3D NMS on center heatmap
        let nmsRadVox = peakNmsAng / res
        let nmsRadSq = nmsRadVox * nmsRadVox
        var finalClusters: [[Int]] = []
        finalClusters.reserveCapacity(rawClusters.count)

        for members in rawClusters {
            if members.count >= 30 {
                // Find 26-neighbor local maxima of ctrMerged inside this component
                var peaks: [(coord: SIMD3<Int32>, val: Float)] = []
                for m in members {
                    let val = activeCtr[m]
                    if val < peakThreshold { continue }
                    let c = activeCoords[m]
                    var isMax = true
                    outerLoop: for nx in Int32(-1)...1 {
                        let gx = Int(c.x + nx)
                        if gx < 0 || gx >= dx { continue }
                        for ny in Int32(-1)...1 {
                            let gy = Int(c.y + ny)
                            if gy < 0 || gy >= dy { continue }
                            let base = gx * mStrideX + gy * mStrideY
                            for nz in Int32(-1)...1 {
                                if nx == 0 && ny == 0 && nz == 0 { continue }
                                let gz = Int(c.z + nz)
                                if gz < 0 || gz >= dz { continue }
                                if ctrMerged[base + gz] > val {
                                    isMax = false
                                    break outerLoop
                                }
                            }
                        }
                    }
                    if isMax { peaks.append((c, val)) }
                }

                if peaks.count >= 2 {
                    peaks.sort { $0.val > $1.val }
                    var kept: [SIMD3<Float>] = []
                    for pk in peaks {
                        let pf = SIMD3<Float>(Float(pk.coord.x), Float(pk.coord.y), Float(pk.coord.z))
                        if kept.allSatisfy({ simd_distance_squared($0, pf) >= nmsRadSq }) {
                            kept.append(pf)
                        }
                    }
                    if kept.count >= 2 {
                        var buckets = [[Int]](repeating: [], count: kept.count)
                        for m in members {
                            let c = activeCoords[m]
                            let cf = SIMD3<Float>(Float(c.x), Float(c.y), Float(c.z))
                            var bestK = 0
                            var bestD2 = simd_distance_squared(cf, kept[0])
                            for k in 1..<kept.count {
                                let d2 = simd_distance_squared(cf, kept[k])
                                if d2 < bestD2 { bestD2 = d2; bestK = k }
                            }
                            buckets[bestK].append(m)
                        }
                        for b in buckets where b.count >= 3 {
                            finalClusters.append(b)
                        }
                        continue
                    }
                }
            }
            finalClusters.append(members)
        }

        // Convert active voxel centers to world coordinates
        let worldPositions: [SIMD3<Float>] = activeCoords.map { c in
            SIMD3<Float>(
                (Float(c.x) + 0.5) * res + origin.x,
                (Float(c.y) + 0.5) * res + origin.y,
                (Float(c.z) + 0.5) * res + origin.z
            )
        }

        let receptorPositions = includedAtoms.map(\.position)
        let receptorElements = includedAtoms.map(\.element)
        let buriedScores = BindingSiteDetector.cavityBuriedness(
            points: worldPositions, positions: receptorPositions, elements: receptorElements
        )

        var atomResidueMap: [Int: Int] = [:]
        atomResidueMap.reserveCapacity(allAtoms.count)
        for (resIdx, residue) in residues.enumerated() {
            for atomIdx in residue.atomIndices {
                atomResidueMap[atomIdx] = resIdx
            }
        }

        let contactDistance: Float = 4.5
        let contactDistSq = contactDistance * contactDistance
        let voxelVol = res * res * res

        var pockets: [(pocket: BindingPocket, rankScore: Float)] = []
        for members in finalClusters {
            var weightedSum = SIMD3<Float>.zero
            var sumW: Float = 0
            var cavMass: Float = 0
            var peakCtr: Float = 0
            var clusterPos: [SIMD3<Float>] = []
            clusterPos.reserveCapacity(members.count)

            for m in members {
                let pc = activeCav[m]
                let ph = activeCtr[m]
                let w = pc * (0.05 + ph * ph * ph)
                let wp = worldPositions[m]
                weightedSum += wp * w
                sumW += w
                cavMass += pc * pc * voxelVol
                if ph > peakCtr { peakCtr = ph }
                clusterPos.append(wp)
            }
            guard sumW > 1e-6 else { continue }
            let center = weightedSum / sumW
            let rankScore = powf(peakCtr + 0.05, rankGamma) * sqrtf(max(cavMass, 1.0))
            let mlConfidence = log1pf(rankScore * 20.0)

            var maxExt = SIMD3<Float>.zero
            for p in clusterPos {
                maxExt = simd_max(maxExt, simd_abs(p - center))
            }
            let halfSize = simd_max(
                maxExt + SIMD3<Float>(repeating: 4.0),
                SIMD3<Float>(repeating: 7.5)
            )

            let emptyScores = members.compactMap { buriedScores[$0] }
            let volume: Float
            let buriedness: Float
            if !emptyScores.isEmpty {
                volume = Float(emptyScores.count) * voxelVol
                buriedness = emptyScores.reduce(0, +) / Float(emptyScores.count)
            } else {
                volume = Float(members.count) * voxelVol
                buriedness = 0.5
            }

            let searchRadius = max(maxExt.x, max(maxExt.y, maxExt.z)) + contactDistance
            let searchRadiusSq = searchRadius * searchRadius
            var pocketAtomIndices: [Int] = []
            pocketAtomIndices.reserveCapacity(64)

            for atomIndex in allAtoms.indices {
                let atom = allAtoms[atomIndex]
                if atom.element == .H { continue }
                if atom.isHetAtom {
                    let rn = atom.residueName.trimmingCharacters(in: .whitespaces).uppercased()
                    if waterResidues.contains(rn) { continue }
                    if !cappingResidues.contains(rn) &&
                       !ProteinPreparation.isStructuralMetalIon(atom) &&
                       !ProteinPreparation.cofactorAndPTMResidueNames.contains(rn) {
                        continue
                    }
                }
                if simd_distance_squared(atom.position, center) > searchRadiusSq { continue }
                for cp in clusterPos {
                    if simd_distance_squared(atom.position, cp) <= contactDistSq {
                        pocketAtomIndices.append(atomIndex)
                        break
                    }
                }
            }

            var residueSet = Set<Int>()
            var polarCount = 0
            var hydrophobicCount = 0
            for atomIndex in pocketAtomIndices {
                let atom = allAtoms[atomIndex]
                if let resIdx = atomResidueMap[atomIndex],
                   resIdx >= 0, resIdx < residues.count,
                   residues[resIdx].isStandard {
                    residueSet.insert(resIdx)
                }
                if atom.element == .N || atom.element == .O { polarCount += 1 }
                if atom.element == .C || atom.element == .S { hydrophobicCount += 1 }
            }

            let totalPocketAtoms = max(Float(pocketAtomIndices.count), 1)
            let polarity = Float(polarCount) / totalPocketAtoms
            let hydrophobicityFrac = Float(hydrophobicCount) / totalPocketAtoms
            let localPolarity: Float = pocketAtomIndices.isEmpty
                ? 0.5
                : min(max((polarity + (1.0 - hydrophobicityFrac)) * 0.5, 0.0), 1.0)

            var pocket = BindingPocket(
                id: pockets.count,
                center: center,
                size: halfSize,
                volume: volume,
                buriedness: buriedness,
                polarity: localPolarity,
                druggability: 0,
                residueIndices: Array(residueSet).sorted(),
                probePositions: clusterPos,
                mlConfidence: mlConfidence
            )
            pocket.druggability = PocketSelectionHeuristics.score(pocket, method: .ml)
            pockets.append((pocket, rankScore))
        }

        pockets.sort {
            if $0.rankScore != $1.rankScore { return $0.rankScore > $1.rankScore }
            return $0.pocket.druggability > $1.pocket.druggability
        }
        return pockets.prefix(8).enumerated().map { idx, item in
            let p = item.pocket
            return BindingPocket(
                id: idx,
                center: p.center,
                size: p.size,
                volume: p.volume,
                buriedness: p.buriedness,
                polarity: p.polarity,
                druggability: p.druggability,
                residueIndices: p.residueIndices,
                probePositions: p.probePositions,
                mlConfidence: p.mlConfidence
            )
        }
    }

    // MARK: - Legacy v3 Voxelization & Extraction (10-channel fallback)

    private nonisolated static func voxelizeProteinV3(
        heavyAtoms: [Atom], gridSize gs: Int, resolution res: Float
    ) -> (MLMultiArray, SIMD3<Float>) {
        let half = Float(gs) * res / 2.0
        var sum = SIMD3<Float>.zero
        for a in heavyAtoms { sum += a.position }
        let center = sum / Float(heavyAtoms.count)

        let ch = 10
        let grid = try! MLMultiArray(
            shape: [1, NSNumber(value: ch), NSNumber(value: gs), NSNumber(value: gs), NSNumber(value: gs)],
            dataType: .float16
        )
        let totalElements = ch * gs * gs * gs
        let ptr = grid.dataPointer.bindMemory(to: Float16.self, capacity: totalElements)
        for i in 0..<totalElements { ptr[i] = 0 }

        let strideC = gs * gs * gs
        let strideX = gs * gs
        let strideY = gs

        for atom in heavyAtoms {
            let vx = Int((atom.position.x - center.x + half) / res)
            let vy = Int((atom.position.y - center.y + half) / res)
            let vz = Int((atom.position.z - center.z + half) / res)
            guard vx >= 0, vx < gs, vy >= 0, vy < gs, vz >= 0, vz < gs else { continue }

            let spatialIdx = vx * strideX + vy * strideY + vz
            ptr[0 * strideC + spatialIdx] += 1.0
            switch atom.element {
            case .C: ptr[1 * strideC + spatialIdx] += 1.0
            case .N: ptr[2 * strideC + spatialIdx] += 1.0
            case .O: ptr[3 * strideC + spatialIdx] += 1.0
            default: ptr[4 * strideC + spatialIdx] += 1.0
            }

            let rawRes = atom.residueName.trimmingCharacters(in: .whitespaces).uppercased()
            let normRes = normalizeResidue(rawRes)
            ptr[5 * strideC + spatialIdx] += Float16(hydrophobicity[normRes] ?? 0.0)
            ptr[6 * strideC + spatialIdx] += Float16(partialCharges[normRes]?[atom.name] ?? 0.0)
            if aromaticAtomSets[normRes]?.contains(atom.name) == true {
                ptr[7 * strideC + spatialIdx] += 1.0
            }
            if (atom.name == "N" && normRes != "PRO") || (hbondDonorAtoms[normRes]?.contains(atom.name) == true) {
                ptr[8 * strideC + spatialIdx] += 1.0
            }
            if atom.name == "O" || (hbondAcceptorAtoms[normRes]?.contains(atom.name) == true) {
                ptr[9 * strideC + spatialIdx] += 1.0
            }
        }
        return (grid, center)
    }

    private nonisolated static func extractPocketPointsV3(
        probGrid: MLMultiArray, center: SIMD3<Float>, gridSize gs: Int, resolution res: Float, threshold: Float
    ) -> [SIMD3<Float>] {
        let half = Float(gs) * res / 2.0
        let total = gs * gs * gs
        let isF16 = probGrid.dataType == .float16
        let ptr16 = isF16 ? probGrid.dataPointer.bindMemory(to: Float16.self, capacity: total) : nil
        let ptr32 = !isF16 ? probGrid.dataPointer.bindMemory(to: Float.self, capacity: total) : nil
        var points: [SIMD3<Float>] = []
        let strideX = gs * gs
        let strideY = gs

        for x in 0..<gs {
            for y in 0..<gs {
                for z in 0..<gs {
                    let idx = x * strideX + y * strideY + z
                    let prob = isF16 ? Float(ptr16![idx]) : ptr32![idx]
                    if prob > threshold {
                        points.append(SIMD3<Float>(
                            Float(x) * res - half + center.x,
                            Float(y) * res - half + center.y,
                            Float(z) * res - half + center.z
                        ))
                    }
                }
            }
        }
        return points
    }

    private nonisolated static func clusterIntoPocketsV3(
        _ positions: [SIMD3<Float>],
        residues: [Residue],
        atoms: [Atom],
        resolution res: Float
    ) -> [BindingPocket] {
        let eps: Float = 4.0
        let contactDistance: Float = 4.5
        let heavyAtoms = atoms.filter { $0.element != .H && !$0.isHetAtom }
        let heavyPositions = heavyAtoms.map(\.position)
        let heavyElements = heavyAtoms.map(\.element)
        var labels = [Int](repeating: -1, count: positions.count)
        var clusterId = 0
        var atomResidueMap: [Int: Int] = [:]

        for (resIdx, residue) in residues.enumerated() {
            for atomIdx in residue.atomIndices {
                atomResidueMap[atomIdx] = resIdx
            }
        }

        func cellKey(_ p: SIMD3<Float>) -> SIMD3<Int32> {
            SIMD3<Int32>(Int32((p.x / eps).rounded(.down)),
                         Int32((p.y / eps).rounded(.down)),
                         Int32((p.z / eps).rounded(.down)))
        }
        var cells: [SIMD3<Int32>: [Int]] = [:]
        for (idx, p) in positions.enumerated() {
            cells[cellKey(p), default: []].append(idx)
        }

        var clusterMembers: [[Int]] = []
        for i in 0..<positions.count {
            guard labels[i] == -1 else { continue }
            labels[i] = clusterId
            var queue = [i]
            var qIdx = 0
            while qIdx < queue.count {
                let cur = queue[qIdx]; qIdx += 1
                let c = cellKey(positions[cur])
                for dx in Int32(-1)...1 {
                    for dy in Int32(-1)...1 {
                        for dz in Int32(-1)...1 {
                            guard let bucket = cells[c &+ SIMD3<Int32>(dx, dy, dz)] else { continue }
                            for j in bucket where labels[j] == -1 {
                                if simd_distance(positions[cur], positions[j]) < eps {
                                    labels[j] = clusterId
                                    queue.append(j)
                                }
                            }
                        }
                    }
                }
            }
            clusterMembers.append(queue.sorted())
            clusterId += 1
        }

        let scores = BindingSiteDetector.cavityBuriedness(
            points: positions, positions: heavyPositions, elements: heavyElements)
        var pockets: [BindingPocket] = []
        for members in clusterMembers {
            guard members.count >= 3 else { continue }
            let clusterPos = members.map { positions[$0] }
            let center = clusterPos.reduce(.zero, +) / Float(clusterPos.count)
            var maxExt = SIMD3<Float>.zero
            for p in clusterPos { maxExt = simd_max(maxExt, simd_abs(p - center)) }
            let halfSize = maxExt + SIMD3<Float>(repeating: 4.0)
            let emptyScores = members.compactMap { scores[$0] }
            guard !emptyScores.isEmpty else { continue }
            let volume = Float(emptyScores.count) * (res * res * res)
            let buriedness = emptyScores.reduce(0, +) / Float(emptyScores.count)

            let searchRadius = max(maxExt.x, max(maxExt.y, maxExt.z)) + contactDistance
            let contactDistSq = contactDistance * contactDistance
            let searchRadiusSq = searchRadius * searchRadius
            var pocketAtomIndices: [Int] = []
            pocketAtomIndices.reserveCapacity(64)

            for atomIndex in atoms.indices {
                let atom = atoms[atomIndex]
                if atom.element == .H || atom.isHetAtom { continue }
                if simd_distance_squared(atom.position, center) > searchRadiusSq { continue }
                for clusterPoint in clusterPos {
                    if simd_distance_squared(atom.position, clusterPoint) <= contactDistSq {
                        pocketAtomIndices.append(atomIndex)
                        break
                    }
                }
            }

            var residueSet = Set<Int>()
            var polarCount = 0
            var hydrophobicCount = 0
            for atomIndex in pocketAtomIndices {
                let atom = atoms[atomIndex]
                if let resIdx = atomResidueMap[atomIndex],
                   resIdx >= 0, resIdx < residues.count,
                   residues[resIdx].isStandard {
                    residueSet.insert(resIdx)
                }
                if atom.element == .N || atom.element == .O { polarCount += 1 }
                if atom.element == .C || atom.element == .S { hydrophobicCount += 1 }
            }

            let totalPocketAtoms = max(Float(pocketAtomIndices.count), 1)
            let polarity = Float(polarCount) / totalPocketAtoms
            let hydrophobicityFrac = Float(hydrophobicCount) / totalPocketAtoms
            let localPolarity: Float = pocketAtomIndices.isEmpty
                ? 0.5
                : min(max((polarity + (1.0 - hydrophobicityFrac)) * 0.5, 0.0), 1.0)

            let pocket = BindingPocket(
                id: pockets.count,
                center: center,
                size: halfSize,
                volume: volume,
                buriedness: buriedness,
                polarity: localPolarity,
                druggability: 0,
                residueIndices: Array(residueSet).sorted(),
                probePositions: clusterPos
            )

            pockets.append(BindingPocket(
                id: pocket.id,
                center: pocket.center,
                size: pocket.size,
                volume: pocket.volume,
                buriedness: pocket.buriedness,
                polarity: pocket.polarity,
                druggability: PocketSelectionHeuristics.score(pocket, method: .ml),
                residueIndices: pocket.residueIndices,
                probePositions: pocket.probePositions
            ))
        }

        pockets.sort { $0.druggability > $1.druggability }
        return pockets
    }
}
