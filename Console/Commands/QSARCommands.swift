// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

// MARK: - qsar (cchem descriptors, dataset fetchers, QSAR training & prediction)

extension DruseInterpreter {

    static func qsarCommands() -> [ConsoleCommand] {
        [qsarCommand()]
    }

    private static func qsarCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "qsar",
            summary: "QSAR modeling with cchem's 3,824 molecular descriptors (ChEMBL, Wikipedia, MoleculeNet, CSV)",
            category: .analysis,
            forms: [
                ConsoleForm(
                    path: ["descriptors"],
                    summary: "Show cchem descriptor categories and counts",
                    options: [
                        ConsoleParameter(name: "category", type: .string, summary: "Optional category name to list descriptors in",
                                         completion: .qsarCategory)
                    ],
                    run: { inv in
                        let qsar = inv.viewModel.qsar
                        if let cat = inv.string("category")?.lowercased() {
                            let matching = qsar.catalog.filter { $0.category.lowercased() == cat }
                            guard !matching.isEmpty else {
                                throw ConsoleError("Unknown cchem category '\(cat)'. Available: \(qsar.categories.joined(separator: ", "))")
                            }
                            inv.emit(.output, "cchem category '\(cat)' (\(matching.count) descriptors):")
                            for m in matching.prefix(60) {
                                inv.emit(.output, "  \(m.name) (\(m.isInteger ? "int" : "float")) — \(m.description)")
                            }
                            if matching.count > 60 {
                                inv.emit(.output, "  … and \(matching.count - 60) more")
                            }
                        } else {
                            inv.emit(.output, "cchem descriptor catalog: \(qsar.catalog.count) total descriptors across \(qsar.categories.count) categories:")
                            for cat in qsar.categories {
                                let count = qsar.descriptors(in: cat).count
                                inv.emit(.output, String(format: "  %-18s %4d", (cat as NSString).utf8String!, count))
                            }
                        }
                    }
                ),
                ConsoleForm(
                    path: ["fetch", "chembl"],
                    summary: "Fetch curated pChEMBL bioactivities for a ChEMBL target ID",
                    arguments: [
                        ConsoleParameter(name: "target", type: .string, summary: "ChEMBL target ID (e.g. CHEMBL203)")
                    ],
                    options: [
                        ConsoleParameter(name: "metric", type: .choice(["all", "ic50", "ki", "kd", "ec50"]), summary: "Activity metric (default all)"),
                        ConsoleParameter(name: "max", type: .int, summary: "Maximum records to fetch (default 1000)", range: 50...5000)
                    ],
                    run: { inv in
                        guard let rawID = inv.string("target") else { throw ConsoleError("Missing ChEMBL target ID") }
                        let metric: ChEMBLActivityMetric = switch inv.string("metric") ?? "all" {
                        case "ic50": .ic50
                        case "ki":   .ki
                        case "kd":   .kd
                        case "ec50": .ec50
                        default:     .allPChEMBL
                        }
                        let maxRec = inv.int("max") ?? 1000
                        let hits = try await QSARDatasetService.shared.searchChEMBLTargets(query: rawID)
                        let target = hits.first ?? ChEMBLTargetHit(
                            id: rawID.uppercased(), prefName: rawID.uppercased(),
                            organism: "Unknown", targetType: "TARGET", uniprotAccession: nil
                        )
                        let ds = try await QSARDatasetService.shared.fetchChEMBLDataset(
                            target: target, metric: metric, maxRecords: maxRec
                        )
                        inv.viewModel.qsar.addDataset(ds)
                        inv.emit(.success, "Loaded ChEMBL dataset '\(ds.name)': \(ds.compounds.count) unique compounds, \(ds.uniqueScaffoldCount) Murcko scaffolds")
                    }
                ),
                ConsoleForm(
                    path: ["fetch", "wikipedia"],
                    summary: "Extract SMILES & Chembox/Drugbox property from a Wikipedia category",
                    arguments: [
                        ConsoleParameter(name: "category", type: .string, summary: "Wikipedia category title (e.g. 'Category:Benzodiazepines')", isVariadic: true)
                    ],
                    options: [
                        ConsoleParameter(name: "property", type: .choice(["mp", "bp", "logp", "pka", "bioavailability", "halflife", "ppb", "mw"]), summary: "Chembox/Drugbox target property (default mp)"),
                        ConsoleParameter(name: "max", type: .int, summary: "Maximum articles to scan (default 120)", range: 10...400)
                    ],
                    run: { inv in
                        guard let rawTitle = inv.string("category"), !rawTitle.isEmpty else {
                            throw ConsoleError("Missing Wikipedia category title")
                        }
                        let title = rawTitle.hasPrefix("Category:") || rawTitle.hasPrefix("List of ")
                            ? rawTitle : "Category:\(rawTitle)"
                        let prop: WikipediaProperty = switch inv.string("property") ?? "mp" {
                        case "bp":              .boilingPoint
                        case "logp":            .logP
                        case "pka":             .pKa
                        case "bioavailability": .bioavailability
                        case "halflife":        .halfLife
                        case "ppb":             .proteinBinding
                        case "mw":              .molecularWeight
                        default:                .meltingPoint
                        }
                        let maxPages = inv.int("max") ?? 120
                        let kind: WikipediaSourceHit.Kind = title.hasPrefix("Category:") ? .category : .listPage
                        let src = WikipediaSourceHit(id: title, title: title, kind: kind, summary: "")
                        let ds = try await QSARDatasetService.shared.fetchWikipediaDataset(
                            source: src, property: prop, maxPages: maxPages
                        )
                        inv.viewModel.qsar.addDataset(ds)
                        inv.emit(.success, "Extracted \(ds.compounds.count) compounds from Wikipedia '\(title)' (\(prop.rawValue))")
                    }
                ),
                ConsoleForm(
                    path: ["fetch", "moleculenet"],
                    summary: "Load a standard MoleculeNet QSAR benchmark dataset",
                    arguments: [
                        ConsoleParameter(name: "benchmark", type: .choice(["esol", "freesolv", "lipophilicity", "bace", "bbbp"]), summary: "Benchmark name")
                    ],
                    run: { inv in
                        guard let name = inv.string("benchmark"),
                              let bench = MoleculeNetBenchmark(rawValue: name) else {
                            throw ConsoleError("Unknown MoleculeNet benchmark")
                        }
                        let ds = try await QSARDatasetService.shared.fetchMoleculeNetBenchmark(bench)
                        inv.viewModel.qsar.addDataset(ds)
                        inv.emit(.success, "Loaded MoleculeNet '\(ds.name)': \(ds.compounds.count) compounds, \(ds.uniqueScaffoldCount) scaffolds")
                    }
                ),
                ConsoleForm(
                    path: ["load"],
                    summary: "Stream-import a local SDF, SMI, TSV, or CSV QSAR database",
                    arguments: [
                        ConsoleParameter(name: "file", type: .path, summary: "Path to SDF, SMI, TSV, or CSV file",
                                         completion: .path(extensions: ["sdf", "sd", "smi", "tsv", "csv"]))
                    ],
                    options: [
                        ConsoleParameter(name: "smiles", type: .string, summary: "SMILES column/tag (omit for SDF MolBlock)"),
                        ConsoleParameter(name: "target", type: .string, summary: "Target numeric column/tag name"),
                        ConsoleParameter(name: "name", type: .string, summary: "Optional compound name column/tag"),
                        ConsoleParameter(name: "max", type: .int, summary: "Optional maximum compounds to import (0 = all)", range: 0...1000000)
                    ],
                    run: { inv in
                        guard let url = inv.url("file") else { throw ConsoleError("Missing database file path") }
                        let smiCol = inv.string("smiles") ?? ""
                        guard let yCol = inv.string("target") else { throw ConsoleError("Specify target=<column>") }
                        let nameCol = inv.string("name")
                        let maxN = inv.int("max") ?? 0
                        let ext = url.pathExtension.lowercased()
                        let resolvedSMI = smiCol.isEmpty && ext != "sdf" && ext != "sd" ? "smiles" : smiCol
                        let ds = try await Task.detached(priority: .userInitiated) {
                            try QSARDatasetService.loadCSV(
                                url: url,
                                smilesColumn: resolvedSMI,
                                targetColumn: yCol,
                                nameColumn: nameCol,
                                maxCompounds: maxN
                            )
                        }.value
                        inv.viewModel.qsar.addDataset(ds)
                        inv.emit(.success, "Loaded '\(ds.name)' (\(ds.source.rawValue)): \(ds.compounds.count) compounds (target: \(ds.targetName))")
                    }
                ),
                ConsoleForm(
                    path: ["train"],
                    summary: "Compute descriptors/fingerprints and train/validate a QSAR model on the active dataset",
                    options: [
                        ConsoleParameter(name: "model", type: .choice(["xgb", "xgboost", "gbdt", "rf", "pls", "elasticnet", "ridge"]), summary: "Algorithm (default xgb — Metal GPU Histogram XGBoost)"),
                        ConsoleParameter(name: "features", type: .choice(["auto", "recommended", "wave+autocorr2d", "wave", "autocorr2d", "pharmfp", "cchem", "fingerprints", "hybrid"]), summary: "Feature set (default auto: tests 6 combinations on CV and refines top 2 for best CV R²/AUC; or custom: recommended, wave+autocorr2d, wave, autocorr2d, pharmfp, cchem, fingerprints, hybrid)"),
                        ConsoleParameter(name: "bits", type: .int, summary: "Morgan ECFP bit length (default 2048)", range: 256...4096),
                        ConsoleParameter(name: "split", type: .choice(["scaffold", "random"]), summary: "Split strategy (default scaffold)"),
                        ConsoleParameter(name: "cv", type: .int, summary: "Cross-validation folds (default 5)", range: 0...10),
                        ConsoleParameter(name: "test", type: .float, summary: "Held-out test fraction (default 0.2)", range: 0...0.5),
                        ConsoleParameter(name: "loss", type: .choice(["auto", "huber"]), summary: "Loss objective: auto (MSE/LogLoss) or huber (Pseudo-Huber robust)"),
                        ConsoleParameter(name: "leaves", type: .int, summary: "Max leaves per tree for lossguide (0 = depthwise, default 31)", range: 0...128),
                        ConsoleParameter(name: "boost", type: .choice(["ensemble", "leafwise", "oblivious", "extra_trees", "dart"]), summary: "Tree boosting strategy (default ensemble = 3x Leaf-wise+Oblivious+Extra-Trees)"),
                        ConsoleParameter(name: "linear", type: .bool, summary: "Enable LightGBM Linear Leaves for regression extrapolation"),
                        ConsoleParameter(name: "goss", type: .choice(["auto", "on", "off"]), summary: "LightGBM GOSS gradient one-side sampling (default auto >= 4000 mols)"),
                        ConsoleParameter(name: "efb", type: .choice(["auto", "on", "off"]), summary: "LightGBM Exclusive Feature Bundling for sparse fingerprints (default auto)"),
                        ConsoleParameter(name: "smooth", type: .float, summary: "LightGBM path_smooth leaf regularization (default 5.0)", range: 0...50),
                        ConsoleParameter(name: "tanimoto", type: .choice(["auto", "on", "off"]), summary: "Smooth Tanimoto Kernel Ridge blending for fingerprints (default auto)")
                    ],
                    run: { inv in
                        let qsar = inv.viewModel.qsar
                        guard let dataset = qsar.selectedDataset else {
                            throw ConsoleError("No active QSAR dataset — use 'qsar fetch …' or 'qsar load …' first")
                        }
                        let explicitModel = inv.string("model")
                        let kind: QSARModelKind = switch explicitModel ?? "xgb" {
                        case "ridge":         .ridge
                        case "elasticnet":    .elasticNet
                        case "pls":           .pls
                        case "rf":            .randomForest
                        case "gbdt":          .gbdt
                        default:              .xgboostMetal
                        }
                        let explicitFeatures = inv.string("features")
                        let explicitBoost = inv.string("boost")
                        let explicitLinear = inv.bool("linear")

                        // Auto-QSAR is the default whenever features is omitted (or "auto")
                        // and the user did not pin a manual boost/linear override.
                        let runAuto: Bool = {
                            if let f = explicitFeatures {
                                return f == "auto"
                            }
                            if explicitBoost != nil || explicitLinear != nil {
                                return false
                            }
                            return explicitModel == nil || explicitModel == "xgb" || explicitModel == "xgboost"
                        }()

                        var hp = QSARHyperparameters()
                        hp.applyDefaults(for: kind)
                        hp.splitKind = (inv.string("split") == "random") ? .random : .scaffold
                        if let cv = inv.int("cv") { hp.cvFolds = cv }
                        if let test = inv.double("test") { hp.testFraction = test }
                        if inv.string("loss") == "huber" { hp.useHuberLoss = true }
                        if let leaves = inv.int("leaves") { hp.maxLeaves = leaves }
                        if let boost = explicitBoost {
                            switch boost {
                            case "leafwise":    hp.boostPolicy = .leafwise
                            case "oblivious":   hp.boostPolicy = .oblivious
                            case "extra_trees": hp.boostPolicy = .extraTrees
                            case "dart":        hp.boostPolicy = .dart
                            default:            hp.boostPolicy = .ensemble
                            }
                        }
                        if let lin = explicitLinear { hp.linearLeaves = lin }
                        if let goss = inv.string("goss") {
                            hp.gossMode = (goss == "on") ? .on : ((goss == "off") ? .off : .auto)
                        }
                        if let efb = inv.string("efb") {
                            hp.efbMode = (efb == "on") ? .on : ((efb == "off") ? .off : .auto)
                        }
                        if let sm = inv.double("smooth") { hp.pathSmooth = sm }
                        if let tan = inv.string("tanimoto") {
                            hp.tanimotoBlend = (tan == "on") ? .on : ((tan == "off") ? .off : .auto)
                        }
                        qsar.hyperparameters = hp

                        let rec: QSARTrainedModelRecord
                        if runAuto {
                            qsar.trainingMode = .auto
                            let indices = qsar.selectedDescriptorIndices
                            let searchCfg = qsar.autoSearchConfig
                            rec = try await Task.detached(priority: .userInitiated) {
                                try QSAREngine.autoTrain(
                                    dataset: dataset,
                                    descriptorIndices: indices,
                                    baseHyperparameters: hp,
                                    searchConfig: searchCfg
                                )
                            }.value
                        } else {
                            qsar.trainingMode = .custom
                            if let featMode = explicitFeatures {
                                switch featMode {
                                case "recommended":     qsar.applyFeaturePreset(.recommended)
                                case "wave+autocorr2d": qsar.applyFeaturePreset(.waveAutocorr)
                                case "wave":            qsar.applyFeaturePreset(.waveOnly)
                                case "autocorr2d":      qsar.applyFeaturePreset(.autocorrOnly)
                                case "pharmfp":         qsar.applyFeaturePreset(.pharmOnly)
                                case "fingerprints":    qsar.applyFeaturePreset(.fingerprintsOnly)
                                case "hybrid":          qsar.applyFeaturePreset(.hybrid)
                                default:                qsar.applyFeaturePreset(.cchemOnly)
                                }
                            }
                            if let bits = inv.int("bits") {
                                qsar.featureSpec.morganBits = bits
                                qsar.invalidateDescriptorCache()
                            }
                            guard let matrix = await qsar.computeDescriptorsForSelectedDataset() else {
                                throw ConsoleError(qsar.errorMessage ?? "Feature computation failed")
                            }
                            rec = try await Task.detached(priority: .userInitiated) {
                                try QSAREngine.train(
                                    dataset: dataset,
                                    matrix: matrix,
                                    hyperparameters: hp,
                                    modelName: "\(kind.shortName) · \(dataset.name)"
                                )
                            }.value
                        }
                        qsar.trainedModels.insert(rec, at: 0)
                        qsar.selectedModelID = rec.id

                        let gpuTag = rec.usedMetalGPU ? " [Metal GPU · \(rec.hyperparameters.boostPolicy.shortName)\(rec.hyperparameters.linearLeaves ? " + Linear" : "")]" : ""
                        let iterTag = rec.bestIteration.map { ", \($0) trees" } ?? ""
                        let thrTag = rec.classificationThreshold.map { String(format: ", thr=%.2f", $0) } ?? ""
                        let featTag = rec.featureSpec.summary(cchemCount: rec.inputDescriptorIndices.count)
                        let modePrefix = (rec.autoSearchLeaderboard != nil) ? "Auto-QSAR winner: " : "Trained "
                        inv.emit(.success, "\(modePrefix)\(rec.hyperparameters.modelKind.title)\(gpuTag) in \(Int(rec.trainingTimeMs)) ms (\(rec.selectedFeatureCount)/\(rec.inputDescriptorNames.count) features: \(featTag)\(iterTag)\(thrTag))")

                        if let board = rec.autoSearchLeaderboard, !board.isEmpty {
                            inv.emit(.output, "  Auto-QSAR Leaderboard (ranked strictly on \(rec.hyperparameters.cvFolds)-fold CV):")
                            for (idx, c) in board.enumerated() {
                                let star = c.isWinner ? "★" : " "
                                let paddedName = c.name.count >= 44
                                    ? String(c.name.prefix(44))
                                    : c.name + String(repeating: " ", count: 44 - c.name.count)
                                if rec.isBinary, let auc = c.cvRocAuc {
                                    let ba = c.cvBalancedAccuracy.map { String(format: " Bal=%.1f%%", $0 * 100.0) } ?? ""
                                    inv.emit(.output, String(format: "    %@ #%d [S%d] %@ CV AUC=%.3f%@ (%.1fs)",
                                                             star, idx + 1, c.stage, paddedName, auc, ba, c.elapsedMs / 1000.0))
                                } else {
                                    inv.emit(.output, String(format: "    %@ #%d [S%d] %@ CV Q²=%.3f  RMSE=%.3f  ρ=%.3f (%.1fs)",
                                                             star, idx + 1, c.stage, paddedName, c.cvR2, c.cvRMSE, c.cvSpearman, c.elapsedMs / 1000.0))
                                }
                            }
                        }
                        var trainLine = String(format: "  Train (n=%d): R²=%.3f  RMSE=%.3f  MAE=%.3f",
                                               rec.trainMetrics.sampleCount, rec.trainMetrics.r2, rec.trainMetrics.rmse, rec.trainMetrics.mae)
                        if let auc = rec.trainMetrics.rocAuc { trainLine += String(format: "  ROC-AUC=%.3f", auc) }
                        inv.emit(.output, trainLine)

                        if rec.cvMetrics.sampleCount > 0 {
                            var cvLine = String(format: "  %d-Fold CV (n=%d): Q²=%.3f  RMSE=%.3f  Spearman=%.3f",
                                                hp.cvFolds, rec.cvMetrics.sampleCount, rec.cvMetrics.r2, rec.cvMetrics.rmse, rec.cvMetrics.spearmanRho)
                            if let auc = rec.cvMetrics.rocAuc { cvLine += String(format: "  ROC-AUC=%.3f", auc) }
                            if let ba = rec.cvMetrics.balancedAccuracy { cvLine += String(format: "  BalAcc=%.3f", ba) }
                            inv.emit(.output, cvLine)
                        }
                        if rec.testMetrics.sampleCount > 0 {
                            var line = String(format: "  Test (n=%d): R²=%.3f  RMSE=%.3f  MAE=%.3f  Spearman=%.3f",
                                              rec.testMetrics.sampleCount, rec.testMetrics.r2, rec.testMetrics.rmse, rec.testMetrics.mae, rec.testMetrics.spearmanRho)
                            if let auc = rec.testMetrics.rocAuc { line += String(format: "  ROC-AUC=%.3f", auc) }
                            if let ba = rec.testMetrics.balancedAccuracy { line += String(format: "  BalAcc=%.3f", ba) }
                            inv.emit(.output, line)
                        }
                        let top5 = rec.featureImportances.prefix(5).map { String(format: "%@ (%.1f%%)", $0.name, $0.importance * 100) }
                        inv.emit(.output, "  Top features: \(top5.joined(separator: ", "))")
                    }
                ),
                ConsoleForm(
                    path: ["predict"],
                    summary: "Predict target property for a SMILES string using the active QSAR model",
                    arguments: [
                        ConsoleParameter(name: "smiles", type: .string, summary: "SMILES string to predict")
                    ],
                    run: { inv in
                        let qsar = inv.viewModel.qsar
                        guard let model = qsar.selectedModel else {
                            throw ConsoleError("No trained QSAR model — run 'qsar train' first")
                        }
                        guard let smi = inv.string("smiles") else {
                            throw ConsoleError("Missing SMILES string")
                        }
                        let rows = try await Task.detached(priority: .userInitiated) {
                            try QSAREngine.predict(model: model, inputs: [(nil, "Query", smi, nil)])
                        }.value
                        guard let first = rows.first else {
                            throw ConsoleError("Could not parse SMILES '\(smi)'")
                        }
                        let ad = first.inDomain ? "In Domain" : "Out of AD"
                        inv.emit(.success, String(format: "%@ (%@): %.4f ± %.4f [%@, d=%.2f]",
                                                  model.targetName, model.hyperparameters.modelKind.shortName,
                                                  first.predictedValue, first.uncertainty, ad, first.applicabilityDistance))
                    }
                ),
                ConsoleForm(
                    path: ["export"],
                    summary: "Write the active model's evaluation set — one row per compound with observed, predicted and applicability domain",
                    arguments: [
                        ConsoleParameter(name: "file", type: .path, summary: "Output file (.csv or .json; JSON also carries the metrics)",
                                         completion: .path(extensions: ["csv", "json"]))
                    ],
                    run: { inv in
                        guard let model = inv.viewModel.qsar.selectedModel else {
                            throw ConsoleError("No trained QSAR model — run 'qsar train' first")
                        }
                        let url = inv.requiredURL("file")
                        let ext = url.pathExtension.lowercased()
                        guard ext == "csv" || ext == "json" else {
                            throw ConsoleError("cannot export a QSAR evaluation set as '.\(ext.isEmpty ? "(none)" : ext)' — use .csv or .json")
                        }
                        guard !model.validationPoints.isEmpty else {
                            throw ConsoleError("'\(model.name)' holds no validation points to export")
                        }
                        let text = ext == "json" ? try qsarEvaluationJSON(model) : qsarEvaluationCSV(model)
                        try writeFile(url) { try text.write(to: url, atomically: true, encoding: .utf8) }
                        let tested = model.validationPoints.filter(\.isTest).count
                        inv.emit(.success, "Wrote \(model.validationPoints.count) compounds (\(tested) held-out test) to \(url.path)")
                    }
                )
            ],
            examples: [
                "qsar descriptors",
                "qsar fetch moleculenet esol",
                "qsar fetch chembl CHEMBL203 metric=ic50 max=500",
                "qsar fetch wikipedia Benzodiazepines property=mp",
                "qsar train model=gbdt split=scaffold cv=5",
                "qsar predict \"CC(=O)Oc1ccccc1C(=O)O\"",
                "qsar export esol_gbdt.json"
            ]
        )
    }

    // MARK: - Evaluation-set export

    /// One row per validation compound: identity, the observed and predicted target, and its applicability domain.
    private static func qsarEvaluationCSV(_ model: QSARTrainedModelRecord) -> String {
        let headers = ["name", "smiles", "scaffold", "split", "observed", "predicted", "cv_predicted",
                       "residual", "ad_distance", "in_domain"]
        func field(_ text: String) -> String {
            text.contains(where: { $0 == "," || $0 == "\"" || $0 == "\n" || $0 == "\r" })
                ? "\"" + text.replacingOccurrences(of: "\"", with: "\"\"") + "\"" : text
        }
        let lines = model.validationPoints.map { p -> String in
            [
                p.name, p.smiles, p.scaffold, p.isTest ? "test" : "train",
                String(format: "%.6f", p.observed), String(format: "%.6f", p.predicted),
                p.cvPredicted.map { String(format: "%.6f", $0) } ?? "",
                String(format: "%.6f", p.residual), String(format: "%.4f", p.applicabilityDistance),
                p.inDomain ? "yes" : "no"
            ].map(field).joined(separator: ",")
        }
        return ([headers.joined(separator: ",")] + lines).joined(separator: "\n") + "\n"
    }

    /// The same rows as the CSV plus the model's identity and its train / CV / test metrics.
    private static func qsarEvaluationJSON(_ model: QSARTrainedModelRecord) throws -> String {
        struct Metrics: Encodable {
            let r2: Double, rmse: Double, mae: Double, pearsonR: Double, spearmanRho: Double
            let rocAuc: Double?, balancedAccuracy: Double?, sampleCount: Int
            init(_ m: QSARMetricsSummary) {
                r2 = m.r2; rmse = m.rmse; mae = m.mae; pearsonR = m.pearsonR; spearmanRho = m.spearmanRho
                rocAuc = m.rocAuc; balancedAccuracy = m.balancedAccuracy; sampleCount = m.sampleCount
            }
        }
        struct Point: Encodable {
            let name: String, smiles: String, scaffold: String, split: String
            let observed: Double, predicted: Double, cvPredicted: Double?
            let adDistance: Double, inDomain: Bool
        }
        struct Payload: Encodable {
            let model: String, dataset: String, target: String, units: String
            let binary: Bool, modelKind: String, split: String, cvFolds: Int
            let featureCount: Int, selectedFeatureCount: Int, scaffolds: Int
            let trainingTimeMs: Double, usedMetalGPU: Bool, applicabilityThreshold: Double
            let train: Metrics, cv: Metrics, test: Metrics
            let points: [Point]
        }
        let payload = Payload(
            model: model.name, dataset: model.datasetName, target: model.targetName, units: model.targetUnits,
            binary: model.isBinary, modelKind: model.hyperparameters.modelKind.title,
            split: model.hyperparameters.splitKind == .scaffold ? "scaffold" : "random",
            cvFolds: model.hyperparameters.cvFolds,
            featureCount: model.inputDescriptorNames.count, selectedFeatureCount: model.selectedFeatureCount,
            scaffolds: model.numScaffolds, trainingTimeMs: model.trainingTimeMs, usedMetalGPU: model.usedMetalGPU,
            applicabilityThreshold: model.applicabilityThreshold,
            train: Metrics(model.trainMetrics), cv: Metrics(model.cvMetrics), test: Metrics(model.testMetrics),
            points: model.validationPoints.map {
                Point(name: $0.name, smiles: $0.smiles, scaffold: $0.scaffold, split: $0.isTest ? "test" : "train",
                      observed: $0.observed, predicted: $0.predicted, cvPredicted: $0.cvPredicted,
                      adDistance: $0.applicabilityDistance, inDomain: $0.inDomain)
            }
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let text = String(data: try encoder.encode(payload), encoding: .utf8) else {
            throw ConsoleError("could not encode the evaluation set as JSON")
        }
        return text
    }
}
