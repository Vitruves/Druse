// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import XCTest
@testable import Druse

final class QSARTests: XCTestCase {

    func testCchemDescriptorCatalogIsPopulated() {
        let catalog = QSAREngine.descriptorCatalog
        XCTAssertGreaterThan(catalog.count, 1000, "Expected 1000+ cchem descriptors in catalog")
        XCTAssertFalse(QSAREngine.descriptorCategories.isEmpty)
        XCTAssertTrue(catalog.contains { $0.name == "MolecularWeight" || $0.name == "CarbonCount" })
    }

    func testCchemCanonicalizationAndMurckoScaffold() {
        let c1 = QSAREngine.canonicalizeSMILES("c1ccccc1", sanitize: true)
        let c2 = QSAREngine.canonicalizeSMILES("C1=CC=CC=C1", sanitize: true)
        XCTAssertNotNil(c1)
        XCTAssertEqual(c1, c2)

        let scaffold = QSAREngine.murckoScaffold("CC(=O)Oc1ccccc1C(=O)O")
        XCTAssertFalse(scaffold.isEmpty, "Aspirin should produce a benzene Murcko scaffold")
    }

    func testBatchDescriptorComputationHandlesDiverseMolecules() throws {
        let smiles = [
            "CCO",
            "CC(=O)Oc1ccccc1C(=O)O",
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            "c1ccc2ccccc2c1",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
        ]
        let allIndices = QSAREngine.descriptorCatalog.map(\.id)
        let matrix = try QSAREngine.computeDescriptors(smilesList: smiles, descriptorIndices: allIndices, sanitize: true)

        XCTAssertEqual(matrix.moleculeCount, smiles.count)
        XCTAssertEqual(matrix.featureCount, allIndices.count)
        XCTAssertTrue(matrix.validMask.allSatisfy { $0 })

        // Verify consecutive rows differ (guard against stale thread-local caches)
        let row0 = Array(matrix.values[0..<allIndices.count])
        let row1 = Array(matrix.values[allIndices.count..<(2 * allIndices.count)])
        XCTAssertNotEqual(row0, row1)
    }

    func testAllFiveQSARModelsTrainValidateAndSerialize() throws {
        // Synthetic dataset where target correlates strongly with molecular size & lipophilicity
        let smilesSet = [
            "C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC", "CCCCCCC", "CCCCCCCC",
            "CO", "CCO", "CCCO", "CCCCO", "CCCCCO", "CCCCCCO",
            "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1", "CCCCc1ccccc1",
            "c1ccc(O)cc1", "c1ccc(Cl)cc1", "c1ccc(F)cc1", "c1ccc(Br)cc1", "c1ccc(C(=O)O)cc1",
            "c1ccc2ccccc2c1", "Cc1ccc2ccccc2c1", "c1ccncc1", "Cc1ccncc1", "c1ccc(N)cc1",
            "CC(=O)O", "CCC(=O)O", "CCCC(=O)O", "CC(=O)OC", "CC(=O)OCC", "CC(=O)OCCC",
            "CCN", "CCCN", "CCCCN", "CCCCCN", "c1ccc(OC)cc1"
        ]

        // Compute MolecularWeight + CarbonCount proxy target from cchem itself
        let allIndices = QSAREngine.descriptorCatalog.map(\.id)
        let matrix = try QSAREngine.computeDescriptors(smilesList: smilesSet, descriptorIndices: allIndices, sanitize: true)
        let mwPos = QSAREngine.descriptorCatalog.firstIndex { $0.name == "MolecularWeight" } ?? 0

        let compounds: [QSARCompound] = smilesSet.enumerated().map { i, smi in
            let mw = matrix.values[i * allIndices.count + mwPos]
            return QSARCompound(
                name: "Mol_\(i)",
                smiles: smi,
                canonicalSMILES: QSAREngine.canonicalizeSMILES(smi) ?? smi,
                scaffoldSMILES: QSAREngine.murckoScaffold(smi),
                targetValue: mw / 20.0
            )
        }
        let dataset = QSARDataset(
            name: "SyntheticMW",
            source: .csv,
            targetName: "ScaledMW",
            targetUnits: "a.u.",
            compounds: compounds
        )

        for kind in QSARModelKind.allCases {
            var hp = QSARHyperparameters()
            hp.applyDefaults(for: kind)
            hp.splitKind = .random
            hp.cvFolds = 3
            hp.testFraction = 0.2
            hp.numTrees = 30
            hp.maxFeatures = 80

            let rec = try QSAREngine.train(
                dataset: dataset,
                matrix: matrix,
                hyperparameters: hp,
                modelName: "Test_\(kind.shortName)"
            )
            XCTAssertGreaterThan(rec.selectedFeatureCount, 0)
            XCTAssertGreaterThan(rec.trainMetrics.r2, 0.70, "\(kind.shortName) train R² too low")
            XCTAssertGreaterThan(rec.testMetrics.r2, 0.50, "\(kind.shortName) test R² too low")
            XCTAssertFalse(rec.serializedModelJSON.isEmpty)

            // Verify prediction round-trip through serialized model JSON
            let preds = try QSAREngine.predict(
                model: rec,
                inputs: [(nil, "Benzene", "c1ccccc1", nil), (nil, "Naphthalene", "c1ccc2ccccc2c1", nil)]
            )
            XCTAssertEqual(preds.count, 2)
            XCTAssertLessThan(preds[0].predictedValue, preds[1].predictedValue,
                              "\(kind.shortName) should rank Naphthalene above Benzene")
        }
    }

    func testWikipediaChemboxExtraction() {
        let wikitext = """
        {{Chembox
        | Name = Aspirin
        | SMILES = CC(=O)Oc1ccccc1C(=O)O
        | MeltingPtC = 135–136<ref>Merck Index</ref>
        | LogP = 1.19
        | pKa = 3.5
        }}
        """
        let mp = QSARDatasetService.extractChemboxDrugbox(title: "Aspirin", wikitext: wikitext, property: .meltingPoint)
        XCTAssertNotNil(mp)
        XCTAssertEqual(mp?.smiles, "CC(=O)Oc1ccccc1C(=O)O")
        XCTAssertEqual(mp?.value ?? 0, 135.5, accuracy: 0.01)

        let logp = QSARDatasetService.extractChemboxDrugbox(title: "Aspirin", wikitext: wikitext, property: .logP)
        XCTAssertEqual(logp?.value ?? 0, 1.19, accuracy: 0.001)
    }

    func testRFC4180CSVParsingHandlesQuotedCommas() {
        let csv = """
        name,smiles,expt
        "1,2-dichloroethane","ClCCCl",-1.79
        "benzene","c1ccccc1",-0.87
        """
        let rows = QSARDatasetService.parseRFC4180CSV(csv)
        XCTAssertEqual(rows.count, 3)
        XCTAssertEqual(rows[1][0], "1,2-dichloroethane")
        XCTAssertEqual(rows[1][1], "ClCCCl")
        XCTAssertEqual(rows[1][2], "-1.79")
    }

    func testStreamingImportSupportsSDFSMITSVAndCSV() throws {
        let tmp = FileManager.default.temporaryDirectory
        // 1. Headerless SMI (tab/space separated)
        let smiURL = tmp.appendingPathComponent("test_qsar_\(UUID().uuidString).smi")
        try "CCO\tEthanol\t-0.31\nc1ccccc1\tBenzene\t2.13\nCC(=O)O\tAceticAcid\t-0.17\n"
            .write(to: smiURL, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: smiURL) }

        let smiPreview = try QSARDatasetService.inspectDatabaseFile(url: smiURL)
        XCTAssertEqual(smiPreview.format, .smi)
        XCTAssertFalse(smiPreview.hasHeader)
        XCTAssertEqual(smiPreview.headers.count, 3)

        let smiOpts = QSARDatasetService.FileImportOptions(
            format: .smi,
            hasHeader: false,
            smilesColumn: smiPreview.headers[0],
            targetColumn: smiPreview.headers[2],
            nameColumn: smiPreview.headers[1]
        )
        let smiDS = try QSARDatasetService.loadDatabaseFile(url: smiURL, options: smiOpts)
        XCTAssertEqual(smiDS.compounds.count, 3)
        XCTAssertEqual(smiDS.source, .smi)

        // 2. SDF with MolBlock + > <pIC50> tag
        let sdfURL = tmp.appendingPathComponent("test_qsar_\(UUID().uuidString).sdf")
        let sdfContent = """
        Ethanol
          DruseTest

          3  2  0  0  0  0  0  0  0  0999 V2000
            0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
            1.5400    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
            2.3100    1.2100    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
          1  2  1  0  0  0  0
          2  3  1  0  0  0  0
        M  END
        > <pIC50>
        6.45

        $$$$
        Methanol
          DruseTest

          2  1  0  0  0  0  0  0  0  0999 V2000
            0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
            1.4300    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
          1  2  1  0  0  0  0
        M  END
        > <pIC50>
        5.10

        $$$$
        """
        try sdfContent.write(to: sdfURL, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: sdfURL) }

        let sdfPreview = try QSARDatasetService.inspectDatabaseFile(url: sdfURL)
        XCTAssertEqual(sdfPreview.format, .sdf)
        XCTAssertTrue(sdfPreview.headers.contains(QSARDatasetService.sdfMolBlockColumn))
        XCTAssertTrue(sdfPreview.headers.contains("pIC50"))
        XCTAssertEqual(sdfPreview.guessedTargetColumn, "pIC50")

        let sdfOpts = QSARDatasetService.FileImportOptions(
            format: .sdf,
            smilesColumn: QSARDatasetService.sdfMolBlockColumn,
            targetColumn: "pIC50",
            nameColumn: QSARDatasetService.sdfTitleColumn
        )
        let sdfDS = try QSARDatasetService.loadDatabaseFile(url: sdfURL, options: sdfOpts)
        XCTAssertEqual(sdfDS.compounds.count, 2)
        XCTAssertEqual(sdfDS.source, .sdf)
    }

    func testFingerprintsAndHybridXGBoostMetalRoundTrip() throws {
        let smiles = [
            "CCO", "CCCO", "CCCCO", "CCCCCO", "CCCCCCO", "CCCCCCCO",
            "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1",
            "c1ccc(Cl)cc1", "c1ccc(Br)cc1", "c1ccc(F)cc1", "c1ccc(O)cc1",
            "c1ccc2ccccc2c1", "Cc1ccc2ccccc2c1", "c1ccncc1", "Cc1ccncc1",
            "CC(=O)O", "CCC(=O)O", "CCCC(=O)O", "CC(=O)OC", "CC(=O)OCC", "c1ccc(OC)cc1"
        ]
        let spec = QSARFeatureSpec(
            useCchemDescriptors: true,
            useWaveFP: false,
            useAutocorr2D: false,
            useMorganECFP: true,
            morganRadius: 2,
            morganBits: 1024,
            useMACCS: true
        )
        let descIdx = QSAREngine.descriptorCatalog.map(\.id)
        let matrix = try QSAREngine.computeFeatures(
            smilesList: smiles,
            descriptorIndices: descIdx,
            featureSpec: spec,
            sanitize: true
        )
        XCTAssertEqual(matrix.featureCount, descIdx.count + 1024 + 166)
        XCTAssertTrue(matrix.validMask.allSatisfy { $0 })

        // Binary target (aromatic = 1, aliphatic = 0) to verify Logistic XGBoost Metal
        let compounds = smiles.enumerated().map { i, smi in
            QSARCompound(
                name: "Mol_\(i)",
                smiles: smi,
                canonicalSMILES: QSAREngine.canonicalizeSMILES(smi) ?? smi,
                scaffoldSMILES: QSAREngine.murckoScaffold(smi),
                targetValue: smi.contains("c") ? 1.0 : 0.0
            )
        }
        let ds = QSARDataset(name: "AromaticBinary", source: .csv, targetName: "IsAromatic", isBinary: true, compounds: compounds)

        var hp = QSARHyperparameters()
        hp.applyDefaults(for: .xgboostMetal)
        hp.splitKind = .random
        hp.cvFolds = 3
        hp.numTrees = 30

        let rec = try QSAREngine.train(dataset: ds, matrix: matrix, hyperparameters: hp, modelName: "XGB_Binary")
        XCTAssertGreaterThan(rec.trainMetrics.rocAuc ?? 0, 0.90)

        let preds = try QSAREngine.predict(
            model: rec,
            inputs: [(nil, "Benzene", "c1ccccc1", nil), (nil, "Ethanol", "CCO", nil)]
        )
        XCTAssertEqual(preds.count, 2)
        XCTAssertGreaterThan(preds[0].predictedValue, preds[1].predictedValue)
    }

    func testWaveFPAndAutocorr2DRecommendedRoundTrip() throws {
        let smiles = [
            "CCO", "CCCO", "CCCCO", "CCCCCO", "CCCCCCO", "CCCCCCCO",
            "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1",
            "c1ccc(Cl)cc1", "c1ccc(Br)cc1", "c1ccc(F)cc1", "c1ccc(O)cc1",
            "c1ccc2ccccc2c1", "Cc1ccc2ccccc2c1", "c1ccncc1", "Cc1ccncc1",
            "CC(=O)O", "CCC(=O)O", "CCCC(=O)O", "CC(=O)OC", "CC(=O)OCC", "c1ccc(OC)cc1"
        ]
        let spec = QSARFeatureSpec(
            useCchemDescriptors: false,
            useWaveFP: true,
            waveRadius: 3,
            waveChannels: 128,
            useAutocorr2D: true,
            useMorganECFP: true,
            morganRadius: 2,
            morganBits: 1024,
            useMACCS: false
        )
        let matrix = try QSAREngine.computeFeatures(
            smilesList: smiles,
            descriptorIndices: [],
            featureSpec: spec,
            sanitize: true
        )
        XCTAssertEqual(matrix.featureCount, 1024 + 310 + 1024)
        XCTAssertTrue(matrix.validMask.allSatisfy { $0 })

        let compounds = smiles.enumerated().map { i, smi in
            QSARCompound(
                name: "Mol_\(i)",
                smiles: smi,
                canonicalSMILES: QSAREngine.canonicalizeSMILES(smi) ?? smi,
                scaffoldSMILES: QSAREngine.murckoScaffold(smi),
                targetValue: smi.contains("c") ? 1.0 : 0.0
            )
        }
        let ds = QSARDataset(name: "WaveAromatic", source: .csv, targetName: "IsAromatic", isBinary: true, compounds: compounds)

        var hp = QSARHyperparameters()
        hp.applyDefaults(for: .xgboostMetal)
        hp.splitKind = .random
        hp.cvFolds = 3
        hp.numTrees = 30

        let rec = try QSAREngine.train(dataset: ds, matrix: matrix, hyperparameters: hp, modelName: "Wave_AC2D_ECFP4")
        XCTAssertGreaterThan(rec.trainMetrics.rocAuc ?? 0, 0.90)

        let preds = try QSAREngine.predict(
            model: rec,
            inputs: [(nil, "Benzene", "c1ccccc1", nil), (nil, "Ethanol", "CCO", nil)]
        )
        XCTAssertEqual(preds.count, 2)
        XCTAssertGreaterThan(preds[0].predictedValue, preds[1].predictedValue)
    }
}
