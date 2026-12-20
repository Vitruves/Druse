// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import CryptoKit
import Foundation
import Metal

/// Loads MicrostateGPS v2 ensemble weights ("PKM2" v2, IEEE-754 float16, pre-transposed)
/// from `PkaGNN.weights` into Metal buffers.
///
/// Binary format (from Training/pka_microstate/export_metal_gps.py):
///   Header (32 bytes):
///     "PKM2" | version(2) | numModels | hiddenDim(160) | numLayers(6) | numHeads(8)
///     | tensorsPerModel(174) | totalHalfs
///   Offset table: numModels * tensorsPerModel * (offset: u32, count: u32) in float16 elements
///   Payload:      totalHalfs * 2 bytes (float16, 2D weights pre-transposed [inDim, outDim])
///   Footer:       32-byte SHA-256 digest of (Header + Offset table + Payload)
struct PKaGNNWeightLoader {

    struct LoadedWeights {
        let weightBuffer: MTLBuffer
        let entryBuffer: MTLBuffer
        let numModels: Int
        let tensorsPerModel: Int
        let totalHalfs: Int
    }

    static let expectedHiddenDim = 160
    static let expectedNumLayers = 6
    static let expectedNumHeads = 8
    static let expectedTensorsPerModel = 174

    /// Exact float16 element counts per tensor for one MicrostateGPS v2 model (174 tensors).
    static let expectedCountsPerModel: [Int] = {
        let d = expectedHiddenDim       // 160
        let ffn = 320
        let rd = d / 2                  // 80
        var c: [Int] = [
            // Atom encoder (5)
            55 * d, d, d, d * d, d,
            // Edge encoder (5)
            14 * d, d, d, d * d, d,
        ]
        for layer in 0..<expectedNumLayers {
            let updateEdge = layer < (expectedNumLayers - 1)
            c += [
                d, d,                   // norm_h, norm_e
                d * d, d * d,           // w_src, w_dst
                d * d, d,               // w_edge
                d * d, d,               // w_msg
                d * d, d,               // w_node_out
            ]
            if updateEdge {
                c += [d * d, d]         // w_edge_out
            }
            c += [
                d * (3 * d), 3 * d,     // qkv
                d * d, d,               // proj
                12 * expectedNumHeads,  // spd_bias [12, 8]
                d,                      // norm_ffn
                d * (2 * ffn), 2 * ffn, // ffn.w_gate_up
                ffn * d, d,             // ffn.w_down
                d, d,                   // gamma_local, gamma_global
            ]
            if updateEdge {
                c.append(d)             // gamma_edge
            }
            c.append(d)                 // gamma_ffn
        }
        c += [
            d,                          // final_norm
            d * rd, rd, rd, 1,          // atom_energy_head
            d, 1,                       // pool_gate
            (d + 3) * rd, rd, rd, 1,    // global_energy_head
        ]
        return c
    }()

    static func loadFromBundle(device: MTLDevice) -> LoadedWeights? {
        guard let url = Bundle.main.url(forResource: "PkaGNN", withExtension: "weights") else {
            print("[PKaGNN] PkaGNN.weights not found in bundle")
            return nil
        }
        return load(from: url, device: device)
    }

    static func load(from url: URL, device: MTLDevice) -> LoadedWeights? {
        guard let data = try? Data(contentsOf: url) else {
            print("[PKaGNN] Failed to read: \(url.path)")
            return nil
        }

        let headerSize = 32
        let shaSize = SHA256.byteCount
        guard data.count >= headerSize + shaSize else {
            print("[PKaGNN] File too small: \(data.count) bytes")
            return nil
        }

        let magic = String(data: data[0..<4], encoding: .ascii) ?? ""
        guard magic == "PKM2" else {
            print("[PKaGNN] Invalid magic: '\(magic)' (expected 'PKM2')")
            return nil
        }

        let headerVals: (version: UInt32, numModels: UInt32, hiddenDim: UInt32,
                         numLayers: UInt32, numHeads: UInt32, tensorsPerModel: UInt32, totalHalfs: UInt32) =
            data.withUnsafeBytes { raw in
                (
                    raw.loadUnaligned(fromByteOffset: 4, as: UInt32.self),
                    raw.loadUnaligned(fromByteOffset: 8, as: UInt32.self),
                    raw.loadUnaligned(fromByteOffset: 12, as: UInt32.self),
                    raw.loadUnaligned(fromByteOffset: 16, as: UInt32.self),
                    raw.loadUnaligned(fromByteOffset: 20, as: UInt32.self),
                    raw.loadUnaligned(fromByteOffset: 24, as: UInt32.self),
                    raw.loadUnaligned(fromByteOffset: 28, as: UInt32.self)
                )
            }

        guard headerVals.version == 2 else {
            print("[PKaGNN] Unsupported PKM2 version: \(headerVals.version)")
            return nil
        }
        guard headerVals.numModels >= 1,
              Int(headerVals.hiddenDim) == expectedHiddenDim,
              Int(headerVals.numLayers) == expectedNumLayers,
              Int(headerVals.numHeads) == expectedNumHeads,
              Int(headerVals.tensorsPerModel) == expectedTensorsPerModel else {
            print("[PKaGNN] Architecture mismatch in PKM2 header: \(headerVals)")
            return nil
        }

        let numModels = Int(headerVals.numModels)
        let tensorsPerModel = Int(headerVals.tensorsPerModel)
        let numTensors = numModels * tensorsPerModel
        let totalHalfs = Int(headerVals.totalHalfs)
        let tableSize = numTensors * 8
        let payloadBytes = totalHalfs * 2
        let bodySize = headerSize + tableSize + payloadBytes

        guard data.count == bodySize + shaSize else {
            print("[PKaGNN] Size mismatch: got \(data.count) bytes, expected \(bodySize + shaSize)")
            return nil
        }

        // Verify SHA-256 integrity footer
        let expectedDigest = data.suffix(shaSize)
        let actualDigest = SHA256.hash(data: data.prefix(bodySize))
        guard actualDigest.elementsEqual(expectedDigest) else {
            print("[PKaGNN] SHA-256 checksum mismatch for \(url.lastPathComponent)")
            return nil
        }

        var entries = [ModelWeightEntry]()
        entries.reserveCapacity(numTensors)
        data.withUnsafeBytes { raw in
            for i in 0..<numTensors {
                let off = headerSize + i * 8
                let offset = raw.loadUnaligned(fromByteOffset: off, as: UInt32.self)
                let count = raw.loadUnaligned(fromByteOffset: off + 4, as: UInt32.self)
                entries.append(ModelWeightEntry(offset: offset, count: count))
            }
        }

        var expectedAll: [Int] = []
        expectedAll.reserveCapacity(numTensors)
        for _ in 0..<numModels {
            expectedAll.append(contentsOf: expectedCountsPerModel)
        }
        guard ModelWeightEntry.validateEntries(
            entries, totalFloats: totalHalfs, expectedCounts: expectedAll, tag: "PKaGNN"
        ) else { return nil }

        let dataStart = headerSize + tableSize
        guard let weightBuffer = data.withUnsafeBytes({ rawBuf -> MTLBuffer? in
            device.makeBuffer(
                bytes: rawBuf.baseAddress!.advanced(by: dataStart),
                length: payloadBytes,
                options: .storageModeShared
            )
        }) else {
            print("[PKaGNN] Failed to allocate Metal weight buffer (\(payloadBytes) bytes)")
            return nil
        }

        let entryBytes = entries.count * MemoryLayout<ModelWeightEntry>.stride
        guard let entryBuffer = device.makeBuffer(bytes: &entries, length: entryBytes, options: .storageModeShared) else {
            print("[PKaGNN] Failed to allocate Metal entry buffer")
            return nil
        }

        let mb = Double(payloadBytes) / (1024.0 * 1024.0)
        print(String(format: "[PKaGNN] Loaded MicrostateGPS PKM2 v2: %d models x %d tensors (%.2f MB fp16)",
                     numModels, tensorsPerModel, mb))
        return LoadedWeights(
            weightBuffer: weightBuffer,
            entryBuffer: entryBuffer,
            numModels: numModels,
            tensorsPerModel: tensorsPerModel,
            totalHalfs: totalHalfs
        )
    }
}
