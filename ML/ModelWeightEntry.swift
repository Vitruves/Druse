// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

extension ModelWeightEntry {
    /// Validate tensor sizes and bounds before passing the packed buffer to Metal.
    static func validateEntries(
        _ entries: [ModelWeightEntry],
        totalFloats: Int,
        expectedCounts: [Int],
        tag: String
    ) -> Bool {
        guard entries.count >= expectedCounts.count else {
            print("[\(tag)] Weight file has \(entries.count) tensors, expected at least \(expectedCounts.count)")
            return false
        }
        for (i, entry) in entries.enumerated() {
            if Int(entry.offset) + Int(entry.count) > totalFloats {
                print("[\(tag)] Tensor \(i) (offset \(entry.offset), count \(entry.count)) overruns \(totalFloats) floats")
                return false
            }
            if i < expectedCounts.count && Int(entry.count) != expectedCounts[i] {
                print("[\(tag)] Tensor \(i) has \(entry.count) floats, expected \(expectedCounts[i]) — architecture mismatch")
                return false
            }
        }
        return true
    }
}
