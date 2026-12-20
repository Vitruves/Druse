// SPDX-License-Identifier: Apache-2.0
import AppKit
import XCTest

extension XCTestCase {
    /// The standalone XCTest runner can export PNGs without an xcresult activity.
    @MainActor
    func saveSnapshot(_ png: Data, named name: String) throws {
        let image = try XCTUnwrap(NSImage(data: png))
        XCTAssertGreaterThan(image.size.width, 0)
        XCTAssertGreaterThan(image.size.height, 0)
        if let directory = ProcessInfo.processInfo.environment["DRUSE_TEST_SNAPSHOTS"], !directory.isEmpty {
            let url = URL(fileURLWithPath: directory, isDirectory: true)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            try png.write(to: url.appendingPathComponent(name).appendingPathExtension("png"), options: .atomic)
            return
        }
        let attachment = XCTAttachment(image: image)
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }
}
