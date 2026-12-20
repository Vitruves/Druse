// SPDX-License-Identifier: Apache-2.0
import XCTest
@testable import Druse

final class SessionLogTests: XCTestCase {
    func testSessionLookupValidatesCachedFileAndScansAgainAfterADayChange() throws {
        let fm = FileManager.default
        let suite = UUID().uuidString
        let settings = try XCTUnwrap(UserDefaults(suiteName: suite))
        let dir = fm.temporaryDirectory.appendingPathComponent(suite, isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: false)
        defer {
            try? fm.removeItem(at: dir)
            settings.removePersistentDomain(forName: suite)
        }
        func log(_ index: Int) throws -> URL {
            let url = dir.appendingPathComponent("druse_2026-01-01_120000_000_\(index).log")
            try "running".write(to: url, atomically: true, encoding: .utf8)
            return url
        }
        let first = try log(1)
        XCTAssertNil(LogSettings.previousSession(excluding: first, defaults: settings))
        let second = try log(2)
        XCTAssertEqual(LogSettings.previousSession(excluding: second, defaults: settings)?.lastPathComponent,
                       first.lastPathComponent)
        try fm.removeItem(at: second)
        try fm.createSymbolicLink(at: second, withDestinationURL: first)
        let third = try log(3)
        XCTAssertEqual(LogSettings.previousSession(excluding: third, defaults: settings)?.lastPathComponent,
                       first.lastPathComponent)
        let future = Date().addingTimeInterval((Double(LogSettings.retentionDays) + 1) * 86400)
        let current = try log(4)
        XCTAssertNil(LogSettings.previousSession(excluding: current, now: future, defaults: settings))
        XCTAssertFalse(fm.fileExists(atPath: first.path))
        XCTAssertFalse(fm.fileExists(atPath: third.path))
        XCTAssertTrue(fm.fileExists(atPath: current.path))
    }

    func testCrashLookupExcludesThisProcessAndSkipsUnrelatedFiles() throws {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: dir) }
        let previous = dir.appendingPathComponent("druse_2026-01-01_120000.log")
        let current = dir.appendingPathComponent("druse_2026-01-01_120000_000_1234.log")
        let other = dir.appendingPathComponent("notes.log")
        let link = dir.appendingPathComponent("druse_2026-01-01_120001.log")
        try "=== CRASH: SIGNAL ===".write(to: previous, atomically: true, encoding: .utf8)
        try "running".write(to: current, atomically: true, encoding: .utf8)
        try "unrelated".write(to: other, atomically: true, encoding: .utf8)
        try fm.createSymbolicLink(at: link, withDestinationURL: other)
        let selected = try XCTUnwrap(LogSettings.pruneOldLogs(in: dir, excluding: current))
        XCTAssertEqual(selected.lastPathComponent, previous.lastPathComponent)
        XCTAssertTrue(try XCTUnwrap(CrashReporter.crashSummary(in: selected)).contains("SIGNAL"))
        XCTAssertNil(CrashReporter.crashSummary(in: current))

        let future = Date().addingTimeInterval((Double(LogSettings.retentionDays) + 1) * 86400)
        XCTAssertNil(LogSettings.pruneOldLogs(in: dir, excluding: current, now: future))
        XCTAssertFalse(fm.fileExists(atPath: previous.path))
        XCTAssertTrue(fm.fileExists(atPath: current.path))
        XCTAssertTrue(fm.fileExists(atPath: other.path))
        XCTAssertTrue(fm.fileExists(atPath: link.path))
    }
}
