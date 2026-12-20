// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import SwiftUI

// MARK: - Log Level

enum LogLevel: String, CaseIterable, Sendable {
    case info    = "Info"
    case success = "Success"
    case warning = "Warning"
    case error   = "Error"
    case debug   = "Debug"

    var icon: String {
        switch self {
        case .info:    "info.circle.fill"
        case .success: "checkmark.circle.fill"
        case .warning: "exclamationmark.triangle.fill"
        case .error:   "xmark.octagon.fill"
        case .debug:   "ant.fill"
        }
    }

    var color: Color {
        switch self {
        case .info:    .secondary
        case .success: .green
        case .warning: .orange
        case .error:   .red
        case .debug:   .purple
        }
    }

    /// Short tag for file log lines.
    var tag: String {
        switch self {
        case .info:    "INFO"
        case .success: "OK"
        case .warning: "WARN"
        case .error:   "ERR"
        case .debug:   "DBG"
        }
    }
}

// MARK: - Log Category

enum LogCategory: String, CaseIterable, Sendable {
    case system    = "System"
    case render    = "Render"
    case pdb       = "PDB"
    case prep      = "Prep"
    case dock      = "Dock"
    case smiles    = "SMILES"
    case selection = "Selection"
    case network   = "Network"
    case molecule  = "Molecule"
}

// MARK: - Log Entry

struct LogEntry: Identifiable, Sendable {
    let id = UUID()
    let timestamp: Date
    let level: LogLevel
    let category: LogCategory
    let message: String

    var needsWriteThrough: Bool {
        level == .error || level == .warning || category == .dock
    }

    var formattedTime: String {
        Self.formatter.string(from: timestamp)
    }

    /// Full-precision timestamp for file logging: `2026-03-23 14:05:12.345`
    var fileFormattedTime: String {
        Self.formatFileTimestamp(timestamp)
    }

    /// Single formatted line for file output.
    var fileLine: String {
        "\(fileFormattedTime) [\(level.tag)] [\(category.rawValue)] \(message)"
    }

    /// Thread-safe timestamp formatter using POSIX `localtime_r` (safe from any thread/queue,
    /// avoiding data races on non-thread-safe `DateFormatter`).
    static func formatFileTimestamp(_ date: Date) -> String {
        let interval = date.timeIntervalSince1970
        let secFloor = floor(interval)
        var t = time_t(secFloor)
        let ms = Int((interval - secFloor) * 1000.0)
        var tmVal = tm()
        localtime_r(&t, &tmVal)
        return String(
            format: "%04d-%02d-%02d %02d:%02d:%02d.%03d",
            Int(tmVal.tm_year) + 1900,
            Int(tmVal.tm_mon) + 1,
            Int(tmVal.tm_mday),
            Int(tmVal.tm_hour),
            Int(tmVal.tm_min),
            Int(tmVal.tm_sec),
            max(0, min(999, ms))
        )
    }

    private static let formatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss.SSS"
        return f
    }()
}

// MARK: - Crash-Safe Synchronous Writer

/// Minimal synchronous file writer for crash handlers.
/// Uses POSIX write() with StaticString pointers inside signal handlers (no locks, no malloc).
private enum CrashLogWriter {
    nonisolated(unsafe) static var fd: Int32 = -1

    static func open(path: String) {
        fd = Darwin.open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0o644)
    }

    /// Async-signal-safe write for compile-time static literals (zero heap allocation).
    static func writeStaticSignalSafe(_ literal: StaticString) {
        let currentFD = fd
        guard currentFD >= 0 else { return }
        _ = Darwin.write(currentFD, literal.utf8Start, literal.utf8CodeUnitCount)
    }

    /// Synchronous write for normal logging / uncaught ObjC exceptions (serialized on fileQueue).
    static func writeSync(_ message: String) {
        let currentFD = fd
        guard currentFD >= 0 else { return }
        message.utf8.withContiguousStorageIfAvailable { buf in
            if let base = buf.baseAddress {
                _ = Darwin.write(currentFD, base, buf.count)
            }
        } ?? message.withCString { ptr in
            _ = Darwin.write(currentFD, ptr, strlen(ptr))
        }
    }

    static func close() {
        let currentFD = fd
        guard currentFD >= 0 else { return }
        fd = -1
        Darwin.close(currentFD)
    }
}

// MARK: - Crash Handler

/// Installs signal handlers and uncaught exception handler to capture crash info
/// into the log file before the process terminates.
enum CrashReporter {

    /// Install crash handlers. Call once at app startup.
    static func install() {
        NSSetUncaughtExceptionHandler { exception in
            let msg = """
            \n=== UNCAUGHT EXCEPTION ===
            Name: \(exception.name.rawValue)
            Reason: \(exception.reason ?? "unknown")
            Stack:\n\(exception.callStackSymbols.joined(separator: "\n"))
            === END EXCEPTION ===\n
            """
            CrashLogWriter.writeSync(msg)
        }

        // Catch fatal signals: SIGABRT (Metal asserts), SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP
        // Use sigaction instead of signal() — more reliable, not overridden by frameworks.
        let signals: [Int32] = [SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP]
        for sig in signals {
            var action = sigaction()
            action.__sigaction_u.__sa_handler = { signum in
                // Signal-safe: only POSIX write, no malloc, no ObjC
                guard CrashLogWriter.fd >= 0 else {
                    signal(signum, SIG_DFL)
                    raise(signum)
                    return
                }
                // Write crash marker using StaticString literals only (strictly async-signal-safe: no malloc/locks).
                switch signum {
                case SIGABRT: CrashLogWriter.writeStaticSignalSafe("\n=== CRASH: SIGABRT ===\n")
                case SIGSEGV: CrashLogWriter.writeStaticSignalSafe("\n=== CRASH: SIGSEGV ===\n")
                case SIGBUS:  CrashLogWriter.writeStaticSignalSafe("\n=== CRASH: SIGBUS ===\n")
                case SIGILL:  CrashLogWriter.writeStaticSignalSafe("\n=== CRASH: SIGILL ===\n")
                case SIGFPE:  CrashLogWriter.writeStaticSignalSafe("\n=== CRASH: SIGFPE ===\n")
                case SIGTRAP: CrashLogWriter.writeStaticSignalSafe("\n=== CRASH: SIGTRAP ===\n")
                default:      CrashLogWriter.writeStaticSignalSafe("\n=== CRASH: FATAL SIGNAL ===\n")
                }
                CrashLogWriter.writeStaticSignalSafe("Check log entries above for the last operation before crash.\n=== END CRASH ===\n")
                _ = fsync(CrashLogWriter.fd)
                Darwin.close(CrashLogWriter.fd)
                CrashLogWriter.fd = -1

                // Re-raise with default handler so macOS generates the .crash report
                signal(signum, SIG_DFL)
                raise(signum)
            }
            action.sa_flags = 0
            sigemptyset(&action.sa_mask)
            sigaction(sig, &action, nil)
        }
    }

    static func crashSummary(in lastLog: URL) -> String? {
        guard let content = try? String(contentsOf: lastLog, encoding: .utf8),
              content.contains("=== CRASH:") || content.contains("=== UNCAUGHT EXCEPTION ===")
        else { return nil }

        // Extract the crash block
        if let crashRange = content.range(of: "=== CRASH:", options: .backwards) {
            let crashBlock = String(content[crashRange.lowerBound...])
            let filename = lastLog.lastPathComponent
            return "Previous session (\(filename)) ended with a crash:\n\(crashBlock.prefix(500))"
        }
        if let exRange = content.range(of: "=== UNCAUGHT EXCEPTION ===", options: .backwards) {
            let exBlock = String(content[exRange.lowerBound...])
            let filename = lastLog.lastPathComponent
            return "Previous session (\(filename)) ended with an exception:\n\(exBlock.prefix(500))"
        }
        return nil
    }
}

private extension LogEntry {
    static let fileFormatterStatic: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd HH:mm:ss.SSS"
        f.locale = Locale(identifier: "en_US_POSIX")
        return f
    }()
}

// MARK: - Log Settings

/// Persistent log settings stored in UserDefaults.
struct LogSettings {
    private static let enabledKey = "logFileEnabled"
    private static let directoryKey = "logFileDirectory"
    private static let retentionKey = "logFileRetentionDays"
    private static let lastSessionKey = "lastDruseSessionLog"

    static var isFileLoggingEnabled: Bool {
        get { UserDefaults.standard.object(forKey: enabledKey) as? Bool ?? true }
        set { UserDefaults.standard.set(newValue, forKey: enabledKey) }
    }

    static var logDirectory: String {
        get { UserDefaults.standard.string(forKey: directoryKey) ?? defaultLogDirectory }
        set { UserDefaults.standard.set(newValue, forKey: directoryKey) }
    }

    static var retentionDays: Int {
        get {
            let v = UserDefaults.standard.integer(forKey: retentionKey)
            return v > 0 ? v : 7
        }
        set {
            UserDefaults.standard.set(max(newValue, 1), forKey: retentionKey)
            UserDefaults.standard.removeObject(forKey: lastSessionKey)
        }
    }

    static var defaultLogDirectory: String {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        return "\(home)/.druse/logs"
    }

    /// Generate the log file URL for the current session.
    static func sessionFileURL() -> URL {
        let dir = URL(fileURLWithPath: logDirectory, isDirectory: true)
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd_HHmmss_SSS"
        formatter.locale = Locale(identifier: "en_US_POSIX")
        // Concurrent headless processes can start in the same millisecond.
        let filename = "druse_\(formatter.string(from: Date()))_\(ProcessInfo.processInfo.processIdentifier).log"
        return dir.appendingPathComponent(filename)
    }

    private static let fileKeys: Set<URLResourceKey> = [.creationDateKey, .isRegularFileKey, .isSymbolicLinkKey]

    private static func sessionDate(_ file: URL) -> Date? {
        // Accept both the original second-resolution names and the new process suffix.
        let session = #/druse_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}(?:_[0-9]{3}_[0-9]+)?\.log/#
        guard file.lastPathComponent.wholeMatch(of: session) != nil,
              let attrs = try? file.resourceValues(forKeys: fileKeys),
              attrs.isRegularFile == true, attrs.isSymbolicLink == false else { return nil }
        return attrs.creationDate
    }

    /// A large CLI run can launch thousands of processes in one day. Check
    /// the previous log directly and do the retention scan on a day change,
    /// a settings change or a missing/invalid entry. Never trust a saved path
    /// to select a file outside the active log directory.
    static func previousSession(excluding current: URL, now: Date = Date(),
                                defaults: UserDefaults = .standard) -> URL? {
        let directory = current.deletingLastPathComponent()
        let last = defaults.string(forKey: lastSessionKey)
        defaults.set(current.path, forKey: lastSessionKey)
        if let last, last != current.path {
            let file = URL(fileURLWithPath: last)
            if file.deletingLastPathComponent().path == directory.path,
               let created = sessionDate(file), created <= now, Calendar.current.isDate(created, inSameDayAs: now) {
                return file
            }
        }
        return pruneOldLogs(in: directory, excluding: current, now: now)
    }

    /// One metadata read per file for both retention and crash reporting.
    /// The log directory is user-selectable and may also hold unrelated files.
    @discardableResult
    static func pruneOldLogs(in directory: URL = URL(fileURLWithPath: logDirectory, isDirectory: true),
                             excluding current: URL? = nil, now: Date = Date()) -> URL? {
        guard let files = try? FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: Array(fileKeys), options: .skipsHiddenFiles
        ) else { return nil }

        let cutoff = now.addingTimeInterval(-Double(retentionDays) * 86400)
        var last: (url: URL, date: Date)?
        for file in files where file.lastPathComponent != current?.lastPathComponent {
            guard let created = sessionDate(file) else { continue }
            if created < cutoff {
                try? FileManager.default.removeItem(at: file)
            } else if created > (last?.date ?? .distantPast) {
                last = (file, created)
            }
        }
        return last?.url
    }
}

// MARK: - Activity Log

@Observable
@MainActor
final class ActivityLog {
    static let shared = ActivityLog()

    private(set) var entries: [LogEntry] = []
    private let maxEntries = 2000

    // Throttling: buffer logs and flush at most 10x/sec
    private var pendingEntries: [LogEntry] = []
    private var flushTask: Task<Void, Never>?
    private let flushInterval: Duration = .milliseconds(100)

    // File logging
    // A single append descriptor prevents buffered lines from overwriting
    // synchronous docking diagnostics. Drain the queue before CLI exit.
    private let fileQueue = DispatchQueue(label: "Druse.ActivityLog", qos: .utility)
    private(set) var currentLogFileURL: URL?

    /// When true, every log entry is also printed to stdout (for benchmark CLI monitoring).
    /// Activated by BenchmarkRunner when it reads stdoutLogs=true from .bench_config.json.
    private var mirrorToStdout = false

    /// Enable stdout log mirroring (called by benchmark runner).
    func enableStdoutMirroring() {
        mirrorToStdout = true
    }

    /// Levels also written to stderr (headless `--log-level`); empty in the GUI.
    private var stderrMirrorLevels: Set<LogLevel> = []

    /// Mirror entries of the given levels to stderr (called by HeadlessRunner).
    func enableStderrMirroring(levels: Set<LogLevel>) {
        stderrMirrorLevels = levels
    }

    private init() {
        startFileLogging()
        CrashReporter.install()
    }

    // MARK: - File Logging Lifecycle

    /// Start (or restart) file logging based on current settings.
    func startFileLogging() {
        guard LogSettings.isFileLoggingEnabled else {
            stopFileLogging()
            return
        }

        if currentLogFileURL != nil { stopFileLogging() }
        let url = LogSettings.sessionFileURL()
        let dir = url.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        CrashLogWriter.open(path: url.path)
        guard CrashLogWriter.fd >= 0 else { return }
        currentLogFileURL = url
        CrashLogWriter.writeSync("=== Druse session started at \(LogEntry.fileFormatterStatic.string(from: Date())) ===\n")

        // Never block a docking command on the number of previous CLI sessions.
        Task.detached(priority: .utility) {
            guard let previous = LogSettings.previousSession(excluding: url),
                  let summary = CrashReporter.crashSummary(in: previous) else { return }
            await MainActor.run {
                let log = ActivityLog.shared
                guard log.currentLogFileURL == url else { return }
                log.warn("Previous session crashed — check log file for details", category: .system)
                log.debug(summary, category: .system)
            }
        }
    }

    func stopFileLogging() {
        flush()
        fileQueue.sync {
            CrashLogWriter.writeSync("\n=== Druse session ended cleanly at \(LogEntry.formatFileTimestamp(Date())) ===\n")
            CrashLogWriter.close()
        }
        currentLogFileURL = nil
    }

    func shutdown() {
        stopFileLogging()
    }

    // MARK: - Logging

    func log(_ message: String, level: LogLevel = .info, category: LogCategory = .system) {
        let entry = LogEntry(timestamp: Date(), level: level, category: category, message: message)
        pendingEntries.append(entry)
        scheduleFlush()

        // Mirror to stdout for benchmark CLI monitoring (--druse-logs flag)
        if mirrorToStdout {
            print(entry.fileLine)
            fflush(stdout)
        }
        if stderrMirrorLevels.contains(level) {
            FileHandle.standardError.write(Data("[\(level.tag)] [\(category.rawValue)] \(message)\n".utf8))
        }

        // Write-through serialized on fileQueue to avoid racing with flush()/close() on fd.
        if currentLogFileURL != nil && entry.needsWriteThrough {
            let line = entry.fileLine + "\n"
            fileQueue.async {
                CrashLogWriter.writeSync(line)
            }
        }
    }

    private func scheduleFlush() {
        guard flushTask == nil else { return }
        flushTask = Task { [weak self] in
            try? await Task.sleep(for: self?.flushInterval ?? .milliseconds(100))
            guard !Task.isCancelled else { return }
            self?.flush()
        }
    }

    private func flush() {
        flushTask = nil
        guard !pendingEntries.isEmpty else { return }

        let batch = pendingEntries
        pendingEntries.removeAll()

        // Append to in-memory entries
        entries.append(contentsOf: batch)
        if entries.count > maxEntries {
            entries.removeFirst(entries.count - maxEntries)
        }

        if currentLogFileURL != nil {
            fileQueue.async {
                let lines = batch.filter { !$0.needsWriteThrough }.map(\.fileLine)
                if !lines.isEmpty { CrashLogWriter.writeSync(lines.joined(separator: "\n") + "\n") }
            }
        }
    }

    // MARK: - Convenience Methods

    func info(_ message: String, category: LogCategory = .system) {
        log(message, level: .info, category: category)
    }

    func success(_ message: String, category: LogCategory = .system) {
        log(message, level: .success, category: category)
    }

    func warn(_ message: String, category: LogCategory = .system) {
        log(message, level: .warning, category: category)
    }

    func error(_ message: String, category: LogCategory = .system) {
        log(message, level: .error, category: category)
    }

    func debug(_ message: String, category: LogCategory = .system) {
        log(message, level: .debug, category: category)
    }

    func clear() {
        entries.removeAll()
        pendingEntries.removeAll()
        flushTask?.cancel()
        flushTask = nil
    }

    /// Reveal the current log file in Finder.
    func revealLogInFinder() {
        guard let url = currentLogFileURL else { return }
        NSWorkspace.shared.selectFile(url.path, inFileViewerRootedAtPath: url.deletingLastPathComponent().path)
    }

    /// Reveal the log directory in Finder.
    func revealLogDirectoryInFinder() {
        let dir = URL(fileURLWithPath: LogSettings.logDirectory, isDirectory: true)
        NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: dir.path)
    }
}
