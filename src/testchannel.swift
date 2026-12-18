// Tracing and a scriptable control channel, both off unless asked for.
//
// Focus behaviour cannot be proven by reading code: it depends on what the
// window server, Accessibility and other applications actually do. These two
// facilities let the whole focus matrix be driven and witnessed from a script,
// with no human clicking and no guesswork.
//
// Both are inert in a normal launch. Tracing turns on with SPEEGURU_TRACE=1 and
// the control channel only exists when SPEEGURU_TEST_DIR points at a directory
// inside the user's own home. Neither ever records recognized text: the trace
// logs lengths and outcomes, never transcripts, clipboard contents or field
// values.

import AppKit
import ApplicationServices

// MARK: - Trace

enum Trace {
    static let enabled = ProcessInfo.processInfo.environment["SPEEGURU_TRACE"] == "1"

    private static let handle: FileHandle? = {
        guard enabled else { return nil }
        let directory = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/SpeeGuru")
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("trace.log")
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
        guard let handle = try? FileHandle(forWritingTo: url) else { return nil }
        _ = try? handle.seekToEnd()
        return handle
    }()

    private static let clock: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateFormat = "HH:mm:ss.SSS"
        return formatter
    }()

    /// One line per event, with the frontmost application at that instant so the
    /// log itself shows whether focus moved.
    static func log(_ event: String, _ detail: String = "") {
        guard enabled, let handle else { return }
        let front = NSWorkspace.shared.frontmostApplication
        let line = "\(clock.string(from: Date()))  \(event)"
            + (detail.isEmpty ? "" : "  \(detail)")
            + "  [front=\(front?.localizedName ?? "?"):\(front?.processIdentifier ?? -1)]\n"
        try? handle.write(contentsOf: Data(line.utf8))
    }
}

// MARK: - Control channel

#if SPEEGURU_TESTMODE

extension CallProgress {
    /// A fixed place in a run, folded from the lines the backend would have
    /// sent, for pictures: 42% while telling the speakers apart, or the
    /// summary, which cannot be measured.
    static func sample(measured: Bool) -> CallProgress {
        var progress = CallProgress()
        let lines = [
            #"{"stage": "plan", "steps": ["prepare", "echo", "transcribe", "speakers", "summary"]}"#,
            measured
                ? #"{"stage": "speakers", "fraction": 0.3, "overall": 0.42, "message": "Telling the speakers apart"}"#
                : #"{"stage": "summary", "fraction": null, "overall": 0.86, "message": "Writing the summary (part 2 of 4)"}"#,
        ]
        for line in lines.compactMap({ CallLine.parse(Data($0.utf8)) }) { _ = progress.take(line) }
        return progress
    }
}

/// A file-based command channel used only by the test harness.
///
/// A directory holds `cmd` and `reply`. The harness writes a command, the app
/// runs it on the main thread and writes one line back. Deliberately dull: no
/// sockets, no blocking reads, nothing to go wrong in a way that would be
/// mistaken for a focus bug.
final class ControlChannel {
    private let directory: URL
    private let timer: DispatchSourceTimer
    private let handler: (String) -> String

    /// Refuses any directory outside the user's home so an inherited environment
    /// variable cannot point this at anything shared.
    static func make(handler: @escaping (String) -> String) -> ControlChannel? {
        guard let path = ProcessInfo.processInfo.environment["SPEEGURU_TEST_DIR"] else { return nil }
        let url = URL(fileURLWithPath: path).standardizedFileURL
        let home = FileManager.default.homeDirectoryForCurrentUser.standardizedFileURL
        guard url.path.hasPrefix(home.path + "/") else { return nil }
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
              isDirectory.boolValue else { return nil }
        return ControlChannel(directory: url, handler: handler)
    }

    private init(directory: URL, handler: @escaping (String) -> String) {
        self.directory = directory
        self.handler = handler
        timer = DispatchSource.makeTimerSource(queue: .main)
        timer.schedule(deadline: .now() + 0.05, repeating: 0.05)
        timer.setEventHandler { [weak self] in self?.poll() }
        timer.resume()
        Trace.log("control-channel", "dir=\(directory.path)")
    }

    private func poll() {
        let commandURL = directory.appendingPathComponent("cmd")
        guard let data = try? Data(contentsOf: commandURL),
              let command = String(data: data, encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines),
              !command.isEmpty else { return }
        try? FileManager.default.removeItem(at: commandURL)
        Trace.log("command", command.prefix(40).description)
        let reply = handler(command)
        try? Data((reply + "\n").utf8)
            .write(to: directory.appendingPathComponent("reply"))
    }
}

#endif
