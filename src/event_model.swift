// Transcribe Event: what `wa_voice.py event` and `wa_voice.py naming` say,
// and what the window asks of them. Below that, the same for the progress
// lines of `wa_voice.py call` and `wa_voice.py transcribe`.
//
// Foundation only, so the decoding does not depend on the app around it.
// Nothing here starts a process or touches a view; event_window.swift does.
// The one file it writes is the pasted agenda, for the run to read.
//
// The contract:
//
//   wa_voice.py event SOURCE [--agenda FILE]
//     [--naming off|local|cloud] [--speakers N] [--out DIR] [--json] [--progress-json]
//
// With --progress-json every stdout line is one JSON object: progress
// {"stage", "fraction", "message"}, an error {"stage": "error", "message"}
// (exit code 1), and last of all the result with "stage": "result".

import Foundation
import UniformTypeIdentifiers

// MARK: - Stages

/// The stages the backend reports, in the order it runs them.
enum EventStage: String, CaseIterable {
    case download, transcribe, diarise, naming, write, done

    /// What the stage is doing, said the way the window says it.
    var title: String {
        switch self {
        case .download:   return "Downloading the audio"
        case .transcribe: return "Transcribing"
        case .diarise:    return "Telling the speakers apart"
        case .naming:     return "Naming the speakers"
        case .write:      return "Writing the transcript"
        case .done:       return "Finishing"
        }
    }
}

// MARK: - Naming engine

enum NamingEngine: String, CaseIterable {
    case off, local, cloud

    /// The segment and menu titles. Local says which model, Cloud whose key,
    /// because those are the two facts that decide the choice.
    var menuTitle: String {
        switch self {
        case .off:   return "Off"
        case .local: return "On this Mac (Gemma)"
        case .cloud: return "Cloud (Claude, your key)"
        }
    }

    var segmentTitle: String {
        switch self {
        case .off:   return "Off"
        case .local: return "On this Mac"
        case .cloud: return "Cloud"
        }
    }
}

// MARK: - Lines

/// One progress line.
struct EventProgress: Decodable, Equatable {
    let stage: String
    let fraction: Double?
    let message: String?

    var knownStage: EventStage? { EventStage(rawValue: stage) }

    /// Clamped: a backend rounding to 1.0000001 must not draw past the end.
    var clampedFraction: Double? { fraction.map { min(1, max(0, $0)) } }
}

/// The finished event, as `--json` prints it and as the last `--progress-json`
/// line carries it.
struct EventResult: Decodable, Equatable {
    struct Naming: Decodable, Equatable {
        let engine: String
        let model: String?
        let named: Int
        let unnamed: Int
        /// Set when the naming engine failed but names the programme or the
        /// quotes prove were still applied. Absent from older backends.
        var error: String? = nil
        /// One short line on why few or no speakers were named.
        var note: String? = nil
    }

    struct Evidence: Decodable, Equatable {
        let time: Double
        let quote: String
    }

    struct Speaker: Decodable, Equatable {
        let label: String
        let name: String?
        let seconds: Double
        let evidence: [Evidence]?

        /// The name when one was proven, else the label it keeps.
        var display: String { name ?? label }
    }

    let title: String
    let audio: String?
    let transcript: String
    let srt: String?
    let json: String?
    let duration: Double
    let agenda_source: String?
    let naming: Naming
    let speakers: [Speaker]

    var durationText: String { EventResult.clock(duration) }

    /// "7 speakers · 5 named, 2 unnamed", or why none were named.
    var speakerSummary: String {
        let count = speakers.count
        let found = "\(count) speaker\(count == 1 ? "" : "s")"
        if naming.engine == NamingEngine.off.rawValue { return found + " · naming off" }
        return found + " · \(naming.named) named, \(naming.unnamed) unnamed"
    }

    /// The names that were proven, longest speaking first.
    var namedSpeakers: [Speaker] {
        speakers.filter { $0.name != nil }.sorted { $0.seconds > $1.seconds }
    }

    /// Why few or no speakers were named, as the backend says it.
    var namingNote: String? {
        let text = naming.note?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return text.isEmpty ? nil : text
    }

    /// The naming engine failed; the names on screen are still proven ones.
    var namingWarning: String? {
        var text = naming.error?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        while text.hasSuffix(".") { text.removeLast() }
        guard !text.isEmpty else { return nil }
        return "Naming model failed: \(text), names shown are the ones the programme proves"
    }

    /// Where the agenda came from, for the line under the summary.
    var agendaNote: String? {
        switch agenda_source {
        case "file":    return "Agenda from your file"
        case "text":    return "Agenda from the pasted text"
        case "youtube": return "Agenda from the video description"
        case "none":    return "No agenda"
        default:        return nil
        }
    }

    static func clock(_ seconds: Double) -> String {
        let s = max(0, Int(seconds.rounded()))
        return s >= 3600 ? String(format: "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60)
                         : String(format: "%d:%02d", s / 60, s % 60)
    }
}

/// What one stdout line of `wa_voice.py event --progress-json` means.
enum EventLine: Equatable {
    case progress(EventProgress)
    case error(String)
    case result(EventResult)

    private struct Head: Decodable {
        let stage: String?
        let message: String?
        let transcript: String?
    }

    static let unreadableResult = "The event finished, but its result could not be read."

    /// Nil for anything that is not one of the contract's objects: a blank
    /// line, a stray log line, half an object. Progress lines are advisory, so
    /// skipping one costs nothing; a result that does not decode is reported,
    /// because silently dropping it would leave the run looking unfinished.
    static func parse(_ raw: Data) -> EventLine? {
        let line = raw.trimmingASCIIWhitespace()
        guard line.first == UInt8(ascii: "{") else { return nil }
        let decoder = JSONDecoder()
        guard let head = try? decoder.decode(Head.self, from: line) else { return nil }
        switch head.stage {
        case "result":
            guard let result = try? decoder.decode(EventResult.self, from: line) else {
                return .error(unreadableResult)
            }
            return .result(result)
        case "error":
            let message = head.message?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return .error(message.isEmpty ? "The event could not be transcribed." : message)
        case nil:
            // `--json` without `--progress-json`: the bare result object.
            guard head.transcript != nil,
                  let result = try? decoder.decode(EventResult.self, from: line) else { return nil }
            return .result(result)
        default:
            guard let progress = try? decoder.decode(EventProgress.self, from: line) else { return nil }
            return .progress(progress)
        }
    }
}

// MARK: - Call and file progress
//
// `wa_voice.py call` and `wa_voice.py transcribe` with --progress-json:
// first the plan, then a line per
// update, and last of all the result or an error.

/// The steps a recording goes through, in the order the backend runs them. A
/// run has only some of them; its plan line says which.
enum CallStage: String, CaseIterable {
    case prepare, echo, transcribe, speakers, cleanup, summary

    /// Said when the backend sends no message of its own for the step.
    var title: String {
        switch self {
        case .prepare:    return "Preparing the audio"
        case .echo:       return "Checking for speaker echo"
        case .transcribe: return "Transcribing"
        case .speakers:   return "Telling the speakers apart"
        case .cleanup:    return "Cleaning up the text"
        case .summary:    return "Writing the summary"
        }
    }
}

/// One update from the step that is running.
struct CallStep: Equatable {
    let stage: CallStage
    /// How far this step is; nil when it cannot be measured.
    let fraction: Double?
    /// How far the whole run is.
    let overall: Double?
    let message: String?
}

/// What one stdout line of `call` or `transcribe` with --progress-json means.
enum CallLine: Equatable {
    case plan([CallStage])
    case step(CallStep)
    /// Empty when the backend gave no reason.
    case error(String)
    /// The object `--json` prints, with or without its "stage", still encoded:
    /// whoever asked for the transcript decodes it as they always have.
    case result(Data)

    private struct Head: Decodable {
        let stage: String?
        let text: String?
    }

    private struct Plan: Decodable { let steps: [String] }
    private struct Failure: Decodable { let message: String? }

    private struct Step: Decodable {
        let fraction: Double?
        let overall: Double?
        let message: String?
    }

    /// Nil for anything that is not one of the contract's objects, and for a
    /// step this version does not know: progress is advisory, so skipping a
    /// line costs nothing.
    static func parse(_ raw: Data) -> CallLine? {
        let line = raw.trimmingASCIIWhitespace()
        guard line.first == UInt8(ascii: "{") else { return nil }
        let decoder = JSONDecoder()
        guard let head = try? decoder.decode(Head.self, from: line) else { return nil }
        switch head.stage {
        case "plan":
            guard let plan = try? decoder.decode(Plan.self, from: line) else { return nil }
            return .plan(plan.steps.compactMap(CallStage.init(rawValue:)))
        case "error":
            let message = (try? decoder.decode(Failure.self, from: line))?.message ?? ""
            return .error(message.trimmingCharacters(in: .whitespacesAndNewlines))
        case "result":
            return .result(line)
        case nil:
            // The bare object of `--json` without `--progress-json`.
            return head.text == nil ? nil : .result(line)
        case let name?:
            guard let stage = CallStage(rawValue: name),
                  let step = try? decoder.decode(Step.self, from: line) else { return nil }
            return .step(CallStep(stage: stage, fraction: step.fraction,
                                  overall: step.overall, message: step.message))
        }
    }
}

/// Where a run has got to, folded from its lines into what is shown.
struct CallProgress: Equatable {
    private(set) var steps: [CallStage] = []
    /// Nil until the first step reports.
    private(set) var stage: CallStage?
    /// How far the current step is, 0 to 1; nil when it cannot be measured.
    private(set) var fraction: Double?
    /// How far the whole run is, 0 to 1. Never goes down, whatever is sent.
    private(set) var overall: Double = 0
    private var message = ""

    /// Takes in one line. True when there is something new to show, which a
    /// plan alone is not: nothing is on screen until the first step.
    mutating func take(_ line: CallLine) -> Bool {
        let before = self
        switch line {
        case .plan(let planned):
            steps = planned
        case .step(let step):
            stage = step.stage
            fraction = step.fraction.map(Self.clamped)
            overall = max(overall, step.overall.map(Self.clamped) ?? 0)
            message = step.message?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        case .error, .result:
            return false
        }
        return stage != nil && self != before
    }

    private static func clamped(_ value: Double) -> Double { min(1, max(0, value)) }

    /// Which step this is, from 1; nil when the plan does not have it.
    var number: Int? {
        guard let stage, let index = steps.firstIndex(of: stage) else { return nil }
        return index + 1
    }

    var count: Int { steps.count }

    var title: String {
        if !message.isEmpty { return message }
        return stage?.title ?? "Opening the recording"
    }

    /// "Step 3 of 5", or nil when counting says nothing: a plain file has one.
    private var position: String? {
        guard let number, count > 1 else { return nil }
        return "Step \(number) of \(count)"
    }

    /// "Step 3 of 5 · Telling the speakers apart".
    var stepLine: String { (position.map { $0 + " · " } ?? "") + title }

    /// "Step 3 of 5 · 42%", for where the title does not fit.
    var shortLine: String { (position ?? "Transcribing") + " · " + percentText }

    /// The whole run. 100% is kept for the end, so it never reads as done
    /// while the last step is still going.
    var percentText: String {
        "\(overall >= 1 ? 100 : min(99, Int((overall * 100).rounded())))%"
    }
}

// MARK: - Naming status and install

/// `wa_voice.py naming status --json`.
struct NamingStatus: Decodable, Equatable {
    struct Local: Decodable, Equatable {
        let installed: Bool
        let model: String?
        let path: String?
        let size_gb: Double
    }

    struct Cloud: Decodable, Equatable {
        let key: Bool
        let model: String
    }

    struct YouTube: Decodable, Equatable {
        let available: Bool
        let version: String?
    }

    let engine: String
    let local: Local
    let cloud: Cloud
    /// Read as optional so a status without it still names speakers; the
    /// window then lets the backend say whether YouTube works.
    let youtube: YouTube?

    var namingEngine: NamingEngine { NamingEngine(rawValue: engine) ?? .off }

    /// A copy that install would reuse instead of downloading: the contract
    /// reports a path before installation only when there is one to reuse.
    var reusableCopy: String? {
        guard !local.installed, let path = local.path, !path.isEmpty else { return nil }
        return path
    }

    /// Whether the chosen engine can run now.
    func ready(_ engine: NamingEngine) -> Bool {
        switch engine {
        case .off:   return true
        case .local: return local.installed
        case .cloud: return cloud.key
        }
    }

    static func decode(_ data: Data) -> NamingStatus? {
        try? JSONDecoder().decode(NamingStatus.self, from: data.trimmingASCIIWhitespace())
    }
}

/// One line of `wa_voice.py naming install --progress-json`. The contract
/// names the flag but not the line, so this reads the event shape
/// (stage, fraction, message) and the model-download shape (error) alike.
struct NamingInstallLine: Decodable, Equatable {
    let stage: String?
    let fraction: Double?
    let message: String?
    let error: String?

    var failure: String? {
        if let error, !error.isEmpty { return error }
        if stage == "error" { return message ?? "The model could not be installed." }
        return nil
    }

    static func parse(_ raw: Data) -> NamingInstallLine? {
        let line = raw.trimmingASCIIWhitespace()
        guard line.first == UInt8(ascii: "{") else { return nil }
        return try? JSONDecoder().decode(NamingInstallLine.self, from: line)
    }
}

// MARK: - Line buffer

/// Splits a child's stdout into lines. A read can end mid-object, and
/// decoding half a line would drop it rather than fail loudly.
final class LineBuffer {
    private let lock = NSLock()
    private var pending = Data()

    func append(_ chunk: Data) -> [Data] {
        lock.lock(); defer { lock.unlock() }
        pending.append(chunk)
        var lines: [Data] = []
        while let newline = pending.firstIndex(of: 0x0A) {
            lines.append(Data(pending[pending.startIndex..<newline]))
            pending.removeSubrange(pending.startIndex...newline)
        }
        return lines
    }

    /// The last line when the output did not end with a newline.
    func finish() -> Data? {
        lock.lock(); defer { lock.unlock() }
        let rest = pending.trimmingASCIIWhitespace()
        pending = Data()
        return rest.isEmpty ? nil : rest
    }
}

extension Data {
    func trimmingASCIIWhitespace() -> Data {
        let space: Set<UInt8> = [0x20, 0x09, 0x0A, 0x0D]
        guard let first = firstIndex(where: { !space.contains($0) }),
              let last = lastIndex(where: { !space.contains($0) }) else { return Data() }
        return Data(self[first...last])
    }
}

// MARK: - Source

enum YouTubeLink {
    private static let hosts: Set<String> = [
        "youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com", "youtu.be",
    ]

    private static func parts(_ text: String) -> (URLComponents, String)? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let components = URLComponents(string: trimmed),
              let scheme = components.scheme?.lowercased(), scheme == "http" || scheme == "https",
              var host = components.host?.lowercased() else { return nil }
        if host.hasPrefix("www.") { host.removeFirst(4) }
        return (components, host)
    }

    /// An http(s) link on a YouTube host, whether or not it names a video.
    static func isYouTubeHost(_ text: String) -> Bool {
        guard let (_, host) = parts(text) else { return false }
        return hosts.contains(host)
    }

    /// The 11-character video id of a watch, live, shorts, embed or youtu.be
    /// link, or nil. A channel, playlist or search page is a YouTube link
    /// that names no one video, and is refused before anything downloads.
    static func videoID(_ text: String) -> String? {
        guard let (components, host) = parts(text), hosts.contains(host) else { return nil }
        let path = components.path.split(separator: "/").map(String.init)
        let id: String?
        if host == "youtu.be" {
            id = path.count == 1 ? path[0] : nil
        } else if path == ["watch"] {
            id = components.queryItems?.first { $0.name == "v" }?.value
        } else if path.count == 2, ["live", "shorts", "embed", "v"].contains(path[0]) {
            id = path[1]
        } else {
            id = nil
        }
        guard let id, id.count == 11,
              id.unicodeScalars.allSatisfy({ CharacterSet.alphanumerics.contains($0) && $0.isASCII
                                             || $0 == "-" || $0 == "_" }) else { return nil }
        return id
    }
}

/// What the source field holds, decided before Start is enabled.
enum EventSourceCheck: Equatable {
    case empty
    case file(String)
    case youtube(String)
    case missingFile(String)
    case folder(String)
    case notMedia(String)
    case notYouTube
    case youTubeWithoutVideo
    case unrecognised

    var isValid: Bool {
        switch self {
        case .file, .youtube: return true
        default: return false
        }
    }

    /// The path or link handed to the backend.
    var argument: String? {
        switch self {
        case .file(let path): return path
        case .youtube(let link): return link
        default: return nil
        }
    }

    var isYouTube: Bool { if case .youtube = self { return true }; return false }

    static func check(_ raw: String, fileManager: FileManager = .default) -> EventSourceCheck {
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return .empty }
        let lower = text.lowercased()
        if lower.hasPrefix("http://") || lower.hasPrefix("https://") {
            if YouTubeLink.videoID(text) != nil { return .youtube(text) }
            return YouTubeLink.isYouTubeHost(text) ? .youTubeWithoutVideo : .notYouTube
        }
        let path: String
        if lower.hasPrefix("file://"), let url = URL(string: text), url.isFileURL {
            path = url.path
        } else if text.hasPrefix("/") || text.hasPrefix("~") {
            path = (text as NSString).expandingTildeInPath
        } else {
            return .unrecognised
        }
        var directory: ObjCBool = false
        guard fileManager.fileExists(atPath: path, isDirectory: &directory) else { return .missingFile(path) }
        if directory.boolValue { return .folder(path) }
        let ext = (path as NSString).pathExtension
        guard let type = UTType(filenameExtension: ext),
              type.conforms(to: .audio) || type.conforms(to: .audiovisualContent) else {
            return .notMedia(path)
        }
        return .file(path)
    }
}

// MARK: - Pasted agenda

/// The pasted agenda, as a file for one run. It lives in the user's own
/// temporary folder, readable by this user only (0600), under a name no other
/// run uses, and is removed when the run finishes, fails or is cancelled.
enum AgendaScratch {
    static let prefix = "speeguru-agenda-"

    static func write(_ text: String,
                      in folder: URL = FileManager.default.temporaryDirectory) throws -> URL {
        let url = folder.appendingPathComponent(prefix + UUID().uuidString + ".txt")
        // O_EXCL and O_NOFOLLOW: a file or link already at that name is never
        // reused, and the mode is set as the file is made, not after.
        let fd = open(url.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do {
            try handle.write(contentsOf: Data(text.utf8))
            try handle.close()
        } catch {
            try? FileManager.default.removeItem(at: url)
            throw error
        }
        return url
    }

    static func remove(_ url: URL?) {
        guard let url else { return }
        try? FileManager.default.removeItem(at: url)
    }
}

// MARK: - Request

/// One run, as the window collected it.
struct EventRequest: Equatable {
    var source: String
    var isYouTube: Bool
    var agendaFile: String?
    var agendaText: String?
    var naming: NamingEngine

    var trimmedAgendaText: String? {
        let text = agendaText?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return text.isEmpty ? nil : text
    }

    /// Pasted text is used only when no agenda file was chosen, and then it
    /// goes to the backend as a file too: see `AgendaScratch`.
    var needsAgendaScratch: Bool { agendaFile == nil && trimmedAgendaText != nil }

    /// The pasted agenda never goes on the command line, where `ps` shows it
    /// to everyone and a long one fails with E2BIG. The caller writes it with
    /// `AgendaScratch.write` and passes that file as `pastedAgendaFile`; it
    /// goes as --agenda-text-file, so the result says the agenda was text.
    func arguments(pastedAgendaFile: String?) -> [String] {
        var args = ["event", source]
        if let agendaFile { args += ["--agenda", agendaFile] }
        else if needsAgendaScratch, let pastedAgendaFile { args += ["--agenda-text-file", pastedAgendaFile] }
        args += ["--naming", naming.rawValue, "--json", "--progress-json"]
        return args
    }

    /// The stages this run goes through, for "Step 2 of 4".
    var steps: [EventStage] {
        (isYouTube ? [.download] : []) + [.transcribe, .diarise]
            + (naming == .off ? [] : [.naming]) + [.write]
    }
}

// MARK: - Start

enum EventStart {
    /// Why Start is not available yet, or nil when it is.
    ///
    /// The backend uses the naming engine only when there is an agenda: one
    /// given here, or a YouTube video's description. Without either the
    /// engine never runs, so it need not be ready. A cancelled run that is
    /// still stopping holds the backend's one-event lock: Start waits for it.
    static func blocker(_ check: EventSourceCheck, _ engine: NamingEngine, _ status: NamingStatus?,
                        namingBusy: Bool, installing: Bool, hasAgenda: Bool,
                        stopping: Bool) -> String? {
        switch check {
        case .empty: return "Paste a YouTube link or choose a recording to start."
        case .youtube where status?.youtube?.available == false:
            return "YouTube downloads are not available on this Mac."
        case .file, .youtube: break
        default: return "Fix the source above to start."
        }
        if stopping { return "Stopping the cancelled run…" }
        if engine != .off && (hasAgenda || check.isYouTube) {
            guard let status else { return "Checking speaker naming…" }
            if namingBusy { return "Saving your speaker naming change…" }
            if engine == .local && installing { return "Waiting for the local model to install." }
            if !status.ready(engine) {
                return engine == .local ? "Install the local model, or choose Off or Cloud."
                                        : "Save your Anthropic key, or choose Off or On this Mac."
            }
        }
        return nil
    }
}
