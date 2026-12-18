// SpeeGuru - local dictation, WhatsApp voice notes, and any file you hand it.
//
// Menu bar icon and the global hotkey open the same panel, anchored under the
// icon. The panel navigates between two views in place, list and transcript, so
// reading one note and going back for another never loses the list. The list
// has two sources, WhatsApp's cache and files chosen or dropped on the window,
// and they share every part of the path from row to transcript.
//
// Nothing is transcribed until a row is chosen: there is no watcher and audio is
// never read on its own.
//
// WhatsApp work is shelled out to wa_voice.py, which owns the cache lookup, the
// name resolution and the model. Live dictation stays in this lightweight
// process and uses only Apple's Speech and AVFoundation frameworks.

import AppKit
import ApplicationServices
import AVFoundation
import Carbon.HIToolbox
import ServiceManagement
import Speech
import UniformTypeIdentifiers

// MARK: - Configuration

enum Config {
    static let home = FileManager.default.homeDirectoryForCurrentUser
    static let resources = Bundle.main.resourceURL
    static let backend = resources?.appendingPathComponent("backend", isDirectory: true)
    static let bundledPython = resources?.appendingPathComponent("python/bin/python3.12")
    static let python: String = {
        if let bundledPython, FileManager.default.isExecutableFile(atPath: bundledPython.path) {
            return bundledPython.path
        }
        return home.appendingPathComponent(".venvs/local-stt/bin/python").path
    }()
    static let script: String = {
        if let backend, FileManager.default.fileExists(atPath: backend.appendingPathComponent("wa_voice.py").path) {
            return backend.appendingPathComponent("wa_voice.py").path
        }
        return home.appendingPathComponent("SpeeGuru/wa_voice.py").path
    }()
    static var helperEnvironment: [String: String] {
        var env = ProcessInfo.processInfo.environment
        env.removeValue(forKey: "PYTHONHOME")
        env.removeValue(forKey: "PYTHONPATH")
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUTF8"] = "1"
        env["NUMBA_CACHE_DIR"] = home.appendingPathComponent("Library/Caches/SpeeGuru/numba").path
        if let backend {
            env["PATH"] = backend.appendingPathComponent("bin").path + ":/usr/bin:/bin:/usr/sbin:/sbin"
        }
        return env
    }
    static let mediaDir = home.appendingPathComponent(
        "Library/Group Containers/group.net.whatsapp.WhatsApp.shared/Message/Media").path

    static let hotKeyCode = UInt32(kVK_ANSI_V)          // Option-Command-V
    static let hotKeyMods = UInt32(optionKey | cmdKey)
    static let dictationHotKeyCode = UInt32(kVK_ANSI_D)
    static let dictationHotKeyMods = UInt32(controlKey | optionKey | cmdKey)

    static let panelSize = NSSize(width: 380, height: 380)
}

/// British racing green, #004225, used in light appearance; dark appearance gets
/// a lighter relative, #3D9C73, so text, focus rings and small glyphs retain
/// contrast against a dark ground. Recording remains system red.
///
/// Both are written as eighths-of-a-bit exact sRGB rather than eyeballed floats:
/// the previous 0.26/0.15 pair rounded to #004226, one step off the colour this
/// app is meant to be, and a brand colour that is nearly right is just wrong.
enum BrandPalette {
    /// #004225 - the accent in light appearance, and the canonical brand colour.
    static let racingGreen = NSColor(srgbRed: 0x00 / 255.0, green: 0x42 / 255.0,
                                     blue: 0x25 / 255.0, alpha: 1)
    /// #3D9C73 - the same hue lifted for dark grounds.
    static let racingGreenLight = NSColor(srgbRed: 0x3D / 255.0, green: 0x9C / 255.0,
                                          blue: 0x73 / 255.0, alpha: 1)

    static let accent = NSColor(name: nil) { appearance in
        switch appearance.bestMatch(from: [.aqua, .darkAqua]) {
        case .darkAqua: return racingGreenLight
        default:        return racingGreen
        }
    }
}

enum DictationLanguage: String, CaseIterable {
    case english = "en-US"
    case romanian = "ro-RO"

    static let defaultsKey = "DictationLanguage"

    var name: String {
        switch self {
        case .english: return "English"
        case .romanian: return "Romanian"
        }
    }

    var parakeetCode: String {
        String(rawValue.prefix { $0 != "-" }).lowercased()
    }
}

/// Which engine turns speech into text.
///
/// Automatic dictation records once, then transcribes with the multilingual
/// Parakeet 0.6B, which writes English and Romanian both, so switching language
/// mid-sentence works. Apple remains available as an explicit streaming choice
/// and as an on-device fallback after a definite Parakeet failure.
enum DictationEngine: String, CaseIterable {
    case automatic = "automatic"
    case apple = "apple"
    case cloud = "cloud"

    static let defaultsKey = "DictationEngine"
    static let policyMigrationKey = "DictationEnginePolicyV2"

    /// Named for what the user is choosing, not for how it is implemented: a
    /// local model, Apple's dictation, or an API somewhere else. Which local
    /// model, and which provider, are the settings underneath each one.
    var name: String {
        switch self {
        case .automatic: return "Local model"
        case .apple: return "Apple Dictation"
        case .cloud: return "Cloud API"
        }
    }

    /// One line in the menu saying what this choice actually means.
    var summary: String {
        switch self {
        case .automatic:
            return "Parakeet sized to the language · Apple on-device backup · nothing leaves this Mac"
        case .apple:
            return "Apple's on-device dictation · nothing leaves this Mac"
        case .cloud:
            return "Recordings are sent to the provider you configured · this is the only setting that leaves the Mac"
        }
    }

    /// Apple streams words as you speak. Parakeet and the cloud both transcribe
    /// the finished recording, so there is a pause at the end instead.
    var isStreaming: Bool { self == .apple }

    /// Cloud dictation is only offered once a key and a language are set up, so
    /// the menu never presents a choice that would fail the moment it is used.
    /// It is also the one entry that has to be chosen deliberately: nothing
    /// promotes it, and no local failure falls back to it.
    var needsSetup: Bool { self == .cloud }
}

/// The local model catalogue, as `wa-transcribe model --json` reports it.
///
/// Python owns it: which models exist, what each costs to download, and what
/// each is occupying right now. Nothing here decides any of that, so the menu
/// cannot drift from the disk.
struct LocalModelState: Decodable {
    struct Model: Decodable {
        let key: String
        let label: String
        let note: String
        let languages: [String]
        let download_gb: Double
        let on_disk: Bool
        let disk_gb: Double
        let partial: Bool
        let multilingual: Bool
        let selected: Bool
        let romanian_selected: Bool
        // `role` is in the JSON too. It is not decoded here: every property in
        // this struct is one more field whose absence would silently empty the
        // whole menu, and nothing in the menu needs it.

        /// Sizes are in gigabytes to two places throughout, because 0.46 and
        /// 4.28 are the difference the person choosing actually cares about.
        var sizeNote: String {
            if on_disk { return String(format: "%.2f GB on disk", disk_gb) }
            if partial {
                return String(format: "%.2f GB downloaded of %.2f GB",
                              disk_gb, download_gb)
            }
            return String(format: "downloads %.2f GB", download_gb)
        }

        var menuTitle: String { "\(label) · \(note) · \(sizeNote)" }

        /// Three codes fit in a menu; twenty-five do not.
        var languageNote: String {
            languages.count > 3 ? "\(languages.count) languages"
                                : languages.joined(separator: " ")
        }
    }

    let english: String
    let romanian: String
    let precision: String
    let models: [Model]
    let disk_gb: Double

    static let precisions = ["int8", "int4", "full"]

    static func read() -> LocalModelState? {
        guard let data = try? Runner.run(["model", "--json"]) else { return nil }
        return try? JSONDecoder().decode(LocalModelState.self, from: data)
    }

    /// The models English can be set to. The others are extras for a language
    /// English is not, and offering them as an English choice would be an
    /// invitation to a download that helps nobody.
    var englishChoices: [Model] { models.filter { $0.languages.contains("en") } }
    /// The same for Romanian: the dedicated model and the multilingual one.
    var romanianChoices: [Model] { models.filter { $0.languages.contains("ro") } }
    var missing: [Model] { models.filter { !$0.on_disk } }
    var downloaded: [Model] { models.filter { $0.on_disk || $0.partial } }
    var multilingual: Model? { models.first { $0.multilingual } }
    var totalNote: String { String(format: "%.2f GB on disk in total", disk_gb) }
}

/// `wa-transcribe tidy status`: the clean-up settings and the local model.
struct TidyState: Decodable {
    let rules: Bool
    let ai_notes: Bool
    let ai_calls: Bool
    let summaries: Bool
    let model: String?
    let ready: Bool
    let terms: Int
    let corrections: Int

    static func read() -> TidyState? {
        guard let data = try? Runner.run(["tidy", "status"]) else { return nil }
        return try? JSONDecoder().decode(TidyState.self, from: data)
    }
}

/// Whether transcripts are kept, and where, as `wa-transcribe history --json`
/// reports it.
struct HistoryState: Decodable {
    let enabled: Bool
    let folder: String
    let kept: Int
    let exists: Bool
    /// Absent from an older backend, which never saved dictation.
    var save_dictation: Bool?
    /// Days after it was sent that a WhatsApp note's transcript is deleted, or
    /// nil when they are kept.
    var note_days: Int?

    var savesDictation: Bool { enabled && (save_dictation ?? false) }

    static func read() -> HistoryState {
        guard let data = try? Runner.run(["history", "--json"]),
              let state = try? JSONDecoder().decode(HistoryState.self, from: data)
        else {
            return HistoryState(enabled: false, folder: "",
                                kept: 0, exists: false)
        }
        return state
    }

    /// The folder as a person would write it, which is the only form worth
    /// putting in a menu.
    var folderNote: String {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let short = folder.hasPrefix(home) ? "~" + folder.dropFirst(home.count)
                                           : folder
        guard exists else { return "\(short) · created when the first one is saved" }
        return "\(short) · \(kept) kept"
    }
}

/// The voice SpeeGuru knows as Me in split calls, as `voice-profile --json`
/// describes it. Learned on this Mac, from remote calls only.
struct VoiceProfileState: Decodable {
    let known: Bool
    /// How many calls it was learned from. Optional: the menu still works
    /// without the number.
    let calls: Int?

    /// Nil when the backend cannot say, which includes an older one with no
    /// voice profile at all: the menu then offers nothing to forget.
    static func read() -> VoiceProfileState? {
        guard let data = try? Runner.run(["voice-profile", "--json"]) else { return nil }
        return try? JSONDecoder().decode(VoiceProfileState.self, from: data)
    }
}

/// One provider as `wa-transcribe cloud providers --json` describes it.
struct CloudProvider: Decodable {
    let id: String
    let label: String
    let usd_per_hour: Double
    let control: String
    let strict_ok: Bool
    let needs_confirm: Bool
    let confirmed: Bool
    let has_key: Bool
    let romanian: String
    let key_hint: String
    let summary: String

    /// The menu line. Price first because it is the number people compare, then
    /// whether this one is ready to use at all.
    var menuTitle: String {
        let price = String(format: "$%.2f/hr", usd_per_hour)
        if !has_key { return "\(label) · \(price) · add key…" }
        if needs_confirm && !confirmed { return "\(label) · \(price) · confirm retention…" }
        return "\(label) · \(price)"
    }

    static func list() -> [CloudProvider] {
        guard let data = try? Runner.run(["cloud", "providers", "--json"]),
              let all = try? JSONDecoder().decode([CloudProvider].self, from: data)
        else { return [] }
        // Providers whose retention is a policy document rather than a
        // mechanism are not offered here at all. The command line can still
        // reach them, deliberately, after turning strict mode off.
        return all.filter(\.strict_ok)
    }
}

/// What `wa_voice.py` reports about the optional cloud route.
///
/// Read once when the menu opens rather than held, because the route is
/// configured from the command line and a cached answer would keep offering an
/// engine the user has since switched off.
struct CloudState {
    var enabled = false
    var languages: [String] = []
    var provider: String?

    var isReady: Bool { enabled && !languages.isEmpty && provider != nil }

    func covers(_ language: DictationLanguage) -> Bool {
        languages.contains(language.parakeetCode)
    }

    static func read() -> CloudState {
        let url = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".config/speeguru/cloud.json")
        guard let data = try? Data(contentsOf: url),
              let raw = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return CloudState() }
        var state = CloudState()
        state.enabled = raw["enabled"] as? Bool ?? false
        state.languages = (raw["languages"] as? [String] ?? []).map { $0.lowercased() }
        state.provider = raw["provider"] as? String
        return state
    }
}

enum DictationShortcut: String, CaseIterable {
    case rightCommandHold = "right-command-hold"
    case keyboardToggle = "keyboard-toggle"

    static let defaultsKey = "DictationShortcut"
    static let preferenceMigrationKey = "DictationShortcutPreferenceV2"

    var name: String {
        switch self {
        case .rightCommandHold: return "Hold Right Command"
        case .keyboardToggle:
            return "Press \(ShortcutStore.binding(for: .dictation).display) to start and stop"
        }
    }

    /// The compact form, for the one-line state summary in the menu.
    var shortName: String {
        switch self {
        case .rightCommandHold: return "hold Right ⌘"
        case .keyboardToggle: return ShortcutStore.binding(for: .dictation).display
        }
    }
}

// MARK: - Model

struct Note: Decodable {
    let path: String
    var name: String
    let is_group: Bool
    let mtime: Double
    let duration: Double?
    /// Files only: a transcript of it is already saved. Absent for voice notes.
    var transcribed: Bool? = nil
    /// "call" for a saved call recording's folder, listed as one row and
    /// transcribed as Me and Other. Absent for files and voice notes.
    var kind: String? = nil
    /// Calls only: false when the recording did not finish cleanly.
    var complete: Bool? = nil
    /// The WhatsApp chat a voice note is from. Two groups can share a name.
    var chat_id: String? = nil
    /// Group notes only: who sent it, or nil when WhatsApp does not say.
    var sender: String? = nil

    var isCall: Bool { kind == "call" }

    /// Who a voice note is from. In a group that is a person, not the group.
    var from: String { is_group ? (sender ?? "Unknown sender") : name }

    /// The person first, so that a long group name is what gets cut off.
    var title: String { is_group ? "\(from) · \(name)" : name }

    var whenText: String {
        let d = max(0, Date().timeIntervalSince1970 - mtime)
        switch d {
        case ..<90: return "just now"
        case ..<3600: return "\(Int(d / 60)) min ago"
        case ..<86400:
            let h = Int(d / 3600)
            return h == 1 ? "1 hr ago" : "\(h) hrs ago"
        case ..<172_800: return "yesterday"
        case ..<604_800: return "\(Int(d / 86400)) days ago"
        default:
            let f = DateFormatter()
            f.dateFormat = "d MMM"
            return f.string(from: Date(timeIntervalSince1970: mtime))
        }
    }

    var durationText: String {
        guard let s = duration else { return "?" }
        return String(format: "%d:%02d", Int(s) / 60, Int(s) % 60)
    }

    var subtitle: String {
        "\(whenText)  ·  \(durationText)" + (is_group ? "  ·  group" : "")
    }
}

struct ProcInfo: Decodable {
    let pid: Int
    let name: String
    /// Physical footprint, as Activity Monitor shows it: GPU memory included.
    let memory_mb: Double
}

struct StatusReport: Decodable {
    let processes: [ProcInfo]
    let total_mb: Double
}

struct TranscriptResult: Decodable {
    let text: String
    let seconds: Double
    let engine: String?
    let language: String?
    let usd: Double?
    /// Where the copy went, when transcripts are being kept. `save_error` is
    /// set instead when keeping one was asked for and did not work, which the
    /// panel says out loud rather than leaving somebody to discover an empty
    /// folder later.
    let saved: String?
    let save_error: String?
    let cached: Bool?
    let language_override: String?
    let language_warning: String?
    /// The model that actually wrote this text, which can differ from the one
    /// the menu prefers: speech in the other language goes to its own model.
    let model_label: String?
    /// A call's Summary / Decisions / To-dos, when the local model wrote one.
    let summary: String?
    /// What changed the text after recognition: vocabulary, tidied, AI clean-up.
    let tidied: [String]?
    /// A call split by voice: Me, Other or Other 1, Other 2..., or the names
    /// they were given. Absent or empty when the call was not split (one voice
    /// heard, or a transcript from before calls were split), and from older
    /// backends, which is why it is optional.
    let speakers: [Speaker]?

    /// One voice in a split call, as `call --json` and `call-speakers --json`
    /// describe it. Only `id` and `label` are needed to show and rename it, so
    /// the rest decode leniently: one voice missing its sample must not cost
    /// the whole transcript.
    struct Speaker: Decodable, Equatable {
        /// Stable within the call ("v1", "v2"), and what a rename is keyed by.
        let id: String
        /// What the transcript shows now: a name, Me, Other or Other N.
        let label: String
        /// "mic" or "system": where this voice was mostly heard.
        let track: String?
        let seconds: Double?
        /// The first thing this voice said, so it can be recognised to be named.
        let sample: String?
        let is_me: Bool?

        var isMe: Bool { is_me == true }

        /// Me, Other or Other N: a label nobody chose, so the name field
        /// starts empty rather than holding it.
        var hasDefaultLabel: Bool {
            if label == "Me" || label == "Other" { return true }
            guard label.hasPrefix("Other ") else { return false }
            let number = label.dropFirst("Other ".count)
            return !number.isEmpty && number.allSatisfy(\.isNumber)
        }

        var whereHeard: String {
            switch track {
            case "mic": return "your microphone"
            case "system": return "the Mac audio"
            default: return "this call"
            }
        }

        /// How long the voice spoke, to the minute when it is long enough.
        var spokenText: String? {
            guard let seconds, seconds > 0 else { return nil }
            let total = Int(seconds.rounded())
            if total < 60 { return "\(max(1, total)) s" }
            let minutes = total / 60, rest = total % 60
            return rest == 0 || minutes >= 10 ? "\(minutes) min" : "\(minutes) min \(rest) s"
        }
    }

    /// The call's voices, when at least one of them is not Me: the only case
    /// where there is anybody to name.
    var splitVoices: [Speaker]? {
        guard let speakers, speakers.contains(where: { !$0.isMe }) else { return nil }
        return speakers
    }

    /// The summary above the transcript, as the saved file has it.
    var displayText: String {
        guard let summary, !summary.isEmpty else { return text }
        return summary + "\n\n———\n\n" + text
    }

    /// A word on the copy, appended to the provenance line.
    var savedNote: String {
        if save_error != nil { return "  ·  not saved" }
        if cached == true { return "  ·  saved copy" }
        return saved != nil ? "  ·  saved" : ""
    }

    /// Shown under the transcript so it is obvious which engine produced it,
    /// since quality differs sharply between them.
    var provenance: String {
        provenanceBase + ((tidied ?? []).contains("AI clean-up") ? " · AI clean-up"
                          : (tidied ?? []).isEmpty ? "" : " · tidied")
    }

    private var provenanceBase: String {
        let lang = language?.uppercased() ?? "?"
        switch engine {
        case "apple": return "\(lang) · Apple on-device"
        case "parakeet": return "\(lang) · \(model_label ?? "Parakeet")"
        case .some(let e) where e.hasPrefix("call:"):
            let engines = String(e.dropFirst("call:".count))
                .replacingOccurrences(of: "+", with: " + ")
            return "\(lang) · Labelled call · \(engines)"
        case .some(let e) where e.hasPrefix("cloud:"):
            // Named in full, and priced. Cloud output looks the same as local
            // output, so the one moment the difference is visible is here.
            let who = String(e.dropFirst("cloud:".count))
            let price = usd.map { String(format: " · $%.4f", $0) } ?? ""
            return "\(lang) · \(who), sent off this Mac\(price)"
        case .some(let e): return "\(lang) · \(e)"
        case nil: return lang
        }
    }
}

// MARK: - Shell

enum Runner {
    /// `stdin` is written to the child rather than passed as an argument,
    /// because argv is readable by every other process on this Mac. It is how
    /// an API key travels from the text field to the keychain, and how a
    /// transcript travels to the folder it is kept in: neither belongs in a
    /// command line.
    /// What runs: the bundled Python and `wa_voice.py`, unless a caller names
    /// something else (a test build's stand-in backend, see EventBackend).
    struct Command {
        let executable: String
        let prefix: [String]
        static var backend: Command { Command(executable: Config.python, prefix: [Config.script]) }
    }

    static func run(_ args: [String], stdin secret: String? = nil,
                    command: Command = .backend) throws -> Data {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: command.executable)
        p.arguments = command.prefix + args
        p.environment = Config.helperEnvironment
        let out = Pipe(), err = Pipe()
        p.standardOutput = out
        p.standardError = err
        let input = Pipe()
        if secret != nil { p.standardInput = input }
        try p.run()
        if let secret {
            input.fileHandleForWriting.write(Data((secret + "\n").utf8))
            try? input.fileHandleForWriting.close()
        }
        // Drain both pipes concurrently. Draining stdout first can deadlock when
        // a child fills stderr while keeping stdout open.
        let reads = DispatchGroup()
        let lock = NSLock()
        var data = Data(), errData = Data()
        reads.enter()
        DispatchQueue.global(qos: .utility).async {
            let value = out.fileHandleForReading.readDataToEndOfFile()
            lock.lock(); data = value; lock.unlock()
            reads.leave()
        }
        reads.enter()
        DispatchQueue.global(qos: .utility).async {
            let value = err.fileHandleForReading.readDataToEndOfFile()
            lock.lock(); errData = value; lock.unlock()
            reads.leave()
        }
        p.waitUntilExit()
        reads.wait()
        guard p.terminationStatus == 0 else {
            let msg = String(data: errData, encoding: .utf8) ?? ""
            throw RunError.failed(msg.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return data
    }

    enum RunError: LocalizedError {
        case failed(String)
        var errorDescription: String? {
            if case .failed(let m) = self { return m.isEmpty ? "Transcription failed." : m }
            return nil
        }
    }
}

/// One model download, run in the background.
///
/// `wa-transcribe model --download KEY --progress-json` prints a JSON object
/// per update and this reads them as they arrive, which is the only reason that
/// flag exists: a 4 GB transfer through the blocking Runner would freeze the
/// menu bar for minutes. Nothing about the download is decided here. Python
/// owns the catalogue, the cache and what counts as finished; this reports.
final class ModelDownload {
    struct Update: Decodable {
        let model: String
        let fraction: Double?
        let error: String?
    }

    /// Line-buffers the child's stdout. A read can end mid-object, and decoding
    /// half a line would drop the update rather than fail loudly.
    private final class Buffer {
        private let lock = NSLock()
        private var data = Data()
        private var lastError: String?

        func take(_ chunk: Data, _ onUpdate: @escaping (Update) -> Void) {
            lock.lock()
            data.append(chunk)
            var updates: [Update] = []
            while let newline = data.firstIndex(of: 0x0A) {
                let line = Data(data[data.startIndex..<newline])
                data.removeSubrange(data.startIndex...newline)
                guard let update = try? JSONDecoder().decode(Update.self, from: line)
                else { continue }
                if let error = update.error { lastError = error }
                updates.append(update)
            }
            lock.unlock()
            updates.forEach(onUpdate)
        }

        var error: String? {
            lock.lock(); defer { lock.unlock() }
            return lastError
        }
    }

    private final class ErrorBuffer {
        private let lock = NSLock()
        private var data = Data()

        func append(_ chunk: Data) {
            lock.lock(); data.append(chunk); lock.unlock()
        }

        var text: String? {
            lock.lock(); defer { lock.unlock() }
            return String(data: data, encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
    }

    private(set) var running = false

    /// `onFinish` is handed nil on success and a sentence on failure, both on
    /// the main thread, so the caller never has to think about which queue it
    /// is on before touching the menu.
    func start(key: String,
               onProgress: @escaping (Double) -> Void,
               onFinish: @escaping (String?) -> Void) {
        guard !running else { return }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: Config.python)
        process.environment = Config.helperEnvironment
        process.arguments = [Config.script, "model", "--download", key,
                             "--progress-json"]
        let out = Pipe(), err = Pipe()
        process.standardOutput = out
        process.standardError = err
        let buffer = Buffer()
        let errors = ErrorBuffer()
        let reads = DispatchGroup()
        reads.enter()
        reads.enter()
        process.terminationHandler = { [weak self] finished in
            reads.wait()
            let stderr = errors.text
            DispatchQueue.main.async {
                self?.running = false
                guard finished.terminationStatus != 0 else { return onFinish(nil) }
                let reported = buffer.error ?? stderr
                onFinish(reported?.isEmpty == false ? reported
                                                    : "the download did not finish")
            }
        }
        // Set before the launch, not after: a process that fails at once runs
        // its termination handler first, and a flag set afterwards would stay
        // true for the rest of the session and block every later download.
        running = true
        do {
            try process.run()
            DispatchQueue.global(qos: .utility).async {
                defer { reads.leave() }
                while true {
                    let chunk = out.fileHandleForReading.availableData
                    guard !chunk.isEmpty else { return }
                    buffer.take(chunk) { update in
                        guard let fraction = update.fraction else { return }
                        DispatchQueue.main.async { onProgress(fraction) }
                    }
                }
            }
            DispatchQueue.global(qos: .utility).async {
                defer { reads.leave() }
                errors.append(err.fileHandleForReading.readDataToEndOfFile())
            }
        } catch {
            reads.leave()
            reads.leave()
            running = false
            DispatchQueue.main.async { onFinish(error.localizedDescription) }
        }
    }
}

// MARK: - Drop target

/// The list view, which also accepts audio dropped onto it.
///
/// Dragging a file onto a window is how a Mac has always said "do your thing
/// to this", and it is the shortest path from a recording sitting in Finder to
/// its transcript. Only audio, video and folders are accepted, checked by
/// content type rather than by file extension, so a dropped PDF is refused by
/// the cursor before it can become an error message. A folder stands for the
/// recordings in it, saved calls included.
class DropView: NSView {
    var onDrop: (([String]) -> Void)?
    private var accepting = false

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        registerForDraggedTypes([.fileURL])
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        registerForDraggedTypes([.fileURL])
    }

    private func mediaPaths(_ sender: NSDraggingInfo) -> [String] {
        let urls = sender.draggingPasteboard.readObjects(
            forClasses: [NSURL.self],
            options: [.urlReadingFileURLsOnly: true]) as? [URL] ?? []
        return urls.filter { url in
            guard let type = try? url.resourceValues(forKeys: [.contentTypeKey])
                    .contentType else { return false }
            return type.conforms(to: .audio) || type.conforms(to: .audiovisualContent)
                || type.conforms(to: .folder)
        }.map(\.path)
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        accepting = !mediaPaths(sender).isEmpty
        needsDisplay = true
        return accepting ? .copy : []
    }

    override func draggingExited(_ sender: NSDraggingInfo?) {
        accepting = false
        needsDisplay = true
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        accepting = false
        needsDisplay = true
        let paths = mediaPaths(sender)
        guard !paths.isEmpty else { return false }
        onDrop?(paths)
        return true
    }

    /// Said in the window rather than only in the cursor, because the cursor is
    /// the one thing the person dragging is not looking at.
    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard accepting else { return }
        let inset = bounds.insetBy(dx: 6, dy: 6)
        let path = NSBezierPath(roundedRect: inset, xRadius: 10, yRadius: 10)
        path.lineWidth = 2
        BrandPalette.accent.withAlphaComponent(0.9).setStroke()
        BrandPalette.accent.withAlphaComponent(0.08).setFill()
        path.fill()
        path.stroke()
    }
}

// MARK: - Table

final class PickerTable: NSTableView {
    var onConfirm: (() -> Void)?
    var onCancel: (() -> Void)?
    var onFocusSearch: (() -> Void)?

    override func keyDown(with event: NSEvent) {
        switch event.keyCode {
        case UInt16(kVK_Return), UInt16(kVK_ANSI_KeypadEnter):
            onConfirm?()
        case UInt16(kVK_Escape):
            onCancel?()
        default:
            // Typing a letter in the list jumps to the search field rather than
            // doing nothing, which is what a list with a search box above it
            // should do.
            if event.modifierFlags.intersection([.command, .control, .option]).isEmpty,
               let characters = event.charactersIgnoringModifiers,
               characters.count == 1,
               characters.rangeOfCharacter(from: .alphanumerics) != nil {
                onFocusSearch?()
                NSApp.sendEvent(event)
                return
            }
            super.keyDown(with: event)
        }
    }
}

/// Keep selection native in shape and behaviour, but bind its one saturated
/// colour to SpeeGuru rather than whichever unrelated accent the Mac uses.
final class VibrantRowView: NSTableRowView {
    /// A thin line along the top, where one section of the list ends and the
    /// next begins.
    var startsSection = false

    override func drawBackground(in dirtyRect: NSRect) {
        super.drawBackground(in: dirtyRect)
        guard startsSection else { return }
        let line = NSRect(x: bounds.minX + 4, y: isFlipped ? bounds.minY : bounds.maxY - 1,
                          width: bounds.width - 8, height: 1)
        effectiveAppearance.performAsCurrentDrawingAppearance {
            NSColor.labelColor.withAlphaComponent(0.35).setFill()
            line.fill(using: .sourceOver)
        }
    }

    override var isEmphasized: Bool {
        get { true }
        set { }
    }

    override func drawSelection(in dirtyRect: NSRect) {
        guard selectionHighlightStyle != .none else { return }
        let path = NSBezierPath(
            roundedRect: bounds.insetBy(dx: 0, dy: 2),
            xRadius: 6, yRadius: 6)
        BrandPalette.accent.setFill()
        path.fill()
    }
}

// MARK: - Panel

/// The Voice Notes browser.
///
/// Same locked direction as the indicator, expressed in native materials: a
/// column-headed list with a search field above it, hairline separators rather
/// than boxes, monospaced digits for the two numeric columns, and a single
/// definite state on screen at any moment. The structure - search, then column
/// headers, then rows carrying name on the left and metadata right-aligned -
/// is taken from ElevenLabs' voice isolator history, which solves exactly this
/// problem: a short list of recordings that has to be scannable at a glance.
///
/// Loading, empty, unreadable and failed are four different situations with four
/// different remedies, so they get four different messages. The previous build
/// showed all of them as one grey line under an empty table, which reads as "you
/// have no voice notes" even when the truth is that the folder could not be read.
final class VoicePanel: NSPanel, NSTableViewDataSource, NSTableViewDelegate {
    /// The call folder whose transcript this window is writing, if any, and
    /// the one Transcribe Selected is on.
    private var transcribingCallFolder: URL?
    private var batchCallFolder: URL?
    /// The last run started here that has reported a step of its own.
    private var reportedRun = 0
    func isTranscribingCall(_ folder: URL) -> Bool {
        [transcribingCallFolder, batchCallFolder].contains {
            $0?.standardizedFileURL.path == folder.standardizedFileURL.path
        }
    }

    /// A call transcript finished after its window was closed.
    var onCallReadyInBackground: ((StoredCallRecording, TranscriptResult) -> Void)?

    /// Transcribe Event is what the window is showing right now.
    var isShowingEvent: Bool { isVisible && mode == .event }

    private enum Mode { case list, transcript, event }

    /// What the list is currently able to show. Exactly one of these is true.
    private enum ListState {
        case loading
        case loaded([Note])
        case empty(title: String, detail: String, symbol: String)
        case failed(String)
    }

    /// Where the rows come from. WhatsApp's own cache, or files chosen by
    /// hand. Both end up in the same table, because a file to transcribe and a
    /// voice note to transcribe are the same row with a different origin.
    private enum Source { case whatsapp, files }

    private struct ActiveCall {
        let recording: StoredCallRecording
        let language: String
        let engine: DictationEngine
        /// Opened from a row in the list, so Back returns to the list.
        var fromList = false
    }

    private var state: ListState = .loading
    private var source: Source = .whatsapp
    /// Files added this session, newest first. Held in memory and nowhere else:
    /// a list of things to transcribe is a working set, and writing it to disk
    /// would be keeping a record of what somebody transcribed.
    private var addedFiles: [Note] = []
    private var rows: [Note] = []
    /// One row of the table: a note, by its place in `rows`, or the heading
    /// above a WhatsApp group's notes. Files and calls have no headings.
    private enum TableRow {
        case group(id: String, name: String, count: Int, hidden: Int)
        case note(Int)
    }
    private var tableRows: [TableRow] = []
    /// Voice notes are read this many at a time. A group's notes past
    /// `groupShare` are read too but not counted, and are folded away under its
    /// heading, so one busy group cannot push the other chats off the list.
    private static let notePage = 60
    private static let groupShare = 5
    /// LIST_CEILING in wa_voice.py: the most notes read, as a multiple of the limit.
    private static let listCeiling = 5
    private var noteLimit = VoicePanel.notePage
    private var loadingOlder = false
    /// Groups unfolded since the list was opened, by chat.
    private var unfolded: Set<String> = []
    private var query = ""
    private var loadGeneration = 0
    private var requestGeneration = 0
    private var mode: Mode = .list
    private var current: Note?
    private var activeCall: ActiveCall?
    private var anchor: () -> NSRect?

    private let table = PickerTable()
    private let scroll = NSScrollView()
    private let search = NSSearchField()
    private let headingLabel = NSTextField(labelWithString: "Voice Notes")
    private let sourceButton = NSButton()
    private let nameColumnLabel = NSTextField(labelWithString: "FROM")
    private let countLabel = NSTextField(labelWithString: "")
    private let hintLabel = NSTextField(labelWithString: "")
    /// Files list only: transcribe every file in turn, then copy them all.
    private let allButton = NSButton()
    private var batchRunning = false
    /// The step the item being transcribed is on, above the hint line. The
    /// list ends above it while a batch runs, and at the hint line otherwise.
    private let batchProgress = StepProgressView()
    private var listAboveHint: NSLayoutConstraint?
    private var listAboveProgress: NSLayoutConstraint?
    private var batchTexts: [String] = []
    /// Files ticked for Transcribe Selected, by path.
    private var batchSelection: Set<String> = []
    /// The list is every saved call, from Call Recordings > Batch Transcribe.
    private var showingCalls = false
    private let placeholder = StateView()
    private var columnsRow: NSView?
    private var columnsDivider: NSView?

    private let listView = DropView()
    private let detailView = DropView()
    /// Transcribe Event: Files' second mode, one long recording with many
    /// speakers. Its run lives in EventJob, so hiding this view stops nothing.
    let eventView = EventView()
    /// Files | Event, where the Files list has its heading.
    private let filesModeSwitch = NSSegmentedControl(labels: ["Files", "Event"], trackingMode: .selectOne,
                                                     target: nil, action: nil)
    /// Transcribe Files was last left in Event mode, so it reopens there.
    private var eventPreferred = false
    private let backButton = NSButton()
    private let detailTitle = NSTextField(labelWithString: "")
    private let detailMeta = NSTextField(labelWithString: "")
    private let provenanceTag = TagLabel()
    private let transcriptText = NSTextView()
    private let spinner = NSProgressIndicator()
    /// Takes over from the spinner once the run says which step it is on.
    /// In the middle of an empty transcript, above one that is already there.
    private let detailProgress = StepProgressView()
    private var progressInMiddle: [NSLayoutConstraint] = []
    private var progressAboveText: [NSLayoutConstraint] = []
    private let copyButton = NSButton()
    private let noteLanguage = NSPopUpButton()
    private let retranscribeButton = NSButton()
    /// Calls split by voice only: name the voices without transcribing again.
    private let speakersButton = NSButton()
    private let languageNotice = NSTextField(wrappingLabelWithString: "")
    private var acceptedTranscript: TranscriptResult?

    init(anchor: @escaping () -> NSRect?) {
        self.anchor = anchor
        super.init(contentRect: NSRect(origin: .zero, size: Config.panelSize),
                   styleMask: [.titled, .closable, .fullSizeContentView, .utilityWindow],
                   backing: .buffered, defer: false)

        // A menu bar panel should read as part of the system, not as a document
        // window: transparent titlebar, no title, translucent material behind.
        titlebarAppearsTransparent = true
        titleVisibility = .hidden
        isMovableByWindowBackground = true
        isFloatingPanel = true
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = false
        // No traffic lights: a panel hanging off the menu bar should read like a
        // dropdown, and they would sit exactly where the back button goes.
        // Escape steps back or closes, and the icon toggles.
        for b in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
            standardWindowButton(b)?.isHidden = true
        }

        let vibrancy = NSVisualEffectView()
        vibrancy.material = .popover
        vibrancy.blendingMode = .behindWindow
        vibrancy.state = .active
        vibrancy.translatesAutoresizingMaskIntoConstraints = false

        buildList()
        buildDetail()

        listView.translatesAutoresizingMaskIntoConstraints = false
        detailView.translatesAutoresizingMaskIntoConstraints = false
        detailView.isHidden = true
        eventView.translatesAutoresizingMaskIntoConstraints = false
        eventView.isHidden = true
        eventView.onFiles = { [weak self] in
            self?.eventPreferred = false
            self?.showList()
            self?.updateChrome()
        }
        eventView.onVoiceNotes = { [weak self] in
            self?.showList()
            self?.showWhatsApp()
        }
        // Reading a transcript is exactly when the next file turns up. Dropping
        // on the window works wherever the window happens to be.
        detailView.onDrop = { [weak self] paths in
            self?.showList()
            self?.add(paths: paths)
        }

        vibrancy.addSubview(listView)
        vibrancy.addSubview(detailView)
        vibrancy.addSubview(eventView)
        for v in [listView, detailView, eventView] {
            NSLayoutConstraint.activate([
                v.topAnchor.constraint(equalTo: vibrancy.topAnchor),
                v.leadingAnchor.constraint(equalTo: vibrancy.leadingAnchor),
                v.trailingAnchor.constraint(equalTo: vibrancy.trailingAnchor),
                v.bottomAnchor.constraint(equalTo: vibrancy.bottomAnchor),
            ])
        }
        contentView = vibrancy
    }

    // MARK: List view

    private func buildList() {
        let heading = headingLabel
        heading.font = .systemFont(ofSize: 13, weight: .semibold)
        heading.translatesAutoresizingMaskIntoConstraints = false

        // One button, because there are only ever two places to be: adding
        // files, or back among the voice notes.
        sourceButton.bezelStyle = .accessoryBarAction
        sourceButton.controlSize = .small
        sourceButton.font = .systemFont(ofSize: 11)
        sourceButton.target = self
        sourceButton.action = #selector(toggleSource)
        sourceButton.translatesAutoresizingMaskIntoConstraints = false

        filesModeSwitch.segmentStyle = .rounded
        filesModeSwitch.controlSize = .small
        filesModeSwitch.font = .systemFont(ofSize: 11)
        filesModeSwitch.selectedSegment = 0
        filesModeSwitch.selectedSegmentBezelColor = BrandPalette.accent
        filesModeSwitch.target = self
        filesModeSwitch.action = #selector(filesModeChanged)
        filesModeSwitch.setToolTip("Files: one or more recordings, transcribed in turn", forSegment: 0)
        filesModeSwitch.setToolTip("Event: one long recording with many speakers", forSegment: 1)
        filesModeSwitch.translatesAutoresizingMaskIntoConstraints = false
        filesModeSwitch.isHidden = true

        countLabel.font = .systemFont(ofSize: 11)
        countLabel.textColor = .secondaryLabelColor
        countLabel.alignment = .right
        countLabel.translatesAutoresizingMaskIntoConstraints = false

        search.placeholderString = "Search by name"
        search.font = .systemFont(ofSize: 12)
        search.translatesAutoresizingMaskIntoConstraints = false
        search.target = self
        search.action = #selector(searchChanged)
        search.sendsSearchStringImmediately = true
        search.sendsWholeSearchString = false
        // Down-arrow out of the field and into the list, so the keyboard path
        // from typing a name to opening it never needs the mouse.
        search.delegate = self

        let columns = columnHeaderRow()
        columnsRow = columns

        let col = NSTableColumn(identifier: .init("note"))
        col.resizingMask = .autoresizingMask
        table.addTableColumn(col)
        table.headerView = nil
        table.rowHeight = 42
        table.dataSource = self
        table.delegate = self
        table.style = .inset
        table.backgroundColor = .clear
        table.doubleAction = #selector(confirmClicked)
        table.target = self
        table.onConfirm = { [weak self] in self?.confirmSelection() }
        table.onCancel = { [weak self] in self?.orderOut(nil) }
        table.onFocusSearch = { [weak self] in self?.focusSearch() }

        scroll.documentView = table
        scroll.hasVerticalScroller = true
        scroll.drawsBackground = false
        scroll.automaticallyAdjustsContentInsets = false
        scroll.translatesAutoresizingMaskIntoConstraints = false

        placeholder.translatesAutoresizingMaskIntoConstraints = false
        placeholder.isHidden = true

        hintLabel.stringValue = "↩ transcribe    ⌘F search    esc close"
        hintLabel.font = .systemFont(ofSize: 10)
        hintLabel.textColor = .tertiaryLabelColor
        hintLabel.lineBreakMode = .byTruncatingTail
        hintLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        hintLabel.translatesAutoresizingMaskIntoConstraints = false
        batchProgress.translatesAutoresizingMaskIntoConstraints = false

        let divider = hairline()
        columnsDivider = divider

        allButton.title = "Transcribe All"
        allButton.bezelStyle = .accessoryBarAction
        allButton.controlSize = .small
        allButton.font = .systemFont(ofSize: 11)
        allButton.target = self
        allButton.action = #selector(bottomButtonPressed)
        allButton.isHidden = true
        allButton.translatesAutoresizingMaskIntoConstraints = false

        for v in [heading, filesModeSwitch, sourceButton, countLabel, search, columns, scroll,
                  placeholder, hintLabel, divider, allButton, batchProgress] {
            listView.addSubview(v)
        }
        let aboveHint = scroll.bottomAnchor.constraint(equalTo: hintLabel.topAnchor, constant: -8)
        listAboveHint = aboveHint
        listAboveProgress = scroll.bottomAnchor.constraint(equalTo: batchProgress.topAnchor, constant: -8)
        listView.onDrop = { [weak self] paths in self?.add(paths: paths) }
        NSLayoutConstraint.activate([
            heading.topAnchor.constraint(equalTo: listView.topAnchor, constant: 12),
            heading.leadingAnchor.constraint(equalTo: listView.leadingAnchor, constant: 16),
            filesModeSwitch.centerYAnchor.constraint(equalTo: heading.centerYAnchor),
            filesModeSwitch.leadingAnchor.constraint(equalTo: listView.leadingAnchor, constant: 14),
            sourceButton.centerYAnchor.constraint(equalTo: heading.centerYAnchor),
            sourceButton.trailingAnchor.constraint(equalTo: listView.trailingAnchor,
                                                   constant: -14),

            countLabel.centerYAnchor.constraint(equalTo: heading.centerYAnchor),
            countLabel.trailingAnchor.constraint(equalTo: sourceButton.leadingAnchor,
                                                 constant: -10),

            search.topAnchor.constraint(equalTo: heading.bottomAnchor, constant: 10),
            search.leadingAnchor.constraint(equalTo: listView.leadingAnchor, constant: 14),
            search.trailingAnchor.constraint(equalTo: listView.trailingAnchor, constant: -14),

            // Leading edge lines up with where a row's name starts, not with the
            // row's own edge, so the header sits over the column it names.
            columns.topAnchor.constraint(equalTo: search.bottomAnchor, constant: 12),
            columns.leadingAnchor.constraint(equalTo: listView.leadingAnchor, constant: 50),
            columns.trailingAnchor.constraint(equalTo: listView.trailingAnchor, constant: -24),

            divider.topAnchor.constraint(equalTo: columns.bottomAnchor, constant: 5),
            divider.leadingAnchor.constraint(equalTo: listView.leadingAnchor, constant: 16),
            divider.trailingAnchor.constraint(equalTo: listView.trailingAnchor, constant: -16),

            scroll.topAnchor.constraint(equalTo: divider.bottomAnchor, constant: 2),
            scroll.leadingAnchor.constraint(equalTo: listView.leadingAnchor, constant: 6),
            scroll.trailingAnchor.constraint(equalTo: listView.trailingAnchor, constant: -6),
            aboveHint,

            batchProgress.leadingAnchor.constraint(equalTo: listView.leadingAnchor, constant: 16),
            batchProgress.trailingAnchor.constraint(equalTo: listView.trailingAnchor, constant: -16),
            batchProgress.bottomAnchor.constraint(equalTo: hintLabel.topAnchor, constant: -10),

            placeholder.topAnchor.constraint(equalTo: scroll.topAnchor),
            placeholder.leadingAnchor.constraint(equalTo: listView.leadingAnchor, constant: 16),
            placeholder.trailingAnchor.constraint(equalTo: listView.trailingAnchor, constant: -16),
            placeholder.bottomAnchor.constraint(equalTo: scroll.bottomAnchor),

            hintLabel.leadingAnchor.constraint(equalTo: listView.leadingAnchor, constant: 16),
            hintLabel.bottomAnchor.constraint(equalTo: listView.bottomAnchor, constant: -10),
            hintLabel.trailingAnchor.constraint(lessThanOrEqualTo: allButton.leadingAnchor,
                                                constant: -8),
            allButton.centerYAnchor.constraint(equalTo: hintLabel.centerYAnchor),
            allButton.trailingAnchor.constraint(equalTo: listView.trailingAnchor, constant: -14),
        ])
    }

    /// Small right-aligned column labels, the one place the list says what its
    /// numbers mean.
    private func columnHeaderRow() -> NSView {
        let row = NSView()
        row.translatesAutoresizingMaskIntoConstraints = false
        let name = nameColumnLabel
        styleColumnLabel(name)
        let when = columnLabel("WHEN")
        let length = columnLabel("LENGTH")
        for v in [name, when, length] { row.addSubview(v) }
        NSLayoutConstraint.activate([
            row.heightAnchor.constraint(equalToConstant: 12),
            name.leadingAnchor.constraint(equalTo: row.leadingAnchor),
            name.centerYAnchor.constraint(equalTo: row.centerYAnchor),
            length.trailingAnchor.constraint(equalTo: row.trailingAnchor),
            length.centerYAnchor.constraint(equalTo: row.centerYAnchor),
            when.trailingAnchor.constraint(equalTo: length.leadingAnchor, constant: -14),
            when.centerYAnchor.constraint(equalTo: row.centerYAnchor),
        ])
        return row
    }

    private func columnLabel(_ text: String) -> NSTextField {
        let label = NSTextField(labelWithString: text)
        styleColumnLabel(label)
        return label
    }

    private func styleColumnLabel(_ label: NSTextField) {
        label.font = .systemFont(ofSize: 9, weight: .semibold)
        label.textColor = .tertiaryLabelColor
        label.translatesAutoresizingMaskIntoConstraints = false
    }

    /// Column headers only exist when there are columns. Leaving them above an
    /// empty state promises a table that is not there.
    private func showColumnHeaders(_ visible: Bool) {
        columnsRow?.isHidden = !visible
        columnsDivider?.isHidden = !visible
    }

    /// "Transcribe 3 Selected", then "Copy All" for what the batch produced.
    /// On the voice notes it is "Load Older" instead, while there are any.
    private func updateBatchButton() {
        if source == .whatsapp {
            allButton.isHidden = !moreNotes
            allButton.title = loadingOlder ? "Loading…" : "Load Older"
            allButton.isEnabled = !loadingOlder
            allButton.toolTip = "Add the voice notes before these to the list"
            return
        }
        allButton.toolTip = "Transcribe the ticked files one after another and save each one"
        allButton.isHidden = !(source == .files && !addedFiles.isEmpty)
        if batchRunning {
            allButton.title = "Transcribing…"
            allButton.isEnabled = false
        } else if batchSelection.isEmpty && !batchTexts.isEmpty {
            allButton.title = "Copy All"
            allButton.isEnabled = true
        } else {
            let count = batchSelection.count
            allButton.title = count == 0 ? (showingCalls ? "Tick calls to transcribe" : "Tick files to transcribe")
                                         : "Transcribe \(count) Selected"
            allButton.isEnabled = count > 0
        }
    }

    private func untick(_ path: String) {
        batchSelection.remove(path)
        if let row = tableRow(of: path) {
            table.reloadData(forRowIndexes: IndexSet(integer: row), columnIndexes: IndexSet(integer: 0))
        }
        updateBatchButton()
    }

    /// Done: untick it and show it as transcribed, without reloading the list.
    private func markTranscribed(_ path: String) {
        batchSelection.remove(path)
        if let index = addedFiles.firstIndex(where: { $0.path == path }) {
            addedFiles[index].transcribed = true
        }
        // The state is what a search rebuilds the rows from.
        if source == .files, case .loaded = state { state = .loaded(addedFiles) }
        if let index = rows.firstIndex(where: { $0.path == path }), let row = tableRow(of: path) {
            rows[index].transcribed = true
            table.reloadData(forRowIndexes: IndexSet(integer: row), columnIndexes: IndexSet(integer: 0))
        }
        updateBatchButton()
    }

    /// Only offer the keys that currently do something. Advertising "return to
    /// transcribe" with nothing to transcribe is a small lie the interface does
    /// not need to tell.
    private func updateHint() {
        updateBatchButton()
        guard !batchRunning else { return }       // the batch owns this line meanwhile
        hintLabel.stringValue = rows.isEmpty
            ? "esc close"
            : "↩ transcribe    ⌘F search    esc close"
    }

    /// The batch has moved on to its next item, which has not reported yet.
    private func showBatchItem(_ index: Int, of count: Int, name: String) {
        hintLabel.stringValue = "\(index + 1) of \(count): \(name)"
        batchProgress.show(CallProgress())
        listAboveHint?.isActive = false
        listAboveProgress?.isActive = true
    }

    private func endBatchProgress() {
        batchProgress.clear()
        listAboveProgress?.isActive = false
        listAboveHint?.isActive = true
    }

    /// Transcribe the ticked files in turn, in the background, saying which one
    /// it is on. Every one is saved to the transcripts folder, even with
    /// saving switched off, because keeping them is the point of a batch, and
    /// a file already transcribed is read back rather than run again. Each is
    /// marked transcribed and unticked as it finishes; then the button copies
    /// them all.
    @objc private func bottomButtonPressed() {
        source == .whatsapp ? loadOlder() : transcribeAllOrCopy()
    }

    @objc private func transcribeAllOrCopy() {
        if !batchRunning && batchSelection.isEmpty && !batchTexts.isEmpty {
            setPasteboard(batchTexts.joined(separator: "\n\n———\n\n"))
            hintLabel.stringValue = "All \(batchTexts.count) copied to the clipboard"
            return
        }
        guard !batchRunning else { return }
        let files = addedFiles.filter { batchSelection.contains($0.path) }
        guard !files.isEmpty else { return }
        batchRunning = true
        batchTexts = []
        updateBatchButton()
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            var texts: [String] = []
            var failed = 0
            var saved = false
            for (index, note) in files.enumerated() {
                DispatchQueue.main.async {
                    self?.showBatchItem(index, of: files.count, name: note.name)
                }
                let onProgress: (CallProgress) -> Void = { progress in
                    self?.batchProgress.show(progress)
                    // The same item opened from the list waits for this run.
                    self?.showProgress(progress, of: note.path)
                }
                do {
                    let result: TranscriptResult
                    if note.isCall {
                        // As Transcribe Conversation does it, locally: Me and
                        // Other, saved under the call's own name.
                        guard let call = CallStorage.summary(for: URL(fileURLWithPath: note.path)) else {
                            throw CocoaError(.fileReadNoSuchFile)
                        }
                        DispatchQueue.main.async { self?.batchCallFolder = call.folder }
                        var arguments = ["call", call.folder.path, "--json",
                                         "--label=" + call.transcriptLabel, "--language", "auto",
                                         "--engine", "parakeet", "--fallback-apple"]
                        if !call.complete { arguments.append("--allow-incomplete") }
                        result = try Runner.transcribe(arguments, onProgress: onProgress)
                    } else {
                        result = try Runner.transcribe(["transcribe", note.path, "--json",
                                                        "--label=" + note.name, "--source", "file",
                                                        "--keep"], onProgress: onProgress)
                    }
                    texts.append("\(note.name)\n\n\(result.text)")
                    saved = saved || result.saved != nil || result.cached == true
                    DispatchQueue.main.async { self?.markTranscribed(note.path) }
                } catch {
                    failed += 1
                    // Unticked so the batch can end on Copy All; tick it again
                    // to retry it.
                    DispatchQueue.main.async { self?.untick(note.path) }
                }
            }
            DispatchQueue.main.async {
                guard let self else { return }
                self.batchRunning = false
                self.batchCallFolder = nil
                self.batchTexts = texts
                self.endBatchProgress()
                self.hintLabel.stringValue = "\(texts.count) transcribed"
                    + (failed > 0 ? ", \(failed) could not be" : "")
                    + (saved ? " · saved in your transcripts folder" : "")
                self.updateBatchButton()
            }
        }
    }

    private func hairline() -> NSView {
        let line = NSView()
        line.wantsLayer = true
        line.layer?.backgroundColor = NSColor.separatorColor.cgColor
        line.translatesAutoresizingMaskIntoConstraints = false
        line.heightAnchor.constraint(equalToConstant: 1).isActive = true
        return line
    }

    // MARK: Detail view

    private func buildDetail() {
        backButton.title = " Notes"
        backButton.image = NSImage(systemSymbolName: "chevron.left",
                                   accessibilityDescription: "Back to the list")
        backButton.imagePosition = .imageLeading
        backButton.bezelStyle = .accessoryBar
        backButton.isBordered = false
        backButton.font = .systemFont(ofSize: 12)
        backButton.contentTintColor = BrandPalette.accent
        backButton.target = self
        backButton.action = #selector(goBack)
        backButton.translatesAutoresizingMaskIntoConstraints = false
        backButton.keyEquivalent = "["
        backButton.keyEquivalentModifierMask = .command

        detailTitle.font = .systemFont(ofSize: 13, weight: .semibold)
        detailTitle.lineBreakMode = .byTruncatingTail
        // Cut a long group name off instead of widening the window to fit it.
        detailTitle.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        detailTitle.alignment = .center
        detailTitle.translatesAutoresizingMaskIntoConstraints = false

        detailMeta.font = .systemFont(ofSize: 11)
        detailMeta.textColor = .secondaryLabelColor
        detailMeta.alignment = .center
        detailMeta.translatesAutoresizingMaskIntoConstraints = false
        detailMeta.lineBreakMode = .byTruncatingTail

        provenanceTag.translatesAutoresizingMaskIntoConstraints = false
        provenanceTag.isHidden = true

        transcriptText.isEditable = false
        transcriptText.isSelectable = true
        transcriptText.drawsBackground = false
        transcriptText.font = .systemFont(ofSize: 13)
        transcriptText.textContainerInset = NSSize(width: 8, height: 8)

        let tScroll = NSScrollView()
        tScroll.documentView = transcriptText
        tScroll.hasVerticalScroller = true
        tScroll.drawsBackground = false
        tScroll.translatesAutoresizingMaskIntoConstraints = false
        transcriptText.autoresizingMask = [.width]

        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.isDisplayedWhenStopped = false
        spinner.translatesAutoresizingMaskIntoConstraints = false
        detailProgress.translatesAutoresizingMaskIntoConstraints = false

        copyButton.title = "Copy"
        copyButton.bezelStyle = .rounded
        copyButton.controlSize = .small
        copyButton.target = self
        copyButton.action = #selector(copyTranscript)
        copyButton.translatesAutoresizingMaskIntoConstraints = false
        copyButton.keyEquivalent = "c"
        copyButton.keyEquivalentModifierMask = .command

        noteLanguage.controlSize = .small
        noteLanguage.font = .systemFont(ofSize: 11)
        noteLanguage.translatesAutoresizingMaskIntoConstraints = false
        noteLanguage.setAccessibilityLabel("Transcription language")
        noteLanguage.toolTip = "Choose the language of this note, then click Transcribe Again."
        let languages = ["auto", "en", "ro", "bg", "hr", "cs", "da", "nl", "et", "fi", "fr",
                         "de", "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "sk", "sl",
                         "es", "sv", "ru", "uk", "ja", "ko", "zh", "yue"]
        for code in languages {
            let name = code == "auto" ? "Auto-detect" :
                (Locale(identifier: "en").localizedString(forLanguageCode: code) ?? code)
            noteLanguage.addItem(withTitle: name)
            noteLanguage.lastItem?.representedObject = code
        }
        noteLanguage.target = self
        noteLanguage.action = #selector(noteLanguageChanged)

        retranscribeButton.title = "Transcribe Again"
        retranscribeButton.bezelStyle = .rounded
        retranscribeButton.controlSize = .small
        retranscribeButton.translatesAutoresizingMaskIntoConstraints = false
        retranscribeButton.target = self
        retranscribeButton.action = #selector(retranscribeNote)
        retranscribeButton.toolTip = "Run recognition again using the selected language."

        speakersButton.title = "Speakers…"
        speakersButton.bezelStyle = .rounded
        speakersButton.controlSize = .small
        speakersButton.translatesAutoresizingMaskIntoConstraints = false
        speakersButton.target = self
        speakersButton.action = #selector(nameSpeakers)
        speakersButton.toolTip = "See who spoke in this call and give each voice a name."
        speakersButton.setAccessibilityLabel("Name the speakers in this call")
        speakersButton.isHidden = true

        languageNotice.font = .systemFont(ofSize: 10)
        languageNotice.maximumNumberOfLines = 2
        languageNotice.lineBreakMode = .byWordWrapping
        languageNotice.preferredMaxLayoutWidth = Config.panelSize.width - 24
        languageNotice.textColor = .secondaryLabelColor
        languageNotice.translatesAutoresizingMaskIntoConstraints = false

        for v in [backButton, detailTitle, detailMeta, provenanceTag, tScroll, spinner, detailProgress,
                  copyButton, noteLanguage, retranscribeButton, speakersButton, languageNotice] {
            detailView.addSubview(v)
        }
        progressInMiddle = [
            tScroll.topAnchor.constraint(equalTo: languageNotice.bottomAnchor, constant: 6),
            detailProgress.centerYAnchor.constraint(equalTo: tScroll.centerYAnchor),
        ]
        progressAboveText = [
            detailProgress.topAnchor.constraint(equalTo: languageNotice.bottomAnchor, constant: 8),
            tScroll.topAnchor.constraint(equalTo: detailProgress.bottomAnchor, constant: 8),
        ]
        NSLayoutConstraint.activate(progressInMiddle + [
            backButton.topAnchor.constraint(equalTo: detailView.topAnchor, constant: 8),
            backButton.leadingAnchor.constraint(equalTo: detailView.leadingAnchor, constant: 8),

            detailTitle.centerYAnchor.constraint(equalTo: backButton.centerYAnchor),
            detailTitle.centerXAnchor.constraint(equalTo: detailView.centerXAnchor),
            detailTitle.leadingAnchor.constraint(greaterThanOrEqualTo: backButton.trailingAnchor, constant: 6),
            detailTitle.trailingAnchor.constraint(lessThanOrEqualTo: detailView.trailingAnchor, constant: -8),

            detailMeta.topAnchor.constraint(equalTo: backButton.bottomAnchor, constant: 3),
            detailMeta.centerXAnchor.constraint(equalTo: detailView.centerXAnchor),
            detailMeta.leadingAnchor.constraint(greaterThanOrEqualTo: detailView.leadingAnchor, constant: 12),
            detailMeta.trailingAnchor.constraint(lessThanOrEqualTo: detailView.trailingAnchor, constant: -12),

            noteLanguage.topAnchor.constraint(equalTo: detailMeta.bottomAnchor, constant: 8),
            noteLanguage.leadingAnchor.constraint(equalTo: detailView.leadingAnchor, constant: 12),
            noteLanguage.widthAnchor.constraint(greaterThanOrEqualToConstant: 110),
            retranscribeButton.centerYAnchor.constraint(equalTo: noteLanguage.centerYAnchor),
            retranscribeButton.trailingAnchor.constraint(equalTo: detailView.trailingAnchor, constant: -12),
            speakersButton.centerYAnchor.constraint(equalTo: noteLanguage.centerYAnchor),
            speakersButton.trailingAnchor.constraint(equalTo: retranscribeButton.leadingAnchor, constant: -6),
            noteLanguage.trailingAnchor.constraint(lessThanOrEqualTo: speakersButton.leadingAnchor, constant: -8),
            languageNotice.topAnchor.constraint(equalTo: noteLanguage.bottomAnchor, constant: 3),
            languageNotice.leadingAnchor.constraint(equalTo: detailView.leadingAnchor, constant: 12),
            languageNotice.trailingAnchor.constraint(equalTo: detailView.trailingAnchor, constant: -12),

            tScroll.leadingAnchor.constraint(equalTo: detailView.leadingAnchor, constant: 8),
            tScroll.trailingAnchor.constraint(equalTo: detailView.trailingAnchor, constant: -8),
            tScroll.bottomAnchor.constraint(equalTo: copyButton.topAnchor, constant: -8),

            spinner.centerXAnchor.constraint(equalTo: detailView.centerXAnchor),
            spinner.centerYAnchor.constraint(equalTo: tScroll.centerYAnchor),
            detailProgress.leadingAnchor.constraint(equalTo: detailView.leadingAnchor, constant: 16),
            detailProgress.trailingAnchor.constraint(equalTo: detailView.trailingAnchor, constant: -16),

            provenanceTag.leadingAnchor.constraint(equalTo: detailView.leadingAnchor, constant: 12),
            provenanceTag.centerYAnchor.constraint(equalTo: copyButton.centerYAnchor),
            provenanceTag.trailingAnchor.constraint(lessThanOrEqualTo: copyButton.leadingAnchor, constant: -8),

            copyButton.trailingAnchor.constraint(equalTo: detailView.trailingAnchor, constant: -12),
            copyButton.bottomAnchor.constraint(equalTo: detailView.bottomAnchor, constant: -10),
        ])
        // 150 points when there is room. Speakers... beside Transcribe Again
        // takes some of it on a split call, and the buttons keep their titles
        // whole: the language menu is what gives way.
        let preferredLanguageWidth = noteLanguage.widthAnchor.constraint(equalToConstant: 150)
        preferredLanguageWidth.priority = NSLayoutConstraint.Priority(rawValue: 740)
        preferredLanguageWidth.isActive = true
        for button in [speakersButton, retranscribeButton] {
            button.setContentCompressionResistancePriority(.required, for: .horizontal)
        }
    }

    // MARK: Progress

    /// Where the run behind the transcript on screen has got to. `run` is the
    /// window's own run; nil is one started elsewhere, when the call stopped
    /// or by Transcribe Selected.
    ///
    /// Only what is on screen and still being written takes it. A call opened
    /// again while its earlier run is going waits for that run to finish, so
    /// the earlier run's steps are shown until the new one has its own.
    func showProgress(_ progress: CallProgress, of path: String, run: Int? = nil) {
        guard isVisible, mode == .transcript, !retranscribeButton.isEnabled,
              let shown = activeCall?.recording.folder.path ?? current?.path,
              (shown as NSString).standardizingPath == (path as NSString).standardizingPath else { return }
        if run == requestGeneration {
            reportedRun = requestGeneration
        } else if reportedRun == requestGeneration {
            return
        }
        spinner.stopAnimation(nil)
        let empty = transcriptText.string.isEmpty
        if detailProgress.isHidden {
            NSLayoutConstraint.deactivate(empty ? progressAboveText : progressInMiddle)
            NSLayoutConstraint.activate(empty ? progressInMiddle : progressAboveText)
            if empty {
                languageNotice.stringValue = "Writing the transcript. It keeps going if you close this window."
            }
        }
        detailProgress.show(progress)
    }

    /// The run on screen has ended, or is no longer on screen.
    private func endDetailActivity() {
        spinner.stopAnimation(nil)
        detailProgress.clear()
        NSLayoutConstraint.deactivate(progressAboveText)
        NSLayoutConstraint.activate(progressInMiddle)
    }

    // MARK: Presentation

    /// Hidden by any route - Escape, the menu bar shortcut, Close - the call
    /// it showed is no longer on screen, so a result still being written for
    /// it is announced instead of drawn into a window nobody can see.
    override func orderOut(_ sender: Any?) {
        activeCall = nil
        endDetailActivity()
        super.orderOut(sender)
    }

    /// Show anchored under the menu bar icon, always returning to the list.
    ///
    /// The panel appears first and fills in after. Listing shells out to a
    /// script that probes every candidate file's duration, which is far too slow
    /// to run on the main thread: doing so froze the whole app until it
    /// finished.
    func present() {
        activeCall = nil
        showList()
        startNotesOver()
        updateChrome()
        apply(.loading)
        positionUnderAnchor()
        makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        makeFirstResponder(table)
        reloadAsync()
    }

    /// Sit just below the status item, nudged to stay fully on screen.
    private func positionUnderAnchor() {
        guard let rect = anchor() else { center(); return }
        let size = frame.size
        var origin = NSPoint(x: rect.midX - size.width / 2, y: rect.minY - size.height - 6)
        let screen = NSScreen.screens.first { $0.frame.intersects(rect) } ?? NSScreen.main
        if let vis = screen?.visibleFrame {
            origin.x = min(max(vis.minX + 8, origin.x), vis.maxX - size.width - 8)
            origin.y = max(vis.minY + 8, origin.y)
        }
        setFrameOrigin(origin)
    }

    private func showList() {
        mode = .list
        endDetailActivity()
        detailView.isHidden = true
        eventView.isHidden = true
        listView.isHidden = false
        resize(to: Config.panelSize)
        makeFirstResponder(table)
    }

    /// Transcribe Event, in place of the Files list. Taller, because it is a
    /// form and a progress card rather than a list.
    private func showEvent() {
        mode = .event
        endDetailActivity()
        source = .files
        showingCalls = false
        eventPreferred = true
        listView.isHidden = true
        detailView.isHidden = true
        eventView.isHidden = false
        eventView.modeSwitch.selectedSegment = 1
        resize(to: EventView.preferredSize)
    }

    /// Change height keeping the top edge where it is, as a menu would, and
    /// never past the bottom of the screen.
    private func resize(to size: NSSize) {
        guard frame.size != size else { return }
        var next = NSRect(x: frame.minX, y: frame.maxY - size.height,
                          width: size.width, height: size.height)
        if let visible = (screen ?? NSScreen.main)?.visibleFrame, next.minY < visible.minY + 8 {
            next.origin.y = visible.minY + 8
        }
        setFrame(next, display: true)
    }

    @objc private func filesModeChanged() {
        guard filesModeSwitch.selectedSegment == 1 else { return }
        filesModeSwitch.selectedSegment = 0
        presentEvent()
    }

    /// Open on Transcribe Event: the form, or the run in progress, or how it
    /// ended. Nothing is started by opening it.
    func presentEvent(activate: Bool = true) {
        activeCall = nil
        showEvent()
        if !isVisible { positionUnderAnchor() }
        makeKeyAndOrderFront(nil)
        if activate { NSApp.activate(ignoringOtherApps: true) }
        eventView.willAppear()
    }

    private func showDetail(_ note: Note) {
        mode = .transcript
        current = note
        listView.isHidden = true
        eventView.isHidden = true
        detailView.isHidden = false
        resize(to: Config.panelSize)
        detailTitle.stringValue = note.title
        detailTitle.toolTip = note.title
        detailMeta.stringValue = note.subtitle
        provenanceTag.isHidden = true
        transcriptText.string = ""
        acceptedTranscript = nil
        noteLanguage.selectItem(at: 0)
        noteLanguage.isEnabled = false
        retranscribeButton.isEnabled = false
        updateSpeakersButton()
        languageNotice.stringValue = "Opening transcript…"
        copyButton.isEnabled = false
        endDetailActivity()
        spinner.startAnimation(nil)
        makeFirstResponder(backButton)
    }

    @objc private func goBack() {
        if let call = activeCall {
            activeCall = nil
            if !call.fromList {
                current = nil
                orderOut(nil)
                return
            }
        }
        showList()
        if let c = current, let i = tableRow(of: c.path) {
            table.selectRowIndexes(IndexSet(integer: i), byExtendingSelection: false)
            table.scrollRowToVisible(i)
        }
    }

    @objc private func focusSearch() {
        makeFirstResponder(search)
    }

    /// Escape steps back one level rather than closing outright, so a stray press
    /// while reading does not throw away the list.
    override func cancelOperation(_ sender: Any?) {
        if mode == .event { orderOut(nil) }
        else if mode == .transcript { goBack() }
        else if firstResponder != table && !query.isEmpty {
            search.stringValue = ""
            searchChanged()
            makeFirstResponder(table)
        } else { orderOut(nil) }
    }

    override func keyDown(with event: NSEvent) {
        if event.keyCode == UInt16(kVK_Escape) {
            cancelOperation(nil)
            return
        }
        if mode != .event, event.charactersIgnoringModifiers == "f", event.modifierFlags.contains(.command) {
            focusSearch()
            return
        }
        super.keyDown(with: event)
    }

    // MARK: Files

    /// The header says which list this is, and offers the other one.
    private func updateChrome() {
        switch source {
        case .whatsapp:
            headingLabel.stringValue = "Voice Notes"
            sourceButton.title = "Add files…"
            sourceButton.toolTip = "Choose audio or video to transcribe on this Mac"
            nameColumnLabel.stringValue = "FROM"
            search.placeholderString = "Search by person or group"
        case .files:
            headingLabel.stringValue = showingCalls ? "Call Recordings" : "Files"
            sourceButton.title = "Voice notes"
            sourceButton.toolTip = "Back to WhatsApp voice notes"
            nameColumnLabel.stringValue = showingCalls ? "CALL" : "FILE"
            search.placeholderString = showingCalls ? "Search by name" : "Search by file name"
        }
        // Files and Event are two modes of one window, so the Files list says
        // so where its heading would be. Calls and voice notes keep a heading.
        let switchable = source == .files && !showingCalls
        filesModeSwitch.isHidden = !switchable
        headingLabel.isHidden = switchable
        // The way back out of a transcript names the list it returns to.
        backButton.title = source == .files ? (showingCalls ? " Calls" : " Files") : " Notes"
    }

    @objc private func toggleSource() {
        switch source {
        case .whatsapp: chooseFiles()
        case .files: showWhatsApp()
        }
    }

    private func showWhatsApp() {
        source = .whatsapp
        startNotesOver()
        updateChrome()
        apply(.loading)
        reloadAsync()
    }

    /// Back to the newest notes, with every group folded.
    private func startNotesOver() {
        noteLimit = Self.notePage
        loadingOlder = false
        unfolded = []
    }

    /// Whether WhatsApp may have notes older than the ones listed. They stop
    /// where the limit was reached, counted as `within_limit` counts them.
    private var moreNotes: Bool {
        guard source == .whatsapp, case .loaded(let all) = state else { return false }
        let groups = Dictionary(grouping: all.filter(\.is_group)) { $0.chat_id ?? $0.name }
        let counted = all.filter { !$0.is_group }.count
            + groups.values.reduce(0) { $0 + min($1.count, Self.groupShare) }
        // The limit is ahead of the list while more are being read.
        return loadingOlder || counted >= noteLimit || all.count >= noteLimit * Self.listCeiling
    }

    /// Add the notes before these, leaving the list where it is meanwhile.
    private func loadOlder() {
        guard moreNotes, !loadingOlder else { return }
        noteLimit += Self.notePage
        loadingOlder = true
        updateBatchButton()
        reloadAsync()
    }

    /// Open the panel straight into the picker, which is what the menu item
    /// and its shortcut do: the point of choosing "Transcribe audio files" is
    /// the files, not a stop in a list of voice notes on the way.
    /// Transcribe Files opens on Event rather than on a file picker.
    var opensOnEvent: Bool {
        let job = EventJob.shared
        return eventPreferred || job.isRunning || !job.outcomeSeen
    }

    func presentFiles(activate: Bool = true) {
        activeCall = nil
        source = .files
        if showingCalls && !batchRunning {
            // The calls were a list of their own; files start a new one, so
            // a ticked call is never transcribed along with them by surprise.
            addedFiles = []
            batchSelection = []
            batchTexts = []
        }
        showingCalls = false
        updateChrome()
        // A run in progress, or one whose ending has not been seen, is what
        // the person reopening this window is looking for. So is the mode
        // they left it in.
        if opensOnEvent {
            apply(addedFiles.isEmpty ? emptyState() : .loaded(addedFiles))
            showEvent()
            positionUnderAnchor()
            presentEvent(activate: activate)
            return
        }
        showList()
        apply(addedFiles.isEmpty ? emptyState() : .loaded(addedFiles))
        positionUnderAnchor()
        makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        chooseFiles()
    }

    /// Audio and video, or folders of them, as many at once as the user likes.
    ///
    /// A sheet when the panel is already up, a modal when it is not, because a
    /// sheet needs a window to hang from and this one can be asked for from a
    /// menu with nothing on screen.
    @objc func chooseFiles() {
        let open = NSOpenPanel()
        open.allowsMultipleSelection = true
        open.canChooseDirectories = true
        open.canChooseFiles = true
        open.allowedContentTypes = [.audio, .audiovisualContent]
        open.prompt = "Add"
        open.message = "Choose audio or video files, or folders of them. "
            + "Command-click to choose several. Transcribed on this Mac."
        NSApp.activate(ignoringOtherApps: true)
        let finish: (NSApplication.ModalResponse) -> Void = { [weak self] response in
            guard response == .OK else { return }
            self?.add(paths: open.urls.map(\.path))
        }
        if isVisible {
            open.beginSheetModal(for: self, completionHandler: finish)
        } else {
            finish(open.runModal())
        }
    }

    /// Add files to the list, keeping what is already there.
    func add(paths: [String]) {
        guard !paths.isEmpty else { return }
        showingCalls = false
        loadFiles(paths, keepingExisting: true)
    }

    /// Every saved call, for Call Recordings > Batch Transcribe: the ones with
    /// no transcript yet start ticked, so one click transcribes them all, in
    /// turn, and saves each.
    func presentCalls() {
        activeCall = nil
        source = .files
        if !batchRunning {
            // Ticks start from what is transcribed now, not from a visit before.
            showingCalls = true
            addedFiles = []
            batchSelection = []
            batchTexts = []
        }
        updateChrome()
        showList()
        positionUnderAnchor()
        makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        guard !batchRunning else { return }
        loadFiles([CallStorage.root.path], keepingExisting: false)
    }

    /// Ask the script what these paths are, and put the answer in the table.
    ///
    /// `describe` is what makes a chosen file indistinguishable from a voice
    /// note by the time it reaches the table: the same fields, the same row
    /// view, the same transcript view, the same keyboard path. It also drops
    /// anything that has gone away since it was picked, which is why a reload
    /// runs through here rather than trusting the list it already has.
    private func loadFiles(_ paths: [String], keepingExisting: Bool) {
        source = .files
        updateChrome()
        apply(.loading)
        loadGeneration += 1
        let generation = loadGeneration
        let existing = keepingExisting ? addedFiles : []
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let result = Result<[Note], Error> {
                let data = try Runner.run(["describe", "--json", "--"] + paths)
                return try JSONDecoder().decode([Note].self, from: data).compactMap { (note: Note) -> Note? in
                    guard note.isCall else { return note }
                    // Named as Call Recordings names it, which is also what
                    // its transcript is called.
                    guard let call = CallStorage.summary(for: URL(fileURLWithPath: note.path)) else {
                        return nil
                    }
                    var named = note
                    named.name = call.transcriptLabel
                    named.complete = call.complete
                    return named
                }
            }
            DispatchQueue.main.async {
                guard let self, generation == self.loadGeneration else { return }
                guard case .success(let described) = result else {
                    if case .failure(let error) = result {
                        self.apply(.failed("The selected files could not be opened. "
                            + error.localizedDescription))
                    }
                    return
                }
                // Newest first, and adding the same file twice moves it to the
                // top rather than listing it a second time.
                let added = Set(described.map(\.path))
                // Everything already in the list, including on a reload, so a
                // reload after opening one file keeps the user's ticks.
                let known = Set(self.addedFiles.map(\.path))
                self.addedFiles = described
                    + existing.filter { !added.contains($0.path) }
                // A newly added file starts ticked unless it is already
                // transcribed; a file that was already listed keeps its tick.
                for note in described where !known.contains(note.path) {
                    if note.transcribed == true {
                        self.batchSelection.remove(note.path)
                    } else {
                        self.batchSelection.insert(note.path)
                    }
                }
                let listed = Set(self.addedFiles.map(\.path))
                self.batchSelection = self.batchSelection.filter { listed.contains($0) }
                if !self.batchRunning && listed != known { self.batchTexts = [] }
                self.apply(self.addedFiles.isEmpty ? self.emptyState()
                                                   : .loaded(self.addedFiles))
            }
        }
    }

    // MARK: Data

    /// Reload off the main thread. The generation token means a slow earlier
    /// load cannot overwrite the results of a later one.
    private func reloadAsync() {
        if source == .files {
            // Re-read rather than redisplay: a file listed here may have been
            // moved or deleted since it was added, and a row that cannot be
            // transcribed should not still be offered.
            let paths = addedFiles.map(\.path)
            guard !paths.isEmpty else { return apply(emptyState()) }
            loadFiles(paths, keepingExisting: false)
            return
        }
        loadGeneration += 1
        let generation = loadGeneration
        let limit = noteLimit
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let next: ListState
            do {
                let data = try Runner.run(["list", "-n", "\(limit)",
                                           "--group-share", "\(Self.groupShare)", "--json"])
                do {
                    let loaded = try JSONDecoder().decode([Note].self, from: data)
                    next = loaded.isEmpty ? self.emptyState() : .loaded(loaded)
                } catch {
                    // Say so rather than showing an empty list, which reads as
                    // "you have no voice notes" when the truth is a broken read.
                    next = .failed("The note list could not be read.")
                }
            } catch {
                next = .failed(error.localizedDescription)
            }
            DispatchQueue.main.async {
                guard generation == self.loadGeneration else { return }
                let older = self.loadingOlder
                self.loadingOlder = false
                if older, case .failed(let message) = next {
                    // The notes already listed are still good, so keep them.
                    self.noteLimit -= Self.notePage
                    self.updateHint()
                    self.hintLabel.stringValue = "Older notes could not be loaded: \(message)"
                    return
                }
                self.apply(next, keepingPlace: older)
            }
        }
    }

    /// An empty list is usually one of two ordinary things, so say which, and say
    /// what to do about it.
    private func emptyState() -> ListState {
        if source == .files && showingCalls {
            return .empty(
                title: "No call recordings",
                detail: "Calls appear here once you record one with Record a Call "
                      + "or Record Microphone Only.",
                symbol: "folder")
        }
        if source == .files {
            return .empty(
                title: "No files added",
                detail: "Choose audio or video, or drop it on this window, and "
                      + "it is transcribed here on this Mac.",
                symbol: "waveform.badge.plus")
        }
        let whatsappInstalled = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "net.whatsapp.WhatsApp") != nil
        if !whatsappInstalled && !FileManager.default.fileExists(atPath: Config.mediaDir) {
            return .empty(title: "WhatsApp is not installed",
                          detail: "Install and open WhatsApp to see voice notes, or choose Transcribe Files from the menu.",
                          symbol: "waveform")
        }
        return FileManager.default.isReadableFile(atPath: Config.mediaDir)
            ? .empty(title: "No voice notes yet",
                     detail: "Voice notes you receive in WhatsApp will appear here.",
                     symbol: "waveform")
            : .empty(title: "WhatsApp's folder is unreadable",
                     detail: "Give SpeeGuru Full Disk Access in System Settings, Privacy & Security.",
                     symbol: "lock")
    }

    /// One state on screen at a time, and the table only exists when there are
    /// rows to put in it.
    private func apply(_ next: ListState, keepingPlace: Bool = false) {
        state = next
        switch next {
        case .loading:
            placeholder.show(symbol: "clock", title: "Loading…",
                             detail: source == .whatsapp ? "Reading recent voice notes."
                                 : showingCalls ? "Checking which calls already have a transcript."
                                 : "Reading the files.",
                             spinning: true)
            countLabel.stringValue = ""
        case .loaded:
            placeholder.isHidden = true
        case .empty(let title, let detail, let symbol):
            placeholder.show(symbol: symbol, title: title, detail: detail, spinning: false)
            countLabel.stringValue = ""
        case .failed(let message):
            placeholder.show(symbol: "exclamationmark.triangle", title: "Could not load",
                             detail: message, spinning: false)
            countLabel.stringValue = ""
        }
        refilter(keepingPlace: keepingPlace)
    }

    @objc private func searchChanged() {
        query = search.stringValue.trimmingCharacters(in: .whitespaces)
        refilter()
    }

    private func refilter(keepingPlace: Bool = false) {
        guard case .loaded(let all) = state else {
            show([])
            scroll.isHidden = true
            showColumnHeaders(false)
            // Nothing loaded means nothing to search. Offering the field anyway
            // invites the user to type into a box that cannot answer.
            search.isHidden = true
            updateHint()
            table.reloadData()
            return
        }
        search.isHidden = false
        let place = keepingPlace ? currentPlace() : nil
        let matches = query.isEmpty
            ? all
            : all.filter { $0.title.localizedCaseInsensitiveContains(query) }
        show(matches)

        if rows.isEmpty {
            scroll.isHidden = true
            placeholder.show(symbol: "magnifyingglass", title: "No matches",
                             detail: source == .files
                                ? "No added file whose name contains “\(query)”."
                                : "No voice note from a name containing “\(query)”.",
                             spinning: false)
        } else {
            scroll.isHidden = false
            placeholder.isHidden = true
        }
        showColumnHeaders(!rows.isEmpty)
        updateHint()
        countLabel.stringValue = query.isEmpty
            ? (source == .files
                ? "\(rows.count) \(showingCalls ? "call" : "file")\(rows.count == 1 ? "" : "s")"
                : "\(all.count) recent")
            : "\(matches.count) of \(all.count)"
        table.reloadData()
        if let place { restore(place) } else { selectFirstNote() }
    }

    /// Where the reader is: the selected note, and the first note in view with
    /// how far below the top edge it is.
    private typealias Place = (selected: String?, top: String?, offset: CGFloat)

    private func currentPlace() -> Place {
        let visible = table.visibleRect
        let range = table.rows(in: visible)
        let top = (range.location..<NSMaxRange(range)).first { note(at: $0) != nil }
        return (note(at: table.selectedRow)?.path, top.flatMap { note(at: $0)?.path },
                top.map { table.rect(ofRow: $0).minY - visible.minY } ?? 0)
    }

    /// Notes may have come in above and below, so the list is put back by what
    /// was in view and not by how far it was scrolled.
    private func restore(_ place: Place) {
        if let row = place.selected.flatMap({ tableRow(of: $0) }) {
            table.selectRowIndexes(IndexSet(integer: row), byExtendingSelection: false)
        } else {
            selectFirstNote()
        }
        if let row = place.top.flatMap({ tableRow(of: $0) }) {
            table.layoutSubtreeIfNeeded()
            table.scroll(NSPoint(x: 0, y: table.rect(ofRow: row).minY - place.offset))
        }
    }

    /// Show the notes a group's heading has folded away, or fold them again.
    private func toggleGroup(_ id: String) {
        if unfolded.remove(id) == nil { unfolded.insert(id) }
        refilter(keepingPlace: true)
        if let heading = tableRows.firstIndex(where: {
            if case .group(id, _, _, _) = $0 { return true } else { return false }
        }) { table.scrollRowToVisible(heading) }
        makeFirstResponder(table)
    }

    /// Set the notes on show. A group's notes go together under its heading,
    /// where its newest one would have been; a private chat's stay single rows.
    /// Both keep the order they came in, newest first. A busy group shows its
    /// newest few until it is unfolded, except in a search, which shows all it
    /// found.
    private func show(_ notes: [Note]) {
        rows = []
        tableRows = []
        let groups = Dictionary(grouping: notes.filter(\.is_group)) { $0.chat_id ?? $0.name }
        var shown: Set<String> = []
        for note in notes {
            let id = note.chat_id ?? note.name
            let group = note.is_group ? groups[id] : nil
            var listed = group ?? [note]
            if let group {
                guard shown.insert(id).inserted else { continue }
                if query.isEmpty && !unfolded.contains(id) { listed = Array(group.prefix(Self.groupShare)) }
                tableRows.append(.group(id: id, name: note.name, count: group.count,
                                        hidden: group.count - listed.count))
            }
            for member in listed {
                tableRows.append(.note(rows.count))
                rows.append(member)
            }
        }
    }

    /// The note a table row shows, or nil for a heading.
    private func note(at row: Int) -> Note? {
        guard tableRows.indices.contains(row), case .note(let index) = tableRows[row] else { return nil }
        return rows[index]
    }

    private func tableRow(of path: String) -> Int? {
        tableRows.indices.first { note(at: $0)?.path == path }
    }

    private func selectFirstNote() {
        guard let first = tableRows.indices.first(where: { note(at: $0) != nil }) else { return }
        table.selectRowIndexes(IndexSet(integer: first), byExtendingSelection: false)
        // The first note's heading is above it, and is part of reading it.
        table.scrollRowToVisible(0)
    }

    @objc private func confirmSelection() {
        guard let note = note(at: table.selectedRow) else { return }
        transcribe(note)
    }

    /// A double click acts on what was clicked. On a heading that is nothing,
    /// rather than whichever note happened to be selected.
    @objc private func confirmClicked() {
        guard note(at: table.clickedRow) != nil else { return }
        confirmSelection()
    }

    @objc private func noteLanguageChanged() {
        languageNotice.stringValue = "Click Transcribe Again to apply this language."
    }

    @objc private func retranscribeNote() {
        guard let note = current, retranscribeButton.isEnabled else { return }
        let code = noteLanguage.selectedItem?.representedObject as? String ?? "auto"
        if let call = activeCall {
            transcribeCall(call, note: note, refresh: true, language: code)
            return
        }
        transcribe(note, refresh: true, language: code)
    }

    private func transcribe(_ note: Note, refresh: Bool = false, language: String? = nil) {
        if note.isCall && !refresh {
            openCall(note)
            return
        }
        if !refresh {
            activeCall = nil
            showDetail(note)
        }
        noteLanguage.isEnabled = false
        retranscribeButton.isEnabled = false
        updateSpeakersButton()
        spinner.startAnimation(nil)
        languageNotice.stringValue = refresh ? "Transcribing again…" : "Opening transcript…"
        requestGeneration += 1
        let generation = requestGeneration
        let source = self.source
        DispatchQueue.global(qos: .userInitiated).async {
            let result = Result<TranscriptResult, Error> {
                var arguments = ["transcribe", note.path, "--json", "--label=" + note.title,
                                 "--source", source == .files ? "file" : "note"]
                if refresh { arguments.append("--retranscribe") }
                if let language { arguments += ["--language", language] }
                return try Runner.transcribe(arguments) { progress in
                    self.showProgress(progress, of: note.path, run: generation)
                }
            }
            DispatchQueue.main.async {
                guard generation == self.requestGeneration,
                      self.current?.path == note.path,
                      self.mode == .transcript else { return }
                self.endDetailActivity()
                self.noteLanguage.isEnabled = true
                self.retranscribeButton.isEnabled = true
                self.updateSpeakersButton()
                switch result {
                case .success(let r):
                    self.acceptedTranscript = r
                    self.setTranscript(r.text.isEmpty ? "No speech was detected in this note." : r.text,
                                       color: r.text.isEmpty ? .secondaryLabelColor : .labelColor)
                    let timing = r.cached == true ? "Saved transcript" : "\(String(format: "%.1f", r.seconds))s"
                    self.detailMeta.stringValue = "\(note.subtitle)  ·  \(timing)"
                    self.provenanceTag.stringValue = r.provenance + r.savedNote
                    self.provenanceTag.toolTip = r.save_error.map {
                        "This transcript could not be kept: \($0)"
                    } ?? r.saved
                    self.provenanceTag.isHidden = false
                    let override = r.language_override ?? "auto"
                    self.noteLanguage.selectItem(at: self.noteLanguage.itemArray.firstIndex {
                        ($0.representedObject as? String) == override
                    } ?? 0)
                    self.languageNotice.stringValue = r.language_warning ??
                        "Wrong language? Choose it above and transcribe again."
                    self.languageNotice.toolTip = self.languageNotice.stringValue
                    self.copyButton.isEnabled = !r.text.isEmpty
                    // Opening an existing copy is a read action. Explicit Copy
                    // remains available without replacing the user's clipboard.
                    if !r.text.isEmpty && r.cached != true { self.setPasteboard(r.text) }
                case .failure(let e):
                    if self.acceptedTranscript != nil {
                        self.languageNotice.stringValue = "Retry failed. Previous transcript kept. " + e.localizedDescription
                    } else {
                        self.setTranscript(e.localizedDescription, color: .systemRed)
                        self.languageNotice.stringValue = "Choose the language above, then try again."
                    }
                    self.languageNotice.toolTip = self.languageNotice.stringValue
                }
            }
        }
    }

    /// Open both tracks of one recorder-owned call as one chronological,
    /// labelled conversation. The microphone is always Me; the system track is
    /// always Other, so speaker attribution comes from capture rather than a
    /// voice-clustering guess.
    func presentCall(_ recording: StoredCallRecording,
                     language: String,
                     engine: DictationEngine,
                     result: TranscriptResult? = nil) {
        source = .files
        updateChrome()
        let note = Note(path: recording.folder.path,
                        name: "Call conversation",
                        is_group: false,
                        mtime: recording.created.timeIntervalSince1970,
                        duration: recording.duration)
        let call = ActiveCall(recording: recording, language: language, engine: engine)
        activeCall = call
        showDetail(note)
        backButton.title = " Close"
        positionUnderAnchor()
        makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        // Transcribed already, when the call was stopped: show it, rather than
        // running it again when transcripts are not being kept.
        if let result {
            requestGeneration += 1
            endDetailActivity()
            noteLanguage.isEnabled = true
            retranscribeButton.isEnabled = true
            updateSpeakersButton()
            showCallResult(result, note: note)
            return
        }
        transcribeCall(call, note: note)
    }

    /// A saved call in the list opens as the conversation it is, Me and
    /// Other, transcribed locally as Batch Transcribe does; Back returns to
    /// the list.
    private func openCall(_ note: Note) {
        guard let recording = CallStorage.summary(for: URL(fileURLWithPath: note.path)) else { return }
        showDetail(note)
        backButton.title = showingCalls ? " Calls" : " Files"
        let call = ActiveCall(recording: recording, language: "auto", engine: .automatic, fromList: true)
        activeCall = call
        transcribeCall(call, note: note)
    }

    private func transcribeCall(_ call: ActiveCall,
                                note: Note,
                                refresh: Bool = false,
                                language: String? = nil) {
        noteLanguage.isEnabled = false
        retranscribeButton.isEnabled = false
        updateSpeakersButton()
        spinner.startAnimation(nil)
        let minutes = max(1, Int((call.recording.duration / 60).rounded()))
        languageNotice.stringValue = refresh
            ? "Transcribing both sides of the \(minutes)-minute call again…"
            : "Opening the \(minutes)-minute call…"
        requestGeneration += 1
        let generation = requestGeneration
        transcribingCallFolder = call.recording.folder
        DispatchQueue.global(qos: .userInitiated).async {
            let result = Result<TranscriptResult, Error> {
                var arguments = ["call", call.recording.folder.path, "--json",
                                 "--label=" + call.recording.transcriptLabel,
                                 "--language", language ?? call.language]
                if refresh { arguments.append("--retranscribe") }
                if !call.recording.complete { arguments.append("--allow-incomplete") }
                switch call.engine {
                case .cloud:
                    arguments += ["--engine", "cloud"]
                case .automatic, .apple:
                    arguments += ["--engine", "parakeet", "--fallback-apple"]
                }
                return try Runner.transcribe(arguments) { progress in
                    self.showProgress(progress, of: call.recording.folder.path, run: generation)
                }
            }
            DispatchQueue.main.async {
                if generation == self.requestGeneration { self.transcribingCallFolder = nil }
                guard generation == self.requestGeneration,
                      self.activeCall?.recording.folder == call.recording.folder,
                      self.current?.path == note.path,
                      self.mode == .transcript else {
                    // The window was closed or moved to another call while this
                    // one was being written. Say it is ready rather than drop it.
                    if case .success(let r) = result,
                       self.activeCall?.recording.folder != call.recording.folder {
                        self.onCallReadyInBackground?(call.recording, r)
                    }
                    return
                }
                self.endDetailActivity()
                self.noteLanguage.isEnabled = true
                self.retranscribeButton.isEnabled = true
                self.updateSpeakersButton()
                switch result {
                case .success(let r):
                    self.showCallResult(r, note: note)
                case .failure(let error):
                    if self.acceptedTranscript != nil {
                        self.languageNotice.stringValue =
                            "Retry failed. Previous transcript kept. " + error.localizedDescription
                    } else {
                        self.setTranscript(error.localizedDescription, color: .systemRed)
                        self.languageNotice.stringValue =
                            "Choose a language above, then try again."
                    }
                    self.languageNotice.toolTip = self.languageNotice.stringValue
                }
            }
        }
    }

    private func showCallResult(_ r: TranscriptResult, note: Note) {
        acceptedTranscript = r
        setTranscript(r.text.isEmpty
            ? "No speech was detected in either side of this call."
            : r.displayText,
            color: r.text.isEmpty ? .secondaryLabelColor : .labelColor)
        let timing = r.cached == true
            ? "Saved transcript"
            : "\(String(format: "%.1f", r.seconds))s"
        detailMeta.stringValue = "\(note.subtitle)  ·  \(timing)"
        provenanceTag.stringValue = r.provenance + r.savedNote
        provenanceTag.toolTip = r.save_error.map {
            "This transcript could not be kept: \($0)"
        } ?? r.saved
        provenanceTag.isHidden = false
        let override = r.language_override ?? "auto"
        noteLanguage.selectItem(at: noteLanguage.itemArray.firstIndex {
            ($0.representedObject as? String) == override
        } ?? 0)
        languageNotice.stringValue = r.language_warning
            ?? r.splitVoices.map(speakerNotice)
            ?? "Microphone: Me · Mac audio: Other. Choose a language to transcribe again."
        languageNotice.toolTip = languageNotice.stringValue
        copyButton.isEnabled = !r.text.isEmpty
        updateSpeakersButton()
    }

    /// Who is who in a call split by voice, in one short line.
    private func speakerNotice(_ voices: [TranscriptResult.Speaker]) -> String {
        let who = voices.map(\.label).joined(separator: " · ")
        if voices.allSatisfy({ $0.isMe || !$0.hasDefaultLabel }) {
            return "\(who). Change a name with Speakers…"
        }
        return "\(who). Name them with Speakers…, or rename the call \"Robin & Alma\"."
    }

    /// Speakers… shows only on a call with somebody besides Me to name, and
    /// only while nothing is being written for it.
    private func updateSpeakersButton() {
        let voices = activeCall == nil ? nil : acceptedTranscript?.splitVoices
        speakersButton.isHidden = voices == nil
        speakersButton.isEnabled = voices != nil && retranscribeButton.isEnabled
    }

    /// Name the voices of the call on screen. Nothing is transcribed again:
    /// the backend stores the names with the call and rewrites its saved
    /// transcript, so the names are there the next time it opens.
    @objc private func nameSpeakers() {
        guard mode == .transcript, attachedSheet == nil,
              let call = activeCall, let note = current,
              speakersButton.isEnabled, !speakersButton.isHidden,
              let voices = acceptedTranscript?.splitVoices else { return }
        let alert = NSAlert()
        alert.messageText = "Speakers in this call"
        alert.informativeText = "Type a name for a voice. Leave it empty to go back to the default: "
            + "the name the call's name gives it, or Me or Other."

        var entries: [(voice: TranscriptResult.Speaker, field: NSTextField, original: String)] = []
        let rows: [NSView] = voices.map { voice -> NSView in
            let (row, field, original) = speakerRow(voice)
            entries.append((voice, field, original))
            return row
        }
        let list = NSStackView(views: rows)
        list.orientation = .vertical
        list.alignment = .leading
        list.spacing = 14
        list.translatesAutoresizingMaskIntoConstraints = false
        list.widthAnchor.constraint(equalToConstant: Self.speakerRowWidth).isActive = true
        let height = ceil(list.fittingSize.height)
        list.translatesAutoresizingMaskIntoConstraints = true
        list.frame = NSRect(x: 0, y: 0, width: Self.speakerRowWidth, height: height)

        // Four or five voices fit as they are. More scroll, so the sheet never
        // grows taller than the window it hangs from.
        let document = FlippedDocumentView(frame: list.frame)
        document.addSubview(list)
        let visibleHeight = min(height, 300)
        if height > visibleHeight {
            let scroll = NSScrollView(frame: NSRect(x: 0, y: 0, width: Self.speakerRowWidth + 16,
                                                    height: visibleHeight))
            scroll.hasVerticalScroller = true
            scroll.drawsBackground = false
            scroll.borderType = .noBorder
            scroll.documentView = document
            alert.accessoryView = scroll
        } else {
            alert.accessoryView = document
        }
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
        alert.window.initialFirstResponder =
            entries.first(where: { !$0.voice.isMe })?.field ?? entries.first?.field

        alert.beginSheetModal(for: self) { [weak self] response in
            guard let self, response == .alertFirstButtonReturn else { return }
            let renames = entries.compactMap { entry -> String? in
                let name = entry.field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
                return name == entry.original ? nil : "\(entry.voice.id)=\(name)"
            }
            // Unchanged, or the window moved on to another call meanwhile.
            guard !renames.isEmpty,
                  self.mode == .transcript,
                  self.activeCall?.recording.folder == call.recording.folder,
                  self.current?.path == note.path else { return }
            self.saveSpeakerNames(renames, call: call, note: note)
        }
    }

    private static let speakerRowWidth: CGFloat = 280

    /// One voice in the Speakers sheet: what it is called now, where it was
    /// heard and for how long, the first thing it said, and a field to name it.
    /// Returns the field and the name it started with, so Save sends only the
    /// voices that changed.
    private func speakerRow(_ voice: TranscriptResult.Speaker) -> (NSView, NSTextField, String) {
        let width = Self.speakerRowWidth
        let title = NSTextField(labelWithString: voice.label)
        title.font = .systemFont(ofSize: 12, weight: .semibold)
        title.lineBreakMode = .byTruncatingTail

        let heard = (voice.isMe ? "You, on " : "Heard on ") + voice.whereHeard
        let detail = NSTextField(labelWithString: heard + (voice.spokenText.map { "  ·  \($0)" } ?? ""))
        detail.font = .systemFont(ofSize: 11)
        detail.textColor = .secondaryLabelColor
        detail.lineBreakMode = .byTruncatingTail

        for label in [title, detail] {
            label.widthAnchor.constraint(lessThanOrEqualToConstant: width).isActive = true
        }

        var views: [NSView] = [title, detail]
        let sampleText = voice.sample?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !sampleText.isEmpty {
            let sample = NSTextField(wrappingLabelWithString: "\u{201C}\(sampleText)\u{201D}")
            sample.font = .systemFont(ofSize: 11)
            sample.textColor = .secondaryLabelColor
            sample.maximumNumberOfLines = 3
            sample.lineBreakMode = .byTruncatingTail
            sample.preferredMaxLayoutWidth = width
            sample.toolTip = sampleText
            sample.setAccessibilityLabel("\(voice.label) said: \(sampleText)")
            sample.widthAnchor.constraint(lessThanOrEqualToConstant: width).isActive = true
            views.append(sample)
        }

        let original = voice.hasDefaultLabel ? "" : voice.label
        let field = NSTextField(string: original)
        // Cleared, a voice goes back to what the call's name gives it ("Robin &
        // Alma"), else to Me or Other N. Which one is the backend's to say.
        field.placeholderString = voice.hasDefaultLabel ? voice.label : "Empty for the default name"
        field.font = .systemFont(ofSize: 12)
        field.toolTip = "Leave it empty to go back to the default: the name the call's name gives "
            + "this voice, or \(voice.isMe ? "Me" : "Other")."
        field.setAccessibilityLabel(voice.isMe ? "Your name" : "Name for \(voice.label)")
        field.widthAnchor.constraint(equalToConstant: width).isActive = true
        views.append(field)

        let row = NSStackView(views: views)
        row.orientation = .vertical
        row.alignment = .leading
        row.spacing = 3
        row.setCustomSpacing(6, after: views[views.count - 2])
        row.setAccessibilityElement(true)
        row.setAccessibilityRole(.group)
        row.setAccessibilityLabel("\(voice.label), \(detail.stringValue)")
        return (row, field, original)
    }

    /// The call on screen was renamed from the menu. Later transcripts take the
    /// new name as their title, and a split transcript takes the names a call
    /// named "Robin & Alma" gives its voices, which a saved copy would not.
    /// Returns false when that call is not what the window shows.
    func callRenamed(_ folder: URL) -> Bool {
        guard mode == .transcript, let call = activeCall, let note = current,
              call.recording.folder.standardizedFileURL.path == folder.standardizedFileURL.path
        else { return false }
        if let renamed = CallStorage.summary(for: call.recording.folder) {
            activeCall = ActiveCall(recording: renamed, language: call.language,
                                    engine: call.engine, fromList: call.fromList)
        }
        guard let updated = activeCall, retranscribeButton.isEnabled,
              acceptedTranscript?.speakers?.isEmpty == false else { return true }
        saveSpeakerNames([], call: updated, note: note, quietly: true)
        return true
    }

    /// Store the names and show the transcript rewritten with them, off the
    /// main thread as transcribing is. A failure leaves the transcript as it was.
    /// With no names it re-applies the call's name to the saved transcript;
    /// `quietly` then keeps the transcript and notice as they are while it runs,
    /// and a failure shows only in the notice's tooltip.
    private func saveSpeakerNames(_ renames: [String], call: ActiveCall, note: Note,
                                  quietly: Bool = false) {
        noteLanguage.isEnabled = false
        retranscribeButton.isEnabled = false
        updateSpeakersButton()
        if !quietly {
            spinner.startAnimation(nil)
            languageNotice.stringValue = "Saving the names…"
            languageNotice.toolTip = nil
        }
        requestGeneration += 1
        let generation = requestGeneration
        // The transcript files are being rewritten: no rename or Trash meanwhile.
        transcribingCallFolder = call.recording.folder
        DispatchQueue.global(qos: .userInitiated).async {
            let result = Result<TranscriptResult, Error> {
                var arguments = ["call-speakers", call.recording.folder.path, "--json"]
                for rename in renames { arguments += ["--rename", rename] }
                if !call.recording.complete { arguments.append("--allow-incomplete") }
                return try JSONDecoder().decode(TranscriptResult.self,
                                                from: Runner.run(arguments))
            }
            DispatchQueue.main.async {
                if generation == self.requestGeneration { self.transcribingCallFolder = nil }
                // Moved on to another call, or closed: the names are stored with
                // the call either way, and show the next time it opens.
                guard generation == self.requestGeneration,
                      self.activeCall?.recording.folder == call.recording.folder,
                      self.current?.path == note.path,
                      self.mode == .transcript else { return }
                self.endDetailActivity()
                self.noteLanguage.isEnabled = true
                self.retranscribeButton.isEnabled = true
                self.updateSpeakersButton()
                switch result {
                case .success(let r):
                    self.showCallResult(r, note: note)
                case .failure(let error) where quietly:
                    self.languageNotice.toolTip = "The speakers did not take the call's new name. "
                        + error.localizedDescription
                case .failure(let error):
                    let reason = error.localizedDescription
                        .split(whereSeparator: \.isNewline).last.map(String.init)
                        ?? "Saving the names failed."
                    self.languageNotice.stringValue =
                        "Names not saved. Transcript kept. " + String(reason.prefix(140))
                    self.languageNotice.toolTip = error.localizedDescription
                }
            }
        }
    }

    /// The script separates thoughts with a blank line; loosen the leading a
    /// little so a long note reads as prose rather than a block.
    private func setTranscript(_ s: String, color: NSColor) {
        let style = NSMutableParagraphStyle()
        style.lineSpacing = 3
        style.paragraphSpacing = 7
        transcriptText.textStorage?.setAttributedString(
            NSAttributedString(string: s, attributes: [
                .font: NSFont.systemFont(ofSize: 13),
                .foregroundColor: color,
                .paragraphStyle: style,
            ]))
    }

    /// Put a transcript on the clipboard, marked so it is not retained or synced
    /// more widely than it has to be.
    ///
    /// The general pasteboard is shared: clipboard managers keep history of it,
    /// and Universal Clipboard mirrors it to the user's other Apple devices. For
    /// private call audio that is a real egress path, so the item is flagged
    /// concealed (the convention password managers use, which history tools
    /// honour) and excluded from automatic Handoff sync where the OS allows it.
    /// Handoff exclusion is best-effort: if transcripts must never leave the
    /// machine at all, turn off auto-copy below and Universal Clipboard in
    /// System Settings.
    private func setPasteboard(_ s: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(s, forType: .string)
        // Honoured by clipboard-history tools; keeps transcripts out of them.
        pb.setData(Data(), forType: NSPasteboard.PasteboardType("org.nspasteboard.ConcealedType"))
        pb.setData(Data(), forType: NSPasteboard.PasteboardType("org.nspasteboard.TransientType"))
    }

    @objc private func copyTranscript() {
        guard copyButton.isEnabled else { return }
        setPasteboard(transcriptText.string)
        provenanceTag.stringValue = "Copied to clipboard"
        provenanceTag.isHidden = false
    }

    // MARK: Table data source

    func numberOfRows(in tableView: NSTableView) -> Int { tableRows.count }

    func tableView(_ tableView: NSTableView, heightOfRow row: Int) -> CGFloat {
        note(at: row) == nil ? 30 : tableView.rowHeight
    }

    /// A heading is not something to transcribe, so the arrow keys pass over it.
    func tableView(_ tableView: NSTableView, shouldSelectRow row: Int) -> Bool {
        note(at: row) != nil
    }

    func tableView(_ tableView: NSTableView, rowViewForRow row: Int) -> NSTableRowView? {
        let view = VibrantRowView()
        view.startsSection = startsSection(row)
        return view
    }

    /// A group is a section: a line above its heading, and one below its last
    /// note. Private chats in a row have none between them.
    private func startsSection(_ row: Int) -> Bool {
        guard row > 0 else { return false }
        guard let note = note(at: row) else { return true }
        return !note.is_group && self.note(at: row - 1)?.is_group == true
    }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        guard tableRows.indices.contains(row) else { return nil }
        if case .group(let id, let name, let count, let hidden) = tableRows[row] {
            // A search shows everything it found, so there is nothing to fold.
            let folds = query.isEmpty && count > Self.groupShare
            return GroupHeadingView(name: name, count: count, hidden: hidden,
                                    onToggle: folds ? { [weak self] in self?.toggleGroup(id) } : nil)
        }
        guard let note = note(at: row) else { return nil }
        guard source == .files else { return NoteRowView(note: note) }
        return NoteRowView(note: note, checked: batchSelection.contains(note.path)) { [weak self] on in
            guard let self else { return }
            if on { self.batchSelection.insert(note.path) } else { self.batchSelection.remove(note.path) }
            self.updateBatchButton()
        }
    }

    #if SPEEGURU_TESTMODE

    /// Open the panel on the file source without raising a picker.
    func presentForTest() {
        source = .files
        updateChrome()
        showList()
        positionUnderAnchor()
        makeKeyAndOrderFront(nil)
    }

    /// Transcribe one row by position, as Return on it would.
    func pickForTest(_ index: Int) -> String {
        guard index >= 0, index < rows.count else { return "no-such-row" }
        guard let row = tableRow(of: rows[index].path) else { return "no-such-row" }
        table.selectRowIndexes(IndexSet(integer: row), byExtendingSelection: false)
        confirmSelection()
        return rows[index].name
    }

    /// The transcript view as one line: what it says it is, where it came from,
    /// and how much of it there is.
    func transcriptSummaryForTest() -> String {
        "\(detailTitle.stringValue);\(provenanceTag.stringValue);"
        + "\(transcriptText.string.count) chars"
    }

    /// What the table is showing, as one line a script can assert on.
    func rowSummaryForTest() -> String {
        let names = rows.map(\.name).joined(separator: "|")
        return "\(headingLabel.stringValue);\(countLabel.stringValue);"
             + "\(nameColumnLabel.stringValue);\(sourceButton.title);\(names)"
    }

    /// Put the list into one named state so each of them can be reviewed without
    /// having to arrange the real conditions for it.
    func forceState(_ name: String) {
        switch name {
        case "loading":
            apply(.loading)
        case "empty":
            apply(.empty(title: "No voice notes yet",
                         detail: "Voice notes you receive in WhatsApp will appear here.",
                         symbol: "waveform"))
        case "unreadable":
            apply(.empty(title: "WhatsApp's folder is unreadable",
                         detail: "Give SpeeGuru Full Disk Access in System Settings, Privacy & Security.",
                         symbol: "lock"))
        case "failed":
            apply(.failed("The transcription helper could not be started."))
        case "sample":
            apply(.loaded([
                Note(path: "/a", name: "Ana Popescu", is_group: false,
                     mtime: Date().timeIntervalSince1970 - 240, duration: 41),
                Note(path: "/b", name: "Summer camp volunteers, parents and drivers 2026, second week",
                     is_group: true, mtime: Date().timeIntervalSince1970 - 7200, duration: 123,
                     chat_id: "b", sender: "Ioana Marin"),
                Note(path: "/c", name: "Mihai", is_group: false,
                     mtime: Date().timeIntervalSince1970 - 90000, duration: 12),
                Note(path: "/d", name: "Work standup", is_group: true,
                     mtime: Date().timeIntervalSince1970 - 100000, duration: 305,
                     chat_id: "d", sender: "You"),
                Note(path: "/e", name: "Summer camp volunteers, parents and drivers 2026, second week",
                     is_group: true, mtime: Date().timeIntervalSince1970 - 200000, duration: 38,
                     chat_id: "b", sender: "Radu Stan"),
                Note(path: "/f", name: "Summer camp volunteers, parents and drivers 2026, second week",
                     is_group: true, mtime: Date().timeIntervalSince1970 - 300000, duration: 64,
                     chat_id: "b"),
            ]))
        case "batch":
            loadGeneration += 1     // a list still being read must not replace this one
            showList()
            source = .files
            showingCalls = true
            updateChrome()
            addedFiles = ["Supplier call", "Call 2 Jan 2026 at 15:16", "Planning", "Interview", "Weekly review"]
                .enumerated().map { index, name in
                    Note(path: "/call-\(index)", name: name, is_group: false,
                         mtime: Date().timeIntervalSince1970 - Double(index + 1) * 90_000,
                         duration: 1_500 + Double(index) * 620, transcribed: index == 0,
                         kind: "call", complete: true)
                }
            batchSelection = Set(addedFiles.dropFirst().map(\.path))
            batchRunning = true
            apply(.loaded(addedFiles))
            showBatchItem(1, of: 5, name: addedFiles[1].name)
            batchProgress.show(.sample(measured: true))
            if !isVisible {
                positionUnderAnchor()
                makeKeyAndOrderFront(nil)
            }
        case "batchdone":
            batchRunning = false
            batchSelection = []
            endBatchProgress()
            updateHint()
        default:
            break
        }
    }

    /// Put the transcript view into one named state, with an invented call.
    func forceDetailState(_ name: String) -> Bool {
        guard ["opening", "measured", "unmeasured", "again", "ready"].contains(name) else { return false }
        let note = Note(path: "/sample-call", name: "Supplier call", is_group: false,
                        mtime: Date().timeIntervalSince1970 - 600, duration: 4_800)
        source = .files
        showingCalls = true
        updateChrome()
        activeCall = nil
        requestGeneration += 1
        showDetail(note)
        languageNotice.stringValue = "Opening the 80-minute call…"
        if !isVisible {
            positionUnderAnchor()
            makeKeyAndOrderFront(nil)
        }
        if name == "again" || name == "ready" {
            setTranscript("[00:01] Other\nThanks for making the time. Shall we start with the delivery dates?\n\n"
                          + "[00:06] Me\nYes. The first batch leaves on Tuesday, and the second one a week later.",
                          color: .labelColor)
        }
        switch name {
        case "measured":
            showProgress(.sample(measured: true), of: note.path, run: requestGeneration)
        case "unmeasured":
            showProgress(.sample(measured: false), of: note.path, run: requestGeneration)
        case "again":
            languageNotice.stringValue = "Transcribing both sides of the 80-minute call again…"
            showProgress(.sample(measured: true), of: note.path, run: requestGeneration)
        case "ready":
            showProgress(.sample(measured: true), of: note.path, run: requestGeneration)
            endDetailActivity()
            noteLanguage.isEnabled = true
            retranscribeButton.isEnabled = true
            copyButton.isEnabled = true
            languageNotice.stringValue =
                "Microphone: Me · Mac audio: Other. Choose a language to transcribe again."
        default:
            break
        }
        return true
    }

    /// Render the panel to a PNG. Same reasoning as the indicator's snapshot:
    /// screen capture needs a permission a script cannot grant.
    @discardableResult
    func writeSnapshot(to path: String) -> Bool {
        guard let content = contentView else { return false }
        content.layoutSubtreeIfNeeded()
        let bounds = content.bounds
        guard let bitmap = content.bitmapImageRepForCachingDisplay(in: bounds) else { return false }
        content.cacheDisplay(in: bounds, to: bitmap)

        let composed = NSImage(size: bounds.size)
        composed.lockFocus()
        NSColor.windowBackgroundColor.setFill()
        bounds.fill()
        bitmap.draw(in: bounds)
        composed.unlockFocus()

        guard let data = composed.tiffRepresentation,
              let rep = NSBitmapImageRep(data: data),
              let png = rep.representation(using: .png, properties: [:]) else { return false }
        return (try? png.write(to: URL(fileURLWithPath: path))) != nil
    }

    #endif
}

extension VoicePanel: NSSearchFieldDelegate {
    func control(_ control: NSControl, textView: NSTextView,
                 doCommandBy selector: Selector) -> Bool {
        switch selector {
        case #selector(NSResponder.moveDown(_:)):
            makeFirstResponder(table)
            selectFirstNote()
            return true
        case #selector(NSResponder.insertNewline(_:)):
            confirmSelection()
            return true
        case #selector(NSResponder.cancelOperation(_:)):
            cancelOperation(nil)
            return true
        default:
            return false
        }
    }
}

// MARK: - Row

/// The heading above a WhatsApp group's notes: the group on the left, how many
/// of its notes are listed on the right. The whole name is in the tooltip.
/// A busy group has a button there instead, which unfolds it and folds it again.
private final class GroupHeadingView: NSView {
    private let onToggle: (() -> Void)?
    @objc private func toggled() { onToggle?() }

    init(name: String, count: Int, hidden: Int, onToggle: (() -> Void)?) {
        self.onToggle = onToggle
        super.init(frame: .zero)
        toolTip = name

        let glyph = NSImageView()
        glyph.image = NSImage(systemSymbolName: "person.2", accessibilityDescription: nil)
        glyph.contentTintColor = .secondaryLabelColor
        glyph.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 11, weight: .regular)

        let title = NSTextField(labelWithString: name)
        title.font = .systemFont(ofSize: 11, weight: .semibold)
        title.textColor = .secondaryLabelColor
        title.lineBreakMode = .byTruncatingTail
        title.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        let notes = count == 1 ? "1 note" : "\(count) notes"
        let total: NSView
        if onToggle != nil {
            let button = NSButton(title: hidden > 0 ? "Show \(hidden) more" : "Show fewer",
                                  target: self, action: #selector(toggled))
            button.isBordered = false
            button.font = .systemFont(ofSize: 11, weight: .medium)
            button.contentTintColor = BrandPalette.accent
            button.setAccessibilityLabel("\(button.title) from \(name)")
            total = button
        } else {
            let label = NSTextField(labelWithString: notes)
            label.font = .systemFont(ofSize: 11)
            label.textColor = .secondaryLabelColor
            label.alignment = .right
            total = label
        }

        for v in [glyph, title, total] {
            v.translatesAutoresizingMaskIntoConstraints = false
            addSubview(v)
        }
        NSLayoutConstraint.activate([
            glyph.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 10),
            glyph.centerYAnchor.constraint(equalTo: title.centerYAnchor),
            glyph.widthAnchor.constraint(equalToConstant: 16),

            title.leadingAnchor.constraint(equalTo: glyph.trailingAnchor, constant: 8),
            title.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -4),
            title.trailingAnchor.constraint(lessThanOrEqualTo: total.leadingAnchor, constant: -8),

            total.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12),
            total.centerYAnchor.constraint(equalTo: title.centerYAnchor),
        ])
        setAccessibilityLabel("Group \(name), \(notes)")
    }

    required init?(coder: NSCoder) { fatalError("not used") }
}

/// One voice note: who it is from on the left, when and how long on the right.
///
/// The two numeric columns use monospaced digits so the values line up down the
/// list and can be compared without reading them one by one.
/// Turns a checkbox click into a closure call, held by the row that owns it.
private final class CheckboxTarget: NSObject {
    let onToggle: (Bool) -> Void
    init(_ onToggle: @escaping (Bool) -> Void) { self.onToggle = onToggle }
    @objc func toggled(_ sender: NSButton) { onToggle(sender.state == .on) }
}

private final class NoteRowView: NSView {
    private var checkboxTarget: CheckboxTarget?

    /// `checked` and `onToggle` are given for files, which can be chosen for
    /// Transcribe Selected; voice notes have no checkbox.
    init(note: Note, checked: Bool? = nil, onToggle: ((Bool) -> Void)? = nil) {
        super.init(frame: .zero)

        let glyph: NSView
        if let checked, let onToggle {
            let target = CheckboxTarget(onToggle)
            checkboxTarget = target
            let box = NSButton(checkboxWithTitle: "", target: target,
                               action: #selector(CheckboxTarget.toggled(_:)))
            box.state = checked ? .on : .off
            box.setAccessibilityLabel("Include \(note.name) in Transcribe Selected")
            glyph = box
        } else {
            let image = NSImageView()
            image.image = NSImage(systemSymbolName: "waveform", accessibilityDescription: nil)
            image.contentTintColor = .secondaryLabelColor
            image.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 12, weight: .regular)
            glyph = image
        }
        glyph.translatesAutoresizingMaskIntoConstraints = false

        let name = NSTextField(labelWithString: note.from)
        name.font = .systemFont(ofSize: 13, weight: .medium)
        name.lineBreakMode = .byTruncatingTail
        name.translatesAutoresizingMaskIntoConstraints = false
        name.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        // A saved transcript is worth knowing about before choosing what to
        // run, and so is a call that did not finish recording.
        let when = NSTextField(labelWithString: (note.transcribed == true ? "✓ transcribed · " : "")
                               + (note.complete == false ? "incomplete · " : "") + note.whenText)
        when.font = .systemFont(ofSize: 11)
        when.textColor = .secondaryLabelColor
        when.alignment = .right
        when.translatesAutoresizingMaskIntoConstraints = false

        let length = NSTextField(labelWithString: note.durationText)
        length.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        length.textColor = .secondaryLabelColor
        length.alignment = .right
        length.translatesAutoresizingMaskIntoConstraints = false

        for v in [glyph, name, when, length] { addSubview(v) }
        NSLayoutConstraint.activate([
            // A group's notes are set in under its heading, which is what tells
            // them from the private chat that may follow them.
            glyph.leadingAnchor.constraint(equalTo: leadingAnchor, constant: note.is_group ? 34 : 10),
            glyph.centerYAnchor.constraint(equalTo: centerYAnchor),
            glyph.widthAnchor.constraint(equalToConstant: 16),

            name.leadingAnchor.constraint(equalTo: glyph.trailingAnchor, constant: 8),
            name.centerYAnchor.constraint(equalTo: centerYAnchor),
            name.trailingAnchor.constraint(lessThanOrEqualTo: when.leadingAnchor, constant: -8),

            length.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12),
            length.centerYAnchor.constraint(equalTo: centerYAnchor),
            length.widthAnchor.constraint(equalToConstant: 34),

            when.trailingAnchor.constraint(equalTo: length.leadingAnchor, constant: -14),
            when.centerYAnchor.constraint(equalTo: centerYAnchor),
        ])

        setAccessibilityLabel((note.is_group ? "\(note.from) in \(note.name)" : note.name)
                              + ", \(note.whenText), \(note.durationText)")
    }

    required init?(coder: NSCoder) { fatalError("not used") }
}

// MARK: - Small parts

/// Lays its content out from the top, as a list in a scroll view reads.
private final class FlippedDocumentView: NSView {
    override var isFlipped: Bool { true }
}

/// A capsule tag, used for the one piece of provenance the transcript carries:
/// which engine produced it, since quality differs sharply between them.
private final class TagLabel: NSTextField {
    init() {
        super.init(frame: .zero)
        isEditable = false
        isBordered = false
        isSelectable = false
        drawsBackground = false
        font = .systemFont(ofSize: 10, weight: .medium)
        textColor = BrandPalette.accent
        wantsLayer = true
        layer?.cornerRadius = 8
        layer?.borderWidth = 1
        layer?.borderColor = BrandPalette.accent.withAlphaComponent(0.55).cgColor
        layer?.backgroundColor = BrandPalette.accent.withAlphaComponent(0.08).cgColor
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    override var intrinsicContentSize: NSSize {
        let base = super.intrinsicContentSize
        return NSSize(width: base.width + 16, height: 16)
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
    }

    override var alignmentRectInsets: NSEdgeInsets {
        NSEdgeInsets(top: 0, left: -8, bottom: 0, right: -8)
    }
}

/// The empty, loading, unreadable and failed states, which are the same shape:
/// a glyph, a short title, one line saying what to do next.
private final class StateView: NSView {
    private let glyph = NSImageView()
    private let title = NSTextField(labelWithString: "")
    private let detail = NSTextField(labelWithString: "")
    private let spinner = NSProgressIndicator()

    init() {
        super.init(frame: .zero)
        glyph.contentTintColor = BrandPalette.accent
        glyph.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 22, weight: .light)
        glyph.translatesAutoresizingMaskIntoConstraints = false

        title.font = .systemFont(ofSize: 12, weight: .medium)
        title.alignment = .center
        title.translatesAutoresizingMaskIntoConstraints = false

        detail.font = .systemFont(ofSize: 11)
        detail.textColor = .secondaryLabelColor
        detail.alignment = .center
        detail.maximumNumberOfLines = 3
        detail.lineBreakMode = .byWordWrapping
        // Wrapped to the panel, not laid out as one line: a long message used
        // to widen the whole window to fit it, and this view stays in the
        // layout while Transcribe Event is showing.
        detail.preferredMaxLayoutWidth = Config.panelSize.width - 72
        detail.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        title.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        detail.translatesAutoresizingMaskIntoConstraints = false

        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.isDisplayedWhenStopped = false
        spinner.translatesAutoresizingMaskIntoConstraints = false

        for v in [glyph, title, detail, spinner] { addSubview(v) }
        NSLayoutConstraint.activate([
            glyph.centerXAnchor.constraint(equalTo: centerXAnchor),
            glyph.centerYAnchor.constraint(equalTo: centerYAnchor, constant: -32),
            spinner.centerXAnchor.constraint(equalTo: centerXAnchor),
            spinner.centerYAnchor.constraint(equalTo: glyph.centerYAnchor),
            title.topAnchor.constraint(equalTo: glyph.bottomAnchor, constant: 10),
            title.centerXAnchor.constraint(equalTo: centerXAnchor),
            detail.topAnchor.constraint(equalTo: title.bottomAnchor, constant: 4),
            detail.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 20),
            detail.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -20),
        ])
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    func show(symbol: String, title titleText: String, detail detailText: String, spinning: Bool) {
        glyph.image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
        glyph.isHidden = spinning
        if spinning { spinner.startAnimation(nil) } else { spinner.stopAnimation(nil) }
        title.stringValue = titleText
        detail.stringValue = detailText
        isHidden = false
        setAccessibilityLabel("\(titleText). \(detailText)")
    }
}
// MARK: - App

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private var statusItem: NSStatusItem!
    private var setupWindow: SetupWindow?
    private var runtimeHealth: RuntimeHealth?
    private var runtimeError: String?
    private var checkingRuntime = false
    private var panel: VoicePanel!
    private var registeredHotKeys: [ShortcutAction: EventHotKeyRef] = [:]
    /// Escape, registered only while a dictation runs, so it cancels that
    /// dictation and is never taken from other apps the rest of the time.
    private var escapeHotKeys: [EventHotKeyRef] = []
    private static let escapeHotKeyID: UInt32 = 9
    private var shortcutsPanel: ShortcutsPanel?
    /// The speed reader: selected text or a Claude Code answer, one word at a
    /// time, in its own panel (speed_reader.swift).
    private lazy var speedReader = SpeedReaderController()
    private var modifierEventTap: CFMachPort?
    private var modifierEventSource: CFRunLoopSource?
    private let dictation = LiveDictation()
    private let recordingHUD = RecordingHUD()
    private var dictationLanguage: DictationLanguage = .english
    /// The model that wrote the dictation being delivered, from its result.
    private var lastDictationModel: String?
    private var dictationShortcut: DictationShortcut = .rightCommandHold
    private var dictationEngine: DictationEngine = .automatic
    private var rightCommand = HoldToTalkState()
    private let destinations = DestinationTracker()
    private var lastDictationMessage: String?
    private let modelDownloads = ModelDownload()
    /// The download in flight, if any, and how far along it is. Held here
    /// rather than asked for, because the menu is rebuilt from scratch on each
    /// click and a progress figure has to survive between two of them.
    private var modelDownload: (key: String, label: String, fraction: Double)?
    private weak var modelDownloadMenuItem: NSMenuItem?
    private var lastModelMessage: String?
    /// The Speaker Naming install row, updated in place while the menu is open.
    private weak var namingInstallMenuItem: NSMenuItem?
    /// The finished event has been announced once already.
    private var eventOutcomeAnnounced = false
    private var eventObservers: [NSObjectProtocol] = []
    /// The call recorder, on the systems that have the API that keeps its two
    /// tracks on one clock. Held as `Any?` so this file still compiles and runs
    /// against the 13.0 deployment target the app ships with.
    private var callRecorderStorage: Any?
    private var callRecorderState: CallRecorderState = .idle
    /// Words on screen while a call records. Built on first use.
    private lazy var livePanel = LiveTranscriptPanel()
    /// Streams the call being recorded now.
    private var liveTranscriber: LiveCallTranscriber?
    /// The previous call's, printing its last words after the recording stopped.
    private var finishingTranscriber: LiveCallTranscriber?
    private static let liveTextKey = "LiveCallText"
    /// On unless turned off: seeing the words is the point of the panel.
    private var liveTextEnabled: Bool {
        get { UserDefaults.standard.object(forKey: Self.liveTextKey) as? Bool ?? true }
        set { UserDefaults.standard.set(newValue, forKey: Self.liveTextKey) }
    }
    private var lastRecordingMessage: String?
    private weak var recordingMenuItem: NSMenuItem?
    private var recordingMenuTimer: Timer?
    /// A transcript is on its way to a field. The destination stays frozen and no
    /// new session may start until it lands.
    private var delivering = false
    /// A start has been asked for but has not become a recording yet.
    private var pendingStart = false {
        didSet { setEscapeCancels(pendingStart || dictation.state != .idle) }
    }
    #if SPEEGURU_TESTMODE
    private var control: ControlChannel?
    private var lastControlOutcome: String?
    private var simulatedSessionActive = false
    private var simulatedTranscript = "simulated transcript"
    #endif
    private var cachedMemory: (String, Bool) = ("Memory: checking…", false)
    /// Memory only, and forgotten after `lastDictationLifetime`.
    private var lastDictation: (text: String, at: Date)?
    /// The engine and language of the dictation whose audio is kept for retry.
    private var failedDictationRoute: (engine: DictationEngine, language: DictationLanguage)?
    private var inFlightDictationRoute: (engine: DictationEngine, language: DictationLanguage)?
    /// A retry is running; nothing else may start meanwhile.
    private var retryingDictation = false
    /// Bumped when a dictation is cancelled, so whatever its transcription
    /// reports later is not mistaken for the next one's.
    private var dictationSession = 0
    private static let lastDictationLifetime: TimeInterval = 15 * 60

    private var lastDictationExpiry: DispatchWorkItem?

    /// Ask the model daemon to load while the user is still speaking, so the
    /// first dictation after a pause does not wait for the weights at the end.
    /// Local engine only; never downloads; a failure costs nothing.
    private func warmLocalModelIfNeeded() {
        guard dictationEngine == .automatic else { return }
        DispatchQueue.global(qos: .userInitiated).async {
            _ = try? Runner.run(["warm"])
        }
    }

    /// Transcribe the kept audio of the last failed dictation again. There is
    /// no field to go back to, so the text goes to the clipboard and the log.
    @objc private func retryFailedDictation() {
        guard dictation.state == .idle, !pendingStart, !delivering, !retryingDictation,
              let url = LiveDictation.retryableRecording() else { return }
        retryingDictation = true
        // Unknown after a relaunch: then local, the only route needing no consent.
        let route = failedDictationRoute
            ?? (engine: DictationEngine.automatic, language: dictationLanguage)
        recordingHUD.showFinalizing(detail: "Transcribing the failed dictation again")
        transcribeDictationAudio(url, engine: route.engine, language: route.language) { [weak self] result in
            DispatchQueue.main.async {
                guard let self else { return }
                self.retryingDictation = false
                switch result {
                case .success(let text)
                    where !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty:
                    try? FileManager.default.removeItem(at: url)
                    self.failedDictationRoute = nil
                    self.rememberLastDictation(text)
                    self.saveDictation(text, app: nil, model: self.lastDictationModel)
                    copyTranscriptPrivately(text)
                    self.lastDictationMessage = nil
                    self.recordingHUD.showNotInserted()
                case .success:
                    try? FileManager.default.removeItem(at: url)
                    self.failedDictationRoute = nil
                    self.recordingHUD.showFailure("No speech was found in that recording.")
                case .failure(let error):
                    self.lastDictationMessage = "Retry failed: \(error.localizedDescription)"
                    self.recordingHUD.showFailure(
                        "That failed again. The audio is kept for an hour; try again later.")
                }
            }
        }
    }

    @objc private func copyLastDictation() {
        guard let last = lastDictation,
              Date().timeIntervalSince(last.at) < Self.lastDictationLifetime else {
            lastDictation = nil
            return
        }
        copyTranscriptPrivately(last.text)
    }

    private func rememberLastDictation(_ text: String) {
        lastDictationExpiry?.cancel()
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        lastDictation = (text, Date())
        let expiry = DispatchWorkItem { [weak self] in self?.lastDictation = nil }
        lastDictationExpiry = expiry
        DispatchQueue.main.asyncAfter(deadline: .now() + Self.lastDictationLifetime, execute: expiry)
    }

    // What the menu shows about models, cloud and history. Each read starts a
    // Python process, and building the menu used to run four of them on the
    // main thread before it could open, and another one the moment a
    // dictation key was released. The menu is now built from these and they
    // are refreshed in the background; the first read of each is still live.
    private var cachedModels: LocalModelState?
    private var cachedModelsLoaded = false
    /// Newest refresh wins: an older one finishing late cannot overwrite it.
    private var menuStateGeneration = 0
    private var cachedCloud: CloudState?
    private var cachedProviders: [CloudProvider]?
    private var cachedHistory: HistoryState?
    /// Read in the background only, never while the menu is being built: a
    /// voice that is not known yet simply has nothing to forget.
    private var cachedVoiceProfile: VoiceProfileState?
    private var cachedTidy: TidyState?
    private var cachedTidyLoaded = false
    /// The local model is downloading; the menu says so instead of offering it.
    private var tidyInstalling = false

    private var menuTidy: TidyState? {
        if cachedTidyLoaded { return cachedTidy }
        cachedTidy = TidyState.read()
        cachedTidyLoaded = true
        return cachedTidy
    }

    private var menuModels: LocalModelState? {
        if cachedModelsLoaded { return cachedModels }
        cachedModels = LocalModelState.read()
        cachedModelsLoaded = true
        return cachedModels
    }
    private var menuCloud: CloudState {
        if let cachedCloud { return cachedCloud }
        let fresh = CloudState.read()
        cachedCloud = fresh
        return fresh
    }
    private var menuProviders: [CloudProvider] {
        if let cachedProviders { return cachedProviders }
        let fresh = CloudProvider.list()
        cachedProviders = fresh
        return fresh
    }
    private var menuHistory: HistoryState {
        if let cachedHistory { return cachedHistory }
        let fresh = HistoryState.read()
        cachedHistory = fresh
        return fresh
    }

    /// Re-read all of it off the main thread. Called after the menu closes,
    /// late enough that whatever the chosen item changed is already written.
    private func refreshMenuStateAsync() {
        SpeakerNaming.shared.refresh()
        menuStateGeneration += 1
        let generation = menuStateGeneration
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let models = LocalModelState.read()
            let cloud = CloudState.read()
            let providers = CloudProvider.list()
            let history = HistoryState.read()
            let tidyState = TidyState.read()
            let voiceProfile = VoiceProfileState.read()
            DispatchQueue.main.async {
                guard let self, generation == self.menuStateGeneration else { return }
                self.cachedVoiceProfile = voiceProfile
                self.cachedModels = models
                self.cachedModelsLoaded = true
                self.cachedCloud = cloud
                self.cachedProviders = providers
                self.cachedHistory = history
                self.cachedTidy = tidyState
                self.cachedTidyLoaded = true
            }
        }
    }

    func applicationDidFinishLaunching(_ note: Notification) {
        refreshMenuStateAsync()
        _ = LiveDictation.retryableRecording()   // sweeps a kept recording past its hour
        LiveDictation.removeAbandonedRecordings()
        // Recordings made before compaction existed, or whose compaction was
        // interrupted: shrink them quietly in the background.
        DispatchQueue.main.asyncAfter(deadline: .now() + 30) { Self.compactCalls(nil) }
        // At every start and daily after that, since the app stays open for weeks.
        DispatchQueue.main.asyncAfter(deadline: .now() + 10) { Self.noteUpkeep() }
        Timer.scheduledTimer(withTimeInterval: 86_400, repeats: true) { _ in Self.noteUpkeep() }
            .tolerance = 3_600
        DispatchQueue.main.async { [weak self] in
            self?.refreshRuntimeHealth()
            if Config.bundledPython.map({ FileManager.default.isExecutableFile(atPath: $0.path) }) == true,
               !UserDefaults.standard.bool(forKey: "SpeeGuruWelcomeShown") {
                UserDefaults.standard.set(true, forKey: "SpeeGuruWelcomeShown")
                self?.showSetup()
            }
        }
        if let saved = UserDefaults.standard.string(forKey: DictationLanguage.defaultsKey),
           let language = DictationLanguage(rawValue: saved) {
            dictationLanguage = language
        }
        // This product is push-to-talk first. Migrate the previous keyboard-
        // toggle default once; after that, either choice is respected.
        if !UserDefaults.standard.bool(forKey: DictationShortcut.preferenceMigrationKey) {
            dictationShortcut = .rightCommandHold
            UserDefaults.standard.set(dictationShortcut.rawValue,
                                      forKey: DictationShortcut.defaultsKey)
            UserDefaults.standard.set(true,
                                      forKey: DictationShortcut.preferenceMigrationKey)
        } else if let saved = UserDefaults.standard.string(forKey: DictationShortcut.defaultsKey),
                  let shortcut = DictationShortcut(rawValue: saved) {
            dictationShortcut = shortcut
        }
        // The previous release defaulted to Apple and persisted that default.
        // Migrate once so existing installations actually receive the new local
        // Parakeet-first policy; later explicit Apple choices remain respected.
        if !UserDefaults.standard.bool(forKey: DictationEngine.policyMigrationKey) {
            dictationEngine = .automatic
            UserDefaults.standard.set(dictationEngine.rawValue,
                                      forKey: DictationEngine.defaultsKey)
            UserDefaults.standard.set(true, forKey: DictationEngine.policyMigrationKey)
        } else if let saved = UserDefaults.standard.string(forKey: DictationEngine.defaultsKey),
                  let engine = DictationEngine(rawValue: saved) {
            dictationEngine = engine
        }
        // The cloud route is configured outside this app, so a saved choice can
        // become invalid while it is not running. Falling back to the local
        // engine is the safe direction of the two: it costs quality on Romanian
        // and never sends anything anywhere the user has since switched off.
        if dictationEngine.needsSetup && !CloudState.read().isReady {
            dictationEngine = .automatic
            UserDefaults.standard.set(dictationEngine.rawValue,
                                      forKey: DictationEngine.defaultsKey)
        }
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        destinations.noteActivation(of: NSWorkspace.shared.frontmostApplication)
        NSWorkspace.shared.notificationCenter.addObserver(
            self,
            selector: #selector(applicationActivated(_:)),
            name: NSWorkspace.didActivateApplicationNotification,
            object: nil)
        if let button = statusItem.button {
            button.image = NSImage(systemSymbolName: "waveform.circle",
                                   accessibilityDescription: "SpeeGuru")
            button.image?.isTemplate = true
            button.imagePosition = .imageOnly
            button.target = self
            button.action = #selector(iconClicked)
            button.sendAction(on: [.leftMouseUp, .rightMouseUp])
        }
        panel = VoicePanel { [weak self] in self?.anchorRect() }
        panel.onCallReadyInBackground = { [weak self] recording, result in
            guard let self, !self.callRecordingActive else { return }
            let minutes = max(1, Int((recording.duration / 60).rounded()))
            let token = self.livePanel.beginPostCall(minutes: minutes)
            self.livePanel.showTranscriptReady(result.displayText, saved: result.saved != nil,
                                               token: token) { [weak self] in
                self?.panel.presentCall(recording, language: "auto", engine: .automatic,
                                        result: result)
            }
        }
        let center = NotificationCenter.default
        eventObservers.append(center.addObserver(forName: EventJob.changed, object: nil, queue: .main) { [weak self] _ in
            self?.eventJobChanged()
        })
        eventObservers.append(center.addObserver(forName: SpeakerNaming.changed, object: nil, queue: .main) { [weak self] _ in
            self?.speakerNamingChanged()
        })
        configureDictation()
        registerHotKey()
        configureDictationShortcut()
        speedReader.start()
        refreshMemoryAsync()
        #if SPEEGURU_TESTMODE
        control = ControlChannel.make { [weak self] command in
            self?.handleControlCommand(command) ?? "no-delegate"
        }
        #endif
        Trace.log("launched", "pid=\(ProcessInfo.processInfo.processIdentifier) ax=\(AXIsProcessTrusted())")
    }

    /// Screen rect of the menu bar icon, for anchoring the panel beneath it.
    private func anchorRect() -> NSRect? {
        guard let button = statusItem.button, let win = button.window else { return nil }
        return win.convertToScreen(button.convert(button.bounds, to: nil))
    }

    /// Capture the destination before the menu exists.
    ///
    /// This is the last instant that is guaranteed to predate every piece of
    /// SpeeGuru interface, so the exact field the user was in is recorded here
    /// and reused when dictation actually starts.
    @objc private func iconClicked() {
        destinations.captureCandidate()
        Trace.log("icon-clicked", destinations.candidateDescription)
        showMenu()
    }

    /// The panel has no close button, so the icon and the hotkey both toggle it.
    ///
    /// Opening it activates SpeeGuru, which is fine on its own - the user asked
    /// for a window - but not while a dictation start is in flight. That start
    /// is abandoned first, so the panel can never appear on top of a session
    /// that is about to begin recording into a field behind it.
    @objc private func togglePanel() {
        cancelPendingStart()
        destinations.discardCandidate()
        if panel.isVisible {
            panel.orderOut(nil)
        } else {
            panel.present()
        }
    }

    /// Footprint of every process this tool owns, refreshed in the background.
    ///
    /// Computing it inline would hold up the menu while a child process runs,
    /// so the menu shows the last known figure and starts a refresh for next
    /// time. It is recomputed at launch and after each transcription, which is
    /// exactly when it changes.
    private func refreshMemoryAsync() {
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let summary = Self.memorySummary()
            DispatchQueue.main.async { self?.cachedMemory = summary }
        }
    }

    private static func memorySummary() -> (String, Bool) {
        guard let data = try? Runner.run(["status", "--json"]),
              let s = try? JSONDecoder().decode(StatusReport.self, from: data),
              !s.processes.isEmpty else {
            return ("Memory: not running", false)
        }
        let modelUp = s.processes.contains { $0.name.contains("model") }
        let total = s.total_mb >= 1024
            ? String(format: "%.2f GB", s.total_mb / 1024)
            : String(format: "%.0f MB", s.total_mb)
        let detail = s.processes
            .map { p -> String in
                let short = p.name
                    .replacingOccurrences(of: "SpeeGuru ", with: "")
                    .replacingOccurrences(of: "SpeeGuru-ML ", with: "")
                    .trimmingCharacters(in: CharacterSet(charactersIn: "()"))
                return short + String(format: " %.0f MB", p.memory_mb)
            }
            .joined(separator: ",  ")
        return ("Memory: \(total)   (\(detail))", modelUp)
    }

    /// The menu is dictation-first, top to bottom: the one action, then what
    /// that action will do, then everything else.
    ///
    /// AppKit owns the chrome of an NSMenu, so the design work here is ordering
    /// and wording.
    ///
    /// The menu answers one question - what can I do right now - and answers it
    /// in four rows. Everything that is chosen once and then left alone lives
    /// behind **Settings & Model**, and anything that only explains the product
    /// to itself is not here at all: a row a user cannot click and would not act
    /// on is a row that makes the three they need harder to find.
    ///
    /// One rule from the research survives the cut: state is stated in words
    /// rather than implied by a colour. It is now stated inside the row it
    /// belongs to ("Stop and Insert → Slack") instead of on a line of its own.
    private func showMenu() {
        let menu = NSMenu()
        menu.delegate = self
        recordingMenuItem = nil
        refreshMemoryAsync()          // accurate by the next time the menu opens

        addActionsSection(to: menu)
        menu.addItem(.separator())
        addSettingsSection(to: menu)
        menu.addItem(withTitle: "Set Up SpeeGuru…", action: #selector(showSetup), keyEquivalent: ",").target = self
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit SpeeGuru", action: #selector(quit), keyEquivalent: "q")
            .target = self

        statusItem.menu = menu
        statusItem.button?.performClick(nil)
        statusItem.menu = nil          // restore click-to-open for the next click
    }

    func menuWillOpen(_ menu: NSMenu) {
        guard callRecordingActive, recordingMenuItem != nil else { return }
        updateRecordingMenuItem()
        let timer = Timer(timeInterval: 0.25, repeats: true) { [weak self] _ in
            self?.updateRecordingMenuItem()
        }
        recordingMenuTimer = timer
        RunLoop.main.add(timer, forMode: .common)
    }

    func menuDidClose(_ menu: NSMenu) {
        recordingMenuTimer?.invalidate()
        recordingMenuTimer = nil
        recordingMenuItem = nil
        // The chosen item's action runs on the main thread after this; the
        // refresh is queued behind it so it reads what the action wrote.
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { [weak self] in
            self?.refreshMenuStateAsync()
        }
    }

    private func updateRecordingMenuItem() {
        guard callRecordingActive, #available(macOS 15.0, *) else { return }
        recordingMenuItem?.title = callRecordingTitle(elapsed: callRecorder.elapsed)
    }

    private func callRecordingTitle(elapsed: TimeInterval? = nil) -> String {
        let action = elapsed.map { "Stop Recording  -  \(AppDelegate.clock($0))" }
            ?? "Record a Call"
        let binding = ShortcutStore.binding(for: .callRecording)
        return action + "  ·  \(CallMicrophones.selectedName())"
            + (binding.label.count == 1 ? "" : "    " + binding.display)
    }

    /// Show a configured shortcut the way macOS shows them, right-aligned in
    /// the row, instead of as text in the title.
    private func showShortcut(_ action: ShortcutAction, on item: NSMenuItem) {
        let binding = ShortcutStore.binding(for: action)
        // Space, Return, F-keys: no key equivalent shows them, so the title
        // carries them instead (see callRecordingTitle).
        guard binding.label.count == 1 else { return }
        item.keyEquivalent = binding.label.lowercased()
        var mask: NSEvent.ModifierFlags = []
        if binding.carbonModifiers & UInt32(cmdKey) != 0 { mask.insert(.command) }
        if binding.carbonModifiers & UInt32(optionKey) != 0 { mask.insert(.option) }
        if binding.carbonModifiers & UInt32(controlKey) != 0 { mask.insert(.control) }
        if binding.carbonModifiers & UInt32(shiftKey) != 0 { mask.insert(.shift) }
        item.keyEquivalentModifierMask = mask
    }

    /// The four things this app does, and nothing else.
    private func addActionsSection(to menu: NSMenu) {
        let idle = dictation.state == .idle
        let recording = callRecordingActive

        // Record first: it is the only action with a deadline attached, because
        // the call is already happening.
        var recordTitle = callRecordingTitle()
        if recording, #available(macOS 15.0, *) {
            recordTitle = callRecordingTitle(elapsed: callRecorder.elapsed)
        }
        let record = menu.addItem(withTitle: recordTitle,
                                  action: #selector(toggleCallRecording), keyEquivalent: "")
        record.target = self
        showShortcut(.callRecording, on: record)
        recordingMenuItem = record
        record.image = NSImage(systemSymbolName: recording ? "stop.circle" : "record.circle",
                               accessibilityDescription: nil)
        if #available(macOS 15.0, *) {
            record.isEnabled = idle && !pendingStart
        } else {
            record.isEnabled = false
            record.toolTip = "Recording a call needs macOS 15 or later."
        }

        // The same recorder without the Mac's sound: a lecture, a meeting in
        // the room, a voice memo. Lighter on the battery too.
        if !recording {
            let micOnly = menu.addItem(withTitle: "Record Microphone Only",
                                       action: #selector(startMicrophoneRecording),
                                       keyEquivalent: "")
            micOnly.target = self
            micOnly.image = NSImage(systemSymbolName: "mic.circle", accessibilityDescription: nil)
            micOnly.toolTip = "Records only what \(CallMicrophones.selectedName()) hears, "
                + "without the Mac's sound. The transcript has no Me/Other labels."
            if #available(macOS 15.0, *) {
                micOnly.isEnabled = idle && !pendingStart
            } else {
                micOnly.isEnabled = false
            }
        }

        // Closed with its button during this call: one click brings it back,
        // with everything said while it was closed.
        if livePanelOpen && livePanel.closedByUser {
            let show = menu.addItem(withTitle: liveTextEnabled ? "Show Live Transcript"
                                                               : "Show Recording Panel",
                                    action: #selector(reopenLiveTranscript), keyEquivalent: "")
            show.target = self
            show.image = NSImage(systemSymbolName: "text.bubble", accessibilityDescription: nil)
        }

        addCallRecordingsSection(to: menu)

        let notes = menu.addItem(withTitle: "WhatsApp Voice…",
                                 action: #selector(togglePanel), keyEquivalent: "v")
        notes.target = self
        notes.keyEquivalentModifierMask = [.option, .command]
        notes.image = NSImage(systemSymbolName: "waveform", accessibilityDescription: nil)

        let files = menu.addItem(withTitle: transcribeFilesTitle,
                                 action: #selector(transcribeFiles), keyEquivalent: "o")
        files.target = self
        files.keyEquivalentModifierMask = [.option, .command]
        files.image = NSImage(systemSymbolName: "waveform.badge.plus",
                              accessibilityDescription: nil)

        speedReader.addActions(to: menu) { [weak self] action, item in
            self?.showShortcut(action, on: item)
        }

        // Where the text is about to land is the one piece of state worth a
        // user's attention, so it rides in the row rather than under it.
        let dictateTitle: String
        switch dictation.state {
        case .idle:        dictateTitle = "Start Dictation · \(dictationShortcut.shortName)"
        case .authorizing: dictateTitle = "Waiting for permission…"
        case .recording:
            let target = destinations.frozen?.appName
            dictateTitle = target.map { "Stop and Insert → \($0)" } ?? "Stop and Insert"
        case .finalizing:  dictateTitle = "Finishing…"
        }
        let dictate = menu.addItem(withTitle: dictateTitle,
                                   action: #selector(startDictationFromMenu), keyEquivalent: "")
        dictate.target = self
        dictate.isEnabled = (idle && !recording) || dictation.state == .recording
        dictate.image = NSImage(systemSymbolName: idle ? "mic" : "stop.fill",
                                accessibilityDescription: nil)

        if LiveDictation.retryableRecording() != nil {
            let retry = menu.addItem(withTitle: "Retry Last Failed Dictation",
                                     action: #selector(retryFailedDictation), keyEquivalent: "")
            retry.target = self
            retry.isEnabled = idle && !pendingStart && !delivering && !retryingDictation
            retry.image = NSImage(systemSymbolName: "arrow.counterclockwise",
                                  accessibilityDescription: nil)
            retry.toolTip = "Its audio is kept for an hour after a failed transcription. "
                + "The text goes to the clipboard."
        }

        // The last dictation, held in memory for a few minutes and never
        // written anywhere, for when it landed in the wrong place or not at all.
        if let last = lastDictation, Date().timeIntervalSince(last.at) < Self.lastDictationLifetime {
            let words = last.text.split(whereSeparator: \.isWhitespace).count
            let copy = menu.addItem(withTitle: "Copy Last Dictation (\(words) words)",
                                    action: #selector(copyLastDictation), keyEquivalent: "")
            copy.target = self
            copy.image = NSImage(systemSymbolName: "doc.on.clipboard", accessibilityDescription: nil)
            copy.toolTip = String(last.text.prefix(200))
        }

        // Two conditional rows, both of which a user would act on. Setup is one
        // row whatever is missing, because "which permission" is this app's
        // problem to work out, not theirs.
        if missingPermission() != nil || recordingSetupNeeded {
            let grant = menu.addItem(withTitle: "Finish Setting Up SpeeGuru…",
                                     action: #selector(finishSetup), keyEquivalent: "")
            grant.target = self
            grant.image = NSImage(systemSymbolName: "exclamationmark.triangle",
                                  accessibilityDescription: nil)
            // Input Monitoring and Screen Recording only apply to a process
            // started after they are granted.
            let relaunch = menu.addItem(withTitle: "Relaunch SpeeGuru",
                                        action: #selector(relaunch), keyEquivalent: "")
            relaunch.target = self
            relaunch.image = NSImage(systemSymbolName: "arrow.clockwise",
                                     accessibilityDescription: nil)
            relaunch.toolTip = "After turning SpeeGuru on in System Settings, relaunch so macOS applies it."
        }
        if let problem = lastProblem {
            addProblemRow(to: menu, message: problem)
            let clear = menu.addItem(withTitle: "Copy and Clear This Message",
                                     action: #selector(copyAndClearProblem), keyEquivalent: "")
            clear.target = self
            clear.indentationLevel = 1
        }
    }

    /// Backend diagnostics can be hundreds of characters. A normal menu item
    /// insists on one line and lets that text set the width of the whole menu.
    /// Keep the menu readable and put the complete message in the tooltip and
    /// accessibility label when the visible preview has to be bounded.
    @discardableResult
    private func addProblemRow(to menu: NSMenu, message: String) -> NSMenuItem {
        let width: CGFloat = 520
        let leading: CGFloat = 32
        let trailing: CGFloat = 16
        let vertical: CGFloat = 6
        let compact = message.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        let preview = compact.count > 420 ? String(compact.prefix(419)) + "…" : compact
        let font = NSFont.menuFont(ofSize: 0)
        let textWidth = width - leading - trailing
        let bounds = (preview as NSString).boundingRect(
            with: NSSize(width: textWidth, height: .greatestFiniteMagnitude),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: [.font: font])
        let height = max(24, ceil(bounds.height) + vertical * 2)

        let item = NSMenuItem(title: preview, action: nil, keyEquivalent: "")
        let row = NSView(frame: NSRect(x: 0, y: 0, width: width, height: height))
        let label = NSTextField(wrappingLabelWithString: preview)
        label.frame = NSRect(x: leading, y: vertical, width: textWidth,
                             height: height - vertical * 2)
        label.autoresizingMask = [.width, .height]
        label.font = font
        label.textColor = .disabledControlTextColor
        label.lineBreakMode = .byWordWrapping
        label.maximumNumberOfLines = 0
        label.toolTip = message
        label.setAccessibilityLabel(message)
        row.addSubview(label)
        item.view = row
        item.toolTip = message
        menu.addItem(item)
        return item
    }

    /// True when recording is available on this system but not yet permitted.
    private var recordingSetupNeeded: Bool {
        guard #available(macOS 15.0, *) else { return false }
        return CallRecorder.missingPermission() != nil
    }

    /// The last thing that went wrong, or the last recording that landed.
    /// Successful dictation clears itself, so nothing accumulates here.
    private var lastProblem: String? {
        if let m = lastDictationMessage, m != "accessibility" { return m }
        return lastRecordingMessage
    }

    @objc private func copyAndClearProblem() {
        if let problem = lastProblem {
            let pb = NSPasteboard.general
            pb.clearContents()
            pb.setString(problem, forType: .string)
        }
        lastDictationMessage = nil
        lastRecordingMessage = nil
    }

    /// Quit, then open again once this process is gone, so the new one gets
    /// the shortcuts and the permissions rather than racing this one for them.
    @objc private func relaunch() {
        guard !callRecordingActive, dictation.state == .idle, !delivering else {
            recordingHUD.showFailure("Finish the recording or dictation first, then relaunch.")
            return
        }
        let reopen = Process()
        reopen.executableURL = URL(fileURLWithPath: "/bin/sh")
        reopen.arguments = ["-c",
                            "i=0; while kill -0 \"$1\" 2>/dev/null && [ $i -lt 150 ]; do sleep 0.2; i=$((i+1)); done; "
                            + "kill -0 \"$1\" 2>/dev/null || /usr/bin/open \"$0\"",
                            Bundle.main.bundlePath, String(ProcessInfo.processInfo.processIdentifier)]
        do {
            try reopen.run()
        } catch {
            recordingHUD.showFailure("SpeeGuru could not relaunch itself. Quit it and open it again.")
            return
        }
        NSApp.terminate(nil)
    }

    @objc private func finishSetup() {
        if missingPermission() != nil {
            requestMissingPermissions()
            return
        }
        requestRecordingPermissions()
    }

    /// Everything chosen once and then left alone.
    ///
    /// The engine is the first thing in it and is a flat choice rather than a
    /// submenu, because it is the only setting here that changes where a
    /// person's voice goes, and it should cost one click to see and one to
    /// change.
    private func addSettingsSection(to menu: NSMenu) {
        let idle = dictation.state == .idle
        let settings = menu.addItem(withTitle: "Settings & Model",
                                    action: nil, keyEquivalent: "")
        settings.image = NSImage(systemSymbolName: "slider.horizontal.3",
                                 accessibilityDescription: nil)
        let sub = NSMenu()

        for option in DictationEngine.allCases {
            let item = sub.addItem(withTitle: option.name,
                                   action: #selector(selectDictationEngine(_:)),
                                   keyEquivalent: "")
            item.target = self
            item.representedObject = option.rawValue
            item.state = option == dictationEngine ? .on : .off
            // Cloud cannot be chosen until it would work: a key, a provider
            // and this language switched on.
            let blocked = option.needsSetup
                && !(menuCloud.isReady && menuCloud.covers(dictationLanguage))
            item.isEnabled = idle && (!blocked || option == dictationEngine)
            if blocked {
                item.toolTip = "Set up the cloud route first: Settings & Model > Cloud API."
            }
        }
        // One line saying what the current choice actually means, kept because
        // this is the moment it is being decided rather than a caption on a
        // screen nobody is reading.
        let summary = sub.addItem(withTitle: engineSummary, action: nil, keyEquivalent: "")
        summary.isEnabled = false

        sub.addItem(.separator())
        if let models = menuModels {
            addLocalModelSection(to: sub, models: models, idle: idle)
        }
        addCloudSection(to: sub)

        let languageItem = sub.addItem(withTitle: "Language", action: nil, keyEquivalent: "")
        let languageMenu = NSMenu()
        for language in DictationLanguage.allCases {
            let item = languageMenu.addItem(withTitle: language.name,
                                            action: #selector(selectDictationLanguage(_:)),
                                            keyEquivalent: "")
            item.target = self
            item.representedObject = language.rawValue
            item.state = language == dictationLanguage ? .on : .off
            item.isEnabled = idle
        }
        languageMenu.addItem(.separator())
        // What the choice changes, since in the default mode it is little.
        let languageNote = languageMenu.addItem(
            withTitle: "Local dictation writes English and Romanian either way.",
            action: nil, keyEquivalent: "")
        languageNote.isEnabled = false
        let languageNote2 = languageMenu.addItem(
            withTitle: "This picks the language for Apple on-device and Cloud.",
            action: nil, keyEquivalent: "")
        languageNote2.isEnabled = false
        languageItem.submenu = languageMenu

        let shortcutItem = sub.addItem(withTitle: "Shortcut", action: nil, keyEquivalent: "")
        let shortcutMenu = NSMenu()
        for shortcut in DictationShortcut.allCases {
            let item = shortcutMenu.addItem(withTitle: shortcut.name,
                                            action: #selector(selectDictationShortcut(_:)),
                                            keyEquivalent: "")
            item.target = self
            item.representedObject = shortcut.rawValue
            item.state = shortcut == dictationShortcut ? .on : .off
            item.isEnabled = idle
        }
        shortcutMenu.addItem(.separator())
        let edit = shortcutMenu.addItem(withTitle: "Change shortcuts…",
                                        action: #selector(openShortcuts), keyEquivalent: "")
        edit.target = self
        shortcutItem.submenu = shortcutMenu
        sub.addItem(speedReader.settingsItem())

        sub.addItem(.separator())
        addCallMicrophoneSection(to: sub, enabled: idle && !callRecordingActive)
        addHistorySection(to: sub)
        addTidySection(to: sub)
        addSpeakerNamingSection(to: sub)
        addVoiceProfileItem(to: sub)

        sub.addItem(.separator())
        let login = sub.addItem(withTitle: "Start at Login",
                                action: #selector(toggleLogin), keyEquivalent: "")
        login.target = self
        login.state = (SMAppService.mainApp.status == .enabled) ? .on : .off

        let (memory, modelUp) = cachedMemory
        let release = sub.addItem(withTitle: modelUp ? "Unload Model to Free Memory"
                                                     : "Model Not Loaded",
                                  action: #selector(stopDaemon), keyEquivalent: "")
        release.target = self
        release.isEnabled = modelUp
        release.toolTip = memory + ". It loads again on the next dictation, which then takes a few seconds longer."

        settings.submenu = sub
    }

    private func addCallMicrophoneSection(to menu: NSMenu, enabled: Bool) {
        let selectedID = CallMicrophones.selectedID()
        let devices = CallMicrophones.available()
        let item = menu.addItem(withTitle: "Microphone", action: nil, keyEquivalent: "")
        let choices = NSMenu()
        choices.autoenablesItems = false
        let system = choices.addItem(withTitle: "System Default",
                                     action: #selector(selectCallMicrophone(_:)), keyEquivalent: "")
        system.target = self
        system.representedObject = ""
        system.state = selectedID == nil ? .on : .off
        system.isEnabled = enabled
        for device in devices {
            let choice = choices.addItem(withTitle: device.name,
                                         action: #selector(selectCallMicrophone(_:)), keyEquivalent: "")
            choice.target = self
            choice.representedObject = device.id
            choice.state = device.id == selectedID ? .on : .off
            choice.isEnabled = enabled
        }
        if selectedID != nil && !devices.contains(where: { $0.id == selectedID }) {
            choices.addItem(.separator())
            let missing = choices.addItem(withTitle: "Selected microphone unavailable",
                                          action: nil, keyEquivalent: "")
            missing.state = .on
            missing.isEnabled = false
        }
        choices.addItem(.separator())
        let note = choices.addItem(
            withTitle: "Used for dictation and calls. Pick the Mac microphone to keep Bluetooth playback quality.",
            action: nil,
            keyEquivalent: "")
        note.isEnabled = false
        item.submenu = choices
    }

    private func addCallRecordingsSection(
        to menu: NSMenu,
        recordings: [StoredCallRecording] = CallStorage.recent()
    ) {
        let item = menu.addItem(withTitle: "Call Recordings", action: nil, keyEquivalent: "")
        item.image = NSImage(systemSymbolName: "folder", accessibilityDescription: nil)
        let recent = NSMenu()
        recent.autoenablesItems = false
        let live = recent.addItem(withTitle: "Show Live Text While Recording (uses more battery)",
                                  action: #selector(toggleLiveText), keyEquivalent: "")
        live.target = self
        live.state = liveTextEnabled ? .on : .off
        let auto = recent.addItem(withTitle: "Transcribe When Recording Stops",
                                  action: #selector(toggleAutoTranscribe), keyEquivalent: "")
        auto.target = self
        auto.state = autoTranscribeCalls ? .on : .off
        auto.toolTip = "Writes the Me/Other transcript on this Mac as soon as a call stops, "
            + "then offers Open and Copy."
        live.toolTip = "Words appear on screen as the call is recorded. This runs a speech model "
            + "the whole time and uses noticeably more battery. Off, the panel only shows that it "
            + "is recording, and the transcript is written when you stop."
        recent.addItem(.separator())
        if recordings.isEmpty {
            let empty = recent.addItem(withTitle: "No recordings yet", action: nil,
                                       keyEquivalent: "")
            empty.isEnabled = false
        } else {
            for recording in recordings {
                let entry = recent.addItem(withTitle: recording.menuTitle,
                                           action: nil,
                                           keyEquivalent: "")
                let actions = NSMenu()
                actions.autoenablesItems = false
                // An incomplete recording is still transcribed, from whatever
                // was captured, and the transcript says what is missing.
                let transcribe = actions.addItem(
                    withTitle: recording.complete ? "Transcribe Conversation"
                                                  : "Transcribe What Was Recorded",
                    action: #selector(transcribeCallRecording(_:)),
                    keyEquivalent: "")
                transcribe.target = self
                transcribe.representedObject = recording.folder
                transcribe.isEnabled = dictation.state == .idle && !callRecordingActive
                transcribe.toolTip = recording.complete
                    ? "Merge both tracks with Me and Other labels, then save the transcript"
                    : "This recording did not finish cleanly. SpeeGuru transcribes what is there "
                      + "and says what is missing."
                let open = actions.addItem(withTitle: "Open in Finder",
                                           action: #selector(openCallRecording(_:)),
                                           keyEquivalent: "")
                open.target = self
                open.representedObject = recording.folder
                let rename = actions.addItem(withTitle: "Rename…",
                                             action: #selector(renameCallRecording(_:)),
                                             keyEquivalent: "")
                rename.target = self
                rename.representedObject = recording.folder
                actions.addItem(.separator())
                let trash = actions.addItem(withTitle: "Move to Trash",
                                            action: #selector(trashCallRecording(_:)),
                                            keyEquivalent: "")
                trash.target = self
                trash.representedObject = recording.folder
                entry.submenu = actions
            }
            recent.addItem(.separator())
            // Every saved call, not only the recent ones above.
            let batch = recent.addItem(withTitle: "Batch Transcribe…",
                                       action: #selector(batchTranscribeCalls),
                                       keyEquivalent: "")
            batch.target = self
            batch.image = NSImage(systemSymbolName: "checklist", accessibilityDescription: nil)
            batch.isEnabled = dictation.state == .idle && !callRecordingActive
            batch.toolTip = "Lists every saved recording, with the ones that have no transcript "
                + "yet ticked, then transcribes them one after another and saves each."
        }
        let all = recent.addItem(withTitle: "Open All in Finder…",
                                 action: #selector(openRecordingsFolder), keyEquivalent: "")
        all.target = self
        item.submenu = recent
    }



    /// The model dictation uses: always the multilingual one, so English and
    /// Romanian can be mixed in one recording.
    private var localModelName: String {
        guard let models = menuModels else { return "Parakeet" }
        let precision = models.precision == "full" ? "" : " \(models.precision)"
        return (models.multilingual?.label ?? "Parakeet") + precision
    }

    private var engineSummary: String {
        switch dictationEngine {
        case .automatic:
            return "\(localModelName) · Apple on-device backup · nothing leaves this Mac"
        case .apple:
            return dictationEngine.summary
        case .cloud:
            // Names the provider and the language it applies to, because the
            // consequential part of this setting is not that it is "cloud" but
            // exactly whose servers, for exactly which of your languages.
            let cloud = menuCloud
            let who = cloud.provider ?? "the cheapest configured provider"
            guard cloud.covers(dictationLanguage) else {
                return "\(dictationLanguage.name) is not switched on for the cloud · this dictation would fail"
            }
            return "\(who) · \(dictationLanguage.name) recordings are uploaded · everything else stays local"
        }
    }

    /// Every local model: which ones English and Romanian use, what each is
    /// occupying, and the two actions that change that.
    ///
    /// The sizes are the point of this menu. A model is a download measured in
    /// gigabytes and a permanent tenant of the disk afterwards, and neither
    /// fact should have to be discovered from a terminal. Each line carries its
    /// own size, and the total sits at the bottom.
    private func addLocalModelSection(to menu: NSMenu, models: LocalModelState,
                                      idle: Bool) {
        let modelItem = menu.addItem(withTitle: "Local models",
                                     action: nil, keyEquivalent: "")
        modelItem.image = NSImage(systemSymbolName: "internaldrive",
                                  accessibilityDescription: nil)
        let modelMenu = NSMenu()
        modelDownloadMenuItem = nil
        // A download in flight disables everything that would start a second
        // one or delete what the first is writing.
        let free = idle && modelDownload == nil

        if let download = modelDownload {
            let line = modelMenu.addItem(
                withTitle: modelDownloadStatusText(label: download.label,
                                                   fraction: download.fraction),
                action: nil, keyEquivalent: "")
            line.isEnabled = false
            modelDownloadMenuItem = line
            modelMenu.addItem(.separator())
        }

        let englishHeading = modelMenu.addItem(withTitle: "English",
                                               action: nil, keyEquivalent: "")
        englishHeading.isEnabled = false
        for model in models.englishChoices {
            let item = modelMenu.addItem(withTitle: model.menuTitle,
                                         action: #selector(selectLocalModel(_:)),
                                         keyEquivalent: "")
            item.target = self
            item.representedObject = model.key
            item.state = model.selected ? .on : .off
            item.isEnabled = free
        }

        let romanianHeading = modelMenu.addItem(withTitle: "Romanian",
                                                action: nil, keyEquivalent: "")
        romanianHeading.isEnabled = false
        for model in models.romanianChoices {
            let item = modelMenu.addItem(withTitle: model.menuTitle,
                                         action: #selector(selectRomanianModel(_:)),
                                         keyEquivalent: "")
            item.target = self
            item.representedObject = model.key
            item.state = model.romanian_selected ? .on : .off
            item.isEnabled = free
        }

        // Stated rather than offered: there is one multilingual model, so this
        // is information, not a choice.
        if let multilingual = models.multilingual {
            let item = modelMenu.addItem(
                withTitle: "Other languages · \(multilingual.label) · "
                         + multilingual.sizeNote,
                action: nil, keyEquivalent: "")
            item.isEnabled = false
        }

        if !models.missing.isEmpty {
            modelMenu.addItem(.separator())
            let getItem = modelMenu.addItem(withTitle: "Download a Model",
                                            action: nil, keyEquivalent: "")
            let getMenu = NSMenu()
            for model in models.missing {
                let item = getMenu.addItem(
                    withTitle: "\(model.label) · \(model.languageNote) · "
                             + model.sizeNote,
                    action: #selector(downloadLocalModel(_:)), keyEquivalent: "")
                item.target = self
                item.representedObject = model.key
                item.isEnabled = free
            }
            if models.missing.count > 1 {
                getMenu.addItem(.separator())
                let all = getMenu.addItem(
                    withTitle: String(format: "All %d · %.2f GB",
                                      models.missing.count,
                                      models.missing.reduce(0) { $0 + $1.download_gb }),
                    action: #selector(downloadLocalModel(_:)), keyEquivalent: "")
                all.target = self
                all.representedObject = "all"
                all.isEnabled = free
            }
            getItem.submenu = getMenu
        }

        if !models.downloaded.isEmpty {
            let dropItem = modelMenu.addItem(withTitle: "Remove from this Mac",
                                             action: nil, keyEquivalent: "")
            let dropMenu = NSMenu()
            for model in models.downloaded {
                let item = dropMenu.addItem(
                    withTitle: "\(model.label) · \(model.sizeNote)",
                    action: #selector(removeLocalModel(_:)), keyEquivalent: "")
                item.target = self
                item.representedObject = model.key
                item.isEnabled = free
            }
            dropItem.submenu = dropMenu
        }

        modelMenu.addItem(.separator())
        let heading = modelMenu.addItem(withTitle: "Speed and memory",
                                        action: nil, keyEquivalent: "")
        heading.isEnabled = false
        for level in LocalModelState.precisions {
            let item = modelMenu.addItem(withTitle: precisionName(level),
                                         action: #selector(selectPrecision(_:)),
                                         keyEquivalent: "")
            item.target = self
            item.representedObject = level
            item.state = level == models.precision ? .on : .off
            item.isEnabled = free
        }

        modelMenu.addItem(.separator())
        let total = modelMenu.addItem(withTitle: models.totalNote,
                                      action: nil, keyEquivalent: "")
        total.isEnabled = false
        if let message = lastModelMessage {
            let item = modelMenu.addItem(withTitle: message, action: nil,
                                         keyEquivalent: "")
            item.isEnabled = false
        }
        modelItem.submenu = modelMenu
    }

    /// The whole cloud route, set up from here rather than from a terminal.
    ///
    /// Everything in it is a write to `wa_voice.py`, which owns the config and
    /// the keychain; nothing about the route is decided in Swift. The menu is
    /// rebuilt from the JSON each time it opens, so it always shows the state
    /// that actually exists rather than one this process remembers.
    private func addCloudSection(to menu: NSMenu) {
        let cloudItem = menu.addItem(withTitle: "Cloud API",
                                     action: nil, keyEquivalent: "")
        cloudItem.image = NSImage(systemSymbolName: "icloud",
                                  accessibilityDescription: nil)
        let cloudMenu = NSMenu()
        let state = menuCloud
        let providers = menuProviders

        let toggle = cloudMenu.addItem(withTitle: "Use Cloud API",
                                       action: #selector(toggleCloudAPI),
                                       keyEquivalent: "")
        toggle.target = self
        toggle.state = state.enabled ? .on : .off

        let heading = cloudMenu.addItem(
            withTitle: state.enabled
                ? (state.isReady
                    ? "On for \(state.languages.joined(separator: ", ")) · via \(state.provider ?? "configured provider")"
                    : "On · add a provider and allowed language")
                : "Off · audio stays on this Mac",
            action: nil, keyEquivalent: "")
        heading.isEnabled = false

        guard state.enabled else {
            cloudItem.submenu = cloudMenu
            return
        }

        cloudMenu.addItem(.separator())
        let providerItem = cloudMenu.addItem(
            withTitle: state.provider == nil ? "Add provider" : "Add or change provider",
            action: nil, keyEquivalent: "")
        let providerMenu = NSMenu()
        for provider in providers {
            let item = providerMenu.addItem(withTitle: provider.menuTitle,
                                            action: #selector(setCloudKey(_:)),
                                            keyEquivalent: "")
            item.target = self
            item.representedObject = provider.id
            item.state = provider.id == state.provider ? .on : .off
            item.toolTip = "\(provider.summary)\n\nRomanian: \(provider.romanian)"
        }
        providerItem.submenu = providerMenu

        cloudMenu.addItem(.separator())
        let langHeading = cloudMenu.addItem(
            withTitle: "Which languages may leave this Mac",
            action: nil, keyEquivalent: "")
        langHeading.isEnabled = false
        for language in DictationLanguage.allCases {
            let item = cloudMenu.addItem(withTitle: language.name,
                                         action: #selector(toggleCloudLanguage(_:)),
                                         keyEquivalent: "")
            item.target = self
            item.representedObject = language.parakeetCode
            item.state = state.covers(language) ? .on : .off
            // Enabling a language with no usable key would be a switch whose
            // only effect is a failure at the moment of dictating.
            item.isEnabled = providers.contains { $0.has_key && (!$0.needs_confirm || $0.confirmed) }
        }

        cloudItem.submenu = cloudMenu
    }

    /// Ask for the key, in a secure field, and hand it straight to the keychain.
    ///
    /// Nothing else in this app sees the string: it goes from the text field
    /// into the child process's stdin, and the only copy that outlives the
    /// dialog is the one in the login keychain.
    @objc private func setCloudKey(_ sender: NSMenuItem) {
        defer { refreshMenuStateAsync() }
        guard let id = sender.representedObject as? String,
              let provider = CloudProvider.list().first(where: { $0.id == id })
        else { return }

        if provider.needs_confirm && !provider.confirmed && provider.has_key {
            confirmCloudRetention(provider)
            return
        }

        let alert = NSAlert()
        alert.messageText = provider.has_key
            ? "Replace the \(provider.label) key"
            : "Add your \(provider.label) key"
        alert.informativeText = """
            Create a key at \(provider.key_hint) and paste it below. \
            It is stored in your login keychain, never in a file.

            \(provider.summary)
            """
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")

        let field = NSSecureTextField(frame: NSRect(x: 0, y: 0, width: 320, height: 24))
        field.placeholderString = "paste key"
        alert.accessoryView = field
        alert.window.initialFirstResponder = field

        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        let key = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else { return }

        do {
            _ = try Runner.run(["cloud", "key", provider.id], stdin: key)
            _ = try? Runner.run(["cloud", "use", provider.id])
            lastDictationMessage = "\(provider.label) key saved"
            if provider.needs_confirm {
                // Re-read: the key is stored now, so the confirmation prompt
                // below is about a provider that can actually be used.
                if let fresh = CloudProvider.list().first(where: { $0.id == id }) {
                    confirmCloudRetention(fresh)
                }
            }
        } catch {
            presentCloudFailure(error.localizedDescription)
        }
    }

    /// Some providers keep their retention switch in a dashboard, where no API
    /// response can confirm it. Asking plainly is the only honest option, and
    /// the answer is recorded as the user's assertion rather than this app's.
    private func confirmCloudRetention(_ provider: CloudProvider) {
        defer { refreshMenuStateAsync() }
        let alert = NSAlert()
        alert.messageText = "Is zero data retention switched on?"
        alert.informativeText = """
            \(provider.summary)

            SpeeGuru cannot check this from here. Confirm only if you have \
            turned it on in your \(provider.label) account.
            """
        alert.addButton(withTitle: "It is on")
        alert.addButton(withTitle: "Not yet")
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        _ = try? Runner.run(["cloud", "confirm", provider.id])
    }

    /// Quantisation is measured, not assumed, so the menu can state the effect
    /// rather than the setting. int8 is smaller and faster than full precision
    /// with no observed change in output, which is why it is the default and
    /// why full precision is described as the cautious choice rather than the
    /// good one.
    private func precisionName(_ level: String) -> String {
        switch level {
        case "int8": return "Balanced · smaller and faster, same text (recommended)"
        case "int4": return "Lightest · least memory, accuracy not yet checked"
        default:     return "Full · most memory, no compression"
        }
    }

    /// Choosing a model that is not downloaded yet fetches it first, in the
    /// background, and applies the choice only once the weights are there. The
    /// alternative is a setting that names a model this Mac does not have, paid
    /// for by whoever dictates next.
    @objc private func selectLocalModel(_ sender: NSMenuItem) {
        defer { refreshMenuStateAsync() }
        selectModel(sender, for: .english)
    }

    @objc private func selectRomanianModel(_ sender: NSMenuItem) {
        defer { refreshMenuStateAsync() }
        selectModel(sender, for: .romanian)
    }

    private func selectModel(_ sender: NSMenuItem, for language: DictationLanguage) {
        guard let key = sender.representedObject as? String,
              let model = LocalModelState.read()?.models.first(where: { $0.key == key })
        else { return }
        guard model.on_disk else {
            startModelDownload(key: key, label: model.label, thenSelect: language)
            return
        }
        applyLocalModel(key, for: language)
    }

    private func applyLocalModel(_ key: String, for language: DictationLanguage) {
        let arguments = language == .romanian
            ? ["model", "--romanian", key, "--no-download"]
            : ["model", key, "--no-download"]
        do {
            _ = try Runner.run(arguments)
            // The warm model is now the wrong one. Releasing it costs a reload
            // on the next dictation and saves holding weights nothing will use.
            _ = try? Runner.run(["stop"])
            refreshMemoryAsync()
        } catch {
            presentCloudFailure(error.localizedDescription)
        }
    }

    @objc private func downloadLocalModel(_ sender: NSMenuItem) {
        guard let key = sender.representedObject as? String else { return }
        let label = key == "all"
            ? "every missing model"
            : LocalModelState.read()?.models.first { $0.key == key }?.label ?? key
        startModelDownload(key: key, label: label, thenSelect: nil)
    }

    /// Downloads run detached from the menu, so the app stays usable while
    /// gigabytes move. Progress is reported where it was started: the menu, on
    /// its next open, and the icon's tooltip in the meantime.
    private func startModelDownload(key: String, label: String,
                                    thenSelect language: DictationLanguage?) {
        guard modelDownload == nil else { return }
        modelDownload = (key, label, 0)
        lastModelMessage = nil
        showModelDownloadProgress(label: label, fraction: 0)
        modelDownloads.start(
            key: key,
            onProgress: { [weak self] fraction in
                guard let self, var state = self.modelDownload else { return }
                state.fraction = fraction
                self.modelDownload = state
                self.updateSetupWindow()
                self.showModelDownloadProgress(label: label, fraction: fraction)
            },
            onFinish: { [weak self] failure in
                guard let self else { return }
                self.modelDownload = nil
                self.refreshMenuStateAsync()
                self.modelDownloadMenuItem = nil
                self.refreshRuntimeHealth()
                self.clearModelDownloadProgress()
                if let failure {
                    self.lastModelMessage = "\(label): \(failure)"
                    self.presentCloudFailure(failure)
                    return
                }
                self.lastModelMessage = "\(label) downloaded"
                if let language { self.applyLocalModel(key, for: language) }
            })
    }

    private func modelDownloadStatusText(label: String, fraction: Double) -> String {
        String(format: "Downloading %@ · %.0f%%", label,
               min(1, max(0, fraction)) * 100)
    }

    private func showModelDownloadProgress(label: String, fraction: Double) {
        let status = modelDownloadStatusText(label: label, fraction: fraction)
        modelDownloadMenuItem?.title = status
        guard let button = statusItem.button else { return }
        button.imagePosition = .imageLeft
        button.title = String(format: " %.0f%%", min(1, max(0, fraction)) * 100)
        button.toolTip = status
        button.setAccessibilityLabel("SpeeGuru. \(status)")
    }

    private func clearModelDownloadProgress() {
        guard let button = statusItem.button else { return }
        button.title = ""
        button.imagePosition = .imageOnly
        button.toolTip = nil
        button.setAccessibilityLabel("SpeeGuru")
    }

    /// Deleting weights is reversible - they can be downloaded again - but it
    /// is measured in gigabytes and minutes, so it is asked about first.
    @objc private func removeLocalModel(_ sender: NSMenuItem) {
        defer { refreshMenuStateAsync() }
        guard let key = sender.representedObject as? String,
              let model = LocalModelState.read()?.models.first(where: { $0.key == key })
        else { return }
        let alert = NSAlert()
        alert.messageText = "Remove \(model.label)?"
        var detail = String(
            format: "This frees %.2f GB. The model can be downloaded again "
                  + "later, which costs %.2f GB of bandwidth and the time "
                  + "it takes.",
            model.disk_gb, model.download_gb)
        // The two the router falls back to come back on their own, which is
        // a different bargain from the one that sentence describes.
        if model.selected || model.romanian_selected || model.multilingual {
            detail += "\n\nThis is one the router falls back to, so it "
                    + "downloads again on the next dictation in that language."
        }
        alert.informativeText = detail
        alert.addButton(withTitle: "Remove")
        alert.addButton(withTitle: "Keep")
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        do {
            _ = try Runner.run(["model", "--remove", key])
            lastModelMessage = String(format: "%@ removed · %.2f GB freed",
                                      model.label, model.disk_gb)
            refreshMemoryAsync()
        } catch {
            presentCloudFailure(error.localizedDescription)
        }
    }

    @objc private func selectPrecision(_ sender: NSMenuItem) {
        defer { refreshMenuStateAsync() }
        guard let level = sender.representedObject as? String else { return }
        do {
            _ = try Runner.run(["model", "--precision", level])
            _ = try? Runner.run(["stop"])
            refreshMemoryAsync()
        } catch {
            presentCloudFailure(error.localizedDescription)
        }
    }

    @objc private func toggleCloudLanguage(_ sender: NSMenuItem) {
        defer { refreshMenuStateAsync() }
        guard let code = sender.representedObject as? String else { return }
        let turningOn = sender.state != .on
        do {
            _ = try Runner.run(["cloud", turningOn ? "enable" : "disable", code])
            if !turningOn && dictationEngine == .cloud && !CloudState.read().isReady {
                dictationEngine = .automatic
                UserDefaults.standard.set(dictationEngine.rawValue,
                                          forKey: DictationEngine.defaultsKey)
            }
        } catch {
            presentCloudFailure(error.localizedDescription)
        }
    }

    @objc private func toggleCloudAPI() {
        defer { refreshMenuStateAsync() }
        let turningOn = !CloudState.read().enabled
        do {
            _ = try Runner.run(["cloud", "toggle", turningOn ? "on" : "off"])
            if !turningOn && dictationEngine == .cloud {
                dictationEngine = .automatic
                UserDefaults.standard.set(dictationEngine.rawValue,
                                          forKey: DictationEngine.defaultsKey)
            }
        } catch {
            presentCloudFailure(error.localizedDescription)
        }
    }

    private func presentCloudFailure(_ message: String) {
        let alert = NSAlert()
        alert.messageText = "That did not work"
        alert.informativeText = message
        alert.addButton(withTitle: "OK")
        NSApp.activate(ignoringOtherApps: true)
        alert.runModal()
    }


    @objc private func transcribeFiles() {
        panel.presentFiles()
    }

    // MARK: - Recording a call

    /// macOS's window picker, opened by the live panel's screenshot button.
    private let windowScreenshot = WindowScreenshot()

    /// Built on first use so that a Mac that never records never loads
    /// ScreenCaptureKit, and held as `Any?` because the app's deployment target
    /// is older than the API that makes two tracks worth having.
    @available(macOS 15.0, *)
    private var callRecorder: CallRecorder {
        if let existing = callRecorderStorage as? CallRecorder { return existing }
        let made = CallRecorder(microphoneDeviceID: { CallMicrophones.selectedID() })
        made.onStateChange = { [weak self] state in
            self?.callRecorderState = state
            self?.updateStatusIcon()
            self?.updateLiveText(for: state)
            // A picture belongs to the recording it was asked for in.
            if state == .stopping || state == .idle { self?.windowScreenshot.cancel() }
        }
        made.onFinished = { [weak self] recording in
            guard let self else { return }
            self.lastRecordingMessage =
                "Saved \(recording.folder.lastPathComponent), "
                + "\(AppDelegate.clock(recording.duration)), "
                + (CallStorage.summary(for: recording.folder)?.microphoneOnly == true
                   ? "microphone only." : "two tracks.")
            self.updateStatusIcon()
            // Transcribing compacts first; otherwise compact on its own, so a
            // call never sits on disk as uncompressed WAV.
            if self.autoTranscribeCalls {
                self.transcribeFinishedCall(recording.folder)
            } else {
                Self.compactCalls(recording.folder)
            }
        }
        // Never a modal: it would pull the user out of the call app and freeze
        // the live panel. The indicator says it briefly; the menu keeps the
        // full message.
        made.onError = { [weak self] message in
            guard let self else { return }
            self.lastRecordingMessage = message
            self.updateStatusIcon()
            if message.hasPrefix("Recording incomplete") {
                self.showCallProblem("Recording incomplete",
                                     "Transcribe what was recorded from Call Recordings.")
            } else {
                self.showCallProblem("Call recording stopped", "Details are in the menu.")
            }
        }
        // The call keeps recording, so the same non-modal places, said once:
        // the user can still fix the microphone or note what they said.
        // Over the panel too, whose microphone button then keeps saying it.
        made.onWarning = { [weak self] message in
            self?.recordingHUD.showProblem("Microphone not recorded", message)
        }
        made.onMicrophoneChange = { [weak self, weak made] in
            guard let self, let made else { return }
            self.livePanel.setMicrophoneLost(made.isMicrophoneLost)
        }
        callRecorderStorage = made
        return made
    }

    /// Said in the call's own panel where it can be read there, and otherwise
    /// by the floating notice.
    private func showCallProblem(_ title: String, _ detail: String) {
        if livePanelOpen, livePanel.showProblem("\(title). \(detail)") { return }
        recordingHUD.showProblem(title, detail)
    }

    private static func clock(_ seconds: TimeInterval) -> String {
        let whole = Int(seconds.rounded())
        return String(format: "%d:%02d", whole / 60, whole % 60)
    }

    /// The recorder and dictation both want the microphone, and dictation also
    /// wants the field the user is typing into. Running them together would
    /// mean one session quietly degrading the other, so each refuses while the
    /// other holds it.
    private var callRecordingActive: Bool {
        if #available(macOS 15.0, *), let recorder = callRecorderStorage as? CallRecorder {
            return recorder.state != .idle
        }
        return callRecorderState != .idle
    }


    @objc private func startMicrophoneRecording() {
        guard #available(macOS 15.0, *), !callRecordingActive else { return }
        startRecording(microphoneOnly: true)
    }

    @objc private func toggleCallRecording() {
        guard #available(macOS 15.0, *) else { return }
        if callRecordingActive {
            callRecorder.stop()
            return
        }
        startRecording(microphoneOnly: false)
    }

    @available(macOS 15.0, *)
    private func startRecording(microphoneOnly: Bool) {
        guard dictation.state == .idle, !pendingStart, !delivering else {
            lastRecordingMessage = "Finish dictating first: both need the microphone."
            recordingHUD.showFailure(lastRecordingMessage!)
            return
        }
        if let missing = CallRecorder.missingPermission() {
            lastRecordingMessage = missing
            showSetup()
            return
        }
        if let problem = CallMicrophones.selectionProblem() {
            lastRecordingMessage = problem
            recordingHUD.showFailure(problem)
            return
        }
        lastRecordingMessage = nil
        callRecorder.start(microphoneOnly: microphoneOnly)
    }

    @objc private func requestRecordingPermissions() {
        guard #available(macOS 15.0, *) else { return }
        CallRecorder.requestPermissions { [weak self] granted in
            guard let self else { return }
            self.lastRecordingMessage = granted
                ? "Permissions granted. Ready to record."
                : "Still missing a permission. Turn SpeeGuru on in System Settings > "
                  + "Privacy & Security > Screen & System Audio Recording and Microphone, "
                  + "then quit and reopen SpeeGuru."
        }
    }

    @objc private func openRecordingsFolder() {
        let folder = CallStorage.root
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        NSWorkspace.shared.open(folder)
    }

    @objc private func openCallRecording(_ sender: NSMenuItem) {
        guard let folder = sender.representedObject as? URL else { return }
        guard let recording = safeCallRecording(at: folder) else { return }
        NSWorkspace.shared.open(recording.folder.resolvingSymlinksInPath().standardizedFileURL)
    }

    @objc private func transcribeCallRecording(_ sender: NSMenuItem) {
        guard let folder = sender.representedObject as? URL,
              let recording = safeCallRecording(at: folder) else { return }
        // Auto, not the dictation language: a call has two people who may not
        // speak the same language, and a Romanian-only model garbles English.
        panel.presentCall(recording, language: "auto", engine: dictationEngine)
    }

    @objc private func batchTranscribeCalls() {
        panel.presentCalls()
    }

    @objc private func renameCallRecording(_ sender: NSMenuItem) {
        guard let folder = sender.representedObject as? URL,
              let recording = safeCallRecording(at: folder) else { return }
        guard !transcribingCalls.contains(recording.folder),
              !panel.isTranscribingCall(recording.folder) else {
            recordingHUD.showFailure("That call is being transcribed. Rename it when it finishes.")
            return
        }
        let alert = NSAlert()
        alert.messageText = "Name this call"
        alert.informativeText = "The name shows in Call Recordings and titles transcripts made "
            + "from now on. Leave it empty to go back to the date.\n"
            + "A name like \"Robin & Alma\" also names the speakers: you first, then the other person."
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 280, height: 24))
        field.stringValue = recording.name ?? ""
        field.placeholderString = recording.dateLabel
        alert.accessoryView = field
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
        alert.window.initialFirstResponder = field
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        do {
            try CallStorage.rename(recording.folder, to: field.stringValue)
            // "Robin & Alma" names the speakers too. The window relabels the
            // call it shows; any other call's saved transcript is relabelled
            // now, so its next open is right.
            if !panel.callRenamed(recording.folder) { relabelSpeakers(recording) }
        } catch CallStorage.RenameError.busy {
            recordingHUD.showFailure("That recording is being compressed. Rename it in a minute.")
        } catch {
            recordingHUD.showFailure("That recording could not be renamed.")
        }
    }

    /// Re-apply a renamed call's name to its saved split transcript, out of
    /// sight. A call with no split transcript is refused by the backend, and
    /// that is fine: the rename itself is done and never undone by this.
    private func relabelSpeakers(_ recording: StoredCallRecording) {
        var arguments = ["call-speakers", recording.folder.path, "--json"]
        if !recording.complete { arguments.append("--allow-incomplete") }
        // Rewriting the transcript files: no rename or Trash meanwhile.
        transcribingCalls.insert(recording.folder)
        DispatchQueue.global(qos: .utility).async {
            _ = try? Runner.run(arguments)
            DispatchQueue.main.async { [weak self] in
                self?.transcribingCalls.remove(recording.folder)
            }
        }
    }

    @objc private func trashCallRecording(_ sender: NSMenuItem) {
        guard let folder = sender.representedObject as? URL,
              let recording = safeCallRecording(at: folder) else { return }
        guard !transcribingCalls.contains(recording.folder),
              !panel.isTranscribingCall(recording.folder) else {
            recordingHUD.showFailure("That call is still being transcribed. Try again when it finishes.")
            return
        }
        let alert = NSAlert()
        alert.messageText = "Move this recording to the Trash?"
        alert.informativeText = "\(recording.menuTitle). Its saved transcript, if any, is kept."
        alert.addButton(withTitle: "Move to Trash")
        alert.addButton(withTitle: "Cancel")
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        NSWorkspace.shared.recycle([recording.folder]) { [weak self] _, error in
            guard error != nil else { return }
            DispatchQueue.main.async {
                self?.recordingHUD.showFailure("That recording could not be moved to the Trash.")
            }
        }
    }

    // MARK: Transcribing a call when it stops

    private static let autoTranscribeKey = "TranscribeCallsWhenStopped"
    /// On unless turned off: a transcript nobody has to go looking for.
    private var autoTranscribeCalls: Bool {
        get { UserDefaults.standard.object(forKey: Self.autoTranscribeKey) as? Bool ?? true }
        set { UserDefaults.standard.set(newValue, forKey: Self.autoTranscribeKey) }
    }

    @objc private func toggleAutoTranscribe() {
        autoTranscribeCalls.toggle()
    }

    /// Store finished calls as lossless FLAC: one folder, or every one when nil.
    /// Never touches a call still recording, which has no manifest yet.
    static func compactCalls(_ folder: URL?) {
        DispatchQueue.global(qos: .background).async {
            _ = try? Runner.run(["compact-calls"] + (folder.map { [$0.path] } ?? []))
        }
    }

    /// Calls whose transcript is being written now; not to be trashed meanwhile.
    private var transcribingCalls: Set<URL> = []

    /// Transcribe a call the moment it stops, and say so in the live panel,
    /// which then offers Open and Copy. Always local, even when dictation uses
    /// the cloud: sending a whole call away is something to choose per call,
    /// from the transcript window. Runs in its own process, so dictation keeps
    /// the warm model and is not queued behind an hour of audio.
    private func transcribeFinishedCall(_ folder: URL) {
        guard let recording = safeCallRecording(at: folder), recording.complete else { return }
        transcribingCalls.insert(recording.folder)
        let minutes = max(1, Int((recording.duration / 60).rounded()))
        let token = livePanel.beginPostCall(minutes: minutes)
        let arguments = ["call", recording.folder.path, "--json",
                         "--label=" + recording.transcriptLabel, "--language", "auto",
                         "--engine", "parakeet", "--fallback-apple", "--no-daemon"]
        DispatchQueue.global(qos: .utility).async {
            let result = Result<TranscriptResult, Error> {
                try Runner.transcribe(arguments) { [weak self] progress in
                    self?.livePanel.showPostCallProgress(progress, token: token)
                    // The same call opened in the window waits for this run.
                    self?.panel.showProgress(progress, of: recording.folder.path)
                }
            }
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.transcribingCalls.remove(recording.folder)
                switch result {
                case .success(let r):
                    self.livePanel.showTranscriptReady(r.displayText, saved: r.saved != nil,
                                                       token: token) { [weak self] in
                        self?.panel.presentCall(recording, language: "auto", engine: .automatic,
                                                result: r)
                    }
                case .failure(let error):
                    let reason = error.localizedDescription
                        .split(whereSeparator: \.isNewline).last.map(String.init)
                        ?? "Transcription failed."
                    self.livePanel.showTranscriptFailed(String(reason.prefix(140)),
                                                        token: token) { [weak self] in
                        self?.panel.presentCall(recording, language: "auto", engine: .automatic)
                    }
                }
            }
        }
    }

    private func safeCallRecording(at folder: URL) -> StoredCallRecording? {
        let resolvedFolder = folder.resolvingSymlinksInPath().standardizedFileURL
        let resolvedRoot = CallStorage.root.resolvingSymlinksInPath().standardizedFileURL
        guard resolvedFolder.deletingLastPathComponent() == resolvedRoot,
              let recording = CallStorage.summary(for: folder) else { return nil }
        return recording
    }

    // MARK: Live text while a call records

    @available(macOS 15.0, *)
    private func updateLiveText(for state: CallRecorderState) {
        switch state {
        case .starting, .recording:
            if liveTextEnabled {
                if liveTranscriber == nil { startLiveText() }
            } else if !livePanelOpen || finishingTranscriber != nil {
                // Also when the last call's live helper is still printing:
                // the new recording takes the panel over.
                startRecordingPanel()
            }
        case .stopping, .idle:
            stopLiveText()
        }
    }

    /// True from the start of a call's live text until its panel is finished.
    private var livePanelOpen = false

    /// When the current recording started, for a panel's clock.
    @available(macOS 15.0, *)
    private var recordingStartedAt: Date {
        Date().addingTimeInterval(-callRecorder.elapsed)
    }

    @available(macOS 15.0, *)
    private func startLiveText(keepClosed: Bool = false) {
        // A new call takes the panel even if the last one is still finishing;
        // that one's late words and exit are ignored from here on.
        finishingTranscriber = nil
        livePanelOpen = true
        let microphoneOnly = callRecorder.isMicrophoneOnly
        livePanel.begin(hint: ShortcutStore.binding(for: .callRecording).display
                        + (microphoneOnly ? " stops" : " stops · headphones keep Me and Other apart"),
                        speakerLabels: !microphoneOnly, startedAt: recordingStartedAt,
                        keepClosed: keepClosed)
        wirePanelControls()
        attachLiveTranscriber()
    }

    /// Start the live model and feed it both tracks. Its process is the
    /// model: stopping it (closing its input) unloads the model and frees
    /// its memory.
    @available(macOS 15.0, *)
    private func attachLiveTranscriber() {
        let transcriber = LiveCallTranscriber()
        // Only the transcriber that owns the panel may write to it.
        transcriber.onReady = { [weak self, weak transcriber] _ in
            guard let self, self.liveOwns(transcriber) else { return }
            self.livePanel.ready()
        }
        transcriber.onUpdate = { [weak self, weak transcriber] update in
            guard let self, self.liveOwns(transcriber) else { return }
            self.livePanel.apply(update)
        }
        transcriber.onError = { [weak self, weak transcriber] message in
            guard let self, self.liveOwns(transcriber) else { return }
            let title = "Live text stopped"
            self.showCallProblem(title, message.hasPrefix(title + ": ")
                ? String(message.dropFirst(title.count + 2)) : message)
        }
        transcriber.onLevel = { [weak self] level in self?.livePanel.updateLevel(level) }
        transcriber.onExit = { [weak self, weak transcriber] in
            guard let self, let transcriber else { return }
            if self.liveTranscriber === transcriber {
                // Ended on its own mid-call: its last message stays on screen,
                // and the panel finishes when the recording does.
                self.liveTranscriber = nil
            } else if self.finishingTranscriber === transcriber {
                // Ended because the recording did: every word has arrived.
                self.finishingTranscriber = nil
                self.livePanelOpen = false
                self.livePanel.finish()
            }
        }
        do {
            try transcriber.start()
        } catch {
            showCallProblem("Live text could not start", error.localizedDescription)
            return
        }
        liveTranscriber = transcriber
        callRecorder.setLiveTap { [weak transcriber] pcm, isMic in
            transcriber?.feed(pcm, isMic: isMic)
        }
    }

    /// Live text off: the panel says it is recording, with a level meter fed by
    /// a few multiplications per buffer and no speech model at all.
    @available(macOS 15.0, *)
    private func startRecordingPanel(keepClosed: Bool = false) {
        finishingTranscriber = nil
        livePanelOpen = true
        let microphoneOnly = callRecorder.isMicrophoneOnly
        livePanel.begin(hint: ShortcutStore.binding(for: .callRecording).display + " stops",
                        liveText: false, speakerLabels: !microphoneOnly,
                        startedAt: recordingStartedAt, keepClosed: keepClosed)
        wirePanelControls()
        attachLevelProbe()
    }

    /// The meter alone: a few multiplications per buffer, no model.
    @available(macOS 15.0, *)
    private func attachLevelProbe() {
        let probe = RecordingLevelProbe()
        probe.onLevel = { [weak self] level in self?.livePanel.updateLevel(level) }
        callRecorder.setLiveTap { pcm, isMic in
            if isMic { probe.feed(pcm) }
        }
    }

    private func liveOwns(_ transcriber: LiveCallTranscriber?) -> Bool {
        guard let transcriber else { return false }
        return transcriber === liveTranscriber || transcriber === finishingTranscriber
    }

    private func stopLiveText(hideNow: Bool = false) {
        if #available(macOS 15.0, *), let recorder = callRecorderStorage as? CallRecorder {
            recorder.setLiveTap(nil)
        }
        guard livePanelOpen else { return }
        if hideNow {
            livePanelOpen = false
            liveTranscriber?.stop()
            liveTranscriber = nil
            finishingTranscriber = nil
            livePanel.hide()
            return
        }
        livePanel.stopRecording()
        if let transcriber = liveTranscriber {
            // The panel finishes in `onExit`, once the helper has printed its
            // last words. The transcriber stops itself if that takes too long.
            liveTranscriber = nil
            finishingTranscriber = transcriber
            transcriber.stop()
        } else if finishingTranscriber == nil {
            livePanelOpen = false
            livePanel.finish()
        }
    }

    @objc private func reopenLiveTranscript() {
        guard livePanelOpen else { return }
        livePanel.reopen()
    }

    @objc private func toggleLiveText() {
        setLiveText(!liveTextEnabled)
    }

    /// The panel's checkboxes act on the recording in progress.
    @available(macOS 15.0, *)
    private func wirePanelControls() {
        livePanel.onLiveTextChange = { [weak self] on in self?.setLiveText(on) }
        livePanel.onMicrophoneOnlyChange = { [weak self] on in
            guard let self else { return }
            self.callRecorder.setSystemAudioPaused(on)
            self.livePanel.setMicrophoneOnly(self.callRecorder.isSystemAudioPaused, switchable: true)
        }
        // The recorder has the last word: it can refuse.
        livePanel.onMuteChange = { [weak self] on in
            guard let self else { return }
            self.callRecorder.setMicrophoneMuted(on)
            self.livePanel.setMuted(self.callRecorder.isMicrophoneMuted)
            self.updateStatusIcon()
        }
        livePanel.onScreenshot = { [weak self] in self?.takeScreenshot() }
        let startedMicrophoneOnly = callRecorder.isMicrophoneOnly
        livePanel.setMicrophoneOnly(startedMicrophoneOnly || callRecorder.isSystemAudioPaused,
                                    switchable: !startedMicrophoneOnly)
        livePanel.setMuted(callRecorder.isMicrophoneMuted)
        livePanel.setMicrophoneLost(callRecorder.isMicrophoneLost)
    }

    /// A picture of the window the user clicks, into the folder of the call
    /// being recorded. Cancelling it needs no message.
    @available(macOS 15.0, *)
    private func takeScreenshot() {
        guard !windowScreenshot.isOpen, let shot = callRecorder.beginScreenshot() else { return }
        windowScreenshot.take(to: shot.file) { [weak self] result in
            guard let self else { return }
            do {
                guard let moment = try result.get() else { return }
                guard let saved = try self.callRecorder.addScreenshot(
                    shot.file, session: shot.session, at: moment) else {
                    // The recording ended first.
                    try? FileManager.default.removeItem(at: shot.file)
                    return
                }
                let path = saved.file.deletingLastPathComponent().resolvingSymlinksInPath()
                    .appendingPathComponent(saved.file.lastPathComponent).path
                self.livePanel.addScreenshot("[Screenshot \(saved.stamp): \(path)]")
                self.livePanel.showScreenshotSaved()
            } catch {
                try? FileManager.default.removeItem(at: shot.file)
                // Not the panel's note, which live words cover.
                self.recordingHUD.showProblem("Screenshot not taken", error.localizedDescription)
            }
        }
    }

    /// Live text on or off, from the panel or the menu. Remembered for the
    /// next recording, and applied to this one in place: off stops the live
    /// model's process, which unloads the model; on starts it again.
    private func setLiveText(_ on: Bool) {
        liveTextEnabled = on
        guard #available(macOS 15.0, *), let recorder = callRecorderStorage as? CallRecorder,
              recorder.state == .starting || recorder.state == .recording,
              livePanelOpen else { return }
        if on {
            guard liveTranscriber == nil else { return }
            livePanel.setLiveTextMode(true)
            attachLiveTranscriber()
        } else {
            if let transcriber = liveTranscriber {
                // Neither live nor finishing: its last words and its exit
                // are ignored. Closing its input ends the process.
                liveTranscriber = nil
                transcriber.stop()
            }
            livePanel.setLiveTextMode(false)
            attachLevelProbe()
        }
    }

    /// The icon is the only thing on screen while a call records with the panel
    /// closed, so it says so, and that the microphone is muted.
    private func updateStatusIcon() {
        guard let button = statusItem?.button else { return }
        let active = callRecordingActive
        var muted = false
        if #available(macOS 15.0, *), let recorder = callRecorderStorage as? CallRecorder {
            muted = recorder.isMicrophoneMuted
        }
        button.image = NSImage(
            systemSymbolName: muted ? "mic.slash.circle" : active ? "record.circle" : "waveform.circle",
            accessibilityDescription: muted ? "SpeeGuru, recording a call, your microphone is muted"
                : active ? "SpeeGuru, recording a call" : "SpeeGuru")
        button.image?.isTemplate = true
    }

    /// Vocabulary, the rule pass and the optional local model, in one place.
    private func addTidySection(to menu: NSMenu) {
        let state = menuTidy
        let item = menu.addItem(withTitle: "Clean-up & Vocabulary", action: nil, keyEquivalent: "")
        item.image = NSImage(systemSymbolName: "wand.and.stars", accessibilityDescription: nil)
        let sub = NSMenu()
        sub.autoenablesItems = false

        func toggle(_ title: String, _ key: String, _ on: Bool, enabled: Bool = true) {
            let row = sub.addItem(withTitle: title, action: #selector(toggleTidySetting(_:)),
                                  keyEquivalent: "")
            row.target = self
            row.representedObject = [key, on ? "off" : "on"]
            row.state = on ? .on : .off
            row.isEnabled = enabled
        }

        toggle("Remove fillers and doubled words, fix ș/ț", "rules", state?.rules ?? true)
        let words = (state?.terms ?? 0) + (state?.corrections ?? 0)
        let vocabulary = sub.addItem(withTitle: words > 0 ? "Edit Vocabulary… (\(words))"
                                                          : "Edit Vocabulary…",
                                     action: #selector(editVocabulary), keyEquivalent: "")
        vocabulary.target = self
        vocabulary.toolTip = "Names and terms spelled your way, and corrections for words "
            + "that are misheard. Used for dictation, notes, files and calls."

        sub.addItem(.separator())
        let heading = sub.addItem(withTitle: "Local AI model", action: nil, keyEquivalent: "")
        heading.isEnabled = false
        if tidyInstalling {
            let busy = sub.addItem(withTitle: "Working on the AI model…", action: nil,
                                   keyEquivalent: "")
            busy.isEnabled = false
        } else if state?.ready == true {
            toggle("Summarise calls", "summaries", state?.summaries ?? true)
            toggle("AI clean-up of call transcripts (slower)", "ai_calls", state?.ai_calls ?? false)
            toggle("AI clean-up of voice notes and files", "ai_notes", state?.ai_notes ?? false)
            let remove = sub.addItem(withTitle: "Remove AI Model…",
                                     action: #selector(removeTidyModel), keyEquivalent: "")
            remove.target = self
            if let model = state?.model { remove.toolTip = model }
        } else {
            let get = sub.addItem(withTitle: "Download AI Model for Summaries & Clean-up…",
                                  action: #selector(installTidyModel), keyEquivalent: "")
            get.target = self
            get.toolTip = "About 5 GB, once. Runs on this Mac; nothing is sent anywhere."
        }
        item.submenu = sub
    }

    @objc private func toggleTidySetting(_ sender: NSMenuItem) {
        defer { refreshMenuStateAsync() }
        guard let pair = sender.representedObject as? [String], pair.count == 2 else { return }
        do { _ = try Runner.run(["tidy", "set", pair[0], pair[1]]) }
        catch { recordingHUD.showFailure("That setting could not be changed.") }
    }

    @objc private func editVocabulary() {
        defer { refreshMenuStateAsync() }
        guard let data = try? Runner.run(["tidy", "vocabulary"]),
              let path = String(data: data, encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines),
              !path.isEmpty else {
            recordingHUD.showFailure("The vocabulary file could not be created.")
            return
        }
        NSWorkspace.shared.open(URL(fileURLWithPath: path))
    }

    @objc private func installTidyModel() {
        let alert = NSAlert()
        alert.messageText = "Download the local AI model?"
        alert.informativeText = "About 5 GB, once, then everything runs on this Mac. It writes "
            + "call summaries and can clean up transcripts. Dictation is not affected."
        alert.addButton(withTitle: "Download")
        alert.addButton(withTitle: "Cancel")
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        tidyInstalling = true
        DispatchQueue.global(qos: .utility).async { [weak self] in
            var failure: String?
            do { _ = try Runner.run(["tidy", "install"]) }
            catch { failure = error.localizedDescription }
            DispatchQueue.main.async {
                guard let self else { return }
                self.tidyInstalling = false
                self.refreshMenuStateAsync()
                if let failure {
                    self.lastDictationMessage = "AI model: " + failure
                    self.recordingHUD.showFailure("The AI model could not be downloaded. Details are in the menu.")
                } else {
                    self.recordingHUD.showNotice("AI model ready", "Calls will now be summarised.")
                }
            }
        }
    }

    @objc private func removeTidyModel() {
        let alert = NSAlert()
        alert.messageText = "Remove the local AI model?"
        alert.informativeText = "Frees about 5 GB. Summaries and AI clean-up stop until it is "
            + "downloaded again. Transcripts already written keep their summaries."
        alert.addButton(withTitle: "Remove")
        alert.addButton(withTitle: "Cancel")
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        tidyInstalling = true       // the menu offers neither download nor removal meanwhile
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let removed = (try? Runner.run(["tidy", "remove"])) != nil
            DispatchQueue.main.async {
                guard let self else { return }
                self.tidyInstalling = false
                self.refreshMenuStateAsync()
                if !removed {
                    self.recordingHUD.showFailure("The AI model could not be removed.")
                }
            }
        }
    }

    // MARK: Your voice

    /// Forget the voice split calls label as Me, so the next calls teach it
    /// again. Offered only once there is a voice to forget. This menu enables
    /// items by their action, so an item with nothing to do gets none.
    private func addVoiceProfileItem(to menu: NSMenu) {
        let profile = cachedVoiceProfile
        let known = profile?.known == true
        let item = menu.addItem(withTitle: "Forget My Voice…",
                                action: known ? #selector(forgetVoiceProfile) : nil,
                                keyEquivalent: "")
        item.target = self
        item.isEnabled = known
        if known {
            let calls = profile?.calls ?? 0
            let from = calls > 0 ? "from \(calls) call\(calls == 1 ? "" : "s")" : "from your calls"
            item.toolTip = "SpeeGuru learned your voice \(from). "
                + "Forget it to let it learn again from your next calls."
        } else {
            item.toolTip = "SpeeGuru learns your voice from your calls, to label you Me. "
                + "There is nothing to forget yet."
        }
    }

    @objc private func forgetVoiceProfile() {
        let alert = NSAlert()
        alert.messageText = "Forget your voice?"
        alert.informativeText = "Calls already transcribed keep their labels. "
            + "Your next calls teach it again."
        alert.addButton(withTitle: "Forget")
        alert.addButton(withTitle: "Cancel")
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        // Gone from the menu at once; the refresh below confirms either way.
        cachedVoiceProfile = nil
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let forgotten = (try? Runner.run(["voice-profile", "--reset", "--json"])) != nil
            DispatchQueue.main.async {
                guard let self else { return }
                self.refreshMenuStateAsync()
                if !forgotten {
                    self.recordingHUD.showFailure("Your voice could not be forgotten.")
                }
            }
        }
    }

    // MARK: Speaker naming

    /// Who is speaking in Transcribe Event, by name: off, Gemma on this Mac,
    /// or Claude with the user's own key. Laid out like Clean-up & Vocabulary:
    /// the choice, then the local model, then the key, each read from
    /// `wa_voice.py naming status --json` rather than remembered here.
    private func addSpeakerNamingSection(to menu: NSMenu) {
        let naming = SpeakerNaming.shared
        let status = naming.status
        let item = menu.addItem(withTitle: "Speaker Naming", action: nil, keyEquivalent: "")
        item.image = NSImage(systemSymbolName: "person.2.wave.2", accessibilityDescription: nil)
        let sub = NSMenu()
        sub.autoenablesItems = false
        namingInstallMenuItem = nil

        for engine in NamingEngine.allCases {
            let row = sub.addItem(withTitle: engine.menuTitle,
                                  action: #selector(selectSpeakerNaming(_:)), keyEquivalent: "")
            row.target = self
            row.representedObject = engine.rawValue
            row.state = engine == status?.namingEngine ? .on : .off
            row.isEnabled = status != nil && !naming.busy && !(engine == .local && naming.installing)
            switch engine {
            case .off:
                row.toolTip = "Speakers are told apart and labelled Speaker 1, Speaker 2."
            case .local:
                row.toolTip = status?.local.installed == true
                    ? "Names from the agenda, found on this Mac. Nothing leaves it."
                    : "Installs the local model first, \(naming.sizeNote)."
            case .cloud:
                row.toolTip = "The transcript text is sent to Anthropic with your key. The audio stays on this Mac."
            }
        }
        let summary: String
        if let status {
            switch status.namingEngine {
            case .off:   summary = "Speakers stay Speaker 1, Speaker 2"
            case .local: summary = "Names from the agenda · nothing leaves this Mac"
            case .cloud: summary = "Transcript text is sent to Anthropic · audio stays here"
            }
        } else {
            summary = naming.problem.map { "Not available · " + $0 } ?? "Checking…"
        }
        let summaryRow = sub.addItem(withTitle: summary, action: nil, keyEquivalent: "")
        summaryRow.isEnabled = false

        sub.addItem(.separator())
        let localHeading = sub.addItem(withTitle: "Local model (Gemma)", action: nil, keyEquivalent: "")
        localHeading.isEnabled = false
        if naming.installing {
            let busy = sub.addItem(withTitle: namingInstallText, action: nil, keyEquivalent: "")
            busy.isEnabled = false
            namingInstallMenuItem = busy
        } else if status?.local.installed == true {
            let remove = sub.addItem(withTitle: "Remove Local Model…",
                                     action: #selector(removeNamingModel), keyEquivalent: "")
            remove.target = self
            remove.isEnabled = !naming.busy
            remove.toolTip = [status?.local.model, status?.local.path].compactMap { $0 }.joined(separator: "\n")
        } else {
            let fromLMStudio = status?.reusableCopy != nil
            let install = sub.addItem(withTitle: fromLMStudio ? "Install Local Model from LM Studio…"
                                                              : "Install Local Model… (\(naming.sizeNote))",
                                      action: #selector(installNamingModel), keyEquivalent: "")
            install.target = self
            install.isEnabled = status != nil && !naming.busy
            install.toolTip = status?.reusableCopy.map { "Reuses " + ($0 as NSString).abbreviatingWithTildeInPath }
                ?? "Downloaded once, then runs on this Mac; nothing is sent anywhere."
        }

        sub.addItem(.separator())
        let keyHeading = sub.addItem(withTitle: "Cloud (Claude)", action: nil, keyEquivalent: "")
        keyHeading.isEnabled = false
        let hasKey = status?.cloud.key == true
        let enter = sub.addItem(withTitle: hasKey ? "Replace Anthropic Key…" : "Enter Anthropic Key…",
                                action: #selector(enterAnthropicKey), keyEquivalent: "")
        enter.target = self
        enter.isEnabled = status != nil && !naming.busy
        if hasKey, let model = status?.cloud.model { enter.toolTip = "Names found by \(model)" }
        let forget = sub.addItem(withTitle: "Forget Key", action: #selector(forgetAnthropicKey),
                                 keyEquivalent: "")
        forget.target = self
        forget.isEnabled = hasKey && !naming.busy
        forget.toolTip = "Removes the key from your login keychain."
        if let message = naming.lastMessage ?? naming.installFailure.map({ "Install failed: " + $0 }) {
            let row = sub.addItem(withTitle: message, action: nil, keyEquivalent: "")
            row.isEnabled = false
        }
        item.submenu = sub
    }

    private var namingInstallText: String {
        let naming = SpeakerNaming.shared
        let percent = naming.installFraction.map { String(format: " · %.0f%%", $0 * 100) } ?? ""
        return "Installing the local model\(percent)"
    }

    @objc private func selectSpeakerNaming(_ sender: NSMenuItem) {
        guard let raw = sender.representedObject as? String,
              let engine = NamingEngine(rawValue: raw),
              let status = SpeakerNaming.shared.status else { return }
        // Neither non-local choice is allowed to name an engine that cannot
        // run: Local installs first, Cloud asks for the key first.
        switch engine {
        case .local where !status.local.installed:
            confirmNamingInstall(thenUse: .local)
        case .cloud where !status.cloud.key:
            askAnthropicKey(thenUse: .cloud)
        default:
            SpeakerNaming.shared.use(engine) { [weak self] failure in
                if let failure { self?.presentCloudFailure(failure) }
            }
        }
    }

    @objc private func installNamingModel() {
        confirmNamingInstall(thenUse: nil)
    }

    private func confirmNamingInstall(thenUse engine: NamingEngine?) {
        let naming = SpeakerNaming.shared
        let alert = NSAlert()
        alert.messageText = "Install the local naming model?"
        if let copy = naming.status?.reusableCopy {
            alert.informativeText = "LM Studio already has it at "
                + (copy as NSString).abbreviatingWithTildeInPath
                + ". SpeeGuru reuses that copy instead of downloading \(naming.sizeNote) again. "
                + "Speakers are then named on this Mac; nothing is sent anywhere."
        } else {
            alert.informativeText = "Gemma, \(naming.sizeNote), once. Then speakers are named on this Mac "
                + "from the agenda; nothing is sent anywhere. Dictation is not affected."
        }
        alert.addButton(withTitle: naming.status?.reusableCopy != nil ? "Install" : "Download")
        alert.addButton(withTitle: "Cancel")
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        naming.install(thenUse: engine) { [weak self] failure in
            guard let self else { return }
            if let failure {
                self.lastDictationMessage = "Speaker naming model: " + failure
                self.recordingHUD.showProblem("Not installed",
                                              "The naming model could not be installed. Details are in the menu.")
            } else {
                self.recordingHUD.showNotice("Naming model ready", "Speakers can now be named on this Mac.")
            }
        }
    }

    @objc private func removeNamingModel() {
        let alert = NSAlert()
        alert.messageText = "Remove the local naming model?"
        alert.informativeText = "Speaker naming on this Mac stops until it is installed again. "
            + "Transcripts already written keep their names."
        alert.addButton(withTitle: "Remove")
        alert.addButton(withTitle: "Cancel")
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        SpeakerNaming.shared.removeLocal { [weak self] failure in
            if let failure { self?.presentCloudFailure(failure) }
        }
    }

    @objc private func enterAnthropicKey() {
        askAnthropicKey(thenUse: nil)
    }

    /// The same dialog as a Cloud API key: a secure field, straight to the
    /// keychain through the helper's stdin, never onto a command line.
    private func askAnthropicKey(thenUse engine: NamingEngine?) {
        let naming = SpeakerNaming.shared
        let alert = NSAlert()
        alert.messageText = naming.status?.cloud.key == true
            ? "Replace the Anthropic key"
            : "Add your Anthropic key"
        alert.informativeText = """
            Create a key at console.anthropic.com and paste it below. \
            It is stored in your login keychain, never in a file.

            With Cloud naming, the transcript text of each event is sent to \
            Anthropic to find the names. The audio stays on this Mac.
            """
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")

        let field = NSSecureTextField(frame: NSRect(x: 0, y: 0, width: 320, height: 24))
        field.placeholderString = "paste key"
        alert.accessoryView = field
        alert.window.initialFirstResponder = field

        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        let key = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else { return }
        naming.saveKey(key) { [weak self] failure in
            if let failure {
                self?.presentCloudFailure(failure)
                return
            }
            if let engine { naming.use(engine) }
        }
    }

    @objc private func forgetAnthropicKey() {
        let alert = NSAlert()
        alert.messageText = "Forget the Anthropic key?"
        alert.informativeText = "It is removed from your login keychain. Cloud naming stops "
            + "until a key is added again."
        alert.addButton(withTitle: "Forget")
        alert.addButton(withTitle: "Cancel")
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        SpeakerNaming.shared.forgetKey { [weak self] failure in
            if let failure { self?.presentCloudFailure(failure) }
        }
    }

    /// The install's progress in the open menu, and on the icon while it runs,
    /// as a model download shows it.
    private func speakerNamingChanged() {
        let naming = SpeakerNaming.shared
        namingInstallMenuItem?.title = namingInstallText
        guard modelDownload == nil, let button = statusItem?.button else { return }
        if naming.installing {
            let percent = String(format: " %.0f%%", (naming.installFraction ?? 0) * 100)
            button.imagePosition = .imageLeft
            button.title = percent
            button.toolTip = namingInstallText
        } else if button.toolTip == namingInstallText || button.toolTip?.hasPrefix("Installing the local model") == true {
            clearModelDownloadProgress()
        }
    }

    // MARK: Transcribe Event

    /// The Files row says how a running event is getting on, or that one is
    /// waiting to be looked at, so the menu stays at six rows.
    private var transcribeFilesTitle: String {
        let job = EventJob.shared
        switch job.phase {
        case .running:
            let percent = job.overallFraction.map { String(format: " %.0f%%", $0 * 100) } ?? ""
            return "Transcribe Files…  ·  Event\(percent)"
        case .finished where !job.outcomeSeen:
            return "Transcribe Files…  ·  Event ready"
        case .failed where !job.outcomeSeen:
            return "Transcribe Files…  ·  Event failed"
        default:
            return "Transcribe Files…"
        }
    }

    /// An event that ends while its window is closed is announced once.
    private func eventJobChanged() {
        let job = EventJob.shared
        switch job.phase {
        case .running, .idle, .cancelled:
            eventOutcomeAnnounced = false
        case .finished(let result):
            guard !job.outcomeSeen, !eventOutcomeAnnounced, !panel.isShowingEvent else { return }
            eventOutcomeAnnounced = true
            recordingHUD.showNotice("Event transcript ready",
                                    "\(result.title) · open it from Transcribe Files.")
        case .failed:
            guard !job.outcomeSeen, !eventOutcomeAnnounced, !panel.isShowingEvent else { return }
            eventOutcomeAnnounced = true
            recordingHUD.showProblem("Event not transcribed", "Open Transcribe Files to see why and try again.")
        }
    }

    /// What happens to a transcript after it is read.
    ///
    /// Dictation has its own switch and a daily log. A voice note or file is a document somebody
    /// asked to transcribe; dictation is transient input into another app.
    private func addHistorySection(to menu: NSMenu) {
        let state = menuHistory
        let item = menu.addItem(withTitle: "Saving transcripts",
                                action: nil, keyEquivalent: "")
        item.image = NSImage(systemSymbolName: state.enabled
                                ? "tray.and.arrow.down" : "tray",
                             accessibilityDescription: nil)
        let sub = NSMenu()

        let keep = sub.addItem(withTitle: "Save call, voice-note and file transcripts",
                               action: #selector(toggleHistory), keyEquivalent: "")
        keep.target = self
        keep.state = state.enabled ? .on : .off

        let dictations = sub.addItem(withTitle: "Save dictations, one file per day",
                                     action: #selector(toggleDictationSaving), keyEquivalent: "")
        dictations.target = self
        dictations.state = state.savesDictation ? .on : .off
        dictations.isEnabled = state.enabled
        dictations.toolTip = "Every dictation, with the time and the app it went into, "
            + "in Dictations/ inside the folder below. Kept even when it could not be inserted."

        let days = state.note_days ?? Self.noteDays
        let expire = sub.addItem(withTitle: "Delete WhatsApp transcripts after \(days) days",
                                 action: #selector(toggleNoteExpiry), keyEquivalent: "")
        expire.target = self
        expire.state = state.note_days == nil ? .off : .on
        expire.toolTip = "Counted from when the voice note was sent. Calls, files and dictations are kept."

        sub.addItem(.separator())
        let where_ = sub.addItem(withTitle: state.folderNote,
                                 action: nil, keyEquivalent: "")
        where_.isEnabled = false

        let open = sub.addItem(withTitle: "Open the folder",
                               action: #selector(openTranscriptFolder),
                               keyEquivalent: "")
        open.target = self
        let choose = sub.addItem(withTitle: "Choose where they go…",
                                 action: #selector(chooseTranscriptFolder),
                                 keyEquivalent: "")
        choose.target = self

        sub.addItem(.separator())
        let note = sub.addItem(
            withTitle: "Plain text, one file each. Deleting one deletes it.",
            action: nil, keyEquivalent: "")
        note.isEnabled = false
        item.submenu = sub
    }

    @objc private func toggleDictationSaving() {
        defer { refreshMenuStateAsync() }
        let on = HistoryState.read().savesDictation
        do { _ = try Runner.run(["history", "dictation", on ? "off" : "on"]) }
        catch { presentCloudFailure(error.localizedDescription) }
    }

    private static let noteDays = 30

    /// Off at the click; on only after saying how many go at once, because a
    /// deleted transcript does not come back.
    @objc private func toggleNoteExpiry() {
        if HistoryState.read().note_days != nil {
            defer { refreshMenuStateAsync() }
            do { _ = try Runner.run(["history", "note-days", "off"]) }
            catch { presentCloudFailure(error.localizedDescription) }
            return
        }
        struct Due: Decodable { let count: Int }
        let due: Int
        do {
            let data = try Runner.run(["history", "count-old", "\(Self.noteDays)", "--json"])
            due = try JSONDecoder().decode(Due.self, from: data).count
        } catch {
            return presentCloudFailure(error.localizedDescription)
        }
        let alert = Self.noteExpiryAlert(due: due)
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        do { _ = try Runner.run(["history", "note-days", "\(Self.noteDays)"]) }
        catch { return presentCloudFailure(error.localizedDescription) }
        Self.noteUpkeep { [weak self] deleted in
            self?.refreshMenuStateAsync()
            if deleted > 0 {
                self?.recordingHUD.showNotice("Old transcripts deleted",
                                              "\(deleted) WhatsApp transcript\(deleted == 1 ? "" : "s") from over \(Self.noteDays) days ago.")
            }
        }
    }

    static func noteExpiryAlert(due: Int) -> NSAlert {
        let alert = NSAlert()
        alert.messageText = "Delete WhatsApp transcripts \(noteDays) days after the note was sent?"
        alert.informativeText = (due == 0 ? "None is that old yet. "
            : due == 1 ? "1 is already older and is deleted now. "
            : "\(due) are already older and are deleted now. ")
            + "They are deleted for good, not moved to the Trash. "
            + "Calls, files, dictations and the notes in WhatsApp are not touched."
        alert.addButton(withTitle: due == 0 ? "Turn On" : "Delete \(due) and Turn On")
        alert.addButton(withTitle: "Cancel")
        return alert
    }

    /// Delete the WhatsApp transcripts that are due, when that is turned on, and
    /// name the sender in group transcripts from before SpeeGuru did.
    private static func noteUpkeep(then finished: ((Int) -> Void)? = nil) {
        DispatchQueue.global(qos: .utility).async {
            struct Done: Decodable { let deleted: Int }
            let deleted = (try? Runner.run(["history", "upkeep", "--json"]))
                .flatMap { try? JSONDecoder().decode(Done.self, from: $0) }?.deleted ?? 0
            DispatchQueue.main.async { finished?(deleted) }
        }
    }

    /// Append a finished dictation to today's log, off the main thread. The
    /// backend decides whether saving is on; a failure costs nothing but the log.
    private func saveDictation(_ text: String, app: String?, model: String?) {
        var arguments = ["history", "save", "--source", "dictation", "--json"]
        if let app { arguments += ["--label", app] }
        arguments += ["--engine", model ?? (dictationEngine == .apple ? "Apple on-device" : "Parakeet")]
        DispatchQueue.global(qos: .utility).async {
            _ = try? Runner.run(arguments, stdin: text)
        }
    }

    @objc private func toggleHistory() {
        defer { refreshMenuStateAsync() }
        let on = HistoryState.read().enabled
        do { _ = try Runner.run(["history", on ? "off" : "on"]) }
        catch { presentCloudFailure(error.localizedDescription) }
    }

    /// Create it on the way, so the menu item is never a door onto nothing.
    @objc private func openTranscriptFolder() {
        let folder = URL(fileURLWithPath: HistoryState.read().folder)
        try? FileManager.default.createDirectory(at: folder,
                                                 withIntermediateDirectories: true)
        NSWorkspace.shared.open(folder)
    }

    @objc private func chooseTranscriptFolder() {
        defer { refreshMenuStateAsync() }
        let open = NSOpenPanel()
        open.canChooseDirectories = true
        open.canChooseFiles = false
        open.canCreateDirectories = true
        open.allowsMultipleSelection = false
        open.prompt = "Use this folder"
        open.message = "Where transcripts are kept."
        open.directoryURL = URL(fileURLWithPath: HistoryState.read().folder)
                                .deletingLastPathComponent()
        NSApp.activate(ignoringOtherApps: true)
        guard open.runModal() == .OK, let folder = open.url else { return }
        do {
            _ = try Runner.run(["history", "folder", folder.path])
            lastDictationMessage = nil
        } catch {
            presentCloudFailure(error.localizedDescription)
        }
    }


    @objc private func quit() { NSApp.terminate(nil) }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        // An event left running would go on writing a transcript nobody is
        // told about, and keep the downloader and the models busy. A model
        // install left running would go on with pip and a 16 GB download
        // nobody sees, into the folder a later Install writes to.
        let event = EventJob.shared.isRunning
        let install = SpeakerNaming.shared.installing
        if event || install {
            let alert = NSAlert()
            switch (event, install) {
            case (true, true):
                alert.messageText = "An event is still being transcribed and the speaker naming model is still installing"
                alert.informativeText = "Quitting stops both. The event has to start again from the beginning, "
                    + "and the model can be installed again from Speaker Naming."
                alert.addButton(withTitle: "Keep Going")
            case (true, false):
                alert.messageText = "An event is still being transcribed"
                alert.informativeText = "Quitting stops it, and it has to start again from the beginning."
                alert.addButton(withTitle: "Keep Transcribing")
            default:
                alert.messageText = "The speaker naming model is still installing"
                alert.informativeText = "Quitting stops the download. "
                    + "The model can be installed again from Speaker Naming."
                alert.addButton(withTitle: "Keep Installing")
            }
            alert.addButton(withTitle: "Stop and Quit")
            NSApp.activate(ignoringOtherApps: true)
            guard alert.runModal() == .alertSecondButtonReturn else { return .terminateCancel }
        }
        // Both stop their whole process tree: SIGTERM, then SIGKILL three
        // seconds later for anything still there. Quitting waits for that,
        // or the kill would never be sent.
        let stopping = DispatchGroup()
        if event {
            stopping.enter()
            EventJob.shared.cancel { stopping.leave() }
        }
        if install {
            stopping.enter()
            SpeakerNaming.shared.cancelInstall { stopping.leave() }
        }
        var recording = false
        if #available(macOS 15.0, *), callRecordingActive { recording = true }
        guard event || install || recording else { return .terminateNow }
        stopping.notify(queue: .main) { [weak self] in
            if #available(macOS 15.0, *), let self, self.callRecordingActive {
                self.callRecorder.stop { sender.reply(toApplicationShouldTerminate: true) }
            } else {
                sender.reply(toApplicationShouldTerminate: true)
            }
        }
        return .terminateLater
    }

    @objc private func toggleLogin() {
        do {
            if SMAppService.mainApp.status == .enabled {
                try SMAppService.mainApp.unregister()
            } else {
                try SMAppService.mainApp.register()
            }
        } catch {
            NSAlert(error: error).runModal()
        }
    }

    @objc private func stopDaemon() {
        DispatchQueue.global(qos: .utility).async { _ = try? Runner.run(["stop"]) }
    }

    // MARK: Dictation

    private func configureDictation() {
        applyDictationLanguage()
        dictation.onStateChange = { [weak self] state in
            guard let self else { return }
            let symbol: String
            self.setEscapeCancels(state != .idle || self.pendingStart)
            switch state {
            case .idle:
                symbol = "waveform.circle"
                // The HUD is not closed here. Going idle is not the end of the
                // session: the transcript still has to be delivered, and the
                // HUD's own success or failure state closes it.
            case .authorizing:
                symbol = "ellipsis.circle"
                self.recordingHUD.showPreparing()
            case .recording:
                symbol = "mic.circle.fill"
                self.warmLocalModelIfNeeded()
                // Nothing is activated or restored here. Starting dictation must
                // be invisible to the window server: the user is still exactly
                // where they were, so there is nothing to put back.
                self.recordingHUD.showRecording(stopHint: self.stopHint,
                                                destination: self.destinations.frozen?.appName)
            case .finalizing:
                symbol = "hourglass.circle"
                // Apple has already produced the words and is only settling the
                // last of them. Parakeet has not started yet and the wait is
                // real, so the two states should not claim the same thing.
                self.recordingHUD.showFinalizing(
                    detail: self.dictationEngine.isStreaming
                        ? "Finishing the transcript"
                        : "Transcribing locally with \(self.localModelName)")
            }
            guard let button = self.statusItem.button else { return }
            button.image = NSImage(systemSymbolName: symbol,
                                   accessibilityDescription: "SpeeGuru dictation and voice notes")
            button.image?.isTemplate = true
            button.contentTintColor = state == .recording ? .systemRed : nil
        }
        dictation.onResult = { [weak self] text in
            guard let self else { return }
            let finish: (String) -> Void = { text in
                self.rememberLastDictation(text)
                self.saveDictation(text, app: self.destinations.frozen?.appName,
                                   model: self.lastDictationModel)
                self.deliver(text)
            }
            // The local engines' text was tidied by the backend already;
            // Apple's streaming engine never goes through it.
            guard self.dictation.useAppleRecognizer else { return finish(text) }
            self.delivering = true
            // Whichever comes first: the tidied text, or two seconds and the
            // text as recognised. Tidying must never hold a dictation hostage.
            var settled = false
            let settle: (String) -> Void = { text in
                guard !settled else { return }
                settled = true
                self.delivering = false
                finish(text)
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 2) { settle(text) }
            DispatchQueue.global(qos: .userInitiated).async {
                let tidied = (try? Runner.run(["tidy", "text", "--source", "dictation"], stdin: text))
                    .flatMap { String(data: $0, encoding: .utf8) }
                    .flatMap { $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : $0 }
                DispatchQueue.main.async { settle(tidied ?? text) }
            }
        }
        dictation.onRecordingKept = { [weak self] in
            guard let self else { return }
            self.failedDictationRoute = self.inFlightDictationRoute
        }
        dictation.onError = { [weak self] message in
            self?.finishSession(failure: message)
            // If this failure kept its audio, it goes when its hour is up
            // even if the menu is never opened.
            DispatchQueue.main.asyncAfter(deadline: .now() + LiveDictation.failedRecordingLifetime + 5) {
                _ = LiveDictation.retryableRecording()
            }
        }
        dictation.onCancel = { [weak self] in
            self?.dictationSession += 1
            self?.lastDictationModel = nil
            self?.destinations.unfreeze()
            self?.recordingHUD.hide()
        }
        dictation.onLevel = { [weak self] level in
            self?.recordingHUD.updateLevel(level)
        }
        // The local engine reads a finished recording rather than a stream, so
        // this hands the file to the same pipeline the WhatsApp side uses. It
        // runs off the main thread: warming Parakeet costs seconds the first
        // time, and the menu bar must not freeze while it happens.
        dictation.transcribeRecording = { [weak self] url, completion in
            guard let self else {
                completion(.failure(NSError(
                    domain: "SpeeGuru", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "The app closed before transcription started."])))
                return
            }
            // Read on the main thread, where it is written, and passed down as
            // a value: the session must transcribe with the engine that was
            // selected when it started, not whatever the menu says by the time
            // the recording finishes.
            let engine = self.dictationEngine
            let language = self.dictationLanguage
            // Remembered for the kept audio, if this one fails and is kept:
            // a retry uses this engine, never one chosen later, so audio
            // recorded under "nothing leaves this Mac" never reaches a cloud.
            self.inFlightDictationRoute = (engine, language)
            self.transcribeDictationAudio(url, engine: engine, language: language,
                                          completion: completion)
        }
    }

    /// Transcribe one dictation recording with the given engine, off the main
    /// thread. Used for every dictation and for retrying a failed one.
    private func transcribeDictationAudio(_ url: URL, engine: DictationEngine,
                                          language dictationLanguage: DictationLanguage,
                                          completion: @escaping (Result<String, Error>) -> Void) {
        let language = dictationLanguage.parakeetCode
        let session = self.dictationSession
        var arguments = ["transcribe", url.path, "--json",
                         "--language", language,
                         "--source", "dictation", "--label", "Dictation",
                         "--no-save"]
        switch engine {
        case .cloud:
            // No --fallback-apple here, deliberately. Cloud dictation is
            // chosen for languages the local engines transcribe badly, so
            // quietly answering with the engine the user rejected would
            // hand back worse text with nothing to show it was worse.
            arguments += ["--engine", "cloud"]
        case .automatic, .apple:
            arguments += ["--engine", "parakeet", "--fallback-apple"]
        }
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let data = try Runner.run(arguments)
                let result = try JSONDecoder().decode(TranscriptResult.self, from: data)
                // Queued before the completion's own hop to the main
                // thread, so it is in place when the text is delivered.
                // Named from the result, not the menu, so it is never a guess.
                let used = result.model_label
                DispatchQueue.main.async {
                    if session == self.dictationSession { self.lastDictationModel = used }
                }
                completion(.success(result.text))
            } catch {
                completion(.failure(error))
            }
        }
    }

    private var stopHint: String {
        (rightCommand.ownsSession
            ? "Release Right Command to insert"
            : "Press \(ShortcutStore.binding(for: .dictation).display) to insert")
            + " · esc cancels"
    }

    /// Escape alone, and Command-Escape: a Carbon hotkey matches its modifiers
    /// exactly, and with hold-to-talk Right Command is down the whole time.
    private func setEscapeCancels(_ on: Bool) {
        if on, escapeHotKeys.isEmpty {
            let id = EventHotKeyID(signature: AppDelegate.hotKeySignature, id: Self.escapeHotKeyID)
            for modifiers in [UInt32(0), UInt32(cmdKey)] {
                var ref: EventHotKeyRef?
                if RegisterEventHotKey(UInt32(kVK_Escape), modifiers, id,
                                       GetApplicationEventTarget(), 0, &ref) == noErr, let ref {
                    escapeHotKeys.append(ref)
                }
            }
        } else if !on, !escapeHotKeys.isEmpty {
            escapeHotKeys.forEach { UnregisterEventHotKey($0) }
            escapeHotKeys = []
        }
    }

    /// Escape during a dictation: discard it. Nothing is typed or saved.
    fileprivate func cancelDictationFromEscape() {
        setEscapeCancels(false)
        rightCommand.relinquishSession()
        if pendingStart {
            cancelPendingStart()
            recordingHUD.hide()
            return
        }
        dictation.cancel()
    }

    /// Hand the finished transcript to the frozen destination.
    private func deliver(_ text: String) {
        guard let destination = destinations.frozen else {
            Inserter.copyToPasteboard(text)
            finishSession(failure: "There was no field to insert into. The text is on the clipboard.")
            return
        }
        Trace.log("deliver", "chars=\(text.count) to=\(destination.appName):\(destination.pid)")
        delivering = true
        Inserter.insert(text, into: destination) { [weak self] outcome in
            guard let self else { return }
            self.delivering = false
            switch outcome {
            case .insertedDirectly:
                Trace.log("inserted", "method=accessibility")
                self.recordOutcome("direct")
                self.finishSession(success: self.deliveredNote(destination.appName))
            case .insertedByKeystroke:
                Trace.log("inserted", "method=keystroke")
                self.recordOutcome("keystroke")
                self.finishSession(success: self.deliveredNote(destination.appName))
            case .clipboardOnly(let reason):
                Trace.log("not-inserted", "reason-len=\(reason.count)")
                self.recordOutcome("clipboard: \(reason)")
                self.finishSession(onClipboard: reason)
            case .notInserted(let reason):
                Trace.log("not-inserted", "reason-len=\(reason.count) clipboard=no")
                self.recordOutcome("lost: \(reason)")
                self.finishSession(failure: reason)
            }
        }
    }

    /// Record how a delivery ended, for the test harness. Compiled away in the
    /// shipping build.
    private func recordOutcome(_ outcome: String) {
        #if SPEEGURU_TESTMODE
        lastControlOutcome = outcome
        #endif
    }

    /// End a session: report in the HUD, never in a window that takes focus.
    /// Where the text went, and which model wrote it when that is known.
    private func deliveredNote(_ appName: String) -> String {
        defer { lastDictationModel = nil }
        guard let model = lastDictationModel else { return "into \(appName)" }
        return "into \(appName) · \(model)"
    }

    private func finishSession(success message: String) {
        rightCommand.relinquishSession()
        destinations.unfreeze()
        lastDictationMessage = nil
        recordingHUD.showSuccess(message)
    }

    /// Not inserted, but on the clipboard. The indicator says only that and
    /// which key to press; the reason is kept for the menu.
    private func finishSession(onClipboard reason: String) {
        rightCommand.relinquishSession()
        destinations.unfreeze()
        lastDictationMessage = reason
        recordingHUD.showNotInserted()
    }

    private func finishSession(failure message: String) {
        rightCommand.relinquishSession()
        destinations.unfreeze()
        lastDictationMessage = message
        recordingHUD.showFailure(message)
    }

    @objc private func toggleDictation() {
        rightCommand.relinquishSession()
        // A start that has not become a recording yet is stopped by abandoning
        // it. The recognizer knows nothing about it, so asking the recognizer to
        // stop would do nothing and the session would start anyway a moment
        // later, with nobody holding the key any more.
        if pendingStart {
            cancelPendingStart()
            return
        }
        #if SPEEGURU_TESTMODE
        if simulatedSessionActive {
            stopSimulatedSession()
            return
        }
        #endif
        if dictation.state == .idle {
            beginDictation()
        } else if dictation.state == .authorizing || dictation.state == .recording {
            dictation.stopAndFinalize()
        }
    }

    private func toggleDictationFromShortcut() {
        // The user may form the toggle chord with the right Command key. Its
        // modifier event arrives before the letter, so adopt that just-started
        // hold session instead of immediately stopping it. Release is then inert.
        if rightCommand.ownsSession,
           pendingStart || dictation.state == .authorizing || dictation.state == .recording {
            rightCommand.relinquishSession()
            if dictation.state == .recording {
                recordingHUD.showRecording(stopHint: stopHint,
                                           destination: destinations.frozen?.appName)
            }
            return
        }
        toggleDictation()
    }

    /// Called from the menu, which is the one path allowed to use the capture
    /// taken before the menu opened.
    @objc private func startDictationFromMenu() {
        if pendingStart || dictation.state == .recording {
            toggleDictation()
            return
        }
        rightCommand.relinquishSession()
        beginDictation(fromMenu: true)
    }

    @objc private func applicationActivated(_ notification: Notification) {
        destinations.noteActivation(
            of: notification.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication)
    }

    /// Freeze the destination, then start listening.
    ///
    /// Nothing is activated, raised or focused on this path. If the destination
    /// cannot be established, or it is a secure field, dictation does not start
    /// at all rather than recording into a dead end.
    private func beginDictation(fromMenu: Bool = false) {
        // Three ways a session can already be under way, and only one of them is
        // visible in the recognizer's own state. `delivering` covers the window
        // after the recognizer goes idle while the transcript is still being
        // written somewhere, and `pendingStart` covers the window before it
        // starts while the destination's accessibility tree is being resolved.
        // Without both, a second shortcut press would take over the first
        // session's frozen destination and then have it cleared underneath it.
        guard dictation.state == .idle, !delivering, !pendingStart, !retryingDictation else {
            Trace.log("start-ignored",
                      "state=\(dictation.state) delivering=\(delivering) pending=\(pendingStart)")
            return
        }
        // A call recording owns the microphone. Dictating into it would put the
        // user's own voice through a second capture path and leave half a
        // sentence in whatever field happened to be frontmost.
        guard !callRecordingActive else {
            Trace.log("start-ignored", "call-recording")
            recordingHUD.showFailure("SpeeGuru is recording a call.")
            return
        }
        guard let destination = destinations.freeze(preferringCandidate: fromMenu) else {
            recordingHUD.showFailure("There is no other app to dictate into.")
            return
        }
        Trace.log("freeze",
                  "app=\(destination.appName):\(destination.pid)"
                  + " field=\(destination.element == nil ? "none" : "yes")"
                  + " secure=\(destination.capturedSecure)")

        if destination.capturedSecure {
            destinations.unfreeze()
            recordingHUD.showFailure("SpeeGuru will not dictate into a password field.")
            return
        }
        if let missing = missingPermission(requireInputMonitoring: rightCommand.ownsSession) {
            // Every permission is settled before a session starts, never during
            // one. A system dialog is a window: raising one after capture would
            // move the user, which is the whole thing this app must not do. The
            // menu is where permissions are granted, deliberately.
            destinations.unfreeze()
            recordingHUD.showFailure(missing)
            return
        }

        // An Electron chat window often exposes nothing until asked. Give it a
        // fifth of a second behind the "getting ready" state rather than start
        // recording into a destination with no field.
        pendingStart = true
        recordingHUD.showPreparing()
        destinations.resolveFieldIfMissing { [weak self] resolved in
            guard let self else { return }
            // The start was cancelled while the tree was resolving: the key was
            // released, the panel was opened, or the user stopped it.
            guard self.pendingStart else {
                Trace.log("start-cancelled-during-resolve")
                return
            }
            self.pendingStart = false
            guard let resolved else {
                self.destinations.unfreeze()
                self.recordingHUD.hide()
                return
            }
            Trace.log("resolved",
                      "app=\(resolved.appName) field=\(resolved.element == nil ? "none" : "yes")")
            guard !resolved.capturedSecure else {
                self.destinations.unfreeze()
                self.recordingHUD.showFailure("SpeeGuru will not dictate into a password field.")
                return
            }
            #if SPEEGURU_TESTMODE
            self.startSimulatedSession()
            #else
            self.dictation.start()
            #endif
        }
    }

    /// Abandon a start that has not become a recording yet.
    ///
    /// Needed because the destination is frozen and the indicator is showing
    /// before the recognizer exists. Releasing Right Command, or opening the
    /// Voice Notes panel, in that window has to undo both.
    private func cancelPendingStart() {
        guard pendingStart else { return }
        pendingStart = false
        destinations.unfreeze()
        recordingHUD.hide()
        Trace.log("pending-start-cancelled")
    }

    /// The first thing that is not granted, phrased as something to do about it.
    ///
    /// Checked without asking for anything: `authorizationStatus` never shows a
    /// dialog. Requesting is done from the menu.
    private func missingPermission(requireInputMonitoring: Bool? = nil) -> String? {
        if !AXIsProcessTrusted() {
            lastDictationMessage = "accessibility"
            return "SpeeGuru needs Accessibility permission to type for you. Grant it from the SpeeGuru menu."
        }
        #if SPEEGURU_TESTMODE
        // A test build stands in for the recognizer, so it needs neither the
        // microphone nor Speech Recognition. Accessibility above is still
        // required, because that is what the focus matrix is actually testing.
        return nil
        #else
        // Only Apple's engine needs Speech Recognition. Parakeet reads a
        // recording this app makes itself, so asking for that permission would
        // be asking for something the app is never going to use.
        if dictationEngine == .apple {
            switch SFSpeechRecognizer.authorizationStatus() {
            case .authorized: break
            case .notDetermined:
                return "SpeeGuru needs permission for Speech Recognition. Grant it from the SpeeGuru menu."
            default:
                return "Speech Recognition is off for SpeeGuru. Turn it on in System Settings, Privacy & Security."
            }
        }
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: break
        case .notDetermined:
            return "SpeeGuru needs permission to use the microphone. Grant it from the SpeeGuru menu."
        default:
            return "The microphone is off for SpeeGuru. Turn it on in System Settings, Privacy & Security."
        }
        if (requireInputMonitoring ?? (dictationShortcut == .rightCommandHold)),
           !CGPreflightListenEventAccess() {
            return "Hold Right Command needs Input Monitoring. Grant it from the SpeeGuru menu, then relaunch."
        }
        return nil
        #endif
    }

    @objc private func selectDictationLanguage(_ sender: NSMenuItem) {
        guard dictation.state == .idle,
              let raw = sender.representedObject as? String,
              let language = DictationLanguage(rawValue: raw) else { return }
        dictationLanguage = language
        UserDefaults.standard.set(language.rawValue, forKey: DictationLanguage.defaultsKey)
        applyDictationLanguage()
    }

    @objc private func selectDictationEngine(_ sender: NSMenuItem) {
        guard dictation.state == .idle,
              let raw = sender.representedObject as? String,
              let engine = DictationEngine(rawValue: raw) else { return }
        dictationEngine = engine
        UserDefaults.standard.set(engine.rawValue, forKey: DictationEngine.defaultsKey)
        applyDictationLanguage()
        Trace.log("engine-selected", engine.rawValue)
    }

    @objc private func selectDictationShortcut(_ sender: NSMenuItem) {
        guard dictation.state == .idle,
              let raw = sender.representedObject as? String,
              let shortcut = DictationShortcut(rawValue: raw) else { return }
        dictationShortcut = shortcut
        UserDefaults.standard.set(shortcut.rawValue, forKey: DictationShortcut.defaultsKey)
        configureDictationShortcut(notifyIfUnavailable: true)
    }

    @objc private func selectCallMicrophone(_ sender: NSMenuItem) {
        guard !callRecordingActive, let id = sender.representedObject as? String else { return }
        CallMicrophones.select(id.isEmpty ? nil : id)
        lastRecordingMessage = "Microphone: \(CallMicrophones.selectedName())."
    }

    private func applyDictationLanguage() {
        dictation.useAppleRecognizer = dictationEngine == .apple
        dictation.localeIdentifier = dictationLanguage.rawValue
        dictation.languageName = dictationLanguage.name
        dictation.requiresOnDeviceRecognition = true
    }

    private func configureDictationShortcut(notifyIfUnavailable: Bool = false) {
        if let modifierEventSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), modifierEventSource, .commonModes)
            self.modifierEventSource = nil
        }
        if let modifierEventTap {
            CFMachPortInvalidate(modifierEventTap)
            self.modifierEventTap = nil
        }
        rightCommand = HoldToTalkState()
        applyShortcuts()
        guard dictationShortcut == .rightCommandHold else { return }
        guard CGPreflightListenEventAccess() else {
            Trace.log("right-command-unavailable", "input-monitoring=false")
            lastDictationMessage = "Right Command is waiting for Input Monitoring"
            if notifyIfUnavailable {
                recordingHUD.showFailure("Hold Right Command needs Input Monitoring. Choose Finish Setting Up SpeeGuru, then relaunch.")
            }
            return
        }
        // Session event flags preserve the physical side of Command. Polling
        // keyState can report false while a modifier is still held. Common run
        // loop modes keep release delivery active during menu tracking too.
        let mask = CGEventMask(1 << CGEventType.flagsChanged.rawValue)
        guard let tap = CGEvent.tapCreate(tap: .cgSessionEventTap,
            place: .tailAppendEventTap, options: .listenOnly,
            eventsOfInterest: mask, callback: { _, type, event, context in
                guard let context else { return Unmanaged.passUnretained(event) }
                let owner = Unmanaged<AppDelegate>.fromOpaque(context).takeUnretainedValue()
                if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                    // Losing release delivery must not leave a hold recording.
                    owner.handleRightCommandState(false)
                    if let tap = owner.modifierEventTap { CGEvent.tapEnable(tap: tap, enable: true) }
                    Trace.log("right-command-monitor-reenabled")
                } else if type == .flagsChanged,
                          event.getIntegerValueField(.keyboardEventKeycode) == Int64(kVK_RightCommand) {
                    let down = HoldToTalkState.rightCommandIsDown(
                        in: NSEvent.ModifierFlags(rawValue: UInt(event.flags.rawValue)))
                    Trace.log("right-command-event", "down=\(down) source=session")
                    owner.handleRightCommandState(down)
                }
                return Unmanaged.passUnretained(event)
            }, userInfo: Unmanaged.passUnretained(self).toOpaque()),
              let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0) else {
            Trace.log("right-command-unavailable", "session-tap=false")
            recordingHUD.showFailure("Right Command could not be monitored. Use \(ShortcutStore.binding(for: .dictation).display) or enable Input Monitoring and relaunch.")
            return
        }
        modifierEventTap = tap
        modifierEventSource = source
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
        Trace.log("right-command-monitor", "session-tap=true ax=\(AXIsProcessTrusted())")
    }

    private func handleRightCommandState(_ isDown: Bool) {
        let canStart = dictation.state == .idle && !pendingStart && !delivering
            && !callRecordingActive && !retryingDictation
        let transition = rightCommand.update(isDown: isDown, canStart: canStart)
        switch transition {
        case .start:
            beginDictation()
        case .stop:
            if pendingStart {
                cancelPendingStart()
            } else {
                #if SPEEGURU_TESTMODE
                if simulatedSessionActive { stopSimulatedSession(); return }
                #endif
                dictation.stopAndFinalize()
            }
        case nil: break
        }
    }

    @objc private func showSetup() {
        if setupWindow == nil {
            let setup = SetupWindow()
            setup.onPermissions = { [weak self] in self?.requestMissingPermissions() }
            setup.onRecordingPermissions = { [weak self] in self?.requestRecordingPermissions() }
            setup.onRefresh = { [weak self] in self?.refreshRuntimeHealth() }
            setup.onDownload = { [weak self] language in
                guard let self, let state = LocalModelState.read() else { return }
                // English stands for dictation here: it uses the multilingual
                // model whatever the language. Romanian is the model for
                // Romanian voice notes and files.
                let chosen = language == .romanian
                    ? state.romanianChoices.first(where: { $0.romanian_selected })
                    : state.multilingual
                guard let model = chosen else { return }
                self.startModelDownload(key: model.key, label: model.label, thenSelect: nil)
            }
            setupWindow = setup
        }
        updateSetupWindow()
        setupWindow?.present()
        refreshRuntimeHealth()
    }

    private func refreshRuntimeHealth() {
        guard !checkingRuntime else { return }
        checkingRuntime = true
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let result = Result { try JSONDecoder().decode(RuntimeHealth.self, from: Runner.run(["doctor", "--json"])) }
            DispatchQueue.main.async {
                guard let self else { return }
                self.checkingRuntime = false
                switch result {
                case .success(let health): self.runtimeHealth = health; self.runtimeError = nil
                case .failure(let error): self.runtimeHealth = nil; self.runtimeError = error.localizedDescription
                }
                self.updateSetupWindow()
            }
        }
    }

    private func updateSetupWindow() {
        let mic = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        let insertion = AXIsProcessTrusted()
        var permissions = "Microphone: \(mic ? "ready" : "needs permission"). Text insertion: \(insertion ? "ready" : "needs Accessibility")."
        if #available(macOS 15.0, *) {
            permissions += " Call audio: \(CallRecorder.hasSystemAudioPermission ? "ready" : "needs Screen Recording")."
        }
        if let missing = missingPermission() { permissions += " " + missing }
        setupWindow?.update(health: runtimeHealth, error: runtimeError,
                            permissions: permissions,
                            download: modelDownload.map { ($0.label, $0.fraction) }, message: lastModelMessage)
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        if setupWindow?.window?.isVisible == true { refreshRuntimeHealth() }
    }

    // MARK: Permissions

    /// Ask macOS for whatever is still missing, one thing at a time, from an
    /// explicit menu choice only.
    ///
    /// This is the only code in the app that raises a system permission dialog,
    /// and it is deliberately not on the dictation path. Raising one there would
    /// put a system prompt and a SpeeGuru message on screen together about the
    /// same thing, which the previous build did, and would move the user's focus
    /// in the middle of capturing where their words are supposed to go.
    @objc private func requestMissingPermissions() {
        if !AXIsProcessTrusted() {
            let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true]
                as CFDictionary
            _ = AXIsProcessTrustedWithOptions(options)
            return                                   // one dialog at a time
        }
        if dictationEngine == .apple,
           SFSpeechRecognizer.authorizationStatus() == .notDetermined {
            SFSpeechRecognizer.requestAuthorization { [weak self] _ in
                DispatchQueue.main.async { self?.requestMicrophoneThenReport() }
            }
            return
        }
        requestMicrophoneThenReport()
    }

    private func requestMicrophoneThenReport() {
        guard AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined else {
            requestInputMonitoringThenReport()
            return
        }
        AVCaptureDevice.requestAccess(for: .audio) { [weak self] _ in
            DispatchQueue.main.async { self?.requestInputMonitoringThenReport() }
        }
    }

    private func requestInputMonitoringThenReport() {
        if dictationShortcut == .rightCommandHold,
           !CGPreflightListenEventAccess() {
            _ = CGRequestListenEventAccess()
        }
        configureDictationShortcut()
        reportSetupState()
    }

    private func reportSetupState() {
        if let missing = missingPermission() {
            recordingHUD.showFailure(missing)
        } else {
            lastDictationMessage = nil
            recordingHUD.showSuccess(
                dictationShortcut == .rightCommandHold
                    ? "SpeeGuru is ready. Hold Right Command in any text field."
                    : "SpeeGuru is ready. Press \(ShortcutStore.binding(for: .dictation).display) in any text field.")
        }
    }

    @objc private func openPrivacySettings() {
        guard let url = URL(string:
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") else { return }
        NSWorkspace.shared.open(url)
    }

    @objc private func openDictationSettings() {
        guard let url = URL(string:
            "x-apple.systempreferences:com.apple.Keyboard-Settings.extension") else { return }
        NSWorkspace.shared.open(url)
    }

    // MARK: Test control channel
    //
    // Compiled only into a test build (`build.sh --test`). The shipping binary
    // contains none of this: no control channel, no simulated session, nothing
    // that could drive dictation other than the user.

    #if SPEEGURU_TESTMODE

    /// Run a whole session without the microphone.
    ///
    /// macOS deliberately ignores synthesized clicks on its privacy dialogs, so
    /// a script cannot grant microphone access, so a script cannot record. This
    /// stands in for the recognizer and nothing else: capture, freeze, every
    /// interface state, and delivery all run exactly as they do in a real
    /// session, which is where the focus behaviour lives.
    private func startSimulatedSession() {
        simulatedSessionActive = true
        recordingHUD.showRecording(stopHint: stopHint,
                                   destination: destinations.frozen?.appName)
        Trace.log("simulated-recording", "app=\(destinations.frozen?.appName ?? "none")")
    }

    private func stopSimulatedSession() {
        guard simulatedSessionActive else { return }
        simulatedSessionActive = false
        recordingHUD.showFinalizing()
        Trace.log("simulated-finalizing")
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) { [weak self] in
            self?.deliver(self?.simulatedTranscript ?? "simulated transcript")
        }
    }

    /// Drive the parts of the app a script cannot click, so the focus matrix can
    /// be run and witnessed without a human. Only reachable when
    /// SPEEGURU_TEST_DIR is set to a directory in the user's home.
    private func handleControlCommand(_ command: String) -> String {
        let parts = command.split(separator: " ", maxSplits: 1).map(String.init)
        let verb = parts.first ?? ""
        let argument = parts.count > 1 ? parts[1] : ""

        switch verb {
        case "ping":
            return "ok pid=\(ProcessInfo.processInfo.processIdentifier) ax=\(AXIsProcessTrusted())"
        case "state":
            return "state=\(dictation.state) frozen=\(destinations.frozen?.appName ?? "none")"
        case "front":
            let front = NSWorkspace.shared.frontmostApplication
            return "front=\(front?.localizedName ?? "?"):\(front?.processIdentifier ?? -1)"
        case "anchor":
            guard let rect = anchorRect() else { return "no-anchor" }
            return "anchor=\(Int(rect.midX)),\(Int(rect.midY))"
        case "capture":
            destinations.captureCandidate()
            return destinations.candidateDescription
        case "freeze":
            guard let destination = destinations.freeze() else { return "freeze=none" }
            return "freeze=\(destination.appName):\(destination.pid)"
                + " field=\(destination.element == nil ? "none" : "yes")"
                + " secure=\(destination.capturedSecure)"
        case "unfreeze":
            destinations.unfreeze()
            return "unfrozen"
        case "insert":
            // Exercise the whole delivery path with a known transcript, which is
            // the only way to test insertion deterministically without a voice.
            guard destinations.frozen != nil else { return "insert=no-frozen-destination" }
            deliverForTest(argument)
            return "insert=started"
        case "menu":
            iconClicked()
            return "menu=closed"
        case "panel":
            togglePanel()
            return "panel=\(panel.isVisible)"
        case "files":
            // The file source, driven without the picker. macOS will not let a
            // script drive an NSOpenPanel, so this stands in for the choosing
            // and leaves everything after it - describe, the rows, the table -
            // exactly as a real pick would.
            panel.presentForTest()
            panel.add(paths: argument.split(separator: "|").map(String.init))
            return "files=queued"
        case "call":
            guard let recording = safeCallRecording(
                at: URL(fileURLWithPath: argument)), recording.complete else {
                return "call=invalid"
            }
            panel.presentCall(recording,
                              language: dictationLanguage.parakeetCode,
                              engine: dictationEngine)
            return "call=queued"
        case "event":
            // Transcribe Event, as Files > Event shows it. Not activated, so
            // a script never takes the keyboard from whoever is typing.
            panel.presentEvent(activate: false)
            return "event=\(panel.isShowingEvent)"
        case "transcribefiles":
            // The menu row's path: reopens on Event when it should. Refused
            // when it would raise a file picker, which a script cannot close.
            guard panel.opensOnEvent else { return "transcribefiles=would-open-picker" }
            panel.presentFiles(activate: false)
            return "transcribefiles=\(panel.isShowingEvent ? "event" : "files")"
        case "close":
            panel.orderOut(nil)
            return "closed"
        case "eventfill":
            // SOURCE|AGENDA|NAMING; an empty part leaves that input alone and
            // \n in the agenda is a new line.
            let parts = argument.components(separatedBy: "|")
            func part(_ i: Int) -> String? { i < parts.count && !parts[i].isEmpty ? parts[i] : nil }
            panel.eventView.fillForTest(source: part(0),
                                        agenda: part(1)?.replacingOccurrences(of: "\\n", with: "\n"),
                                        naming: part(2))
            return "eventfill=ok"
        case "eventkey":
            panel.eventView.typeKeyForTest(argument, save: true)
            return "eventkey=saving"
        case "eventtypekey":
            // Typed but not saved: closing or quitting must not save it.
            panel.eventView.typeKeyForTest(argument, save: false)
            return "eventtypekey=typed"
        case "eventstart":
            return "eventstart=\(panel.eventView.startForTest())"
        case "eventcancel":
            EventJob.shared.cancel()
            return "eventcancel=ok"
        case "eventnew":
            panel.eventView.newEventForTest()
            return "eventnew=ok"
        case "eventstate":
            return panel.eventView.summaryForTest()
        case "menutitle":
            return "menutitle=\(transcribeFilesTitle)"
        case "eventagendafile":
            panel.eventView.agendaFileForTest(argument.isEmpty ? nil : argument)
            return "eventagendafile=set"
        case "namingrefresh":
            SpeakerNaming.shared.refresh()
            return "namingrefresh=started"
        case "namingset":
            // What the menu's Off / On this Mac / Cloud rows do once confirmed.
            guard let engine = NamingEngine(rawValue: argument) else { return "namingset=unknown" }
            SpeakerNaming.shared.use(engine)
            return "namingset=\(engine.rawValue)"
        case "namingforget":
            // Forget Key after its confirmation, which a script cannot click.
            SpeakerNaming.shared.forgetKey()
            return "namingforget=started"
        case "namingremove":
            SpeakerNaming.shared.removeLocal()
            return "namingremove=started"
        case "naminginstall":
            SpeakerNaming.shared.install(thenUse: nil)
            return "naminginstall=started"
        case "namingmenu":
            // The Speaker Naming submenu as text: AppKit menus cannot be
            // rendered to a picture from inside the app.
            let menu = NSMenu()
            addSpeakerNamingSection(to: menu)
            let rows = menu.items.first?.submenu?.items.map { row -> String in
                if row.isSeparatorItem { return "---" }
                return (row.state == .on ? "[x] " : "") + row.title + (row.isEnabled ? "" : " (disabled)")
            } ?? []
            return "namingmenu=" + rows.joined(separator: " / ")
        case "rows":
            return "rows=\(panel.rowSummaryForTest())"
        case "pick":
            // Transcribe a row the way pressing Return on it would.
            return "pick=\(panel.pickForTest(Int(argument) ?? 0))"
        case "detail":
            return "detail=\(panel.transcriptSummaryForTest())"
        case "hud":
            switch argument {
            case "preparing": recordingHUD.showPreparing()
            case "recording": recordingHUD.showRecording(stopHint: stopHint, destination: "TextEdit")
            case "finalizing": recordingHUD.showFinalizing()
            case "success": recordingHUD.showSuccess("into TextEdit")
            case "failure": recordingHUD.showFailure("That field became a secure field, so nothing was typed. The text is on the clipboard.")
            case "hide": recordingHUD.hide()
            default: return "hud=unknown-phase"
            }
            return "hud=\(argument)"
        case "hudkey":
            return "hudKey=\(recordingHUD.isKeyOrMain) hudVisible=\(recordingHUD.isVisible)"
        case "snap":
            return recordingHUD.writeSnapshot(to: argument) ? "snap=ok" : "snap=failed"
        case "snappanel":
            return panel.writeSnapshot(to: argument) ? "snap=ok" : "snap=failed"
        case "panelstate":
            panel.forceState(argument)
            return "panelstate=\(argument)"
        case "detailstate":
            // The transcript view mid-run: opening, measured, unmeasured,
            // again (over the previous transcript) or ready. snappanel draws it.
            return panel.forceDetailState(argument) ? "detailstate=\(argument)" : "detailstate=unknown"
        case "livestate":
            // The live panel after a call: starting, measured, unmeasured,
            // ready or failed; then collapse, expand or hide.
            return livePanel.forceState(argument) ? "livestate=\(argument)" : "livestate=unknown"
        case "snaplive":
            return livePanel.writeSnapshot(to: argument) ? "snap=ok" : "snap=failed"
        case "outcome":
            return "outcome=\(lastControlOutcome ?? "none")"
        case "transcript":
            simulatedTranscript = argument
            return "transcript-set"
        case "begin":
            // The real entry point, exactly as the shortcut and the menu call it.
            lastControlOutcome = "pending"
            beginDictation()
            return "begin=issued"
        case "stop":
            toggleDictation()
            return "stop=issued"
        case "quit":
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) { NSApp.terminate(nil) }
            return "quitting"
        default:
            return "unknown-command"
        }
    }

    private func deliverForTest(_ text: String) {
        guard let destination = destinations.frozen else { return }
        lastControlOutcome = "pending"
        Inserter.insert(text, into: destination) { [weak self] outcome in
            guard let self else { return }
            switch outcome {
            case .insertedDirectly:
                self.lastControlOutcome = "direct"
                self.finishSession(success: "into \(destination.appName)")
            case .insertedByKeystroke:
                self.lastControlOutcome = "keystroke"
                self.finishSession(success: "into \(destination.appName)")
            case .clipboardOnly(let reason):
                self.lastControlOutcome = "clipboard: \(reason)"
                self.finishSession(onClipboard: reason)
            case .notInserted(let reason):
                self.lastControlOutcome = "lost: \(reason)"
                self.finishSession(failure: reason)
            }
        }
    }

    #endif

    // MARK: Global hotkey
    //
    // Carbon's RegisterEventHotKey is used deliberately: it is the only system
    // hotkey API that needs no Accessibility permission, so the app works the
    // moment it launches.

    private func registerHotKey() {
        var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard),
                                 eventKind: UInt32(kEventHotKeyPressed))
        InstallEventHandler(GetApplicationEventTarget(), { _, event, _ -> OSStatus in
            var id = EventHotKeyID()
            GetEventParameter(event, EventParamName(kEventParamDirectObject),
                              EventParamType(typeEventHotKeyID), nil,
                              MemoryLayout<EventHotKeyID>.size, nil, &id)
            guard id.signature == AppDelegate.hotKeySignature else { return noErr }
            DispatchQueue.main.async {
                let delegate = NSApp.delegate as? AppDelegate
                Trace.log("shortcut-fired", "id=\(id.id)")
                switch id.id {
                case ShortcutAction.voiceNotes.hotKeyID: delegate?.togglePanel()
                case ShortcutAction.dictation.hotKeyID: delegate?.toggleDictationFromShortcut()
                case ShortcutAction.callRecording.hotKeyID: delegate?.toggleCallRecording()
                case ShortcutAction.speedReadSelection.hotKeyID: delegate?.speedReadSelection()
                case ShortcutAction.speedReadAnswer.hotKeyID: delegate?.speedReadAnswer()
                case AppDelegate.escapeHotKeyID: delegate?.cancelDictationFromEscape()
                default: break
                }
            }
            return noErr
        }, 1, &spec, nil, nil)

        applyShortcuts()
    }

    /// Register the current bindings, replacing whatever was registered before.
    ///
    /// Called at launch and again whenever the user edits a shortcut, so a new
    /// binding takes effect immediately rather than at the next launch. The
    /// dictation toggle stays available alongside optional Right Command hold.
    func applyShortcuts() {
        for (action, ref) in registeredHotKeys {
            UnregisterEventHotKey(ref)
            registeredHotKeys[action] = nil
        }
        for action in ShortcutAction.allCases {
            let binding = ShortcutStore.binding(for: action)
            var ref: EventHotKeyRef?
            let id = EventHotKeyID(signature: AppDelegate.hotKeySignature, id: action.hotKeyID)
            let status = RegisterEventHotKey(binding.keyCode, binding.carbonModifiers, id,
                                             GetApplicationEventTarget(), 0, &ref)
            if status == noErr, let ref {
                registeredHotKeys[action] = ref
            } else {
                // Another application already owns it. Say which one of ours is
                // affected rather than failing silently and leaving the user to
                // wonder why nothing happens.
                let message = "\(binding.display) is already taken by another app, so \(action.title.lowercased()) has no shortcut. Pick another in Shortcut > Change shortcuts…"
                lastDictationMessage = message
                recordingHUD.showFailure(message)
            }
        }
        Trace.log("shortcuts-registered", "count=\(registeredHotKeys.count)")
    }

    @objc private func openShortcuts() {
        if shortcutsPanel == nil {
            shortcutsPanel = ShortcutsPanel { [weak self] in self?.applyShortcuts() }
        }
        cancelPendingStart()
        destinations.discardCandidate()
        shortcutsPanel?.present(near: anchorRect())
    }

    func speedReadSelection() { speedReader.readSelection() }
    func speedReadAnswer() { speedReader.readLatestAnswer() }

    static let hotKeySignature: OSType = 0x57415654   // 'WAVT'
}

// `SpeeGuru --speedread-hook`, run by Claude Code's Stop hook: keep the answer
// for the speed reader and exit without starting the app.
if let code = SpeedReaderInbox.commandLine(CommandLine.arguments) { exit(code) }

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.accessory)
app.run()
