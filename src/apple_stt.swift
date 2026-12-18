// apple-stt - transcribe an audio file with Apple's on-device speech engine.
//
// macOS 26's SpeechAnalyzer runs from a file far faster than real time (around
// 60x on Apple Silicon), unlike live dictation, which is bound to the microphone
// stream. It is free, needs no API key, holds nothing in memory between calls,
// and never leaves the machine.
//
// It covers only its own locale list, so the caller identifies the language
// first and routes elsewhere when Apple has no model for it.
//
//   apple-stt --locales            JSON: supported and installed locales
//   apple-stt FILE LOCALE          JSON: {"text": ..., "seconds": ...}
//   apple-stt --install LOCALE     download that locale's on-device assets
//
// Exit codes: 0 ok, 2 locale unsupported, 3 locale not installed, 1 other.

import AVFoundation
import Foundation
import Speech

@available(macOS 26.0, *)
struct Tool {

    /// Emit JSON, or fail loudly. Silently printing nothing and exiting zero
    /// would look to the caller like an empty but successful transcription;
    /// a non-finite timestamp from the framework is enough to trigger it.
    static func emit(_ obj: Any) {
        guard let d = try? JSONSerialization.data(withJSONObject: obj),
              let s = String(data: d, encoding: .utf8) else {
            print(#"{"error": "could not serialise result to JSON"}"#)
            exit(1)
        }
        print(s)
    }

    static func fail(_ message: String, _ code: Int32) -> Never {
        emit(["error": message])
        exit(code)
    }

    static func bcp47(_ l: Locale) -> String { l.identifier(.bcp47) }

    /// The region a bare language code should resolve to. Without this, "en"
    /// picks whatever sorts first, which is en-AU, and the regional models are
    /// not interchangeable.
    static let defaultRegion = [
        "en": "en-US", "de": "de-DE", "es": "es-ES", "fr": "fr-FR",
        "it": "it-IT", "pt": "pt-PT", "zh": "zh-CN", "yue": "yue-CN",
        "ja": "ja-JP", "ko": "ko-KR",
    ]

    /// Match "ro", "ro-RO" and "ro_RO" against the framework's locale list,
    /// preferring an exact hit, then the user's own region, then the language's
    /// conventional default.
    static func resolve(_ wanted: String, in locales: [Locale]) -> Locale? {
        let want = wanted.replacingOccurrences(of: "_", with: "-").lowercased()
        if let exact = locales.first(where: { bcp47($0).lowercased() == want }) {
            return exact
        }
        let lang = want.split(separator: "-").first.map(String.init) ?? want
        let candidates = locales.filter { bcp47($0).lowercased().hasPrefix(lang + "-") }
        if candidates.isEmpty { return nil }

        if let region = Locale.current.region?.identifier,
           let mine = candidates.first(where: {
               bcp47($0).lowercased() == "\(lang)-\(region)".lowercased()
           }) {
            return mine
        }
        if let fallback = defaultRegion[lang],
           let std = candidates.first(where: { bcp47($0).lowercased() == fallback.lowercased() }) {
            return std
        }
        return candidates.first
    }

    static func listLocales() async {
        let supported = await SpeechTranscriber.supportedLocales
        let installed = await SpeechTranscriber.installedLocales
        emit([
            "supported": supported.map(bcp47).sorted(),
            "installed": installed.map(bcp47).sorted(),
        ])
    }

    /// Download the on-device model for a locale so other languages work without
    /// the user hunting through System Settings.
    static func install(_ wanted: String) async {
        let supported = await SpeechTranscriber.supportedLocales
        guard let locale = resolve(wanted, in: supported) else {
            fail("locale \(wanted) not supported by this engine", 2)
        }
        let transcriber = SpeechTranscriber(locale: locale, preset: .transcription)
        do {
            if let request = try await AssetInventory.assetInstallationRequest(
                supporting: [transcriber]) {
                try await request.downloadAndInstall()
            }
            _ = try? await AssetInventory.reserve(locale: locale)
            let installed = await SpeechTranscriber.installedLocales
            emit(["installed": installed.map(bcp47).sorted(),
                  "locale": bcp47(locale)])
        } catch {
            fail("install failed: \(error.localizedDescription)", 1)
        }
    }

    static func transcribe(path: String, wanted: String) async {
        let supported = await SpeechTranscriber.supportedLocales
        guard let locale = resolve(wanted, in: supported) else {
            fail("locale \(wanted) not supported by this engine", 2)
        }
        let installed = await SpeechTranscriber.installedLocales
        guard resolve(bcp47(locale), in: installed) != nil else {
            fail("locale \(bcp47(locale)) supported but not installed", 3)
        }

        let url = URL(fileURLWithPath: path)
        let start = Date()
        do {
            // Ask for time ranges so the caller can split paragraphs on real
            // pauses, exactly as it does for the other engine.
            let transcriber = SpeechTranscriber(
                locale: locale,
                transcriptionOptions: [],
                reportingOptions: [],
                attributeOptions: [.audioTimeRange])
            let analyzer = SpeechAnalyzer(modules: [transcriber])
            let file = try AVAudioFile(forReading: url)
            guard file.length > 0, file.fileFormat.sampleRate > 0 else {
                fail("audio contains no frames", 1)
            }

            // Results stream while the file is consumed, so collect concurrently
            // rather than after finishing.
            // Runs are word-level, so the same pass yields both the sentence
            // segments used for paragraphs and the word timings a diariser
            // needs to place speaker boundaries.
            let collector = Task { () -> ([[String: Any]], [[String: Any]]) in
                var segs: [[String: Any]] = []
                var words: [[String: Any]] = []
                for try await r in transcriber.results {
                    let piece = String(r.text.characters)
                    guard !piece.trimmingCharacters(in: .whitespaces).isEmpty else { continue }
                    var lo = Double.greatestFiniteMagnitude
                    var hi = -Double.greatestFiniteMagnitude
                    for run in r.text.runs {
                        guard let tr = run.audioTimeRange else { continue }
                        let w = String(r.text[run.range].characters)
                        lo = min(lo, tr.start.seconds)
                        hi = max(hi, tr.end.seconds)
                        guard !w.trimmingCharacters(in: .whitespaces).isEmpty else { continue }
                        words.append(["text": w,
                                      "start": tr.start.seconds,
                                      "end": tr.end.seconds])
                    }
                    var seg: [String: Any] = ["text": piece]
                    if lo <= hi {
                        seg["start"] = lo
                        seg["end"] = hi
                    }
                    segs.append(seg)
                }
                return (segs, words)
            }
            if let last = try await analyzer.analyzeSequence(from: file) {
                try await analyzer.finalizeAndFinish(through: last)
            } else {
                try await analyzer.finalizeAndFinishThroughEndOfInput()
            }
            // Deliberately `try`, not `try?`: if the result stream fails while
            // analysis reports success, discarding the error would emit a valid
            // empty transcript and the caller would report "no speech detected"
            // instead of a broken engine.
            let (segments, words) = try await collector.value
            let text = segments.compactMap { $0["text"] as? String }
                .joined()
                .trimmingCharacters(in: .whitespacesAndNewlines)

            emit([
                "text": text,
                "segments": segments,
                "words": words,
                "seconds": Date().timeIntervalSince(start),
                "locale": bcp47(locale),
                "engine": "apple",
            ])
        } catch {
            fail("\(error.localizedDescription)", 1)
        }
    }
}

@main
struct Main {
    static func main() async {
        guard #available(macOS 26.0, *) else {
            print(#"{"error": "needs macOS 26 or later"}"#)
            exit(1)
        }
        let args = Array(CommandLine.arguments.dropFirst())
        switch args.first {
        case "--locales":
            await Tool.listLocales()
        case "--install":
            guard args.count > 1 else { Tool.fail("usage: apple-stt --install LOCALE", 1) }
            await Tool.install(args[1])
        case .some(let path) where !path.hasPrefix("--"):
            guard args.count > 1 else { Tool.fail("usage: apple-stt FILE LOCALE", 1) }
            await Tool.transcribe(path: path, wanted: args[1])
        default:
            Tool.fail("usage: apple-stt (FILE LOCALE | --locales | --install LOCALE)", 1)
        }
    }
}
