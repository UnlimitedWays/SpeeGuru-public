// Two-track call recording: the microphone and the Mac's own output, kept apart.
//
// Why two files and not one. Diarisation on a mixed recording is inference: an
// embedding model clusters voices and is right most of the time, which is what
// `transcribe_local.py` does at 97.7% on this material. If the two sides of a
// call are captured on separate tracks, attribution stops being inference and
// becomes bookkeeping - the microphone track is the person at this Mac, the
// system track is everybody else - and the error rate for "who said this" goes
// to whatever the bleed handling achieves rather than whatever the clustering
// achieves.
//
// Why ScreenCaptureKit rather than a Core Audio process tap or a virtual device.
// One SCStream emits both `.audio` and `.microphone` from one daemon, with one
// set of permissions, and alignment is the whole value of two tracks, so it is
// not something to hand downstream as a problem.
//
// Why an in-process AVAudioEngine microphone is still acceptable as a fallback.
// replayd (the ScreenCaptureKit daemon) can wedge its microphone graph, for
// example after a phone call on the Mac tears down a voice-processing device:
// the stream keeps delivering system audio and silently never delivers the
// microphone again until replayd is killed. When the stream's microphone stalls,
// the mic track switches to AVAudioEngine in this process for the rest of the
// session. That does not open a second clock: SCStream presentation timestamps
// are host time (CMClockGetHostTimeClock), the engine's tap reports the host
// time of each buffer, and the writer places every buffer by timestamp, never
// by sample count. It only runs once the single-stream path has failed.
//
// What this deliberately does not do: it does not mix, it does not gate, it does
// not attempt to remove the speaker bleed that lands in the microphone track.
// Bleed removal belongs to whoever consumes the pair, and the manifest states
// that it is present rather than leaving it to be discovered.

import AVFoundation
import AppKit
import CoreGraphics
import CoreMedia
import ScreenCaptureKit

enum CallRecorderState: Equatable {
    case idle
    case starting
    case recording
    case stopping
}

/// What a finished recording produced. Paths, not audio: nothing here holds a
/// buffer once the files are closed.
struct CallRecording {
    let folder: URL
    let micTrack: URL
    let systemTrack: URL
    let manifest: URL
    let duration: TimeInterval
}

/// A picture taken during a recording, in the call's folder.
struct CallScreenshot {
    let file: URL
    /// When it was taken, on the clock of both tracks.
    let seconds: TimeInterval

    /// "12:52" or "1:02:05", as the transcript stamps its turns.
    var stamp: String { Self.digits(seconds, separator: ":") }

    /// The file's name says the same moment: "screenshot-1252", "screenshot-10205".
    static func baseName(at seconds: TimeInterval) -> String {
        "screenshot-" + digits(seconds, separator: "")
    }

    private static func digits(_ seconds: TimeInterval, separator: String) -> String {
        let whole = max(0, Int(seconds))
        let parts = whole >= 3600
            ? [String(whole / 3600), String(format: "%02d", (whole / 60) % 60)]
            : [String(format: "%02d", whole / 60)]
        return (parts + [String(format: "%02d", whole % 60)]).joined(separator: separator)
    }
}

struct StoredCallRecording: Equatable {
    let folder: URL
    let created: Date
    let duration: TimeInterval
    let complete: Bool
    /// A name the user gave it, kept in the manifest. Nil until renamed.
    var name: String? = nil
    /// Recorded from the microphone alone, without the Mac's sound.
    var microphoneOnly = false

    /// What the saved transcript is called: the user's name for the call, or
    /// "Call 12 Oct 2026 at 14:30".
    var transcriptLabel: String { name ?? dateLabel }

    /// "Call 12 Oct 2026 at 14:30", what an unnamed call is called.
    var dateLabel: String {
        let date = DateFormatter()
        date.locale = Locale.current
        date.dateStyle = .medium
        date.timeStyle = .short
        return (microphoneOnly ? "Recording " : "Call ") + date.string(from: created)
    }

    var menuTitle: String {
        let date = DateFormatter()
        date.locale = Locale.current
        date.dateStyle = .medium
        date.timeStyle = .short
        let seconds = max(0, Int(duration.rounded()))
        let clock = String(format: "%d:%02d", seconds / 60, seconds % 60)
        return (name.map { "\($0)  ·  " } ?? "")
            + "\(date.string(from: created))  ·  \(clock)"
            + (microphoneOnly ? "  ·  microphone" : "") + (complete ? "" : "  ·  incomplete")
    }
}

struct CallMicrophone: Equatable {
    let id: String
    let name: String
}

/// A nil choice follows the macOS default. An explicit uniqueID keeps a
/// Bluetooth headset in high-quality playback mode when another microphone is
/// selected for the call.
enum CallMicrophones {
    static let defaultsKey = "CallMicrophoneDeviceID"

    static func available() -> [CallMicrophone] {
        let devices: [AVCaptureDevice]
        if #available(macOS 14.0, *) {
            devices = AVCaptureDevice.DiscoverySession(
                deviceTypes: [.microphone, .external],
                mediaType: .audio,
                position: .unspecified
            ).devices
        } else {
            devices = AVCaptureDevice.devices(for: .audio)
        }
        var seen = Set<String>()
        return devices.compactMap { device in
            guard seen.insert(device.uniqueID).inserted else { return nil }
            return CallMicrophone(id: device.uniqueID, name: device.localizedName)
        }.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    static func selectedID(defaults: UserDefaults = .standard) -> String? {
        guard let id = defaults.string(forKey: defaultsKey), !id.isEmpty else { return nil }
        return id
    }

    static func select(_ id: String?, defaults: UserDefaults = .standard) {
        if let id, !id.isEmpty { defaults.set(id, forKey: defaultsKey) }
        else { defaults.removeObject(forKey: defaultsKey) }
    }

    static func selectedName(devices: [CallMicrophone] = available(),
                             defaults: UserDefaults = .standard) -> String {
        guard let id = selectedID(defaults: defaults) else { return "System Default" }
        return devices.first { $0.id == id }?.name ?? "Selected microphone unavailable"
    }

    static func selectionProblem(devices: [CallMicrophone] = available(),
                                 defaults: UserDefaults = .standard) -> String? {
        guard let id = selectedID(defaults: defaults), !devices.contains(where: { $0.id == id })
        else { return nil }
        return "The chosen microphone is not connected. Choose another in Settings & Model, Microphone."
    }
}

/// Where recordings go. A folder per call, because a call is a pair of files
/// plus the manifest that says how they line up, and three loose files per call
/// in one directory stops being readable after a week.
enum CallStorage {
    static var root: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Documents", isDirectory: true)
            .appendingPathComponent("SpeeGuru Recordings", isDirectory: true)
    }

    static func newFolder(now: Date = Date()) -> URL {
        let stamp = DateFormatter()
        stamp.dateFormat = "yyyy-MM-dd HHmm-ss"
        stamp.locale = Locale(identifier: "en_US_POSIX")
        return root.appendingPathComponent("Call \(stamp.string(from: now)) \(UUID().uuidString.prefix(8))", isDirectory: true)
    }

    static func summary(for folder: URL) -> StoredCallRecording? {
        let manifest = folder.appendingPathComponent("manifest.json")
        let keys: Set<URLResourceKey> = [.isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey]
        guard let folderValues = try? folder.resourceValues(forKeys: keys),
              folderValues.isDirectory == true, folderValues.isSymbolicLink != true,
              let manifestValues = try? manifest.resourceValues(forKeys: keys),
              manifestValues.isRegularFile == true, manifestValues.isSymbolicLink != true,
              let data = try? Data(contentsOf: manifest),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              object["schema"] as? String == "speeguru.call-recording/1",
              let createdText = object["created"] as? String,
              let created = ISO8601DateFormatter().date(from: createdText),
              let duration = object["duration_seconds"] as? Double,
              duration.isFinite, duration >= 0, duration <= 366 * 24 * 60 * 60 else { return nil }
        let name = (object["name"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return StoredCallRecording(folder: folder, created: created, duration: duration,
                                   complete: object["complete"] as? Bool == true,
                                   name: name?.isEmpty == false ? name : nil,
                                   microphoneOnly: object["mode"] as? String == "microphone")
    }

    enum RenameError: Error { case busy }

    /// Give a saved call a name, or clear it with nil. Only the manifest's
    /// "name" changes; the folder, the audio and any transcript stay put.
    static func rename(_ folder: URL, to name: String?) throws {
        // The backend rewrites the manifest while compressing the tracks and
        // holds this lock meanwhile; never wait on it from the menu.
        let lockPath = folder.appendingPathComponent(".compact.lock").path
        let lock = open(lockPath, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0o600)
        guard lock >= 0 else { throw CocoaError(.fileWriteNoPermission) }
        defer { close(lock) }
        guard flock(lock, LOCK_EX | LOCK_NB) == 0 else { throw RenameError.busy }
        defer { flock(lock, LOCK_UN) }
        let manifest = folder.appendingPathComponent("manifest.json")
        guard (try? manifest.resourceValues(forKeys: [.isSymbolicLinkKey]))?.isSymbolicLink != true,
              var object = try JSONSerialization.jsonObject(
                with: Data(contentsOf: manifest)) as? [String: Any] else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let trimmed = name?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if trimmed.isEmpty {
            object.removeValue(forKey: "name")
        } else {
            object["name"] = String(trimmed.prefix(80))
        }
        let data = try JSONSerialization.data(withJSONObject: object,
                                              options: [.prettyPrinted, .sortedKeys])
        try data.write(to: manifest, options: .atomic)
    }

    static func recent(limit: Int = 8) -> [StoredCallRecording] {
        guard limit > 0,
              let folders = try? FileManager.default.contentsOfDirectory(
                at: root, includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]) else { return [] }
        return folders.compactMap(summary)
            .sorted { $0.created > $1.created }
            .prefix(limit).map { $0 }
    }
}

// The writer places every buffer at its presentation timestamp. Sample-rate
// conversion alone cannot establish alignment: missing buffers must leave holes,
// and delivery order across the two outputs is not timestamp order.
final class TrackWriter {
    static let rate: Double = 48_000
    let label: String
    let url: URL
    private var file: AVAudioFile?
    private var format: AVAudioFormat?
    private var lastPTS: Double?
    private(set) var frames: AVAudioFramePosition = 0
    private(set) var audioFrames: AVAudioFramePosition = 0
    private(set) var gapFrames: AVAudioFramePosition = 0
    private(set) var overlapFrames: AVAudioFramePosition = 0
    private(set) var leadSilenceSeconds: Double = 0
    private(set) var sampleRate: Double = 0
    private(set) var channelCount: UInt32 = 0
    private(set) var firstPTS: Double?
    private(set) var lastEndPTS: Double?
    private(set) var failure: String?
    private var closed = false
    var opened: Bool { sampleRate > 0 }
    var seconds: Double { Double(frames) / Self.rate }

    init(label: String, url: URL) { self.label = label; self.url = url }

    func append(_ incoming: AVAudioPCMBuffer, pts: Double, origin: Double) throws {
        guard !closed else { throw RecorderError.message("\(label) is already closed") }
        guard pts.isFinite, origin.isFinite, incoming.format.sampleRate > 0,
              incoming.frameLength > 0 else {
            throw RecorderError.message("Invalid \(label) audio timestamp or format")
        }
        guard pts >= origin, lastPTS.map({ pts >= $0 }) ?? true else {
            throw RecorderError.message("\(label) timestamps moved backwards")
        }
        let position = (pts - origin) * Self.rate
        guard position < Double(Int64.max), position >= 0 else {
            throw RecorderError.message("\(label) timestamp is out of range")
        }
        let start = AVAudioFramePosition(position.rounded())
        if file == nil { try open(channels: incoming.format.channelCount) }
        guard let format, let file else { throw RecorderError.message("No \(label) writer") }
        // A device change can alter rate, layout or channel count. Convert each
        // packet into the initial output layout, rather than changing the WAV
        // header half way through a call. No converter state spans a PTS gap.
        let converted = try convert(incoming, to: format)
        if firstPTS == nil {
            firstPTS = pts
            leadSilenceSeconds = Double(start) / Self.rate
        }
        if start > frames {
            let gap = start - frames
            // Reject clock corruption rather than allocating hours of silence,
            // unless the user paused this track on purpose.
            guard gap <= AVAudioFramePosition(Self.rate * 60) || allowLongGap else {
                throw RecorderError.message("\(label) capture has a gap longer than 60 seconds")
            }
            if lastPTS != nil { gapFrames += gap }
            try silence(gap)
            allowLongGap = false
        }
        let skip = min(AVAudioFramePosition(converted.frameLength), max(0, frames - start))
        overlapFrames += skip
        let count = converted.frameLength - AVAudioFrameCount(skip)
        if count > 0 {
            guard let sliced = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count),
                  let from = converted.floatChannelData, let to = sliced.floatChannelData else {
                throw RecorderError.message("Could not allocate \(label) audio")
            }
            sliced.frameLength = count
            for channel in 0..<Int(format.channelCount) {
                to[channel].update(from: from[channel].advanced(by: Int(skip)), count: Int(count))
            }
            try file.write(from: sliced)
            frames += AVAudioFramePosition(count)
            audioFrames += AVAudioFramePosition(count)
        }
        lastPTS = pts
        lastEndPTS = max(lastEndPTS ?? pts, pts + Double(incoming.frameLength) / incoming.format.sampleRate)
    }

    private func open(channels: AVAudioChannelCount) throws {
        let target = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                   sampleRate: Self.rate, channels: channels,
                                   interleaved: false)
            ?? CaptureAudioFormat.discreteLayout(channels).flatMap {
                AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Self.rate,
                              interleaved: false, channelLayout: $0)
            }
        guard let target else {
            throw RecorderError.message("Unsupported \(label) channel layout")
        }
        file = try AVAudioFile(forWriting: url, settings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: Self.rate,
            AVNumberOfChannelsKey: channels, AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false,
        ], commonFormat: .pcmFormatFloat32, interleaved: false)
        format = target
        sampleRate = Self.rate
        channelCount = channels
    }

    private func silence(_ count: AVAudioFramePosition) throws {
        guard let format, let file else { return }
        guard let zero = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 48_000) else {
            throw RecorderError.message("Could not allocate silence")
        }
        for channel in 0..<Int(format.channelCount) {
            zero.floatChannelData![channel].initialize(repeating: 0, count: 48_000)
        }
        var remaining = count
        while remaining > 0 {
            let n = AVAudioFrameCount(min(remaining, 48_000))
            zero.frameLength = n
            try file.write(from: zero)
            frames += AVAudioFramePosition(n)
            remaining -= AVAudioFramePosition(n)
        }
    }

    private func convert(_ incoming: AVAudioPCMBuffer, to target: AVAudioFormat) throws -> AVAudioPCMBuffer {
        if incoming.format == target { return incoming }
        // AVAudioConverter maps channels by layout: between discrete layouts
        // (a three-channel voice-processing microphone, then a mono one) it
        // returns silence without an error, and stereo to mono keeps one side.
        // Every channel-count change is remixed here at the source rate; the
        // converter is then left only rate and encoding.
        var input = incoming
        if incoming.format.channelCount != target.channelCount {
            input = try remix(incoming, toChannelsOf: target)
            if input.format == target { return input }
        }
        guard let converter = AVAudioConverter(from: input.format, to: target) else {
            throw RecorderError.message("Cannot convert \(label) device format")
        }
        // Each packet is a complete timestamped interval. Normal priming and
        // end-of-stream flushing compensate the conversion filter delay.
        converter.primeMethod = .normal
        let count = AVAudioFrameCount((Double(input.frameLength) * target.sampleRate
                                      / input.format.sampleRate).rounded())
        guard count > 0, let output = AVAudioPCMBuffer(pcmFormat: target,
                                                     frameCapacity: count + 64) else {
            throw RecorderError.message("Cannot allocate converted \(label) audio")
        }
        var supplied = false
        var error: NSError?
        let result = converter.convert(to: output, error: &error) { _, status in
            if supplied { status.pointee = .endOfStream; return nil }
            supplied = true; status.pointee = .haveData; return input
        }
        if let error { throw error }
        guard result != .error, output.frameLength >= count else {
            throw RecorderError.message("Incomplete sample-rate conversion on \(label)")
        }
        // Rounding belongs to the timestamp interval, not the converter's tail.
        output.frameLength = count
        return output
    }

    /// One input channel goes to every output channel. More than one is mixed
    /// down at equal weight and that mix goes to every output channel: the
    /// channels of a microphone hear one room, and picking some of them could
    /// pick the silent ones. Equal weight rather than favouring the loudest
    /// channel, because a per-buffer choice would switch channels between
    /// buffers and put steps into the track; the cost is a quieter mix when a
    /// channel is silent (about 9.5 dB for one live channel of three).
    private func remix(_ input: AVAudioPCMBuffer, toChannelsOf target: AVAudioFormat) throws -> AVAudioPCMBuffer {
        let rate = input.format.sampleRate
        func planar(_ channels: AVAudioChannelCount, _ layout: AVAudioChannelLayout?) -> AVAudioFormat? {
            if let layout {
                return AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate,
                                     interleaved: false, channelLayout: layout)
            }
            return AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate,
                                 channels: channels, interleaved: false)
                ?? CaptureAudioFormat.discreteLayout(channels).flatMap {
                    AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate,
                                  interleaved: false, channelLayout: $0)
                }
        }
        guard let from = planar(input.format.channelCount, input.format.channelLayout),
              let to = planar(target.channelCount, target.channelLayout),
              from.channelCount == input.format.channelCount,
              to.channelCount == target.channelCount else {
            throw RecorderError.message("Cannot remix \(label) channels")
        }
        // Same channel count, so the converter only changes encoding here.
        let source = try convert(input, to: from)
        let frames = Int(source.frameLength)
        guard let output = AVAudioPCMBuffer(pcmFormat: to, frameCapacity: source.frameLength),
              let read = source.floatChannelData, let write = output.floatChannelData else {
            throw RecorderError.message("Cannot allocate remixed \(label) audio")
        }
        output.frameLength = source.frameLength
        let inputs = Int(from.channelCount), outputs = Int(to.channelCount)
        if inputs == 1 {
            write[0].update(from: read[0], count: frames)
        } else {
            let gain = 1 / Float(inputs)
            write[0].update(repeating: 0, count: frames)
            for channel in 0..<inputs {
                for frame in 0..<frames { write[0][frame] += read[channel][frame] * gain }
            }
        }
        for channel in 1..<max(1, outputs) { write[channel].update(from: write[0], count: frames) }
        return output
    }

    func markFailed(_ message: String) { if failure == nil { failure = message } }
    /// The next gap was a deliberate pause ("Microphone only" on the panel),
    /// however long: filled with silence, not treated as a broken clock.
    var allowLongGap = false
    func close() { file = nil; closed = true }
}

enum RecorderError: LocalizedError {
    case message(String)
    var errorDescription: String? { if case .message(let message) = self { return message }; return nil }
}

/// This transport boundary permits deterministic lifecycle tests without
/// acquiring microphone or screen access. All callbacks run on the given queue.
@available(macOS 15.0, *)
protocol CallCaptureSource: AnyObject {
    func start(audio: @escaping (AVAudioPCMBuffer, Double, Bool) -> Void,
               failed: @escaping (Error) -> Void, completion: @escaping (Error?) -> Void)
    func stop(completion: @escaping (Error?) -> Void)
}

/// A source that can leave the Mac's own sound out, for a recording of only
/// what the microphone hears: a lecture, a meeting in the room, a voice memo.
protocol SystemAudioOptional: AnyObject {
    var capturesSystemAudio: Bool { get set }
    /// Start or stop capturing the Mac's sound while already running.
    func setSystemAudio(_ on: Bool)
}

/// ScreenCaptureKit microphone buffers use the selected device's native format.
/// Preserve that format whenever AVFoundation accepts it. Some devices expose
/// an incomplete linear-PCM ASBD during a call; for those, reconstruct only the
/// fields that AVAudioFormat needs while retaining the stated sample encoding
/// and interleaving. The AudioBufferList must still prove the expected frame
/// count before the buffer is accepted.
struct CaptureAudioFormat {
    private enum PCMEncoding {
        case float32, float64, int16, int32
        var common: AVAudioCommonFormat {
            switch self {
            case .float32: return .pcmFormatFloat32
            case .float64: return .pcmFormatFloat64
            case .int16: return .pcmFormatInt16
            case .int32: return .pcmFormatInt32
            }
        }
    }

    private static func pcmEncoding(_ description: AudioStreamBasicDescription) -> PCMEncoding? {
        guard description.mFormatID == kAudioFormatLinearPCM,
              description.mFormatFlags & kAudioFormatFlagIsBigEndian == 0,
              description.mFormatFlags & kAudioFormatFlagIsPacked != 0 else { return nil }
        if description.mFormatFlags & kAudioFormatFlagIsFloat != 0 {
            if description.mBitsPerChannel == 32 { return .float32 }
            if description.mBitsPerChannel == 64 { return .float64 }
        } else if description.mFormatFlags & kAudioFormatFlagIsSignedInteger != 0 {
            if description.mBitsPerChannel == 16 { return .int16 }
            if description.mBitsPerChannel == 32 { return .int32 }
        }
        return nil
    }

    static func discreteLayout(_ channels: AVAudioChannelCount) -> AVAudioChannelLayout? {
        guard channels > 0, channels <= 0xFFFF else { return nil }
        let tag = kAudioChannelLayoutTag_DiscreteInOrder | AudioChannelLayoutTag(channels)
        return AVAudioChannelLayout(layoutTag: tag)
    }

    static func exact(_ description: AudioStreamBasicDescription) -> AVAudioFormat? {
        guard description.mFormatID == kAudioFormatLinearPCM else { return nil }
        var exact = description
        if let format = AVAudioFormat(streamDescription: &exact),
           format.commonFormat != .otherFormat { return format }
        guard let layout = discreteLayout(description.mChannelsPerFrame),
              let format = AVAudioFormat(streamDescription: &exact, channelLayout: layout),
              format.commonFormat != .otherFormat else { return nil }
        return format
    }

    static func normalizedLinearPCM(_ description: AudioStreamBasicDescription) -> AVAudioFormat? {
        guard description.mSampleRate.isFinite, description.mSampleRate > 0,
              description.mChannelsPerFrame > 0,
              let encoding = pcmEncoding(description) else { return nil }
        let interleaved = description.mFormatFlags & kAudioFormatFlagIsNonInterleaved == 0
        return AVAudioFormat(commonFormat: encoding.common,
                             sampleRate: description.mSampleRate,
                             channels: description.mChannelsPerFrame,
                             interleaved: interleaved)
            ?? discreteLayout(description.mChannelsPerFrame).flatMap {
                AVAudioFormat(commonFormat: encoding.common,
                              sampleRate: description.mSampleRate,
                              interleaved: interleaved, channelLayout: $0)
            }
    }

    static func wrap(_ description: AudioStreamBasicDescription,
                     frames: Int,
                     bufferList: UnsafePointer<AudioBufferList>,
                     microphone: Bool) throws -> AVAudioPCMBuffer {
        var candidates: [AVAudioFormat] = []
        if let exact = exact(description) { candidates.append(exact) }
        if microphone, let normalized = normalizedLinearPCM(description),
           !candidates.contains(where: { $0 == normalized }) {
            candidates.append(normalized)
        }
        for format in candidates {
            if bufferListSupports(format: format, frames: frames, bufferList: bufferList),
               let pcm = AVAudioPCMBuffer(pcmFormat: format, bufferListNoCopy: bufferList),
               Int(pcm.frameLength) == frames {
                return pcm
            }
        }
        throw RecorderError.message("Capture delivered an unsupported audio format ("
                                    + diagnostic(description, frames: frames,
                                                 bufferList: bufferList) + ")")
    }

    /// An owned copy, byte for byte, of a buffer that expires when its
    /// callback returns (ScreenCaptureKit's no-copy wrappers, engine taps).
    static func copy(_ pcm: AVAudioPCMBuffer) throws -> AVAudioPCMBuffer {
        let list = UnsafeMutableAudioBufferListPointer(pcm.mutableAudioBufferList)
        guard let copy = AVAudioPCMBuffer(pcmFormat: pcm.format, frameCapacity: pcm.frameLength) else {
            throw RecorderError.message("Cannot retain capture audio")
        }
        copy.frameLength = pcm.frameLength
        let destination = UnsafeMutableAudioBufferListPointer(copy.mutableAudioBufferList)
        guard destination.count == list.count else { throw RecorderError.message("Cannot copy capture audio") }
        for index in 0..<list.count {
            guard let from = list[index].mData, let to = destination[index].mData,
                  destination[index].mDataByteSize >= list[index].mDataByteSize else {
                throw RecorderError.message("Cannot copy capture audio")
            }
            to.copyMemory(from: from, byteCount: Int(list[index].mDataByteSize))
        }
        return copy
    }

    /// Zero the first `frames` frames of a buffer this process owns. Zero is
    /// silence in every encoding and layout accepted above.
    static func silence(_ pcm: AVAudioPCMBuffer, frames: Int) {
        let bytes = frames * Int(pcm.format.streamDescription.pointee.mBytesPerFrame)
        for buffer in UnsafeMutableAudioBufferListPointer(pcm.mutableAudioBufferList) {
            guard let data = buffer.mData else { continue }
            memset(data, 0, min(bytes, Int(buffer.mDataByteSize)))
        }
    }

    static func bufferListSupports(format: AVAudioFormat,
                                   frames: Int,
                                   bufferList: UnsafePointer<AudioBufferList>) -> Bool {
        guard frames > 0 else { return false }
        let description = format.streamDescription.pointee
        let (expectedBytes, overflow) = Int(description.mBytesPerFrame)
            .multipliedReportingOverflow(by: frames)
        guard !overflow, expectedBytes > 0, expectedBytes <= Int(UInt32.max) else { return false }
        let buffers = UnsafeMutableAudioBufferListPointer(
            UnsafeMutablePointer(mutating: bufferList))
        let channels = Int(format.channelCount)
        if format.isInterleaved {
            guard buffers.count == 1, Int(buffers[0].mNumberChannels) == channels else { return false }
        } else {
            guard buffers.count == channels,
                  buffers.allSatisfy({ $0.mNumberChannels == 1 }) else { return false }
        }
        return buffers.allSatisfy {
            $0.mData != nil && Int($0.mDataByteSize) >= expectedBytes
        }
    }

    static func diagnostic(_ description: AudioStreamBasicDescription,
                           frames: Int? = nil,
                           bufferList: UnsafePointer<AudioBufferList>? = nil) -> String {
        let id = String(format: "0x%08X", description.mFormatID)
        var parts = ["rate=\(description.mSampleRate)",
                     "channels=\(description.mChannelsPerFrame)", "format=\(id)",
                     "flags=0x\(String(description.mFormatFlags, radix: 16))",
                     "bits=\(description.mBitsPerChannel)",
                     "bytesPerFrame=\(description.mBytesPerFrame)",
                     "bytesPerPacket=\(description.mBytesPerPacket)",
                     "framesPerPacket=\(description.mFramesPerPacket)"]
        if let frames { parts.append("sampleFrames=\(frames)") }
        if let bufferList {
            let buffers = UnsafeMutableAudioBufferListPointer(
                UnsafeMutablePointer(mutating: bufferList))
            let layout = buffers.map { "\($0.mNumberChannels)x\($0.mDataByteSize)" }.joined(separator: ",")
            parts.append("buffers=[\(layout)]")
        }
        return parts.joined(separator: ", ")
    }
}

@available(macOS 15.0, *)
private final class ScreenCallCapture: NSObject, CallCaptureSource, SystemAudioOptional,
                                       SCStreamOutput, SCStreamDelegate {
    var capturesSystemAudio = true
    private var config: SCStreamConfiguration?
    private let queue: DispatchQueue
    private let microphoneDeviceID: String?
    private var stream: SCStream?
    private var cancelled = false
    private var starting = false
    private var stopping = false
    private var stopped = false
    private var waiters: [(Error?) -> Void] = []
    private var audio: ((AVAudioPCMBuffer, Double, Bool) -> Void)?
    private var failed: ((Error) -> Void)?
    init(queue: DispatchQueue, microphoneDeviceID: String?) {
        self.queue = queue
        self.microphoneDeviceID = microphoneDeviceID
    }

    func start(audio: @escaping (AVAudioPCMBuffer, Double, Bool) -> Void,
               failed: @escaping (Error) -> Void, completion: @escaping (Error?) -> Void) {
        self.audio = audio; self.failed = failed
        // Fixed now: a pause during set-up must not leave the stream with no
        // system output to resume later.
        let addSystemOutput = capturesSystemAudio
        SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: false) {
            [weak self] content, error in
            guard let self else { return }
            self.queue.async {
                guard !self.cancelled else { return }
                if let error { completion(error); return }
                guard let display = content?.displays.first else {
                    completion(RecorderError.message("No display is available for system audio capture")); return
                }
                let filter = SCContentFilter(display: display, excludingWindows: [])
                let config = SCStreamConfiguration()
                config.capturesAudio = self.capturesSystemAudio
                config.excludesCurrentProcessAudio = true
                config.sampleRate = 48_000; config.channelCount = 2
                config.captureMicrophone = true
                config.microphoneCaptureDeviceID = self.microphoneDeviceID
                config.width = 64; config.height = 64
                config.minimumFrameInterval = CMTime(value: 1, timescale: 1)
                config.queueDepth = 3; config.showsCursor = false
                self.config = config
                let created = SCStream(filter: filter, configuration: config, delegate: self)
                do {
                    if addSystemOutput {
                        try created.addStreamOutput(self, type: .audio, sampleHandlerQueue: self.queue)
                    }
                    try created.addStreamOutput(self, type: .microphone, sampleHandlerQueue: self.queue)
                    try created.addStreamOutput(self, type: .screen, sampleHandlerQueue: self.queue)
                } catch { completion(error); return }
                self.stream = created; self.starting = true
                created.startCapture { [weak self] error in
                    guard let self else { return }
                    self.queue.async {
                        self.starting = false
                        if let error {
                            self.stream = nil
                            completion(error)
                            self.finishStop(error)
                        } else if self.cancelled {
                            self.stopCapture()
                        } else {
                            completion(nil)
                        }
                    }
                }
            }
        }
    }

    func setSystemAudio(_ on: Bool) {
        queue.async {
            self.capturesSystemAudio = on
            // A recording started microphone-only has no system output to
            // resume; the recorder never offers that.
            guard let stream = self.stream, let config = self.config else { return }
            config.capturesAudio = on
            // Best effort: the recorder drops system buffers while paused
            // anyway, so a refused update costs battery, never privacy.
            stream.updateConfiguration(config) { _ in }
        }
    }

    func stop(completion: @escaping (Error?) -> Void) {
        if stopped { completion(nil); return }
        waiters.append(completion)
        cancelled = true
        if !starting { stopCapture() }
    }
    private func stopCapture() {
        guard !stopping else { return }
        guard let stream else { finishStop(nil); return }
        stopping = true
        stream.stopCapture { [weak self] error in
            guard let self else { return }
            self.queue.async { self.finishStop(error) }
        }
    }
    private func finishStop(_ error: Error?) {
        self.stream = nil; stopped = true
        let callbacks = waiters; waiters.removeAll()
        callbacks.forEach { $0(error) }
    }
    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
                of type: SCStreamOutputType) {
        guard self.stream === stream, !stopped, type == .audio || type == .microphone else { return }
        guard sampleBuffer.isValid, CMSampleBufferGetNumSamples(sampleBuffer) > 0 else { return }
        guard let asbd = sampleBuffer.formatDescription?.audioStreamBasicDescription else {
            failed?(RecorderError.message(
                "Capture delivered an unsupported audio format (missing format description)"))
            return
        }
        do {
            try sampleBuffer.withAudioBufferList { list, _ in
                let pcm = try CaptureAudioFormat.wrap(
                    asbd, frames: CMSampleBufferGetNumSamples(sampleBuffer),
                    bufferList: list.unsafePointer, microphone: type == .microphone)
                audio?(pcm, sampleBuffer.presentationTimeStamp.seconds, type == .microphone)
            }
        } catch { failed?(error) }
    }
    func stream(_ stream: SCStream, didStopWithError error: Error) {
        queue.async { [weak self] in
            guard let self, self.stream === stream, !self.stopped else { return }
            self.failed?(error)
            self.finishStop(error)
        }
    }
}

/// The microphone captured in this process, used only while the stream's own
/// microphone has stalled. Timestamps are host-time seconds, the clock SCStream
/// presentation timestamps use. start and stop return at once: Core Audio work
/// must not hold the recorder queue, which the menu reads synchronously. Every
/// callback runs on the queue given to the factory, with buffers the receiver
/// owns; `started` runs once, with nil when the engine is running.
protocol MicrophoneFallbackSource: AnyObject {
    func start(audio: @escaping (AVAudioPCMBuffer, Double) -> Void,
               failed: @escaping (Error) -> Void,
               started: @escaping (Error?) -> Void)
    func stop()
}

final class EngineMicrophoneFallback: MicrophoneFallbackSource {
    private let queue: DispatchQueue
    /// Owns the engine. A slow or wedged HAL blocks this queue, never the recorder's.
    private let work = DispatchQueue(label: "local.speeguru.callrecorder.microphone")
    private let deviceID: String?
    private var engine: AVAudioEngine?
    private var observer: NSObjectProtocol?
    private var stopped = false

    init(queue: DispatchQueue, deviceID: String?) {
        self.queue = queue
        self.deviceID = deviceID
    }

    /// AVCaptureDevice.uniqueID for an audio device is its Core Audio UID.
    static func audioDevice(uid: String) -> AudioDeviceID? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyTranslateUIDToDevice,
            mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var qualifier = uid as CFString
        var device = AudioDeviceID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        let status = withUnsafeMutablePointer(to: &qualifier) {
            AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address,
                                       UInt32(MemoryLayout<CFString>.size), $0, &size, &device)
        }
        guard status == noErr, device != kAudioObjectUnknown else { return nil }
        return device
    }

    func start(audio: @escaping (AVAudioPCMBuffer, Double) -> Void,
               failed: @escaping (Error) -> Void,
               started: @escaping (Error?) -> Void) {
        let queue = self.queue
        work.async { [self] in
            guard !stopped, engine == nil else { return }
            do {
                try run(audio: audio, failed: failed)
                queue.async { started(nil) }
            } catch {
                queue.async { started(error) }
            }
        }
    }

    private func run(audio: @escaping (AVAudioPCMBuffer, Double) -> Void,
                     failed: @escaping (Error) -> Void) throws {
        let engine = AVAudioEngine()
        let input = engine.inputNode
        // The same device the stream was told to use; nil follows the default.
        if let deviceID {
            guard var device = Self.audioDevice(uid: deviceID) else {
                throw RecorderError.message("the selected microphone is not connected")
            }
            guard let unit = input.audioUnit else {
                throw RecorderError.message("the microphone input unit is unavailable")
            }
            let status = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice,
                                              kAudioUnitScope_Global, 0, &device,
                                              UInt32(MemoryLayout<AudioDeviceID>.size))
            guard status == noErr else {
                throw RecorderError.message("the selected microphone could not be opened (\(status))")
            }
        }
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw RecorderError.message("no usable microphone input format")
        }
        let queue = self.queue
        // Tap buffers are valid only inside the block: copy before leaving it.
        // A nil format takes the node's own, which after a device change is
        // safer than restating one the engine could assert against.
        input.installTap(onBus: 0, bufferSize: 4096, format: nil) { buffer, when in
            guard buffer.frameLength > 0 else { return }
            guard when.isHostTimeValid else {
                queue.async { failed(RecorderError.message("the microphone gave no host-time timestamp")) }
                return
            }
            let pts = AVAudioTime.seconds(forHostTime: when.hostTime)
            do {
                let owned = try CaptureAudioFormat.copy(buffer)
                queue.async { audio(owned, pts) }
            } catch { queue.async { failed(error) } }
        }
        // A device, default-input or rate change stops the engine. Posted on
        // any thread, so the engine is looked at on its own queue, and one
        // still running is ignored: a change is often posted as input starts.
        observer = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) { [weak self] _ in
            self?.work.async { [weak self] in
                guard let self, !self.stopped, let engine = self.engine, !engine.isRunning else { return }
                queue.async { failed(RecorderError.message("the microphone's configuration changed")) }
            }
        }
        engine.prepare()
        do { try engine.start() } catch {
            input.removeTap(onBus: 0)
            if let observer { NotificationCenter.default.removeObserver(observer) }
            observer = nil
            throw error
        }
        self.engine = engine
    }

    func stop() {
        work.async { [self] in
            stopped = true
            if let observer { NotificationCenter.default.removeObserver(observer) }
            observer = nil
            guard let engine else { return }
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
            self.engine = nil
        }
    }
}

/// Mutable capture state and all file writes are confined to one serial queue.
/// UI consumers receive callbacks only on the main queue.
@available(macOS 15.0, *)
final class CallRecorder {
    var onStateChange: ((CallRecorderState) -> Void)?
    var onFinished: ((CallRecording) -> Void)?
    var onError: ((String) -> Void)?
    /// The call goes on, but something the user wants to know now rather than
    /// after hanging up. Main queue, at most once a session.
    var onWarning: ((String) -> Void)?
    /// The microphone was lost, or came back: read `isMicrophoneLost`. Main queue.
    var onMicrophoneChange: (() -> Void)?
    static let microphoneLostWarning = "Your microphone is not being recorded. The other side still is."
    private let queue = DispatchQueue(label: "local.speeguru.callrecorder")
    private let queueKey = DispatchSpecificKey<Bool>()
    private let sourceFactory: (DispatchQueue, String?) -> CallCaptureSource
    private let microphoneDeviceID: () -> String?
    private let permissionCheck: () -> String?
    private let destinationFactory: () -> URL
    private var currentState: CallRecorderState = .idle
    private var source: CallCaptureSource?
    private var session: UUID?
    private var mic: TrackWriter?
    private var system: TrackWriter?
    private var folder: URL?
    private var startedAt: Date?
    private var originPTS: Double?
    private var firstMicPTS: Double?
    private var firstSystemPTS: Double?
    private struct Held { let pcm: AVAudioPCMBuffer; let pts: Double; let isMic: Bool; let viaFallback: Bool }
    private var pending: [Held] = []
    private var pendingBytes = 0
    private var terminalError: String?
    private var stopWaiters: [() -> Void] = []
    private var startupDeadline: DispatchWorkItem?
    private var selectedMicrophoneDeviceID: String?

    // Microphone recovery. All on the recorder queue; times are uptime seconds,
    // which stand still while the Mac sleeps rather than reading as a stall.
    private let fallbackFactory: (DispatchQueue, String?) -> MicrophoneFallbackSource
    private let micStallTimeout: TimeInterval
    private let quietStartTimeout: TimeInterval
    private let fallbackTimeout: TimeInterval
    private let fallbackRetryDelays: [TimeInterval]
    private let startupTimeout: TimeInterval
    private enum MicSource: String {
        case stream = "screencapturekit"
        case fallback = "in-process-avaudioengine"
    }
    /// Which capture the mic track takes. One per span, never interleaved: the
    /// fallback has it only from its first buffer until it fails.
    private var micSource: MicSource = .stream
    private var stallTimer: DispatchSourceTimer?
    private var captureRunningAt: Double?
    /// Every stream microphone buffer, taken or not: it says whether the
    /// stream is alive when the fallback stops.
    private var lastStreamMicAt: Double?
    private var lastSystemAt: Double?
    private var fallback: MicrophoneFallbackSource?
    private var fallbackRequestedAt: Double?
    private var fallbackStartedAt: Double?
    private var lastFallbackAt: Double?
    private var retry: DispatchWorkItem?
    /// Why the microphone is being recovered; nil when it is not.
    private var recovery: String?
    private var failedAttempts = 0
    /// Every attempt failed and the stream is silent. Cleared if it comes back.
    private var micLost = false
    /// The mic track could not be written: nothing more goes to it.
    private var micIntakeStopped = false
    /// Nothing from the microphone is reaching the recording, and every way of
    /// getting it back has failed.
    var isMicrophoneLost: Bool { synchronized { micLost || micIntakeStopped } }
    private var warned = false
    private var fallbackErrors: [String] = []
    private var micSwitches: [(to: MicSource, reason: String, after: TimeInterval, pts: Double?)] = []
    /// Spans with no microphone, as host-time PTS; nil start is frame zero,
    /// nil end the end of the recording.
    private var micHoles: [(start: Double?, end: Double?)] = []
    private var streamMicFrames: AVAudioFramePosition = 0
    private var fallbackMicFrames: AVAudioFramePosition = 0
    /// Frame zero no longer waits for a microphone that may never come.
    private var originIgnoresMic = false
    static let stalledAtStart = "screencapturekit-microphone-stalled-at-start"
    static let stalledMidRecording = "screencapturekit-microphone-stalled-mid-recording"
    static let fallbackFailedReason = "in-process-microphone-failed"
    static let fallbackRestartedReason = "in-process-microphone-restarted"

    /// This session records the microphone alone, without the Mac's sound.
    private var microphoneOnly = false
    var isMicrophoneOnly: Bool { synchronized { microphoneOnly } }
    /// A call whose Mac sound the user paused mid-recording ("Microphone only"
    /// on the panel). The system track gets silence for the paused time.
    private var systemPaused = false
    private var systemEverPaused = false
    var isSystemAudioPaused: Bool { synchronized { systemPaused } }
    /// Losing the microphone loses the whole recording when this is false.
    private var capturesSystem: Bool { !microphoneOnly && !systemPaused }

    func setSystemAudioPaused(_ paused: Bool) {
        synchronized {
            guard !microphoneOnly, currentState == .starting || currentState == .recording,
                  paused != systemPaused else { return }
            // Muted, the Mac's sound is all there is to record.
            if paused && microphoneMuted { return }
            systemPaused = paused
            if paused { systemEverPaused = true } else { system?.allowLongGap = true }
            (source as? SystemAudioOptional)?.setSystemAudio(!paused)
            // Paused with the microphone already gone records nothing at all.
            if paused, micLost || micIntakeStopped, let id = session {
                fail(micIntakeStopped ? (mic?.failure ?? lostMessage()) : lostMessage(), session: id)
            }
        }
    }

    // Muting the user's microphone. It keeps running and its buffers are still
    // written, as silence: the tracks stay aligned, a muted microphone never
    // looks like a stalled one, and unmuting is immediate.
    private let hostTime: () -> Double
    private var microphoneMuted = false
    /// Host time of the last unmute. Buffers arrive well after they were
    /// captured, so one heard before this moment can still be on its way.
    private var unmutedAt: Double?
    /// In host time; a nil end is the end of the recording.
    private var mutedSpans: [(start: Double, end: Double?)] = []
    var isMicrophoneMuted: Bool { synchronized { microphoneMuted } }

    /// Refused where the microphone is all that is being recorded: a recording
    /// always hears something.
    func setMicrophoneMuted(_ on: Bool) {
        synchronized {
            guard !microphoneOnly, !systemPaused,
                  currentState == .starting || currentState == .recording,
                  on != microphoneMuted else { return }
            let now = hostTime()
            microphoneMuted = on
            if on {
                mutedSpans.append((start: now, end: nil))
            } else {
                unmutedAt = now
                mutedSpans[mutedSpans.count - 1].end = now
            }
        }
    }

    /// A microphone buffer with whatever was captured while muted silenced.
    /// Muted, that is all of it, whatever its timestamp.
    private func silencingMuted(_ pcm: AVAudioPCMBuffer, pts: Double) throws -> AVAudioPCMBuffer {
        var silent = Int(pcm.frameLength)
        if !microphoneMuted {
            guard let unmutedAt else { return pcm }
            let before = ((unmutedAt - pts) * pcm.format.sampleRate).rounded(.up)
            if before <= 0 { return pcm }
            if before < Double(silent) { silent = Int(before) }
        }
        // ScreenCaptureKit's buffers are not ours to write to.
        let copy = try CaptureAudioFormat.copy(pcm)
        CaptureAudioFormat.silence(copy, frames: silent)
        return copy
    }

    // Pictures of windows taken during the recording.
    private var screenshots: [CallScreenshot] = []

    /// Where to put a picture about to be taken: hidden, in the folder of the
    /// call being recorded. Nil when none is.
    func beginScreenshot() -> (session: UUID, file: URL)? {
        synchronized { () -> (session: UUID, file: URL)? in
            guard currentState == .starting || currentState == .recording,
                  let session, let folder else { return nil }
            return (session, folder.appendingPathComponent(".screenshot-\(UUID().uuidString).png"))
        }
    }

    /// Give a picture its name and its place in the recording. Nil, leaving the
    /// file alone, when the recording it was taken for has ended.
    func addScreenshot(_ temporary: URL, session id: UUID,
                       at moment: Double) throws -> CallScreenshot? {
        try synchronized { () throws -> CallScreenshot? in
            guard session == id, let folder else { return nil }
            let seconds = max(0, originPTS.map { moment - $0 } ?? elapsed)
            let base = CallScreenshot.baseName(at: seconds)
            var file = folder.appendingPathComponent(base + ".png")
            var copy = 2
            while FileManager.default.fileExists(atPath: file.path) {
                file = folder.appendingPathComponent("\(base)-\(copy).png")
                copy += 1
            }
            try FileManager.default.moveItem(at: temporary, to: file)
            let screenshot = CallScreenshot(file: file, seconds: seconds)
            screenshots.append(screenshot)
            return screenshot
        }
    }

    /// Sees every buffer of both tracks, on the recorder's queue, before it is
    /// written. Used only for the live transcript. ScreenCaptureKit's buffers
    /// expire when the callback returns, so the tap must finish with the buffer
    /// before returning, and it must be quick: it holds up the recording.
    private var liveTap: ((AVAudioPCMBuffer, Bool) -> Void)?
    var state: CallRecorderState { synchronized { currentState } }
    func setLiveTap(_ tap: ((AVAudioPCMBuffer, Bool) -> Void)?) { synchronized { liveTap = tap } }
    var elapsed: TimeInterval { synchronized { startedAt.map { Date().timeIntervalSince($0) } ?? 0 } }

    /// micStallTimeout: no stream microphone for this long while the Mac's
    /// sound flows is a stall. quietStartTimeout: the first microphone buffer
    /// may take this long when there is no Mac sound to prove the stream runs
    /// (a Bluetooth headset can take seconds to change profile).
    /// fallbackTimeout: the in-process microphone's silence limit once started.
    /// fallbackRetryDelays: the waits before each restart; then it gives up.
    /// hostTime: now, on the clock of the buffers' timestamps.
    init(sourceFactory: ((DispatchQueue, String?) -> CallCaptureSource)? = nil,
         microphoneDeviceID: @escaping () -> String? = { nil },
         permissionCheck: (() -> String?)? = nil, destinationFactory: (() -> URL)? = nil,
         fallbackFactory: ((DispatchQueue, String?) -> MicrophoneFallbackSource)? = nil,
         micStallTimeout: TimeInterval = 3, quietStartTimeout: TimeInterval = 8,
         fallbackTimeout: TimeInterval = 5, fallbackRetryDelays: [TimeInterval] = [1, 2, 4],
         startupTimeout: TimeInterval = 15,
         hostTime: @escaping () -> Double = { CMClockGetTime(CMClockGetHostTimeClock()).seconds }) {
        self.sourceFactory = sourceFactory ?? {
            ScreenCallCapture(queue: $0, microphoneDeviceID: $1)
        }
        self.fallbackFactory = fallbackFactory ?? {
            EngineMicrophoneFallback(queue: $0, deviceID: $1)
        }
        self.micStallTimeout = micStallTimeout
        self.quietStartTimeout = quietStartTimeout
        self.fallbackTimeout = fallbackTimeout
        self.fallbackRetryDelays = fallbackRetryDelays
        self.startupTimeout = startupTimeout
        self.hostTime = hostTime
        self.microphoneDeviceID = microphoneDeviceID
        self.permissionCheck = permissionCheck ?? { CallRecorder.missingPermission() }
        self.destinationFactory = destinationFactory ?? { CallStorage.newFolder() }
        queue.setSpecific(key: queueKey, value: true)
    }
    private func synchronized<T>(_ body: () throws -> T) rethrows -> T {
        try DispatchQueue.getSpecific(key: queueKey) == true ? body() : queue.sync(execute: body)
    }
    private func setState(_ value: CallRecorderState) {
        guard value != currentState else { return }
        currentState = value
        DispatchQueue.main.async { [weak self] in self?.onStateChange?(value) }
    }
    static var hasSystemAudioPermission: Bool { CGPreflightScreenCaptureAccess() }

    static var hasMicrophonePermission: Bool {
        AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
    }

    /// The one place allowed to raise a system dialog, called from the menu.
    static func requestPermissions(_ done: @escaping (Bool) -> Void) {
        AVCaptureDevice.requestAccess(for: .audio) { _ in
            DispatchQueue.main.async {
                // Returns immediately once granted; otherwise it opens the
                // pane, because macOS will not re-prompt for a denied grant.
                let ok = CGRequestScreenCaptureAccess()
                done(ok && hasMicrophonePermission)
            }
        }
    }

    /// What is missing, phrased for a menu, or nil when nothing is.
    static func missingPermission() -> String? {
        if !hasMicrophonePermission && !hasSystemAudioPermission {
            return "Recording needs the microphone and Screen Recording."
        }
        if !hasMicrophonePermission { return "Recording needs the microphone." }
        if !hasSystemAudioPermission {
            // macOS applies a new Screen Recording grant only to a process
            // started after it, so a running SpeeGuru keeps asking until it is
            // reopened. Saying so is the difference between one step and a loop.
            return "Recording the Mac's own sound needs Screen Recording. "
                + "After turning SpeeGuru on in System Settings, quit and reopen SpeeGuru."
        }
        return nil
    }

    func start(microphoneOnly: Bool = false) {
        synchronized {
            guard currentState == .idle else { return }
            self.microphoneOnly = microphoneOnly
            systemPaused = false
            systemEverPaused = false
            microphoneMuted = false; unmutedAt = nil; mutedSpans = []
            screenshots = []
            if let missing = permissionCheck() { report(missing); return }
            let destination = destinationFactory()
            do {
                try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(),
                                                        withIntermediateDirectories: true)
                guard !FileManager.default.fileExists(atPath: destination.path) else {
                    throw RecorderError.message("Recording destination already exists")
                }
                try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: false)
            } catch { report("Could not create recording: \(error.localizedDescription)"); return }
            folder = destination; startedAt = Date()
            mic = TrackWriter(label: "mic", url: destination.appendingPathComponent("mic.wav"))
            system = TrackWriter(label: "system", url: destination.appendingPathComponent("system.wav"))
            let id = UUID(); session = id
            terminalError = nil; originPTS = nil; firstMicPTS = nil; firstSystemPTS = nil
            pending.removeAll(); pendingBytes = 0
            stallTimer?.cancel(); stallTimer = nil; retry?.cancel(); retry = nil
            micSource = .stream; captureRunningAt = nil; lastStreamMicAt = nil; lastSystemAt = nil
            fallback = nil; fallbackRequestedAt = nil; fallbackStartedAt = nil; lastFallbackAt = nil
            recovery = nil; failedAttempts = 0; micLost = false; micIntakeStopped = false
            warned = false; fallbackErrors = []; micSwitches = []; micHoles = []
            streamMicFrames = 0; fallbackMicFrames = 0; originIgnoresMic = false
            selectedMicrophoneDeviceID = microphoneDeviceID()
            let made = sourceFactory(queue, selectedMicrophoneDeviceID); source = made
            (made as? SystemAudioOptional)?.capturesSystemAudio = !microphoneOnly
            setState(.starting)
            let deadline = DispatchWorkItem { [weak self] in
                guard let self, self.session == id, self.originPTS == nil,
                      self.currentState != .stopping else { return }
                self.startupExpired(session: id)
            }
            startupDeadline = deadline
            queue.asyncAfter(deadline: .now() + startupTimeout, execute: deadline)
            made.start(audio: { [weak self] pcm, pts, isMic in
                guard let self, self.session == id else { return }
                self.receive(pcm, pts: pts, isMic: isMic, session: id)
            }, failed: { [weak self] error in
                guard let self, self.session == id else { return }
                self.fail(error.localizedDescription, session: id)
            }, completion: { [weak self] error in
                guard let self, self.session == id else { return }
                if let error { self.fail(error.localizedDescription, session: id) }
                else if self.currentState == .starting {
                    self.setState(.recording)
                    self.watchMicrophone(session: id)
                }
            })
        }
    }

    /// Safe for applicationShouldTerminate: completion runs on main only after
    /// the capture has stopped and files plus manifest have been finalized.
    func stop(completion: (() -> Void)? = nil) {
        synchronized {
            if currentState == .idle {
                if let completion { DispatchQueue.main.async(execute: completion) }
                return
            }
            if let completion { stopWaiters.append(completion) }
            guard currentState != .stopping, let id = session else { return }
            setState(.stopping)
            startupDeadline?.cancel(); startupDeadline = nil
            stallTimer?.cancel(); stallTimer = nil
            retry?.cancel(); retry = nil
            // No new microphone buffers; those already queued are still taken,
            // as the stream's are, because the reference lives until finish.
            fallback?.stop()
            guard let source else { finish(session: id); return }
            source.stop { [weak self] error in
                guard let self, self.session == id else { return }
                if let error, self.terminalError == nil { self.terminalError = error.localizedDescription }
                // Drain audio already submitted before stop completion.
                self.queue.async { self.finish(session: id) }
            }
        }
    }

    private func fail(_ message: String, session id: UUID) {
        guard session == id else { return }
        if terminalError == nil { terminalError = message }
        stop()
    }

    private func receive(_ delivered: AVAudioPCMBuffer, pts: Double, isMic: Bool,
                         viaFallback: Bool = false, session id: UUID) {
        dispatchPrecondition(condition: .onQueue(queue))
        guard session == id, delivered.frameLength > 0 else { return }
        // Whatever a source delivers, a microphone-only session keeps only
        // the microphone: no system.wav the manifest does not list.
        if (microphoneOnly || systemPaused) && !isMic { return }
        if isMic {
            if micIntakeStopped { return }
            if !viaFallback {
                lastStreamMicAt = Self.uptime()
                // The fallback keeps the track while it delivers.
                if micSource == .fallback { return }
                if recovery != nil || micLost { streamResumed() }
            }
        } else {
            lastSystemAt = Self.uptime()
        }
        // Before anything else sees it: nothing said while muted is written,
        // held for later or shown as live text.
        let pcm: AVAudioPCMBuffer
        do { pcm = try isMic ? silencingMuted(delivered, pts: pts) : delivered } catch {
            trackFailed(isMic: isMic, error.localizedDescription, session: id); return
        }
        liveTap?(pcm, isMic)
        guard pts.isFinite else {
            trackFailed(isMic: isMic, "Capture timestamp is not finite", session: id); return
        }
        if isMic { if firstMicPTS == nil { firstMicPTS = pts } }
        else { if firstSystemPTS == nil { firstSystemPTS = pts } }
        do {
            if originPTS == nil {
                // Retain copies only until both first timestamps are known;
                // ScreenCaptureKit's no-copy buffers expire after the callback.
                let list = UnsafeMutableAudioBufferListPointer(pcm.mutableAudioBufferList)
                let bytes = list.reduce(0) { $0 + Int($1.mDataByteSize) }
                guard pendingBytes + bytes <= 16 * 1024 * 1024 else {
                    let message = "The second audio track did not arrive; startup buffer is full"
                    (isMic ? mic : system)?.markFailed(message)
                    fail(message, session: id); return
                }
                let copy: AVAudioPCMBuffer
                do { copy = try CaptureAudioFormat.copy(pcm) } catch {
                    trackFailed(isMic: isMic, error.localizedDescription, session: id); return
                }
                pending.append(Held(pcm: copy, pts: pts, isMic: isMic, viaFallback: viaFallback))
                pendingBytes += bytes
                try settleOrigin()
            } else {
                try append(pcm, pts: pts, isMic: isMic, viaFallback: viaFallback)
            }
        } catch {
            // Only the system track throws this far; see append.
            fail(error.localizedDescription, session: id)
        }
    }

    private func trackFailed(isMic: Bool, _ message: String, session id: UUID) {
        if isMic { micFailed(message, session: id); return }
        system?.markFailed(message)
        fail(message, session: id)
    }

    /// Frame zero is the earliest first timestamp, fixed once every track the
    /// session still waits for has delivered one. Never later than a buffer
    /// already held, so none lands before it.
    private func settleOrigin() throws {
        guard originPTS == nil else { return }
        if !originIgnoresMic && firstMicPTS == nil { return }
        if !(microphoneOnly || systemPaused) && firstSystemPTS == nil { return }
        guard let first = [firstMicPTS, firstSystemPTS].compactMap({ $0 }).min() else { return }
        originPTS = first
        startupDeadline?.cancel(); startupDeadline = nil
        try flushPending()
    }

    /// Nothing usable arrived in time. The Mac's sound arriving without the
    /// microphone is a microphone problem, not a reason to lose the call.
    private func startupExpired(session id: UUID) {
        let limit = String(format: "%g", startupTimeout)
        if !microphoneOnly, firstSystemPTS != nil, firstMicPTS == nil {
            declareStall(Self.stalledAtStart, session: id)
            guard session == id, currentState != .stopping else { return }
            originIgnoresMic = true
            Trace.log("call-mic-missing-at-deadline", "recording the Mac's sound without waiting for it")
            do { try settleOrigin() } catch { fail(error.localizedDescription, session: id) }
            return
        }
        fail(microphoneOnly
             ? "No microphone audio arrived within \(limit) seconds"
             : "Both audio tracks did not arrive within \(limit) seconds", session: id)
    }

    private static func uptime() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

    /// From the moment the stream reports capture running. Not from the first
    /// system buffer: a microphone-only session has none.
    private func watchMicrophone(session id: UUID) {
        captureRunningAt = Self.uptime()
        let tick = max(0.01, min(micStallTimeout, fallbackTimeout) / 4)
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + tick, repeating: tick, leeway: .milliseconds(Int(tick * 100)))
        timer.setEventHandler { [weak self] in self?.checkMicrophone(session: id) }
        stallTimer?.cancel(); stallTimer = timer
        timer.resume()
    }

    private func checkMicrophone(session id: UUID) {
        guard session == id, currentState == .recording, !micIntakeStopped else { return }
        let now = Self.uptime()
        if fallback != nil {
            if let started = fallbackStartedAt {
                if now - (lastFallbackAt ?? started) >= fallbackTimeout {
                    let limit = String(format: "%g", fallbackTimeout)
                    fallbackFailed(lastFallbackAt == nil ? "no audio within \(limit) seconds"
                                                         : "it stopped delivering audio", session: id)
                }
            } else if let requested = fallbackRequestedAt, now - requested >= 2 * fallbackTimeout {
                // A HAL that never answers holds the engine's queue, not this one.
                fallbackFailed("it did not start within \(String(format: "%g", 2 * fallbackTimeout)) seconds",
                               session: id)
            }
            return
        }
        guard micSource == .stream, recovery == nil, !micLost else { return }
        // With the Mac's sound flowing, the stream is demonstrably running and
        // a silent microphone is the microphone. Without that evidence (no Mac
        // sound, or none lately) wait: a Bluetooth headset changing profile can
        // hold the first microphone buffer for several seconds.
        if capturesSystem {
            guard let system = lastSystemAt, now - system < micStallTimeout else { return }
        }
        if let last = lastStreamMicAt {
            if now - last >= micStallTimeout { declareStall(Self.stalledMidRecording, session: id) }
        } else if let running = captureRunningAt,
                  now - running >= (capturesSystem ? micStallTimeout : quietStartTimeout) {
            declareStall(Self.stalledAtStart, session: id)
        }
    }

    private func declareStall(_ reason: String, session id: UUID) {
        guard session == id, currentState != .stopping, recovery == nil, !micLost,
              !micIntakeStopped, micSource == .stream, fallback == nil else { return }
        recovery = reason; failedAttempts = 0
        openHole()
        Trace.log("call-mic-stalled", "reason=\(reason) after="
                  + String(format: "%.1f", startedAt.map { Date().timeIntervalSince($0) } ?? 0) + "s")
        requestFallback(session: id)
    }

    /// A fresh engine every attempt: a stopped one is not restarted in place.
    private func requestFallback(session id: UUID) {
        guard session == id, recovery != nil, fallback == nil, !micIntakeStopped,
              currentState == .starting || currentState == .recording else { return }
        retry = nil
        let made = fallbackFactory(queue, selectedMicrophoneDeviceID)
        fallback = made
        fallbackRequestedAt = Self.uptime(); fallbackStartedAt = nil; lastFallbackAt = nil
        made.start(audio: { [weak self, weak made] pcm, pts in
            guard let self, let made, self.session == id, self.fallback === made else { return }
            self.receiveFallback(pcm, pts: pts, session: id)
        }, failed: { [weak self, weak made] error in
            guard let self, let made, self.session == id, self.fallback === made else { return }
            self.fallbackFailed(error.localizedDescription, session: id)
        }, started: { [weak self, weak made] error in
            guard let self, let made, self.session == id, self.fallback === made else { return }
            if let error { self.fallbackFailed(error.localizedDescription, session: id); return }
            // The silence limit counts from here: a slow start is not a silent microphone.
            self.fallbackStartedAt = Self.uptime()
            Trace.log("call-mic-fallback-started", "in-process AVAudioEngine, "
                      + (self.selectedMicrophoneDeviceID == nil ? "system-default" : "explicit-device"))
        })
    }

    private func receiveFallback(_ pcm: AVAudioPCMBuffer, pts: Double, session id: UUID) {
        guard !micIntakeStopped else { return }
        lastFallbackAt = Self.uptime()
        if micSource == .stream {
            switchMic(to: .fallback, reason: recovery ?? Self.stalledMidRecording, pts: pts)
            recovery = nil; failedAttempts = 0
        }
        // Frame zero went ahead without the microphone; a buffer before it
        // has nowhere to go and must not fail the call.
        if let originPTS, pts < originPTS { return }
        receive(pcm, pts: pts, isMic: true, viaFallback: true, session: id)
    }

    private func fallbackFailed(_ detail: String, session id: UUID) {
        guard session == id, currentState != .stopping, !micIntakeStopped else { return }
        fallbackErrors.append(detail)
        Trace.log("call-mic-fallback-failed", detail)
        abandonFallback()
        if micSource == .fallback {
            // The stream's buffers are taken again from its next one.
            openHole()
            switchMic(to: .stream, reason: Self.fallbackFailedReason, pts: mic?.lastEndPTS)
            if streamAlive() { return }
            recovery = Self.fallbackRestartedReason; failedAttempts = 0
        }
        guard recovery != nil else { return }
        failedAttempts += 1
        guard failedAttempts <= fallbackRetryDelays.count else { giveUpMic(session: id); return }
        let delay = fallbackRetryDelays[failedAttempts - 1]
        Trace.log("call-mic-fallback-retry", "attempt=\(failedAttempts + 1) in=\(delay)s")
        let work = DispatchWorkItem { [weak self] in self?.requestFallback(session: id) }
        retry = work
        queue.asyncAfter(deadline: .now() + delay, execute: work)
    }

    private func streamAlive() -> Bool {
        lastStreamMicAt.map { Self.uptime() - $0 < micStallTimeout } ?? false
    }

    private func lostMessage() -> String {
        "The microphone could not be captured: macOS's screen-capture microphone stalled "
            + "and the direct capture also failed (\(fallbackErrors.last ?? "no audio"))"
    }

    /// Every attempt failed. The call keeps the Mac's sound; the stream's
    /// microphone is still taken if it comes back.
    private func giveUpMic(session id: UUID) {
        recovery = nil
        if streamAlive() { return }
        micLost = true
        Trace.log("call-mic-lost", fallbackErrors.last ?? "")
        // Without the Mac's sound there is nothing left to record.
        if !capturesSystem { fail(lostMessage(), session: id); return }
        warnOnce()
        microphoneChanged()
        originIgnoresMic = true
        do { try settleOrigin() } catch { fail(error.localizedDescription, session: id) }
    }

    /// The mic track could not be written. The microphone is lost for the
    /// session; the call is not, while the Mac's sound is being recorded.
    private func micFailed(_ message: String, session id: UUID) {
        guard session == id, !micIntakeStopped else { return }
        micIntakeStopped = true
        mic?.markFailed(message)
        Trace.log("call-mic-write-failed", message)
        abandonFallback()
        recovery = nil
        openHole()
        if !capturesSystem { fail(message, session: id); return }
        warnOnce()
        microphoneChanged()
        originIgnoresMic = true
        do { try settleOrigin() } catch { fail(error.localizedDescription, session: id) }
    }

    private func streamResumed() {
        Trace.log("call-mic-stream-resumed", recovery ?? "after the microphone was lost")
        abandonFallback()
        let wasLost = micLost
        recovery = nil; micLost = false; failedAttempts = 0
        if wasLost { microphoneChanged() }
    }

    private func abandonFallback() {
        retry?.cancel(); retry = nil
        fallback?.stop(); fallback = nil
        fallbackRequestedAt = nil; fallbackStartedAt = nil; lastFallbackAt = nil
    }

    private func switchMic(to target: MicSource, reason: String, pts: Double?) {
        micSource = target
        micSwitches.append((target, reason, startedAt.map { Date().timeIntervalSince($0) } ?? 0, pts))
        Trace.log("call-mic-switched", "to=\(target.rawValue) reason=\(reason)")
    }

    private func openHole() {
        guard micHoles.last.map({ $0.end != nil }) ?? true else { return }
        micHoles.append((start: mic?.lastEndPTS, end: nil))
    }

    private func microphoneChanged() {
        DispatchQueue.main.async { [weak self] in self?.onMicrophoneChange?() }
    }

    private func warnOnce() {
        guard !warned else { return }
        warned = true
        DispatchQueue.main.async { [weak self] in self?.onWarning?(Self.microphoneLostWarning) }
    }

    /// Throws only for the system track: a microphone that cannot be written
    /// loses the microphone, not the call.
    private func append(_ pcm: AVAudioPCMBuffer, pts: Double, isMic: Bool, viaFallback: Bool) throws {
        guard let originPTS, let track = isMic ? mic : system else { return }
        if isMic && micIntakeStopped { return }
        let before = track.audioFrames
        do { try track.append(pcm, pts: pts, origin: originPTS) }
        catch {
            if isMic, let id = session { micFailed(error.localizedDescription, session: id); return }
            track.markFailed(error.localizedDescription); throw error
        }
        guard isMic else { return }
        if viaFallback { fallbackMicFrames += track.audioFrames - before }
        else { streamMicFrames += track.audioFrames - before }
        // A hole ends where the microphone is heard again.
        if let open = micHoles.last, open.end == nil { micHoles[micHoles.count - 1].end = pts }
    }
    private func flushPending() throws {
        let buffers = pending; pending.removeAll(); pendingBytes = 0
        for held in buffers {
            try append(held.pcm, pts: held.pts, isMic: held.isMic, viaFallback: held.viaFallback)
        }
    }

    private func finish(session id: UUID) {
        guard session == id, let folder, let mic, let system else { return }
        // Preserve any partial recording, including startup audio from just one
        // track. Empty and failed attempts get an explanatory manifest, never a
        // recursive deletion of a folder that might contain valuable audio.
        if originPTS == nil { originPTS = [firstMicPTS, firstSystemPTS].compactMap { $0 }.min() }
        do { try flushPending() }
        catch { if terminalError == nil { terminalError = error.localizedDescription } }
        // A recovered microphone leaves only holes, listed in the manifest. One
        // still missing at the end makes the recording incomplete.
        if micLost { mic.markFailed(lostMessage()) }
        else if recovery != nil {
            mic.markFailed("The microphone could not be captured: macOS's screen-capture microphone "
                           + "stalled and the direct capture had not delivered audio before the recording stopped")
        }
        if mic.audioFrames == 0 { mic.markFailed("No microphone audio arrived") }
        if system.audioFrames == 0 && !microphoneOnly && !systemEverPaused {
            system.markFailed("No system audio arrived")
        }
        mic.close(); system.close()
        // A microphone-only session stopped by its microphone states it twice.
        var problems: [String] = []
        for problem in [terminalError, mic.failure, system.failure].compactMap({ $0 })
        where !problems.contains(problem) { problems.append(problem) }
        let manifest = folder.appendingPathComponent("manifest.json")
        var resultError = problems.isEmpty ? nil : problems.joined(separator: "; ")
        do { try writeManifest(to: manifest, mic: mic, system: system, errors: problems) }
        catch { resultError = "Could not save recording manifest: \(error.localizedDescription)" }
        let recording = CallRecording(folder: folder, micTrack: mic.url, systemTrack: system.url,
                                      manifest: manifest, duration: max(mic.seconds, system.seconds))
        session = nil; source = nil; self.folder = nil; self.mic = nil; self.system = nil
        startedAt = nil; pending.removeAll(); pendingBytes = 0; microphoneMuted = false
        startupDeadline?.cancel(); startupDeadline = nil
        stallTimer?.cancel(); stallTimer = nil; retry?.cancel(); retry = nil; fallback = nil
        let callbacks = stopWaiters; stopWaiters.removeAll()
        setState(.idle)
        DispatchQueue.main.async { [weak self] in
            if let resultError { self?.onError?("Recording incomplete: \(resultError). Files kept in \(folder.path)") }
            else { self?.onFinished?(recording) }
            callbacks.forEach { $0() }
        }
    }

    private func writeManifest(to url: URL, mic: TrackWriter, system: TrackWriter,
                               errors: [String]) throws {
        func describe(_ track: TrackWriter, role: String) -> [String: Any] {
            var result: [String: Any] = [
                "file": track.url.lastPathComponent, "role": role,
                "sample_rate": track.sampleRate, "channels": Int(track.channelCount),
                "frames": track.frames, "audio_frames": track.audioFrames, "seconds": track.seconds,
                "lead_silence_seconds": track.leadSilenceSeconds,
                "gap_frames": track.gapFrames, "overlap_frames_trimmed": track.overlapFrames,
                "encoding": "WAV, 16-bit signed integer PCM, little endian",
            ]
            if let first = track.firstPTS { result["first_pts_seconds"] = first }
            if let end = track.lastEndPTS { result["last_end_pts_seconds"] = end }
            if let failure = track.failure { result["error"] = failure }
            return result
        }
        let duration = max(mic.seconds, system.seconds)
        var manifest: [String: Any] = [
            "schema": "speeguru.call-recording/1",
            "created": ISO8601DateFormatter().string(from: startedAt ?? Date()),
            "duration_seconds": duration, "sample_rate": TrackWriter.rate,
            "complete": errors.isEmpty,
            "alignment": "Both tracks use the earliest first presentation timestamp as frame zero. "
                       + "Every buffer is placed on that 48 kHz timeline; gaps are silence and overlaps trimmed.",
            "timing": ["method": "presentation-timestamps-v1", "sample_rate": TrackWriter.rate,
                       "origin_pts_seconds": originPTS ?? 0, "timestamp_quantization_frames": 1] as [String: Any],
            "capture": "single ScreenCaptureKit stream, SCStreamOutputType.audio and .microphone",
            "microphone_selection": selectedMicrophoneDeviceID == nil ? "system-default" : "explicit-device",
            "known_bleed": "Microphone audio may contain acoustic playback bleed. System audio includes "
                         + "all other apps, including notifications and any microphone monitoring.",
            "tracks": ["mic": describe(mic, role: "microphone input"),
                       "system": describe(system, role: "Mac audio output, this app excluded")],
        ]
        if systemEverPaused && system.audioFrames > 0 {
            manifest["system_audio_paused"] = true      // silence where it was paused
        }
        let micOnlyFile = microphoneOnly || (systemEverPaused && system.audioFrames == 0)
        if micOnlyFile {
            // Recorded without the Mac's sound: one track, no system.wav.
            manifest["mode"] = "microphone"
            manifest["tracks"] = ["mic": describe(mic, role: "microphone input")]
            manifest["capture"] = "single ScreenCaptureKit stream, SCStreamOutputType.microphone only"
        }
        // What actually produced the mic track, by frames written, not by
        // what was attempted.
        let source: String
        switch (streamMicFrames > 0, fallbackMicFrames > 0) {
        case (true, true): source = "mixed"
        case (false, true): source = MicSource.fallback.rawValue
        case (true, false): source = MicSource.stream.rawValue
        case (false, false): source = "none"
        }
        var micCapture: [String: Any] = [
            "source": source, "screencapturekit_frames": streamMicFrames,
            "in_process_frames": fallbackMicFrames,
        ]
        let origin = originPTS
        func timeline(_ pts: Double?) -> Double? {
            guard let pts, let origin else { return nil }
            return max(0, pts - origin)
        }
        if !micSwitches.isEmpty {
            micCapture["switches"] = micSwitches.map { change -> [String: Any] in
                var entry: [String: Any] = ["to": change.to.rawValue, "reason": change.reason,
                                            "after_seconds": change.after]
                if let at = timeline(change.pts) { entry["track_seconds"] = at }
                return entry
            }
        }
        if let first = micSwitches.first(where: { $0.to == .fallback }) {
            micCapture["switched_after_seconds"] = first.after
            micCapture["reason"] = first.reason
        }
        if origin != nil {
            // Silence on the mic track where no microphone was captured.
            let holes = micHoles.compactMap { hole -> [String: Double]? in
                let start = timeline(hole.start) ?? 0
                let end = timeline(hole.end) ?? duration
                return end > start ? ["start_seconds": start, "end_seconds": end] : nil
            }
            if !holes.isEmpty { micCapture["holes"] = holes }
            // Silence on the mic track where the user asked for it.
            let muted = mutedSpans.compactMap { span -> [String: Double]? in
                let start = timeline(span.start) ?? 0
                let end = min(timeline(span.end) ?? duration, duration)
                return end > start ? ["start_seconds": start, "end_seconds": end] : nil
            }
            if !muted.isEmpty { micCapture["muted"] = muted }
        }
        if !fallbackErrors.isEmpty { micCapture["fallback_errors"] = fallbackErrors }
        if fallbackMicFrames > 0 {
            manifest["capture"] = micOnlyFile
                ? "ScreenCaptureKit SCStreamOutputType.microphone, and in-process AVAudioEngine "
                  + "microphone capture where it stalled, placed by host-time timestamp"
                : "ScreenCaptureKit stream for SCStreamOutputType.audio; microphone from "
                  + "SCStreamOutputType.microphone, and in-process AVAudioEngine capture where it "
                  + "stalled, all placed by host-time timestamp"
        }
        manifest["microphone_capture"] = micCapture
        if !screenshots.isEmpty {
            manifest["screenshots"] = screenshots.map {
                ["file": $0.file.lastPathComponent, "seconds": $0.seconds] as [String: Any]
            }
        }
        if !errors.isEmpty { manifest["errors"] = errors }
        let data = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: url, options: .atomic)
    }
    private func report(_ message: String) {
        DispatchQueue.main.async { [weak self] in self?.onError?(message) }
    }
}
