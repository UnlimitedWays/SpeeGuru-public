// Live dictation using the macOS Speech framework.
//
// SpeeGuru requires Apple's on-device recognition. It fails explicitly when a
// local language model is unavailable and never falls back to Apple servers.
//
// This type owns the microphone and the recognizer and nothing else. It knows
// nothing about where text goes, which is what keeps the focus rules in one
// place: it reports a finished transcript and lets the delegate decide.

import AppKit
import AVFoundation
import Speech

enum DictationState {
    case idle
    case authorizing
    case recording
    case finalizing
}

final class LiveDictation: NSObject {
    /// Fired for every state change. The delegate drives its own interface from
    /// this; nothing here touches the screen.
    var onStateChange: ((DictationState) -> Void)?
    /// A finished, non-empty transcript.
    var onResult: ((String) -> Void)?
    /// The session ended without a transcript, for a reason worth telling the
    /// user about.
    var onError: ((String) -> Void)?
    /// The session was abandoned before it recorded anything, so there is
    /// nothing to report and nothing to insert.
    var onCancel: (() -> Void)?
    /// The failed recording was kept at `failedRecordingURL` for a retry.
    /// Called only for the session it belongs to, never for a cancelled one.
    var onRecordingKept: (() -> Void)?
    /// Microphone level, 0...1, for the indicator. Throttled to roughly 15 a
    /// second: this only has to look alive, not be a measurement.
    var onLevel: ((Float) -> Void)?

    /// Created for a session and destroyed with it.
    ///
    /// This must not be a long-lived capture. `stop()` halts processing but does
    /// not give the input device back, and holding a Bluetooth headset's
    /// microphone forces the whole device from A2DP into Hands-Free Profile:
    /// mono, 16 kHz, in both directions. Measured on this machine with Galaxy
    /// Buds3 - output sat at 1 channel and 16000 Hz for as long as SpeeGuru was
    /// running, and returned to 2 channels and 44100 Hz the moment it quit. A
    /// dictation app that quietly ruins the sound of everything else is not
    /// worth having, so the capture only exists while it is recording.
    private var capture: MicrophoneCapture?
    private var recognizer: SFSpeechRecognizer?
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var finalizeTimeout: DispatchWorkItem?
    private var latestText = ""
    private var generation = 0
    private var lastLevelSentAt: TimeInterval = 0
    private var recordingStartedAt: Date?
    private var recordingFile: AVAudioFile?
    private var recordingURL: URL?

    /// Dictation stops only when the user stops or cancels it. The old five
    /// minute safety timer cut off intentional long dictation and was presented
    /// as an engine limit even though neither local path requires that ceiling.
    /// How long to wait for the final result after the microphone is closed.
    private let finalizeSeconds: TimeInterval = 4

    var localeIdentifier = "en-US"
    var languageName = "English"
    var requiresOnDeviceRecognition = true

    /// When false, the microphone is recorded to a file and handed to the local
    /// Parakeet pipeline on stop instead of being streamed to Apple's engine.
    var useAppleRecognizer = true
    /// Transcribes a finished recording. Injected so this type keeps knowing
    /// nothing about subprocesses; the delegate owns that.
    var transcribeRecording: ((URL, @escaping (Result<String, Error>) -> Void) -> Void)?

    private(set) var state: DictationState = .idle {
        didSet {
            guard state != oldValue else { return }
            Trace.log("dictation-state", "\(oldValue) -> \(state)")
            onStateChange?(state)
        }
    }


    /// Open the microphone chosen in Settings & Model, or the macOS default
    /// when none is chosen. See `MicrophoneCapture` for why this is not an
    /// AVAudioEngine.
    private func openMicrophone() -> MicrophoneCapture? {
        let made = MicrophoneCapture(deviceUID: CallMicrophones.selectedID())
        capture = made
        return made
    }

    /// Start the capture and move to recording once audio is flowing. A capture
    /// that ends on its own (device unplugged, runtime error) finalizes what
    /// was already heard, the same as the user stopping.
    private func startCapture(_ capture: MicrophoneCapture, run: Int,
                              onBuffer: @escaping (AVAudioPCMBuffer) -> Void) {
        capture.start(onBuffer: onBuffer, onInterrupted: { [weak self] in
            guard let self, run == self.generation, self.state == .recording else { return }
            self.stop()
        }, started: { [weak self] running in
            guard let self, run == self.generation, self.state == .authorizing else { return }
            guard running else {
                self.fail("The microphone (\(capture.deviceName)) could not be started.")
                return
            }
            self.recordingStartedAt = Date()
            self.state = .recording
            NSSound(named: "Tink")?.play()
        })
    }

    // MARK: Control

    func toggle() {
        switch state {
        case .idle: requestPermissions()
        case .recording: stop()
        case .authorizing, .finalizing: break
        }
    }

    func start() {
        guard state == .idle else { return }
        requestPermissions()
    }

    /// The audio of the last local dictation whose transcription failed. Kept
    /// so it can be retried instead of spoken again: replaced by the next
    /// failure, deleted once a retry works, and swept after an hour.
    static var failedRecordingURL: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("SpeeGuru", isDirectory: true)
            .appendingPathComponent("failed-dictation.wav")
    }
    static let failedRecordingLifetime: TimeInterval = 60 * 60

    /// The kept recording if it is still within its hour, otherwise nothing,
    /// and an expired one is deleted on the way.
    static func retryableRecording() -> URL? {
        let url = failedRecordingURL
        guard let modified = (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?
                .contentModificationDate else { return nil }
        guard Date().timeIntervalSince(modified) < failedRecordingLifetime else {
            try? FileManager.default.removeItem(at: url)
            return nil
        }
        return url
    }

    /// Recordings left by quitting mid-dictation. Called at launch, when no
    /// session can be running; the kept failed recording is not touched.
    static func removeAbandonedRecordings() {
        let directory = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("SpeeGuru", isDirectory: true)
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        for name in names where name.hasPrefix("dictation-") && name.hasSuffix(".wav") {
            try? FileManager.default.removeItem(at: directory.appendingPathComponent(name))
        }
    }

    /// Throw the session away, in any state: nothing is transcribed, nothing
    /// is inserted, and the recording is deleted. A local transcription
    /// already running finishes in its own process and is ignored.
    func cancel() {
        guard state != .idle else { return }
        Trace.log("dictation-cancelled", "from=\(state)")
        cleanUp()
        state = .idle
        onCancel?()
    }

    func stopAndFinalize() {
        switch state {
        case .authorizing:
            cleanUp()
            state = .idle
            onCancel?()
        case .recording:
            stop()
        case .idle, .finalizing:
            break
        }
    }


    // MARK: Permissions

    /// Ask for whatever is missing, in order, and let macOS own the dialogs.
    ///
    /// SpeeGuru never shows its own message next to a system permission prompt.
    /// It only speaks up when macOS will not: when permission has already been
    /// refused, there is no system dialog and the user would otherwise get
    /// silence.
    private func requestPermissions() {
        state = .authorizing
        // Parakeet needs the microphone and nothing else. Asking for Speech
        // Recognition when no Apple engine will be used would be requesting a
        // permission the app is not going to exercise.
        guard useAppleRecognizer else {
            requestMicrophonePermission()
            return
        }
        let speechStatus = SFSpeechRecognizer.authorizationStatus()
        switch speechStatus {
        case .authorized:
            requestMicrophonePermission()
        case .notDetermined:
            SFSpeechRecognizer.requestAuthorization { [weak self] status in
                DispatchQueue.main.async {
                    guard let self, self.state == .authorizing else { return }
                    guard status == .authorized else {
                        self.fail("Speech Recognition is off for SpeeGuru. Turn it on in System Settings, Privacy & Security, Speech Recognition.")
                        return
                    }
                    self.requestMicrophonePermission()
                }
            }
        case .denied, .restricted:
            fail("Speech Recognition is off for SpeeGuru. Turn it on in System Settings, Privacy & Security, Speech Recognition.")
        @unknown default:
            fail("macOS did not report whether Speech Recognition is allowed.")
        }
    }

    private func requestMicrophonePermission() {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            beginRecording()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { [weak self] allowed in
                DispatchQueue.main.async {
                    guard let self, self.state == .authorizing else { return }
                    if allowed {
                        self.beginRecording()
                    } else {
                        self.fail("The microphone is off for SpeeGuru. Turn it on in System Settings, Privacy & Security, Microphone.")
                    }
                }
            }
        case .denied, .restricted:
            fail("The microphone is off for SpeeGuru. Turn it on in System Settings, Privacy & Security, Microphone.")
        @unknown default:
            fail("macOS did not report whether the microphone is allowed.")
        }
    }

    // MARK: Recording

    private func beginRecording() {
        guard state == .authorizing else { return }
        guard useAppleRecognizer else {
            beginLocalRecording()
            return
        }
        let locale = Locale(identifier: localeIdentifier)
        guard let recognizer = SFSpeechRecognizer(locale: locale) else {
            fail("\(languageName) dictation is not available on this version of macOS.")
            return
        }
        guard !requiresOnDeviceRecognition || recognizer.supportsOnDeviceRecognition else {
            fail("On-device \(languageName) recognition is not installed, and SpeeGuru will not send audio to Apple. Add \(languageName) in System Settings, Keyboard, Dictation, then try again.")
            return
        }
        guard recognizer.isAvailable else {
            fail("\(languageName) dictation is temporarily unavailable on this Mac.")
            return
        }

        generation += 1
        let run = generation
        latestText = ""
        self.recognizer = recognizer

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.requiresOnDeviceRecognition = requiresOnDeviceRecognition
        request.taskHint = .dictation
        request.addsPunctuation = true
        self.request = request

        guard let capture = openMicrophone() else {
            fail("No usable microphone was found.")
            return
        }

        task = recognizer.recognitionTask(with: request) { [weak self] result, error in
            DispatchQueue.main.async {
                guard let self, run == self.generation else { return }
                self.handleRecognition(result: result, error: error)
            }
        }

        startCapture(capture, run: run) { [weak self] buffer in
            request.append(buffer)
            self?.publishLevel(from: buffer)
        }
    }

    // MARK: Recording for the local engine

    /// Record the microphone to a file, to be transcribed once the user stops.
    ///
    /// Parakeet is not a streaming engine here: it reads a finished recording.
    /// That means no words appear while talking and a short wait at the end,
    /// which is the honest trade for the quality, and why Apple stays the
    /// default. Nothing else about the session differs - same microphone, same
    /// indicator, same frozen destination, same insertion path.
    private func beginLocalRecording() {
        generation += 1
        let run = generation
        latestText = ""

        guard let capture = openMicrophone() else {
            fail("No usable microphone was found.")
            return
        }
        let format = MicrophoneCapture.format

        // Written into the app's own caches directory rather than /tmp, and
        // deleted as soon as it has been transcribed. Audio of someone talking
        // is not something to leave lying around.
        let directory = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("SpeeGuru", isDirectory: true)
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("dictation-\(run).wav")

        do {
            // 16-bit signed integer, the format the local pipeline converts to
            // anyway, so nothing is resampled twice.
            let settings: [String: Any] = [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: format.sampleRate,
                AVNumberOfChannelsKey: format.channelCount,
                AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsFloatKey: false,
                AVLinearPCMIsBigEndianKey: false,
            ]
            let file = try AVAudioFile(forWriting: url, settings: settings)
            recordingFile = file
            recordingURL = url
        } catch {
            fail("The recording file could not be created: \(error.localizedDescription)")
            return
        }

        // The file is captured by the closure rather than read through self on
        // the audio queue; stopping the capture drains that queue and drops the
        // closure before the file is closed and read.
        guard let file = recordingFile else {
            fail("The recording file could not be created.")
            return
        }
        startCapture(capture, run: run) { [weak self] buffer in
            try? file.write(from: buffer)
            self?.publishLevel(from: buffer)
        }
    }

    /// Hand the finished recording to the local pipeline.
    private func finishLocalRecording() {
        guard let url = recordingURL else {
            fail("The recording was lost before it could be transcribed.")
            return
        }
        let seconds = recordingFile.map {
            $0.fileFormat.sampleRate > 0 ? Double($0.length) / $0.fileFormat.sampleRate : 0
        } ?? 0
        recordingFile = nil                      // close the file before reading it
        guard seconds >= 0.2 else {
            fail("The recording was too short or contained no microphone audio. Hold Right Command until the meter moves, then release.")
            return
        }
        guard let transcribeRecording else {
            fail("No local transcription engine is configured.")
            return
        }
        let run = generation
        Trace.log("local-transcribe-started")
        transcribeRecording(url) { [weak self] result in
            DispatchQueue.main.async {
                guard let self, run == self.generation, self.state == .finalizing else {
                    try? FileManager.default.removeItem(at: url)
                    return
                }
                switch result {
                case .success(let text):
                    try? FileManager.default.removeItem(at: url)
                    self.latestText = text
                    self.complete()
                case .failure(let error):
                    // Keep the audio for Retry Last Failed Dictation rather
                    // than make someone say it all again.
                    let kept = Self.failedRecordingURL
                    try? FileManager.default.removeItem(at: kept)
                    if (try? FileManager.default.moveItem(at: url, to: kept)) == nil {
                        try? FileManager.default.removeItem(at: url)
                    } else {
                        self.onRecordingKept?()
                    }
                    self.fail("Local transcription failed: \(error.localizedDescription)")
                }
            }
        }
    }

    /// Root mean square of one buffer, mapped onto a rough decibel scale so quiet
    /// speech still moves the meter.
    ///
    /// Runs on the audio thread, so it does arithmetic and nothing else: no
    /// allocation, no locks, and the only hop to the main queue is rate limited.
    private func publishLevel(from buffer: AVAudioPCMBuffer) {
        guard let channel = buffer.floatChannelData?[0] else { return }
        let count = Int(buffer.frameLength)
        guard count > 0 else { return }
        var sum: Float = 0
        for index in 0..<count {
            let sample = channel[index]
            sum += sample * sample
        }
        let rms = (sum / Float(count)).squareRoot()
        let decibels = 20 * log10(max(rms, 1e-7))
        let normalized = max(0, min(1, (decibels + 55) / 45))

        let now = Date().timeIntervalSinceReferenceDate
        guard now - lastLevelSentAt > 0.066 else { return }
        lastLevelSentAt = now
        DispatchQueue.main.async { [weak self] in
            guard let self, self.state == .recording else { return }
            self.onLevel?(normalized)
        }
    }

    private func handleRecognition(result: SFSpeechRecognitionResult?, error: Error?) {
        if let result {
            latestText = result.bestTranscription.formattedString
            if result.isFinal {
                complete()
                return
            }
        }
        guard error != nil, state == .recording || state == .finalizing else { return }
        // Anything already recognized is worth more to the user than the error,
        // and the framework routinely reports one at the end of a good session.
        if latestText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            fail("Dictation stopped before anything was recognized.")
        } else {
            complete()
        }
    }

    private func stop() {
        guard state == .recording else { return }
        state = .finalizing
        // The microphone goes back now, not when the transcript is finished.
        // Apple's engine has all the audio it is going to get, and the local one
        // is about to read a file, so nothing needs the device any more and
        // holding it through finalization would keep a headset in Hands-Free
        // Profile for no reason.
        releaseCapture()
        NSSound(named: "Pop")?.play()

        guard useAppleRecognizer else {
            // No bounded fallback here: the local engine takes as long as it
            // takes, and cutting it off would throw away the recording rather
            // than the wait.
            finishLocalRecording()
            return
        }
        request?.endAudio()

        // The framework normally sends a final result after endAudio(). A bounded
        // fallback stops the session hanging in "finishing" if it does not.
        let run = generation
        let item = DispatchWorkItem { [weak self] in
            guard let self, run == self.generation, self.state == .finalizing else { return }
            Trace.log("finalize-timeout")
            self.complete()
        }
        finalizeTimeout = item
        DispatchQueue.main.asyncAfter(deadline: .now() + finalizeSeconds, execute: item)
    }

    private func complete() {
        let text = latestText.trimmingCharacters(in: .whitespacesAndNewlines)
        cleanUp()
        state = .idle
        if text.isEmpty {
            onError?("No speech was recognized.")
        } else {
            onResult?(text)
        }
    }

    private func fail(_ message: String) {
        cleanUp()
        state = .idle
        onError?(message)
    }

    // MARK: Teardown

    /// Give the microphone back.
    ///
    /// Stopping is releasing here: the capture session closes its device and
    /// is let go, which is what lets a Bluetooth headset return to stereo A2DP
    /// if it was the device in use. Synchronous, so no buffer arrives after it.
    private func releaseCapture() {
        guard let capture else { return }
        capture.stop()
        self.capture = nil
    }

    private func cleanUp() {
        finalizeTimeout?.cancel()
        finalizeTimeout = nil
        releaseCapture()
        generation += 1 // Ignore callbacks caused by cancellation.
        task?.cancel()
        task = nil
        request = nil
        recognizer = nil
        latestText = ""
        recordingStartedAt = nil
        recordingFile = nil
        // A recording that never reached the transcriber is deleted rather than
        // left behind. Nothing keeps audio of somebody talking on disk.
        if let url = recordingURL {
            try? FileManager.default.removeItem(at: url)
            recordingURL = nil
        }
    }
}

/// One microphone session, opened on exactly the device it is given.
///
/// AVCaptureSession, not AVAudioEngine. On macOS 27, merely touching
/// `AVAudioEngine.inputNode` builds a CADefaultDeviceAggregate of the default
/// input and output. With a Bluetooth headset connected that opens the
/// headset's microphone and drops it into Hands-Free Profile before any other
/// device can be chosen, and choosing one afterwards fails with -10851 and
/// delivers no audio. Measured 22 Nov 2026 with Galaxy Buds3 as the default
/// devices: the engine turned the buds' output to 1 channel at 16 kHz and
/// produced no buffers, while a capture session on the MacBook microphone left
/// them at 2 channels and 44.1 kHz and delivered audio.
final class MicrophoneCapture: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate {
    /// Every buffer handed out is in this format, converted by the capture
    /// output from whatever the device delivers.
    static let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48_000,
                                      channels: 1, interleaved: false)!

    let deviceName: String
    private let device: AVCaptureDevice
    private let session = AVCaptureSession()
    /// Starts and stops the session, which block.
    private let control = DispatchQueue(label: "local.speeguru.dictation.capture")
    /// Delivers buffers. `onBuffer` and `closed` are touched only here.
    private let audio = DispatchQueue(label: "local.speeguru.dictation.audio")
    private var onBuffer: ((AVAudioPCMBuffer) -> Void)?
    private var closed = false
    private var observers: [NSObjectProtocol] = []
    private var reportedMismatch = false

    /// The chosen device, or the system default when nothing is chosen or the
    /// chosen one is not connected. Nil when there is no usable microphone.
    init?(deviceUID: String?) {
        var chosen: AVCaptureDevice?
        if let deviceUID {
            chosen = AVCaptureDevice(uniqueID: deviceUID)
            Trace.log("dictation-microphone",
                      chosen == nil ? "explicit-device-missing, using system default" : "explicit-device")
        } else {
            Trace.log("dictation-microphone", "system-default")
        }
        guard let device = chosen ?? AVCaptureDevice.default(for: .audio),
              let input = try? AVCaptureDeviceInput(device: device) else { return nil }
        self.device = device
        deviceName = device.localizedName
        super.init()
        let output = AVCaptureAudioDataOutput()
        output.audioSettings = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: Self.format.sampleRate,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsNonInterleaved: true,
            AVLinearPCMIsBigEndianKey: false,
        ]
        session.beginConfiguration()
        guard session.canAddInput(input), session.canAddOutput(output) else {
            session.commitConfiguration()
            return nil
        }
        session.addInput(input)
        session.addOutput(output)
        session.commitConfiguration()
        output.setSampleBufferDelegate(self, queue: audio)
    }

    /// Opens the device off the main thread, because a Bluetooth or USB device
    /// can take a while, and reports on the main queue whether it is running.
    func start(onBuffer: @escaping (AVAudioPCMBuffer) -> Void,
               onInterrupted: @escaping () -> Void,
               started: @escaping (Bool) -> Void) {
        audio.sync { self.onBuffer = onBuffer }
        let center = NotificationCenter.default
        observers.append(center.addObserver(forName: AVCaptureSession.runtimeErrorNotification,
                                            object: session, queue: .main) { note in
            Trace.log("dictation-capture-error", "\(note.userInfo?[AVCaptureSessionErrorKey] ?? "unknown")")
            onInterrupted()
        })
        let uid = device.uniqueID
        observers.append(center.addObserver(forName: AVCaptureDevice.wasDisconnectedNotification,
                                            object: nil, queue: .main) { note in
            guard (note.object as? AVCaptureDevice)?.uniqueID == uid else { return }
            Trace.log("dictation-capture-error", "microphone disconnected")
            onInterrupted()
        })
        control.async { [session] in
            session.startRunning()
            let running = session.isRunning
            DispatchQueue.main.async { started(running) }
        }
    }

    /// Close the device. When this returns no further buffer will be handed
    /// out, so a file being written can be closed safely.
    func stop() {
        observers.forEach { NotificationCenter.default.removeObserver($0) }
        observers = []
        control.sync { session.stopRunning() }
        audio.sync {
            closed = true
            onBuffer = nil
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard !closed, let onBuffer else { return }
        let frames = CMSampleBufferGetNumSamples(sampleBuffer)
        guard frames > 0,
              let buffer = AVAudioPCMBuffer(pcmFormat: Self.format,
                                            frameCapacity: AVAudioFrameCount(frames)) else { return }
        buffer.frameLength = AVAudioFrameCount(frames)
        let status = CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sampleBuffer, at: 0, frameCount: Int32(frames), into: buffer.mutableAudioBufferList)
        guard status == noErr else {
            if !reportedMismatch {
                reportedMismatch = true
                Trace.log("dictation-capture-error", "buffer copy failed status=\(status)")
            }
            return
        }
        onBuffer(buffer)
    }
}
