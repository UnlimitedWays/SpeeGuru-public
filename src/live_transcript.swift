// The live call transcript: words on screen while a call records.
//
// Recording a call already writes two tracks. While it does, both tracks are
// also streamed, resampled to 16 kHz mono, to `wa_voice.py live`, which runs
// Parakeet in streaming mode and reports words as they arrive and as they
// settle. This panel shows them, labelled Me and Other.
//
// It is a preview and nothing more. Nothing in it is saved; the transcript kept
// afterwards is still made from the two files, with echo cancellation, by
// Transcribe Conversation. If the preview fails or falls behind, the recording
// is untouched: audio for the preview is dropped, never audio for the file.
//
// Dictation does not use this. It shows that it is listening and nothing else.
//
// The panel never becomes key or main and never activates the app, so the app
// being typed into keeps the keyboard. It does take clicks: it can be dragged
// anywhere (the place is remembered), minimised to a one-line pill, and closed
// for the rest of the call and reopened from the menu bar.

import AppKit
import AVFoundation

// MARK: - Streaming to the local model

final class LiveCallTranscriber {
    struct Update {
        let isMic: Bool
        /// Words that settled since the previous update, to be appended.
        let settled: String
        /// Words that may still change. Replaces the previous draft.
        let draft: String
    }

    var onReady: ((String) -> Void)?
    var onUpdate: ((Update) -> Void)?
    var onError: ((String) -> Void)?
    /// Louder of the two tracks, 0...1, about 15 a second.
    var onLevel: ((Float) -> Void)?
    /// The helper has exited and every line it printed has been delivered.
    var onExit: (() -> Void)?

    private let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000,
                                       channels: 1, interleaved: false)!
    private let writer = DispatchQueue(label: "local.speeguru.live.writer")
    private let lock = NSLock()
    private var process: Process?
    private var input: FileHandle?
    private var accepting = false
    private var backlogSamples = 0
    private var dropping = false

    // Touched only on the call recorder's queue, where `feed` is called.
    private var converters: [Bool: AVAudioConverter] = [:]
    private var lastLevelAt: TimeInterval = 0
    private var loudest: Float = 0

    /// Audio waiting for the helper beyond this is dropped until it catches up.
    /// A preview that is a minute behind is worse than one with a gap.
    private static let maxBacklogSamples = 16_000 * 4

    func start() throws {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: Config.python)
        p.arguments = [Config.script, "live"]
        p.environment = Config.helperEnvironment
        let stdinPipe = Pipe(), stdoutPipe = Pipe()
        p.standardInput = stdinPipe
        p.standardOutput = stdoutPipe
        // Errors are reported as JSON on stdout; anything else on stderr is
        // noise, and an unread pipe would eventually block the helper.
        p.standardError = FileHandle.nullDevice
        // A write after the helper has gone must come back as an error, not
        // end SpeeGuru, and the call recording with it, by SIGPIPE.
        _ = fcntl(stdinPipe.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        try p.run()

        lock.lock()
        process = p
        input = stdinPipe.fileHandleForWriting
        accepting = true
        lock.unlock()

        // Read until end of output rather than waiting for termination, so the
        // last lines - the drafts committed at the end - are never lost to a
        // race between exit and the final read. Holds `self` until then.
        let output = stdoutPipe.fileHandleForReading
        DispatchQueue.global(qos: .utility).async {
            var buffer = Data()
            while true {
                let chunk = output.availableData
                if chunk.isEmpty { break }
                buffer.append(chunk)
                while let newline = buffer.firstIndex(of: 0x0A) {
                    let line = Data(buffer[buffer.startIndex..<newline])
                    buffer.removeSubrange(buffer.startIndex...newline)
                    self.deliver(line)
                }
            }
            p.waitUntilExit()
            DispatchQueue.main.async { self.onExit?() }
        }
    }

    /// Called on the call recorder's queue with a buffer that expires when this
    /// returns. Converts it now; only the copy goes on to the writer.
    func feed(_ pcm: AVAudioPCMBuffer, isMic: Bool) {
        lock.lock()
        let open = accepting
        lock.unlock()
        guard open, let samples = convert(pcm, isMic: isMic), !samples.isEmpty else { return }
        publishLevel(samples)

        lock.lock()
        if backlogSamples > Self.maxBacklogSamples { dropping = true }
        else if backlogSamples < Self.maxBacklogSamples / 2 { dropping = false }
        let drop = dropping
        if !drop { backlogSamples += samples.count }
        lock.unlock()
        guard !drop else { return }

        var frame = Data(capacity: 5 + samples.count * 4)
        frame.append(isMic ? 0 : 1)
        var count = UInt32(samples.count).littleEndian
        withUnsafeBytes(of: &count) { frame.append(contentsOf: $0) }
        // Apple Silicon is little-endian, which is what the helper reads.
        samples.withUnsafeBufferPointer { frame.append($0) }
        let payload = frame
        let queued = samples.count

        writer.async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            let handle = self.input
            self.lock.unlock()
            if let handle {
                do {
                    try handle.write(contentsOf: payload)
                } catch {
                    // The helper is gone. Stop converting audio nobody reads.
                    self.lock.lock()
                    self.accepting = false
                    self.input = nil
                    self.lock.unlock()
                }
            }
            self.lock.lock()
            self.backlogSamples -= queued
            self.lock.unlock()
        }
    }

    /// No more audio. The helper commits what is still a draft, prints it and
    /// exits; `onExit` follows. Audio already queued is still written first.
    func stop() {
        lock.lock()
        let wasAccepting = accepting
        accepting = false
        let running = process
        lock.unlock()
        guard wasAccepting else { return }
        writer.async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            let handle = self.input
            self.input = nil
            self.lock.unlock()
            try? handle?.close()
        }
        // A helper that does not finish within this is stopped: a preview must
        // never outlive the call by much.
        DispatchQueue.main.asyncAfter(deadline: .now() + 20) {
            if let running, running.isRunning { running.terminate() }
        }
    }

    // MARK: Internals

    private func deliver(_ line: Data) {
        guard let object = try? JSONSerialization.jsonObject(with: line) as? [String: Any],
              let type = object["type"] as? String else { return }
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            switch type {
            case "ready":
                self.onReady?(object["model"] as? String ?? "Parakeet")
            case "text":
                self.onUpdate?(Update(isMic: (object["track"] as? String) == "me",
                                      settled: object["final"] as? String ?? "",
                                      draft: object["draft"] as? String ?? ""))
            case "error":
                self.onError?(object["message"] as? String ?? "Live text stopped.")
            default:
                break
            }
        }
    }

    /// One converter per track, kept across buffers so resampling has no seam
    /// every 20 ms, and rebuilt if the device's format changes mid-call.
    private func convert(_ pcm: AVAudioPCMBuffer, isMic: Bool) -> [Float]? {
        let converter: AVAudioConverter
        if let existing = converters[isMic], existing.inputFormat == pcm.format {
            converter = existing
        } else {
            guard let made = AVAudioConverter(from: pcm.format, to: target) else { return nil }
            // A multichannel call microphone is mixed down rather than reduced
            // to whichever channel happens to come first.
            made.downmix = pcm.format.channelCount > 1
            converters[isMic] = made
            converter = made
        }
        let ratio = target.sampleRate / pcm.format.sampleRate
        let capacity = AVAudioFrameCount((Double(pcm.frameLength) * ratio).rounded(.up)) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else { return nil }
        var supplied = false
        var error: NSError?
        let status = converter.convert(to: out, error: &error) { _, inputStatus in
            if supplied {
                inputStatus.pointee = .noDataNow
                return nil
            }
            supplied = true
            inputStatus.pointee = .haveData
            return pcm
        }
        guard status != .error, out.frameLength > 0,
              let channel = out.floatChannelData?[0] else { return nil }
        return Array(UnsafeBufferPointer(start: channel, count: Int(out.frameLength)))
    }

    /// Same scale as dictation's meter, so the two read alike.
    private func publishLevel(_ samples: [Float]) {
        var sum: Float = 0
        for sample in samples { sum += sample * sample }
        let rms = (sum / Float(samples.count)).squareRoot()
        let decibels = 20 * log10(max(rms, 1e-7))
        loudest = max(loudest, max(0, min(1, (decibels + 55) / 45)))
        let now = Date().timeIntervalSinceReferenceDate
        guard now - lastLevelAt > 0.066 else { return }
        lastLevelAt = now
        let level = loudest
        loudest = 0
        DispatchQueue.main.async { [weak self] in self?.onLevel?(level) }
    }
}

/// Put a transcript on the clipboard, marked so clipboard-history tools and
/// Universal Clipboard leave it alone, as the transcript window does.
func copyTranscriptPrivately(_ text: String) {
    let pb = NSPasteboard.general
    pb.clearContents()
    pb.setString(text, forType: .string)
    pb.setData(Data(), forType: NSPasteboard.PasteboardType("org.nspasteboard.ConcealedType"))
    pb.setData(Data(), forType: NSPasteboard.PasteboardType("org.nspasteboard.TransientType"))
}

// MARK: - Level only

/// The microphone level for the panel's meter when live text is off: a few
/// multiplications per buffer, instead of a speech model.
final class RecordingLevelProbe {
    var onLevel: ((Float) -> Void)?
    private var lastAt: TimeInterval = 0
    private var loudest: Float = 0

    /// Called on the recorder's queue with a buffer that expires on return.
    func feed(_ pcm: AVAudioPCMBuffer) {
        let frames = Int(pcm.frameLength)
        guard frames > 0 else { return }
        var sum: Float = 0
        if let data = pcm.floatChannelData?[0] {
            for index in 0..<frames { sum += data[index] * data[index] }
        } else if let data = pcm.int16ChannelData?[0] {
            for index in 0..<frames {
                let value = Float(data[index]) / 32_768
                sum += value * value
            }
        } else {
            return
        }
        let decibels = 20 * log10(max((sum / Float(frames)).squareRoot(), 1e-7))
        loudest = max(loudest, max(0, min(1, (decibels + 55) / 45)))
        let now = Date().timeIntervalSinceReferenceDate
        guard now - lastAt > 0.1 else { return }        // ten a second is plenty
        lastAt = now
        let level = loudest
        loudest = 0
        DispatchQueue.main.async { [weak self] in self?.onLevel?(level) }
    }
}

// MARK: - The panel

private final class LivePanelWindow: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
    override var acceptsFirstResponder: Bool { false }
}

/// A click on a window that is not key normally only focuses it. These panels
/// never become key, so their controls must act on the first click.
private final class PanelButton: NSButton {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

/// A checkbox that acts on the first click, for the same reason.
private final class PanelCheckbox: NSButton {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

/// Covers the panel, under its buttons, so a drag anywhere moves it. Moving
/// happens in the window server, without the panel ever becoming key.
private final class DragSurface: NSView {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func mouseDown(with event: NSEvent) {
        window?.performDrag(with: event)
    }
}

final class LiveTranscriptPanel: NSObject {

    private struct Line {
        var isMic: Bool
        var committed: String
        var draft: String
        /// Pictures taken while this was the last thing said. For Copy only.
        var screenshots: [String] = []
    }

    private let width: CGFloat = 460
    private let miniWidth: CGFloat = 380
    private let miniHeight: CGFloat = 38
    private let inset: CGFloat = 16
    /// Four lines of transcript. The oldest scrolls off the top.
    private let bodyHeight: CGFloat = 80
    /// Three lines while the transcript is being written: the fourth one's
    /// room goes to the step and its bar, so the card never changes size.
    private let bodyHeightWithProgress: CGFloat = 60
    private let bodyFont = NSFont.systemFont(ofSize: 14)
    /// Kept for Copy: a long call's whole live text. Only the end is drawn.
    private let maxSegments = 4_000
    private let maxSegmentCharacters = 40_000
    /// How much of the end is laid out on each update; more than fits.
    private let renderedLines = 6
    private let renderedCharacters = 600

    private static let collapsedKey = "LiveTranscriptCollapsed"
    /// The panel's top-left corner, once the user has moved it.
    private static let originKey = "LiveTranscriptTopLeft"

    private let panel: LivePanelWindow
    private let background = NSVisualEffectView()
    private let tint = NSView()
    private let surface = DragSurface()

    // Full layout.
    private let fullGroup = NSView()
    private let dot = NSView()
    private let titleLabel = NSTextField(labelWithString: "Live transcript")
    private let chip = NSTextField(labelWithString: "EN · RO")
    private let elapsedLabel = NSTextField(labelWithString: "0:00")
    private let body = NSTextField(wrappingLabelWithString: "")
    private let meter = LevelMeter()
    private let hintLabel = NSTextField(labelWithString: "")
    // While the transcript is being written, in place of the footer row.
    private let progressView = StepProgressView(
        textSize: 12, textColor: HUDPalette.text, percentColor: HUDPalette.secondary,
        barColor: HUDPalette.brass)

    // Minimised layout: one line with the newest words.
    private let miniGroup = NSView()
    private let miniDot = NSView()
    private let miniLabel = NSTextField(labelWithString: "")
    private let miniElapsed = NSTextField(labelWithString: "0:00")
    /// Turns where the clock was, for a step that cannot be measured.
    private let miniSpinner = NSProgressIndicator()

    // While recording, first in the corner row, in the pill and the full card.
    private let muteButton = PanelButton()
    private let screenshotButton = PanelButton()
    private let copyButton = PanelButton()
    private let sizeButton = PanelButton()
    private let closeButton = PanelButton()
    /// The buttons in the corner. A hidden one gives its room to the words.
    private let corner = NSStackView()
    private var muteWidth: NSLayoutConstraint?
    /// The clock ends where the corner row starts. One per layout, because the
    /// hidden layout still has its constraints.
    private var elapsedBeforeCorner: NSLayoutConstraint?
    private var miniElapsedBeforeCorner: NSLayoutConstraint?
    /// The user's microphone is muted: silence is written to its track.
    private var muted = false
    private var microphoneLost = false
    private var screenshotFeedback: DispatchWorkItem?
    // After the call: open the transcript window, or copy the transcript.
    private let openAction = PanelButton()
    private let copyAction = PanelButton()
    private var onOpen: (() -> Void)?
    // While recording, on the footer row: what is running, changeable on the spot.
    private let liveTextBox = PanelCheckbox(checkboxWithTitle: "Live text", target: nil, action: nil)
    private let microphoneOnlyBox = PanelCheckbox(checkboxWithTitle: "Microphone only",
                                                  target: nil, action: nil)
    private let controls = NSStackView()
    private var baseHint = ""
    private var hintBeforeControls: NSLayoutConstraint?
    /// The user ticked or unticked Live text.
    var onLiveTextChange: ((Bool) -> Void)?
    /// The user ticked or unticked Microphone only.
    var onMicrophoneOnlyChange: ((Bool) -> Void)?
    /// The user muted (true) or unmuted the microphone.
    var onMuteChange: ((Bool) -> Void)?
    /// The user wants a picture of a window.
    var onScreenshot: (() -> Void)?
    /// The finished transcript, once the call has been transcribed.
    private var finalText: String?
    /// The call has stopped and its transcript is being written or is ready.
    private var postCall = false
    /// Where that transcript has got to. Nil before its first step and after
    /// its end, which is when the bar is not shown.
    private var progress: CallProgress?
    /// Words are shown as they are spoken. Off: the panel only says it is
    /// recording, which costs next to no battery.
    private var liveText = true
    /// Me and Other labels. A microphone-only recording has one source that
    /// hears everyone, so it has none.
    private var speakerLabels = true
    /// Which call's transcript the panel is waiting for. A result for an
    /// earlier call, arriving late, is ignored rather than shown as this one's.
    private var postCallToken = 0
    private var fullHeight: CGFloat = 160
    /// Set while SpeeGuru itself moves or resizes the panel, so only a move
    /// made by the user is remembered.
    private var movingProgrammatically = false

    /// Settled text in the order it was spoken, one entry per change of speaker.
    private var segments: [Line] = []
    /// Pictures taken before anything was said.
    private var openingScreenshots: [String] = []
    private var drafts: [Bool: String] = [:]
    private var note = "Starting live text…"
    private var startedAt: Date?
    private var tick: Timer?
    private var dismissal: DispatchWorkItem?
    private var recording = false
    /// Closed with its button during this call. Reopened from the menu.
    private(set) var closedByUser = false
    /// Counts showings, so a fade-out that finishes late cannot hide a panel
    /// that was shown again in the meantime.
    private var showing = 0

    private var collapsed: Bool {
        get {
            #if SPEEGURU_TESTMODE
            if let collapsedForTest { return collapsedForTest }
            #endif
            return UserDefaults.standard.bool(forKey: Self.collapsedKey)
        }
        set { UserDefaults.standard.set(newValue, forKey: Self.collapsedKey) }
    }

    #if SPEEGURU_TESTMODE
    /// Set while a script poses the panel, so the user's own choice of full
    /// or minimised is neither used nor changed.
    private var collapsedForTest: Bool?
    #endif

    private var reduceMotion: Bool {
        NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
    }

    var isVisible: Bool { panel.isVisible }

    override init() {
        panel = LivePanelWindow(
            contentRect: NSRect(x: 0, y: 0, width: 460, height: 160),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false)
        super.init()
        panel.level = .statusBar
        panel.isFloatingPanel = true
        panel.hidesOnDeactivate = false
        // Takes clicks for its own buttons and for dragging, and still never
        // becomes key or activates SpeeGuru: the app being typed into keeps
        // the keyboard throughout.
        panel.ignoresMouseEvents = false
        panel.becomesKeyOnlyIfNeeded = true
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.setAccessibilityRole(.window)
        panel.setAccessibilityRoleDescription("Live call transcript")
        // The panel is always dark green, so its controls are drawn for dark.
        panel.appearance = NSAppearance(named: .darkAqua)
        build()
        applyLayout(animated: false)
        NotificationCenter.default.addObserver(
            self, selector: #selector(panelMoved), name: NSWindow.didMoveNotification,
            object: panel)
    }

    @objc private func panelMoved() {
        guard !movingProgrammatically, panel.isVisible else { return }
        rememberPosition()
    }

    // MARK: Session

    /// A call started recording. Shows the panel with nothing spoken yet.
    ///
    /// `startedAt` is when the recording started, so swapping the panel mid-
    /// recording keeps the clock. `keepClosed` keeps a panel the user closed
    /// closed: it is set up, and comes back only from the menu.
    func begin(hint: String, liveText: Bool = true, speakerLabels: Bool = true,
               startedAt: Date = Date(), keepClosed: Bool = false) {
        self.liveText = liveText
        self.speakerLabels = speakerLabels
        chip.isHidden = !liveText
        copyButton.isHidden = !liveText
        dismissal?.cancel()
        dismissal = nil
        segments = []
        openingScreenshots = []
        drafts = [:]
        note = liveText ? "Starting live text…"
            : "Recording. Live text is off, which saves battery. The transcript is written when you stop."
        recording = true
        closedByUser = keepClosed
        resetPostCall()
        postCallToken += 1
        self.startedAt = startedAt
        baseHint = hint
        hintLabel.stringValue = hint
        setDot(recording: true)
        titleLabel.stringValue = liveText ? "Live transcript"
            : speakerLabels ? "Recording call" : "Recording microphone"
        updateElapsed()
        tick?.invalidate()
        let timer = Timer(timeInterval: 0.5, repeats: true) { [weak self] _ in
            self?.updateElapsed()
        }
        // Common modes, so the clock keeps going while a menu is open.
        RunLoop.main.add(timer, forMode: .common)
        tick = timer
        meter.reset()
        meter.isHidden = reduceMotion
        liveTextBox.state = liveText ? .on : .off
        microphoneLost = false
        setMuted(false)
        render()
        present()
        panel.setAccessibilityLabel("SpeeGuru: recording a call, live transcript on.")
    }

    // MARK: Changing what runs, mid-recording

    /// Live text on or off without hiding the panel. Off, the words so far
    /// give way to a note; on, they come back and new ones follow once the
    /// model has loaded.
    func setLiveTextMode(_ on: Bool) {
        guard recording else { return }
        liveText = on
        liveTextBox.state = on ? .on : .off
        chip.isHidden = !on
        copyButton.isHidden = !on && segments.isEmpty
        titleLabel.stringValue = on ? "Live transcript"
            : speakerLabels ? "Recording call" : "Recording microphone"
        drafts = [:]
        note = on ? "Starting live text…"
            : "Live text is off and its model is unloaded. The full transcript is written when you stop."
        render()
    }

    /// Microphone only: ticked, Mac sound is no longer recorded. `switchable`
    /// is false for a recording that started as microphone-only.
    func setMicrophoneOnly(_ on: Bool, switchable: Bool) {
        microphoneOnlyBox.state = on ? .on : .off
        microphoneOnlyBox.isHidden = !switchable
        updateControls()
        updateRecordingHint()
    }

    /// The microphone is muted or heard again. Said by a filled button with the
    /// word on it, in the pill and the full card, so it is never missed.
    func setMuted(_ on: Bool) {
        muted = on
        updateMicrophoneButton()
    }

    /// The microphone stopped reaching the recording, or is back. Said where
    /// its state always is, for as long as it lasts: live words cover a note.
    /// It can still be muted, and then says so instead: a lost microphone can
    /// come back, and must find the mute the user asked for.
    func setMicrophoneLost(_ on: Bool) {
        microphoneLost = on
        updateMicrophoneButton()
    }

    private func updateMicrophoneButton() {
        let word = muted ? "Muted" : microphoneLost ? "No mic" : ""
        let help = muted ? "Unmute my microphone"
            : microphoneLost ? "Your microphone is not being recorded. Mute it"
            : "Mute my microphone in this recording"
        let filled = !word.isEmpty
        muteButton.image = NSImage(systemSymbolName: muted ? "mic.slash.fill"
                                       : microphoneLost ? "exclamationmark.triangle.fill" : "mic.fill",
                                   accessibilityDescription: help)
        muteButton.toolTip = muted
            ? "Your microphone is muted in this recording. Click to unmute."
            : microphoneLost ? "Your microphone is not being recorded. The other side still is. "
                + "Click to keep it muted if it comes back."
            : "Mute my microphone in this recording. It does not mute you in the call."
        muteButton.setAccessibilityLabel(help)
        muteButton.setAccessibilityValue(muted ? "Muted" : microphoneLost ? "Not recorded" : "Not muted")
        muteButton.imagePosition = filled ? .imageLeading : .imageOnly
        muteButton.attributedTitle = NSAttributedString(string: word, attributes: [
            .font: NSFont.systemFont(ofSize: 11, weight: .semibold),
            .foregroundColor: HUDPalette.surface,
        ])
        muteButton.contentTintColor = filled ? HUDPalette.surface : HUDPalette.secondary
        muteButton.layer?.backgroundColor = filled ? HUDPalette.brass.cgColor : NSColor.clear.cgColor
        muteWidth?.constant = filled ? 66 : 20
        updateControls()
    }

    /// A picture was saved: the button says so briefly, as Copy does.
    func showScreenshotSaved() {
        screenshotFeedback?.cancel()
        setScreenshotSymbol("checkmark", "Screenshot saved")
        let item = DispatchWorkItem { [weak self] in
            self?.setScreenshotSymbol("camera.viewfinder", Self.screenshotHelp)
        }
        screenshotFeedback = item
        DispatchQueue.main.asyncAfter(deadline: .now() + 2, execute: item)
    }

    /// The line that stands for a picture in the copied text so far. It is not
    /// drawn here: the panel has four lines, and they are for words.
    func addScreenshot(_ line: String) {
        if segments.isEmpty {
            openingScreenshots.append(line)
        } else {
            segments[segments.count - 1].screenshots.append(line)
        }
    }

    private static let screenshotHelp = "Take a screenshot of a window"
    private static let microphoneOnlyHelp =
        "Stop recording the Mac's sound from now on. Untick to record it again."

    private func setScreenshotSymbol(_ symbol: String, _ description: String) {
        screenshotButton.image = NSImage(systemSymbolName: symbol,
                                         accessibilityDescription: description)
    }

    /// The footer's line while recording.
    private func updateRecordingHint() {
        guard recording, !postCall else { return }
        hintLabel.stringValue = microphoneOnlyBox.state == .on && !microphoneOnlyBox.isHidden
            ? "Mac sound is not being recorded" : baseHint
    }

    /// The checkboxes belong to a recording in progress, in the full card; the
    /// mute and screenshot buttons to one in progress, in either.
    private func updateControls() {
        controls.isHidden = !recording || postCall || collapsed
        hintBeforeControls?.isActive = !controls.isHidden
        // A recording always hears something. With the microphone alone there is
        // nothing to mute but the whole recording, so no mute button; and while
        // muted, the Mac's sound is all there is, so it cannot be left out.
        // Refused rather than unmuted: only the user turns the microphone on.
        muteButton.isHidden = !recording || postCall || microphoneOnlyBox.state == .on
        microphoneOnlyBox.isEnabled = !muted
        microphoneOnlyBox.toolTip = muted
            ? "Unmute your microphone first: it would be the only thing recorded."
            : Self.microphoneOnlyHelp
        screenshotButton.isHidden = !recording || postCall
    }

    @objc private func liveTextToggled() {
        onLiveTextChange?(liveTextBox.state == .on)
        liveTextBox.state = liveText ? .on : .off
    }

    @objc private func microphoneOnlyToggled() {
        onMicrophoneOnlyChange?(microphoneOnlyBox.state == .on)
    }

    @objc private func muteClicked() {
        onMuteChange?(!muted)
    }

    @objc private func screenshotClicked() {
        onScreenshot?()
    }

    func ready() {
        if segments.isEmpty && drafts.values.allSatisfy({ $0.isEmpty }) {
            note = "Listening…"
            render()
        }
    }

    func apply(_ update: LiveCallTranscriber.Update) {
        guard liveText else { return }
        if !update.settled.isEmpty {
            if var last = segments.last, last.isMic == update.isMic {
                last.committed += update.settled
                if last.committed.count > maxSegmentCharacters {
                    last.committed = String(last.committed.suffix(maxSegmentCharacters))
                }
                segments[segments.count - 1] = last
            } else {
                let text = update.settled.trimmingCharacters(in: .whitespaces)
                if !text.isEmpty {
                    segments.append(Line(isMic: update.isMic, committed: text, draft: ""))
                    if segments.count > maxSegments {
                        let dropped = segments.count - maxSegments
                        openingScreenshots += segments.prefix(dropped).flatMap(\.screenshots)
                        segments.removeFirst(dropped)
                    }
                }
            }
        }
        drafts[update.isMic] = update.draft
        render()
    }

    /// The preview cannot run. The recording carries on regardless, so the
    /// panel stays and says so in one line. False when that line cannot be
    /// read, because words cover it, the pill cuts it short or the panel is
    /// closed: then it has to be said elsewhere.
    func showProblem(_ message: String) -> Bool {
        note = message
        render()
        return panel.isVisible && !collapsed && (lines().isEmpty || (!liveText && recording))
    }

    func updateLevel(_ level: Float) {
        guard recording, !reduceMotion, !collapsed else { return }
        meter.push(level)
    }

    /// The call stopped recording. Remaining drafts may still arrive.
    func stopRecording() {
        guard recording else { return }
        recording = false
        tick?.invalidate()
        tick = nil
        meter.reset()
        setDot(recording: false)
        updateControls()
        titleLabel.stringValue = "Recording stopped"
        hintLabel.stringValue = "Transcribe it from Call Recordings"
        panel.setAccessibilityLabel("SpeeGuru: call recording stopped.")
    }

    /// Everything has arrived. Leave the last words up briefly, then go -
    /// unless the call's transcript is being written, which keeps the panel.
    func finish(after delay: TimeInterval = 3) {
        stopRecording()
        guard !postCall else { return }
        dismissal?.cancel()
        let item = DispatchWorkItem { [weak self] in self?.hide() }
        dismissal = item
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: item)
    }

    // MARK: After the call

    /// The call stopped and is being transcribed. Shown even when live text
    /// was off or the panel was closed: this is the answer to "where is it?".
    @discardableResult
    func beginPostCall(minutes: Int) -> Int {
        postCallToken += 1
        defer { present() }
        dismissal?.cancel()
        dismissal = nil
        if recording { stopRecording() }
        postCall = true
        setProgress(nil)
        updateControls()
        finalText = nil
        closedByUser = false
        tick?.invalidate()
        tick = nil
        elapsedLabel.stringValue = ""
        miniElapsed.stringValue = ""
        setDot(recording: false)
        titleLabel.stringValue = "Writing the transcript"
        hintLabel.stringValue = speakerLabels ? "Both sides of the \(minutes)-minute call…"
                                              : "The \(minutes)-minute recording…"
        hintLabel.isHidden = false
        meter.isHidden = true
        setActions(visible: false)
        if segments.isEmpty && drafts.values.allSatisfy({ $0.isEmpty }) {
            note = "Transcribing on this Mac. You can keep working."
        }
        render()
        panel.setAccessibilityLabel("SpeeGuru: writing the call transcript.")
        return postCallToken
    }

    /// The transcript of the call `token` stands for has moved on: which step
    /// it is on and how far it is, under the last words of the call.
    func showPostCallProgress(_ update: CallProgress, token: Int) {
        guard postCall, token == postCallToken else { return }
        setProgress(update)
    }

    private func setProgress(_ update: CallProgress?) {
        let layoutChanges = (progress == nil) != (update == nil)
        progress = update
        if let update {
            hintLabel.isHidden = true
            progressView.show(update)
        } else {
            progressView.clear()
        }
        if let update, update.fraction == nil, collapsed, !reduceMotion {
            miniSpinner.startAnimation(nil)
        } else {
            miniSpinner.stopAnimation(nil)
        }
        // The words are laid out again only when their room changes; the pill
        // has nothing but the step to show.
        if layoutChanges || collapsed { render() }
    }

    /// Done. Open shows it in the transcript window; Copy puts it on the
    /// clipboard. Stays a minute, longer than a glance, then goes.
    func showTranscriptReady(_ text: String, saved: Bool, token: Int,
                             open: @escaping () -> Void) {
        guard postCall, token == postCallToken else { return }
        setProgress(nil)
        finalText = text
        onOpen = open
        titleLabel.stringValue = "Transcript ready"
        copyButton.isHidden = false
        hintLabel.isHidden = true
        openAction.title = "Open"
        copyAction.isHidden = text.isEmpty
        setActions(visible: true)
        // Said, not shown: a picture's line is a path, not words.
        let words = text.split(separator: "\n").filter { !$0.hasPrefix("[Screenshot ") }
            .reduce(0) { $0 + $1.split(whereSeparator: \.isWhitespace).count }
        note = words == 0
            ? "No speech was detected in either side of this call."
            : "\(words) words" + (saved ? ", saved in your transcripts folder." : ".")
        segments = []
        openingScreenshots = []
        drafts = [:]
        render()
        present()
        dismissAfter(60)
        panel.setAccessibilityLabel("SpeeGuru: call transcript ready.")
    }

    func showTranscriptFailed(_ message: String, token: Int, open: @escaping () -> Void) {
        guard postCall, token == postCallToken else { return }
        setProgress(nil)
        onOpen = open
        titleLabel.stringValue = "Not transcribed"
        hintLabel.isHidden = true
        openAction.title = "Try again"
        copyAction.isHidden = true
        setActions(visible: true)
        note = message
        segments = []
        openingScreenshots = []
        drafts = [:]
        render()
        present()
        panel.setAccessibilityLabel("SpeeGuru: the call could not be transcribed.")
    }

    private func resetPostCall() {
        postCall = false
        setProgress(nil)
        finalText = nil
        onOpen = nil
        hintLabel.isHidden = false
        setActions(visible: false)
    }

    private func setActions(visible: Bool) {
        openAction.isHidden = !visible
        if !visible { copyAction.isHidden = true }
    }

    private func dismissAfter(_ delay: TimeInterval) {
        dismissal?.cancel()
        let item = DispatchWorkItem { [weak self] in self?.hide() }
        dismissal = item
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: item)
    }

    /// Bring a panel closed during this call back. The transcript kept
    /// arriving while it was closed, so nothing was missed.
    func reopen() {
        closedByUser = false
        present()
    }

    func hide() {
        dismissal?.cancel()
        dismissal = nil
        tick?.invalidate()
        tick = nil
        recording = false
        fadeOut()
    }

    // MARK: Buttons

    @objc private func toggleSize() {
        collapsed.toggle()
        applyLayout(animated: true)
        setProgress(progress)
        render()
    }

    @objc private func close() {
        closedByUser = true
        if postCall {
            // Done with it: the transcript stays in Call Recordings.
            resetPostCall()
        }
        fadeOut()
    }

    /// The finished transcript once there is one, otherwise the live text so
    /// far, labelled by speaker, with the pictures taken.
    private var copyableText: String {
        if let finalText { return finalText }
        let spoken = lines().map { line in
            let words = (line.committed + line.draft).trimmingCharacters(in: .whitespaces)
            let labelled = speakerLabels ? (line.isMic ? "Me: " : "Other: ") + words : words
            return ([labelled] + line.screenshots).joined(separator: "\n")
        }
        return (openingScreenshots + spoken).joined(separator: "\n\n")
    }

    #if SPEEGURU_TESTMODE
    var copyableTextForTest: String { copyableText }
    var noteForTest: String? { note }
    var microphoneWordForTest: String { muteButton.attributedTitle.string }
    func clickMuteForTest() { muteButton.performClick(nil) }
    #endif

    @objc private func copyText() {
        let text = copyableText
        guard !text.isEmpty else { return }
        copyTranscriptPrivately(text)
        if progress != nil {
            // The footer is taken by the step and its bar, so the button itself
            // says that it worked.
            copyButton.image = NSImage(systemSymbolName: "checkmark", accessibilityDescription: "Copied")
            DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
                self?.copyButton.image = NSImage(systemSymbolName: "doc.on.doc",
                                                 accessibilityDescription: "Copy the transcript so far")
            }
            return
        }
        let wasHidden = hintLabel.isHidden
        let previous = hintLabel.stringValue
        hintLabel.isHidden = false
        hintLabel.stringValue = "Copied"
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            guard let self, self.hintLabel.stringValue == "Copied" else { return }
            self.hintLabel.stringValue = previous
            // The step and its bar, or Open and Copy, may have taken this row.
            self.hintLabel.isHidden = wasHidden || self.progress != nil || self.onOpen != nil
        }
    }

    @objc private func openTranscript() {
        onOpen?()
        hide()
    }

    // MARK: Construction

    private func label(_ field: NSTextField, size: CGFloat, weight: NSFont.Weight = .regular,
                       color: NSColor) {
        field.font = .systemFont(ofSize: size, weight: weight)
        field.textColor = color
        field.translatesAutoresizingMaskIntoConstraints = false
    }

    private func configure(_ button: PanelButton, symbol: String, help: String, action: Selector) {
        button.isBordered = false
        button.imagePosition = .imageOnly
        button.image = NSImage(systemSymbolName: symbol, accessibilityDescription: help)
        button.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 11, weight: .semibold)
        button.contentTintColor = HUDPalette.secondary
        button.target = self
        button.action = action
        button.toolTip = help
        button.setAccessibilityLabel(help)
        button.translatesAutoresizingMaskIntoConstraints = false
    }

    private func build() {
        background.material = .hudWindow
        background.blendingMode = .behindWindow
        background.state = .active
        background.wantsLayer = true
        background.layer?.cornerRadius = 18
        background.layer?.cornerCurve = .continuous
        background.layer?.masksToBounds = true
        background.layer?.borderWidth = 1
        background.layer?.borderColor = HUDPalette.border.cgColor
        background.translatesAutoresizingMaskIntoConstraints = false

        tint.wantsLayer = true
        tint.layer?.backgroundColor = HUDPalette.surface
            .withAlphaComponent(HUDPalette.surfaceOpacity).cgColor
        tint.translatesAutoresizingMaskIntoConstraints = false

        for view in [dot, miniDot] {
            view.wantsLayer = true
            view.layer?.cornerRadius = 4
            view.translatesAutoresizingMaskIntoConstraints = false
        }

        label(titleLabel, size: 13, weight: .medium, color: HUDPalette.text)

        // Parakeet's multilingual model writes both languages, mixed freely.
        label(chip, size: 10, weight: .semibold, color: HUDPalette.brass)
        chip.wantsLayer = true
        chip.layer?.backgroundColor = BrandPalette.racingGreen.cgColor
        chip.layer?.cornerRadius = 6
        chip.alignment = .center

        for field in [elapsedLabel, miniElapsed] {
            field.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
            field.textColor = HUDPalette.secondary
            field.alignment = .right
            field.translatesAutoresizingMaskIntoConstraints = false
            field.setContentCompressionResistancePriority(.required, for: .horizontal)
        }

        body.font = bodyFont
        body.textColor = HUDPalette.text
        body.isSelectable = false
        body.maximumNumberOfLines = 0
        body.lineBreakMode = .byWordWrapping
        body.preferredMaxLayoutWidth = width - inset * 2
        body.translatesAutoresizingMaskIntoConstraints = false

        meter.barCount = 9
        meter.color = HUDPalette.meter
        meter.translatesAutoresizingMaskIntoConstraints = false

        label(hintLabel, size: 11, color: HUDPalette.secondary)
        hintLabel.lineBreakMode = .byTruncatingTail

        // The newest words win when the line is full, so it cuts from the front.
        label(miniLabel, size: 13, color: HUDPalette.text)
        miniLabel.lineBreakMode = .byTruncatingHead
        miniLabel.maximumNumberOfLines = 1
        miniLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        configure(closeButton, symbol: "xmark", help: "Close live transcript",
                  action: #selector(close))
        configure(sizeButton, symbol: "minus", help: "Minimise live transcript",
                  action: #selector(toggleSize))
        configure(copyButton, symbol: "doc.on.doc", help: "Copy the transcript so far",
                  action: #selector(copyText))
        configure(screenshotButton, symbol: "camera.viewfinder", help: Self.screenshotHelp,
                  action: #selector(screenshotClicked))
        configure(muteButton, symbol: "mic.fill", help: "Mute my microphone in this recording",
                  action: #selector(muteClicked))
        muteButton.wantsLayer = true
        muteButton.layer?.cornerRadius = 10
        muteButton.imageHugsTitle = true
        corner.orientation = .horizontal
        corner.spacing = 2
        // Never wider than its buttons: spare room goes to the words.
        corner.setHuggingPriority(.required, for: .horizontal)
        corner.translatesAutoresizingMaskIntoConstraints = false
        for button in [muteButton, screenshotButton, copyButton, sizeButton, closeButton] {
            corner.addArrangedSubview(button)
        }
        for (button, title, action) in [(openAction, "Open", #selector(openTranscript)),
                                        (copyAction, "Copy", #selector(copyText))] {
            button.title = title
            button.bezelStyle = .push
            button.controlSize = .small
            button.font = .systemFont(ofSize: 11, weight: .medium)
            button.target = self
            button.action = action
            button.isHidden = true
            button.translatesAutoresizingMaskIntoConstraints = false
        }

        surface.translatesAutoresizingMaskIntoConstraints = false

        for group in [fullGroup, miniGroup] {
            group.translatesAutoresizingMaskIntoConstraints = false
        }

        let content = NSView()
        panel.contentView = content
        // Back to front: the look, the drag surface over it, the buttons on top.
        content.addSubview(background)
        background.addSubview(tint)
        background.addSubview(fullGroup)
        background.addSubview(miniGroup)
        progressView.translatesAutoresizingMaskIntoConstraints = false
        miniSpinner.style = .spinning
        miniSpinner.controlSize = .small
        miniSpinner.isDisplayedWhenStopped = false
        miniSpinner.setAccessibilityElement(false)
        miniSpinner.translatesAutoresizingMaskIntoConstraints = false
        for view in [dot, titleLabel, chip, elapsedLabel, body, meter, hintLabel, progressView] {
            fullGroup.addSubview(view)
        }
        for view in [miniDot, miniLabel, miniElapsed, miniSpinner] {
            miniGroup.addSubview(view)
        }
        for (box, action, help) in [
            (liveTextBox, #selector(liveTextToggled),
             "Show words while recording. Off saves battery: the model is unloaded, and the "
             + "transcript is still written when you stop."),
            (microphoneOnlyBox, #selector(microphoneOnlyToggled),
             Self.microphoneOnlyHelp),
        ] {
            box.target = self
            box.action = action
            box.controlSize = .small
            box.font = .systemFont(ofSize: 11)
            box.toolTip = help
        }
        controls.orientation = .horizontal
        controls.spacing = 12
        controls.addArrangedSubview(liveTextBox)
        controls.addArrangedSubview(microphoneOnlyBox)
        controls.translatesAutoresizingMaskIntoConstraints = false

        content.addSubview(surface)
        for button in [openAction, copyAction] { content.addSubview(button) }
        content.addSubview(corner)
        content.addSubview(controls)
        hintBeforeControls = hintLabel.trailingAnchor.constraint(
            lessThanOrEqualTo: controls.leadingAnchor, constant: -8)

        func pin(_ view: NSView, to other: NSView) -> [NSLayoutConstraint] {
            [view.topAnchor.constraint(equalTo: other.topAnchor),
             view.leadingAnchor.constraint(equalTo: other.leadingAnchor),
             view.trailingAnchor.constraint(equalTo: other.trailingAnchor),
             view.bottomAnchor.constraint(equalTo: other.bottomAnchor)]
        }

        let muteWidth = muteButton.widthAnchor.constraint(equalToConstant: 20)
        self.muteWidth = muteWidth
        elapsedBeforeCorner = elapsedLabel.trailingAnchor.constraint(
            equalTo: corner.leadingAnchor, constant: -8)
        miniElapsedBeforeCorner = miniElapsed.trailingAnchor.constraint(
            equalTo: corner.leadingAnchor, constant: -8)

        // The window frame sets the size; everything inside follows its edges.
        var constraints = pin(background, to: content)
        constraints.append(muteWidth)
        for button in [screenshotButton, copyButton, sizeButton, closeButton] {
            constraints.append(button.widthAnchor.constraint(equalToConstant: 20))
        }
        for button in [muteButton, screenshotButton, copyButton, sizeButton, closeButton] {
            constraints.append(button.heightAnchor.constraint(equalToConstant: 20))
        }
        constraints += pin(tint, to: background)
        constraints += pin(surface, to: content)
        constraints += [
            corner.topAnchor.constraint(equalTo: content.topAnchor, constant: 9),
            corner.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -10),

            // After the call, bottom right of the full card, on the meter's row.
            openAction.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -inset),
            openAction.centerYAnchor.constraint(equalTo: meter.centerYAnchor),
            copyAction.trailingAnchor.constraint(equalTo: openAction.leadingAnchor, constant: -6),
            copyAction.centerYAnchor.constraint(equalTo: meter.centerYAnchor),

            // While recording, the same row holds the two checkboxes.
            controls.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -inset),
            controls.centerYAnchor.constraint(equalTo: meter.centerYAnchor),

            // Each group hangs from the top; its own content sets its height.
            fullGroup.topAnchor.constraint(equalTo: background.topAnchor),
            fullGroup.leadingAnchor.constraint(equalTo: background.leadingAnchor),
            fullGroup.widthAnchor.constraint(equalToConstant: width),
            miniGroup.topAnchor.constraint(equalTo: background.topAnchor),
            miniGroup.leadingAnchor.constraint(equalTo: background.leadingAnchor),
            miniGroup.widthAnchor.constraint(equalToConstant: miniWidth),
            miniGroup.heightAnchor.constraint(equalToConstant: miniHeight),

            dot.leadingAnchor.constraint(equalTo: fullGroup.leadingAnchor, constant: inset),
            dot.centerYAnchor.constraint(equalTo: titleLabel.centerYAnchor),
            dot.widthAnchor.constraint(equalToConstant: 8),
            dot.heightAnchor.constraint(equalToConstant: 8),

            titleLabel.topAnchor.constraint(equalTo: fullGroup.topAnchor, constant: 12),
            titleLabel.leadingAnchor.constraint(equalTo: dot.trailingAnchor, constant: 8),

            chip.leadingAnchor.constraint(equalTo: titleLabel.trailingAnchor, constant: 8),
            chip.centerYAnchor.constraint(equalTo: titleLabel.centerYAnchor),
            chip.widthAnchor.constraint(equalToConstant: 52),
            chip.heightAnchor.constraint(equalToConstant: 16),

            elapsedLabel.firstBaselineAnchor.constraint(equalTo: titleLabel.firstBaselineAnchor),
            elapsedLabel.leadingAnchor.constraint(greaterThanOrEqualTo: chip.trailingAnchor,
                                                  constant: 8),

            body.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 10),
            body.leadingAnchor.constraint(equalTo: fullGroup.leadingAnchor, constant: inset),
            body.trailingAnchor.constraint(equalTo: fullGroup.trailingAnchor, constant: -inset),
            body.heightAnchor.constraint(equalToConstant: bodyHeight),

            meter.leadingAnchor.constraint(equalTo: fullGroup.leadingAnchor, constant: inset),
            meter.topAnchor.constraint(equalTo: body.bottomAnchor, constant: 10),
            meter.widthAnchor.constraint(equalToConstant: 40),
            meter.heightAnchor.constraint(equalToConstant: 12),
            meter.bottomAnchor.constraint(equalTo: fullGroup.bottomAnchor, constant: -12),

            hintLabel.leadingAnchor.constraint(equalTo: meter.trailingAnchor, constant: 10),
            hintLabel.centerYAnchor.constraint(equalTo: meter.centerYAnchor),
            hintLabel.trailingAnchor.constraint(lessThanOrEqualTo: fullGroup.trailingAnchor,
                                                constant: -inset),

            // The step line and the bar end where the footer row ends, and start
            // below the third line of the body.
            progressView.leadingAnchor.constraint(equalTo: fullGroup.leadingAnchor, constant: inset),
            progressView.trailingAnchor.constraint(equalTo: fullGroup.trailingAnchor, constant: -inset),
            progressView.bottomAnchor.constraint(equalTo: meter.bottomAnchor, constant: -1),

            miniDot.leadingAnchor.constraint(equalTo: miniGroup.leadingAnchor, constant: 14),
            miniDot.centerYAnchor.constraint(equalTo: miniGroup.centerYAnchor),
            miniDot.widthAnchor.constraint(equalToConstant: 8),
            miniDot.heightAnchor.constraint(equalToConstant: 8),
            miniLabel.leadingAnchor.constraint(equalTo: miniDot.trailingAnchor, constant: 8),
            miniLabel.centerYAnchor.constraint(equalTo: miniGroup.centerYAnchor),
            miniElapsed.leadingAnchor.constraint(equalTo: miniLabel.trailingAnchor, constant: 8),
            miniElapsed.firstBaselineAnchor.constraint(equalTo: miniLabel.firstBaselineAnchor),
            miniSpinner.trailingAnchor.constraint(equalTo: miniElapsed.trailingAnchor),
            miniSpinner.centerYAnchor.constraint(equalTo: miniGroup.centerYAnchor),
            miniSpinner.widthAnchor.constraint(equalToConstant: 16),
            miniSpinner.heightAnchor.constraint(equalToConstant: 16),
        ]
        NSLayoutConstraint.activate(constraints)
        miniElapsed.setContentHuggingPriority(.required, for: .horizontal)
        fullGroup.layoutSubtreeIfNeeded()
        fullHeight = fullGroup.fittingSize.height
    }

    /// Full card or one-line pill. The top-left corner stays where it is, so a
    /// panel the user placed does not wander when it changes size.
    private func applyLayout(animated: Bool) {
        let mini = collapsed
        fullGroup.isHidden = mini
        miniGroup.isHidden = !mini
        // Off before on, so the two never hold at once.
        (mini ? elapsedBeforeCorner : miniElapsedBeforeCorner)?.isActive = false
        (mini ? miniElapsedBeforeCorner : elapsedBeforeCorner)?.isActive = true
        updateControls()
        if mini {
            openAction.isHidden = true
            copyAction.isHidden = true
        } else if postCall && onOpen != nil {
            openAction.isHidden = false
            copyAction.isHidden = (finalText ?? "").isEmpty
        }
        sizeButton.image = NSImage(
            systemSymbolName: mini ? "arrow.up.left.and.arrow.down.right" : "minus",
            accessibilityDescription: mini ? "Expand live transcript" : "Minimise live transcript")
        let help = mini ? "Expand live transcript" : "Minimise live transcript"
        sizeButton.toolTip = help
        sizeButton.setAccessibilityLabel(help)
        background.layer?.cornerRadius = mini ? miniHeight / 2 : 18

        let size = NSSize(width: mini ? miniWidth : width, height: mini ? miniHeight : fullHeight)
        let old = panel.frame
        var frame = NSRect(x: old.minX, y: old.maxY - size.height,
                           width: size.width, height: size.height)
        if panel.isVisible { frame = clamped(frame) }
        movingProgrammatically = true
        panel.setFrame(frame, display: true, animate: animated && panel.isVisible && !reduceMotion)
        movingProgrammatically = false
        // A borderless, transparent window keeps its old shadow unless told.
        panel.invalidateShadow()
        if mini { meter.reset() }
    }

    // MARK: Rendering

    private func setDot(recording: Bool) {
        // Red only while capturing, as everywhere else in SpeeGuru.
        let color = (recording ? NSColor.systemRed : HUDPalette.brass).cgColor
        dot.layer?.backgroundColor = color
        miniDot.layer?.backgroundColor = color
    }

    private func updateElapsed() {
        guard let startedAt else { return }
        let seconds = max(0, Int(Date().timeIntervalSince(startedAt)))
        let text = seconds >= 3600
            ? String(format: "%d:%02d:%02d", seconds / 3600, (seconds / 60) % 60, seconds % 60)
            : String(format: "%d:%02d", seconds / 60, seconds % 60)
        elapsedLabel.stringValue = text
        miniElapsed.stringValue = text
    }

    /// Settled text, then whatever each speaker is still saying, newest last.
    private func lines() -> [Line] {
        var result = segments
        // The speaker of the last settled line continues it; the other one, if
        // also talking, gets a line of their own after it.
        let order: [Bool] = result.last.map { [$0.isMic, !$0.isMic] } ?? [false, true]
        for isMic in order {
            let draft = drafts[isMic] ?? ""
            guard !draft.trimmingCharacters(in: .whitespaces).isEmpty else { continue }
            if let index = result.indices.last, result[index].isMic == isMic {
                result[index].draft = draft
            } else {
                result.append(Line(isMic: isMic, committed: "",
                                   draft: draft.trimmingCharacters(in: .whitespaces)))
            }
        }
        return result
    }

    private func attributed(_ lines: [Line], clipped: Bool) -> NSAttributedString {
        let text = NSMutableAttributedString()
        let label = NSFont.systemFont(ofSize: 11, weight: .semibold)
        let italic = NSFontManager.shared.convert(bodyFont, toHaveTrait: .italicFontMask)
        let paragraph = NSMutableParagraphStyle()
        paragraph.lineBreakMode = .byWordWrapping
        paragraph.minimumLineHeight = 20
        paragraph.maximumLineHeight = 20
        for (index, line) in lines.enumerated() {
            if index > 0 { text.append(NSAttributedString(string: "\n")) }
            if speakerLabels {
                text.append(NSAttributedString(string: line.isMic ? "Me  " : "Other  ", attributes: [
                    .font: label,
                    .foregroundColor: line.isMic ? HUDPalette.brass : HUDPalette.secondary,
                ]))
            }
            var committed = line.committed
            if index == 0 && clipped { committed = "…" + committed }
            text.append(NSAttributedString(string: committed, attributes: [
                .font: bodyFont, .foregroundColor: HUDPalette.text,
            ]))
            if !line.draft.isEmpty {
                // Three cues, so colour is never the only one: sage, italic,
                // and a dotted underline.
                text.append(NSAttributedString(string: line.draft, attributes: [
                    .font: italic,
                    .foregroundColor: HUDPalette.partial,
                    .underlineStyle: NSUnderlineStyle.single.rawValue
                        | NSUnderlineStyle.patternDot.rawValue,
                    .underlineColor: HUDPalette.partial.withAlphaComponent(0.6),
                ]))
            }
        }
        text.addAttribute(.paragraphStyle, value: paragraph,
                          range: NSRange(location: 0, length: text.length))
        return text
    }

    private func height(of text: NSAttributedString) -> CGFloat {
        text.boundingRect(with: NSSize(width: width - inset * 2, height: .greatestFiniteMagnitude),
                          options: [.usesLineFragmentOrigin, .usesFontLeading]).height
    }

    /// The pill shows who is speaking and their newest words.
    private func renderMini(_ shown: [Line]) {
        if postCall || !liveText {
            let words: String
            if let progress {
                words = progress.shortLine + (progress.fraction == nil && reduceMotion ? "…" : "")
            } else if postCall {
                words = titleLabel.stringValue + (finalText != nil ? " · expand to open" : "…")
            } else {
                words = titleLabel.stringValue
            }
            miniLabel.attributedStringValue = NSAttributedString(
                string: words,
                attributes: [.font: NSFont.systemFont(ofSize: 13), .foregroundColor: HUDPalette.text])
            return
        }
        guard let last = shown.last else {
            miniLabel.attributedStringValue = NSAttributedString(string: note, attributes: [
                .font: NSFont.systemFont(ofSize: 13), .foregroundColor: HUDPalette.secondary,
            ])
            return
        }
        let words = (last.committed + last.draft).trimmingCharacters(in: .whitespaces)
        let text = NSMutableAttributedString(
            string: speakerLabels ? (last.isMic ? "Me  " : "Other  ") : "", attributes: [
            .font: NSFont.systemFont(ofSize: 11, weight: .semibold),
            .foregroundColor: last.isMic ? HUDPalette.brass : HUDPalette.secondary,
        ])
        text.append(NSAttributedString(string: String(words.suffix(200)), attributes: [
            .font: NSFont.systemFont(ofSize: 13), .foregroundColor: HUDPalette.text,
        ]))
        let paragraph = NSMutableParagraphStyle()
        paragraph.lineBreakMode = .byTruncatingHead
        text.addAttribute(.paragraphStyle, value: paragraph,
                          range: NSRange(location: 0, length: text.length))
        miniLabel.attributedStringValue = text
    }

    /// Keep the newest words in view: drop whole lines from the top, then words
    /// from the start of the oldest line left, until it fits.
    private func render() {
        let all = lines()
        if collapsed {
            renderMini(all)
            return
        }
        if !liveText && recording {
            body.attributedStringValue = NSAttributedString(string: note, attributes: [
                .font: bodyFont, .foregroundColor: HUDPalette.secondary,
            ])
            return
        }
        var shown = Array(all.suffix(renderedLines))
        if let first = shown.first, first.committed.count > renderedCharacters {
            shown[0].committed = String(first.committed.suffix(renderedCharacters))
        }
        guard !shown.isEmpty else {
            body.attributedStringValue = NSAttributedString(string: note, attributes: [
                .font: bodyFont, .foregroundColor: HUDPalette.secondary,
            ])
            return
        }
        var clipped = all.count > shown.count
            || (all.count == shown.count && shown.first?.committed != all.first?.committed)
        var text = attributed(shown, clipped: clipped)
        let room = progress == nil ? bodyHeight : bodyHeightWithProgress
        while height(of: text) > room + 1 {
            if shown.count > 1 {
                shown.removeFirst()
            } else {
                var words = shown[0].committed.split(separator: " ", omittingEmptySubsequences: true)
                if words.count > 3 {
                    words.removeFirst(3)
                    shown[0].committed = words.joined(separator: " ") + " "
                    clipped = true
                } else if !shown[0].committed.isEmpty {
                    shown[0].committed = ""
                    clipped = true
                } else {
                    // A single draft longer than the box: show its end.
                    shown[0].draft = String(shown[0].draft.suffix(160))
                    text = attributed(shown, clipped: true)
                    break
                }
            }
            text = attributed(shown, clipped: clipped)
        }
        body.attributedStringValue = text
    }

    // MARK: Showing

    private func present() {
        guard !closedByUser else { return }
        showing += 1
        reposition()
        guard !panel.isVisible || panel.alphaValue < 1 else { return }
        if reduceMotion {
            panel.alphaValue = 1
            panel.orderFrontRegardless()
            return
        }
        if !panel.isVisible { panel.alphaValue = 0 }
        panel.orderFrontRegardless()
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.18
            panel.animator().alphaValue = 1
        }
    }

    private func fadeOut() {
        guard panel.isVisible else { return }
        let token = showing
        guard !reduceMotion else {
            panel.orderOut(nil)
            panel.alphaValue = 1
            return
        }
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.12
            panel.animator().alphaValue = 0
        } completionHandler: { [weak self] in
            // Shown again during the fade: that showing keeps the panel.
            guard let self, self.showing == token else { return }
            self.panel.orderOut(nil)
            self.panel.alphaValue = 1
        }
    }

    // MARK: Position

    private func rememberPosition() {
        let frame = panel.frame
        UserDefaults.standard.set(NSStringFromPoint(NSPoint(x: frame.minX, y: frame.maxY)),
                                  forKey: Self.originKey)
    }

    /// Where the user last put it, if that is still on a screen. Otherwise top
    /// centre, under the menu bar or the notch, where macOS shows its own
    /// capture indicators and where it covers nobody's text field.
    private func reposition() {
        let size = panel.frame.size
        if let saved = UserDefaults.standard.string(forKey: Self.originKey) {
            let topLeft = NSPointFromString(saved)
            let frame = NSRect(x: topLeft.x, y: topLeft.y - size.height,
                               width: size.width, height: size.height)
            if NSScreen.screens.contains(where: { $0.visibleFrame.intersects(frame) }) {
                movingProgrammatically = true
                panel.setFrame(clamped(frame), display: false)
                movingProgrammatically = false
                return
            }
        }
        let screen = NSScreen.main ?? NSScreen.screens.first
        guard let visible = screen?.visibleFrame else { return }
        movingProgrammatically = true
        panel.setFrameOrigin(NSPoint(x: visible.midX - size.width / 2,
                                     y: visible.maxY - size.height - 10))
        movingProgrammatically = false
    }

    /// Wholly inside the screen it is mostly on, so it can always be reached.
    private func clamped(_ frame: NSRect) -> NSRect {
        let screens = NSScreen.screens.map(\.visibleFrame)
        guard let visible = screens.max(by: {
            $0.intersection(frame).width * $0.intersection(frame).height
                < $1.intersection(frame).width * $1.intersection(frame).height
        }) ?? NSScreen.main?.visibleFrame else { return frame }
        var result = frame
        result.origin.x = min(max(result.minX, visible.minX), visible.maxX - result.width)
        result.origin.y = min(max(result.minY, visible.minY), visible.maxY - result.height)
        return result
    }

    #if SPEEGURU_TESTMODE

    /// Pose the panel as it is after a call, with an invented conversation, so
    /// each state can be looked at without recording and transcribing one.
    func forceState(_ name: String) -> Bool {
        switch name {
        case "starting", "measured", "unmeasured", "ready", "failed":
            if collapsedForTest == nil { collapsedForTest = false }
            applyLayout(animated: false)
            begin(hint: "")
            for (isMic, words) in [
                (false, "Thanks for making the time. Shall we start with the delivery dates?"),
                (true, "Yes. The first batch leaves on Tuesday, and the second one a week later."),
                (false, "That works for us. Can you send the list of what is in each batch before then?"),
                (true, "I will send it this afternoon, with the prices we agreed."),
            ] {
                apply(LiveCallTranscriber.Update(isMic: isMic, settled: words, draft: ""))
            }
            let token = beginPostCall(minutes: 80)
            switch name {
            case "measured": showPostCallProgress(.sample(measured: true), token: token)
            case "unmeasured": showPostCallProgress(.sample(measured: false), token: token)
            case "ready":
                showPostCallProgress(.sample(measured: false), token: token)
                showTranscriptReady("An invented transcript.", saved: true, token: token) {}
            case "failed":
                showPostCallProgress(.sample(measured: true), token: token)
                showTranscriptFailed("The audio could not be read.", token: token) {}
            default: break
            }
        case "recording", "muted", "microphone", "long", "lost":
            if collapsedForTest == nil { collapsedForTest = false }
            applyLayout(animated: false)
            let hours = name == "long"
            begin(hint: "⌥⌘R stops · headphones keep Me and Other apart",
                  startedAt: Date().addingTimeInterval(hours ? -3_723 : -772))
            setMicrophoneOnly(name == "microphone", switchable: true)
            for (isMic, words) in [
                (true, "Could you walk us through the numbers for this year?"),
                (false, "As you can see on this slide, revenue doubled, and most of it came from "
                    + "customers who were already with us."),
            ] {
                apply(LiveCallTranscriber.Update(isMic: isMic, settled: words, draft: ""))
            }
            setMuted(name == "muted" || name == "long")
            setMicrophoneLost(name == "lost")
        case "collapse", "expand":
            collapsedForTest = name == "collapse"
            applyLayout(animated: false)
            setProgress(progress)
            render()
        case "hide":
            resetPostCall()
            hide()
            collapsedForTest = nil
            applyLayout(animated: false)
        default:
            return false
        }
        return true
    }

    /// Render the panel to a PNG, as the recording indicator does: capturing
    /// the screen needs a permission a script cannot grant.
    func writeSnapshot(to path: String) -> Bool {
        guard let content = panel.contentView else { return false }
        content.layoutSubtreeIfNeeded()
        let bounds = content.bounds
        guard let bitmap = content.bitmapImageRepForCachingDisplay(in: bounds) else { return false }
        content.cacheDisplay(in: bounds, to: bitmap)
        let composed = NSImage(size: bounds.size)
        composed.lockFocus()
        let radius = background.layer?.cornerRadius ?? 18
        HUDPalette.surface.setFill()
        NSBezierPath(roundedRect: bounds, xRadius: radius, yRadius: radius).fill()
        bitmap.draw(in: bounds)
        composed.unlockFocus()
        guard let data = composed.tiffRepresentation,
              let rep = NSBitmapImageRep(data: data),
              let png = rep.representation(using: .png, properties: [:]) else { return false }
        return (try? png.write(to: URL(fileURLWithPath: path))) != nil
    }

    #endif
}
