// Transcribe Event: the run, speaker naming, and the Event mode of the
// Transcribe Files window.
//
// The run belongs to `EventJob.shared`, not to the view, so closing the window
// never stops it: reopening Transcribe Files shows where it has got to. Every
// process is started off the main thread and read line by line, so a run
// measured in hours never freezes the menu bar. What the lines mean is in
// event_model.swift; this file starts processes and draws.

import AppKit
import Darwin
import UniformTypeIdentifiers

// MARK: - Backend command

/// How `wa_voice.py event` and `wa_voice.py naming` are reached.
///
/// A test build (`build.sh --test`) may point this at a stand-in with
/// SPEEGURU_EVENT_BACKEND, so every state of the window can be driven before
/// the real backend exists. A shipping build has no such switch.
enum EventBackend {
    static var command: Runner.Command {
        #if SPEEGURU_TESTMODE
        if let fake = ProcessInfo.processInfo.environment["SPEEGURU_EVENT_BACKEND"],
           FileManager.default.isExecutableFile(atPath: fake) {
            return Runner.Command(executable: fake, prefix: [])
        }
        #endif
        return .backend
    }

    static func run(_ args: [String], stdin secret: String? = nil) throws -> Data {
        try Runner.run(args, stdin: secret, command: command)
    }
}

// MARK: - Process tree

/// Stops a process and everything it started. The backend runs ffmpeg, a
/// downloader and model servers; stopping only Python would orphan them, still
/// downloading or still writing.
enum ProcessTree {
    private static func children(of pid: pid_t) -> [pid_t] {
        let estimate = proc_listchildpids(pid, nil, 0)
        guard estimate > 0 else { return [] }
        var buffer = [pid_t](repeating: 0, count: Int(estimate) + 16)
        let count = proc_listchildpids(pid, &buffer, Int32(buffer.count * MemoryLayout<pid_t>.size))
        guard count > 0 else { return [] }
        return Array(buffer.prefix(Int(count))).filter { $0 > 0 }
    }

    private static func path(of pid: pid_t) -> String? {
        var buffer = [CChar](repeating: 0, count: 4096)
        guard proc_pidpath(pid, &buffer, UInt32(buffer.count)) > 0 else { return nil }
        return String(cString: buffer)
    }

    /// Collected before anything is signalled: once a parent exits its
    /// children are re-parented to launchd and can no longer be found from it.
    ///
    /// `completion` runs on the main queue once every process has gone or the
    /// SIGKILL pass is done, so quitting can wait for it: an app that exits
    /// straight away never gets to the kill.
    static func terminate(_ root: pid_t, completion: (() -> Void)? = nil) {
        guard root > 0 else {
            if let completion { DispatchQueue.main.async(execute: completion) }
            return
        }
        var all: [pid_t] = []
        var queue = [root]
        while let pid = queue.popLast(), all.count < 512 {
            all.append(pid)
            queue += children(of: pid)
        }
        let known = all.map { ($0, path(of: $0)) }
        for (pid, _) in known.reversed() { kill(pid, SIGTERM) }
        // Whatever ignored SIGTERM is killed three seconds later, but only if
        // the number still belongs to the same program. One whose program
        // could not be read cannot be told from a stranger, so it is left.
        let survivors = {
            known.filter { pid, binary in
                binary != nil && kill(pid, 0) == 0 && path(of: pid) == binary
            }
        }
        DispatchQueue.global(qos: .utility).async {
            let deadline = Date().addingTimeInterval(3)
            while Date() < deadline, !survivors().isEmpty { usleep(100_000) }
            for (pid, _) in survivors() { kill(pid, SIGKILL) }
            if let completion { DispatchQueue.main.async(execute: completion) }
        }
    }
}

// MARK: - Line process

/// One backend process whose stdout is read a line at a time.
///
/// `onLine` runs on a background queue in output order; `onExit` runs once,
/// after both pipes are drained, also in the background.
final class LineProcess {
    private let process = Process()
    private let buffer = LineBuffer()
    private let errors = ErrorTail()

    private final class ErrorTail {
        private let lock = NSLock()
        private var data = Data()

        func append(_ chunk: Data) {
            lock.lock(); defer { lock.unlock() }
            data.append(chunk)
            // Library progress bars can write megabytes to stderr; only the end
            // ever explains a failure.
            if data.count > 65_536 { data = Data(data.suffix(32_768)) }
        }

        var lastLine: String? {
            lock.lock(); defer { lock.unlock() }
            let text = String(decoding: data, as: UTF8.self)
            return text.split(whereSeparator: \.isNewline)
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .last { !$0.isEmpty }
        }

        var text: String {
            lock.lock(); defer { lock.unlock() }
            return String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        }
    }

    /// Everything kept of stderr, for a failure nothing else explains. Complete
    /// once `onExit` has been called.
    var errorText: String { errors.text }

    init(_ arguments: [String], command: Runner.Command = EventBackend.command) {
        process.executableURL = URL(fileURLWithPath: command.executable)
        process.arguments = command.prefix + arguments
        process.environment = Config.helperEnvironment
    }

    func start(onLine: @escaping (Data) -> Void,
               onExit: @escaping (_ status: Int32, _ stderr: String?) -> Void) throws {
        let out = Pipe(), err = Pipe()
        process.standardOutput = out
        process.standardError = err
        process.standardInput = FileHandle.nullDevice
        let reads = DispatchGroup()
        reads.enter()
        reads.enter()
        let buffer = self.buffer, errors = self.errors
        process.terminationHandler = { finished in
            DispatchQueue.global(qos: .utility).async {
                reads.wait()
                onExit(finished.terminationStatus, errors.lastLine)
            }
        }
        do {
            try process.run()
        } catch {
            process.terminationHandler = nil
            // Nothing will read the pipes. A group released while still
            // entered ends the app.
            reads.leave()
            reads.leave()
            throw error
        }
        DispatchQueue.global(qos: .userInitiated).async {
            defer { reads.leave() }
            let handle = out.fileHandleForReading
            while true {
                let chunk = handle.availableData
                guard !chunk.isEmpty else {
                    if let last = buffer.finish() { onLine(last) }
                    return
                }
                buffer.append(chunk).forEach(onLine)
            }
        }
        DispatchQueue.global(qos: .utility).async {
            defer { reads.leave() }
            let handle = err.fileHandleForReading
            while true {
                let chunk = handle.availableData
                guard !chunk.isEmpty else { return }
                errors.append(chunk)
            }
        }
    }

    func terminate(completion: (() -> Void)? = nil) {
        guard process.isRunning else {
            if let completion { DispatchQueue.main.async(execute: completion) }
            return
        }
        ProcessTree.terminate(process.processIdentifier, completion: completion)
    }
}

// MARK: - Transcribing with progress

extension Runner {
    /// Runs `call` or `transcribe` and hands back its transcript, as `run` with
    /// --json does, saying on the way where it has got to. Blocks like `run`,
    /// so never on the main thread; `onProgress` is called on the main thread,
    /// in order, and never after whatever the caller sends there next.
    static func transcribe(_ args: [String],
                           onProgress: @escaping (CallProgress) -> Void) throws -> TranscriptResult {
        let process = LineProcess(args + ["--progress-json"], command: .backend)
        let ended = DispatchSemaphore(value: 0)
        // Written by the one queue that reads the output, and read here only
        // after that queue is done and the process has ended.
        var progress = CallProgress()
        var reported: String?
        var payload: Data?
        var status: Int32 = 0
        try process.start(onLine: { raw in
            guard let line = CallLine.parse(raw) else { return }
            switch line {
            case .plan, .step:
                guard progress.take(line) else { return }
                let update = progress
                DispatchQueue.main.async { onProgress(update) }
            case .error(let message):
                reported = message
            case .result(let object):
                payload = object
            }
        }, onExit: { code, _ in
            status = code
            ended.signal()
        })
        ended.wait()
        if let reported, !reported.isEmpty { throw RunError.failed(reported) }
        guard status == 0, reported == nil else { throw RunError.failed(process.errorText) }
        guard let payload else {
            throw RunError.failed("The transcription stopped without a result.")
        }
        return try JSONDecoder().decode(TranscriptResult.self, from: payload)
    }
}

// MARK: - The run

/// The one event being transcribed, kept for the life of the app.
final class EventJob {
    static let shared = EventJob()
    static let changed = Notification.Name("SpeeGuruEventJobChanged")

    enum Phase: Equatable {
        case idle
        case running
        case finished(EventResult)
        case failed(String)
        case cancelled
    }

    private(set) var phase: Phase = .idle
    private(set) var request: EventRequest?
    private(set) var progress: EventProgress?
    private(set) var started: Date?
    /// False from the moment an outcome arrives until the window has shown it,
    /// so the menu can say "ready" and reopening goes straight to it.
    private(set) var outcomeSeen = true

    private var generation = 0
    private var process: LineProcess?
    /// The pasted agenda, written to a private file for this run only.
    private var agendaScratch: URL?
    private var reportedError: String?
    private var reportedResult: EventResult?

    /// From Cancel until every process of the cancelled run has gone.
    private(set) var stopping = false

    var isRunning: Bool { phase == .running }

    func start(_ request: EventRequest) {
        guard !isRunning, !stopping else { return }
        generation += 1
        let generation = self.generation
        self.request = request
        progress = nil
        reportedError = nil
        reportedResult = nil
        started = Date()
        outcomeSeen = true
        phase = .running
        dropAgendaScratch()
        if request.needsAgendaScratch, let text = request.trimmedAgendaText {
            do {
                agendaScratch = try AgendaScratch.write(text)
            } catch {
                phase = .failed("The pasted agenda could not be saved for the run. " + error.localizedDescription)
                outcomeSeen = false
                notify()
                return
            }
        }
        let process = LineProcess(request.arguments(pastedAgendaFile: agendaScratch?.path))
        self.process = process
        do {
            try process.start(onLine: { [weak self] raw in
                guard let line = EventLine.parse(raw) else { return }
                DispatchQueue.main.async { self?.take(line, generation: generation) }
            }, onExit: { [weak self] status, stderr in
                DispatchQueue.main.async { self?.finish(status: status, stderr: stderr, generation: generation) }
            })
        } catch {
            self.process = nil
            dropAgendaScratch()
            phase = .failed("The transcription helper could not be started. " + error.localizedDescription)
            outcomeSeen = false
        }
        notify()
    }

    private func take(_ line: EventLine, generation: Int) {
        guard generation == self.generation, isRunning else { return }
        switch line {
        case .progress(let update):
            progress = update
            notify()
        case .error(let message):
            reportedError = message
        case .result(let result):
            reportedResult = result
        }
    }

    private func finish(status: Int32, stderr: String?, generation: Int) {
        // A cancelled run's last words are not news: nothing it says after
        // Cancel reaches the window, so no half-made result is ever shown.
        guard generation == self.generation, isRunning else { return }
        process = nil
        dropAgendaScratch()
        if let error = reportedError {
            phase = .failed(error)
        } else if status == 0, let result = reportedResult {
            phase = .finished(result)
        } else if status != 0 {
            let detail = stderr.map { String($0.prefix(400)) }
            phase = .failed(detail ?? "The transcription stopped unexpectedly (code \(status)).")
        } else {
            phase = .failed("The transcription stopped without a result.")
        }
        outcomeSeen = false
        notify()
    }

    /// Stops the run and everything it started. The inputs stay in the window.
    /// `completion` runs on the main queue once the processes are gone; until
    /// then `stopping` is true and Start waits, as the backend still holds
    /// its one-event lock and would refuse a new run.
    func cancel(completion: (() -> Void)? = nil) {
        guard isRunning else {
            if let completion { DispatchQueue.main.async(execute: completion) }
            return
        }
        generation += 1
        if let process {
            stopping = true
            process.terminate { [weak self] in
                self?.stopping = false
                self?.notify()
                completion?()
            }
        } else if let completion {
            DispatchQueue.main.async(execute: completion)
        }
        process = nil
        dropAgendaScratch()
        progress = nil
        phase = .cancelled
        outcomeSeen = true
        notify()
    }

    /// Back to an empty footer after a result, for the next event.
    func reset() {
        guard !isRunning else { return }
        phase = .idle
        progress = nil
        outcomeSeen = true
        notify()
    }

    private func dropAgendaScratch() {
        AgendaScratch.remove(agendaScratch)
        agendaScratch = nil
    }

    func markSeen() {
        guard !outcomeSeen else { return }
        outcomeSeen = true
        notify()
    }

    /// How far the run is, as a whole, for the menu row: steps completed plus
    /// the current one's fraction.
    var overallFraction: Double? {
        guard isRunning, let request else { return nil }
        let steps = request.steps
        guard let progress, let stage = progress.knownStage else { return 0 }
        if stage == .done { return 1 }
        guard let index = steps.firstIndex(of: stage) else { return nil }
        return (Double(index) + (progress.clampedFraction ?? 0)) / Double(steps.count)
    }

    private func notify() {
        NotificationCenter.default.post(name: Self.changed, object: self)
    }
}

// MARK: - Speaker naming

/// What `wa_voice.py naming` reports, and every change to it, for both the
/// Event window and Settings & Model > Speaker Naming. Python owns the
/// choice, the model and the keychain; this only asks and reports.
final class SpeakerNaming {
    static let shared = SpeakerNaming()
    static let changed = Notification.Name("SpeeGuruSpeakerNamingChanged")

    private(set) var status: NamingStatus?
    /// A read has finished, whether or not it worked.
    private(set) var checked = false
    /// Why the status could not be read, when it could not.
    private(set) var problem: String?
    private(set) var installing = false
    private(set) var installFraction: Double?
    private(set) var installMessage: String?
    private(set) var installFailure: String?
    /// The last change, said once in the menu: "Local model installed".
    private(set) var lastMessage: String?
    private(set) var busy = false
    private var generation = 0
    private var installProcess: LineProcess?
    /// Bumped by a cancel, so the stopped install's exit is not reported.
    private var installGeneration = 0

    func refresh() {
        generation += 1
        let generation = self.generation
        DispatchQueue.global(qos: .utility).async { [weak self] in
            var fresh: NamingStatus?
            var failure: String?
            do {
                let data = try EventBackend.run(["naming", "status", "--json"])
                fresh = NamingStatus.decode(data)
                if fresh == nil { failure = "Its status could not be read." }
            } catch {
                failure = error.localizedDescription
            }
            DispatchQueue.main.async {
                guard let self, generation == self.generation else { return }
                self.checked = true
                // A failed read clears what was known rather than leaving a
                // stale answer on screen: a backend that cannot report its
                // naming settings is unlikely to name anyone either.
                self.status = fresh
                self.problem = fresh == nil ? failure : nil
                self.notify()
            }
        }
    }

    /// One write, in the background; the status is read again after it.
    private func perform(_ args: [String], stdin secret: String? = nil, done: String,
                         completion: ((String?) -> Void)?) {
        busy = true
        notify()
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            var failure: String?
            do { _ = try EventBackend.run(args, stdin: secret) }
            catch { failure = error.localizedDescription }
            DispatchQueue.main.async {
                guard let self else { return }
                self.busy = false
                if failure == nil { self.lastMessage = done }
                self.refresh()
                completion?(failure)
                self.notify()
            }
        }
    }

    func use(_ engine: NamingEngine, completion: ((String?) -> Void)? = nil) {
        perform(["naming", "set", engine.rawValue], done: "Speaker naming: \(engine.segmentTitle)",
                completion: completion)
    }

    /// The key goes from the secure field to the child's stdin and from there
    /// to the login keychain: never an argument, never a log line.
    func saveKey(_ key: String, completion: ((String?) -> Void)? = nil) {
        perform(["naming", "key"], stdin: key, done: "Anthropic key saved", completion: completion)
    }

    func forgetKey(completion: ((String?) -> Void)? = nil) {
        perform(["naming", "forget"], done: "Anthropic key forgotten", completion: completion)
    }

    /// `naming remove`: deletes the model SpeeGuru downloaded, never LM
    /// Studio's copy. A failure is shown as the backend words it.
    func removeLocal(completion: ((String?) -> Void)? = nil) {
        perform(["naming", "remove"], done: "Local model removed", completion: completion)
    }

    /// About 16 GB, once, unless LM Studio already has the model, in which
    /// case the backend reuses that copy. Progress arrives a line at a time.
    func install(thenUse engine: NamingEngine?, completion: ((String?) -> Void)? = nil) {
        guard !installing else { return }
        installing = true
        installFraction = nil
        installMessage = nil
        installFailure = nil
        lastMessage = nil
        installGeneration += 1
        let installGeneration = self.installGeneration
        notify()
        var reported: String?
        // The backend holds a lock for the install; a second one (another
        // copy of the app, or one left running) gets an error line, "Another
        // ... is already running", which is shown like any other failure.
        let process = LineProcess(["naming", "install", "--progress-json"])
        installProcess = process
        let finish: (String?) -> Void = { [weak self] failure in
            guard let self, installGeneration == self.installGeneration else { return }
            self.installProcess = nil
            self.installing = false
            self.installFailure = failure
            if failure == nil {
                self.lastMessage = "Local model installed"
                if let engine { self.use(engine) } else { self.refresh() }
            } else {
                self.refresh()
            }
            completion?(failure)
            self.notify()
        }
        do {
            try process.start(onLine: { [weak self] raw in
                guard let line = NamingInstallLine.parse(raw) else { return }
                DispatchQueue.main.async {
                    guard let self, installGeneration == self.installGeneration else { return }
                    if let failure = line.failure { reported = failure }
                    if let fraction = line.fraction { self.installFraction = min(1, max(0, fraction)) }
                    if let message = line.message, !message.isEmpty { self.installMessage = message }
                    self.notify()
                }
            }, onExit: { status, stderr in
                DispatchQueue.main.async {
                    let failure = status == 0 && reported == nil ? nil
                        : (reported ?? stderr ?? "The local model could not be installed.")
                    finish(failure)
                }
            })
        } catch {
            finish("The install could not be started. " + error.localizedDescription)
        }
    }

    /// Stops the install and everything it started (pip, the download), so
    /// nothing goes on writing into the model folder after the app has gone.
    /// `completion` runs on the main queue once the processes are gone.
    func cancelInstall(completion: (() -> Void)? = nil) {
        guard installing, let process = installProcess else {
            if let completion { DispatchQueue.main.async(execute: completion) }
            return
        }
        installGeneration += 1
        installProcess = nil
        installing = false
        installFraction = nil
        installMessage = nil
        installFailure = nil
        process.terminate(completion: completion)
        notify()
    }

    /// "about 16 GB", from the status when it knows.
    var sizeNote: String {
        let size = status?.local.size_gb ?? 0
        return String(format: "about %.0f GB", size > 1 ? size.rounded() : 16)
    }

    private func notify() {
        NotificationCenter.default.post(name: Self.changed, object: self)
    }
}

// MARK: - Small views

/// A thin bar in the brand colour. NSProgressIndicator draws in the system
/// accent, which on most Macs is blue and belongs to some other app.
final class BrandProgressBar: NSView {
    var fraction: Double = 0 { didSet { needsDisplay = true } }
    /// The live panel is always dark green, where the brand green is lost.
    var color: NSColor = BrandPalette.accent { didSet { needsDisplay = true } }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        // VoiceOver reads the value when it is asked for. Nothing is posted as
        // it moves, so a long run is not announced tick by tick.
        setAccessibilityElement(true)
        setAccessibilityRole(.progressIndicator)
        setAccessibilityMinValue(0)
        setAccessibilityMaxValue(1)
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    override func accessibilityValue() -> Any? { NSNumber(value: min(1, max(0, fraction))) }

    override var intrinsicContentSize: NSSize { NSSize(width: NSView.noIntrinsicMetric, height: 5) }

    override func draw(_ dirtyRect: NSRect) {
        let track = NSBezierPath(roundedRect: bounds, xRadius: bounds.height / 2, yRadius: bounds.height / 2)
        NSColor.labelColor.withAlphaComponent(0.12).setFill()
        track.fill()
        let width = bounds.width * CGFloat(min(1, max(0, fraction)))
        guard width > 0 else { return }
        let fill = NSRect(x: 0, y: 0, width: max(width, bounds.height), height: bounds.height)
        color.setFill()
        NSBezierPath(roundedRect: fill, xRadius: bounds.height / 2, yRadius: bounds.height / 2).fill()
    }
}

/// The step a transcription is on, over one bar for the whole run: "Step 3 of
/// 5 · Telling the speakers apart", and how far the run is on the right.
///
/// A step that cannot be measured leaves the bar where it is and turns a
/// spinner beside the percentage, so a still bar never looks like a stopped one.
final class StepProgressView: NSView {
    private let stepLabel = NSTextField(labelWithString: "")
    private let percentLabel = NSTextField(labelWithString: "")
    private let spinner = NSProgressIndicator()
    private let bar = BrandProgressBar()

    init(textSize: CGFloat = 11, textColor: NSColor = .labelColor,
         percentColor: NSColor = .secondaryLabelColor, barColor: NSColor = BrandPalette.accent) {
        super.init(frame: .zero)
        stepLabel.font = .systemFont(ofSize: textSize, weight: .medium)
        stepLabel.textColor = textColor
        stepLabel.lineBreakMode = .byTruncatingTail
        stepLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        percentLabel.font = .monospacedDigitSystemFont(ofSize: textSize, weight: .regular)
        percentLabel.textColor = percentColor
        percentLabel.alignment = .right
        percentLabel.setContentHuggingPriority(.required, for: .horizontal)
        percentLabel.setContentCompressionResistancePriority(.required, for: .horizontal)
        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.isDisplayedWhenStopped = false
        // The bar is the one progress indicator here for VoiceOver.
        spinner.setAccessibilityElement(false)
        bar.color = barColor
        bar.setAccessibilityLabel("Transcription progress")
        for view in [stepLabel, percentLabel, spinner, bar] as [NSView] {
            view.translatesAutoresizingMaskIntoConstraints = false
            addSubview(view)
        }
        NSLayoutConstraint.activate([
            stepLabel.topAnchor.constraint(equalTo: topAnchor, constant: 1),
            stepLabel.leadingAnchor.constraint(equalTo: leadingAnchor),
            stepLabel.trailingAnchor.constraint(lessThanOrEqualTo: spinner.leadingAnchor, constant: -6),
            percentLabel.firstBaselineAnchor.constraint(equalTo: stepLabel.firstBaselineAnchor),
            percentLabel.trailingAnchor.constraint(equalTo: trailingAnchor),
            spinner.trailingAnchor.constraint(equalTo: percentLabel.leadingAnchor, constant: -6),
            spinner.centerYAnchor.constraint(equalTo: stepLabel.centerYAnchor),
            spinner.widthAnchor.constraint(equalToConstant: 16),
            spinner.heightAnchor.constraint(equalToConstant: 16),
            bar.topAnchor.constraint(equalTo: stepLabel.bottomAnchor, constant: 7),
            bar.leadingAnchor.constraint(equalTo: leadingAnchor),
            bar.trailingAnchor.constraint(equalTo: trailingAnchor),
            bar.heightAnchor.constraint(equalToConstant: 5),
            bar.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])
        isHidden = true
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    func show(_ progress: CallProgress) {
        isHidden = false
        let unmeasured = progress.fraction == nil
        let still = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        // With Reduce Motion the line says "still going" instead of the spinner.
        stepLabel.stringValue = progress.stepLine + (unmeasured && still ? "…" : "")
        stepLabel.toolTip = progress.stepLine
        percentLabel.stringValue = progress.percentText
        bar.fraction = progress.overall
        if unmeasured && !still { spinner.startAnimation(nil) } else { spinner.stopAnimation(nil) }
    }

    /// The work has ended, or is no longer what is on screen.
    func clear() {
        isHidden = true
        spinner.stopAnimation(nil)
    }
}

/// A rounded panel inside the window, tinted with the brand colour.
final class EventCard: NSView {
    var tint: NSColor = BrandPalette.accent { didSet { needsDisplay = true } }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    override var wantsUpdateLayer: Bool { true }

    override func updateLayer() {
        effectiveAppearance.performAsCurrentDrawingAppearance {
            layer?.cornerRadius = 10
            layer?.borderWidth = 1
            layer?.borderColor = tint.withAlphaComponent(0.35).cgColor
            layer?.backgroundColor = tint.withAlphaComponent(0.08).cgColor
        }
    }
}

/// A text view that says what goes in it while it is empty.
final class PlaceholderTextView: NSTextView {
    var placeholder = ""

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard string.isEmpty, !placeholder.isEmpty else { return }
        let padding = textContainer?.lineFragmentPadding ?? 0
        let origin = NSPoint(x: textContainerInset.width + padding, y: textContainerInset.height)
        let rect = NSRect(x: origin.x, y: origin.y,
                          width: bounds.width - origin.x * 2, height: bounds.height - origin.y)
        (placeholder as NSString).draw(in: rect, withAttributes: [
            .font: font ?? NSFont.systemFont(ofSize: 12),
            .foregroundColor: NSColor.placeholderTextColor,
        ])
    }

    override func didChangeText() {
        super.didChangeText()
        needsDisplay = true
    }
}

// MARK: - The Event view

/// Transcribe Event, the second mode of the Transcribe Files window.
///
/// Top to bottom it is the order of the decisions: what to transcribe, what
/// the agenda is, whether and how to name the speakers. The footer is the one
/// part that changes with the run: Start, then progress with Cancel, then the
/// result or the error. The inputs are never cleared by a failure or a
/// Cancel, so trying again is one click.
final class EventView: DropView, NSTextFieldDelegate, NSTextViewDelegate {
    static let preferredSize = NSSize(width: 380, height: 612)

    var onFiles: (() -> Void)?
    var onVoiceNotes: (() -> Void)?

    private let job = EventJob.shared
    private let naming = SpeakerNaming.shared

    let modeSwitch = NSSegmentedControl(labels: ["Files", "Event"], trackingMode: .selectOne,
                                        target: nil, action: nil)
    private let voiceNotesButton = NSButton()
    private let intro = NSTextField(wrappingLabelWithString: "")

    private let sourceField = NSTextField()
    private let sourceChoose = NSButton()
    private let sourceNote = NSTextField(wrappingLabelWithString: "")

    private let agendaChoose = NSButton()
    private let agendaScroll = NSScrollView()
    private let agendaText = PlaceholderTextView()
    private let agendaFileRow = NSStackView()
    private let agendaFileName = NSTextField(labelWithString: "")
    private let agendaRemove = NSButton()
    private let agendaNote = NSTextField(wrappingLabelWithString: "")
    private var agendaFile: String?

    private let namingSwitch = NSSegmentedControl(labels: NamingEngine.allCases.map(\.segmentTitle),
                                                  trackingMode: .selectOne, target: nil, action: nil)
    private let namingNote = NSTextField(wrappingLabelWithString: "")
    private let namingSpinner = NSProgressIndicator()
    private let installRow = NSStackView()
    private let installButton = NSButton()
    private let installProgress = NSStackView()
    private let installBar = BrandProgressBar()
    private let installStatus = NSTextField(labelWithString: "")
    private let cloudWarning = NSStackView()
    private let cloudWarningText = NSTextField(wrappingLabelWithString: "")
    private let keyRow = NSStackView()
    private let keyField = NSSecureTextField()
    private let keySave = NSButton()
    /// The naming engine for this window; nil until the status says the default.
    private var chosenNaming: NamingEngine?

    private let footer = EventCard()
    private let idleRow = NSStackView()
    private let idleHint = NSTextField(wrappingLabelWithString: "")
    private let startButton = NSButton()

    private let runningBox = NSStackView()
    private let stageLabel = NSTextField(labelWithString: "")
    private let percentLabel = NSTextField(labelWithString: "")
    private let runSpinner = NSProgressIndicator()
    private let runBar = BrandProgressBar()
    private let runMessage = NSTextField(labelWithString: "")
    private let elapsedLabel = NSTextField(labelWithString: "")
    private let cancelButton = NSButton()

    private let resultBox = NSStackView()
    private let resultTitle = NSTextField(wrappingLabelWithString: "")
    private let resultMeta = NSTextField(labelWithString: "")
    private let resultNamingNote = NSTextField(wrappingLabelWithString: "")
    private let resultNamingWarning = NSStackView()
    private let resultNamingWarningText = NSTextField(wrappingLabelWithString: "")
    private let resultNames = NSTextField(wrappingLabelWithString: "")
    private let resultNote = NSTextField(labelWithString: "")
    private let openButton = NSButton()
    private let revealButton = NSButton()
    private let newButton = NSButton()

    private let errorBox = NSStackView()
    private let errorTitle = NSTextField(labelWithString: "")
    private let errorText = NSTextField(wrappingLabelWithString: "")
    private let retryButton = NSButton()

    private var ticker: Timer?
    private var observers: [NSObjectProtocol] = []

    private static let inner: CGFloat = preferredSize.width - 32

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        build()
        onDrop = { [weak self] paths in self?.dropped(paths) }
        let center = NotificationCenter.default
        observers.append(center.addObserver(forName: EventJob.changed, object: nil, queue: .main) { [weak self] _ in
            guard let self else { return }
            self.render()
            // An ending that arrives while this is on screen has been seen.
            if self.window?.isVisible == true, !self.isHidden { self.job.markSeen() }
        })
        observers.append(center.addObserver(forName: SpeakerNaming.changed, object: nil, queue: .main) { [weak self] _ in
            self?.render()
        })
        render()
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    deinit { observers.forEach { NotificationCenter.default.removeObserver($0) } }

    // MARK: Building

    private func sectionLabel(_ text: String) -> NSTextField {
        let label = NSTextField(labelWithString: text)
        label.font = .systemFont(ofSize: 9, weight: .semibold)
        label.textColor = .tertiaryLabelColor
        return label
    }

    private func note(_ field: NSTextField, lines: Int = 2, width: CGFloat = inner) {
        field.font = .systemFont(ofSize: 11)
        field.textColor = .secondaryLabelColor
        field.maximumNumberOfLines = lines
        field.lineBreakMode = .byWordWrapping
        field.preferredMaxLayoutWidth = width
        field.setContentCompressionResistancePriority(.required, for: .vertical)
    }

    private func smallButton(_ button: NSButton, _ title: String, _ action: Selector) {
        button.title = title
        button.bezelStyle = .rounded
        button.controlSize = .small
        button.font = .systemFont(ofSize: 11)
        button.target = self
        button.action = action
        button.setContentHuggingPriority(.required, for: .horizontal)
        button.setContentCompressionResistancePriority(.required, for: .horizontal)
    }

    private func row(_ views: [NSView], spacing: CGFloat = 8) -> NSStackView {
        let stack = NSStackView(views: views)
        stack.orientation = .horizontal
        stack.alignment = .centerY
        stack.spacing = spacing
        return stack
    }

    private func build() {
        modeSwitch.segmentStyle = .rounded
        modeSwitch.controlSize = .small
        modeSwitch.font = .systemFont(ofSize: 11)
        modeSwitch.selectedSegment = 1
        modeSwitch.selectedSegmentBezelColor = BrandPalette.accent
        modeSwitch.target = self
        modeSwitch.action = #selector(modeChanged)
        modeSwitch.setToolTip("Files: one or more recordings, transcribed in turn", forSegment: 0)
        modeSwitch.setToolTip("Event: one long recording with many speakers", forSegment: 1)
        modeSwitch.translatesAutoresizingMaskIntoConstraints = false

        voiceNotesButton.title = "Voice notes"
        voiceNotesButton.bezelStyle = .accessoryBarAction
        voiceNotesButton.controlSize = .small
        voiceNotesButton.font = .systemFont(ofSize: 11)
        voiceNotesButton.toolTip = "Back to WhatsApp voice notes"
        voiceNotesButton.target = self
        voiceNotesButton.action = #selector(voiceNotes)
        voiceNotesButton.translatesAutoresizingMaskIntoConstraints = false

        intro.stringValue = "For many speakers: panels, conferences, livestreams. "
            + "Speakers are told apart, and named from the agenda if you want."
        note(intro)

        // Source
        sourceField.placeholderString = "Paste a YouTube link, or choose a file"
        sourceField.font = .systemFont(ofSize: 12)
        sourceField.lineBreakMode = .byTruncatingMiddle
        sourceField.cell?.usesSingleLineMode = true
        sourceField.delegate = self
        sourceField.target = self
        sourceField.action = #selector(sourceReturn)
        sourceField.cell?.sendsActionOnEndEditing = false
        sourceField.setAccessibilityLabel("Source: a YouTube link or a file path")
        sourceField.setContentHuggingPriority(.defaultLow, for: .horizontal)
        // A long path must truncate, never widen the window to fit itself.
        sourceField.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        smallButton(sourceChoose, "Choose File…", #selector(chooseSource))
        note(sourceNote)

        // Agenda
        smallButton(agendaChoose, "Choose File…", #selector(chooseAgenda))
        agendaText.placeholder = "Paste the agenda: sessions, times and who speaks"
        agendaText.font = .systemFont(ofSize: 12)
        agendaText.isRichText = false
        agendaText.allowsUndo = true
        agendaText.drawsBackground = false
        agendaText.textContainerInset = NSSize(width: 4, height: 5)
        agendaText.isVerticallyResizable = true
        agendaText.isHorizontallyResizable = false
        agendaText.autoresizingMask = [.width]
        agendaText.textContainer?.widthTracksTextView = true
        agendaText.isAutomaticQuoteSubstitutionEnabled = false
        agendaText.isAutomaticDashSubstitutionEnabled = false
        agendaText.delegate = self
        agendaText.setAccessibilityLabel("Agenda text")
        agendaScroll.documentView = agendaText
        agendaScroll.hasVerticalScroller = true
        agendaScroll.autohidesScrollers = true
        agendaScroll.drawsBackground = false
        agendaScroll.wantsLayer = true
        agendaScroll.layer?.cornerRadius = 6
        agendaScroll.layer?.borderWidth = 1
        agendaScroll.translatesAutoresizingMaskIntoConstraints = false
        agendaScroll.heightAnchor.constraint(equalToConstant: 62).isActive = true

        let fileIcon = NSImageView(image: NSImage(systemSymbolName: "doc.text", accessibilityDescription: nil) ?? NSImage())
        fileIcon.contentTintColor = BrandPalette.accent
        agendaFileName.font = .systemFont(ofSize: 12, weight: .medium)
        agendaFileName.lineBreakMode = .byTruncatingMiddle
        agendaFileName.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        smallButton(agendaRemove, "Remove", #selector(removeAgendaFile))
        agendaFileRow.setViews([fileIcon, agendaFileName, NSView(), agendaRemove], in: .leading)
        agendaFileRow.orientation = .horizontal
        agendaFileRow.alignment = .centerY
        agendaFileRow.spacing = 6
        note(agendaNote)

        // Speaker naming
        namingSwitch.segmentStyle = .rounded
        namingSwitch.controlSize = .regular
        namingSwitch.font = .systemFont(ofSize: 12)
        namingSwitch.selectedSegmentBezelColor = BrandPalette.accent
        namingSwitch.target = self
        namingSwitch.action = #selector(namingChanged)
        namingSwitch.segmentDistribution = .fillEqually
        namingSwitch.setToolTip("Speakers stay Speaker 1, Speaker 2", forSegment: 0)
        namingSwitch.setToolTip("Gemma on this Mac: nothing leaves it", forSegment: 1)
        namingSwitch.setToolTip("Claude, with your own Anthropic key: the transcript text is sent to Anthropic", forSegment: 2)
        namingSwitch.setAccessibilityLabel("Speaker naming")
        note(namingNote, lines: 3)
        namingSpinner.style = .spinning
        namingSpinner.controlSize = .small
        namingSpinner.isDisplayedWhenStopped = false

        smallButton(installButton, "Install", #selector(installLocal))
        installRow.setViews([installButton], in: .leading)
        installRow.orientation = .horizontal

        installStatus.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        installStatus.textColor = .secondaryLabelColor
        installStatus.lineBreakMode = .byTruncatingTail
        installStatus.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        installProgress.setViews([installBar, installStatus], in: .leading)
        installProgress.orientation = .vertical
        installProgress.alignment = .leading
        installProgress.spacing = 4

        let warningIcon = NSImageView(image: NSImage(systemSymbolName: "exclamationmark.icloud",
                                                     accessibilityDescription: "Leaves this Mac") ?? NSImage())
        warningIcon.contentTintColor = .systemOrange
        warningIcon.setContentHuggingPriority(.required, for: .horizontal)
        note(cloudWarningText, lines: 3, width: Self.inner - 24)
        cloudWarningText.textColor = .labelColor
        cloudWarningText.stringValue = "The transcript text is sent to Anthropic, with your key, "
            + "to find the names. The audio stays on this Mac."
        cloudWarning.setViews([warningIcon, cloudWarningText], in: .leading)
        cloudWarning.orientation = .horizontal
        cloudWarning.alignment = .top
        cloudWarning.spacing = 6

        keyField.placeholderString = "Anthropic API key (sk-ant-…)"
        keyField.font = .systemFont(ofSize: 12)
        keyField.delegate = self
        keyField.target = self
        keyField.action = #selector(keyReturn)
        keyField.cell?.sendsActionOnEndEditing = false
        keyField.setAccessibilityLabel("Anthropic API key")
        keyField.setContentHuggingPriority(.defaultLow, for: .horizontal)
        keyField.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        smallButton(keySave, "Save Key", #selector(saveKey))
        keyRow.setViews([keyField, keySave], in: .leading)
        keyRow.orientation = .horizontal
        keyRow.alignment = .centerY
        keyRow.spacing = 8

        let agendaHeader = row([sectionLabel("AGENDA  ·  OPTIONAL"), NSView(), agendaChoose])
        let namingHeader = row([sectionLabel("SPEAKER NAMES"), NSView(), namingSpinner])
        let sourceRow = row([sourceField, sourceChoose])

        let form = NSStackView(views: [
            intro,
            sectionLabel("SOURCE"), sourceRow, sourceNote,
            agendaHeader, agendaScroll, agendaFileRow, agendaNote,
            namingHeader, namingSwitch, cloudWarning, namingNote, installRow, installProgress, keyRow,
        ])
        form.orientation = .vertical
        form.alignment = .leading
        form.spacing = 6
        form.setCustomSpacing(14, after: intro)
        form.setCustomSpacing(14, after: sourceNote)
        form.setCustomSpacing(14, after: agendaNote)
        form.setCustomSpacing(8, after: namingSwitch)
        form.translatesAutoresizingMaskIntoConstraints = false
        for view in [sourceRow, agendaHeader, agendaScroll, agendaFileRow, namingHeader, namingSwitch,
                     installProgress, cloudWarning, keyRow] {
            view.translatesAutoresizingMaskIntoConstraints = false
            view.widthAnchor.constraint(equalTo: form.widthAnchor).isActive = true
        }
        installBar.translatesAutoresizingMaskIntoConstraints = false
        installBar.widthAnchor.constraint(equalTo: installProgress.widthAnchor).isActive = true

        buildFooter()

        for view in [modeSwitch, voiceNotesButton, form, footer] as [NSView] { addSubview(view) }
        NSLayoutConstraint.activate([
            modeSwitch.topAnchor.constraint(equalTo: topAnchor, constant: 10),
            modeSwitch.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 14),
            voiceNotesButton.centerYAnchor.constraint(equalTo: modeSwitch.centerYAnchor),
            voiceNotesButton.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -14),

            form.topAnchor.constraint(equalTo: modeSwitch.bottomAnchor, constant: 12),
            form.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 16),
            form.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -16),
            form.bottomAnchor.constraint(lessThanOrEqualTo: footer.topAnchor, constant: -12),

            footer.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 12),
            footer.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12),
            footer.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -12),
        ])
    }

    private func buildFooter() {
        footer.translatesAutoresizingMaskIntoConstraints = false
        let width = Self.preferredSize.width - 24 - 24

        // Idle: what is missing, or that it is ready, and Start.
        note(idleHint, lines: 3, width: width - 90)
        // No Return key equivalent: Return in the agenda is a new line, and
        // must never start an hour of work. Return in the source field starts.
        startButton.title = "Start"
        startButton.bezelStyle = .rounded
        startButton.bezelColor = BrandPalette.accent
        startButton.target = self
        startButton.action = #selector(startIfReady)
        startButton.setContentHuggingPriority(.required, for: .horizontal)
        startButton.setContentCompressionResistancePriority(.required, for: .horizontal)
        idleRow.setViews([idleHint, NSView(), startButton], in: .leading)
        idleRow.orientation = .horizontal
        idleRow.alignment = .centerY
        idleRow.spacing = 8

        // Running: which step, how far, what it is doing, how long so far.
        stageLabel.font = .systemFont(ofSize: 12, weight: .semibold)
        stageLabel.lineBreakMode = .byTruncatingTail
        stageLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        percentLabel.font = .monospacedDigitSystemFont(ofSize: 12, weight: .medium)
        percentLabel.textColor = BrandPalette.accent
        percentLabel.setContentHuggingPriority(.required, for: .horizontal)
        runSpinner.style = .spinning
        runSpinner.controlSize = .small
        runSpinner.isDisplayedWhenStopped = false
        let stageRow = row([runSpinner, stageLabel, NSView(), percentLabel], spacing: 6)
        runMessage.font = .systemFont(ofSize: 11)
        runMessage.textColor = .secondaryLabelColor
        runMessage.lineBreakMode = .byTruncatingTail
        runMessage.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        elapsedLabel.font = .monospacedDigitSystemFont(ofSize: 10, weight: .regular)
        elapsedLabel.textColor = .tertiaryLabelColor
        elapsedLabel.lineBreakMode = .byTruncatingTail
        elapsedLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        smallButton(cancelButton, "Cancel", #selector(cancelRun))
        cancelButton.keyEquivalent = "."
        cancelButton.keyEquivalentModifierMask = .command
        cancelButton.toolTip = "Stop transcribing this event (⌘.)"
        let elapsedRow = row([elapsedLabel, NSView(), cancelButton])
        runningBox.setViews([stageRow, runBar, runMessage, elapsedRow], in: .leading)
        runningBox.orientation = .vertical
        runningBox.alignment = .leading
        runningBox.spacing = 6
        runningBox.setCustomSpacing(8, after: stageRow)

        // Finished: what it was, how long, who spoke, and the two ways to it.
        let check = NSImageView(image: NSImage(systemSymbolName: "checkmark.circle.fill",
                                               accessibilityDescription: "Done") ?? NSImage())
        check.contentTintColor = BrandPalette.accent
        check.setContentHuggingPriority(.required, for: .horizontal)
        resultTitle.font = .systemFont(ofSize: 13, weight: .semibold)
        resultTitle.maximumNumberOfLines = 2
        resultTitle.lineBreakMode = .byTruncatingTail
        resultTitle.preferredMaxLayoutWidth = width - 24
        resultTitle.setContentCompressionResistancePriority(.required, for: .vertical)
        let titleRow = row([check, resultTitle], spacing: 6)
        titleRow.alignment = .firstBaseline
        resultMeta.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        resultMeta.textColor = .secondaryLabelColor
        note(resultNamingNote, lines: 2, width: width)
        let warnIcon = NSImageView(image: NSImage(systemSymbolName: "exclamationmark.triangle",
                                                  accessibilityDescription: "Warning") ?? NSImage())
        warnIcon.contentTintColor = .tertiaryLabelColor
        warnIcon.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 10, weight: .regular)
        warnIcon.setContentHuggingPriority(.required, for: .horizontal)
        note(resultNamingWarningText, lines: 3, width: width - 18)
        resultNamingWarningText.font = .systemFont(ofSize: 10)
        resultNamingWarningText.textColor = .tertiaryLabelColor
        resultNamingWarning.setViews([warnIcon, resultNamingWarningText], in: .leading)
        resultNamingWarning.orientation = .horizontal
        resultNamingWarning.alignment = .firstBaseline
        resultNamingWarning.spacing = 4
        note(resultNames, lines: 2, width: width)
        resultNames.textColor = .labelColor
        resultNote.font = .systemFont(ofSize: 10)
        resultNote.textColor = .tertiaryLabelColor
        smallButton(openButton, "Open Transcript", #selector(openTranscript))
        openButton.bezelColor = BrandPalette.accent
        smallButton(revealButton, "Reveal in Finder", #selector(revealTranscript))
        newButton.title = "New Event"
        newButton.bezelStyle = .accessoryBarAction
        newButton.controlSize = .small
        newButton.font = .systemFont(ofSize: 11)
        newButton.contentTintColor = BrandPalette.accent
        newButton.target = self
        newButton.action = #selector(newEvent)
        let resultButtons = row([openButton, revealButton, NSView(), newButton])
        resultBox.setViews([titleRow, resultMeta, resultNamingNote, resultNamingWarning, resultNames,
                            resultNote, resultButtons], in: .leading)
        resultBox.orientation = .vertical
        resultBox.alignment = .leading
        resultBox.spacing = 4
        resultBox.setCustomSpacing(10, after: resultNote)

        // Failed: what went wrong, said plainly, and the inputs left as they were.
        let warn = NSImageView(image: NSImage(systemSymbolName: "exclamationmark.triangle.fill",
                                              accessibilityDescription: "Error") ?? NSImage())
        warn.contentTintColor = .systemRed
        warn.setContentHuggingPriority(.required, for: .horizontal)
        errorTitle.font = .systemFont(ofSize: 12, weight: .semibold)
        errorTitle.stringValue = "The event could not be transcribed"
        let errorHead = row([warn, errorTitle], spacing: 6)
        note(errorText, lines: 5, width: width)
        errorText.textColor = .labelColor
        errorText.isSelectable = true
        smallButton(retryButton, "Try Again", #selector(startIfReady))
        retryButton.bezelColor = BrandPalette.accent
        let errorFoot = NSTextField(labelWithString: "Your source, agenda and naming are kept.")
        errorFoot.font = .systemFont(ofSize: 10)
        errorFoot.textColor = .tertiaryLabelColor
        let errorButtons = row([errorFoot, NSView(), retryButton])
        errorBox.setViews([errorHead, errorText, errorButtons], in: .leading)
        errorBox.orientation = .vertical
        errorBox.alignment = .leading
        errorBox.spacing = 6

        // One state at a time: a stack drops the hidden ones from the layout,
        // so the card is exactly as tall as the state it shows.
        let states = NSStackView(views: [idleRow, runningBox, resultBox, errorBox])
        states.orientation = .vertical
        states.alignment = .leading
        states.spacing = 0
        states.translatesAutoresizingMaskIntoConstraints = false
        footer.addSubview(states)
        NSLayoutConstraint.activate([
            states.topAnchor.constraint(equalTo: footer.topAnchor, constant: 12),
            states.leadingAnchor.constraint(equalTo: footer.leadingAnchor, constant: 12),
            states.trailingAnchor.constraint(equalTo: footer.trailingAnchor, constant: -12),
            states.bottomAnchor.constraint(equalTo: footer.bottomAnchor, constant: -12),
        ])
        for box in [idleRow, runningBox, resultBox, errorBox] {
            box.translatesAutoresizingMaskIntoConstraints = false
            box.widthAnchor.constraint(equalTo: states.widthAnchor).isActive = true
        }
        for view in [stageRow, runBar, elapsedRow, resultButtons, errorButtons] as [NSView] {
            view.translatesAutoresizingMaskIntoConstraints = false
            view.widthAnchor.constraint(equalTo: view === runBar || view === stageRow || view === elapsedRow
                                        ? runningBox.widthAnchor
                                        : (view === resultButtons ? resultBox.widthAnchor : errorBox.widthAnchor))
                .isActive = true
        }
    }

    // MARK: Showing

    /// Called each time the window shows this mode.
    func willAppear() {
        naming.refresh()
        job.markSeen()
        render()
        if !job.isRunning, sourceField.stringValue.isEmpty {
            window?.makeFirstResponder(sourceField)
        }
    }

    private var sourceCheck: EventSourceCheck { EventSourceCheck.check(sourceField.stringValue) }

    private var agendaPasted: String? {
        let text = agendaText.string.trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? nil : text
    }

    /// The engine on screen: the user's pick, or the backend's default once known.
    private var engine: NamingEngine {
        guard let status = naming.status else {
            // Unknown while the first read is under way; Off once it failed.
            return naming.problem != nil ? .off : (chosenNaming ?? .off)
        }
        return chosenNaming ?? status.namingEngine
    }

    /// Everything on screen from the job, the naming status and the inputs.
    /// Cheap, so it is simply run after any change.
    func render() {
        let running = job.isRunning
        let check = sourceCheck
        let status = naming.status
        let engine = self.engine

        // Inputs are locked while a run uses them.
        sourceField.isEnabled = !running
        sourceChoose.isEnabled = !running
        agendaChoose.isEnabled = !running
        agendaText.isEditable = !running
        agendaText.textColor = running ? .secondaryLabelColor : .labelColor
        agendaRemove.isEnabled = !running
        effectiveAppearance.performAsCurrentDrawingAppearance {
            agendaScroll.layer?.borderColor = NSColor.separatorColor.cgColor
            agendaScroll.layer?.backgroundColor = NSColor.textBackgroundColor.withAlphaComponent(0.25).cgColor
        }
        namingSwitch.isEnabled = !running && naming.status != nil && !naming.busy
        namingSwitch.selectedSegment = NamingEngine.allCases.firstIndex(of: engine) ?? 0

        renderSource(check, status: status)
        renderAgenda(check)
        renderNaming(engine, status: status, running: running)
        renderFooter(check: check, engine: engine, status: status)
    }

    private func renderSource(_ check: EventSourceCheck, status: NamingStatus?) {
        var problem = true
        switch check {
        case .empty:
            sourceNote.stringValue = "A recording on this Mac, or a YouTube link. From YouTube "
                + "only the audio is downloaded, never the video."
            problem = false
        case .file(let path):
            let size = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? NSNumber)?
                .int64Value ?? 0
            let sizeText = ByteCountFormatter.string(fromByteCount: size, countStyle: .file)
            sourceNote.stringValue = "Recording on this Mac · \((path as NSString).lastPathComponent) · \(sizeText)"
            problem = false
        case .youtube:
            if status?.youtube?.available == false {
                sourceNote.stringValue = "YouTube downloads are not available on this Mac: "
                    + "the downloader is missing. Save the recording and choose the file instead."
            } else {
                sourceNote.stringValue = "YouTube · only the audio is downloaded, not the video."
                problem = false
            }
        case .missingFile:
            sourceNote.stringValue = "There is no file at that path."
        case .folder:
            sourceNote.stringValue = "That is a folder. Choose one recording of the event."
        case .notMedia:
            sourceNote.stringValue = "That file is not audio or video."
        case .notYouTube:
            sourceNote.stringValue = "Only YouTube links can be downloaded. For another site, "
                + "save the recording and choose the file."
        case .youTubeWithoutVideo:
            sourceNote.stringValue = "That YouTube link does not point to one video. "
                + "Copy the link of the video itself."
        case .unrecognised:
            sourceNote.stringValue = "Paste a link starting with https://, or choose a file."
        }
        sourceNote.textColor = problem ? .systemRed : .secondaryLabelColor
    }

    private func renderAgenda(_ check: EventSourceCheck) {
        let hasFile = agendaFile != nil
        agendaScroll.isHidden = hasFile
        agendaFileRow.isHidden = !hasFile
        agendaChoose.title = hasFile ? "Change File…" : "Choose File…"
        if let agendaFile { agendaFileName.stringValue = (agendaFile as NSString).lastPathComponent }
        if hasFile || agendaPasted != nil {
            agendaNote.stringValue = "Names are taken only from the agenda, and only when the "
                + "transcript backs them up. Anyone else stays Speaker N."
        } else if check.isYouTube {
            agendaNote.stringValue = "No agenda given, so the video description will be used as the agenda."
        } else {
            agendaNote.stringValue = "Without an agenda, speakers are labelled Speaker 1, Speaker 2."
        }
    }

    private func renderNaming(_ engine: NamingEngine, status: NamingStatus?, running: Bool) {
        installRow.isHidden = true
        installProgress.isHidden = true
        cloudWarning.isHidden = true
        keyRow.isHidden = true
        namingNote.textColor = .secondaryLabelColor
        if naming.busy || (!naming.checked && status == nil) { namingSpinner.startAnimation(nil) }
        else { namingSpinner.stopAnimation(nil) }

        guard let status else {
            if let problem = naming.problem {
                namingNote.stringValue = "Speaker naming could not be checked, so it is off. " + problem
                namingNote.textColor = .systemRed
            } else {
                namingNote.stringValue = "Checking speaker naming…"
            }
            return
        }

        switch engine {
        case .off:
            namingNote.stringValue = "Speakers are told apart and labelled Speaker 1, Speaker 2 and so on."
        case .local:
            if naming.installing {
                namingNote.stringValue = "Installing the local model. You can keep using SpeeGuru meanwhile."
                installProgress.isHidden = false
                installBar.fraction = naming.installFraction ?? 0
                let percent = naming.installFraction.map { String(format: "%.0f%%", $0 * 100) } ?? "Starting"
                installStatus.stringValue = percent + (naming.installMessage.map { " · " + $0 } ?? "")
            } else if status.local.installed {
                let model = status.local.model.map { " (\($0))" } ?? ""
                namingNote.stringValue = "Gemma\(model) runs on this Mac. Nothing leaves it."
            } else {
                installRow.isHidden = false
                installButton.isEnabled = !running && !naming.busy
                if let copy = status.reusableCopy {
                    namingNote.stringValue = "LM Studio already has the model at "
                        + (copy as NSString).abbreviatingWithTildeInPath
                        + ". Install reuses that copy instead of downloading it."
                    installButton.title = "Install from LM Studio"
                } else {
                    namingNote.stringValue = "The local model is not installed yet. It is \(naming.sizeNote), "
                        + "downloaded once, then runs on this Mac."
                    installButton.title = "Install · \(naming.sizeNote.replacingOccurrences(of: "about ", with: ""))"
                }
                if let failure = naming.installFailure {
                    namingNote.stringValue = "The install did not finish: \(failure)"
                    namingNote.textColor = .systemRed
                    installButton.title = "Try Install Again"
                }
            }
        case .cloud:
            cloudWarning.isHidden = false
            if status.cloud.key {
                namingNote.stringValue = "\(status.cloud.model) with the Anthropic key in your login keychain. "
                    + "Forget it in Settings & Model > Speaker Naming."
            } else {
                namingNote.stringValue = "Add your Anthropic API key. It goes to your login keychain, "
                    + "never into a file."
                keyRow.isHidden = false
                keyField.isEnabled = !running && !naming.busy
                keySave.isEnabled = !running && !naming.busy
                    && !keyField.stringValue.trimmingCharacters(in: .whitespaces).isEmpty
            }
        }
    }

    /// Why Start is not available yet, or nil when it is: see `EventStart`.
    private func blocker(_ check: EventSourceCheck, _ engine: NamingEngine, _ status: NamingStatus?) -> String? {
        EventStart.blocker(check, engine, status, namingBusy: naming.busy, installing: naming.installing,
                           hasAgenda: agendaFile != nil || agendaPasted != nil, stopping: job.stopping)
    }

    private func renderFooter(check: EventSourceCheck, engine: NamingEngine, status: NamingStatus?) {
        idleRow.isHidden = true
        runningBox.isHidden = true
        resultBox.isHidden = true
        errorBox.isHidden = true
        footer.tint = BrandPalette.accent
        let blocked = blocker(check, engine, status)

        switch job.phase {
        case .idle, .cancelled:
            idleRow.isHidden = false
            startButton.isEnabled = blocked == nil
            if job.phase == .cancelled && job.stopping {
                idleHint.stringValue = "Cancelled. Stopping what it started…"
            } else if job.phase == .cancelled {
                idleHint.stringValue = "Cancelled. Nothing more is being done. "
                    + (blocked ?? "Start again when you are ready.")
            } else {
                idleHint.stringValue = blocked ?? "Ready. It keeps going if you close this window."
            }
            stopTicker()
        case .running:
            runningBox.isHidden = false
            runSpinner.startAnimation(nil)
            renderProgress()
            startTicker()
        case .finished(let result):
            resultBox.isHidden = false
            resultTitle.stringValue = result.title
            resultMeta.stringValue = "\(result.durationText) · \(result.speakerSummary)"
            // Both optional: an older backend sends neither, and the card is
            // then exactly as before.
            resultNamingNote.stringValue = result.namingNote ?? ""
            resultNamingNote.isHidden = result.namingNote == nil
            resultNamingWarningText.stringValue = result.namingWarning ?? ""
            resultNamingWarning.isHidden = result.namingWarning == nil
            let names = result.namedSpeakers.map(\.display)
            resultNames.isHidden = names.isEmpty
            resultNames.stringValue = names.joined(separator: ", ")
            resultNote.stringValue = [result.agendaNote, transcriptMissing(result) ? "The transcript file has moved" : nil]
                .compactMap { $0 }.joined(separator: " · ")
            resultNote.isHidden = resultNote.stringValue.isEmpty
            openButton.isEnabled = !transcriptMissing(result)
            revealButton.isEnabled = !transcriptMissing(result)
            stopTicker()
        case .failed(let message):
            errorBox.isHidden = false
            footer.tint = .systemRed
            errorText.stringValue = message
            retryButton.isEnabled = blocked == nil
            retryButton.toolTip = blocked
            stopTicker()
        }
        runSpinner.isHidden = !job.isRunning
        if !job.isRunning { runSpinner.stopAnimation(nil) }
    }

    private func renderProgress() {
        let steps = job.request?.steps ?? []
        let progress = job.progress
        if let progress, let stage = progress.knownStage {
            let number = steps.firstIndex(of: stage).map { "Step \($0 + 1) of \(steps.count) · " } ?? ""
            stageLabel.stringValue = number + stage.title
        } else if let progress {
            stageLabel.stringValue = progress.stage.capitalized
        } else {
            stageLabel.stringValue = "Starting"
        }
        let fraction = progress?.clampedFraction
        percentLabel.stringValue = fraction.map { String(format: "%.0f%%", $0 * 100) } ?? ""
        runBar.fraction = fraction ?? 0
        let message = progress?.message ?? ""
        runMessage.stringValue = message.isEmpty
            ? (job.request?.isYouTube == true ? "Getting the audio from YouTube" : "Opening the recording")
            : message
        let elapsed = job.started.map { Date().timeIntervalSince($0) } ?? 0
        elapsedLabel.stringValue = "\(EventResult.clock(elapsed)) so far · keeps going if you close this window"
    }

    private func startTicker() {
        guard ticker == nil else { return }
        let timer = Timer(timeInterval: 1, repeats: true) { [weak self] _ in
            guard let self, self.job.isRunning, self.window?.isVisible == true else { return }
            self.renderProgress()
        }
        ticker = timer
        RunLoop.main.add(timer, forMode: .common)
    }

    private func stopTicker() {
        ticker?.invalidate()
        ticker = nil
    }

    private func transcriptMissing(_ result: EventResult) -> Bool {
        !FileManager.default.fileExists(atPath: result.transcript)
    }

    // MARK: Actions

    @objc private func modeChanged() {
        if modeSwitch.selectedSegment == 0 {
            modeSwitch.selectedSegment = 1
            onFiles?()
        }
    }

    @objc private func voiceNotes() { onVoiceNotes?() }

    @objc private func namingChanged() {
        let index = namingSwitch.selectedSegment
        guard index >= 0, index < NamingEngine.allCases.count else { return }
        chosenNaming = NamingEngine.allCases[index]
        render()
        if chosenNaming == .cloud, !keyRow.isHidden { window?.makeFirstResponder(keyField) }
    }

    @objc func startIfReady() {
        guard !job.isRunning, blocker(sourceCheck, engine, naming.status) == nil,
              let source = sourceCheck.argument else {
            NSSound.beep()
            return
        }
        let request = EventRequest(source: source, isYouTube: sourceCheck.isYouTube,
                                   agendaFile: agendaFile, agendaText: agendaPasted,
                                   naming: engine)
        window?.makeFirstResponder(nil)
        job.start(request)
    }

    @objc private func cancelRun() { job.cancel() }

    /// A field's action also fires when editing ends: on a click elsewhere,
    /// or as the window closes. Only Return may start a run or save a key;
    /// leaving the field must never do either.
    private var returnPressed: Bool {
        guard let event = NSApp.currentEvent, event.type == .keyDown else { return false }
        return event.keyCode == 36 || event.keyCode == 76
    }

    @objc private func sourceReturn() {
        if returnPressed { startIfReady() }
    }

    @objc private func keyReturn() {
        if returnPressed { saveKey() }
    }

    @objc private func newEvent() {
        job.reset()
        sourceField.stringValue = ""
        agendaText.string = ""
        agendaFile = nil
        render()
        window?.makeFirstResponder(sourceField)
    }

    @objc private func openTranscript() {
        guard case .finished(let result) = job.phase else { return }
        NSWorkspace.shared.open(URL(fileURLWithPath: result.transcript))
    }

    @objc private func revealTranscript() {
        guard case .finished(let result) = job.phase else { return }
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: result.transcript)])
    }

    @objc private func chooseSource() {
        let open = NSOpenPanel()
        open.allowsMultipleSelection = false
        open.canChooseDirectories = false
        open.allowedContentTypes = [.audio, .audiovisualContent]
        open.prompt = "Choose"
        open.message = "Choose the recording of the event: audio or video."
        present(open) { [weak self] url in
            self?.sourceField.stringValue = (url.path as NSString).abbreviatingWithTildeInPath
            self?.render()
        }
    }

    @objc private func chooseAgenda() {
        let open = NSOpenPanel()
        open.allowsMultipleSelection = false
        open.canChooseDirectories = false
        open.allowedContentTypes = [.plainText] + [UTType(filenameExtension: "md")].compactMap { $0 }
        open.prompt = "Choose"
        open.message = "Choose the agenda: a .txt or .md file with sessions and speakers."
        present(open) { [weak self] url in
            self?.agendaFile = url.path
            self?.render()
        }
    }

    @objc private func removeAgendaFile() {
        agendaFile = nil
        render()
    }

    private func present(_ open: NSOpenPanel, then: @escaping (URL) -> Void) {
        NSApp.activate(ignoringOtherApps: true)
        let finish: (NSApplication.ModalResponse) -> Void = { response in
            guard response == .OK, let url = open.url else { return }
            then(url)
        }
        if let window, window.isVisible { open.beginSheetModal(for: window, completionHandler: finish) }
        else { finish(open.runModal()) }
    }

    /// The first recording dropped becomes the source; a folder is not one.
    private func dropped(_ paths: [String]) {
        guard !job.isRunning else { return }
        let first = paths.first { EventSourceCheck.check($0).isValid } ?? paths.first
        guard let first else { return }
        sourceField.stringValue = (first as NSString).abbreviatingWithTildeInPath
        render()
    }

    @objc private func installLocal() {
        naming.install(thenUse: nil)
    }

    @objc private func saveKey() {
        let key = keyField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !naming.busy else { return }
        keyField.stringValue = ""
        naming.saveKey(key) { [weak self] failure in
            guard let self, let failure else { return }
            self.namingNote.stringValue = "The key was not saved: " + failure
            self.namingNote.textColor = .systemRed
        }
    }

    // MARK: Delegates

    func controlTextDidChange(_ notification: Notification) { render() }

    func textDidChange(_ notification: Notification) { render() }

    // MARK: Test hooks

    #if SPEEGURU_TESTMODE

    /// Fill the inputs as a person would, for the test channel.
    func fillForTest(source: String?, agenda: String?, naming name: String?) {
        if let source { sourceField.stringValue = source }
        if let agenda { agendaText.string = agenda }
        if let name, let engine = NamingEngine(rawValue: name) { chosenNaming = engine }
        render()
    }

    /// Type a key, and press Save Key when asked to.
    func typeKeyForTest(_ text: String, save: Bool) {
        window?.makeFirstResponder(keyField)
        keyField.stringValue = text
        render()
        if save { saveKey() }
    }

    func startForTest() -> String {
        guard blocker(sourceCheck, engine, naming.status) == nil else {
            return "blocked:" + (blocker(sourceCheck, engine, naming.status) ?? "")
        }
        startIfReady()
        return "started"
    }

    func newEventForTest() { newEvent() }

    /// An agenda chosen as a file, as Choose File… would set it.
    func agendaFileForTest(_ path: String?) {
        agendaFile = path
        render()
    }

    /// One line a script can assert on.
    func summaryForTest() -> String {
        let phase: String
        switch job.phase {
        case .idle: phase = "idle"
        case .running: phase = "running"
        case .finished: phase = "finished"
        case .failed: phase = "failed"
        case .cancelled: phase = "cancelled"
        }
        let footerText: String
        switch job.phase {
        case .idle, .cancelled: footerText = idleHint.stringValue + " start=\(startButton.isEnabled)"
        case .running: footerText = "\(stageLabel.stringValue) \(percentLabel.stringValue) \(runMessage.stringValue)"
        case .finished:
            footerText = "\(resultTitle.stringValue) | \(resultMeta.stringValue) | \(resultNames.stringValue)"
                + (resultNamingNote.isHidden ? "" : " | note: \(resultNamingNote.stringValue)")
                + (resultNamingWarning.isHidden ? "" : " | warning: \(resultNamingWarningText.stringValue)")
        case .failed: footerText = errorText.stringValue
        }
        return "phase=\(phase);naming=\(engine.rawValue);source=\(sourceNote.stringValue);"
            + "agenda=\(agendaNote.stringValue);namingNote=\(namingNote.stringValue);footer=\(footerText)"
    }

    #endif
}
