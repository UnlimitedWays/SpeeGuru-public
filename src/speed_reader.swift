// The speed reader: selected text, one word at a time.
//
// Select text in any app and press the shortcut (Control-Option-R unless it
// was changed): the words appear one at a time on a fixed point, so the eyes
// stop travelling. Long words stay longer, sentences and paragraphs pause, and
// code blocks stop on a card. The timing rules are in
// src/speed_reader_engine.swift.
//
// What it reads, and when: the selected text of the app in front, only when
// the shortcut or a menu item asks for it. Accessibility gives the selection
// directly in most apps; where it does not (some Electron and web views), one
// Command-C is sent and the clipboard is put back as it was. The text lives in
// memory while it is being read and is never logged or saved. Claude Code's
// answers are the exception: its Stop hook saves them on purpose, in
// Application Support/SpeeGuru/Speed Reader, so the latest can be read without
// copying anything.
//
// The panel has the live transcript's look and behaviour: dark green over the
// blur, dragged anywhere (the place is remembered), minimised to a one-line
// pill that keeps reading, closed with its button or Esc. Unlike the other
// panels it takes the keyboard while it is in front, because reading is driven
// by keys (Space, arrows). It still never activates SpeeGuru, so the app
// underneath stays in front, and closing it hands the keyboard straight back.

import AppKit
import ApplicationServices

// MARK: - Settings

struct SpeedReaderSettings: Codable, Equatable {
    var wpm = 350
    var chunk = 1
    var longWords = 1
    var pauses = "normal"           // short, normal, long
    var codeBlocks = "pause"        // pause, skip, read
    var ramp = true
    var context = true
    var focus = 0                   // focus letter: -3 (earlier) ... +3 (later)
    var breakReminder = true
    var openAnswers = false

    static let key = "SpeedReader.Settings"

    var engineOptions: SpeedRead.EngineOptions {
        var o = SpeedRead.EngineOptions()
        o.wpm = Double(wpm)
        o.chunk = chunk
        o.longWords = Double(longWords)
        switch pauses {
        case "short":
            o.commaPause = 1.2
            o.sentencePause = 1.8
            o.paragraphPause = 2.2
        case "long":
            o.commaPause = 2.0
            o.sentencePause = 3.2
            o.paragraphPause = 4.0
        default:
            break
        }
        o.codeBlocks = SpeedRead.CodeBlocks(rawValue: codeBlocks) ?? .pause
        o.focus = focus
        return o
    }

    /// Stored values laid over the defaults, so settings added later keep theirs.
    static func load() -> SpeedReaderSettings {
        let defaults = SpeedReaderSettings()
        guard let stored = UserDefaults.standard.data(forKey: key),
              let storedObject = (try? JSONSerialization.jsonObject(with: stored)) as? [String: Any],
              let baseData = try? JSONEncoder().encode(defaults),
              var base = (try? JSONSerialization.jsonObject(with: baseData)) as? [String: Any]
        else { return defaults }
        for (name, value) in storedObject where base[name] != nil { base[name] = value }
        guard let merged = try? JSONSerialization.data(withJSONObject: base),
              let settings = try? JSONDecoder().decode(SpeedReaderSettings.self, from: merged)
        else { return defaults }
        return settings
    }

    func save() {
        if let data = try? JSONEncoder().encode(self) {
            UserDefaults.standard.set(data, forKey: SpeedReaderSettings.key)
        }
    }

    static func focusName(_ v: Int) -> String {
        v == 0 ? "Standard" : "\(abs(v)) " + (v > 0 ? "later" : "earlier")
    }
}

// MARK: - Player

/// Which token is showing and when the next one comes. The panel draws it.
final class SpeedReadPlayer {
    var settings: SpeedReaderSettings
    private(set) var text = ""
    var label = ""
    private(set) var result = SpeedRead.Engine.tokenize("")
    private(set) var index = 0
    private(set) var playing = false
    private(set) var finished = false
    private(set) var cardOpen = false
    private(set) var activeMs: Double = 0

    var onChange: (() -> Void)?
    var onFinish: ((_ words: Int, _ ms: Int) -> Void)?
    var onNotice: ((String) -> Void)?

    private var timer: Timer?
    private var deadline: TimeInterval = 0
    private var shown = 0
    private var playStart: TimeInterval = 0
    private var furthestWord = 0
    private var sinceBreak: Double = 0
    private var lastPauseAt: TimeInterval = 0

    init(settings: SpeedReaderSettings) { self.settings = settings }

    static func now() -> TimeInterval { ProcessInfo.processInfo.systemUptime }

    var tokens: [SpeedRead.Token] { result.tokens }
    var current: SpeedRead.Token? { index < tokens.count ? tokens[index] : nil }
    var currentWord: Int { current?.w0 ?? 0 }
    var remainingMs: Int { SpeedRead.Engine.remainingMs(tokens, index) }

    func load(_ text: String, label: String) {
        pause()
        self.text = text
        self.label = label
        finished = false
        activeMs = 0
        furthestWord = 0
        retokenize(keepWord: nil)
        cardOpen = current?.kind == .card
        onChange?()
    }

    private func retokenize(keepWord: Int?) {
        result = SpeedRead.Engine.tokenize(text, settings.engineOptions)
        if let word = keepWord, !tokens.isEmpty {
            index = SpeedRead.Engine.tokenForWord(tokens, word)
        } else {
            index = 0
        }
    }

    func play() {
        guard !tokens.isEmpty else { return }
        if cardOpen {
            cardOpen = false
            if index >= tokens.count - 1 { finish(); return }
            index += 1
        }
        if finished || index >= tokens.count {
            index = 0
            finished = false
            furthestWord = 0
        }
        let now = SpeedReadPlayer.now()
        if lastPauseAt > 0 && now - lastPauseAt > 120 { sinceBreak = 0 }
        playing = true
        shown = 0
        playStart = now
        deadline = now
        step()
    }

    func pause() {
        guard playing else { return }
        timer?.invalidate()
        timer = nil
        playing = false
        let now = SpeedReadPlayer.now()
        activeMs += (now - playStart) * 1000
        sinceBreak += (now - playStart) * 1000
        lastPauseAt = now
        onChange?()
    }

    func toggle() { playing ? pause() : play() }

    private func step() {
        guard index < tokens.count else { finish(); return }
        let t = tokens[index]
        if t.kind == .card {
            cardOpen = true
            pause()
            return
        }
        var ms = Double(t.ms)
        if settings.ramp { ms *= SpeedRead.Engine.rampFactor(shown) }
        shown += 1
        deadline += ms / 1000
        onChange?()
        let timer = Timer(timeInterval: max(0, deadline - SpeedReadPlayer.now()), repeats: false) { [weak self] _ in
            self?.tick()
        }
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }

    private func tick() {
        guard playing, index < tokens.count else { return }
        let cur = tokens[index]
        furthestWord = max(furthestWord, cur.w1)
        if index >= tokens.count - 1 { finish(); return }
        // RSVP lowers the blink rate; after ten minutes, stop at a paragraph.
        if settings.breakReminder {
            let reading = sinceBreak + (SpeedReadPlayer.now() - playStart) * 1000
            if reading > 10 * 60 * 1000 && tokens[index + 1].para != cur.para {
                index += 1
                pause()
                sinceBreak = 0
                onNotice?("Ten minutes of reading. Look away and blink for a moment.")
                return
            }
        }
        index += 1
        step()
    }

    func seek(_ target: Int) {
        guard !tokens.isEmpty else { return }
        finished = false
        index = max(0, min(target, tokens.count - 1))
        cardOpen = false
        if playing {
            timer?.invalidate()
            shown = 0
            deadline = SpeedReadPlayer.now()
            step()
        } else {
            cardOpen = tokens[index].kind == .card
            onChange?()
        }
    }

    private func finish() {
        if let last = tokens.last { furthestWord = max(furthestWord, last.w1) }
        pause()
        finished = true
        cardOpen = false
        index = max(0, tokens.count - 1)
        onChange?()
        onFinish?(furthestWord, Int(activeMs.rounded()))
    }

    /// Re-time the text after a setting changed, keeping the place.
    func respace() {
        let word = currentWord
        retokenize(keepWord: word)
        if playing {
            timer?.invalidate()
            deadline = SpeedReadPlayer.now()
            step()
        } else {
            cardOpen = current?.kind == .card
            onChange?()
        }
    }
}

// MARK: - The selection

enum SpeedReaderSelection {
    enum Outcome {
        case text(String)
        case nothing
        case secure
        case needsPermission
    }

    /// The text selected in the app in front. Accessibility first; a single
    /// Command-C where an app does not expose its selection that way.
    static func capture(_ done: @escaping (Outcome) -> Void) {
        guard AXIsProcessTrusted() else { done(.needsPermission); return }
        guard let app = NSWorkspace.shared.frontmostApplication else { done(.nothing); return }
        let pid = app.processIdentifier
        AX.requestFullAccessibility(from: pid)
        if let focused = AX.focusedElement(ofApplication: pid) {
            if AX.isSecure(focused) { done(.secure); return }
            if let text = AX.string(focused, kAXSelectedTextAttribute as String),
               !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Trace.log("speedread-selection", "via=ax chars=\(text.count)")
                done(.text(text))
                return
            }
        }
        copyThenRestore(done)
    }

    /// Sends Command-C, takes what it copied and gives the clipboard back as
    /// it was. Nothing selected means nothing is copied, and the clipboard is
    /// left alone.
    private static func copyThenRestore(_ done: @escaping (Outcome) -> Void) {
        let pasteboard = NSPasteboard.general
        var saved: [NSPasteboard.PasteboardType: Data] = [:]
        for type in pasteboard.types ?? [] {
            if let data = pasteboard.data(forType: type) { saved[type] = data }
        }
        let before = pasteboard.changeCount
        postCommandC()
        var waited: TimeInterval = 0
        func poll() {
            if pasteboard.changeCount != before {
                let text = pasteboard.string(forType: .string) ?? ""
                pasteboard.clearContents()
                for (type, data) in saved { pasteboard.setData(data, forType: type) }
                Trace.log("speedread-selection", "via=copy chars=\(text.count)")
                done(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? .nothing : .text(text))
                return
            }
            waited += 0.03
            if waited > 0.45 {
                Trace.log("speedread-selection", "via=copy nothing")
                done(.nothing)
                return
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.03, execute: poll)
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.03, execute: poll)
    }

    /// Exactly Command-C from a clean modifier state, as `postCommandV` does
    /// in focus.swift: the shortcut's Control and Option may still be held.
    private static func postCommandC() {
        let keyC: CGKeyCode = 0x08
        guard let source = CGEventSource(stateID: .privateState),
              let down = CGEvent(keyboardEventSource: source, virtualKey: keyC, keyDown: true),
              let up = CGEvent(keyboardEventSource: source, virtualKey: keyC, keyDown: false)
        else { return }
        down.flags = .maskCommand
        up.flags = .maskCommand
        down.post(tap: .cgAnnotatedSessionEventTap)
        up.post(tap: .cgAnnotatedSessionEventTap)
    }
}

// MARK: - Claude Code answers

/// Claude Code's Stop hook runs `SpeeGuru --speedread-hook`, which saves the
/// answer's text here. The menu and the shortcut read the newest.
enum SpeedReaderInbox {
    static let notification = Notification.Name("local.speeguru.speedreader.answer")
    static let keep = 30
    static let hookFlag = "--speedread-hook"

    struct Answer {
        let url: URL
        let date: Date
        let project: String
        var text: String { (try? String(contentsOf: url, encoding: .utf8)) ?? "" }
    }

    static var directory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("SpeeGuru/Speed Reader", isDirectory: true)
    }

    private static let stampFormat: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss-SSS"
        return f
    }()

    /// Runs instead of the app for `--speedread-hook`; nil for a normal launch.
    /// Always exits 0, so Claude Code is never blocked or interrupted.
    static func commandLine(_ args: [String]) -> Int32? {
        guard args.count > 1, args[1] == hookFlag else { return nil }
        let input = FileHandle.standardInput.readDataToEndOfFile()
        if let object = (try? JSONSerialization.jsonObject(with: input)) as? [String: Any],
           (object["hook_event_name"] as? String ?? "Stop") == "Stop",
           let text = object["last_assistant_message"] as? String {
            let cwd = object["cwd"] as? String ?? ""
            save(text: text, project: cwd.isEmpty ? "Claude Code" : URL(fileURLWithPath: cwd).lastPathComponent)
        }
        return 0
    }

    @discardableResult
    static func save(text: String, project: String) -> URL? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_."))
        var name = String(project.unicodeScalars.map { allowed.contains($0) ? Character($0) : "-" })
        name = String(name.trimmingCharacters(in: CharacterSet(charactersIn: "-.")).prefix(40))
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let url = directory.appendingPathComponent(
                stampFormat.string(from: Date()) + "--" + (name.isEmpty ? "answer" : name) + ".md")
            try trimmed.write(to: url, atomically: true, encoding: .utf8)
            for old in all().dropFirst(keep) { try? FileManager.default.removeItem(at: old.url) }
            DistributedNotificationCenter.default().postNotificationName(
                notification, object: nil, userInfo: nil, deliverImmediately: true)
            return url
        } catch {
            return nil
        }
    }

    /// Newest first.
    static func all() -> [Answer] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names.filter { $0.hasSuffix(".md") }.sorted(by: >).compactMap { name in
            let parts = String(name.dropLast(3)).components(separatedBy: "--")
            guard let date = stampFormat.date(from: parts[0]) else { return nil }
            return Answer(url: directory.appendingPathComponent(name), date: date,
                          project: parts.count > 1 ? parts[1...].joined(separator: "--") : "answer")
        }
    }

    static var hookCommand: String {
        let exe = Bundle.main.executablePath ?? "/Applications/SpeeGuru.app/Contents/MacOS/SpeeGuru"
        return "'" + exe.replacingOccurrences(of: "'", with: "'\\''") + "' " + hookFlag
    }

    static var claudeSettings: URL {
        URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(".claude/settings.json")
    }

    static func hookInstalled() -> Bool {
        guard let text = try? String(contentsOf: claudeSettings, encoding: .utf8) else { return false }
        return text.contains(hookFlag)
    }

    /// Adds one Stop hook to ~/.claude/settings.json and keeps everything else.
    /// The previous file is kept next to it as settings.json.speeguru-backup.
    static func installHook() -> (ok: Bool, message: String) {
        if hookInstalled() {
            return (true, "Claude Code already sends its answers to SpeeGuru.")
        }
        let url = claudeSettings
        var root: [String: Any] = [:]
        if let data = try? Data(contentsOf: url), !data.isEmpty {
            guard let parsed = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
                return (false, "~/.claude/settings.json is not plain JSON, so SpeeGuru left it alone. "
                    + "Add a Stop hook that runs: " + hookCommand)
            }
            root = parsed
            let backup = url.appendingPathExtension("speeguru-backup")
            try? FileManager.default.removeItem(at: backup)
            try? FileManager.default.copyItem(at: url, to: backup)
        }
        var hooks = root["hooks"] as? [String: Any] ?? [:]
        var stop = hooks["Stop"] as? [Any] ?? []
        // fastR, the separate reader this one replaces, had a hook of its own.
        var replaced = false
        stop = stop.compactMap { (group: Any) -> Any? in
            guard var matcher = group as? [String: Any],
                  let list = matcher["hooks"] as? [[String: Any]] else { return group }
            let kept = list.filter {
                !(($0["command"] as? String) ?? "").contains("/fastR.app/Contents/MacOS/fastR' --hook")
            }
            guard kept.count < list.count else { return group }
            replaced = true
            if kept.isEmpty { return nil }
            matcher["hooks"] = kept
            return matcher
        }
        let entry: [String: Any] = ["type": "command", "command": hookCommand, "timeout": 10]
        stop.append(["hooks": [entry]])
        hooks["Stop"] = stop
        root["hooks"] = hooks
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                    withIntermediateDirectories: true)
            let data = try JSONSerialization.data(withJSONObject: root,
                                                  options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            try data.write(to: url, options: .atomic)
            return (true, (replaced ? "Done, and fastR's hook was removed. " : "Done. ")
                + "Restart open Claude Code sessions; after that each answer can be read "
                + "with the Speed-Read Claude Code Answer shortcut.")
        } catch {
            return (false, "Could not write ~/.claude/settings.json: \(error.localizedDescription)")
        }
    }
}

// MARK: - Panel parts

/// Takes the keyboard while in front, without activating SpeeGuru.
private final class SpeedReaderWindow: NSPanel {
    var onKey: ((NSEvent) -> Bool)?
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }

    /// Every key reaches the reader first, so Space plays even when a button
    /// last had focus.
    override func sendEvent(_ event: NSEvent) {
        if event.type == .keyDown, let onKey, onKey(event) { return }
        super.sendEvent(event)
    }
}

private final class ReaderButton: NSButton {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

/// Under the controls, so a drag anywhere moves the panel.
private final class ReaderDragSurface: NSView {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func mouseDown(with event: NSEvent) { window?.performDrag(with: event) }
}

/// The whole text, for looking back; a click jumps there.
private final class JumpTextView: NSTextView {
    var onClick: ((Int) -> Void)?
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func mouseDown(with event: NSEvent) {
        onClick?(characterIndexForInsertion(at: convert(event.locationInWindow, from: nil)))
    }
}

/// The word on its fixed point, 40% across. Full: guides with a tick at the
/// point, the sentence while paused and a progress line. Compact, in the pill:
/// the word alone.
private final class SpeedReadView: NSView {
    static let anchor: CGFloat = 0.4

    var player: SpeedReadPlayer?
    var compact = false
    var showContext = true
    /// Shown instead of the word, in the pill.
    var message: String?
    var onToggle: (() -> Void)?
    var onSeekWord: ((Int) -> Void)?
    var onMoved: (() -> Void)?
    private var contextHits: [(NSRect, Int)] = []

    override var isFlipped: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    /// A click plays or pauses; a drag moves the panel.
    override func mouseDown(with event: NSEvent) {
        guard let window else { return }
        let start = NSEvent.mouseLocation
        let origin = window.frame.origin
        var dragged = false
        while let e = window.nextEvent(matching: [.leftMouseDragged, .leftMouseUp]) {
            if e.type == .leftMouseUp { break }
            let now = NSEvent.mouseLocation
            let dx = now.x - start.x, dy = now.y - start.y
            if !dragged && hypot(dx, dy) < 4 { continue }
            dragged = true
            window.setFrameOrigin(NSPoint(x: origin.x + dx, y: origin.y + dy))
        }
        if dragged { onMoved?(); return }
        let p = convert(event.locationInWindow, from: nil)
        if let hit = contextHits.first(where: { $0.0.contains(p) }) {
            onSeekWord?(hit.1)
            return
        }
        onToggle?()
    }

    private func width(_ s: String, _ font: NSFont) -> CGFloat {
        (s as NSString).size(withAttributes: [.font: font]).width
    }

    @discardableResult
    private func put(_ s: String, at p: NSPoint, font: NSFont, color: NSColor, kern: CGFloat = 0) -> CGFloat {
        let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: color, .kern: kern]
        (s as NSString).draw(at: p, withAttributes: attrs)
        return (s as NSString).size(withAttributes: attrs).width
    }

    private func fill(_ rect: NSRect, _ color: NSColor) {
        color.setFill()
        NSBezierPath(rect: rect).fill()
    }

    static func font(for kind: SpeedRead.TokenKind, size: CGFloat) -> NSFont {
        switch kind {
        case .code, .url: return .monospacedSystemFont(ofSize: size, weight: .regular)
        case .heading: return .systemFont(ofSize: size, weight: .bold)
        default: return .systemFont(ofSize: size, weight: .semibold)
        }
    }

    override func draw(_ dirtyRect: NSRect) {
        contextHits = []
        guard let player else { return }
        let w = bounds.width
        let anchorX = (w * Self.anchor).rounded()
        let size: CGFloat = compact ? 17 : 38
        let centerY: CGFloat = compact ? bounds.midY : 50

        if !compact {
            let n = player.tokens.count
            let frac = n > 1 ? CGFloat(player.index) / CGFloat(n - 1) : (n == 1 ? 1 : 0)
            fill(NSRect(x: 16, y: bounds.height - 3, width: w - 32, height: 2), HUDPalette.border)
            fill(NSRect(x: 16, y: bounds.height - 3, width: (w - 32) * frac, height: 2), HUDPalette.partial)
        }

        if let message {
            let f = NSFont.systemFont(ofSize: compact ? 12 : 14, weight: .medium)
            let mw = min(width(message, f), w - 16)
            NSGraphicsContext.saveGraphicsState()
            NSBezierPath(rect: bounds.insetBy(dx: 8, dy: 0)).addClip()
            put(message, at: NSPoint(x: max(8, (w - mw) / 2), y: centerY - (compact ? 8 : 10)),
                font: f, color: HUDPalette.secondary)
            NSGraphicsContext.restoreGraphicsState()
            return
        }

        if player.cardOpen, let card = player.current?.card {
            if compact {
                put("\(player.current?.text ?? "code") · Space continues",
                    at: NSPoint(x: 8, y: centerY - 8), font: .systemFont(ofSize: 12, weight: .medium),
                    color: HUDPalette.secondary)
            } else {
                drawCard(card, label: player.current?.text ?? "")
            }
            return
        }

        guard let t = player.current else {
            let hint = "Select text, then press the speed-read shortcut"
            let f = NSFont.systemFont(ofSize: compact ? 12 : 14)
            put(hint, at: NSPoint(x: max(8, (w - width(hint, f)) / 2), y: centerY - (compact ? 8 : 9)),
                font: f, color: HUDPalette.secondary)
            return
        }
        if !compact {
            // Guides above and below the word, with a tick at the fixed point.
            let top = centerY - size * 0.95, bottom = centerY + size * 0.95
            fill(NSRect(x: 16, y: top, width: w - 32, height: 1), HUDPalette.border)
            fill(NSRect(x: 16, y: bottom, width: w - 32, height: 1), HUDPalette.border)
            fill(NSRect(x: anchorX, y: top, width: 1, height: 7), HUDPalette.secondary.withAlphaComponent(0.5))
            fill(NSRect(x: anchorX, y: bottom - 6, width: 1, height: 7), HUDPalette.secondary.withAlphaComponent(0.5))
        }
        drawWord(t, size: size, centerY: centerY, anchorX: anchorX)
        if !compact, let badge = t.badge ?? (t.kind == .heading ? "§" : nil) {
            put(badge, at: NSPoint(x: 18, y: centerY - size * 0.95 - 16),
                font: .monospacedSystemFont(ofSize: 11, weight: .semibold), color: HUDPalette.partial)
        }
        if !compact && !player.playing && showContext {
            drawContext(y: centerY + size * 0.95 + 9)
        }
    }

    private func drawWord(_ t: SpeedRead.Token, size: CGFloat, centerY: CGFloat, anchorX: CGFloat) {
        let scalars = Array(t.text.unicodeScalars)
        guard !scalars.isEmpty else { return }
        let pivot = max(0, min(t.pivot, scalars.count - 1))
        let before = SpeedRead.Engine.string(scalars[..<pivot])
        let focus = SpeedRead.Engine.string(scalars[pivot...pivot])
        let after = SpeedRead.Engine.string(scalars[(pivot + 1)...])
        var font = Self.font(for: t.kind, size: size)
        var wb = width(before, font), wf = width(focus, font), wa = width(after, font)
        let fit = min(1, (anchorX - 10) / max(1, wb + wf / 2), (bounds.width - anchorX - 10) / max(1, wa + wf / 2))
        if fit < 1 {
            font = Self.font(for: t.kind, size: (size * fit).rounded(.down))
            wb = width(before, font)
            wf = width(focus, font)
            wa = width(after, font)
        }
        let lineHeight = (focus as NSString).size(withAttributes: [.font: font]).height
        let y = centerY - lineHeight / 2
        var x = anchorX - wb - wf / 2
        x += put(before, at: NSPoint(x: x, y: y), font: font, color: HUDPalette.text)
        x += put(focus, at: NSPoint(x: x, y: y), font: font, color: HUDPalette.brass)
        put(after, at: NSPoint(x: x, y: y), font: font, color: HUDPalette.text)
    }

    private func drawContext(y: CGFloat) {
        guard let player, !player.tokens.isEmpty else { return }
        let ctx = SpeedRead.Engine.sentenceWords(player.result, player.index)
        guard !ctx.words.isEmpty else { return }
        let font = NSFont.systemFont(ofSize: 12)
        let space = width(" ", font)
        var x: CGFloat = 16
        let maxX = bounds.width - 16
        let first = max(0, ctx.from - 6)
        if first > 0 { x += put("… ", at: NSPoint(x: x, y: y), font: font, color: HUDPalette.partial) }
        for k in first..<ctx.words.count {
            let word = ctx.words[k]
            let ww = width(word, font)
            if x + ww > maxX {
                put("…", at: NSPoint(x: x, y: y), font: font, color: HUDPalette.partial)
                break
            }
            let now = k >= ctx.from && k < ctx.to
            let rect = NSRect(x: x - 2, y: y - 1, width: ww + 4, height: 17)
            if now {
                HUDPalette.brass.withAlphaComponent(0.2).setFill()
                NSBezierPath(roundedRect: rect, xRadius: 3, yRadius: 3).fill()
            }
            put(word, at: NSPoint(x: x, y: y), font: font, color: now ? HUDPalette.text : HUDPalette.partial)
            contextHits.append((rect, ctx.first + k))
            x += ww + space
        }
    }

    private func drawCard(_ card: SpeedRead.Card, label: String) {
        let rect = NSRect(x: 12, y: 2, width: bounds.width - 24, height: bounds.height - 12)
        let shape = NSBezierPath(roundedRect: rect, xRadius: 10, yRadius: 10)
        NSColor.white.withAlphaComponent(0.05).setFill()
        shape.fill()
        HUDPalette.border.setStroke()
        shape.stroke()
        put(label.uppercased(), at: NSPoint(x: rect.minX + 12, y: rect.minY + 9),
            font: .systemFont(ofSize: 10, weight: .semibold), color: HUDPalette.brass, kern: 0.6)
        let hint = "Space continues · ⌘C copies"
        let hintFont = NSFont.systemFont(ofSize: 11)
        put(hint, at: NSPoint(x: rect.maxX - 12 - width(hint, hintFont), y: rect.minY + 8),
            font: hintFont, color: HUDPalette.secondary)
        let mono = NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
        let lineH: CGFloat = 16
        let room = max(1, Int((rect.height - 36) / lineH))
        let shownLines = card.lines.count > room ? room - 1 : card.lines.count
        var y = rect.minY + 28
        NSGraphicsContext.saveGraphicsState()
        NSBezierPath(rect: rect.insetBy(dx: 12, dy: 2)).addClip()
        for line in card.lines.prefix(max(0, shownLines)) {
            put(line, at: NSPoint(x: rect.minX + 12, y: y), font: mono, color: HUDPalette.text)
            y += lineH
        }
        if card.lines.count > shownLines {
            put("… \(card.lines.count - shownLines) more lines", at: NSPoint(x: rect.minX + 12, y: y),
                font: mono, color: HUDPalette.partial)
        }
        NSGraphicsContext.restoreGraphicsState()
    }
}

// MARK: - The panel

final class SpeedReaderPanel: NSObject {
    private let width: CGFloat = 540
    private let miniWidth: CGFloat = 380
    private let miniHeight: CGFloat = 38
    private let readingHeight: CGFloat = 128
    private static let collapsedKey = "SpeedReader.Collapsed"
    private static let originKey = "SpeedReader.TopLeft"

    let player: SpeedReadPlayer
    /// A setting changed from the panel (speed, words per flash, focus letter).
    var onSettingsChanged: (() -> Void)?
    /// ⌘V in the reader.
    var onPaste: (() -> Void)?

    private let window: SpeedReaderWindow
    private let background = NSVisualEffectView()
    private let tint = NSView()
    private let surface = ReaderDragSurface()
    private let fullGroup = NSView()
    private let miniGroup = NSView()
    private let titleLabel = NSTextField(labelWithString: "Speed reader")
    private let sourceChip = NSTextField(labelWithString: "")
    private var chipWidth: NSLayoutConstraint?
    private let timeLabel = NSTextField(labelWithString: "")
    private let reading = SpeedReadView()
    private let miniReading = SpeedReadView()
    private let hintLabel = NSTextField(labelWithString: "")
    private let wpmLabel = NSTextField(labelWithString: "")
    private let prevButton = ReaderButton()
    private let playButton = ReaderButton()
    private let nextButton = ReaderButton()
    private let slowerButton = ReaderButton()
    private let fasterButton = ReaderButton()
    private let chunkButton = ReaderButton()
    private let miniPlayButton = ReaderButton()
    private let sizeButton = ReaderButton()
    private let closeButton = ReaderButton()
    private var textOverlay: NSScrollView?
    private var textRanges: [(NSRange, Int)] = []
    private var fullHeight: CGFloat = 210
    private var movingProgrammatically = false
    private var showing = 0
    private var hintToken = 0
    private var baseHint = ""

    private var collapsed: Bool {
        get { UserDefaults.standard.bool(forKey: Self.collapsedKey) }
        set { UserDefaults.standard.set(newValue, forKey: Self.collapsedKey) }
    }

    private var reduceMotion: Bool { NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }

    var isVisible: Bool { window.isVisible }
    var isKey: Bool { window.isKeyWindow }

    init(player: SpeedReadPlayer) {
        self.player = player
        window = SpeedReaderWindow(contentRect: NSRect(x: 0, y: 0, width: 540, height: 210),
                                   styleMask: [.borderless, .nonactivatingPanel],
                                   backing: .buffered, defer: false)
        super.init()
        window.level = .floating
        window.isFloatingPanel = true
        window.hidesOnDeactivate = false
        window.becomesKeyOnlyIfNeeded = false
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = true
        window.isReleasedWhenClosed = false
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        window.setAccessibilityRole(.window)
        window.setAccessibilityRoleDescription("Speed reader")
        // Always dark green, like the live transcript, so controls draw for dark.
        window.appearance = NSAppearance(named: .darkAqua)
        window.onKey = { [weak self] event in self?.handleKey(event) ?? false }
        for view in [reading, miniReading] {
            view.player = player
            view.onToggle = { [weak self] in self?.togglePlay() }
            view.onSeekWord = { [weak self] word in
                guard let self else { return }
                self.player.seek(SpeedRead.Engine.tokenForWord(self.player.tokens, word))
            }
            view.onMoved = { [weak self] in self?.rememberPosition() }
        }
        miniReading.compact = true
        build()
        applyLayout(animated: false)
        NotificationCenter.default.addObserver(self, selector: #selector(panelMoved),
                                               name: NSWindow.didMoveNotification, object: window)
    }

    @objc private func panelMoved() {
        guard !movingProgrammatically, window.isVisible else { return }
        rememberPosition()
    }

    // MARK: Showing

    /// In front, with the keyboard. The app underneath stays the active app.
    func present() {
        showing += 1
        if !window.isVisible { reposition() }
        refresh()
        if !window.isVisible && !reduceMotion {
            window.alphaValue = 0
            window.makeKeyAndOrderFront(nil)
            NSAnimationContext.runAnimationGroup { context in
                context.duration = 0.18
                window.animator().alphaValue = 1
            }
        } else {
            window.alphaValue = 1
            window.makeKeyAndOrderFront(nil)
        }
        window.makeFirstResponder(nil)
    }

    /// Out of the way, without reading on. Used while the selection is read,
    /// so a Command-C reaches the app it is meant for.
    func stepAside() {
        window.orderOut(nil)
    }

    func hide() {
        player.pause()
        hideText()
        guard window.isVisible else { return }
        let token = showing
        guard !reduceMotion else { window.orderOut(nil); return }
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.12
            window.animator().alphaValue = 0
        } completionHandler: { [weak self] in
            guard let self, self.showing == token else { return }
            self.window.orderOut(nil)
            self.window.alphaValue = 1
        }
    }

    // MARK: State

    /// Labels and buttons from the player and settings, then a redraw.
    func refresh() {
        let s = player.settings
        sourceChip.stringValue = player.label.uppercased()
        chipWidth?.constant = min(180, sourceChip.intrinsicContentSize.width + 14)
        sourceChip.isHidden = player.label.isEmpty
        wpmLabel.stringValue = "\(s.wpm) wpm"
        chunkButton.attributedTitle = NSAttributedString(
            string: s.chunk == 1 ? "1 word" : "\(s.chunk) words",
            attributes: [.foregroundColor: HUDPalette.secondary,
                         .font: NSFont.systemFont(ofSize: 11, weight: .medium)])
        let symbol = player.playing ? "pause.fill" : "play.fill"
        for button in [playButton, miniPlayButton] {
            button.image = NSImage(systemSymbolName: symbol, accessibilityDescription: player.playing ? "Pause" : "Play")
            button.toolTip = player.playing ? "Pause (Space)" : "Play (Space)"
        }
        if player.tokens.isEmpty {
            timeLabel.stringValue = ""
        } else if player.finished {
            timeLabel.stringValue = "done"
        } else {
            timeLabel.stringValue = clock(player.remainingMs) + " left"
        }
        reading.showContext = s.context
        reading.needsDisplay = true
        miniReading.needsDisplay = true
    }

    /// A short message in the footer, or in the pill instead of the word.
    func showHint(_ text: String, seconds: TimeInterval = 3) {
        hintToken += 1
        let token = hintToken
        hintLabel.stringValue = text
        miniReading.message = text
        miniReading.needsDisplay = true
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { [weak self] in
            guard let self, self.hintToken == token else { return }
            self.hintLabel.stringValue = self.baseHint
            self.miniReading.message = nil
            self.miniReading.needsDisplay = true
        }
    }

    func setBaseHint(_ text: String) {
        baseHint = text
        hintLabel.stringValue = text
    }

    private func clock(_ ms: Int) -> String {
        let s = max(0, Int((Double(ms) / 1000).rounded()))
        return "\(s / 60):" + String(format: "%02d", s % 60)
    }

    // MARK: Actions

    @objc private func togglePlay() {
        hideText()
        player.toggle()
    }

    @objc private func previous() { player.seek(SpeedRead.Engine.previousSentence(player.tokens, player.index)) }
    @objc private func next() { player.seek(SpeedRead.Engine.nextSentence(player.tokens, player.index)) }
    @objc private func slower() { changeWpm(-25) }
    @objc private func faster() { changeWpm(25) }
    @objc private func cycleChunk() { setChunk(player.settings.chunk % 3 + 1) }

    @objc private func toggleSize() {
        hideText()
        collapsed.toggle()
        applyLayout(animated: true)
        refresh()
    }

    @objc private func close() {
        hide()
    }

    private func changeWpm(_ delta: Int) {
        let next = max(100, min(1200, player.settings.wpm + delta))
        guard next != player.settings.wpm else { return }
        player.settings.wpm = next
        player.respace()
        onSettingsChanged?()
        showHint("\(next) wpm", seconds: 1.2)
    }

    private func setChunk(_ n: Int) {
        guard (1...3).contains(n), n != player.settings.chunk else { return }
        player.settings.chunk = n
        player.respace()
        onSettingsChanged?()
        showHint(n == 1 ? "One word at a time" : "\(n) words at a time", seconds: 1.4)
    }

    private func changeFocus(_ delta: Int) {
        let next = max(-3, min(3, player.settings.focus + delta))
        guard next != player.settings.focus else {
            showHint(delta > 0 ? "The focus letter is as late as it goes" : "The focus letter is as early as it goes")
            return
        }
        player.settings.focus = next
        player.respace()
        onSettingsChanged?()
        showHint("Focus letter: " + SpeedReaderSettings.focusName(next).lowercased(), seconds: 1.6)
    }

    private func copyCurrent() {
        let text: String
        if player.cardOpen, let card = player.current?.card {
            text = card.lines.joined(separator: "\n")
        } else {
            text = SpeedRead.Engine.sentenceWords(player.result, player.index).words.joined(separator: " ")
        }
        guard !text.isEmpty else { return }
        copyTranscriptPrivately(text)
        showHint(player.cardOpen ? "Code copied" : "Sentence copied", seconds: 1.5)
    }

    /// Keys while the reader is in front. Unknown keys go on to the window.
    /// Not private, so a check can press them.
    func handleKey(_ event: NSEvent) -> Bool {
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        let key = (event.charactersIgnoringModifiers ?? "").lowercased()
        if flags.contains(.command) {
            switch key {
            case "c": copyCurrent(); return true
            case "v": onPaste?(); return true
            case "w": close(); return true
            default: return false
            }
        }
        if textOverlay != nil && event.keyCode != 53 && key != "t" { return false }
        switch event.keyCode {
        case 49: togglePlay()                                               // Space
        case 36, 76: if player.cardOpen { player.play() }                   // Return
        case 123: flags.contains(.option) ? player.seek(player.index - 1) : previous()
        case 124: flags.contains(.option) ? player.seek(player.index + 1) : next()
        case 126: changeWpm(flags.contains(.shift) ? 100 : 25)              // Up
        case 125: changeWpm(flags.contains(.shift) ? -100 : -25)            // Down
        case 53: if textOverlay != nil { hideText() } else { close() }     // Esc
        default:
            switch key {
            case "r": player.seek(0)
            case "t": textOverlay == nil ? showText() : hideText()
            case "m": toggleSize()
            case "c":
                player.settings.context.toggle()
                onSettingsChanged?()
                refresh()
                showHint(player.settings.context ? "The sentence shows while paused" : "Sentence hidden while paused")
            case "1": setChunk(1)
            case "2": setChunk(2)
            case "3": setChunk(3)
            case "[": changeFocus(-1)
            case "]": changeFocus(1)
            case "?", "/":
                showHint("Space play · ← → sentence · ↑ ↓ speed · [ ] focus · T text · M minimise · Esc close", seconds: 6)
            default: return false
            }
        }
        return true
    }

    // MARK: Whole text

    private func showText() {
        guard textOverlay == nil, !player.tokens.isEmpty else { return }
        if collapsed { toggleSize() }
        player.pause()
        let frame = reading.frame
        let scroll = NSScrollView(frame: frame.insetBy(dx: 10, dy: 0))
        scroll.hasVerticalScroller = true
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.scrollerStyle = .overlay
        let tv = JumpTextView(frame: NSRect(origin: .zero, size: scroll.contentSize))
        tv.isEditable = false
        tv.isSelectable = false
        tv.drawsBackground = false
        tv.textContainerInset = NSSize(width: 6, height: 6)
        tv.autoresizingMask = [.width]
        tv.isVerticallyResizable = true
        tv.textContainer?.widthTracksTextView = true

        let body = NSMutableAttributedString()
        let normal: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 13),
                                                     .foregroundColor: HUDPalette.secondary]
        textRanges = []
        var lastPara = -1
        var added = Set<Int>()
        var currentRange: NSRange?
        let cur = player.current
        for t in player.tokens {
            if t.kind == .card {
                body.append(NSAttributedString(
                    string: (body.length > 0 ? "\n\n" : "") + "[" + t.text + "]",
                    attributes: [.font: NSFont.monospacedSystemFont(ofSize: 11, weight: .regular),
                                 .foregroundColor: HUDPalette.partial]))
                lastPara = -1
                continue
            }
            for w in t.w0..<max(t.w1, t.w0 + 1) where !added.contains(w) && w < player.result.words.count {
                added.insert(w)
                let word = player.result.words[w]
                let separator = body.length == 0 ? "" : (word.para != lastPara ? "\n\n" : " ")
                lastPara = word.para
                body.append(NSAttributedString(string: separator, attributes: normal))
                let range = NSRange(location: body.length, length: (word.text as NSString).length)
                var attrs = normal
                if let cur, w >= cur.w0 && w < max(cur.w1, cur.w0 + 1) {
                    attrs[.foregroundColor] = HUDPalette.text
                    attrs[.backgroundColor] = HUDPalette.brass.withAlphaComponent(0.25)
                    if currentRange == nil { currentRange = range }
                }
                body.append(NSAttributedString(string: word.text, attributes: attrs))
                textRanges.append((range, w))
            }
        }
        tv.textStorage?.setAttributedString(body)
        tv.onClick = { [weak self] index in
            guard let self else { return }
            let word = self.textRanges.last(where: { $0.0.location <= index })?.1 ?? 0
            self.hideText()
            self.player.seek(SpeedRead.Engine.tokenForWord(self.player.tokens, word))
        }
        scroll.documentView = tv
        fullGroup.addSubview(scroll)
        textOverlay = scroll
        reading.isHidden = true
        if let range = currentRange { tv.scrollRangeToVisible(range) }
    }

    private func hideText() {
        guard let overlay = textOverlay else { return }
        overlay.removeFromSuperview()
        textOverlay = nil
        reading.isHidden = false
        window.makeFirstResponder(nil)
    }

    // MARK: Construction

    private func label(_ field: NSTextField, size: CGFloat, weight: NSFont.Weight = .regular, color: NSColor) {
        field.font = .systemFont(ofSize: size, weight: weight)
        field.textColor = color
        field.translatesAutoresizingMaskIntoConstraints = false
    }

    private func configure(_ button: ReaderButton, symbol: String, help: String, action: Selector, size: CGFloat = 11) {
        button.isBordered = false
        button.imagePosition = .imageOnly
        button.image = NSImage(systemSymbolName: symbol, accessibilityDescription: help)
        button.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: size, weight: .semibold)
        button.contentTintColor = HUDPalette.secondary
        button.target = self
        button.action = action
        button.toolTip = help
        button.setAccessibilityLabel(help)
        button.refusesFirstResponder = true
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
        tint.layer?.backgroundColor = HUDPalette.surface.withAlphaComponent(HUDPalette.surfaceOpacity).cgColor
        tint.translatesAutoresizingMaskIntoConstraints = false

        label(titleLabel, size: 13, weight: .medium, color: HUDPalette.text)
        label(sourceChip, size: 10, weight: .semibold, color: HUDPalette.brass)
        sourceChip.wantsLayer = true
        sourceChip.layer?.backgroundColor = BrandPalette.racingGreen.cgColor
        sourceChip.layer?.cornerRadius = 6
        sourceChip.alignment = .center
        sourceChip.lineBreakMode = .byTruncatingTail
        for field in [timeLabel, wpmLabel] {
            field.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
            field.textColor = HUDPalette.secondary
            field.translatesAutoresizingMaskIntoConstraints = false
        }
        wpmLabel.font = .monospacedDigitSystemFont(ofSize: 12, weight: .semibold)
        wpmLabel.textColor = HUDPalette.text
        timeLabel.alignment = .right
        label(hintLabel, size: 11, color: HUDPalette.secondary)
        hintLabel.lineBreakMode = .byTruncatingTail
        hintLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        configure(prevButton, symbol: "backward.fill", help: "Previous sentence (←)", action: #selector(previous))
        configure(playButton, symbol: "play.fill", help: "Play (Space)", action: #selector(togglePlay), size: 14)
        configure(nextButton, symbol: "forward.fill", help: "Next sentence (→)", action: #selector(next))
        configure(slowerButton, symbol: "minus", help: "Slower (↓)", action: #selector(slower))
        configure(fasterButton, symbol: "plus", help: "Faster (↑)", action: #selector(faster))
        configure(miniPlayButton, symbol: "play.fill", help: "Play (Space)", action: #selector(togglePlay), size: 12)
        configure(sizeButton, symbol: "minus", help: "Minimise speed reader (M)", action: #selector(toggleSize))
        configure(closeButton, symbol: "xmark", help: "Close speed reader (Esc)", action: #selector(close))
        playButton.contentTintColor = HUDPalette.text
        miniPlayButton.contentTintColor = HUDPalette.text
        chunkButton.isBordered = false
        chunkButton.target = self
        chunkButton.action = #selector(cycleChunk)
        chunkButton.toolTip = "Words per flash (1, 2, 3)"
        chunkButton.refusesFirstResponder = true
        chunkButton.translatesAutoresizingMaskIntoConstraints = false

        for view in [surface, fullGroup, miniGroup, reading, miniReading] {
            view.translatesAutoresizingMaskIntoConstraints = false
        }

        let content = NSView()
        window.contentView = content
        content.addSubview(background)
        background.addSubview(tint)
        content.addSubview(surface)
        content.addSubview(fullGroup)
        content.addSubview(miniGroup)
        for view in [titleLabel, sourceChip, timeLabel, reading, prevButton, playButton, nextButton,
                     hintLabel, slowerButton, wpmLabel, fasterButton, chunkButton] {
            fullGroup.addSubview(view)
        }
        for view in [miniPlayButton, miniReading] { miniGroup.addSubview(view) }
        content.addSubview(sizeButton)
        content.addSubview(closeButton)

        func pin(_ view: NSView, to other: NSView) -> [NSLayoutConstraint] {
            [view.topAnchor.constraint(equalTo: other.topAnchor),
             view.leadingAnchor.constraint(equalTo: other.leadingAnchor),
             view.trailingAnchor.constraint(equalTo: other.trailingAnchor),
             view.bottomAnchor.constraint(equalTo: other.bottomAnchor)]
        }

        let chip = sourceChip.widthAnchor.constraint(equalToConstant: 60)
        chipWidth = chip
        var constraints = pin(background, to: content)
        constraints += pin(tint, to: background)
        constraints += pin(surface, to: content)
        constraints += [
            closeButton.topAnchor.constraint(equalTo: content.topAnchor, constant: 9),
            closeButton.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -10),
            closeButton.widthAnchor.constraint(equalToConstant: 20),
            closeButton.heightAnchor.constraint(equalToConstant: 20),
            sizeButton.topAnchor.constraint(equalTo: closeButton.topAnchor),
            sizeButton.trailingAnchor.constraint(equalTo: closeButton.leadingAnchor, constant: -2),
            sizeButton.widthAnchor.constraint(equalToConstant: 20),
            sizeButton.heightAnchor.constraint(equalToConstant: 20),

            fullGroup.topAnchor.constraint(equalTo: content.topAnchor),
            fullGroup.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            fullGroup.widthAnchor.constraint(equalToConstant: width),
            miniGroup.topAnchor.constraint(equalTo: content.topAnchor),
            miniGroup.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            miniGroup.widthAnchor.constraint(equalToConstant: miniWidth),
            miniGroup.heightAnchor.constraint(equalToConstant: miniHeight),

            titleLabel.topAnchor.constraint(equalTo: fullGroup.topAnchor, constant: 12),
            titleLabel.leadingAnchor.constraint(equalTo: fullGroup.leadingAnchor, constant: 16),
            sourceChip.leadingAnchor.constraint(equalTo: titleLabel.trailingAnchor, constant: 8),
            sourceChip.centerYAnchor.constraint(equalTo: titleLabel.centerYAnchor),
            sourceChip.heightAnchor.constraint(equalToConstant: 16),
            chip,
            timeLabel.trailingAnchor.constraint(equalTo: fullGroup.trailingAnchor, constant: -62),
            timeLabel.firstBaselineAnchor.constraint(equalTo: titleLabel.firstBaselineAnchor),
            timeLabel.leadingAnchor.constraint(greaterThanOrEqualTo: sourceChip.trailingAnchor, constant: 8),

            reading.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 8),
            reading.leadingAnchor.constraint(equalTo: fullGroup.leadingAnchor),
            reading.trailingAnchor.constraint(equalTo: fullGroup.trailingAnchor),
            reading.heightAnchor.constraint(equalToConstant: readingHeight),

            prevButton.topAnchor.constraint(equalTo: reading.bottomAnchor, constant: 6),
            prevButton.leadingAnchor.constraint(equalTo: fullGroup.leadingAnchor, constant: 12),
            prevButton.widthAnchor.constraint(equalToConstant: 24),
            prevButton.heightAnchor.constraint(equalToConstant: 24),
            prevButton.bottomAnchor.constraint(equalTo: fullGroup.bottomAnchor, constant: -10),
            playButton.leadingAnchor.constraint(equalTo: prevButton.trailingAnchor, constant: 4),
            playButton.centerYAnchor.constraint(equalTo: prevButton.centerYAnchor),
            playButton.widthAnchor.constraint(equalToConstant: 28),
            playButton.heightAnchor.constraint(equalToConstant: 28),
            nextButton.leadingAnchor.constraint(equalTo: playButton.trailingAnchor, constant: 4),
            nextButton.centerYAnchor.constraint(equalTo: prevButton.centerYAnchor),
            nextButton.widthAnchor.constraint(equalToConstant: 24),
            nextButton.heightAnchor.constraint(equalToConstant: 24),
            hintLabel.leadingAnchor.constraint(equalTo: nextButton.trailingAnchor, constant: 12),
            hintLabel.centerYAnchor.constraint(equalTo: prevButton.centerYAnchor),
            hintLabel.trailingAnchor.constraint(lessThanOrEqualTo: slowerButton.leadingAnchor, constant: -10),
            chunkButton.trailingAnchor.constraint(equalTo: fullGroup.trailingAnchor, constant: -14),
            chunkButton.centerYAnchor.constraint(equalTo: prevButton.centerYAnchor),
            fasterButton.trailingAnchor.constraint(equalTo: chunkButton.leadingAnchor, constant: -12),
            fasterButton.centerYAnchor.constraint(equalTo: prevButton.centerYAnchor),
            fasterButton.widthAnchor.constraint(equalToConstant: 20),
            fasterButton.heightAnchor.constraint(equalToConstant: 20),
            wpmLabel.trailingAnchor.constraint(equalTo: fasterButton.leadingAnchor, constant: -4),
            wpmLabel.centerYAnchor.constraint(equalTo: prevButton.centerYAnchor),
            slowerButton.trailingAnchor.constraint(equalTo: wpmLabel.leadingAnchor, constant: -4),
            slowerButton.centerYAnchor.constraint(equalTo: prevButton.centerYAnchor),
            slowerButton.widthAnchor.constraint(equalToConstant: 20),
            slowerButton.heightAnchor.constraint(equalToConstant: 20),

            miniPlayButton.leadingAnchor.constraint(equalTo: miniGroup.leadingAnchor, constant: 10),
            miniPlayButton.centerYAnchor.constraint(equalTo: miniGroup.centerYAnchor),
            miniPlayButton.widthAnchor.constraint(equalToConstant: 22),
            miniPlayButton.heightAnchor.constraint(equalToConstant: 22),
            miniReading.leadingAnchor.constraint(equalTo: miniPlayButton.trailingAnchor, constant: 2),
            miniReading.topAnchor.constraint(equalTo: miniGroup.topAnchor),
            miniReading.bottomAnchor.constraint(equalTo: miniGroup.bottomAnchor),
            miniReading.trailingAnchor.constraint(equalTo: miniGroup.trailingAnchor, constant: -58),
        ]
        NSLayoutConstraint.activate(constraints)
        wpmLabel.setContentHuggingPriority(.required, for: .horizontal)
        fullGroup.layoutSubtreeIfNeeded()
        fullHeight = fullGroup.fittingSize.height
    }

    /// Full card or one-line pill. The top-left corner stays put, so a panel
    /// the user placed does not wander when it changes size.
    private func applyLayout(animated: Bool) {
        let mini = collapsed
        fullGroup.isHidden = mini
        miniGroup.isHidden = !mini
        let help = mini ? "Expand speed reader (M)" : "Minimise speed reader (M)"
        sizeButton.image = NSImage(systemSymbolName: mini ? "arrow.up.left.and.arrow.down.right" : "minus",
                                   accessibilityDescription: help)
        sizeButton.toolTip = help
        sizeButton.setAccessibilityLabel(help)
        background.layer?.cornerRadius = mini ? miniHeight / 2 : 18
        let size = NSSize(width: mini ? miniWidth : width, height: mini ? miniHeight : fullHeight)
        let old = window.frame
        var frame = NSRect(x: old.minX, y: old.maxY - size.height, width: size.width, height: size.height)
        if window.isVisible { frame = clamped(frame) }
        movingProgrammatically = true
        window.setFrame(frame, display: true, animate: animated && window.isVisible && !reduceMotion)
        movingProgrammatically = false
        window.invalidateShadow()
    }

    // MARK: Position

    private func rememberPosition() {
        let frame = window.frame
        UserDefaults.standard.set(NSStringFromPoint(NSPoint(x: frame.minX, y: frame.maxY)), forKey: Self.originKey)
    }

    /// Where the user last put it, if that is still on a screen. Otherwise
    /// centred, a quarter of the way down the screen with the pointer.
    private func reposition() {
        let size = window.frame.size
        if let saved = UserDefaults.standard.string(forKey: Self.originKey) {
            let topLeft = NSPointFromString(saved)
            let frame = NSRect(x: topLeft.x, y: topLeft.y - size.height, width: size.width, height: size.height)
            if NSScreen.screens.contains(where: { $0.visibleFrame.intersects(frame) }) {
                movingProgrammatically = true
                window.setFrame(clamped(frame), display: false)
                movingProgrammatically = false
                return
            }
        }
        let screen = NSScreen.screens.first { NSMouseInRect(NSEvent.mouseLocation, $0.frame, false) }
            ?? NSScreen.main ?? NSScreen.screens.first
        guard let visible = screen?.visibleFrame else { return }
        movingProgrammatically = true
        window.setFrameOrigin(NSPoint(x: visible.midX - size.width / 2,
                                      y: visible.maxY - visible.height * 0.25 - size.height))
        movingProgrammatically = false
    }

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

    // MARK: Snapshots

    /// The panel drawn into PNG files, full and minimised, without a window
    /// server permission. The blur is replaced
    /// by a dark backdrop, as in RecordingHUD.writeSnapshot.
    @discardableResult
    func writeSnapshot(to path: String, collapsed mini: Bool) -> Bool {
        let wasCollapsed = collapsed
        collapsed = mini
        applyLayout(animated: false)
        refresh()
        defer {
            collapsed = wasCollapsed
            applyLayout(animated: false)
        }
        guard let content = window.contentView else { return false }
        content.layoutSubtreeIfNeeded()
        let bounds = content.bounds
        guard let bitmap = content.bitmapImageRepForCachingDisplay(in: bounds) else { return false }
        content.cacheDisplay(in: bounds, to: bitmap)
        let composed = NSImage(size: bounds.size)
        composed.lockFocus()
        let radius: CGFloat = mini ? miniHeight / 2 : 18
        NSColor(calibratedWhite: 0.13, alpha: 1).setFill()
        NSBezierPath(roundedRect: bounds, xRadius: radius, yRadius: radius).fill()
        bitmap.draw(in: bounds)
        composed.unlockFocus()
        guard let data = composed.tiffRepresentation, let rep = NSBitmapImageRep(data: data),
              let png = rep.representation(using: .png, properties: [:]) else { return false }
        return (try? png.write(to: URL(fileURLWithPath: path))) != nil
    }
}

// MARK: - Controller

/// What the menu and the shortcuts call. Owns the settings, the player and the
/// panel, which is built on first use.
final class SpeedReaderController: NSObject {
    private(set) var settings = SpeedReaderSettings.load()
    private lazy var player: SpeedReadPlayer = {
        let p = SpeedReadPlayer(settings: settings)
        p.onChange = { [weak self] in self?.panel.refresh() }
        p.onNotice = { [weak self] text in self?.panel.showHint(text, seconds: 6) }
        p.onFinish = { [weak self] words, ms in
            let minutes = Double(ms) / 60000
            let wpm = minutes > 0 ? Int((Double(words) / minutes).rounded()) : 0
            self?.panel.showHint("Done · \(words) words · \(wpm) wpm", seconds: 5)
        }
        return p
    }()
    private lazy var panel: SpeedReaderPanel = {
        let panel = SpeedReaderPanel(player: player)
        panel.onSettingsChanged = { [weak self] in
            guard let self else { return }
            self.settings = self.player.settings
            self.settings.save()
        }
        panel.onPaste = { [weak self] in self?.readClipboard() }
        return panel
    }()

    /// Listens for Claude Code answers. Called once at launch.
    func start() {
        DistributedNotificationCenter.default().addObserver(
            self, selector: #selector(answerArrived), name: SpeedReaderInbox.notification, object: nil)
    }

    func read(_ text: String, label: String, play: Bool) {
        player.settings = settings
        player.load(text, label: label)
        panel.setBaseHint(play ? "" : "Space to start · ? for keys")
        panel.present()
        if play { player.play() }
    }

    /// The shortcut: what is selected in the app in front.
    @objc func readSelection() {
        let resume = panel.isVisible && panel.isKey
        if resume { panel.stepAside() }
        // Let the app underneath take the keyboard back before asking it.
        DispatchQueue.main.asyncAfter(deadline: .now() + (resume ? 0.08 : 0)) { [weak self] in
            SpeedReaderSelection.capture { outcome in
                guard let self else { return }
                switch outcome {
                case .text(let text):
                    self.read(text, label: "Selection", play: true)
                case .nothing:
                    self.showMessage("Select some text first. ⌘V reads the clipboard instead.")
                case .secure:
                    self.showMessage("That is a password field, so SpeeGuru did not read it.")
                case .needsPermission:
                    self.showMessage("Reading a selection needs Accessibility. Use Finish Setting Up SpeeGuru, or press ⌘V to read the clipboard.")
                }
            }
        }
    }

    @objc func readClipboard() {
        guard let text = NSPasteboard.general.string(forType: .string),
              !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            showMessage("The clipboard has no text.")
            return
        }
        read(text, label: "Clipboard", play: true)
    }

    @objc func readLatestAnswer() {
        guard let answer = SpeedReaderInbox.all().first else {
            showMessage("No Claude Code answers yet. Set up the hook under Settings & Model > Speed Reader.")
            return
        }
        read(answer.text, label: answer.project, play: true)
    }

    @objc private func showReader() { panel.present() }

    @objc private func answerArrived() {
        guard settings.openAnswers, !player.playing, let answer = SpeedReaderInbox.all().first else { return }
        read(answer.text, label: answer.project, play: false)
    }

    private func showMessage(_ text: String) {
        panel.present()
        panel.showHint(text, seconds: 6)
    }

    // MARK: Menu

    /// Rows for the main menu, after Transcribe Files.
    func addActions(to menu: NSMenu, shortcut: (ShortcutAction, NSMenuItem) -> Void) {
        let selection = menu.addItem(withTitle: "Speed-Read Selection", action: #selector(readSelection),
                                     keyEquivalent: "")
        selection.target = self
        selection.image = NSImage(systemSymbolName: "eyeglasses", accessibilityDescription: nil)
        selection.toolTip = "Select text in any app, then use this or its shortcut. "
            + "Words appear one at a time; Space pauses, ← goes back a sentence."
        shortcut(.speedReadSelection, selection)
        if let answer = SpeedReaderInbox.all().first {
            let latest = menu.addItem(withTitle: "Speed-Read Claude Code Answer",
                                      action: #selector(readLatestAnswer), keyEquivalent: "")
            latest.target = self
            latest.image = NSImage(systemSymbolName: "text.bubble", accessibilityDescription: nil)
            let age = RelativeDateTimeFormatter().localizedString(for: answer.date, relativeTo: Date())
            latest.toolTip = "\(answer.project), \(age)"
            shortcut(.speedReadAnswer, latest)
        }
        if !player.tokens.isEmpty && !panel.isVisible {
            let show = menu.addItem(withTitle: "Show Speed Reader", action: #selector(showReader), keyEquivalent: "")
            show.target = self
            show.indentationLevel = 1
        }
    }

    /// "Speed Reader" for Settings & Model.
    func settingsItem() -> NSMenuItem {
        let item = NSMenuItem(title: "Speed Reader", action: nil, keyEquivalent: "")
        let sub = NSMenu()
        func choices(_ title: String, _ options: [(String, String)], selected: String, action: Selector) {
            let parent = sub.addItem(withTitle: title, action: nil, keyEquivalent: "")
            let menu = NSMenu()
            for (value, name) in options {
                let choice = menu.addItem(withTitle: name, action: action, keyEquivalent: "")
                choice.target = self
                choice.representedObject = value
                choice.state = value == selected ? .on : .off
            }
            parent.submenu = menu
        }
        func toggle(_ title: String, _ on: Bool, _ action: Selector) {
            let t = sub.addItem(withTitle: title, action: action, keyEquivalent: "")
            t.target = self
            t.state = on ? .on : .off
        }
        let s = settings
        choices("Speed: \(s.wpm) wpm", [250, 300, 350, 400, 450, 500, 600, 700, 800].map { ("\($0)", "\($0) wpm") },
                selected: "\(s.wpm)", action: #selector(setSpeed(_:)))
        choices("Words per Flash", [("1", "One"), ("2", "Two"), ("3", "Three")],
                selected: "\(s.chunk)", action: #selector(setChunk(_:)))
        choices("Long Words", [("0", "Same time as others"), ("1", "A little longer"), ("2", "Longer still")],
                selected: "\(s.longWords)", action: #selector(setLongWords(_:)))
        choices("Pauses", [("short", "Short"), ("normal", "Normal"), ("long", "Long")],
                selected: s.pauses, action: #selector(setPauses(_:)))
        choices("Focus Letter", (-3...3).map { ("\($0)", SpeedReaderSettings.focusName($0)) },
                selected: "\(s.focus)", action: #selector(setFocus(_:)))
        choices("Code Blocks", [("pause", "Stop on a Card"), ("skip", "Skip"), ("read", "Read Word by Word")],
                selected: s.codeBlocks, action: #selector(setCodeBlocks(_:)))
        toggle("Slow Start", s.ramp, #selector(toggleRamp))
        toggle("Show the Sentence While Paused", s.context, #selector(toggleContext))
        toggle("Break Reminder After 10 Minutes", s.breakReminder, #selector(toggleBreak))
        sub.addItem(.separator())
        let clip = sub.addItem(withTitle: "Speed-Read Clipboard", action: #selector(readClipboard), keyEquivalent: "")
        clip.target = self
        toggle("Open Claude Code Answers When They Arrive", s.openAnswers, #selector(toggleOpenAnswers))
        let hook = sub.addItem(withTitle: SpeedReaderInbox.hookInstalled()
                               ? "Claude Code Sends Its Answers Here ✓" : "Set Up Claude Code…",
                               action: #selector(setUpClaudeCode), keyEquivalent: "")
        hook.target = self
        hook.toolTip = "Adds a Stop hook to ~/.claude/settings.json so each finished answer can be speed-read."
        item.submenu = sub
        return item
    }

    private func change(_ edit: (inout SpeedReaderSettings) -> Void) {
        edit(&settings)
        settings.save()
        player.settings = settings
        player.respace()
    }

    @objc private func setSpeed(_ sender: NSMenuItem) { change { $0.wpm = Int(sender.representedObject as? String ?? "") ?? 350 } }
    @objc private func setChunk(_ sender: NSMenuItem) { change { $0.chunk = Int(sender.representedObject as? String ?? "") ?? 1 } }
    @objc private func setLongWords(_ sender: NSMenuItem) { change { $0.longWords = Int(sender.representedObject as? String ?? "") ?? 1 } }
    @objc private func setPauses(_ sender: NSMenuItem) { change { $0.pauses = sender.representedObject as? String ?? "normal" } }
    @objc private func setFocus(_ sender: NSMenuItem) { change { $0.focus = Int(sender.representedObject as? String ?? "") ?? 0 } }
    @objc private func setCodeBlocks(_ sender: NSMenuItem) { change { $0.codeBlocks = sender.representedObject as? String ?? "pause" } }
    @objc private func toggleRamp() { change { $0.ramp.toggle() } }
    @objc private func toggleContext() { change { $0.context.toggle() } }
    @objc private func toggleBreak() { change { $0.breakReminder.toggle() } }
    @objc private func toggleOpenAnswers() { change { $0.openAnswers.toggle() } }

    @objc private func setUpClaudeCode() {
        let result = SpeedReaderInbox.installHook()
        let alert = NSAlert()
        alert.alertStyle = result.ok ? .informational : .warning
        alert.messageText = result.ok ? "Claude Code answers" : "Claude Code was not set up"
        alert.informativeText = result.message
        NSApp.activate(ignoringOtherApps: true)
        alert.runModal()
    }

    // MARK: Snapshots

    /// The panel paused on a word, on a code
    /// card, and minimised, as PNG files in `folder`.
    func writeSnapshots(to folder: String) -> Bool {
        let sample = """
        ## Fixed the login timeout

        I traced the bug to `session/refresh.ts`, where the token was refreshed only after it had already expired. The fix refreshes it two minutes early.

        - Changed `refreshIfNeeded()` to compare against `expiresAt - 120s`
        - Added 4 tests for the edge cases, all passing

        ```ts
        if (now >= session.expiresAt - 120_000) await refresh(session);
        ```
        """
        player.settings = SpeedReaderSettings()
        player.load(sample, label: "Selection")
        panel.setBaseHint("Space to start · ? for keys")
        var ok = true
        player.seek(9)
        ok = panel.writeSnapshot(to: folder + "/speed-reader-paused.png", collapsed: false) && ok
        ok = panel.writeSnapshot(to: folder + "/speed-reader-pill.png", collapsed: true) && ok
        if let card = player.tokens.firstIndex(where: { $0.kind == .card }) {
            player.seek(card)
            ok = panel.writeSnapshot(to: folder + "/speed-reader-card.png", collapsed: false) && ok
        }
        player.settings.chunk = 3
        player.respace()
        player.seek(4)
        ok = panel.writeSnapshot(to: folder + "/speed-reader-three-words.png", collapsed: false) && ok
        return ok
    }
}
