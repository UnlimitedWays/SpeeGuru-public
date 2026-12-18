// Rebindable keyboard shortcuts.
//
// Both of SpeeGuru's shortcuts used to be constants, which is fine until one of
// them collides with something the user already relies on. There is no way to
// find that out except by hitting it, and no way to fix it except by editing the
// source, so the bindings are stored and editable.
//
// Carbon's RegisterEventHotKey is still what registers them: it is the only
// system-wide hotkey API that needs no Accessibility permission, so the
// shortcuts work the moment the app launches and keep working if that permission
// is ever revoked.

import AppKit
import Carbon.HIToolbox
import IOKit.hidsystem

/// Own only sessions started by this hold. A modifier release must not stop a
/// session started with the menu or a separate keyboard shortcut.
struct HoldToTalkState {
    enum Transition { case start, stop }
    private(set) var isDown = false
    private(set) var ownsSession = false

    static func rightCommandIsDown(in flags: NSEvent.ModifierFlags) -> Bool {
        flags.rawValue & UInt(NX_DEVICERCMDKEYMASK) != 0
    }

    mutating func update(isDown: Bool, canStart: Bool) -> Transition? {
        guard self.isDown != isDown else { return nil }
        self.isDown = isDown
        if isDown {
            guard canStart else { return nil }
            ownsSession = true
            return .start
        }
        guard ownsSession else { return nil }
        ownsSession = false
        return .stop
    }

    mutating func relinquishSession() { ownsSession = false }
}

// MARK: - Binding

/// One key combination, in the form Carbon wants and the form a human reads.
struct HotKeyBinding: Codable, Equatable {
    var keyCode: UInt32
    var carbonModifiers: UInt32
    /// The character shown in the menu, captured when the key was recorded so no
    /// keycode-to-character table has to be maintained for every layout.
    var label: String

    var display: String {
        var text = ""
        if carbonModifiers & UInt32(controlKey) != 0 { text += "⌃" }
        if carbonModifiers & UInt32(optionKey) != 0 { text += "⌥" }
        if carbonModifiers & UInt32(shiftKey) != 0 { text += "⇧" }
        if carbonModifiers & UInt32(cmdKey) != 0 { text += "⌘" }
        return text + label
    }

    /// At least one of Command, Control or Option. A bare key, or a key with only
    /// Shift, would fire while typing.
    var isUsable: Bool {
        carbonModifiers & UInt32(cmdKey | controlKey | optionKey) != 0
    }

    static func from(event: NSEvent) -> HotKeyBinding? {
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        var carbon: UInt32 = 0
        if flags.contains(.command) { carbon |= UInt32(cmdKey) }
        if flags.contains(.option) { carbon |= UInt32(optionKey) }
        if flags.contains(.control) { carbon |= UInt32(controlKey) }
        if flags.contains(.shift) { carbon |= UInt32(shiftKey) }

        let characters = event.charactersIgnoringModifiers?.uppercased() ?? ""
        let label = HotKeyBinding.name(forKeyCode: event.keyCode) ?? characters
        guard !label.isEmpty else { return nil }
        return HotKeyBinding(keyCode: UInt32(event.keyCode),
                             carbonModifiers: carbon,
                             label: label)
    }

    /// Names for the keys that have no printable character of their own.
    private static func name(forKeyCode keyCode: UInt16) -> String? {
        switch Int(keyCode) {
        case kVK_Space: return "Space"
        case kVK_Return: return "Return"
        case kVK_Tab: return "Tab"
        case kVK_F1: return "F1"
        case kVK_F2: return "F2"
        case kVK_F3: return "F3"
        case kVK_F4: return "F4"
        case kVK_F5: return "F5"
        case kVK_F6: return "F6"
        case kVK_F7: return "F7"
        case kVK_F8: return "F8"
        case kVK_F9: return "F9"
        case kVK_F10: return "F10"
        case kVK_F11: return "F11"
        case kVK_F12: return "F12"
        default: return nil
        }
    }
}

// MARK: - Store

/// Which action a binding drives.
enum ShortcutAction: String, CaseIterable {
    case dictation
    case voiceNotes
    case callRecording
    case speedReadSelection
    case speedReadAnswer

    var title: String {
        switch self {
        case .dictation: return "Start and stop dictation"
        case .voiceNotes: return "Open Voice Notes"
        case .callRecording: return "Start and stop call recording"
        case .speedReadSelection: return "Speed-read the selection"
        case .speedReadAnswer: return "Speed-read the last Claude answer"
        }
    }

    var defaultBinding: HotKeyBinding {
        switch self {
        case .dictation:
            return HotKeyBinding(keyCode: UInt32(kVK_ANSI_D),
                                 carbonModifiers: UInt32(controlKey | optionKey | cmdKey),
                                 label: "D")
        case .callRecording:
            return HotKeyBinding(keyCode: UInt32(kVK_ANSI_R),
                                 carbonModifiers: UInt32(optionKey | cmdKey),
                                 label: "R")
        case .voiceNotes:
            return HotKeyBinding(keyCode: UInt32(kVK_ANSI_V),
                                 carbonModifiers: UInt32(optionKey | cmdKey),
                                 label: "V")
        case .speedReadSelection:
            return HotKeyBinding(keyCode: UInt32(kVK_ANSI_R),
                                 carbonModifiers: UInt32(controlKey | optionKey),
                                 label: "R")
        case .speedReadAnswer:
            return HotKeyBinding(keyCode: UInt32(kVK_ANSI_L),
                                 carbonModifiers: UInt32(controlKey | optionKey),
                                 label: "L")
        }
    }

    /// Carbon hot key ids. Stable, because they are matched in the event handler.
    var hotKeyID: UInt32 {
        switch self {
        case .voiceNotes: return 1
        case .dictation: return 2
        case .callRecording: return 3
        case .speedReadSelection: return 4
        case .speedReadAnswer: return 5
        }
    }

    var defaultsKey: String { "Shortcut.\(rawValue)" }
}

enum ShortcutStore {
    static func binding(for action: ShortcutAction) -> HotKeyBinding {
        guard let data = UserDefaults.standard.data(forKey: action.defaultsKey),
              let binding = try? JSONDecoder().decode(HotKeyBinding.self, from: data),
              binding.isUsable else {
            return action.defaultBinding
        }
        return binding
    }

    static func set(_ binding: HotKeyBinding, for action: ShortcutAction) {
        guard let data = try? JSONEncoder().encode(binding) else { return }
        UserDefaults.standard.set(data, forKey: action.defaultsKey)
    }

    static func reset(_ action: ShortcutAction) {
        UserDefaults.standard.removeObject(forKey: action.defaultsKey)
    }

    /// True when two actions would answer to the same keys.
    static func conflict(_ binding: HotKeyBinding, ignoring action: ShortcutAction) -> ShortcutAction? {
        ShortcutAction.allCases.first {
            $0 != action
                && self.binding(for: $0).keyCode == binding.keyCode
                && self.binding(for: $0).carbonModifiers == binding.carbonModifiers
        }
    }
}

// MARK: - Recorder

/// A field that listens for one key combination.
///
/// It takes over the keyboard while armed, including Command combinations, which
/// a normal control would let the menu bar swallow. That is the whole point: the
/// user has to be able to bind the same chords the rest of the system uses.
final class ShortcutRecorder: NSView {
    var binding: HotKeyBinding { didSet { needsDisplay = true } }
    var onChange: ((HotKeyBinding) -> Void)?

    private var armed = false { didSet { needsDisplay = true } }
    private var monitor: Any?
    private let label = NSTextField(labelWithString: "")

    init(binding: HotKeyBinding) {
        self.binding = binding
        super.init(frame: .zero)
        wantsLayer = true
        layer?.cornerRadius = 6
        layer?.borderWidth = 1
        label.font = .systemFont(ofSize: 12, weight: .medium)
        label.alignment = .center
        label.translatesAutoresizingMaskIntoConstraints = false
        addSubview(label)
        NSLayoutConstraint.activate([
            label.centerXAnchor.constraint(equalTo: centerXAnchor),
            label.centerYAnchor.constraint(equalTo: centerYAnchor),
            widthAnchor.constraint(greaterThanOrEqualToConstant: 108),
            heightAnchor.constraint(equalToConstant: 24),
        ])
        refresh()
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    override var acceptsFirstResponder: Bool { true }

    override func mouseDown(with event: NSEvent) {
        armed ? disarm() : arm()
    }

    private func arm() {
        armed = true
        refresh()
        // A local monitor sees Command combinations before the menu bar claims
        // them, which a keyDown override alone does not.
        monitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .flagsChanged]) {
            [weak self] event in
            guard let self, self.armed else { return event }
            if event.type == .keyDown {
                if event.keyCode == UInt16(kVK_Escape) {
                    self.disarm()
                    return nil
                }
                if let candidate = HotKeyBinding.from(event: event), candidate.isUsable {
                    self.binding = candidate
                    self.onChange?(candidate)
                    self.disarm()
                }
                return nil                       // never let the chord through
            }
            return event
        }
    }

    private func disarm() {
        armed = false
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
        refresh()
    }

    func refresh() {
        label.stringValue = armed ? "Press keys…" : binding.display
        label.textColor = armed ? .secondaryLabelColor : .labelColor
        layer?.borderColor = (armed ? NSColor.controlAccentColor : NSColor.separatorColor).cgColor
        layer?.backgroundColor = NSColor.textBackgroundColor.withAlphaComponent(0.35).cgColor
        setAccessibilityLabel("\(armed ? "Recording a shortcut" : binding.display)")
    }

    deinit {
        if let monitor { NSEvent.removeMonitor(monitor) }
    }
}

// MARK: - Panel

/// The shortcut editor.
///
/// Same surface language as the Voice Notes panel: popover material, hairline
/// separators, a title and one row per thing, with the explanation of what a
/// shortcut cannot be kept next to the place it would be violated.
final class ShortcutsPanel: NSPanel {
    private var recorders: [ShortcutAction: ShortcutRecorder] = [:]
    private let noticeLabel = NSTextField(labelWithString: "")
    private let onChange: () -> Void

    init(onChange: @escaping () -> Void) {
        self.onChange = onChange
        // 225 points fit the first three rows; each further row is 26 high
        // plus 10 of spacing.
        let height = 225 + CGFloat(ShortcutAction.allCases.count - 3) * 36
        super.init(contentRect: NSRect(x: 0, y: 0, width: 420, height: height),
                   styleMask: [.titled, .closable, .fullSizeContentView, .utilityWindow],
                   backing: .buffered, defer: false)
        title = "Shortcuts"
        titlebarAppearsTransparent = true
        isFloatingPanel = true
        hidesOnDeactivate = false
        isMovableByWindowBackground = true

        let vibrancy = NSVisualEffectView()
        vibrancy.material = .popover
        vibrancy.blendingMode = .behindWindow
        vibrancy.state = .active
        vibrancy.translatesAutoresizingMaskIntoConstraints = false

        let heading = NSTextField(labelWithString: "Shortcuts")
        heading.font = .systemFont(ofSize: 13, weight: .semibold)
        heading.translatesAutoresizingMaskIntoConstraints = false

        let rows = NSStackView()
        rows.orientation = .vertical
        rows.alignment = .leading
        rows.spacing = 10
        rows.translatesAutoresizingMaskIntoConstraints = false
        for action in ShortcutAction.allCases {
            rows.addArrangedSubview(row(for: action))
        }

        noticeLabel.font = .systemFont(ofSize: 11)
        noticeLabel.textColor = .secondaryLabelColor
        noticeLabel.maximumNumberOfLines = 2
        noticeLabel.lineBreakMode = .byWordWrapping
        noticeLabel.stringValue =
            "Click a shortcut, then press the keys. Needs Command, Control or Option, so it cannot fire while you type."
        noticeLabel.translatesAutoresizingMaskIntoConstraints = false

        let reset = NSButton(title: "Reset to defaults", target: self,
                             action: #selector(resetAll))
        reset.bezelStyle = .rounded
        reset.controlSize = .small
        reset.translatesAutoresizingMaskIntoConstraints = false

        for view in [heading, rows, noticeLabel, reset] { vibrancy.addSubview(view) }
        NSLayoutConstraint.activate([
            heading.topAnchor.constraint(equalTo: vibrancy.topAnchor, constant: 14),
            heading.leadingAnchor.constraint(equalTo: vibrancy.leadingAnchor, constant: 18),

            rows.topAnchor.constraint(equalTo: heading.bottomAnchor, constant: 14),
            rows.leadingAnchor.constraint(equalTo: vibrancy.leadingAnchor, constant: 18),
            rows.trailingAnchor.constraint(equalTo: vibrancy.trailingAnchor, constant: -18),

            noticeLabel.topAnchor.constraint(equalTo: rows.bottomAnchor, constant: 14),
            noticeLabel.leadingAnchor.constraint(equalTo: vibrancy.leadingAnchor, constant: 18),
            noticeLabel.trailingAnchor.constraint(equalTo: vibrancy.trailingAnchor, constant: -18),

            reset.leadingAnchor.constraint(equalTo: vibrancy.leadingAnchor, constant: 16),
            reset.bottomAnchor.constraint(equalTo: vibrancy.bottomAnchor, constant: -12),
        ])
        contentView = vibrancy
    }

    private func row(for action: ShortcutAction) -> NSView {
        let container = NSView()
        container.translatesAutoresizingMaskIntoConstraints = false

        let name = NSTextField(labelWithString: action.title)
        name.font = .systemFont(ofSize: 12)
        name.translatesAutoresizingMaskIntoConstraints = false

        let recorder = ShortcutRecorder(binding: ShortcutStore.binding(for: action))
        recorder.translatesAutoresizingMaskIntoConstraints = false
        recorder.onChange = { [weak self] binding in
            self?.apply(binding, to: action)
        }
        recorders[action] = recorder

        container.addSubview(name)
        container.addSubview(recorder)
        NSLayoutConstraint.activate([
            container.widthAnchor.constraint(equalToConstant: 344),
            container.heightAnchor.constraint(equalToConstant: 26),
            name.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            name.centerYAnchor.constraint(equalTo: container.centerYAnchor),
            recorder.trailingAnchor.constraint(equalTo: container.trailingAnchor),
            recorder.centerYAnchor.constraint(equalTo: container.centerYAnchor),
        ])
        return container
    }

    /// Refuse a binding that another action already answers to, rather than
    /// storing two shortcuts that fight over the same keys.
    private func apply(_ binding: HotKeyBinding, to action: ShortcutAction) {
        if let clash = ShortcutStore.conflict(binding, ignoring: action) {
            noticeLabel.stringValue =
                "\(binding.display) is already used by \(clash.title.lowercased()). Pick another."
            recorders[action]?.binding = ShortcutStore.binding(for: action)
            recorders[action]?.refresh()
            return
        }
        ShortcutStore.set(binding, for: action)
        noticeLabel.stringValue = "\(action.title) is now \(binding.display)."
        onChange()
    }

    @objc private func resetAll() {
        for action in ShortcutAction.allCases {
            ShortcutStore.reset(action)
            recorders[action]?.binding = action.defaultBinding
            recorders[action]?.refresh()
        }
        noticeLabel.stringValue = "Shortcuts are back to their defaults."
        onChange()
    }

    func present(near rect: NSRect?) {
        if let rect {
            let size = frame.size
            var origin = NSPoint(x: rect.midX - size.width / 2, y: rect.minY - size.height - 6)
            let screen = NSScreen.screens.first { $0.frame.intersects(rect) } ?? NSScreen.main
            if let visible = screen?.visibleFrame {
                origin.x = min(max(visible.minX + 8, origin.x), visible.maxX - size.width - 8)
                origin.y = max(visible.minY + 8, origin.y)
            }
            setFrameOrigin(origin)
        } else {
            center()
        }
        for (action, recorder) in recorders {
            recorder.binding = ShortcutStore.binding(for: action)
            recorder.refresh()
        }
        makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }
}
