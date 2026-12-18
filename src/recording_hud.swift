// The dictation indicator.
//
// Design lock: Linear's changelog surface is the primary reference - achromatic,
// depth from hairline borders rather than shadows, one type family with the
// headline at medium weight instead of bold, monospaced digits reserved for
// technical readouts, capsule radius for anything that reads as live status.
// Accent discipline is borrowed from Cron: one saturated colour, spent on the
// single thing that is actually happening. The two-line arrangement - level
// meter and source named underneath the state - comes from Descript's recorder
// and ElevenLabs' voice isolator, where the capture bar always says what it is
// listening to. Here it says where the words will go, because that is the part
// a user cannot otherwise see.
//
// Three rules this file must never break:
//   1. It never becomes key, main, or first responder, and never activates the
//      app. It is a light, not a window.
//   2. Red means the microphone is capturing. Nothing else is ever red. The
//      level meter is beige: the red badge already says "capturing".
//   3. No state is signalled by colour alone. Every state has its own glyph and
//      its own word.

import AppKit

/// The indicator's own colours: dark British racing green with ivory text, a
/// brass accent and a beige level meter. Every text colour clears 4.5:1 on
/// `surface`, and `surface` is laid over the blur at 0.92 so it still does over
/// a white desktop.
enum HUDPalette {
    private static func rgb(_ hex: UInt32, _ alpha: CGFloat = 1) -> NSColor {
        NSColor(srgbRed: CGFloat((hex >> 16) & 0xFF) / 255,
                green: CGFloat((hex >> 8) & 0xFF) / 255,
                blue: CGFloat(hex & 0xFF) / 255, alpha: alpha)
    }
    /// #0D2A1D, the panel ground.
    static let surface = rgb(0x0D2A1D)
    static let surfaceOpacity: CGFloat = 0.92
    /// #F3EFE3 ivory, settled words and titles. 13.4:1 on surface.
    static let text = rgb(0xF3EFE3)
    /// #AFC4B6, labels and secondary lines. 8.3:1.
    static let secondary = rgb(0xAFC4B6)
    /// #86A898 sage, words the engine may still change. 5.9:1.
    static let partial = rgb(0x86A898)
    /// #D4AF5A brass, the accent. 7.4:1.
    static let brass = rgb(0xD4AF5A)
    /// #E3D5B8 beige, the level meter.
    static let meter = rgb(0xE3D5B8)
    /// #3D9C73, the inserted badge.
    static let success = rgb(0x3D9C73)
    /// Hairline border.
    static let border = rgb(0xFFFFFF, 0.12)
}

/// A panel that cannot take focus, by construction rather than by convention.
private final class PassiveHUDPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
    override var acceptsFirstResponder: Bool { false }
}

final class RecordingHUD {

    private enum Phase {
        case preparing, listening, finalizing, success, failure

        /// Glyph and word both change with state, so the meaning survives for a
        /// user who cannot separate the colours.
        var symbol: String {
            switch self {
            case .preparing:  return "ellipsis"
            case .listening:  return "mic.fill"
            case .finalizing: return "arrow.down.to.line"
            case .success:    return "checkmark"
            case .failure:    return "exclamationmark.triangle.fill"
            }
        }

        var tint: NSColor {
            switch self {
            case .preparing, .finalizing: return HUDPalette.partial
            case .listening:              return .systemRed
            case .success:                return HUDPalette.success
            case .failure:                return .systemOrange
            }
        }
    }

    // MARK: Layout constants
    //
    // Compact by requirement: the indicator sits over someone's work and must not
    // become the thing they are looking at.

    private let width: CGFloat = 340
    private let insetX: CGFloat = 14
    private let badgeSize: CGFloat = 30
    /// Few enough bars that each one is wide enough to read as a bar.
    private let meterBars = 9

    private let panel: PassiveHUDPanel
    private let background = NSVisualEffectView()
    private let tint = NSView()
    private let badge = NSView()
    private let symbol = NSImageView()
    private let titleLabel = NSTextField(labelWithString: "")
    private let detailLabel = NSTextField(labelWithString: "")
    private let elapsedLabel = NSTextField(labelWithString: "")
    private let meter = LevelMeter()

    private var heightConstraint: NSLayoutConstraint!
    private var tick: Timer?
    private var dismissal: DispatchWorkItem?
    private var startedAt: Date?
    private var phase: Phase = .preparing

    private var reduceMotion: Bool {
        NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
    }

    // Exposed so the test harness can assert the focus rules from outside.
    var isKeyOrMain: Bool { panel.isKeyWindow || panel.isMainWindow }
    var isVisible: Bool { panel.isVisible }

    /// Render the indicator to a PNG for visual review.
    ///
    /// macOS will not let a process capture the screen without Screen Recording
    /// permission, and that permission cannot be granted from a script. Drawing
    /// the real view hierarchy into a bitmap needs no permission and shows the
    /// actual layout, type and colour. The one thing it cannot show is the live
    /// blur, because the material composites against the desktop behind the
    /// window rather than into the bitmap, so a representative dark backdrop is
    /// painted underneath first.
    @discardableResult
    func writeSnapshot(to path: String) -> Bool {
        guard let content = panel.contentView else { return false }
        content.layoutSubtreeIfNeeded()
        let bounds = content.bounds
        guard let bitmap = content.bitmapImageRepForCachingDisplay(in: bounds) else { return false }
        content.cacheDisplay(in: bounds, to: bitmap)

        let composed = NSImage(size: bounds.size)
        composed.lockFocus()
        let rounded = NSBezierPath(roundedRect: bounds, xRadius: 16, yRadius: 16)
        NSColor(calibratedWhite: 0.13, alpha: 1).setFill()
        rounded.fill()
        bitmap.draw(in: bounds)
        NSColor.white.withAlphaComponent(0.10).setStroke()
        rounded.lineWidth = 1
        rounded.stroke()
        composed.unlockFocus()

        guard let data = composed.tiffRepresentation,
              let rep = NSBitmapImageRep(data: data),
              let png = rep.representation(using: .png, properties: [:]) else { return false }
        return (try? png.write(to: URL(fileURLWithPath: path))) != nil
    }

    init() {
        panel = PassiveHUDPanel(
            contentRect: NSRect(x: 0, y: 0, width: width, height: 64),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false)
        panel.level = .statusBar
        panel.isFloatingPanel = true
        panel.hidesOnDeactivate = false
        panel.ignoresMouseEvents = true          // never intercepts a click
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.setAccessibilityRole(.window)
        panel.setAccessibilityRoleDescription("Dictation status")

        buildBackground()
        buildBadge()
        buildLabels()
        buildConstraints()
    }

    // MARK: Construction

    private func buildBackground() {
        // .hudWindow stays dark in both appearances, which is what keeps the
        // indicator legible over an arbitrary application underneath it.
        background.material = .hudWindow
        background.blendingMode = .behindWindow
        background.state = .active
        background.wantsLayer = true
        background.layer?.cornerRadius = 16
        background.layer?.cornerCurve = .continuous
        background.layer?.masksToBounds = true
        // Depth from a hairline border rather than a heavier shadow.
        background.layer?.borderWidth = 1
        background.layer?.borderColor = HUDPalette.border.cgColor
        background.translatesAutoresizingMaskIntoConstraints = false
        // Racing green laid over the blur, opaque enough that the text keeps
        // its contrast whatever is underneath.
        tint.wantsLayer = true
        tint.layer?.backgroundColor = HUDPalette.surface
            .withAlphaComponent(HUDPalette.surfaceOpacity).cgColor
        tint.translatesAutoresizingMaskIntoConstraints = false
        background.addSubview(tint)
        panel.contentView = NSView()
        panel.contentView?.addSubview(background)
        NSLayoutConstraint.activate([
            background.topAnchor.constraint(equalTo: panel.contentView!.topAnchor),
            background.leadingAnchor.constraint(equalTo: panel.contentView!.leadingAnchor),
            background.trailingAnchor.constraint(equalTo: panel.contentView!.trailingAnchor),
            background.bottomAnchor.constraint(equalTo: panel.contentView!.bottomAnchor),
            tint.topAnchor.constraint(equalTo: background.topAnchor),
            tint.leadingAnchor.constraint(equalTo: background.leadingAnchor),
            tint.trailingAnchor.constraint(equalTo: background.trailingAnchor),
            tint.bottomAnchor.constraint(equalTo: background.bottomAnchor),
        ])
    }

    private func buildBadge() {
        badge.translatesAutoresizingMaskIntoConstraints = false
        badge.wantsLayer = true
        badge.layer?.cornerRadius = badgeSize / 2      // capsule: live status
        symbol.translatesAutoresizingMaskIntoConstraints = false
        symbol.contentTintColor = .white
        symbol.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 13, weight: .semibold)
        symbol.imageScaling = .scaleProportionallyUpOrDown
        badge.addSubview(symbol)
    }

    private func buildLabels() {
        titleLabel.translatesAutoresizingMaskIntoConstraints = false
        // Weight 500, not bold: authority through restraint, per the reference.
        titleLabel.font = .systemFont(ofSize: 13, weight: .medium)
        titleLabel.textColor = HUDPalette.text
        titleLabel.lineBreakMode = .byTruncatingTail
        titleLabel.maximumNumberOfLines = 1

        detailLabel.translatesAutoresizingMaskIntoConstraints = false
        detailLabel.font = .systemFont(ofSize: 11)
        detailLabel.textColor = HUDPalette.secondary
        detailLabel.lineBreakMode = .byWordWrapping
        // Three lines: a failure is one problem and one action, and two lines
        // at this width cut most of them off mid-sentence.
        detailLabel.maximumNumberOfLines = 3
        detailLabel.cell?.wraps = true
        detailLabel.preferredMaxLayoutWidth = width - insetX * 2 - badgeSize - 10

        // Monospaced digits are reserved for this one readout so the number does
        // not jitter as it counts and reads as an instrument, not as prose.
        elapsedLabel.translatesAutoresizingMaskIntoConstraints = false
        elapsedLabel.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        elapsedLabel.textColor = HUDPalette.secondary
        elapsedLabel.alignment = .right

        meter.translatesAutoresizingMaskIntoConstraints = false
        meter.barCount = meterBars
    }

    private func buildConstraints() {
        for view in [badge, titleLabel, detailLabel, elapsedLabel, meter] {
            background.addSubview(view)
        }
        heightConstraint = panel.contentView!.heightAnchor.constraint(equalToConstant: 64)

        NSLayoutConstraint.activate([
            heightConstraint,

            badge.leadingAnchor.constraint(equalTo: background.leadingAnchor, constant: insetX),
            badge.centerYAnchor.constraint(equalTo: background.centerYAnchor),
            badge.widthAnchor.constraint(equalToConstant: badgeSize),
            badge.heightAnchor.constraint(equalToConstant: badgeSize),
            symbol.centerXAnchor.constraint(equalTo: badge.centerXAnchor),
            symbol.centerYAnchor.constraint(equalTo: badge.centerYAnchor),
            symbol.widthAnchor.constraint(equalToConstant: 16),
            symbol.heightAnchor.constraint(equalToConstant: 16),

            titleLabel.leadingAnchor.constraint(equalTo: badge.trailingAnchor, constant: 10),
            titleLabel.topAnchor.constraint(equalTo: background.topAnchor, constant: 12),
            titleLabel.trailingAnchor.constraint(lessThanOrEqualTo: elapsedLabel.leadingAnchor,
                                                 constant: -8),

            elapsedLabel.trailingAnchor.constraint(equalTo: background.trailingAnchor,
                                                   constant: -insetX),
            elapsedLabel.firstBaselineAnchor.constraint(equalTo: titleLabel.firstBaselineAnchor),

            meter.leadingAnchor.constraint(equalTo: titleLabel.leadingAnchor),
            meter.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 5),
            meter.widthAnchor.constraint(equalToConstant: 40),
            meter.heightAnchor.constraint(equalToConstant: 12),

            detailLabel.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 2),
            detailLabel.trailingAnchor.constraint(equalTo: background.trailingAnchor,
                                                  constant: -insetX),
        ])
        // The detail line starts after the meter while listening and takes the
        // full width otherwise, so a failure sentence has room to be a sentence.
        detailLeadingWithMeter = detailLabel.leadingAnchor.constraint(
            equalTo: meter.trailingAnchor, constant: 8)
        detailLeadingPlain = detailLabel.leadingAnchor.constraint(
            equalTo: titleLabel.leadingAnchor)
        detailLeadingPlain.isActive = true
    }

    private var detailLeadingWithMeter: NSLayoutConstraint!
    private var detailLeadingPlain: NSLayoutConstraint!

    // MARK: States

    func showPreparing() {
        apply(.preparing, title: "Getting ready", detail: "Opening the microphone")
        elapsedLabel.stringValue = ""
        present(autoDismissAfter: nil)
    }

    func showRecording(stopHint: String, destination: String?) {
        startedAt = Date()
        let target = destination.map { "into \($0)" } ?? "no destination"
        apply(.listening,
              title: "Listening",
              detail: "\(target) · \(stopHint)",
              withMeter: true)
        updateElapsed()
        tick?.invalidate()
        tick = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            self?.updateElapsed()
        }
        present(autoDismissAfter: nil)
    }

    func showFinalizing(detail: String = "Finishing the transcript") {
        stopTicking()
        apply(.finalizing, title: "Writing it in", detail: detail)
        present(autoDismissAfter: nil)
    }

    /// `detail` completes the sentence the title starts, rather than repeating
    /// it: "Inserted" / "into TextEdit", not "Inserted" / "Inserted into TextEdit".
    func showSuccess(_ detail: String) {
        stopTicking()
        apply(.success, title: "Inserted", detail: detail)
        elapsedLabel.stringValue = ""
        present(autoDismissAfter: 1.6)
    }

    /// A failure is reported here and nowhere else. It must not become a window
    /// that takes focus, because the whole point of the app is not to.
    func showFailure(_ message: String) {
        stopTicking()
        apply(.failure, title: "Not inserted", detail: message)
        elapsedLabel.stringValue = ""
        // Long enough to read it, at about 15 characters a second, and never
        // less than the old 5.5 s. The menu keeps the message after this.
        present(autoDismissAfter: max(5.5, min(12, Double(message.count) / 15)))
    }

    /// Something in the background did not work, under its own title rather
    /// than "Not inserted", which only describes dictation.
    func showProblem(_ title: String, _ detail: String) {
        stopTicking()
        apply(.failure, title: title, detail: detail)
        elapsedLabel.stringValue = ""
        present(autoDismissAfter: max(5.5, min(12, Double(detail.count) / 15)))
    }

    /// Something finished in the background that is worth a glance.
    func showNotice(_ title: String, _ detail: String) {
        stopTicking()
        apply(.success, title: title, detail: detail)
        elapsedLabel.stringValue = ""
        present(autoDismissAfter: 4)
    }

    /// The transcript did not go in, but it is on the clipboard. Two words and
    /// a key, nothing else: the full reason stays in the menu for anyone who
    /// wants it.
    func showNotInserted() {
        stopTicking()
        apply(.failure, title: "Not inserted", detail: "Press ⌘V to paste it.")
        elapsedLabel.stringValue = ""
        present(autoDismissAfter: 4)
    }

    func hide() {
        stopTicking()
        dismissal?.cancel()
        dismissal = nil
        guard panel.isVisible else { return }
        guard !reduceMotion else {
            panel.orderOut(nil)
            panel.alphaValue = 1
            return
        }
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.12
            context.timingFunction = CAMediaTimingFunction(name: .easeIn)
            panel.animator().alphaValue = 0
        } completionHandler: { [weak self] in
            self?.panel.orderOut(nil)
            self?.panel.alphaValue = 1
        }
    }

    /// Live input level, 0...1, from the dictation tap. Purely visual: it proves
    /// to the user that the microphone is hearing them, which a static red dot
    /// cannot do.
    func updateLevel(_ level: Float) {
        guard phase == .listening, !reduceMotion else { return }
        meter.push(level)
    }

    // MARK: Internals

    private func apply(_ phase: Phase, title: String, detail: String, withMeter: Bool = false) {
        self.phase = phase
        badge.layer?.backgroundColor = phase.tint.cgColor
        symbol.image = NSImage(systemSymbolName: phase.symbol, accessibilityDescription: title)
        titleLabel.stringValue = title
        detailLabel.stringValue = detail

        let showMeter = withMeter && !reduceMotion
        meter.isHidden = !showMeter
        detailLeadingWithMeter.isActive = showMeter
        detailLeadingPlain.isActive = !showMeter
        if showMeter { meter.reset() }

        // Voice Over reads one sentence rather than three fragments.
        panel.setAccessibilityLabel("SpeeGuru: \(title). \(detail)")
        resizeToFit()
    }

    /// Grow for a two-line message instead of truncating an explanation the user
    /// needs in order to act.
    private func resizeToFit() {
        detailLabel.preferredMaxLayoutWidth = width - insetX * 2 - badgeSize - 10
            - (meter.isHidden ? 0 : 60)
        background.layoutSubtreeIfNeeded()
        let detailHeight = detailLabel.intrinsicContentSize.height
        let target = max(64, 12 + titleLabel.intrinsicContentSize.height + 4 + detailHeight + 14)
        guard abs(target - heightConstraint.constant) > 0.5 else { return }
        heightConstraint.constant = target
        var frame = panel.frame
        frame.size = NSSize(width: width, height: target)
        panel.setFrame(frame, display: false)
        reposition()
    }

    private func updateElapsed() {
        guard let startedAt else { return }
        let elapsed = max(0, Int(Date().timeIntervalSince(startedAt)))
        elapsedLabel.stringValue = Self.elapsedText(elapsed)
    }

    static func elapsedText(_ seconds: Int) -> String {
        String(format: "%d:%02d", max(0, seconds) / 60, max(0, seconds) % 60)
    }

    private func stopTicking() {
        tick?.invalidate()
        tick = nil
        startedAt = nil
        meter.reset()
    }

    /// Order in without ever activating. `orderFrontRegardless` is the only
    /// showing call used anywhere in this file, deliberately: `makeKeyAndOrderFront`
    /// would pull the application forward and defeat the entire design.
    private func present(autoDismissAfter delay: TimeInterval?) {
        dismissal?.cancel()
        dismissal = nil
        reposition()

        if !panel.isVisible {
            if reduceMotion {
                panel.alphaValue = 1
                panel.orderFrontRegardless()
            } else {
                panel.alphaValue = 0
                panel.orderFrontRegardless()
                NSAnimationContext.runAnimationGroup { context in
                    context.duration = 0.14
                    context.timingFunction = CAMediaTimingFunction(name: .easeOut)
                    panel.animator().alphaValue = 1
                }
            }
        }

        guard let delay else { return }
        let item = DispatchWorkItem { [weak self] in self?.hide() }
        dismissal = item
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: item)
    }

    /// Top centre, just under the menu bar.
    ///
    /// Deliberately not bottom centre: message composers and chat inputs live at
    /// the bottom of a window, which is precisely the content this indicator
    /// must not cover. The top edge is also where macOS puts its own capture
    /// indicators, so the position already means "something is recording".
    private func reposition() {
        // NSScreen.main is the screen holding the window with keyboard focus,
        // which is where the user is actually working.
        let screen = NSScreen.main ?? NSScreen.screens.first
        guard let visible = screen?.visibleFrame else { return }
        let origin = NSPoint(x: visible.midX - panel.frame.width / 2,
                             y: visible.maxY - panel.frame.height - 10)
        panel.setFrameOrigin(origin)
    }
}

// MARK: - Level meter

/// A row of bars driven by microphone level, in beige.
///
/// Deliberately not a decorative waveform: the bars are a readout, and they are
/// hidden entirely under Reduce Motion, where the state word and glyph carry the
/// meaning on their own.
final class LevelMeter: NSView {
    var color = HUDPalette.meter { didSet { needsDisplay = true } }
    var barCount = 9 { didSet { levels = Array(repeating: 0, count: barCount) } }
    private var levels: [CGFloat] = Array(repeating: 0, count: 9)

    override var isFlipped: Bool { true }

    func push(_ level: Float) {
        levels.removeFirst()
        levels.append(CGFloat(max(0, min(1, level))))
        needsDisplay = true
    }

    func reset() {
        levels = Array(repeating: 0, count: barCount)
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        let spacing: CGFloat = 2
        let barWidth = (bounds.width - spacing * CGFloat(barCount - 1)) / CGFloat(barCount)
        guard barWidth > 0 else { return }
        for (index, level) in levels.enumerated() {
            // The resting bar has to be clearly taller than it is wide. At a
            // third of the height it came out roughly square and fully rounded,
            // so the row read as dots or a dashed rule - a placeholder, not a
            // meter that is listening and hearing nothing.
            let height = max(bounds.height * 0.6, level * bounds.height)
            let rect = NSRect(x: CGFloat(index) * (barWidth + spacing),
                              y: (bounds.height - height) / 2,
                              width: barWidth,
                              height: height)
            let alpha = 0.55 + 0.45 * level
            color.withAlphaComponent(alpha).setFill()
            NSBezierPath(roundedRect: rect, xRadius: barWidth / 2, yRadius: barWidth / 2).fill()
        }
    }
}
