import AppKit

struct RuntimeHealth: Decodable {
    struct Check: Decodable {
        let id: String
        let label: String
        let ok: Bool
        let required: Bool
        let detail: String
        let action: String?
    }
    let ok: Bool
    let checks: [Check]
    let models: [String: Bool]
}

/// A first-run guide with the same controls as the menu. No permission prompts
/// or model downloads occur until the person chooses the corresponding action.
final class SetupWindow: NSWindowController {
    var onPermissions: (() -> Void)?
    var onRecordingPermissions: (() -> Void)?
    var onDownload: ((DictationLanguage) -> Void)?
    var onRefresh: (() -> Void)?
    private let runtime = NSTextField(wrappingLabelWithString: "Checking the app…")
    private let permission = NSTextField(wrappingLabelWithString: "")
    private let downloadState = NSTextField(wrappingLabelWithString: "")
    private let english = NSButton(title: "Download dictation model", target: nil, action: nil)
    private let romanian = NSButton(title: "Download Romanian model", target: nil, action: nil)

    init() {
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 460, height: 480),
                              styleMask: [.titled, .closable, .miniaturizable],
                              backing: .buffered, defer: false)
        window.title = "Set Up SpeeGuru"
        window.isReleasedWhenClosed = false
        super.init(window: window)
        let title = NSTextField(labelWithString: "Speech to text, on your Mac")
        title.font = .systemFont(ofSize: 19, weight: .semibold)
        let intro = NSTextField(wrappingLabelWithString:
            "Dictate into a text field, open a voice note, transcribe a file, or record a call. SpeeGuru works only when you ask it to.")
        let instructions = NSTextField(wrappingLabelWithString:
            "Use the waveform icon in the menu bar. Hold Right Command to dictate. Voice Notes and Transcribe Files are available from that menu.")
        let privacy = NSTextField(wrappingLabelWithString:
            "Model downloads need internet once. Local transcription stays on this Mac. Cloud transcription is off until you enable it. WhatsApp access needs Full Disk Access; it is optional.")
        for label in [intro, instructions, privacy, runtime, permission, downloadState] {
            label.font = .systemFont(ofSize: 12)
            label.maximumNumberOfLines = 0
            label.preferredMaxLayoutWidth = 412
            label.lineBreakMode = .byWordWrapping
        }
        privacy.textColor = .secondaryLabelColor
        downloadState.textColor = .secondaryLabelColor
        let dictation = NSButton(title: "Enable Dictation…", target: self, action: #selector(grantDictation))
        let recording = NSButton(title: "Enable Call Recording…", target: self, action: #selector(grantRecording))
        english.target = self; english.action = #selector(downloadEnglish)
        romanian.target = self; romanian.action = #selector(downloadRomanian)
        let refresh = NSButton(title: "Check Again", target: self, action: #selector(refresh))
        for button in [dictation, recording, english, romanian, refresh] { button.bezelStyle = .rounded }
        let grants = NSStackView(views: [dictation, recording])
        grants.orientation = .horizontal; grants.spacing = 10
        let models = NSStackView(views: [english, romanian])
        models.orientation = .vertical; models.alignment = .leading; models.spacing = 6
        let stack = NSStackView(views: [title, intro, runtime, permission, grants, models,
                                       downloadState, instructions, privacy, refresh])
        stack.orientation = .vertical; stack.alignment = .leading; stack.spacing = 12
        stack.translatesAutoresizingMaskIntoConstraints = false
        let content = NSView()
        content.addSubview(stack)
        window.contentView = content
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 24),
            stack.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -24),
            stack.topAnchor.constraint(equalTo: content.topAnchor, constant: 24),
            stack.bottomAnchor.constraint(lessThanOrEqualTo: content.bottomAnchor, constant: -24),
        ])
        // Content grows when a concrete repair is needed, with no clipped errors.
        window.contentMinSize = NSSize(width: 460, height: 480)
        window.center()
    }
    required init?(coder: NSCoder) { fatalError("not used") }

    func update(health: RuntimeHealth?, error: String?, permissions: String,
                download: (label: String, fraction: Double)?, message: String? = nil) {
        if let error {
            runtime.stringValue = "App check failed: \(error)"
        } else if let health {
            let failures = health.checks.filter { $0.required && !$0.ok }
            runtime.stringValue = failures.isEmpty ? "App components are ready." : failures.map {
                "\($0.label): \($0.action ?? $0.detail)"
            }.joined(separator: "\n")
            english.title = health.models["multilingual"] == true ? "Dictation model downloaded" : "Download dictation model"
            romanian.title = health.models["romanian"] == true ? "Romanian model downloaded" : "Download Romanian model"
        }
        permission.stringValue = permissions
        english.isEnabled = health?.ok == true && health?.models["multilingual"] != true && download == nil
        romanian.isEnabled = health?.ok == true && health?.models["romanian"] != true && download == nil
        downloadState.stringValue = download.map {
            "Downloading \($0.label): \(Int(min(1, max(0, $0.fraction)) * 100))%"
        } ?? message ?? "Download a model before going offline."
        window?.contentView?.layoutSubtreeIfNeeded()
        if let content = window?.contentView, let stack = content.subviews.first {
            let wanted = max(480, stack.fittingSize.height + 48)
            window?.setContentSize(NSSize(width: 460, height: wanted))
        }
    }
    func present() { showWindow(nil); NSApp.activate(ignoringOtherApps: true) }
    @objc private func grantDictation() { onPermissions?() }
    @objc private func grantRecording() { onRecordingPermissions?() }
    @objc private func downloadEnglish() { onDownload?(.english) }
    @objc private func downloadRomanian() { onDownload?(.romanian) }
    @objc private func refresh() { onRefresh?() }
}
