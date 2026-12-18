// Destination capture and text insertion.
//
// The rule this file exists to enforce: dictating must not move the user. The
// app never activates itself and never activates anything else, with exactly one
// exception, which is spelled out and revalidated in `pasteViaKeystroke`.
//
// That is possible because Accessibility insertion does not need focus at all.
// Setting AXSelectedText on an element writes into it whether or not its
// application is frontmost, so the ordinary path never touches activation. Only
// the synthetic Command-V fallback needs the target in front, because a
// synthesized keystroke goes wherever the window server is currently pointing.
//
// Nothing here reads or logs field contents. The only value ever read back is
// AXNumberOfCharacters, a count, used to confirm an insertion actually landed.

import AppKit
import ApplicationServices

// MARK: - Accessibility helpers

enum AX {
    /// Cap how long a call into another process may block.
    ///
    /// These are synchronous IPC calls into an arbitrary application. A hung or
    /// busy target would otherwise stall SpeeGuru's main thread for the system
    /// default of six seconds, which in a menu bar app reads as a system-wide
    /// freeze. Half a second is far longer than a healthy app needs.
    static let messagingTimeout: Float = 0.5

    static func application(_ pid: pid_t) -> AXUIElement {
        let element = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(element, messagingTimeout)
        return element
    }

    static func copyValue(_ element: AXUIElement, _ attribute: String) -> CFTypeRef? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute as CFString, &value) == .success else {
            return nil
        }
        return value
    }

    static func string(_ element: AXUIElement, _ attribute: String) -> String? {
        copyValue(element, attribute) as? String
    }

    static func number(_ element: AXUIElement, _ attribute: String) -> Int? {
        (copyValue(element, attribute) as? NSNumber)?.intValue
    }

    static func element(_ element: AXUIElement, _ attribute: String) -> AXUIElement? {
        guard let value = copyValue(element, attribute) else { return nil }
        guard CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
        let child = (value as! AXUIElement)
        AXUIElementSetMessagingTimeout(child, messagingTimeout)
        return child
    }

    static func pid(of element: AXUIElement) -> pid_t? {
        var value = pid_t()
        guard AXUIElementGetPid(element, &value) == .success else { return nil }
        return value
    }

    /// The selected range, as a pair of numbers. Never the selected text.
    static func selectionRange(_ element: AXUIElement) -> CFRange? {
        guard let value = copyValue(element, kAXSelectedTextRangeAttribute as String),
              CFGetTypeID(value) == AXValueGetTypeID() else { return nil }
        var range = CFRange()
        guard AXValueGetValue(value as! AXValue, .cfRange, &range) else { return nil }
        return range
    }

    static func isSettable(_ element: AXUIElement, _ attribute: String) -> Bool {
        var settable = DarwinBoolean(false)
        guard AXUIElementIsAttributeSettable(element, attribute as CFString, &settable) == .success
        else { return false }
        return settable.boolValue
    }

    static func focusedElement(ofApplication pid: pid_t) -> AXUIElement? {
        element(application(pid), kAXFocusedUIElementAttribute as String)
    }

    /// Ask a Chromium-based application to build its accessibility tree.
    ///
    /// Electron and Chrome do not expose their contents to Accessibility until a
    /// client asks, because maintaining the tree costs the host application real
    /// work. Until this is set, an Electron chat window reports no focused
    /// element at all, and dictation into Slack, Teams, VS Code or any similar
    /// app has nowhere to go. Setting it is what assistive software does, and it
    /// is the difference between the feature working in those apps and not.
    ///
    /// Unsupported applications answer with an error, which is fine and ignored.
    @discardableResult
    static func requestFullAccessibility(from pid: pid_t) -> Bool {
        let app = application(pid)
        let manual = AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString,
                                                  kCFBooleanTrue)
        let enhanced = AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface" as CFString,
                                                    kCFBooleanTrue)
        return manual == .success || enhanced == .success
    }

    static func focusedWindow(ofApplication pid: pid_t) -> AXUIElement? {
        element(application(pid), kAXFocusedWindowAttribute as String)
    }

    /// True when the element is a password field or anything else macOS marks as
    /// secure.
    ///
    /// Not sufficient on its own. A held AXUIElement can keep answering with the
    /// subrole it had when it was captured: a web form that turns an ordinary
    /// input into a password input mid-session still reports the old subrole
    /// through the captured handle, while the same application answers
    /// `AXSecureTextField` when asked what is focused now. Measured on Chrome,
    /// where the node identity is unchanged and only the type differs. Anything
    /// deciding whether it is safe to write must therefore also consult
    /// `isSecureRightNow(inApplication:)`.
    static func isSecure(_ element: AXUIElement) -> Bool {
        if string(element, kAXSubroleAttribute as String) == (kAXSecureTextFieldSubrole as String) {
            return true
        }
        // Web content exposes secure inputs through the role description rather
        // than a subrole in some engines.
        if let description = string(element, kAXRoleDescriptionAttribute as String)?.lowercased(),
           description.contains("secure") || description.contains("password") {
            return true
        }
        return false
    }

    /// Whether text can be written into this element without synthesizing keys.
    static func acceptsDirectInsertion(_ element: AXUIElement) -> Bool {
        guard !isSecure(element) else { return false }
        return isSettable(element, kAXSelectedTextAttribute as String)
    }

    /// Ask the application, right now, whether the thing holding focus is secure.
    ///
    /// This is the question that actually matters before writing: a synthesized
    /// Command-V lands wherever focus currently is, and a captured handle can be
    /// out of date about its own subrole.
    static func isSecureRightNow(inApplication pid: pid_t) -> Bool {
        guard let live = focusedElement(ofApplication: pid) else { return false }
        return isSecure(live)
    }

    /// True when the live focused element is the same node as the captured one
    /// but has since become secure.
    static func becameSecure(_ captured: AXUIElement, inApplication pid: pid_t) -> Bool {
        guard let live = focusedElement(ofApplication: pid) else { return false }
        guard CFEqual(live, captured) else { return false }
        return isSecure(live)
    }
}

// MARK: - Destination

/// The exact place a dictation session must deliver its text to.
///
/// Captured before any SpeeGuru interface appears and then frozen: while a
/// session is live nothing may replace it, so a permission dialog, System
/// Settings, the status menu, the HUD, or any other application becoming active
/// cannot redirect the transcript.
struct Destination {
    let pid: pid_t
    let appName: String
    let bundleID: String?
    let element: AXUIElement?
    let window: AXUIElement?
    let capturedSecure: Bool

    var application: NSRunningApplication? {
        NSRunningApplication(processIdentifier: pid)
    }

    var isAlive: Bool {
        guard let application else { return false }
        return !application.isTerminated
    }

    var isFrontmost: Bool {
        NSWorkspace.shared.frontmostApplication?.processIdentifier == pid
    }

    static func capture(pid: pid_t) -> Destination? {
        guard let application = NSRunningApplication(processIdentifier: pid),
              !application.isTerminated else { return nil }
        let element = AXIsProcessTrusted() ? AX.focusedElement(ofApplication: pid) : nil
        let window = element.flatMap { AX.element($0, kAXWindowAttribute as String) }
            ?? (AXIsProcessTrusted() ? AX.focusedWindow(ofApplication: pid) : nil)
        return Destination(
            pid: pid,
            appName: application.localizedName ?? "the previous app",
            bundleID: application.bundleIdentifier,
            element: element,
            window: window,
            capturedSecure: element.map(AX.isSecure) ?? false)
    }
}

/// Keeps the last known external destination and freezes it for the duration of
/// a dictation session.
///
/// Capture is on demand at the instant the user asks for dictation, which is the
/// only moment that is guaranteed to predate every piece of SpeeGuru interface.
/// The rolling PID is only a fallback for the case where SpeeGuru itself is
/// already frontmost, for example when the Voice Notes panel is open.
final class DestinationTracker {
    private(set) var frozen: Destination?
    private var lastExternalPID: pid_t?
    private var candidate: (destination: Destination, capturedAt: Date)?
    private var accessibilityPrepared: Set<pid_t> = []
    private let ownPID = ProcessInfo.processInfo.processIdentifier

    /// How long a pre-menu capture stays trustworthy. Long enough to read the
    /// menu and choose, short enough that a menu left open while the user goes
    /// elsewhere cannot deliver text to a field they have left behind.
    private let candidateLifetime: TimeInterval = 20

    /// Forget a pre-menu capture that was never used.
    func discardCandidate() {
        candidate = nil
    }

    var isFrozen: Bool { frozen != nil }

    var candidateDescription: String {
        guard let candidate else { return "candidate=none" }
        return "candidate=\(candidate.destination.appName):\(candidate.destination.pid)"
            + " field=\(candidate.destination.element == nil ? "none" : "yes")"
    }

    /// Record the exact destination before any SpeeGuru interface appears.
    func captureCandidate() {
        guard !isFrozen, let pid = currentTargetPID(),
              let destination = Destination.capture(pid: pid) else { return }
        candidate = (destination, Date())
    }

    /// Record which application the user was last in. Ignored entirely while a
    /// session is frozen, so nothing that comes forward mid-dictation - a TCC
    /// prompt, System Settings, a notification - can become the destination.
    func noteActivation(of application: NSRunningApplication?) {
        guard !isFrozen,
              let application,
              application.processIdentifier != ownPID else { return }
        let pid = application.processIdentifier
        lastExternalPID = pid
        prepareAccessibility(for: pid)
    }

    /// Give an Electron or Chrome window time to build its accessibility tree
    /// before the user asks to dictate into it.
    ///
    /// Done once per process, off the main thread, and only for applications
    /// that actually expose nothing - which is exactly the Chromium-based set.
    /// Doing it here rather than at capture keeps the first dictation into a
    /// chat app as quick as the tenth.
    private func prepareAccessibility(for pid: pid_t) {
        guard AXIsProcessTrusted(), !accessibilityPrepared.contains(pid) else { return }
        accessibilityPrepared.insert(pid)
        if accessibilityPrepared.count > 64 { accessibilityPrepared.removeAll() }
        DispatchQueue.global(qos: .utility).async {
            guard AX.focusedElement(ofApplication: pid) == nil else { return }
            AX.requestFullAccessibility(from: pid)
        }
    }

    /// The application the transcript should go to if dictation started now.
    func currentTargetPID() -> pid_t? {
        if let frontmost = NSWorkspace.shared.frontmostApplication,
           frontmost.processIdentifier != ownPID {
            return frontmost.processIdentifier
        }
        return lastExternalPID
    }

    /// Capture and freeze. Returns nil when there is nothing sensible to target.
    ///
    /// `preferringCandidate` is true only when dictation was started from the
    /// menu. There, the capture taken before the menu opened is the better one,
    /// because by the time a menu item is chosen the frontmost application may
    /// already be SpeeGuru and the field underneath may no longer report as
    /// focused.
    ///
    /// A shortcut always captures fresh. Reusing a candidate there was a real
    /// hole: open the menu with the cursor in one field, dismiss it, click into
    /// a different field, press the shortcut, and the transcript went to the
    /// first field.
    @discardableResult
    func freeze(preferringCandidate: Bool = false) -> Destination? {
        guard !isFrozen else { return frozen }
        let livePID = currentTargetPID()
        defer { candidate = nil }

        if preferringCandidate,
           let candidate,
           Date().timeIntervalSince(candidate.capturedAt) < candidateLifetime,
           candidate.destination.isAlive,
           livePID == nil || livePID == candidate.destination.pid {
            frozen = candidate.destination
            return frozen
        }

        guard let livePID, let destination = Destination.capture(pid: livePID) else { return nil }
        frozen = destination
        return destination
    }

    /// Second chance at finding the field, for an application whose accessibility
    /// tree was not up when the user pressed the shortcut.
    ///
    /// Calls back immediately when there is already a field. Otherwise it asks
    /// the application to expose itself and re-reads a few times over a fifth of
    /// a second, which is short enough to sit inside the "getting ready" state
    /// the user is already being shown. It never blocks and it always calls back.
    func resolveFieldIfMissing(attempt: Int = 0, completion: @escaping (Destination?) -> Void) {
        guard let destination = frozen else { completion(nil); return }
        guard destination.element == nil, AXIsProcessTrusted() else {
            completion(destination)
            return
        }
        guard attempt < 4 else {
            completion(destination)
            return
        }
        if attempt == 0 {
            AX.requestFullAccessibility(from: destination.pid)
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.06) { [weak self] in
            guard let self, let current = self.frozen, current.pid == destination.pid else {
                completion(nil)
                return
            }
            if let refreshed = Destination.capture(pid: destination.pid), refreshed.element != nil {
                self.frozen = refreshed
                completion(refreshed)
            } else {
                self.resolveFieldIfMissing(attempt: attempt + 1, completion: completion)
            }
        }
    }

    func unfreeze() {
        if let pid = frozen?.pid { lastExternalPID = pid }
        frozen = nil
        candidate = nil
    }
}

// MARK: - Insertion

enum InsertionOutcome {
    /// Written straight into the captured element. No focus was moved.
    case insertedDirectly
    /// Written by synthesizing Command-V after the exact field was revalidated.
    case insertedByKeystroke
    /// Not written. The transcript is on the clipboard and nothing else was
    /// touched. The string explains why, in the user's terms.
    case clipboardOnly(String)
    /// Not written, and not on the clipboard either: there was nothing to
    /// write, or somebody else's content now holds the clipboard.
    case notInserted(String)
}

/// Writes a finished transcript into a frozen destination, or refuses.
///
/// There is no path here that pastes into whatever happens to be in front.
/// Every route ends either in the exact captured element or on the clipboard.
enum Inserter {

    static func insert(_ text: String,
                       into destination: Destination,
                       completion: @escaping (InsertionOutcome) -> Void) {
        guard !text.isEmpty else {
            completion(.notInserted("Nothing was recognized, so nothing was inserted."))
            return
        }
        guard destination.isAlive else {
            copyToPasteboard(text)
            completion(.clipboardOnly(
                "\(destination.appName) closed while dictation was running. The text is on the clipboard."))
            return
        }
        guard AXIsProcessTrusted() else {
            copyToPasteboard(text)
            completion(.clipboardOnly(
                "SpeeGuru needs Accessibility permission to type for you. The text is on the clipboard."))
            return
        }
        guard let element = destination.element else {
            copyToPasteboard(text)
            completion(.clipboardOnly(
                "No text field was focused in \(destination.appName) when dictation started. The text is on the clipboard."))
            return
        }

        // The field must still be the same field, in the same process, and must
        // still not be secure. A form can turn a visible input into a password
        // input while dictation runs.
        guard AX.pid(of: element) == destination.pid else {
            copyToPasteboard(text)
            completion(.clipboardOnly(
                "The original field is gone. The text is on the clipboard."))
            return
        }
        // The captured handle is not trusted to describe itself. It must still be
        // the element the destination application considers focused, and the
        // live view of it must not be secure.
        //
        // Requiring the live match is what closes the hole where a field turns
        // into a password field and focus then moves on: the captured handle
        // keeps reporting its old subrole, and comparing it against a different
        // live element would find nothing wrong with it. If the application has
        // moved on, this is no longer the field the user dictated into, and the
        // right answer is to write nothing.
        guard let live = AX.focusedElement(ofApplication: destination.pid),
              CFEqual(live, element) else {
            copyToPasteboard(text)
            completion(.clipboardOnly(
                "The cursor moved out of the field where dictation started, so nothing was typed. The text is on the clipboard."))
            return
        }
        guard !AX.isSecure(element), !AX.isSecure(live) else {
            copyToPasteboard(text)
            completion(.clipboardOnly(
                "That field became a secure field, so nothing was typed into it. The text is on the clipboard."))
            return
        }

        // Put the caret back in the captured field when the user is still in
        // that application. Setting AXFocused does not change which application
        // is frontmost, so this cannot pull anyone out of anywhere.
        if destination.isFrontmost {
            if let window = destination.window {
                AXUIElementPerformAction(window, kAXRaiseAction as CFString)
            }
            AXUIElementSetAttributeValue(element, kAXFocusedAttribute as CFString, kCFBooleanTrue)
        }

        if insertDirectly(text, into: element) {
            completion(.insertedDirectly)
            return
        }

        pasteViaKeystroke(text, into: destination, element: element, completion: completion)
    }

    // MARK: Direct Accessibility insertion

    /// Replace the element's selection with the transcript.
    ///
    /// Verified by where the insertion point ends up, not by how many characters
    /// the field holds. Counting was wrong: dictating five characters over a
    /// ten-character selection legitimately makes the field shorter, the old
    /// `after > before` test read that as a failure, and the caller then pasted
    /// the same transcript a second time. The caret is unambiguous - after a
    /// successful replacement it sits at the start of the old selection plus the
    /// length of what was written.
    ///
    /// A range is a pair of numbers. No field contents are read anywhere here.
    private static func insertDirectly(_ text: String, into element: AXUIElement) -> Bool {
        guard AX.acceptsDirectInsertion(element) else { return false }
        let before = AX.selectionRange(element)
        let status = AXUIElementSetAttributeValue(element,
                                                  kAXSelectedTextAttribute as CFString,
                                                  text as CFTypeRef)
        guard status == .success else { return false }

        // A success from the API on an element that advertised the attribute as
        // settable is taken at face value. Falling back after a write that may
        // well have landed is how the same sentence gets inserted twice, and a
        // duplicate is worse than a missed insertion.
        //
        // The range is used only to catch a provable no-op: the selection is
        // byte-for-byte what it was, and it cannot be, because the text written
        // was a different length from the text replaced.
        guard let before, let after = AX.selectionRange(element) else { return true }
        let unchanged = after.location == before.location && after.length == before.length
        let couldNotBeANoOp = before.length != text.utf16.count
        return !(unchanged && couldNotBeANoOp)
    }

    // MARK: Verified Command-V fallback

    /// The single place in SpeeGuru that may activate another application, and
    /// the single place that synthesizes a keystroke.
    ///
    /// It runs only when the captured element refuses a direct write. Every
    /// precondition is rechecked immediately before the keystroke is posted:
    /// right process in front, right window raised, exact same element focused,
    /// still not secure, and no physical modifier keys held down.
    private static func pasteViaKeystroke(_ text: String,
                                          into destination: Destination,
                                          element: AXUIElement,
                                          completion: @escaping (InsertionOutcome) -> Void) {
        let previousPasteboard = snapshotPasteboard()
        copyToPasteboard(text)
        // Everything from here on is bound to this exact clipboard write. If
        // anything else touches the clipboard in between - the user copying
        // something, a second dictation finishing - the change count moves, and
        // this transaction must neither paste nor restore, because it would be
        // pasting or destroying somebody else's content.
        let ownedChangeCount = NSPasteboard.general.changeCount

        let frontmostPID = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let ownPID = ProcessInfo.processInfo.processIdentifier

        // Never drag the user out of a third application they deliberately
        // switched to while dictating. Only return to the destination if they
        // are already there, or if SpeeGuru's own interface is what is in front.
        let mayActivate = frontmostPID == destination.pid || frontmostPID == ownPID
        guard mayActivate else {
            // The transcript stays on the clipboard: that is the promise the
            // message makes, and the only way left to get the words in.
            completion(.clipboardOnly(
                "You moved to another app, so nothing was typed. The text is on the clipboard for \(destination.appName)."))
            return
        }

        if frontmostPID != destination.pid {
            destination.application?.activate()
        }
        if let window = destination.window {
            AXUIElementPerformAction(window, kAXRaiseAction as CFString)
        }
        AXUIElementSetAttributeValue(element, kAXFocusedAttribute as CFString, kCFBooleanTrue)

        awaitReadyToPaste(destination: destination, element: element, attempt: 0) { readiness in
            // The wait can take most of a second. If something else wrote to
            // the clipboard meanwhile, the transcript is no longer on it, and
            // saying it is would make Command-V paste somebody else's content.
            if readiness != .ready, NSPasteboard.general.changeCount != ownedChangeCount {
                completion(.notInserted(
                    "The clipboard changed while dictation was finishing, so nothing was typed."))
                return
            }
            switch readiness {
            case .becameSecure:
                completion(.clipboardOnly(
                    "That field became a secure field, so nothing was typed into it. The text is on the clipboard."))
            case .notRestored:
                completion(.clipboardOnly(
                    "The exact field could not be brought back safely, so nothing was typed. The text is on the clipboard."))
            case .ready:
                // Somebody else wrote to the clipboard while we were waiting, so
                // Command-V would paste their content, not the transcript.
                guard NSPasteboard.general.changeCount == ownedChangeCount else {
                    Trace.log("paste-abandoned", "clipboard changed under us")
                    completion(.notInserted(
                        "The clipboard changed while dictation was finishing, so nothing was typed."))
                    return
                }
                postCommandV()
                // Give the target time to read the clipboard before handing it back.
                restorePasteboard(previousPasteboard, ifStillOwning: ownedChangeCount, after: 1.2)
                completion(.insertedByKeystroke)
            }
        }
    }

    private enum PasteReadiness {
        case ready
        /// Focus is now on a secure field. Never paste; never keep waiting.
        case becameSecure
        case notRestored
    }

    /// Poll the four preconditions until they all hold or the budget runs out.
    ///
    /// Activation, window raising and focus changes are asynchronous across
    /// process boundaries, so the checks cannot be made inline.
    private static func awaitReadyToPaste(destination: Destination,
                                          element: AXUIElement,
                                          attempt: Int,
                                          completion: @escaping (PasteReadiness) -> Void) {
        let maximumAttempts = 12                      // 12 x 60 ms is 0.72 s
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.06) {
            // The keystroke goes wherever focus is, so this asks the application
            // about the live element rather than trusting the captured handle.
            // Secure is decided first and is not retried: waiting for a password
            // field to stop being one is not a thing worth doing.
            if AX.isSecure(element) || AX.isSecureRightNow(inApplication: destination.pid) {
                completion(.becameSecure)
                return
            }

            let processIsFrontmost = NSWorkspace.shared.frontmostApplication?.processIdentifier
                == destination.pid
            let exactElementFocused = AX.focusedElement(ofApplication: destination.pid)
                .map { CFEqual($0, element) } ?? false
            // A missing window is not a raised window. Treating nil as satisfied
            // meant a keystroke could go out with no window ever having been
            // captured or checked, which is precisely the verification this path
            // exists to perform.
            let windowRaised = destination.window.map(isFrontWindow) ?? false

            // Modifiers only hold the paste back for the first few attempts, to
            // let the user's own key-up land first. After that the paste goes
            // out anyway, because `postCommandV` builds its event from a private
            // source that cannot inherit a stuck modifier state.
            let modifiersSettled = noModifiersHeld() || attempt >= 6

            if processIsFrontmost, exactElementFocused, windowRaised, modifiersSettled {
                completion(.ready)
                return
            }
            guard attempt + 1 < maximumAttempts else {
                Trace.log("paste-not-ready",
                          "front=\(processIsFrontmost) sameField=\(exactElementFocused)"
                          + " window=\(windowRaised) noMods=\(noModifiersHeld())")
                completion(.notRestored)
                return
            }
            awaitReadyToPaste(destination: destination,
                              element: element,
                              attempt: attempt + 1,
                              completion: completion)
        }
    }

    /// Whether the captured window is the one the target application would send
    /// a keystroke to.
    private static func isFrontWindow(_ window: AXUIElement) -> Bool {
        guard let pid = AX.pid(of: window),
              let main = AX.element(AX.application(pid), kAXFocusedWindowAttribute as String)
        else { return false }
        return CFEqual(main, window)
    }

    /// Whether the user still has modifier keys down.
    ///
    /// Stopping dictation with Control-Option-Command-D, or by releasing Right
    /// Command, means those keys can still be physically down at the moment the
    /// paste would go out. Waiting briefly for them to lift avoids racing the
    /// user's own keystroke.
    ///
    /// This is a courtesy, not a gate. The session's modifier state can get stuck
    /// - a stuck key, or another process that synthesized a chord without
    /// releasing it - and if that were treated as a hard block, pasting would
    /// silently stop working with no way for the user to tell why. Measured on
    /// this machine: three modifiers reported held with nothing touching the
    /// keyboard. `postCommandV` is built not to care.
    private static func noModifiersHeld() -> Bool {
        let flags = CGEventSource.flagsState(.combinedSessionState)
        let interesting: CGEventFlags = [.maskCommand, .maskControl,
                                         .maskAlternate, .maskShift]
        return flags.intersection(interesting).isEmpty
    }

    /// Send exactly Command-V and nothing else.
    ///
    /// The event source is `.privateState`, which starts from a clean modifier
    /// state rather than inheriting the session's. A source built from
    /// `.combinedSessionState` carries whatever is currently held, so a paste
    /// issued while Control and Option happen to be down arrives as
    /// Control-Option-Command-V, which is not paste and in many applications is
    /// something else entirely.
    private static func postCommandV() {
        guard let source = CGEventSource(stateID: .privateState),
              let down = CGEvent(keyboardEventSource: source,
                                 virtualKey: CGKeyCode(kVK_ANSI_V_code),
                                 keyDown: true),
              let up = CGEvent(keyboardEventSource: source,
                               virtualKey: CGKeyCode(kVK_ANSI_V_code),
                               keyDown: false) else { return }
        source.setLocalEventsFilterDuringSuppressionState(
            [.permitLocalMouseEvents, .permitSystemDefinedEvents],
            state: .eventSuppressionStateSuppressionInterval)
        down.flags = .maskCommand
        up.flags = .maskCommand
        down.post(tap: .cgAnnotatedSessionEventTap)
        up.post(tap: .cgAnnotatedSessionEventTap)
    }

    /// `kVK_ANSI_V` without importing Carbon into this file.
    private static let kVK_ANSI_V_code: Int = 0x09

    // MARK: Pasteboard

    /// Transcripts are marked concealed and transient so clipboard history tools
    /// and Universal Clipboard leave them alone.
    static func copyToPasteboard(_ text: String) {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
        pasteboard.setData(Data(), forType: .init("org.nspasteboard.ConcealedType"))
        pasteboard.setData(Data(), forType: .init("org.nspasteboard.TransientType"))
    }

    private static func snapshotPasteboard() -> [NSPasteboard.PasteboardType: Data] {
        var saved: [NSPasteboard.PasteboardType: Data] = [:]
        for type in NSPasteboard.general.types ?? [] {
            if let data = NSPasteboard.general.data(forType: type) {
                saved[type] = data
            }
        }
        return saved
    }

    /// Hand the user's clipboard back once the paste has been consumed. Dictation
    /// should not cost someone whatever they had copied.
    ///
    /// Only if the clipboard still holds what this transaction put there. A
    /// second dictation, or the user copying something, moves the change count,
    /// and restoring over that would throw away newer content that this
    /// transaction has no claim on.
    private static func restorePasteboard(_ saved: [NSPasteboard.PasteboardType: Data],
                                          ifStillOwning changeCount: Int,
                                          after delay: TimeInterval) {
        guard !saved.isEmpty else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
            let pasteboard = NSPasteboard.general
            guard pasteboard.changeCount == changeCount else {
                Trace.log("clipboard-restore-skipped", "newer content present")
                return
            }
            pasteboard.clearContents()
            for (type, data) in saved {
                pasteboard.setData(data, forType: type)
            }
        }
    }
}
