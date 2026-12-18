// A picture of one window, taken with macOS's own picker: the cursor becomes a
// camera, one click on a window takes it, Esc cancels.
//
// Why the screencapture tool rather than a picker of our own: people already
// know it from Shift-Command-4, and it handles every display and Space. It runs
// under the Screen Recording permission that recording a call already needs.

import CoreMedia
import Foundation

/// Used on the main thread only.
final class WindowScreenshot {
    struct Uncaptured: LocalizedError {
        var errorDescription: String? { "macOS could not capture that window." }
    }

    private let executable: URL
    private var picker: Process?

    init(executable: URL = URL(fileURLWithPath: "/usr/sbin/screencapture")) {
        self.executable = executable
    }

    /// The picker is on screen, waiting for a click or Esc.
    var isOpen: Bool { picker != nil }

    /// Let the user click a window and save its picture to `file`. `completion`
    /// runs on main with the host time at which the picture was finished, nil
    /// when it was cancelled, or the error that kept the picker from opening
    /// or the clicked window from being captured.
    /// A second request while the picker is open is ignored, and says false.
    @discardableResult
    func take(to file: URL, completion: @escaping (Result<Double?, Error>) -> Void) -> Bool {
        guard picker == nil else { return false }
        let process = Process()
        process.executableURL = executable
        // Windows only; no shutter sound, which would be recorded with the
        // Mac's sound; no shadow around the window.
        process.arguments = ["-w", "-x", "-o", "-t", "png", file.path]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice
        let complaint = Pipe()
        process.standardError = complaint
        process.terminationHandler = { process in
            let finished = CMClockGetTime(CMClockGetHostTimeClock()).seconds
            // A line or two at most, so it cannot fill the pipe before the end.
            let said = String(decoding: complaint.fileHandleForReading.availableData, as: UTF8.self)
            // Esc ends it normally, only without a file.
            let ended = process.terminationReason == .exit && process.terminationStatus == 0
            DispatchQueue.main.async {
                self.picker = nil
                let size = (try? FileManager.default.attributesOfItem(atPath: file.path))?[.size] as? Int
                if ended, let size, size > 0 {
                    completion(.success(finished))
                } else {
                    try? FileManager.default.removeItem(at: file)
                    // The exit status does not tell Esc from a window that
                    // could not be captured; only the second is complained of.
                    completion(said.contains("could not create image")
                        ? .failure(Uncaptured()) : .success(nil))
                }
            }
        }
        do {
            try process.run()
            picker = process
        } catch {
            DispatchQueue.main.async { completion(.failure(error)) }
        }
        return true
    }

    /// Close the picker. Its request completes as cancelled.
    func cancel() { picker?.terminate() }
}
