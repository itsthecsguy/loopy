import Foundation

/// The engine queue polls for cancellation. Expiration and completion both run on the main
/// actor and belong to this save even if the bridge has already scheduled a newer one.
final class ContextSaveJob: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    var isStopped: Bool { lock.withLock { stopped } }
    func stop() { lock.withLock { stopped = true } }

    @MainActor var endBackgroundTask: (@MainActor () -> Void)?

    @MainActor func expire() {
        stop()
        finish()
    }

    @MainActor func finish() {
        let end = endBackgroundTask
        endBackgroundTask = nil
        end?()
    }
}
