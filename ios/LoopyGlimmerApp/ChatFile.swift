import Foundation

/// The saved conversation. One queue writes it, so saves never block the screen and an older one can never
/// replace a newer one. If saves pile up, only the newest is written.
final class ChatFile<Contents: Codable>: @unchecked Sendable {
    private let url: URL
    private let part: URL
    /// Not a low priority, because a new question is lost if the app is closed before this gets to run.
    private let queue = DispatchQueue(label: "com.loopy.chat-file", qos: .userInitiated)
    private let lock = NSLock()
    private var waiting: Contents?
    /// There is a file that could not be read. The next write moves it out of the way instead of replacing it.
    private var unreadable = false

    init(_ url: URL) {
        self.url = url
        part = url.appendingPathExtension("part")
    }

    /// Call before the first save.
    func load() -> Contents? {
        // A write that was cut off leaves a piece of the chat, which must not outlive the chat.
        let folder = url.deletingLastPathComponent()
        for name in (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        where name.hasPrefix(url.lastPathComponent + ".") {
            try? FileManager.default.removeItem(at: folder.appendingPathComponent(name))
        }
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        if let data = try? Data(contentsOf: url), let saved = try? JSONDecoder().decode(Contents.self, from: data) {
            return saved
        }
        queue.sync { unreadable = true }
        return nil
    }

    /// `written` runs on the main thread once this save, or a newer one, has been written or has failed.
    func save(_ contents: Contents, then written: (() -> Void)? = nil) {
        lock.withLock { waiting = contents }
        queue.async { [self] in
            write()
            if let written { DispatchQueue.main.async(execute: written) }
        }
    }

    /// Returns after everything is written. Only for the last moment before the app is closed.
    func flush() { queue.sync { write() } }

    /// Returns after the file is gone, so that a deleted chat cannot come back if the app is closed next. That
    /// can take as long as the write that is running now. Deleting works on a full disk too.
    func delete() {
        lock.withLock { waiting = nil }
        queue.sync {
            keepUnreadable()
            try? FileManager.default.removeItem(at: url)
        }
    }

    private func write() {
        let next = lock.withLock { () -> Contents? in
            defer { waiting = nil }
            return waiting
        }
        guard let next, let data = try? JSONEncoder().encode(next) else { return }
        // A whole new file takes the place of the old one, so a full disk or a kill leaves the old one as it was.
        // Always the same name, so that no more than one can be left behind.
        do {
            try data.write(to: part)
            let file = try FileHandle(forUpdating: part)
            try file.synchronize()
            try file.close()
            keepUnreadable()
            if rename(part.path, url.path) != 0 { try? FileManager.default.removeItem(at: part) }
        } catch {
            try? FileManager.default.removeItem(at: part)
        }
    }

    private func keepUnreadable() {
        guard unreadable else { return }
        unreadable = false
        _ = rename(url.path, url.deletingLastPathComponent().appendingPathComponent("chat-unreadable.json").path)
    }
}
