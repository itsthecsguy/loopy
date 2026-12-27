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
    /// As long as that fails, nothing is written.
    private var unreadable = false

    init(_ url: URL) {
        self.url = url
        part = url.appendingPathExtension("part")
    }

    /// Call before the first save.
    func load() -> Contents? {
        try? loadIfReadable()
    }

    /// Let the app distinguish a new chat from one that is locked or damaged.
    func loadIfReadable() throws -> Contents? {
        // A write that was cut off leaves a piece of the chat, which must not outlive the chat.
        let folder = url.deletingLastPathComponent()
        for name in (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? [] where isPiece(name) {
            removeFile(folder.appendingPathComponent(name))
        }
        do {
            let saved = try JSONDecoder().decode(Contents.self, from: Data(contentsOf: url))
            queue.sync { unreadable = false }
            return saved
        } catch CocoaError.fileReadNoSuchFile {
            return nil
        } catch {
            queue.sync { unreadable = true }
            throw error
        }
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
            // The write that was running may have failed and put its chat back.
            lock.withLock { waiting = nil }
            _ = keepUnreadable()
            // A lock during a previous write may have prevented cleanup of the partial file.
            removeFile(part)
            removeFile(url)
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
        if writePart(data) {
            if keepUnreadable(), rename(part.path, url.path) == 0 { return }
            removeFile(part)
        }
        // For the next write, unless there is a newer chat by then.
        lock.withLock { if waiting == nil { waiting = next } }
    }

    private func writePart(_ data: Data) -> Bool {
        removeFile(part)
        // Only into a file made here, never through a link or into a file that something else put there.
        let fd = open(part.path, O_WRONLY | O_CREAT | O_EXCL, 0o600)
        guard fd >= 0 else { return false }
        let file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do {
            try file.write(contentsOf: data)
            try file.synchronize()
            try file.close()
            return true
        } catch {
            removeFile(part)
            return false
        }
    }

    /// Whether a cut-off write leaves files with this name. Before `.part`, the app used Foundation's atomic
    /// write, which leaves `chat.json.sb-` with 8 hex digits, a dash and 6 letters or digits.
    private func isPiece(_ name: String) -> Bool {
        name == part.lastPathComponent
            || name.hasPrefix(url.lastPathComponent)
            && name.dropFirst(url.lastPathComponent.count).wholeMatch(of: #/\.sb-[0-9a-f]{8}-[A-Za-z0-9]{6}/#) != nil
    }

    /// Removes a plain file, but not a folder or a link.
    private func removeFile(_ file: URL) {
        var info = stat()
        if lstat(file.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG { unlink(file.path) }
    }

    /// Returns false if there is an unreadable file that could not be moved. It is then still in its place.
    private func keepUnreadable() -> Bool {
        guard unreadable else { return true }
        let aside = url.deletingLastPathComponent().appendingPathComponent("chat-unreadable.json")
        guard rename(url.path, aside.path) == 0 || errno == ENOENT else { return false }
        unreadable = false
        return true
    }
}
