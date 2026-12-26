import Combine
import Foundation
import UIKit

struct Message: Identifiable, Codable, Equatable {
    var id = UUID()
    let fromUser: Bool
    var text = ""
    var thinking = ""
    var tokS: Double?
    var specTokPerStep: Double?
    /// Why a reply is missing or cut short.
    var note: String?

    /// The app stopped the reply, not the reader, so the chat offers to continue it.
    var cutOff: Bool { note == "Paused in background." || note == Self.closedNote }
    static let closedNote = "The app closed before this answer was finished."
}

/// The saved conversation. One queue writes it, so saves never block the screen and an older one can never
/// replace a newer one. If saves pile up, only the newest is written.
private final class ChatFile {
    private let url: URL
    /// Not a low priority, because a new question is lost if the app is closed before this gets to run.
    private let queue = DispatchQueue(label: "com.loopy.chat-file", qos: .userInitiated)
    private let lock = NSLock()
    private var waiting: [Message]?

    init(_ url: URL) { self.url = url }

    func load() -> [Message] {
        guard let data = try? Data(contentsOf: url) else { return [] }
        if let saved = try? JSONDecoder().decode([Message].self, from: data) { return saved }
        // Keep a file this version cannot read, because the next save would replace it.
        let aside = url.deletingLastPathComponent().appendingPathComponent("chat-unreadable.json")
        try? data.write(to: aside, options: .atomic)
        return []
    }

    /// `written` runs on the main thread once this save, or a newer one, has been written or has failed.
    func save(_ messages: [Message], then written: (() -> Void)? = nil) {
        lock.withLock { waiting = messages }
        queue.async { [self] in
            write()
            if let written { DispatchQueue.main.async(execute: written) }
        }
    }

    /// Returns after everything is written. Only for the last moment before the app is closed.
    func flush() { queue.sync { write() } }

    private func write() {
        let next = lock.withLock { () -> [Message]? in
            defer { waiting = nil }
            return waiting
        }
        guard let next, let data = try? JSONEncoder().encode(next) else { return }
        // Atomic, so a full disk or a kill leaves the previous file as it was.
        try? data.write(to: url, options: .atomic)
    }
}

/// The conversation on screen. It is saved on the phone, because iOS often closes an app this large in the
/// background.
final class Chat: ObservableObject {
    @Published private(set) var messages: [Message] = []

    private let file = ChatFile(FileManager.default
        .urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("chat.json"))
    /// The reply being written and when it was last saved.
    private var writing: (id: UUID, saved: Date)?
    private var extraTime = UIBackgroundTaskIdentifier.invalid

    init() {
        messages = file.load()
    }

    func send(_ text: String, with bridge: LoopyGlimmerBridge) {
        messages.append(Message(fromUser: true, text: text))
        let turns = messages.filter { !$0.text.isEmpty }.map { (fromUser: $0.fromUser, text: $0.text) }
        let reply = Message(fromUser: false)
        writing = (reply.id, Date())
        messages.append(reply)
        save()
        bridge.reply(to: turns) { [weak self] piece, isThinking in
            self?.update(reply.id) { m in
                if isThinking { m.thinking += piece } else { m.text += piece }
            }
            self?.saveIfDue()
        } onDone: { [weak self] result in
            self?.update(reply.id) { m in
                m.tokS = result.tokS
                m.specTokPerStep = result.specTokPerStep
                m.note = result.note
                self?.writing = nil
            }
            self?.save()
        }
    }

    func clear() {
        messages = []
        save()
    }

    func save() {
        // Once it is written, the time asked for in `saveBeforeLeaving` is no longer needed.
        file.save(snapshot(), then: writing == nil ? { [weak self] in self?.endExtraTime() } : nil)
    }

    /// Call when the app leaves the screen. Asks iOS to keep the app running until the reply has stopped and
    /// its last words are saved too.
    func saveBeforeLeaving() {
        if extraTime == .invalid {
            extraTime = UIApplication.shared.beginBackgroundTask { [weak self] in
                self?.saveNow()
                self?.endExtraTime()
            }
        }
        save()
    }

    /// Returns after the file is written.
    func saveNow() {
        file.save(snapshot())
        file.flush()
    }

    private func saveIfDue() {
        guard let last = writing?.saved, Date().timeIntervalSince(last) >= 5 else { return }
        writing?.saved = Date()
        save()
    }

    /// The conversation as it would look if the app were closed right now.
    private func snapshot() -> [Message] {
        var copy = messages
        if let id = writing?.id, let i = copy.lastIndex(where: { $0.id == id }) { copy[i].note = Message.closedNote }
        return copy
    }

    private func endExtraTime() {
        guard extraTime != .invalid else { return }
        UIApplication.shared.endBackgroundTask(extraTime)
        extraTime = .invalid
    }

    private func update(_ id: UUID, _ change: (inout Message) -> Void) {
        guard let i = messages.lastIndex(where: { $0.id == id }) else { return }
        change(&messages[i])
    }
}
