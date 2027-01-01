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
    /// Why a reply is missing, cut short or unavailable after relaunch.
    var note: String?

    /// The app stopped the reply, not the reader, so the chat offers to continue it.
    var cutOff: Bool { note == "Paused in background." || note == Self.closedNote }
    static let closedNote = "The app closed before this answer was finished."
}

/// The reply that is being written. Only its own row watches it, so a new piece of text does not rebuild the
/// rest of the conversation.
@MainActor final class LiveReply: ObservableObject {
    /// For the rows of finished messages.
    static let none = LiveReply()
    @Published fileprivate(set) var message: Message?
}

/// The conversation on screen. It is saved on the phone, because iOS often closes an app this large in the
/// background.
@MainActor final class Chat: ObservableObject {
    /// Always up to date, but not @Published: the text of a growing reply is announced by `live` alone.
    private(set) var messages: [Message] = []
    let live = LiveReply()

    private let file = ChatFile<[Message]>(FileManager.default
        .urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("chat.json"))
    /// The reply being written and when it was last saved.
    private var writing: (id: UUID, saved: Date)?
    private var extraTime = UIBackgroundTaskIdentifier.invalid
    private var saves = 0

    @Published private var loaded = false

    init() {
        if UIApplication.shared.isProtectedDataAvailable { loadIfNeeded() }
    }

    /// A protected or unreadable chat must not be mistaken for an empty conversation. If
    /// someone has already started typing in this session, keep the two histories separate.
    func loadIfNeeded() {
        guard !loaded, messages.isEmpty else { return }
        do {
            let saved = try file.loadIfReadable() ?? []
            messages = saved
        } catch {
            return
        }
        loaded = true
        // The app may have been closed between the two parts of `New chat`.
        if messages.isEmpty { ContextFile.delete() }
    }

    @discardableResult
    func send(_ text: String, with bridge: LoopyGlimmerBridge) -> UUID {
        objectWillChange.send()
        let userMessage = Message(fromUser: true, text: text)
        messages.append(userMessage)
        let turns = messages.filter { !$0.text.isEmpty }.map { (fromUser: $0.fromUser, text: $0.text) }
        let reply = Message(fromUser: false, note: loaded ? nil : "The saved chat is unavailable. This conversation won’t be saved.")
        endExtraTime()
        writing = (reply.id, Date())
        messages.append(reply)
        live.message = reply
        save()
        bridge.reply(to: turns, useContext: loaded) { [weak self] piece, isThinking in
            self?.update(reply.id) { m in
                if isThinking { m.thinking += piece } else { m.text += piece }
            }
            self?.saveIfDue()
        } onDone: { [weak self] result in
            self?.objectWillChange.send()
            self?.update(reply.id) { m in
                m.tokS = result.tokS
                m.specTokPerStep = result.specTokPerStep
                m.note = result.note ?? m.note
            }
            self?.writing = nil
            self?.live.message = nil
            self?.save()
        }
        return userMessage.id
    }

    func clear() {
        objectWillChange.send()
        messages = []
        loaded = true
        writing = nil
        live.message = nil
        file.delete()
        endExtraTime()
    }

    func save() {
        guard loaded else { return }
        saves += 1
        let mine = saves
        // Once the last save is written and no reply is running, the time asked for in `saveBeforeLeaving` is
        // no longer needed.
        file.save(snapshot()) { [weak self] in
            if let self, mine == saves, writing == nil { endExtraTime() }
        }
    }

    /// Call when the app leaves the screen. Asks iOS to keep the app running until the reply has stopped and
    /// its last words are saved too.
    func saveBeforeLeaving() {
        guard loaded else { return }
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
        guard loaded else { return }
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
        if live.message?.id == id { live.message = messages[i] }
    }
}
