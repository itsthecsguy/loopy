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

/// The conversation on screen. It is saved on the phone, because iOS often closes an app this large in the
/// background.
final class Chat: ObservableObject {
    @Published private(set) var messages: [Message] = []

    private let file = ChatFile<[Message]>(FileManager.default
        .urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("chat.json"))
    /// The reply being written and when it was last saved.
    private var writing: (id: UUID, saved: Date)?
    private var extraTime = UIBackgroundTaskIdentifier.invalid
    private var saves = 0

    init() {
        messages = file.load() ?? []
    }

    func send(_ text: String, with bridge: LoopyGlimmerBridge) {
        messages.append(Message(fromUser: true, text: text))
        let turns = messages.filter { !$0.text.isEmpty }.map { (fromUser: $0.fromUser, text: $0.text) }
        let reply = Message(fromUser: false)
        // The app is on screen again.
        endExtraTime()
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
        writing = nil
        file.delete()
    }

    func save() {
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
