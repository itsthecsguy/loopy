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
}

/// The conversation on screen. It is saved on the phone, because iOS often closes an app this large in the
/// background.
final class Chat: ObservableObject {
    @Published private(set) var messages: [Message] = []

    private let file = FileManager.default
        .urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("chat.json")

    private var loaded = false

    @MainActor init() {
        if UIApplication.shared.isProtectedDataAvailable { loadIfNeeded() }
    }

    /// A protected or unreadable chat must not be mistaken for an empty conversation. If
    /// someone has already started typing in this session, keep the two histories separate.
    func loadIfNeeded() {
        guard !loaded, messages.isEmpty else { return }
        do {
            messages = try JSONDecoder().decode([Message].self, from: Data(contentsOf: file))
        } catch CocoaError.fileReadNoSuchFile {
            // First launch or a cleared chat.
        } catch {
            return
        }
        loaded = true
        // The app may have been closed between the two parts of `New chat`.
        if messages.isEmpty { ContextFile.delete() }
    }

    func send(_ text: String, with bridge: LoopyGlimmerBridge) {
        messages.append(Message(fromUser: true, text: text))
        let turns = messages.filter { !$0.text.isEmpty }.map { (fromUser: $0.fromUser, text: $0.text) }
        let reply = Message(fromUser: false, note: loaded ? nil : "The saved chat is unavailable. This conversation won’t be saved.")
        messages.append(reply)
        save()
        bridge.reply(to: turns, useContext: loaded) { [weak self] piece, isThinking in
            self?.update(reply.id) { m in
                if isThinking { m.thinking += piece } else { m.text += piece }
            }
        } onDone: { [weak self] result in
            self?.update(reply.id) { m in
                m.tokS = result.tokS
                m.specTokPerStep = result.specTokPerStep
                m.note = result.note ?? m.note
            }
            self?.save()
        }
    }

    func clear() {
        messages = []
        loaded = true
        // Clearing should also work when there is no space for an atomic replacement.
        _ = unlink(file.path)
    }

    func save() {
        guard loaded else { return }
        if let data = try? JSONEncoder().encode(messages) { try? data.write(to: file, options: .atomic) }
    }

    private func update(_ id: UUID, _ change: (inout Message) -> Void) {
        guard let i = messages.lastIndex(where: { $0.id == id }) else { return }
        change(&messages[i])
    }
}
