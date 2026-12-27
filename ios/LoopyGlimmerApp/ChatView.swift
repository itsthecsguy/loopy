import SwiftUI
import UIKit

struct ChatView: View {
    @ObservedObject var chat: Chat
    @ObservedObject var bridge: LoopyGlimmerBridge
    let retry: () -> Void
    @State private var draft = ""
    @State private var position = ScrollPosition(idType: UUID.self, edge: .bottom)
    @FocusState private var typing: Bool
    /// How many of the newest messages are in the list. Scrolling up near the oldest of them adds more.
    @State private var shown = Self.page
    /// Keeps the messages on screen in place while older ones are added above them. Only on near the top of a
    /// longer chat, because it also changes where the list rests at the bottom.
    @State private var holding = false
    /// A finger, or the push it gave, is moving the list.
    @State private var moving = false
    private static let page = 60

    private var text: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(chat.messages.suffix(shown)) { message in
                    MessageRow(
                        message: message,
                        live: message.id == chat.live.message?.id ? chat.live : .none,
                        canContinue: bridge.state == .ready
                            && message.id == chat.messages.last?.id
                            && message.note == "Paused in background.",
                        onContinue: {
                            chat.send("Continue from where you left off.", with: bridge)
                            scrollToBottom()
                        }
                    )
                    // Inside the row, not between rows. The list loses its place when older messages are added
                    // while its top edge is in a gap.
                    .padding(.bottom, 24)
                }
            }
            .scrollTargetLayout(isEnabled: holding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding([.horizontal, .top])
            .padding(.bottom, 12)
        }
        .defaultScrollAnchor(.bottom)
        .defaultScrollAnchor(.top, for: .alignment)
        .scrollPosition($position)
        .onScrollPhaseChange { _, phase, scroll in
            moving = phase != .idle
            let g = scroll.geometry
            holding = shown < chat.messages.count && g.contentOffset.y < 2 * g.containerSize.height
            // Messages added while the list is moving would jump, and so would messages added in the same
            // update that turns `holding` on.
            if holding, phase == .idle { DispatchQueue.main.async { shown += Self.page } }
        }
        .onScrollGeometryChange(for: Bool.self) { $0.contentOffset.y <= 1 - $0.contentInsets.top } action: { _, atTop in
            // A tap on the status bar goes to the top without a scroll phase. It asks for the first message.
            guard atTop, !moving, shown < chat.messages.count else { return }
            holding = false
            shown = chat.messages.count
            position.scrollTo(edge: .top)
        }
        .scrollDismissesKeyboard(.interactively)
        .onChange(of: chat.messages.last?.note) { _, note in
            if note == "Paused in background." {
                scrollToBottom()
            }
        }
        .overlay {
            if chat.messages.isEmpty {
                VStack(spacing: 6) {
                    Text("How can I help?").font(.title2.bold())
                    Text("Muse Glimmer 30B, running on your iPhone")
                        .font(.subheadline).foregroundStyle(.secondary)
                }
                .allowsHitTesting(false)
            }
        }
        .safeAreaInset(edge: .bottom) {
            VStack(spacing: 8) {
                status
                composer
            }
            .padding(.horizontal)
            .padding(.vertical, 8)
            .background(.bar)
        }
    }

    @ViewBuilder private var status: some View {
        switch bridge.state {
        case .idle, .loading:
            HStack(spacing: 8) {
                ProgressView()
                Text(bridge.findingSetup ? "Finding the fastest setup for this iPhone (once)…" : "Loading the model…")
                    .font(.footnote).foregroundStyle(.secondary)
            }
        case .failed(let message):
            VStack(spacing: 8) {
                Text(message).font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
                Button("Try again", action: retry).buttonStyle(.bordered)
            }
        case .ready, .replying:
            EmptyView()
        }
    }

    private var composer: some View {
        HStack(alignment: .bottom, spacing: 8) {
            TextField("Message", text: $draft, axis: .vertical)
                .lineLimit(1...6)
                .focused($typing)
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(Color.secondary.opacity(0.15), in: RoundedRectangle(cornerRadius: 20))
            if bridge.state == .replying {
                Button {
                    bridge.stop()
                } label: {
                    if bridge.stopping {
                        ProgressView().controlSize(.small).frame(width: 26, height: 26)
                    } else {
                        Image(systemName: "stop.fill").font(.body.bold()).frame(width: 26, height: 26)
                    }
                }
                .buttonStyle(.borderedProminent)
                .buttonBorderShape(.circle)
                .disabled(bridge.stopping)
                .accessibilityLabel(bridge.stopping ? "Stopping" : "Stop replying")
            } else {
                roundButton("arrow.up", "Send", action: send)
                    .disabled(text.isEmpty || bridge.state != .ready)
            }
        }
    }

    private func roundButton(_ icon: String, _ label: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon).font(.body.bold()).frame(width: 26, height: 26)
        }
        .buttonStyle(.borderedProminent)
        .buttonBorderShape(.circle)
        .accessibilityLabel(label)
    }

    private func send() {
        let message = text
        draft = ""
        chat.send(message, with: bridge)
        scrollToBottom()
    }

    private func scrollToBottom() {
        holding = false
        shown = Self.page
        position.scrollTo(edge: .bottom)
    }
}

/// One row of the conversation. The row of the reply being written follows `live`.
private struct MessageRow: View {
    let message: Message
    @ObservedObject var live: LiveReply
    let canContinue: Bool
    let onContinue: () -> Void

    var body: some View {
        MessageView(
            message: live.message ?? message, active: live.message != nil,
            canContinue: canContinue, onContinue: onContinue
        )
        .equatable()
    }
}

private struct MessageView: View, Equatable {
    let message: Message
    /// The reply is still being written.
    let active: Bool
    let canContinue: Bool
    let onContinue: () -> Void
    @State private var showThinking = false

    static func == (a: Self, b: Self) -> Bool {
        a.message == b.message && a.active == b.active && a.canContinue == b.canContinue
    }

    var body: some View {
        if message.fromUser {
            Text(message.text)
                .textSelection(.enabled)
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(Color.accentColor.opacity(0.2), in: RoundedRectangle(cornerRadius: 20))
                .frame(maxWidth: .infinity, alignment: .trailing)
                .padding(.leading, 48)
        } else {
            VStack(alignment: .leading, spacing: 10) {
                if active && message.text.isEmpty || !message.thinking.isEmpty { thinking }
                if !message.text.isEmpty {
                    // Render plain text while streaming so SwiftUI never re-runs regex Markdown
                    // parsing on every update; switch to full MarkdownView when finished.
                    if active {
                        StreamingText(text: message.text)
                    } else {
                        MarkdownView(message.text)
                    }
                }
                if let note = message.note {
                    HStack(spacing: 10) {
                        Text(note).font(.footnote).foregroundStyle(.secondary)
                        if canContinue {
                            Button("Continue", action: onContinue)
                                .font(.footnote.weight(.medium))
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                        }
                    }
                }
                if !active && !message.text.isEmpty { footer }
            }
        }
    }

    @ViewBuilder private var thinking: some View {
        let running = active && message.text.isEmpty
        Button {
            withAnimation { showThinking.toggle() }
        } label: {
            HStack(spacing: 6) {
                if running { ProgressView().controlSize(.small) }
                Text(running ? "Thinking…" : "Thoughts")
                if !message.thinking.isEmpty {
                    Image(systemName: "chevron.right").font(.caption2)
                        .rotationEffect(.degrees(showThinking ? 90 : 0))
                }
            }
            .font(.subheadline)
            .foregroundStyle(.secondary)
        }
        .buttonStyle(.plain)
        .disabled(message.thinking.isEmpty)
        if showThinking && !message.thinking.isEmpty {
            Text(message.thinking.trimmingCharacters(in: .whitespacesAndNewlines))
                .font(.footnote).foregroundStyle(.secondary).textSelection(.enabled)
        }
    }

    private var footer: some View {
        HStack(spacing: 12) {
            Button("Copy", systemImage: "doc.on.doc") { UIPasteboard.general.string = message.text }
                .labelStyle(.iconOnly)
                .buttonStyle(.plain)
            if let tokS = message.tokS {
                if let spec = message.specTokPerStep, spec > 1.2 {
                    Text(String(format: "%.1f tok/s · %.1f tok/step", tokS, spec))
                } else {
                    Text(String(format: "%.1f tok/s", tokS))
                }
            }
        }
        .font(.caption)
        .foregroundStyle(.secondary)
    }
}

/// Plain text that grows at the end. Each line is a view of its own, so an update draws only the last line
/// and not the whole answer again.
private struct StreamingText: View {
    let text: String

    var body: some View {
        let lines = text.textLines
        // The gap that one Text would leave between its lines.
        VStack(alignment: .leading, spacing: UIFont.preferredFont(forTextStyle: .body).leading) {
            ForEach(lines.indices, id: \.self) { i in
                Text(lines[i].isEmpty ? " " : String(lines[i])).accessibilityHidden(true)
            }
        }
        // Without its own geometry group, every line is drawn again whenever the text grows.
        .geometryGroup()
        .frame(maxWidth: .infinity, alignment: .leading)
        // One element with the whole text, as if it were one Text.
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(text)
        .accessibilityAddTraits(.isStaticText)
    }
}
