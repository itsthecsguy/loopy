import SwiftUI
import UIKit

struct ChatView: View {
    @ObservedObject var chat: Chat
    @ObservedObject var bridge: LoopyGlimmerBridge
    let retry: () -> Void
    @Environment(\.scenePhase) private var scene
    @State private var draft = ""
    @State private var longestDraft = 0
    @State private var position = ScrollPosition(edge: .bottom)
    @FocusState private var typing: Bool

    private var text: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }

    // Start only when someone is typing a follow-up. A paste can change which turns fit.
    private var composing: Bool {
        scene == .active && bridge.state == .ready && typing && draft.utf8.count <= 128
            && !text.isEmpty && chat.messages.count <= 1024
    }

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 24) {
                ForEach(chat.messages) { message in
                    MessageView(
                        message: message,
                        active: bridge.state == .replying && message.id == chat.messages.last?.id,
                        canContinue: bridge.state == .ready
                            && message.id == chat.messages.last?.id
                            && message.note == "Paused in background.",
                        onContinue: {
                            chat.send("Continue from where you left off.", with: bridge)
                            position.scrollTo(edge: .bottom)
                        }
                    )
                    .equatable()
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding()
            .padding(.bottom, 20)
        }
        .defaultScrollAnchor(.bottom)
        .defaultScrollAnchor(.top, for: .alignment)
        .scrollPosition($position)
        .scrollDismissesKeyboard(.interactively)
        .task(id: composing ? max(longestDraft, draft.utf8.count) : 0) {
            guard !Task.isCancelled else { return }
            guard composing, UIApplication.shared.applicationState == .active else {
                longestDraft = 0
                return bridge.cancelReadAhead()
            }
            // Replacing or erasing the same few characters must not keep extending the timer.
            longestDraft = draft.utf8.count
            bridge.draftEdited(chat.turns)
            do { try await Task.sleep(for: .seconds(2)) } catch { return }
            if !Task.isCancelled { bridge.cancelReadAhead() }
        }
        .onDisappear { bridge.cancelReadAhead() }
        .onChange(of: chat.messages.last?.note) { _, note in
            if note == "Paused in background." {
                position.scrollTo(edge: .bottom)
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
        position.scrollTo(edge: .bottom)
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
                    // Render plain Text while streaming so SwiftUI never re-runs regex Markdown
                    // parsing on every update; switch to full MarkdownView when finished.
                    if active {
                        Text(message.text).frame(maxWidth: .infinity, alignment: .leading)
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
