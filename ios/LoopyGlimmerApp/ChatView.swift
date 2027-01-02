import SwiftUI
import UIKit

private enum ScrollAnchor: Hashable {
    case userTop(UUID)
    case bottom
}

struct ChatView: View {
    @ObservedObject var chat: Chat
    @ObservedObject var bridge: LoopyGlimmerBridge
    let target: ModelStore.Target
    let drafterPhase: ModelStore.DrafterPhase
    let showDrafterReadyBanner: Bool
    let onActivateDrafter: () -> Void
    let onOpenModels: () -> Void
    let retry: () -> Void

    @State private var draft = ""
    @State private var position = ScrollPosition(idType: UUID.self, edge: .bottom)
    @FocusState private var typing: Bool
    /// How many of the newest messages are in the list. Scrolling up near the oldest of them adds more.
    @State private var shown = Self.page
    /// Keeps the messages on screen in place while older ones are added above them.
    @State private var holding = false
    /// A finger, or the push it gave, is moving the list.
    @State private var moving = false
    @State private var userInteracting = false
    @State private var scrollState = ChatScrollState()
    @State private var viewportHeight: CGFloat = 0
    @State private var pinnedUserHeight: CGFloat = 0
    @State private var pinnedReplyHeaderHeight: CGFloat = 0
    @State private var pinnedReplyAnswerHeight: CGFloat = 0
    @State private var showTelemetry = false
    @State private var dismissedDrafterBanner = false

    private static let page = 60

    private var text: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }

    private var pinnedReplyID: UUID? {
        guard let userID = scrollState.pinnedUserID,
              let idx = chat.messages.lastIndex(where: { $0.id == userID }),
              idx + 1 < chat.messages.count else {
            return nil
        }
        return chat.messages[idx + 1].id
    }

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(chat.messages.suffix(shown)) { message in
                        MessageRow(
                            message: message,
                            live: message.id == chat.live.message?.id ? chat.live : .none,
                            canContinue: bridge.state == .ready
                                && message.id == chat.messages.last?.id
                                && message.cutOff,
                            isPinnedUser: message.id == scrollState.pinnedUserID,
                            isPinnedReply: message.id == pinnedReplyID,
                            onPinnedUserHeight: { pinnedUserHeight = $0 },
                            onPinnedReplyHeaderHeight: { pinnedReplyHeaderHeight = $0 },
                            onPinnedReplyAnswerHeight: { pinnedReplyAnswerHeight = $0 },
                            onContinue: {
                                sendText("Continue from where you left off.", proxy: proxy)
                            }
                        )
                    }

                    let spacerHeight = scrollState.trailingSpacerHeight(
                        viewportHeight: Double(viewportHeight),
                        activeTurnHeight: Double(pinnedUserHeight + pinnedReplyHeaderHeight + pinnedReplyAnswerHeight)
                    )
                    if spacerHeight > 0 {
                        Color.clear.frame(height: spacerHeight)
                    }

                    Color.clear
                        .frame(height: 1)
                        .id(ScrollAnchor.bottom)
                }
                .scrollTargetLayout(isEnabled: holding)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding([.horizontal, .top])
                .padding(.bottom, 12)
            }
            .defaultScrollAnchor(.bottom, for: .initialOffset)
            .defaultScrollAnchor(.top, for: .alignment)
            .defaultScrollAnchor(.top, for: .sizeChanges)
            .scrollPosition($position)
            .onScrollPhaseChange { _, phase, scroll in
                moving = phase != .idle
                userInteracting = phase == .interacting
                let g = scroll.geometry
                holding = shown < chat.messages.count && g.contentOffset.y < 2 * g.containerSize.height
                // Messages added while the list is moving would jump, and so would messages added in the same
                // update that turns `holding` on.
                if holding, phase == .idle { DispatchQueue.main.async { shown += Self.page } }
            }
            .onScrollGeometryChange(for: CGFloat.self) { $0.containerSize.height } action: { _, height in
                viewportHeight = height
            }
            .onScrollGeometryChange(for: Double.self) { g in
                Double(max(0, g.contentSize.height + g.contentInsets.bottom - (g.contentOffset.y + g.containerSize.height)))
            } action: { _, distance in
                scrollState.updateScrollGeometry(distanceFromBottom: distance, isUserDragging: userInteracting)
            }
            .onScrollGeometryChange(for: Bool.self) { $0.contentOffset.y <= 1 - $0.contentInsets.top } action: { _, atTop in
                // A tap on the status bar goes to the top without a scroll phase. It asks for the first message.
                guard atTop, !moving, shown < chat.messages.count else { return }
                holding = false
                shown = chat.messages.count
                position.scrollTo(edge: .top)
            }
            .scrollDismissesKeyboard(.interactively)
            .onChange(of: chat.messages.isEmpty) { _, isEmpty in
                if isEmpty {
                    scrollState.reset()
                    pinnedUserHeight = 0
                    pinnedReplyHeaderHeight = 0
                    pinnedReplyAnswerHeight = 0
                }
            }
            .onChange(of: chat.messages.last?.note) { _, note in
                if note == "Paused in background.", !scrollState.userDetached {
                    withAnimation(.easeOut(duration: 0.2)) {
                        proxy.scrollTo(ScrollAnchor.bottom, anchor: .bottom)
                    }
                }
            }
            .onChange(of: showDrafterReadyBanner) { _, ready in
                if !ready { dismissedDrafterBanner = false }
            }
            .overlay {
                if chat.messages.isEmpty {
                    VStack(spacing: 6) {
                        Text("How can I help?").font(.title2.bold())
                        Text("\(target.familyTitle) · 100% offline on \(DeviceCatalog.current.marketingName)")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 24)
                    }
                    .allowsHitTesting(false)
                }
            }
            .overlay(alignment: .bottom) {
                if scrollState.shouldShowJumpToLatest(hasMessages: !chat.messages.isEmpty) {
                    Button {
                        scrollState.didJumpToLatest()
                        withAnimation(.easeOut(duration: 0.2)) {
                            proxy.scrollTo(ScrollAnchor.bottom, anchor: .bottom)
                        }
                    } label: {
                        Label("Jump to latest", systemImage: "arrow.down")
                            .font(.caption.weight(.semibold))
                            .padding(.horizontal, 12)
                            .padding(.vertical, 7)
                            .background(.ultraThinMaterial, in: Capsule())
                            .overlay(Capsule().strokeBorder(Color.secondary.opacity(0.25), lineWidth: 0.75))
                            .shadow(color: .black.opacity(0.12), radius: 6, y: 2)
                    }
                    .buttonStyle(.plain)
                    .padding(.bottom, 10)
                    .accessibilityLabel("Jump to latest message")
                }
            }
            .safeAreaInset(edge: .top, spacing: 0) {
                VStack(spacing: 6) {
                    runtimeStatusCapsule
                    if showDrafterReadyBanner && !dismissedDrafterBanner {
                        drafterReadyBanner
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .frame(maxWidth: .infinity)
                .background(.bar)
            }
            .safeAreaInset(edge: .bottom) {
                VStack(spacing: 8) {
                    status
                    composer(proxy: proxy)
                }
                .padding(.horizontal)
                .padding(.vertical, 8)
                .background(.bar)
            }
            .sheet(isPresented: $showTelemetry) {
                RuntimeTelemetrySheet(
                    bridge: bridge,
                    target: target,
                    drafterPhase: drafterPhase,
                    showDrafterReadyBanner: showDrafterReadyBanner,
                    onActivateDrafter: {
                        showTelemetry = false
                        onActivateDrafter()
                    },
                    onOpenModels: {
                        showTelemetry = false
                        onOpenModels()
                    }
                )
            }
        }
    }

    private var thermalDotColor: Color {
        switch bridge.thermalLevel {
        case 3: return .red
        case 2: return .orange
        case 1: return .yellow
        default: return .green
        }
    }

    private var runtimeStatusCapsule: some View {
        Button {
            showTelemetry = true
        } label: {
            HStack(spacing: 6) {
                Circle()
                    .fill(thermalDotColor)
                    .frame(width: 7, height: 7)
                Text("Offline · \(DeviceCatalog.current.shortChip) · \(target.shortName) · \(bridge.residencySummary)")
                    .font(.caption2.weight(.medium))
                    .lineLimit(1)
                    .truncationMode(.tail)
                Image(systemName: "chevron.right")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(.secondary)
            }
            .foregroundStyle(.primary)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(Color.secondary.opacity(0.14), in: Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Offline runtime status on \(DeviceCatalog.current.marketingName)")
    }

    private var drafterReadyBanner: some View {
        HStack(spacing: 8) {
            Image(systemName: "bolt.fill")
                .font(.caption.weight(.semibold))
                .foregroundStyle(Color.accentColor)
            Text("Fast drafter ready")
                .font(.caption.weight(.medium))
            Spacer(minLength: 4)
            Button("Activate") {
                dismissedDrafterBanner = true
                onActivateDrafter()
            }
            .font(.caption.weight(.semibold))
            .buttonStyle(.borderedProminent)
            .controlSize(.mini)
            Button {
                dismissedDrafterBanner = true
            } label: {
                Image(systemName: "xmark")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Dismiss drafter banner")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(Color.accentColor.opacity(0.12), in: RoundedRectangle(cornerRadius: 12))
    }

    @ViewBuilder private var status: some View {
        switch bridge.state {
        case .idle, .loading:
            HStack(spacing: 8) {
                ProgressView()
                Text(bridge.findingSetup
                     ? "Finding the fastest setup for this \(DeviceCatalog.current.deviceNoun) (once)…"
                     : "Loading the model…")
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

    private var effortCapsule: some View {
        Menu {
            ForEach(EffortMode.allCases) { mode in
                Button {
                    bridge.effortMode = mode
                } label: {
                    if bridge.effortMode == mode {
                        Label("\(mode.title) — \(mode.summary)", systemImage: "checkmark")
                    } else {
                        Text("\(mode.title) — \(mode.summary)")
                    }
                }
            }
            if bridge.isEffortThermallyCapped {
                Divider()
                Text("Thermally capped to \(bridge.effectiveEffortMode.title) while \(DeviceCatalog.current.deviceNoun) is warm")
            }
        } label: {
            HStack(spacing: 4) {
                Image(systemName: bridge.isEffortThermallyCapped ? "thermometer.high" : "sparkles")
                    .font(.caption2.weight(.semibold))
                Text(bridge.effectiveEffortMode.title)
                    .font(.caption.weight(.semibold))
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 7)
            .background(
                bridge.isEffortThermallyCapped
                    ? Color.orange.opacity(0.18)
                    : Color.secondary.opacity(0.15),
                in: Capsule()
            )
            .foregroundStyle(bridge.isEffortThermallyCapped ? .orange : .primary)
        }
        .accessibilityLabel("Effort mode: \(bridge.effectiveEffortMode.title)")
    }

    private func composer(proxy: ScrollViewProxy) -> some View {
        HStack(alignment: .bottom, spacing: 8) {
            effortCapsule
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
                roundButton("arrow.up", "Send") {
                    sendText(text, proxy: proxy)
                }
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

    private func sendText(_ message: String, proxy: ScrollViewProxy) {
        guard !message.isEmpty else { return }
        typing = false
        draft = ""
        holding = false
        pinnedUserHeight = 0
        pinnedReplyHeaderHeight = 0
        pinnedReplyAnswerHeight = 0
        let sentID = chat.send(message, with: bridge)
        // Never reset `shown = Self.page`, which rips older history out mid-transition.
        if shown < chat.messages.count {
            shown = min(chat.messages.count, shown + 2)
        }
        scrollState.didSend(userMessageID: sentID)
        Task { @MainActor in
            await Task.yield()
            await Task.yield()
            withAnimation(.easeOut(duration: 0.22)) {
                proxy.scrollTo(ScrollAnchor.userTop(sentID), anchor: .top)
            }
        }
    }
}

private struct RuntimeTelemetrySheet: View {
    @ObservedObject var bridge: LoopyGlimmerBridge
    let target: ModelStore.Target
    let drafterPhase: ModelStore.DrafterPhase
    let showDrafterReadyBanner: Bool
    let onActivateDrafter: () -> Void
    let onOpenModels: () -> Void
    @Environment(\.dismiss) private var dismiss

    private var device: DeviceInfo { DeviceCatalog.current }

    private var drafterStatusLabel: String {
        if bridge.telemetry.hasDrafter { return "Active (DFlash-2)" }
        if bridge.telemetry.drafterTooSlow { return "Auto-disabled (slower here)" }
        switch drafterPhase {
        case .idle: return "Not downloaded"
        case .downloading(let p): return String(format: "Downloading %.0f%%", min(max(p, 0), 1) * 100)
        case .preparing: return "Preparing…"
        case .ready: return bridge.drafterEnabled ? "Ready to activate" : "Disabled"
        case .failed: return "Download failed"
        }
    }

    var body: some View {
        NavigationStack {
            List {
                Section("On-Device Runtime") {
                    LabeledContent("Mode", value: "100% Local & Offline")
                    LabeledContent("Device", value: device.marketingName)
                    LabeledContent("Chip", value: "\(device.chip) GPU")
                    LabeledContent("System", value: device.osLabel())
                }

                Section("Model & Memory") {
                    LabeledContent("Model", value: target.familyTitle)
                    LabeledContent("Residency", value: bridge.residencySummary)
                    if bridge.telemetry.deviceGiB > 0 {
                        LabeledContent("GPU RAM", value: String(format: "%.2f GiB", bridge.telemetry.deviceGiB))
                    }
                    LabeledContent("Available RAM", value: String(format: "%.2f GiB", RunMonitor.available()))
                    LabeledContent("Context Window", value: "\(target.defaultContextLength) tokens")
                    Button("Manage models…") {
                        onOpenModels()
                    }
                }

                Section("Performance & Thermals") {
                    if bridge.telemetry.decodeTokS > 0 {
                        LabeledContent("Decode Speed", value: String(format: "%.1f tok/s", bridge.telemetry.decodeTokS))
                    }
                    if bridge.telemetry.prefillTokS > 0 {
                        LabeledContent("Prefill Speed", value: String(format: "%.1f tok/s", bridge.telemetry.prefillTokS))
                    }
                    if bridge.telemetry.specTokPerStep > 1.2 {
                        LabeledContent("Speculation", value: String(format: "%.2f tok/step", bridge.telemetry.specTokPerStep))
                    }
                    if bridge.telemetry.loopTierCounts.reduce(0, +) > 0 {
                        LabeledContent("Loop Depth", value: String(format: "%.2f avg passes", bridge.telemetry.loopAvgPasses))
                    }
                    LabeledContent("Thermal State", value: ProcessInfo.processInfo.heat.capitalized)
                    LabeledContent(
                        "Effort Mode",
                        value: bridge.isEffortThermallyCapped
                            ? "\(bridge.effectiveEffortMode.title) (capped from \(bridge.effortMode.title))"
                            : bridge.effortMode.title
                    )
                    LabeledContent("Fast Drafter", value: drafterStatusLabel)
                    if showDrafterReadyBanner {
                        Button("Activate Fast Drafter (DFlash-2)") {
                            onActivateDrafter()
                        }
                    }
                }
            }
            .navigationTitle("Runtime Telemetry")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .presentationDetents([.medium, .large])
    }
}

/// One row of the conversation. Emits sections directly into the parent `LazyVStack` so long
/// expanded thoughts are virtualized lazily instead of allocating a single oversized backing store,
/// and only the row of the reply being written follows `live`.
private struct MessageRow: View {
    let message: Message
    @ObservedObject var live: LiveReply
    let canContinue: Bool
    let isPinnedUser: Bool
    let isPinnedReply: Bool
    let onPinnedUserHeight: (CGFloat) -> Void
    let onPinnedReplyHeaderHeight: (CGFloat) -> Void
    let onPinnedReplyAnswerHeight: (CGFloat) -> Void
    let onContinue: () -> Void
    @State private var showThinking = false

    var body: some View {
        let current = live.message ?? message
        let active = live.message != nil

        if current.fromUser {
            UserBubbleView(text: current.text)
                .equatable()
                // Inside the row, not between rows. The list loses its place when older messages are added
                // while its top edge is in a gap.
                .padding(.bottom, 24)
                .id(ScrollAnchor.userTop(current.id))
                .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { _, height in
                    if isPinnedUser { onPinnedUserHeight(height) }
                }
        } else {
            let hasThinking = current.thinking.hasVisibleContent
            let running = active && current.text.isEmpty
            let showThinkingHeader = running || hasThinking
            let showThinkingBody = showThinking && hasThinking
            let hasAnswer = !current.text.isEmpty
            let hasNote = current.note != nil
            let hasFooter = !active && hasAnswer
            let hasAfterThinking = hasAnswer || hasNote || hasFooter

            if showThinkingHeader {
                Button {
                    showThinking.toggle()
                } label: {
                    HStack(spacing: 6) {
                        if running { ProgressView().controlSize(.small) }
                        Text(running ? "Thinking…" : "Thoughts")
                        if hasThinking {
                            Image(systemName: "chevron.right").font(.caption2)
                                .rotationEffect(.degrees(showThinking ? 90 : 0))
                                .animation(.easeInOut(duration: 0.2), value: showThinking)
                        }
                    }
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .disabled(!hasThinking)
                .padding(.bottom, (showThinkingBody || hasAfterThinking) ? 10 : 24)
                .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { _, height in
                    if isPinnedReply { onPinnedReplyHeaderHeight(height) }
                }
            }

            if showThinkingBody {
                let chunks = current.thinking.thinkingChunks(trimTrailing: !active)
                let lineGap = UIFont.preferredFont(forTextStyle: .footnote).leading
                ForEach(Array(chunks.enumerated()), id: \.offset) { offset, chunk in
                    let isLast = offset == chunks.count - 1
                    ThinkingChunkView(
                        text: chunk.isEmpty ? " " : String(chunk),
                        selectable: !active
                    )
                    .equatable()
                    .padding(.bottom, isLast ? (hasAfterThinking ? 10 : 24) : lineGap)
                }
            }

            if hasAnswer {
                MessageAnswerView(text: current.text, active: active)
                    .equatable()
                    .padding(.bottom, (hasNote || hasFooter) ? 10 : 24)
                    .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { _, height in
                        if isPinnedReply { onPinnedReplyAnswerHeight(height) }
                    }
            }

            if let note = current.note {
                HStack(spacing: 10) {
                    Text(note).font(.footnote).foregroundStyle(.secondary)
                    if canContinue {
                        Button("Continue", action: onContinue)
                            .font(.footnote.weight(.medium))
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                    }
                }
                .padding(.bottom, hasFooter ? 10 : 24)
            }

            if hasFooter {
                MessageFooterView(
                    text: current.text,
                    tokS: current.tokS,
                    specTokPerStep: current.specTokPerStep
                )
                .equatable()
                .padding(.bottom, 24)
            }
        }
    }
}

private struct UserBubbleView: View, Equatable {
    let text: String

    var body: some View {
        Text(verbatim: text)
            .textSelection(.enabled)
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(Color.accentColor.opacity(0.2), in: RoundedRectangle(cornerRadius: 20))
            .frame(maxWidth: .infinity, alignment: .trailing)
            .padding(.leading, 48)
    }
}

private struct ThinkingChunkView: View, Equatable {
    let text: String
    /// Only enable text selection on finished, immutable chunks — never while streaming at 30 Hz.
    let selectable: Bool

    var body: some View {
        if selectable {
            Text(verbatim: text)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        } else {
            Text(verbatim: text)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

private struct MessageAnswerView: View, Equatable {
    let text: String
    let active: Bool

    var body: some View {
        // Incremental block-level Markdown during streaming keeps exact block heights
        // when the reply finishes, eliminating the end-of-reply reflow jump.
        MarkdownView(text, streaming: active)
            .equatable()
    }
}

private struct MessageFooterView: View, Equatable {
    let text: String
    let tokS: Double?
    let specTokPerStep: Double?

    var body: some View {
        HStack(spacing: 12) {
            Button("Copy", systemImage: "doc.on.doc") { UIPasteboard.general.string = text }
                .labelStyle(.iconOnly)
                .buttonStyle(.plain)
            if let tokS {
                if let spec = specTokPerStep, spec > 1.2 {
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
