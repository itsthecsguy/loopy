import SwiftUI
import UIKit

/// Shows the download until the model is on the phone, and the chat from then on.
struct ContentView: View {
    @ObservedObject var store: ModelStore
    @StateObject private var chat = Chat()
    @StateObject private var bridge = LoopyGlimmerBridge()
    @StateObject private var monitor = RunMonitor()
    @Environment(\.scenePhase) private var scene
    @State private var confirmDelete = false
    @State private var copied = false
    @State private var switchingModel = false

    private var working: Bool { switchingModel || store.isBusy || bridge.isWorking }
    private var needsDrafterAttach: Bool {
        store.drafterPhase == .ready
            && bridge.drafterEnabled
            && bridge.canTryDrafter
            && !bridge.telemetry.hasDrafter
            && !bridge.telemetry.drafterTooSlow
    }

    var body: some View {
        NavigationStack {
            Group {
                if store.phase == .ready {
                    ChatView(chat: chat, bridge: bridge, modelSubtitle: store.target.familyTitle, retry: load)
                } else {
                    SetupView(store: store)
                }
            }
            .disabled(switchingModel)
            .navigationTitle(store.target.navigationTitle)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) { menu }
                if store.phase == .ready {
                    ToolbarItem(placement: .topBarTrailing) {
                        Button("New chat", systemImage: "square.and.pencil") {
                            chat.clear()
                            bridge.newChat()
                            if needsDrafterAttach, bridge.state == .ready, scene == .active { load() }
                        }
                        .disabled(switchingModel || chat.messages.isEmpty || bridge.state == .replying)
                    }
                }
            }
        }
        .onChange(of: store.phase == .ready, initial: true) { _, ready in
            guard ready, bridge.state == .idle else { return }
            load()
        }
        .onChange(of: store.drafterPhase) { _, _ in
            // Attach the compact DFlash-2 drafter automatically once ready if idle with an empty
            // chat; if a reply or conversation is active, wait until New chat or the next idle empty state.
            attachDrafterIfIdle()
        }
        .onChange(of: working) { _, busy in UIApplication.shared.isIdleTimerDisabled = busy }
        .onChange(of: bridge.findingSetup) { track() }
        .onChange(of: bridge.state) { _, state in
            track()
            if state == .ready, store.phase == .ready {
                // Start downloading/preparing the compact drafter only after the target model has
                // finished loading, so packing it never competes with model load memory.
                store.ensureDrafter()
                attachDrafterIfIdle()
            }
            if state == .idle, scene == .active, store.phase == .ready { load() }
        }
        .onChange(of: scene) { _, phase in
            // iOS does not let apps use the GPU in the background.
            if phase == .background {
                bridge.enterBackground()
                chat.saveBeforeLeaving()
            } else {
                bridge.inBackground = false
            }
            track()
            if phase == .active, store.phase == .ready {
                if bridge.state == .idle {
                    load()
                } else {
                    attachDrafterIfIdle()
                }
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.protectedDataDidBecomeAvailableNotification)) { _ in
            chat.loadIfNeeded()
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.willTerminateNotification)) { _ in
            chat.saveNow()
            monitor.enter(nil)
        }
        .confirmationDialog("Delete \(store.target.title)?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Delete", role: .destructive) {
                bridge.unload(discardContext: true) {
                    store.deleteFiles()
                }
            }
        } message: {
            Text("To use \(store.target.title) again, you’ll need to download it. Other installed models and chats stay on your phone.")
        }
    }

    private func load() {
        if let crash = monitor.takeMemoryCrash(), !bridge.useLessMemory() {
            bridge.fail("The app closed last time \(crash).")
            return
        }
        monitor.enter(scene == .background ? nil : .loading)
        bridge.load(modelPath: store.modelURL.path, drafterPath: store.drafterPath)
    }

    private func attachDrafterIfIdle() {
        guard needsDrafterAttach, bridge.state == .ready, scene == .active, chat.messages.isEmpty else { return }
        load()
    }

    /// Tells the monitor what is running. Being closed in the background is normal and no crash.
    private func track() {
        switch bridge.state {
        case _ where scene == .background: monitor.enter(nil)
        case .loading: monitor.enter(bridge.findingSetup ? .trial : .loading)
        case .replying: monitor.enter(.replying)
        case .idle, .ready, .failed: monitor.enter(nil)
        }
    }

    private var drafterMenuTitle: String {
        switch store.drafterPhase {
        case .downloading(let p):
            return String(format: "Downloading fast drafter (%.0f%%)", min(max(p, 0), 1) * 100)
        case .preparing:
            return "Preparing fast drafter…"
        case .ready:
            if bridge.telemetry.hasDrafter {
                return "Disable fast drafter (DFlash-2)"
            }
            if bridge.telemetry.drafterTooSlow {
                return "Test fast drafter again (DFlash-2)"
            }
            if needsDrafterAttach {
                return "Attach fast drafter (DFlash-2)"
            }
            if bridge.drafterEnabled {
                return "Retry fast drafter (DFlash-2)"
            }
            return "Enable fast drafter (DFlash-2)"
        case .failed:
            return "Retry fast drafter download"
        case .idle:
            if let drafter = store.target.drafter {
                return "Download fast drafter (\(drafter.displaySize))"
            }
            return "Fast drafter unavailable"
        }
    }

    private var menu: some View {
        Menu {
            ForEach(store.target.otherTargets, id: \.self) { next in
                Button("Use \(next.title)", systemImage: "arrow.triangle.2.circlepath") {
                    guard !working, store.canSwitch else { return }
                    switchingModel = true
                    bridge.unload {
                        store.select(next)
                        switchingModel = false
                        copied = false
                    }
                }
                .disabled(working || !store.canSwitch)
            }
            if store.phase == .ready, store.target.drafter != nil {
                Button(drafterMenuTitle, systemImage: "bolt.fill") {
                    switch store.drafterPhase {
                    case .ready:
                        if bridge.telemetry.hasDrafter {
                            bridge.drafterEnabled = false
                            bridge.unload { load() }
                        } else if needsDrafterAttach {
                            bridge.unload { load() }
                        } else {
                            if bridge.telemetry.drafterTooSlow { bridge.forgetMemoryChoice() }
                            bridge.drafterEnabled = true
                            bridge.resetMemoryStep()
                            bridge.unload { load() }
                        }
                    case .idle, .failed:
                        store.ensureDrafter()
                    case .downloading, .preparing:
                        break
                    }
                }
                .disabled(bridge.isWorking || store.drafterPhase == .preparing)
            }
            Button(copied ? "Copied" : "Copy test report", systemImage: "doc.on.doc") {
                UIPasteboard.general.string = "Target: \(store.target.title) · \(store.target.fileName)\n" + monitor.report(
                    telemetry: bridge.telemetry,
                    state: bridge.state,
                    drafterStatus: store.drafterStatusDescription,
                    drafterEnabled: bridge.drafterEnabled)
                copied = true
            }
            Button("Delete \(store.target.title)", systemImage: "trash", role: .destructive) { confirmDelete = true }
                .disabled(working || !store.canSwitch)
        } label: {
            Image(systemName: "ellipsis.circle")
        }
        .accessibilityLabel("Menu")
        .onChange(of: bridge.state) { copied = false }
    }
}

struct SetupView: View {
    @ObservedObject var store: ModelStore

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("\(store.target.familyTitle) · \(store.target.title)").font(.title2.bold())
                switch store.phase {
                case .missing:
                    if store.target == .muse4b {
                        Text("Distilled 4B V3 reasoning model (4.0-bit Tied EXL3, ~1.9 GB). Stronger math, Python, Rust, and instruction accuracy with a 118 MB on-policy 3-layer DFlash-2 drafter.")
                    } else if store.target == .muse4bMini {
                        Text("Ultra-compact 4B reasoning model (2.07-bit EXL3, ~1.2 GB). Fits easily on any phone with a 118 MB 3-layer DFlash-2 drafter.")
                    } else if store.target == .muse17b {
                        Text("Pocket 1.7B reasoning model (Q4_K GGUF, ~1.0 GB). Built for maximum speed and lowest memory use with a 52 MB 2-layer DFlash-2 drafter.")
                    } else if store.target == .ora19 {
                        Text("Compact 1.9-bit EXL3 quantization of Muse Glimmer 1.5 30B (97.3% accuracy, 2.3 GB smaller — all 52 layers fit in 8 GB iPhone RAM alongside DFlash-2).")
                    } else if store.target == .wsp {
                        Text("This experimental IQ3 model uses weight-space programming to help Glimmer finish answers. It is based on the uncensored AtomicChat model. Answers may differ from Ora.")
                    }
                    Text(setupSummary)
                        .foregroundStyle(.secondary)
                    Text("Switch models anytime from the ••• menu. Your chats stay on this phone.")
                        .font(.footnote).foregroundStyle(.secondary)
                    bigButton(store.canResume ? "Resume download" : "Download model") { store.start() }
                case .downloading(let done, let rate):
                    progress(
                        "Downloading", Double(done) / Double(store.target.fileSize),
                        "\(ModelStore.gb(done)) of \(ModelStore.gb(store.target.fileSize))"
                            + (rate > 0 ? String(format: ", %.0f MB/s", rate / 1e6) : ""))
                    Text("This continues if you leave the app. Don't swipe it closed.")
                        .font(.footnote).foregroundStyle(.secondary)
                    Button("Pause") { store.pauseDownload() }
                case .verifying(let f):
                    progress("Checking the download", f, "Keep the app open.")
                case .preparing(let f):
                    progress("Optimizing model & freeing space", f, "Only needed once. Keep the app open.")
                case .failed(let message):
                    Text(message).foregroundStyle(.red)
                    bigButton("Try again") { store.start() }
                case .ready:
                    EmptyView()
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding()
        }
    }

    private var setupSummary: String {
        let base = "Download \(ModelStore.gb(store.target.fileSize)) over Wi-Fi. Setup needs \(ModelStore.gb(store.target.setupSize)) free and keeps about \(ModelStore.gb(store.target.retained))."
        guard let drafter = store.target.drafter else { return base }
        if drafter == .glimmer30B {
            return "\(base) Shares a \(drafter.displaySize) accelerator with other 30B models."
        }
        if drafter == .muse4BV4 || drafter == .muse4BV3 {
            return "\(base) Includes a \(drafter.displaySize) on-policy 3-layer fast drafter."
        }
        if drafter == .muse4BV2 {
            return "\(base) Includes a \(drafter.displaySize) 3-layer fast drafter."
        }
        return "\(base) Includes an optional \(drafter.displaySize) fast drafter."
    }

    private func bigButton(_ title: String, action: @escaping () -> Void) -> some View {
        Button(action: action) { Text(title).frame(maxWidth: .infinity) }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
    }

    private func progress(_ title: String, _ value: Double, _ detail: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            ProgressView(value: min(max(value, 0), 1)) { Text(title) }
            Text(detail).font(.footnote.monospacedDigit()).foregroundStyle(.secondary)
        }
    }
}
