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

    private var working: Bool { store.isBusy || bridge.isWorking }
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
                    ChatView(chat: chat, bridge: bridge, retry: load)
                } else {
                    SetupView(store: store)
                }
            }
            .navigationTitle("Loopy")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) { menu }
                if store.phase == .ready {
                    ToolbarItem(placement: .topBarTrailing) {
                        Button("New chat", systemImage: "square.and.pencil") {
                            chat.clear()
                            if needsDrafterAttach, bridge.state == .ready, scene == .active {
                                load()
                            } else {
                                bridge.newChat()
                            }
                        }
                        .disabled(chat.messages.isEmpty || bridge.state == .replying)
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
            bridge.inBackground = phase == .background
            if phase == .background {
                bridge.stop(reason: "Paused in background.")
                chat.save()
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
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.willTerminateNotification)) { _ in
            monitor.enter(nil)
        }
        .confirmationDialog("Delete the model files?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Delete", role: .destructive) { bridge.unload { store.deleteFiles() } }
        } message: {
            Text("This frees about 10 GB. You will have to download the model again.")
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
            return "Download fast drafter (0.9 GB)"
        }
    }

    private var menu: some View {
        Menu {
            if store.phase == .ready {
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
                UIPasteboard.general.string = monitor.report(
                    telemetry: bridge.telemetry,
                    state: bridge.state,
                    drafterStatus: store.drafterStatusDescription,
                    drafterEnabled: bridge.drafterEnabled)
                copied = true
            }
            Button("Delete model files", systemImage: "trash", role: .destructive) { confirmDelete = true }
                .disabled(working)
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
                Text("Muse Glimmer 1.5 30B").font(.title2.bold())
                switch store.phase {
                case .missing:
                    Text("Downloads 8.9 GB over Wi-Fi, converts it into a compact fast copy (~9.2 GB kept on your phone), and adds the 0.9 GB DFlash-2 accelerator.")
                        .foregroundStyle(.secondary)
                    bigButton(store.canResume ? "Resume download" : "Download model") { store.start() }
                case .downloading(let done, let rate):
                    progress(
                        "Downloading", Double(done) / Double(ModelStore.fileSize),
                        "\(ModelStore.gb(done)) of \(ModelStore.gb(ModelStore.fileSize))"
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
