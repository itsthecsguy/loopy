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
                            bridge.newChat()
                        }
                        .disabled(chat.messages.isEmpty || bridge.state == .replying)
                    }
                }
            }
        }
        .onChange(of: store.phase == .ready, initial: true) { _, ready in
            guard ready, bridge.state == .idle else { return }
            if monitor.lastCrash == nil || bridge.useLessMemory() {
                load()
            } else {
                bridge.fail("The app closed last time \(monitor.lastCrash ?? "").")
            }
        }
        .onChange(of: working) { _, busy in UIApplication.shared.isIdleTimerDisabled = busy }
        .onChange(of: bridge.state) { _, state in
            track()
            if state == .idle, scene == .active, store.phase == .ready { load() }
        }
        .onChange(of: scene) { _, phase in
            // iOS does not let apps use the GPU in the background.
            bridge.inBackground = phase == .background
            if phase == .background {
                bridge.stop()
                chat.save()
            }
            track()
            // Loading does not survive a trip to the background either.
            if phase == .active, store.phase == .ready, bridge.state == .idle { load() }
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.willTerminateNotification)) { _ in
            monitor.enter(nil)
        }
        .confirmationDialog("Delete the model files?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Delete", role: .destructive) { bridge.unload { store.deleteFiles() } }
        } message: {
            Text("This frees about 18 GB. You will have to download the model again.")
        }
    }

    private func load() {
        monitor.enter("loading the model")
        bridge.load(modelPath: store.modelURL.path)
    }

    /// Tells the monitor what is running. Being closed in the background is normal and no crash.
    private func track() {
        switch bridge.state {
        case _ where scene == .background: monitor.enter(nil)
        case .loading: monitor.enter("loading the model")
        case .replying: monitor.enter("replying")
        case .idle, .ready, .failed: monitor.enter(nil)
        }
    }

    private var menu: some View {
        Menu {
            Button(copied ? "Copied" : "Copy test report", systemImage: "doc.on.doc") {
                UIPasteboard.general.string = monitor.report(telemetry: bridge.telemetry, state: bridge.state)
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
                    Text("Downloads 8.9 GB over Wi-Fi, then prepares a second copy on the phone. About 19 GB of free storage is needed.")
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
                    progress("Preparing the model", f, "Only needed once. Keep the app open.")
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
