import SwiftUI
import UIKit

struct ContentView: View {
    @ObservedObject var store: ModelStore
    @StateObject private var bridge = LoopyGlimmerBridge()
    @StateObject private var monitor = RunMonitor()
    @State private var prompt = "Explain how a lock-free ring buffer works, then show a short example in Python."
    @State private var confirmDelete = false
    @State private var copied = false
    @FocusState private var editing: Bool

    private var working: Bool { store.isBusy || bridge.isLoading || bridge.isGenerating }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if let crash = monitor.lastCrash {
                        Label("The app closed last time \(crash).", systemImage: "exclamationmark.triangle")
                            .font(.footnote)
                            .foregroundStyle(.orange)
                    }
                    if bridge.isLoaded {
                        chat
                    } else {
                        setup
                    }
                }
                .padding()
            }
            .scrollDismissesKeyboard(.interactively)
            .navigationTitle("Loopy")
            .toolbar { menu }
        }
        .onChange(of: working) { _, busy in UIApplication.shared.isIdleTimerDisabled = busy }
        .onChange(of: bridge.isLoading) { _, on in monitor.enter(on ? "loading the model" : nil) }
        .onChange(of: bridge.isGenerating) { _, on in monitor.enter(on ? "generating" : nil) }
        .confirmationDialog("Delete the model files?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Delete", role: .destructive) { bridge.unload { store.deleteFiles() } }
        } message: {
            Text("This frees about 18 GB. You will have to download the model again.")
        }
    }

    private var menu: some View {
        Menu {
            Button(copied ? "Copied" : "Copy test report", systemImage: "doc.on.doc") {
                UIPasteboard.general.string = monitor.report(telemetry: bridge.telemetry, status: bridge.statusText)
                copied = true
            }
            Button("Delete model files", systemImage: "trash", role: .destructive) { confirmDelete = true }
                .disabled(working)
        } label: {
            Image(systemName: "ellipsis.circle")
        }
        .onChange(of: bridge.statusText) { copied = false }
    }

    // MARK: Before the model is loaded

    @ViewBuilder private var setup: some View {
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
            Text(bridge.statusText).foregroundStyle(.secondary)
            bigButton(bridge.isLoading ? "Loading…" : "Load model") {
                monitor.enter("loading the model")
                bridge.load(modelPath: store.modelURL.path)
            }
            .disabled(bridge.isLoading)
        }
        Text(String(format: "iOS memory limit for this app: %.1f GiB", monitor.limitGiB))
            .font(.footnote).foregroundStyle(.secondary)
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

    // MARK: Once it is loaded

    @ViewBuilder private var chat: some View {
        HStack(alignment: .top) {
            stat(String(format: "%.1f", bridge.liveTokS), "tok/s")
            stat(String(format: "%.2f", bridge.telemetry.deviceGiB), "GiB model")
            stat(String(format: "%.2f", monitor.freeGiB), "GiB free")
        }
        Text(bridge.statusText + (monitor.thermal == "nominal" ? "" : ", heat \(monitor.thermal)"))
            .font(.footnote).foregroundStyle(.secondary)

        TextField("Ask something", text: $prompt, axis: .vertical)
            .textFieldStyle(.roundedBorder)
            .lineLimit(2...5)
            .focused($editing)
        if bridge.isGenerating {
            bigButton("Stop") { bridge.stop() }
        } else {
            bigButton("Ask") {
                editing = false
                monitor.enter("generating")
                bridge.generate(prompt: prompt, maxTokens: 1024)
            }
            .disabled(prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }

        if !bridge.reasoningText.isEmpty {
            Text(bridge.reasoningText).font(.caption).foregroundStyle(.secondary)
        }
        Text(bridge.outputText).textSelection(.enabled)
    }

    private func stat(_ value: String, _ label: String) -> some View {
        VStack(alignment: .leading) {
            Text(value).font(.title.bold().monospacedDigit())
            Text(label).font(.caption).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
