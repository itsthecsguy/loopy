import Combine
import Foundation
import UIKit

struct GlimmerTelemetry {
    var deviceGiB: Double = 0
    var residentLayers = 0
    var streamedLayers = 0
    /// False when no matching .lpack was found, which means slower kernels.
    var packedWeights = false
    var loadSeconds: Double = 0
    var prefillTokS: Double = 0
    var decodeTokS: Double = 0
    var promptTokens = 0
    var cachedTokens = 0
    var generatedTokens = 0
}

/// Runs the engine on its own queue. Everything else here is used on the main thread.
final class LoopyGlimmerBridge: ObservableObject {
    enum State: Equatable {
        case idle, loading, ready, replying
        case failed(String)
    }

    struct Result {
        var tokS: Double?
        var note: String?
    }

    /// Shared with the C callback, which runs on the engine's queue.
    private final class CallbackBox {
        let onPiece: (String, Bool) -> Void
        private let lock = NSLock()
        private var stopped = false

        init(_ onPiece: @escaping (String, Bool) -> Void) { self.onPiece = onPiece }

        var cancelled: Bool {
            get { lock.withLock { stopped } }
            set { lock.withLock { stopped = newValue } }
        }
    }

    /// Layers to keep in memory, in the order they are tried. The rest are read from storage for every token,
    /// which is far slower, so later steps are only for phones where iOS does not allow more.
    private static let layerSteps: [Int32] = [52, 44, 36, 28]
    /// Thinking and answer together.
    private static let maxReplyTokens: UInt32 = 2048

    @Published private(set) var state: State = .idle
    private(set) var telemetry = GlimmerTelemetry()
    var inBackground = false

    var isWorking: Bool { state == .loading || state == .replying }

    private var handle: OpaquePointer?
    private var current: CallbackBox?
    private let queue = DispatchQueue(label: "com.loopy.glimmer.ios", qos: .userInitiated)
    private var observers: [NSObjectProtocol] = []

    /// Starts over with every new build, which may need less memory.
    private let stepKey = "layerStep.\(Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "")"
    private var step: Int {
        get { min(max(UserDefaults.standard.integer(forKey: stepKey), 0), Self.layerSteps.count - 1) }
        set { UserDefaults.standard.set(newValue, forKey: stepKey) }
    }

    init() {
        let center = NotificationCenter.default
        observers = [
            center.addObserver(forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: nil) {
                [weak self] _ in self?.handleMemoryWarning()
            },
            center.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: nil) {
                [weak self] _ in self?.syncThermalState()
            },
        ]
    }

    deinit {
        observers.forEach(NotificationCenter.default.removeObserver)
        if let h = handle { loopy_glimmer_destroy(h) }
    }

    // MARK: Loading

    /// Call after iOS closed the app. Returns false when there is nothing left to try.
    func useLessMemory() -> Bool {
        guard step + 1 < Self.layerSteps.count else { return false }
        step += 1
        return true
    }

    func fail(_ message: String) { state = .failed(message) }

    func load(modelPath: String) {
        guard !isWorking else { return }
        state = .loading
        let first = step
        queue.async { [self] in
            if let old = handle { loopy_glimmer_destroy(old) }
            handle = nil
            let start = Date()
            var error = ""
            var interrupted = false
            for step in first..<Self.layerSteps.count {
                switch create(modelPath: modelPath, layers: Self.layerSteps[step]) {
                case .success(let h):
                    handle = h
                    syncThermalState()
                    var stats = LoopyGlimmerStats()
                    loopy_glimmer_info(h, &stats)
                    DispatchQueue.main.async { [self] in
                        self.step = step
                        telemetry = GlimmerTelemetry(
                            deviceGiB: Double(stats.device_bytes) / Double(1 << 30),
                            residentLayers: Int(stats.n_resident_layers),
                            streamedLayers: Int(stats.n_streamed_layers),
                            packedWeights: stats.packed_weights != 0,
                            loadSeconds: Date().timeIntervalSince(start))
                        state = .ready
                    }
                    return
                case .failure(let e):
                    error = e.message
                }
                // The GPU is off limits in the background, which says nothing about memory.
                interrupted = DispatchQueue.main.sync { inBackground }
                if interrupted { break }
            }
            DispatchQueue.main.async { [self] in
                state = interrupted ? .idle : .failed("The model could not be loaded: \(error)")
            }
        }
    }

    private struct LoadError: Error { let message: String }

    private func create(modelPath: String, layers: Int32) -> Swift.Result<OpaquePointer, LoadError> {
        var cfg = loopy_glimmer_default_config()
        cfg.resident_layers_override = layers
        var err = [CChar](repeating: 0, count: 1024)
        // The .lpack files live next to the model. An empty string means "not set" to the C API.
        let packDir = (modelPath as NSString).deletingLastPathComponent
        let created: OpaquePointer? = packDir.withCString { packPtr in
            (Bundle.main.resourcePath ?? "").withCString { libPtr in
                cfg.pack_dir = packPtr
                cfg.metallib_dir = libPtr
                return loopy_glimmer_create(modelPath, nil, &cfg, &err, err.count)
            }
        }
        guard let h = created else { return .failure(LoadError(message: String(cString: err))) }
        // Reads the model into memory now instead of during the first reply.
        guard loopy_glimmer_warm_up(h, &err, err.count) == 0 else {
            loopy_glimmer_destroy(h)
            return .failure(LoadError(message: String(cString: err)))
        }
        return .success(h)
    }

    /// Frees the model, then calls `done`.
    func unload(then done: @escaping () -> Void) {
        stop()
        queue.async { [self] in
            if let h = handle { loopy_glimmer_destroy(h) }
            handle = nil
            DispatchQueue.main.async { [self] in
                telemetry = GlimmerTelemetry()
                state = .idle
                done()
            }
        }
    }

    // MARK: Chatting

    /// Answers the last of `turns`. `onPiece` gets new text and whether it belongs to the thinking.
    func reply(
        to turns: [(fromUser: Bool, text: String)],
        onPiece: @escaping (String, Bool) -> Void,
        onDone: @escaping (Result) -> Void
    ) {
        guard state == .ready else { return onDone(Result(note: "The model is not ready.")) }
        state = .replying
        let box = CallbackBox(onPiece)
        current = box

        queue.async { [self] in
            let texts = turns.map { strdup($0.text) }
            defer { texts.forEach { free($0) } }
            let messages = zip(turns, texts).map { LoopyChatMessage(from_user: $0.fromUser, text: $1) }
            var stats = LoopyGlimmerStats()
            var err = [CChar](repeating: 0, count: 1024)
            let rc = loopy_glimmer_chat(
                handle, messages, messages.count, Self.maxReplyTokens,
                { piece, isThinking, user -> Bool in
                    guard let piece, let user else { return true }
                    let box = Unmanaged<CallbackBox>.fromOpaque(user).takeUnretainedValue()
                    if box.cancelled { return false }
                    let text = String(cString: piece)
                    if !text.isEmpty { DispatchQueue.main.async { box.onPiece(text, isThinking) } }
                    return true
                },
                Unmanaged.passUnretained(box).toOpaque(), &stats, &err, err.count)

            DispatchQueue.main.async { [self] in
                current = nil
                state = .ready
                var result = Result()
                if rc == 0 {
                    telemetry.prefillTokS = stats.prefill_tok_s
                    telemetry.decodeTokS = stats.decode_tok_s
                    telemetry.promptTokens = Int(stats.prompt_tokens)
                    telemetry.cachedTokens = Int(stats.cached_tokens)
                    telemetry.generatedTokens = Int(stats.generated_tokens)
                    if stats.generated_tokens > 1 { result.tokS = stats.decode_tok_s }
                    if stats.finish_reason == 1 { result.note = "Stopped at the length limit." }
                    if stats.finish_reason == 2 { result.note = "Stopped." }
                } else if rc == -5 {
                    result.note = "That message is too long for the model."
                } else if box.cancelled {
                    // Leaving the app takes the GPU away in the middle of a step.
                    result.note = "Stopped."
                } else {
                    result.note = "Something went wrong: \(String(cString: err))"
                }
                onDone(result)
            }
        }
    }

    func stop() { current?.cancelled = true }

    func newChat() {
        queue.async { [self] in
            if let h = handle { loopy_glimmer_reset(h) }
        }
    }

    // MARK: Phone state

    private func handleMemoryWarning() {
        queue.async { [weak self] in
            guard let h = self?.handle else { return }
            loopy_glimmer_memory_warning(h)
        }
    }

    private func syncThermalState() {
        let level: UInt32
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: level = 0
        case .fair: level = 1
        case .serious: level = 2
        case .critical: level = 3
        @unknown default: level = 1
        }
        queue.async { [weak self] in
            guard let h = self?.handle else { return }
            loopy_glimmer_set_thermal_state(h, level)
        }
    }
}
