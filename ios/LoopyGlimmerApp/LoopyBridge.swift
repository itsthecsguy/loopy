import Combine
import Foundation
import UIKit

public struct GlimmerTelemetry {
    public var deviceGiB: Double = 0
    public var residentLayers: Int = 0
    public var streamedLayers: Int = 0
    public var kvQ8: Bool = true
    public var headDiskRefine: Bool = true
    /// False when no matching .lpack was found, which means slower kernels.
    public var packedWeights: Bool = false
    public var prefillTokS: Double = 0
    public var decodeTokS: Double = 0
    public var generatedTokens: Int = 0
}

public final class LoopyGlimmerBridge: ObservableObject {
    /// Shared with the C callback, which runs on the engine's queue.
    private final class CallbackBox {
        weak var owner: LoopyGlimmerBridge?
        let lock = NSLock()
        private var stopped = false
        // Main thread only.
        var firstPiece: Date?
        var pieces = 0

        init(_ owner: LoopyGlimmerBridge) { self.owner = owner }

        var cancelled: Bool {
            get { lock.withLock { stopped } }
            set { lock.withLock { stopped = newValue } }
        }
    }

    private var handle: OpaquePointer?
    private var current: CallbackBox?
    private let queue = DispatchQueue(label: "com.loopy.glimmer.ios", qos: .userInitiated)
    private var memoryObserver: NSObjectProtocol?
    private var thermalObserver: NSObjectProtocol?

    @Published public var isLoaded = false
    @Published public var isLoading = false
    @Published public var isGenerating = false
    /// Speed of the reply so far, then the engine's own figure once it is done.
    @Published public var liveTokS: Double = 0
    @Published public var outputText = ""
    @Published public var reasoningText = ""
    @Published public var statusText = "Ready to load"
    @Published public var telemetry = GlimmerTelemetry()
    @Published public var availableGiB: Double = Double(loopy_ios_available_memory_bytes()) / Double(1 << 30)

    public init() {
        memoryObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.handleMemoryWarning()
        }
        thermalObserver = NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.syncThermalState()
        }
    }

    deinit {
        if let obs = memoryObserver { NotificationCenter.default.removeObserver(obs) }
        if let obs = thermalObserver { NotificationCenter.default.removeObserver(obs) }
        if let h = handle { loopy_glimmer_destroy(h) }
    }

    public func load(
        modelPath: String,
        drafterPath: String? = nil,
        ctxLen: UInt32 = 4096,
        kvQ8: Bool = true,
        headDiskRefine: Bool = true
    ) {
        guard !isLoading, !isGenerating else { return }
        isLoading = true
        statusText = "Loading Muse Glimmer 1.5..."
        let metallibDir = Bundle.main.resourcePath
        queue.async { [weak self] in
            guard let self else { return }
            if let old = self.handle {
                loopy_glimmer_destroy(old)
                self.handle = nil
            }
            var cfg = loopy_glimmer_default_config()
            cfg.ctx_len = ctxLen
            cfg.kv_q8 = kvQ8 ? 1 : 0
            cfg.head_disk_refine = headDiskRefine ? 1 : 0

            var errBuf = [CChar](repeating: 0, count: 1024)
            // An empty string means "not set" to the C API. The .lpack files live next to the model.
            let packDir = (modelPath as NSString).deletingLastPathComponent
            let created: OpaquePointer? = packDir.withCString { packPtr in
                (metallibDir ?? "").withCString { libPtr in
                    (drafterPath ?? "").withCString { draftPtr in
                        cfg.pack_dir = packPtr
                        cfg.metallib_dir = libPtr
                        return loopy_glimmer_create(modelPath, draftPtr, &cfg, &errBuf, errBuf.count)
                    }
                }
            }

            guard let h = created else {
                let err = String(cString: errBuf)
                DispatchQueue.main.async {
                    self.isLoaded = false
                    self.isLoading = false
                    self.statusText = "Load failed: \(err)"
                }
                return
            }

            self.handle = h
            self.syncThermalState()
            var stats = LoopyGlimmerStats()
            loopy_glimmer_info(h, &stats)
            DispatchQueue.main.async {
                self.isLoaded = true
                self.isLoading = false
                self.availableGiB = Double(loopy_ios_available_memory_bytes()) / Double(1 << 30)
                self.telemetry = GlimmerTelemetry(
                    deviceGiB: Double(stats.device_bytes) / Double(1 << 30),
                    residentLayers: Int(stats.n_resident_layers),
                    streamedLayers: Int(stats.n_streamed_layers),
                    kvQ8: stats.kv_q8 != 0,
                    headDiskRefine: stats.head_disk_refine != 0,
                    packedWeights: stats.packed_weights != 0
                )
                var status = stats.n_streamed_layers == 0
                    ? "Ready: all layers in memory"
                    : "Ready: \(stats.n_resident_layers) layers in memory, \(stats.n_streamed_layers) streamed"
                if stats.packed_weights == 0 { status += " (no .lpack found, slower)" }
                self.statusText = status
            }
        }
    }

    public func generate(prompt: String, maxTokens: UInt32 = 1024) {
        guard let h = handle, !isGenerating else { return }
        isGenerating = true
        outputText = ""
        reasoningText = ""
        statusText = "Generating..."

        liveTokS = 0

        let box = CallbackBox(self)
        current = box
        let boxPtr = Unmanaged.passRetained(box).toOpaque()

        queue.async { [weak self] in
            defer { Unmanaged<CallbackBox>.fromOpaque(boxPtr).release() }
            guard let self else { return }
            var stats = LoopyGlimmerStats()
            var errBuf = [CChar](repeating: 0, count: 1024)
            let rc = prompt.withCString { pPtr in
                loopy_glimmer_generate(
                    h,
                    pPtr,
                    maxTokens,
                    { piecePtr, isReasoning, userData -> Bool in
                        guard let piecePtr, let userData else { return true }
                        let b = Unmanaged<CallbackBox>.fromOpaque(userData).takeUnretainedValue()
                        if b.cancelled { return false }
                        let piece = String(cString: piecePtr)
                        DispatchQueue.main.async {
                            // A piece is about one token, close enough for a live figure.
                            b.pieces += 1
                            if let t0 = b.firstPiece {
                                b.owner?.liveTokS = Double(b.pieces - 1) / max(Date().timeIntervalSince(t0), 0.001)
                            } else {
                                b.firstPiece = Date()
                            }
                            if isReasoning {
                                b.owner?.reasoningText.append(piece)
                            } else {
                                b.owner?.outputText.append(piece)
                            }
                        }
                        return true
                    },
                    boxPtr,
                    &stats,
                    &errBuf,
                    errBuf.count
                )
            }

            DispatchQueue.main.async {
                self.isGenerating = false
                self.current = nil
                self.availableGiB = Double(loopy_ios_available_memory_bytes()) / Double(1 << 30)
                if rc == 0 {
                    self.telemetry.prefillTokS = stats.prefill_tok_s
                    self.telemetry.decodeTokS = stats.decode_tok_s
                    self.liveTokS = stats.decode_tok_s
                    self.telemetry.generatedTokens = Int(stats.generated_tokens)
                    self.statusText = String(
                        format: "Done: %.1f tok/s decode | %.1f tok/s prefill",
                        stats.decode_tok_s,
                        stats.prefill_tok_s
                    )
                } else {
                    self.statusText = "Error (\(rc)): \(String(cString: errBuf))"
                }
            }
        }
    }

    public func stop() { current?.cancelled = true }

    /// Frees the model, then calls `done` on the main thread.
    public func unload(then done: @escaping () -> Void) {
        current?.cancelled = true
        queue.async { [weak self] in
            guard let self else { return }
            if let h = self.handle { loopy_glimmer_destroy(h) }
            self.handle = nil
            DispatchQueue.main.async {
                self.isLoaded = false
                self.telemetry = GlimmerTelemetry()
                self.statusText = "Ready to load"
                done()
            }
        }
    }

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
