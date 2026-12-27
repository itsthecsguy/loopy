import Combine
import Foundation
import Metal
import UIKit

struct GlimmerTelemetry {
    var deviceGiB: Double = 0
    var residentLayers = 0
    var streamedLayers = 0
    /// False when no matching .lpack was found, which means slower kernels.
    var packedWeights = false
    /// True when the DFlash-2 speculative drafter is attached.
    var hasDrafter = false
    /// True when the engine left the drafter out because the model was faster without it here.
    var drafterTooSlow = false
    var loadSeconds: Double = 0
    var prefillTokS: Double = 0
    var decodeTokS: Double = 0
    var promptTokens = 0
    var cachedTokens = 0
    var generatedTokens = 0
    var specTokPerStep: Double = 0
    var avgDraftMs: Double = 0
    var avgTargetMs: Double = 0
    var avgVerifyTokens: Double = 0
    var avgDraftHeadMs: Double = 0
    var avgTargetHeadMs: Double = 0
    var targetResMs: Double = 0
    var targetIoMs: Double = 0
    var headCacheMisses = 0
    var selectorCacheMisses = 0
    var hwIoStreaming = false
    var kernelProfile: String?
    var memoryStep = 0
    var loadFallback: String?
    /// Heat and power mode at the start and end of the last reply.
    var replyHeat: String?
    /// The engine's own measurements, ready to print.
    var diagnostics = ""
}

/// Runs the engine on its own queue. Everything else here is used on the main thread.
final class LoopyGlimmerBridge: ObservableObject {
    enum State: Equatable {
        case idle, loading, ready, replying
        case failed(String)
    }

    struct Result {
        var tokS: Double?
        var specTokPerStep: Double?
        var note: String?
    }

    /// Shared with the C callback, which runs on the engine's queue. Coalesces streamed pieces to
    /// ~30 Hz so SwiftUI never re-lays out on every single token.
    private final class CallbackBox {
        let onPiece: (String, Bool) -> Void
        private let lock = NSLock()
        private var stopped = false
        private var reason: String?
        private var pendingAnswer = ""
        private var pendingThinking = ""
        private var flushScheduled = false

        init(_ onPiece: @escaping (String, Bool) -> Void) { self.onPiece = onPiece }

        var cancelled: Bool {
            lock.withLock { stopped }
        }

        var stopReason: String? {
            lock.withLock { reason }
        }

        func cancel(reason: String) {
            lock.withLock {
                stopped = true
                if self.reason == nil { self.reason = reason }
            }
        }

        func append(_ text: String, isThinking: Bool) {
            var shouldSchedule = false
            lock.withLock {
                if isThinking {
                    pendingThinking.append(text)
                } else {
                    pendingAnswer.append(text)
                }
                if !flushScheduled {
                    flushScheduled = true
                    shouldSchedule = true
                }
            }
            if shouldSchedule {
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.033) { [weak self] in
                    self?.flushNow()
                }
            }
        }

        func flushNow() {
            let (think, ans) = lock.withLock { () -> (String, String) in
                flushScheduled = false
                let t = pendingThinking
                let a = pendingAnswer
                pendingThinking = ""
                pendingAnswer = ""
                return (t, a)
            }
            if !think.isEmpty { onPiece(think, true) }
            if !ans.isEmpty { onPiece(ans, false) }
        }
    }

    private struct LoadProfile {
        let layers: Int32
        let useDrafter: Bool
    }

    /// Profiles tried in order. On devices with an 8 GiB GPU working set (e.g. iPhone 17 Pro),
    /// 52L + DFlash-2 (8.53 GiB) is above the GPU limit, so the safe setup of Step 0 is 44 resident
    /// layers + 8 HW-DMA streamed layers + DFlash-2 (~7.66 GiB). The engine measures on the phone
    /// whether 52 layers are faster and still work (see `create`). Disabling DFlash-2 or falling back
    /// moves cleanly to Step 1 (52 layers target-only, 7.74 GiB).
    private static let profiles: [LoadProfile] = {
        let wsGiB = Double(MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize ?? 0) / Double(1 << 30)
        let drafterLayers: Int32 = (wsGiB > 0 && wsGiB < 8.75) ? 44 : 52
        return [
            LoadProfile(layers: drafterLayers, useDrafter: true),
            LoadProfile(layers: 52, useDrafter: false),
            LoadProfile(layers: 44, useDrafter: false),
            LoadProfile(layers: 36, useDrafter: false),
            LoadProfile(layers: 28, useDrafter: false),
        ]
    }()
    /// Thinking and answer together.
    private static let maxReplyTokens: UInt32 = 2048

    @Published private(set) var state: State = .idle
    @Published private(set) var stopping = false
    /// True while the first load compares two memory setups.
    @Published private(set) var findingSetup = false
    @Published var drafterEnabled: Bool {
        didSet { UserDefaults.standard.set(drafterEnabled, forKey: "drafterEnabled") }
    }
    private(set) var telemetry = GlimmerTelemetry()
    var inBackground = false {
        didSet {
            guard inBackground != oldValue else { return }
            if inBackground { cancelReadAhead() }
            let active = !inBackground
            queue.async { [weak self] in
                guard let h = self?.handle else { return }
                loopy_glimmer_set_active(h, active)
            }
        }
    }

    var isWorking: Bool { state == .loading || state == .replying }

    private let handleLock = NSLock()
    private var handle: OpaquePointer?
    private var current: CallbackBox?
    /// Set while the one-off measurements for the test report are queued or running.
    private var probing = false
    private var probed = false
    private var mayReadAhead = false
    private var firstEdit: ContinuousClock.Instant?
    /// Protected by handleLock. Keep cancellation on the main thread in sync with the engine queue.
    private enum ReadAhead { case off, queued, running }
    private var readAheadState: ReadAhead = .off
    private let queue = DispatchQueue(label: "com.loopy.glimmer.ios", qos: .default)
    private var observers: [NSObjectProtocol] = []

    /// Starts over with every new build, which may need less memory.
    private let stepKey = "layerStep.\(Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "")"
    private var step: Int {
        get { min(max(UserDefaults.standard.integer(forKey: stepKey), 0), Self.profiles.count - 1) }
        set { UserDefaults.standard.set(newValue, forKey: stepKey) }
    }

    init() {
        if UserDefaults.standard.object(forKey: "drafterEnabled") == nil {
            UserDefaults.standard.set(true, forKey: "drafterEnabled")
        }
        drafterEnabled = UserDefaults.standard.bool(forKey: "drafterEnabled")
        let center = NotificationCenter.default
        observers = [
            center.addObserver(forName: UIApplication.willResignActiveNotification, object: nil, queue: .main) {
                [weak self] _ in self?.cancelReadAhead()
            },
            center.addObserver(forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: .main) {
                [weak self] _ in self?.handleMemoryWarning()
            },
            center.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: .main) {
                [weak self] _ in
                if Self.slowedDown { self?.cancelReadAhead() }
                self?.syncThermalState()
            },
            center.addObserver(forName: .NSProcessInfoPowerStateDidChange, object: nil, queue: .main) {
                [weak self] _ in
                if Self.slowedDown { self?.cancelReadAhead() }
            },
        ]
    }

    deinit {
        observers.forEach(NotificationCenter.default.removeObserver)
        if let h = handle { loopy_glimmer_destroy(h) }
    }

    // MARK: Loading

    /// Where the engine remembers whether all layers fit in RAM next to the drafter on this phone.
    private static let memoryChoicePath: String = {
        let dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("memory-choice.json").path
    }()

    /// One line about that for the test report.
    static var memoryChoice: String? {
        var buf = [CChar](repeating: 0, count: 256)
        return loopy_glimmer_memory_choice(memoryChoicePath, &buf, buf.count) > 0 ? String(cString: buf) : nil
    }

    /// Measures again on the next load.
    func forgetMemoryChoice() { try? FileManager.default.removeItem(atPath: Self.memoryChoicePath) }

    /// Call after iOS closed the app. Returns false when there is nothing left to try.
    func useLessMemory() -> Bool {
        // First give up the layers beyond the safe setup, then the drafter, then more layers.
        if step == 0 && drafterEnabled && loopy_glimmer_memory_step_down(Self.memoryChoicePath) { return true }
        guard step + 1 < Self.profiles.count else { return false }
        step += 1
        return true
    }

    /// True when the current memory ladder step still permits trying DFlash-2.
    var canTryDrafter: Bool { step == 0 }

    /// Resets the step ladder so DFlash-2 can be tried again after toggling it back on.
    func resetMemoryStep() { step = 0 }

    func fail(_ message: String) { state = .failed(message) }

    func load(modelPath: String, drafterPath: String? = nil) {
        guard !isWorking else { return }
        cancelIdleWork()
        probed = false
        state = .loading
        let wantDrafter = drafterEnabled && drafterPath != nil
        let first = (step == 0 && !wantDrafter) ? 1 : step
        queue.async { [self] in
            let old = handleLock.withLock { () -> OpaquePointer? in
                let h = handle
                handle = nil
                return h
            }
            if let old { loopy_glimmer_destroy(old) }
            let start = Date()
            var error = ""
            var fallbacks: [String] = []
            var interrupted = false
            for idx in first..<Self.profiles.count {
                let profile = Self.profiles[idx]
                if profile.useDrafter && !wantDrafter { continue }
                let dPath = profile.useDrafter ? drafterPath : nil
                switch create(modelPath: modelPath, drafterPath: dPath, layers: profile.layers) {
                case .success(let h):
                    handleLock.withLock { handle = h }
                    syncThermalState()
                    var stats = LoopyGlimmerStats()
                    loopy_glimmer_info(h, &stats)
                    let hasDfl = loopy_glimmer_has_drafter(h)
                    var kbuf = [CChar](repeating: 0, count: 256)
                    let klen = loopy_glimmer_kernel_profile(h, &kbuf, kbuf.count)
                    let kprof = klen > 0 ? String(cString: kbuf) : nil
                    let diagnostics = Self.diagnostics(h)
                    let fallbackText = fallbacks.isEmpty ? nil : fallbacks.joined(separator: "; ")
                    DispatchQueue.main.async { [self] in
                        findingSetup = false
                        // Preserve step 0 if we only skipped it because the drafter wasn't downloaded yet.
                        if !(self.step == 0 && !wantDrafter && idx == 1) {
                            self.step = idx
                        }
                        telemetry = GlimmerTelemetry(
                            deviceGiB: Double(stats.device_bytes) / Double(1 << 30),
                            residentLayers: Int(stats.n_resident_layers),
                            streamedLayers: Int(stats.n_streamed_layers),
                            packedWeights: stats.packed_weights != 0,
                            hasDrafter: hasDfl,
                            drafterTooSlow: profile.useDrafter && !hasDfl,
                            loadSeconds: Date().timeIntervalSince(start),
                            hwIoStreaming: stats.hw_io_streaming != 0,
                            kernelProfile: kprof,
                            memoryStep: self.step,
                            loadFallback: fallbackText,
                            diagnostics: diagnostics)
                        state = .ready
                    }
                    return
                case .failure(let e):
                    error = e.message
                    let tag = "\(profile.layers)L\(profile.useDrafter ? "+DFlash" : "")"
                    fallbacks.append("Step \(idx) (\(tag)): \(e.message)")
                }
                interrupted = DispatchQueue.main.sync { inBackground }
                if interrupted { break }
            }
            DispatchQueue.main.async { [self] in
                findingSetup = false
                state = interrupted ? .idle : .failed("The model could not be loaded: \(error)")
            }
        }
    }

    private struct LoadError: Error { let message: String }

    private func create(modelPath: String, drafterPath: String?, layers: Int32) -> Swift.Result<OpaquePointer, LoadError> {
        var cfg = loopy_glimmer_default_config()
        cfg.resident_layers_override = layers
        var err = [CChar](repeating: 0, count: 1024)
        let packDir = (modelPath as NSString).deletingLastPathComponent
        let created: OpaquePointer? = packDir.withCString { packPtr in
            (Bundle.main.resourcePath ?? "").withCString { libPtr in
                cfg.pack_dir = packPtr
                cfg.metallib_dir = libPtr
                if let dp = drafterPath {
                    return dp.withCString { dPtr in
                        // Measures once whether all layers in RAM are faster here than streaming the last ones.
                        let hot = ProcessInfo.processInfo.thermalState.rawValue
                            >= ProcessInfo.ThermalState.serious.rawValue
                        return loopy_glimmer_create_measured(
                            modelPath, dPtr, &cfg, Self.memoryChoicePath, !hot,
                            { user in
                                guard let user else { return }
                                let bridge = Unmanaged<LoopyGlimmerBridge>.fromOpaque(user).takeUnretainedValue()
                                DispatchQueue.main.async { bridge.findingSetup = true }
                            },
                            Unmanaged.passUnretained(self).toOpaque(), &err, err.count)
                    }
                }
                return loopy_glimmer_create(modelPath, nil, &cfg, &err, err.count)
            }
        }
        guard let h = created else { return .failure(LoadError(message: String(cString: err))) }
        if drafterPath != nil { return .success(h) } // already warmed up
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
            let old = handleLock.withLock { () -> OpaquePointer? in
                let h = handle
                handle = nil
                return h
            }
            if let old { loopy_glimmer_destroy(old) }
            DispatchQueue.main.async { [self] in
                telemetry = GlimmerTelemetry()
                stopping = false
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
        cancelIdleWork()
        state = .replying
        let heatBefore = ProcessInfo.processInfo.heat
        let slowedDown = Self.slowedDown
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
                    if !text.isEmpty { box.append(text, isThinking: isThinking) }
                    return true
                },
                Unmanaged.passUnretained(box).toOpaque(), &stats, &err, err.count)
            let diagnostics = Self.diagnostics(handle)
            if rc == 0 {
                // Goes back to fewer layers on the next load when all of them have become slow.
                _ = loopy_glimmer_note_reply(handle, Self.memoryChoicePath, slowedDown || Self.slowedDown)
            }

            DispatchQueue.main.async { [self] in
                box.flushNow()
                current = nil
                stopping = false
                state = .ready
                var result = Result()
                if rc == 0 {
                    if stats.generated_tokens > 0 {
                        telemetry.diagnostics = diagnostics
                        telemetry.replyHeat = "\(heatBefore) to \(ProcessInfo.processInfo.heat)"
                        telemetry.prefillTokS = stats.prefill_tok_s
                        telemetry.decodeTokS = stats.decode_tok_s
                        telemetry.promptTokens = Int(stats.prompt_tokens)
                        telemetry.cachedTokens = Int(stats.cached_tokens)
                        telemetry.generatedTokens = Int(stats.generated_tokens)
                        telemetry.specTokPerStep = stats.spec_tok_per_step
                        telemetry.avgDraftMs = stats.avg_draft_ms
                        telemetry.avgTargetMs = stats.avg_target_ms
                        telemetry.avgVerifyTokens = stats.avg_verify_tokens
                        telemetry.avgDraftHeadMs = stats.avg_draft_head_ms
                        telemetry.avgTargetHeadMs = stats.avg_target_head_ms
                        telemetry.targetResMs = stats.target_res_ms
                        telemetry.targetIoMs = stats.target_io_ms
                        telemetry.headCacheMisses = Int(stats.head_cache_misses)
                        telemetry.selectorCacheMisses = Int(stats.selector_cache_misses)
                    }
                    if stats.generated_tokens > 1 {
                        result.tokS = stats.decode_tok_s
                        if stats.spec_tok_per_step > 1.2 {
                            result.specTokPerStep = stats.spec_tok_per_step
                        }
                    }
                    if stats.finish_reason == 1 { result.note = "Stopped at the length limit." }
                    if stats.finish_reason == 2 { result.note = box.stopReason ?? "Stopped." }
                } else if rc == -6 && useLessMemory() {
                    // ContentView loads the model again when it sees `.idle`.
                    state = .idle
                    result.note = "The phone ran out of graphics memory. Loading a smaller setup, please ask again."
                } else if rc == -5 {
                    result.note = "That message is too long for the model."
                } else if box.cancelled {
                    result.note = box.stopReason ?? "Stopped."
                } else {
                    result.note = "Something went wrong: \(String(cString: err))"
                }
                if rc == 0, !box.cancelled, stats.finish_reason != 2, stats.generated_tokens > 0 {
                    mayReadAhead = true
                }
                onDone(result)
                if rc == 0, stats.finish_reason != 2 { startProbes() }
            }
        }
    }

    /// Measures storage, single layers and one traced pass for the test report, once per load and in the
    /// idle time after a reply. Anything the user does ends it, and it then runs after the next reply.
    private func startProbes() {
        guard !probed, !probing, !inBackground, state == .ready else { return }
        probing = true
        queue.async { [self] in
            let finished = loopy_glimmer_probe(handle) == 1
            let diagnostics = Self.diagnostics(handle)
            DispatchQueue.main.async { [self] in
                probing = false
                probed = finished
                if state == .ready { telemetry.diagnostics = diagnostics }
            }
        }
    }

    /// Wait for another edit after 400 ms. A single tap or paste never starts the GPU.
    /// Only collect the completed turns when needed. The draft stays in the view until Send.
    func draftEdited(_ history: @autoclosure () -> [(fromUser: Bool, text: String)]) {
        guard mayReadAhead, state == .ready, !probing, !inBackground, !Self.slowedDown else { return }
        let now = ContinuousClock.now
        guard let firstEdit else {
            firstEdit = now
            return
        }
        guard firstEdit.duration(to: now) >= .milliseconds(400) else { return }
        mayReadAhead = false
        let turns = history()
        guard turns.last?.fromUser == false, turns.count <= 1024 else { return }
        // Bound the work and the extra copy even if a chat contains a very large paste.
        guard turns.reduce(0, { $0 + $1.text.utf8.count }) <= 64 * 1024 else { return }
        handleLock.withLock { readAheadState = .queued }
        queue.async { [self] in
            let start = handleLock.withLock {
                guard readAheadState == .queued else { return false }
                readAheadState = .running
                return true
            }
            guard start else { return }
            let texts = turns.map { strdup($0.text) }
            defer { texts.forEach { free($0) } }
            let messages = zip(turns, texts).map { LoopyChatMessage(from_user: $0.fromUser, text: $1) }
            _ = loopy_glimmer_read_ahead(handle, messages, messages.count)
            // Finish before the queue can start the next reply, even when the main thread is busy.
            handleLock.withLock { readAheadState = .off }
        }
    }

    func cancelReadAhead() {
        firstEdit = nil
        handleLock.withLock {
            if readAheadState == .running, let h = handle { loopy_glimmer_cancel(h) }
            readAheadState = .off
        }
    }

    private func cancelIdleWork() {
        mayReadAhead = false
        cancelReadAhead()
        guard probing else { return }
        handleLock.withLock {
            if let h = handle { loopy_glimmer_cancel(h) }
        }
    }

    private static func diagnostics(_ handle: OpaquePointer?) -> String {
        var buf = [CChar](repeating: 0, count: 8192)
        return loopy_glimmer_diagnostics(handle, &buf, buf.count) > 0 ? String(cString: buf) : ""
    }

    func stop(reason: String = "Stopped.") {
        cancelIdleWork()
        guard let cur = current else { return }
        cur.cancel(reason: reason)
        stopping = true
        handleLock.withLock {
            if let h = handle { loopy_glimmer_cancel(h) }
        }
    }

    func newChat() {
        cancelIdleWork()
        queue.async { [self] in
            if let h = handle { loopy_glimmer_reset(h) }
        }
    }

    // MARK: Phone state

    /// Whether heat or low power mode may slow the phone down right now.
    private static var slowedDown: Bool {
        ProcessInfo.processInfo.thermalState != .nominal || ProcessInfo.processInfo.isLowPowerModeEnabled
    }

    private func handleMemoryWarning() {
        cancelIdleWork()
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
