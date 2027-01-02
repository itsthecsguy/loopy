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
    var ringReport = "unknown"
    var generatedTokens = 0
    var specTokPerStep: Double = 0
    var avgDraftMs: Double = 0
    var avgTargetMs: Double = 0
    var avgVerifyTokens: Double = 0
    var avgDraftHeadMs: Double = 0
    var avgTargetHeadMs: Double = 0
    var targetResMs: Double = 0
    var targetIoMs: Double = 0
    var loopAvgPasses: Double = 0
    var loopTierCounts: [Int] = [0, 0, 0, 0]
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
    /// What happened to the saved context last.
    var context = ""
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
        // A warning or lock should abandon optional disk I/O without stopping the reply.
        let context = ContextSaveJob()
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
    private static let oraProfiles: [LoadProfile] = {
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
    // Ora 1.9bpw EXL3 is 6.10 GiB plain / 6.94 GiB with the 30B DFlash-2 drafter, so all 52 layers
    // fit 100% resident inside an 8 GiB iPhone GPU working set with >1 GiB headroom.
    private static let ora19Profiles: [LoadProfile] = [
        LoadProfile(layers: 52, useDrafter: true),
        LoadProfile(layers: 44, useDrafter: true),
        LoadProfile(layers: 52, useDrafter: false),
        LoadProfile(layers: 44, useDrafter: false),
        LoadProfile(layers: 36, useDrafter: false),
        LoadProfile(layers: 28, useDrafter: false),
    ]
    // WSP has 9.46 GB of layer weights. On an 8 GiB working set the first 36
    // layers use 5.68 GiB, leaving room for the drafter, streaming slots and KV.
    private static let wspProfiles: [LoadProfile] = [
        LoadProfile(layers: 36, useDrafter: true),
        LoadProfile(layers: 42, useDrafter: false),
        LoadProfile(layers: 36, useDrafter: false),
        LoadProfile(layers: 30, useDrafter: false),
        LoadProfile(layers: 24, useDrafter: false),
    ]
    // Compact 1-2 GB distilled Qwen3 models fit 100% resident alongside their DFlash-2 drafters.
    private static let muse4BProfiles: [LoadProfile] = [
        LoadProfile(layers: 36, useDrafter: true),
        LoadProfile(layers: 36, useDrafter: false),
    ]
    private static let muse17BProfiles: [LoadProfile] = [
        LoadProfile(layers: 28, useDrafter: true),
        LoadProfile(layers: 28, useDrafter: false),
    ]
    private static var profiles: [LoadProfile] {
        switch ModelStore.Target.selected {
        case .muse4bLoop, .muse4b, .muse4bMini: return muse4BProfiles
        case .muse17b: return muse17BProfiles
        case .ora19: return ora19Profiles
        case .ora: return oraProfiles
        case .wsp: return wspProfiles
        }
    }

    /// Thinking and answer together.
    private static let maxReplyTokens: UInt32 = 4096

    @Published private(set) var state: State = .idle
    @Published private(set) var stopping = false
    /// True while the first load compares two memory setups.
    @Published private(set) var findingSetup = false
    @Published private(set) var thermalState: ProcessInfo.ThermalState = ProcessInfo.processInfo.thermalState
    @Published var drafterEnabled: Bool {
        didSet { UserDefaults.standard.set(drafterEnabled, forKey: "drafterEnabled") }
    }
    @Published var effortMode: EffortMode {
        didSet {
            UserDefaults.standard.set(effortMode.rawValue, forKey: "effortMode")
            syncEffortMode(mode: effortMode)
        }
    }
    @Published private(set) var telemetry = GlimmerTelemetry()

    private static func thermalLevel(for state: ProcessInfo.ThermalState) -> Int {
        switch state {
        case .nominal: return 0
        case .fair: return 1
        case .serious: return 2
        case .critical: return 3
        @unknown default: return 1
        }
    }

    var thermalLevel: Int {
        Self.thermalLevel(for: thermalState)
    }

    var effectiveEffortMode: EffortMode {
        effortMode.effective(thermalLevel: thermalLevel)
    }

    var isEffortThermallyCapped: Bool {
        effortMode.isThermallyCapped(thermalLevel: thermalLevel)
    }

    var residencySummary: String {
        let total = telemetry.residentLayers + telemetry.streamedLayers
        if total > 0 {
            let layerText = telemetry.streamedLayers == 0
                ? "\(telemetry.residentLayers)/\(total)L"
                : "\(telemetry.residentLayers)/\(total)L"
            return telemetry.hasDrafter ? "\(layerText) · DFlash-2" : layerText
        }
        return ModelStore.gb(ModelStore.Target.selected.retained)
    }
    var inBackground = false {
        didSet {
            guard inBackground != oldValue else { return }
            let active = !inBackground
            queue.async { [weak self] in
                guard let h = self?.handle else { return }
                loopy_glimmer_set_active(h, active)
            }
            if !inBackground && deferredWarning {
                deferredWarning = false
                trimMemory()
            }
        }
    }
    private var deferredWarning = false
    private var protectedDataAvailable: Bool

    var isWorking: Bool { state == .loading || state == .replying }

    private let handleLock = NSLock()
    private var handle: OpaquePointer?
    private var requestedEffort: EffortMode = .auto
    private var current: CallbackBox?
    /// Set while the one-off measurements for the test report are queued or running.
    private var probing = false
    private var probed = false
    private var saveJob: ContextSaveJob?
    // Run interactive model inference and Metal command encoding at `.userInitiated` so Apple
    // Silicon schedules CPU disk-head/selector refinement on P-cores rather than E-cores.
    private let queue = DispatchQueue(label: "com.loopy.glimmer.ios", qos: .userInitiated)
    private var observers: [NSObjectProtocol] = []

    /// Starts over with every new build, which may need less memory.
    private var stepKey: String {
        "layerStep.\(Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "").\(ModelStore.Target.selected.rawValue)"
    }
    private var step: Int {
        get { min(max(UserDefaults.standard.integer(forKey: stepKey), 0), Self.profiles.count - 1) }
        set { UserDefaults.standard.set(newValue, forKey: stepKey) }
    }

    @MainActor init() {
        protectedDataAvailable = UIApplication.shared.isProtectedDataAvailable
        if UserDefaults.standard.object(forKey: "drafterEnabled") == nil {
            UserDefaults.standard.set(true, forKey: "drafterEnabled")
        }
        drafterEnabled = UserDefaults.standard.bool(forKey: "drafterEnabled")
        let initialEffort = EffortMode(rawValue: UserDefaults.standard.string(forKey: "effortMode") ?? "") ?? .auto
        requestedEffort = initialEffort
        effortMode = initialEffort
        thermalState = ProcessInfo.processInfo.thermalState
        observePhoneState()
    }

    private func observePhoneState() {
        let center = NotificationCenter.default
        observers = [
            center.addObserver(forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: .main) {
                [weak self] _ in self?.handleMemoryWarning()
            },
            center.addObserver(forName: UIApplication.protectedDataWillBecomeUnavailableNotification, object: nil, queue: .main) {
                [weak self] _ in
                self?.protectedDataAvailable = false
                self?.stopContextIO()
            },
            center.addObserver(forName: UIApplication.protectedDataDidBecomeAvailableNotification, object: nil, queue: .main) {
                [weak self] _ in self?.protectedDataAvailable = true
            },
            center.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: nil) {
                [weak self] _ in self?.syncThermalState()
            },
            center.addObserver(forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: nil) { _ in
                // A running reply holds the queue, but must not take more memory.
                loopy_glimmer_signal_memory_warning()
            },
        ]
    }

    deinit {
        observers.forEach(NotificationCenter.default.removeObserver)
        if let h = handle { loopy_glimmer_destroy(h) }
    }

    // MARK: Loading

    /// Where the engine remembers whether all layers fit in RAM next to the drafter on this phone.
    private static var memoryChoicePath: String {
        let dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let target = ModelStore.Target.selected
        let file = target == .ora ? "memory-choice.json" : "memory-choice-\(target.rawValue).json"
        return dir.appendingPathComponent(file).path
    }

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
        cancelProbes()
        probed = false
        saveJob?.stop()
        state = .loading
        let wantDrafter = drafterEnabled && drafterPath != nil
        let profiles = Self.profiles
        let firstPlain = profiles.firstIndex(where: { !$0.useDrafter }) ?? 0
        let first = (step == 0 && !wantDrafter) ? firstPlain : step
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
            for idx in first..<profiles.count {
                let profile = profiles[idx]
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
                        if !(self.step == 0 && !wantDrafter && idx == firstPlain) {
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
        let target = ModelStore.Target.selected
        var cfg = loopy_glimmer_default_config()
        cfg.ctx_len = target.defaultContextLength
        cfg.shorten_long_messages = 1
        cfg.resident_layers_override = layers
        let liveThermal = Self.thermalLevel(for: ProcessInfo.processInfo.thermalState)
        let initialEffort = handleLock.withLock { requestedEffort }.effective(thermalLevel: liveThermal)
        cfg.reasoning_strength = initialEffort.reasoningStrength
        let residency: String
        switch target {
        case .muse4bLoop, .muse4b, .muse4bMini, .muse17b:
            residency = "\(ModelStore.gb(target.retained)) resident"
        case .ora19, .ora, .wsp:
            residency = "\(layers)L resident, \(ModelStore.gb(target.retained))"
        }
        let runtimeContext = DeviceCatalog.current.runtimeContext(
            modelName: target.familyTitle,
            residency: residency
        )
        var err = [CChar](repeating: 0, count: 1024)
        let packDir = (modelPath as NSString).deletingLastPathComponent
        let created: OpaquePointer? = packDir.withCString { packPtr in
            (Bundle.main.resourcePath ?? "").withCString { libPtr in
                runtimeContext.withCString { rcPtr in
                    cfg.pack_dir = packPtr
                    cfg.metallib_dir = libPtr
                    cfg.runtime_context = rcPtr
                    if let dp = drafterPath {
                        return dp.withCString { dPtr in
                            // Measures once whether all layers in RAM are faster here than streaming the last ones.
                            // Not in low power mode: later replies are compared with these times.
                            let slow = ProcessInfo.processInfo.isLowPowerModeEnabled
                                || ProcessInfo.processInfo.thermalState.rawValue
                                >= ProcessInfo.ThermalState.serious.rawValue
                            return loopy_glimmer_create_measured(
                                modelPath, dPtr, &cfg, Self.memoryChoicePath, !slow,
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
    func unload(discardContext: Bool = false, then done: @escaping () -> Void) {
        stop()
        stopContextIO()
        if !discardContext && !inBackground { saveContext() }
        queue.async { [self] in
            let old = handleLock.withLock { () -> OpaquePointer? in
                let h = handle
                handle = nil
                return h
            }
            if let old { loopy_glimmer_destroy(old) }
            if discardContext { ContextFile.delete() }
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
        useContext: Bool = true,
        onPiece: @escaping (String, Bool) -> Void,
        onDone: @escaping (Result) -> Void
    ) {
        guard state == .ready else { return onDone(Result(note: "The model is not ready.")) }
        cancelProbes()
        state = .replying
        let heatBefore = ProcessInfo.processInfo.heat
        let slowedDown = Self.slowedDown
        // This turn changes the context, so a save of the last one would only delay it.
        saveJob?.stop()
        let box = CallbackBox(onPiece)
        if !protectedDataAvailable || !useContext { box.context.stop() }
        current = box
        syncEffortMode(mode: effortMode)

        queue.async { [self] in
            syncEffortMode()
            if !box.context.isStopped, let path = ContextFile.path() {
                loopy_glimmer_set_context_file(handle, path, Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "")
            } else {
                loopy_glimmer_set_context_file(handle, nil, nil)
            }
            let texts = turns.map { strdup($0.text) }
            defer { texts.forEach { free($0) } }
            defer { noteRings() }
            let messages = zip(turns, texts).map { LoopyChatMessage(from_user: $0.fromUser, text: $1) }
            var stats = LoopyGlimmerStats()
            var err = [CChar](repeating: 0, count: 1024)
            let rc = loopy_glimmer_chat_with_restore_check(
                handle, messages, messages.count, Self.maxReplyTokens,
                { piece, isThinking, user -> Bool in
                    guard let piece, let user else { return true }
                    let box = Unmanaged<CallbackBox>.fromOpaque(user).takeUnretainedValue()
                    if box.cancelled { return false }
                    let text = String(cString: piece)
                    if !text.isEmpty { box.append(text, isThinking: isThinking) }
                    return true
                },
                { user in
                    let box = Unmanaged<CallbackBox>.fromOpaque(user!).takeUnretainedValue()
                    return !box.cancelled && !box.context.isStopped
                },
                Unmanaged.passUnretained(box).toOpaque(), &stats, &err, err.count)
            let diagnostics = Self.diagnostics(handle)
            if rc == 0 {
                // Goes back to fewer layers on the next load when all of them have become slow.
                _ = loopy_glimmer_note_reply(handle, Self.memoryChoicePath, slowedDown || Self.slowedDown)
            }
            let context = contextReport()

            DispatchQueue.main.async { [self] in
                box.flushNow()
                current = nil
                stopping = false
                state = .ready
                telemetry.context = context
                // Not at once: a quick next message would stop the save anyway. In the background
                // `enterBackground` has asked for it already.
                if !inBackground && !box.context.isStopped { saveContext(after: 3) }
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
                        telemetry.loopAvgPasses = stats.loop_avg_passes
                        telemetry.loopTierCounts = [
                            Int(stats.loop_tier_counts.0),
                            Int(stats.loop_tier_counts.1),
                            Int(stats.loop_tier_counts.2),
                            Int(stats.loop_tier_counts.3),
                        ]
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
                    result.note = "This \(DeviceCatalog.current.deviceNoun) ran out of graphics memory. Loading a smaller setup, please ask again."
                } else if rc == -5 {
                    result.note = "That message is too long for the model."
                } else if box.cancelled {
                    result.note = box.stopReason ?? "Stopped."
                } else {
                    result.note = "Something went wrong: \(String(cString: err))"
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

    private func cancelProbes() {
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
        cancelProbes()
        guard let cur = current else { return }
        cur.cancel(reason: reason)
        stopping = true
        handleLock.withLock {
            if let h = handle { loopy_glimmer_cancel(h) }
        }
    }

    func newChat() {
        cancelProbes()
        stop()
        stopContextIO()
        telemetry.context = ""
        queue.async { [self] in
            if let h = handle { loopy_glimmer_reset(h) }
            ContextFile.delete()
        }
    }

    // MARK: Saving the context

    private func stopContextIO() {
        saveJob?.stop()
        current?.context.stop()
    }

    /// iOS lets no app use the GPU in the background and often closes one this large there. So this stops the
    /// reply and keeps what the model has read of the chat, which needs no GPU.
    @MainActor func enterBackground() {
        inBackground = true
        stop(reason: "Paused in background.")
        saveJob?.stop()
        // Nothing to save while loading, and no reason to go on with that in the background.
        guard protectedDataAvailable, state == .ready || state == .replying else { return }
        let job = ContextSaveJob()
        let task = UIApplication.shared.beginBackgroundTask { job.expire() }
        guard task != .invalid else { return }
        job.endBackgroundTask = { UIApplication.shared.endBackgroundTask(task) }
        saveContext(job: job)
    }

    /// Runs after the work already on the queue, or later.
    private func saveContext(job: ContextSaveJob = ContextSaveJob(), after delay: TimeInterval? = nil) {
        saveJob?.stop()
        guard protectedDataAvailable else { return }
        saveJob = job
        let work = { [weak self] in
            defer { DispatchQueue.main.async { job.finish() } }
            guard let self, !job.isStopped else { return }
            if let h = self.handle, ContextFile.path(create: false) != nil, !job.isStopped {
                let saved = loopy_glimmer_save_context(
                    h, { done, _, user in
                        let job = Unmanaged<ContextSaveJob>.fromOpaque(user!).takeUnretainedValue()
                        return !job.isStopped && (done != 0 || ContextFile.canWritePart)
                    },
                    Unmanaged.passUnretained(job).toOpaque())
                let context = self.contextReport()
                if saved != 1 {
                    DispatchQueue.main.async { [self] in
                        if !job.isStopped { self.telemetry.context = context }
                    }
                }
            }
        }
        if let delay {
            queue.asyncAfter(deadline: .now() + delay, execute: work)
        } else {
            queue.async(execute: work)
        }
    }

    /// Only on the engine's queue.
    private func contextReport() -> String {
        var text = [CChar](repeating: 0, count: 256)
        loopy_glimmer_context_report(handle, &text, text.count)
        return String(cString: text)
    }

    // MARK: Phone state

    /// Whether heat or low power mode may slow the phone down right now.
    private static var slowedDown: Bool {
        ProcessInfo.processInfo.thermalState != .nominal || ProcessInfo.processInfo.isLowPowerModeEnabled
    }

    private func handleMemoryWarning() {
        cancelProbes()
        stopContextIO()
        // Shrinking long rings can submit a Metal blit. Wait until the app can do that.
        if inBackground { deferredWarning = true } else { trimMemory() }
    }

    private func trimMemory() {
        queue.async { [weak self] in
            guard let self, let h = self.handle else { return }
            let active = DispatchQueue.main.sync {
                if self.inBackground { self.deferredWarning = true }
                return !self.inBackground
            }
            guard active else { return }
            loopy_glimmer_memory_warning(h)
        }
    }

    /// Runs on the engine's queue.
    private func noteRings() {
        var text = [CChar](repeating: 0, count: 256)
        loopy_glimmer_ring_report(handle, &text, text.count)
        let report = String(cString: text)
        DispatchQueue.main.async { [self] in telemetry.ringReport = report }
    }

    private func syncEffortMode(mode: EffortMode? = nil, thermalLevel overrideLevel: Int? = nil) {
        let level = overrideLevel ?? Self.thermalLevel(for: ProcessInfo.processInfo.thermalState)
        // Lock-free atomic update inside loopy-ffi: safe to invoke concurrently from MainActor
        // or thermal notifications while a reply is running.
        handleLock.withLock {
            if let mode {
                requestedEffort = mode
            }
            if let h = handle {
                let effective = requestedEffort.effective(thermalLevel: level)
                loopy_glimmer_set_reasoning_strength(h, effective.reasoningStrength)
            }
        }
    }

    private func syncThermalState() {
        let currentThermal = ProcessInfo.processInfo.thermalState
        let level = Self.thermalLevel(for: currentThermal)
        // Lock-free atomic update inside loopy-ffi: safe to invoke concurrently with an active reply
        // instead of queuing behind the serial inference queue.
        handleLock.withLock {
            if let h = handle {
                loopy_glimmer_set_thermal_state(h, UInt32(level))
            }
        }
        syncEffortMode(thermalLevel: level)
        DispatchQueue.main.async { [weak self] in
            self?.thermalState = currentThermal
        }
    }
}
