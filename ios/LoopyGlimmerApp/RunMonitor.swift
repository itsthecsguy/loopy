import Combine
import Foundation
import Metal
import UIKit
#if os(iOS)
import os
#endif

/// Records what a test on a real phone has to answer: the memory limit iOS grants, the least memory that
/// was left, the heat, and whether iOS closed the app midway. Nothing leaves the phone unless the report
/// is copied by hand.
final class RunMonitor: ObservableObject {
    enum Stage: String {
        case loading = "loading the model"
        case trial = "measuring memory setups"
        case replying
    }

    private var freeGiB: Double = 0
    private var thermal = "nominal"
    /// Set when the previous run was cut off while loading or replying.
    let lastCrash: String?
    private var memoryCrash: String?

    private static let key = "running"
    private let limitGiB: Double
    private var lowestGiB: Double
    private var stage: Stage?
    private var timer: Timer?

    init() {
        let start = Self.available()
        limitGiB = start
        lowestGiB = start
        freeGiB = start
        // Consume even after a clean background exit. The same Rust decision
        // disables the accelerators for every load in this process.
        let skipped = loopy_glimmer_take_interrupted_check()
        let record = UserDefaults.standard.dictionary(forKey: Self.key)
        lastCrash = record?["detail"] as? String ?? UserDefaults.standard.string(forKey: Self.key)
        if !skipped || record?["loading"] as? Bool != true {
            memoryCrash = lastCrash
        }
        UserDefaults.standard.removeObject(forKey: Self.key)
        // Sample memory and thermal every 2s without touching UserDefaults on the hot path.
        timer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in self?.sample(persist: false) }
    }

    deinit {
        timer?.invalidate()
    }

    /// Several paths can start the first load. Apply the memory ladder only once
    /// and keep the previous run in the report even if we retry the same setup.
    func takeMemoryCrash() -> String? {
        defer { memoryCrash = nil }
        return memoryCrash
    }

    /// Call when heavy work begins, and with nil when it ends normally.
    func enter(_ stage: Stage?) {
        self.stage = stage
        if stage == nil {
            UserDefaults.standard.removeObject(forKey: Self.key)
            sample(persist: false)
        } else {
            sample(persist: true)
        }
    }

    private func sample(persist: Bool) {
        freeGiB = Self.available()
        lowestGiB = min(lowestGiB, freeGiB)
        thermal = ProcessInfo.processInfo.heat
        if persist, let stage {
            let detail = String(format: "while %@, %.2f GiB free, heat %@", stage.rawValue, freeGiB, thermal)
            UserDefaults.standard.set(["detail": detail, "loading": stage == .loading], forKey: Self.key)
        }
    }

    func report(
        telemetry t: GlimmerTelemetry,
        state: LoopyGlimmerBridge.State,
        drafterStatus: String,
        drafterEnabled: Bool
    ) -> String {
        let info = Bundle.main.infoDictionary
        let version = "\(info?["CFBundleShortVersionString"] ?? "?") (\(info?["CFBundleVersion"] ?? "?"))"
        let totalLayers = t.residentLayers + t.streamedLayers
        let layerDesc: String
        if totalLayers == 0 {
            layerDesc = "not loaded"
        } else if t.streamedLayers == 0 {
            layerDesc = "\(t.residentLayers)/\(totalLayers) RAM"
        } else {
            let ioTag = t.hwIoStreaming ? "HW IO" : "CPU IO"
            layerDesc = "\(t.residentLayers)/\(totalLayers) (\(t.streamedLayers) streamed, \(ioTag))"
        }
        let modeDesc = t.hasDrafter ? "\(layerDesc) · DFlash-2" : layerDesc
        let specDetail: String
        let targetSub: String
        if t.targetResMs > 0 {
            targetSub = String(format: "res %.0f, io %.0f, head %.1f", t.targetResMs, t.targetIoMs, t.avgTargetHeadMs)
        } else {
            targetSub = String(format: "head %.1f", t.avgTargetHeadMs)
        }
        if t.avgDraftMs > 0 {
            specDetail = String(
                format: " (%.2f tok/step, T=%.1f, draft %.1f ms [head %.1f], target %.1f ms [%@], misses %d/%d)",
                t.specTokPerStep, t.avgVerifyTokens,
                t.avgDraftMs, t.avgDraftHeadMs,
                t.avgTargetMs, targetSub,
                t.headCacheMisses, t.selectorCacheMisses)
        } else if t.avgTargetMs > 0 {
            if t.specTokPerStep > 1.05 {
                specDetail = String(
                    format: " (%.2f tok/step, T=%.1f, target %.1f ms [%@], misses %d)",
                    t.specTokPerStep, t.avgVerifyTokens, t.avgTargetMs, targetSub, t.headCacheMisses)
            } else {
                specDetail = String(
                    format: " (target %.1f ms/tok [%@], misses %d)",
                    t.avgTargetMs, targetSub, t.headCacheMisses)
            }
        } else {
            specDetail = ""
        }
        var lines = [
            "Loopy \(version)",
            "Device: \(DeviceCatalog.current.displaySummary) (\(DeviceCatalog.current.machine)), \(ProcessInfo.processInfo.operatingSystemVersionString)",
            String(format: "Memory limit at launch: %.2f GiB, lowest free: %.2f GiB", limitGiB, lowestGiB),
            String(format: "GPU working set: %.2f GiB", Self.workingSetGiB()),
            String(format: "Model: %.2f GiB, %@, packed %@, loaded in %.1f s",
                   t.deviceGiB, modeDesc, t.packedWeights ? "yes" : "no", t.loadSeconds),
            String(format: "Last reply: %.1f tok/s%@, %d tokens. Prompt: %.1f tok/s, %d tokens, %d reused",
                   t.decodeTokS, specDetail, t.generatedTokens, t.prefillTokS, t.promptTokens, t.cachedTokens),
            "Chat cache: \(t.ringReport)",
            "Drafter: \(drafterStatus), enabled \(drafterEnabled ? "yes" : "no"), step \(t.memoryStep)",
            "Heat: \(ProcessInfo.processInfo.heat), low power mode \(ProcessInfo.processInfo.isLowPowerModeEnabled ? "on" : "off")"
                + (t.replyHeat.map { ", last reply \($0)" } ?? ""),
            "Status: \(state)",
        ]
        // Where the time of a pass goes comes first, right after the version and the device.
        if !t.diagnostics.isEmpty { lines.insert(t.diagnostics, at: 2) }
        if t.loopTierCounts.reduce(0, +) > 0 {
            lines.append(String(
                format: "Loop: avg %.2f passes (T0 %d, T1 %d, T2 %d, T3 %d)",
                t.loopAvgPasses,
                t.loopTierCounts[0], t.loopTierCounts[1], t.loopTierCounts[2], t.loopTierCounts[3]
            ))
        }
        if let kp = t.kernelProfile, !kp.isEmpty { lines.append("Kernel: \(kp)") }
        if let choice = LoopyGlimmerBridge.memoryChoice { lines.append("Memory choice: \(choice)") }
        if !t.context.isEmpty { lines.append("Context file: \(t.context)") }
        if let fb = t.loadFallback { lines.append("Fallback: \(fb)") }
        if let lastCrash { lines.append("Previous run closed \(lastCrash)") }
        return lines.joined(separator: "\n")
    }

    /// Memory this app may still use before iOS closes it.
    static func available() -> Double {
        #if os(iOS)
        return Double(os_proc_available_memory()) / Double(1 << 30)
        #else
        return Double(loopy_ios_available_memory_bytes()) / Double(1 << 30)
        #endif
    }

    static func workingSetGiB() -> Double {
        Double(MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize ?? 0) / Double(1 << 30)
    }
}

extension ProcessInfo {
    /// Thermal state, with a note when low power mode slows the phone down.
    var heat: String {
        let state: String
        switch thermalState {
        case .nominal: state = "nominal"
        case .fair: state = "fair"
        case .serious: state = "serious"
        case .critical: state = "critical"
        @unknown default: state = "unknown"
        }
        return isLowPowerModeEnabled ? state + " (low power)" : state
    }
}
