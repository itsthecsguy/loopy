import Combine
import CryptoKit
import Foundation

/// Gets the target model (and optional per-target DFlash-2 speculative drafter) onto the phone:
/// downloads the GGUF, verifies SHA-256, builds a lean `.lpack` + `.head1b` + slim GGUF, and
/// deletes the full GGUF after conversion. Targets that share a `DrafterSpec` reuse one drafter.
final class ModelStore: NSObject, ObservableObject {
    enum Phase: Equatable {
        case missing
        case downloading(done: Int64, bytesPerSecond: Double)
        case verifying(Double)
        case preparing(Double)
        case ready
        case failed(String)
    }

    enum DrafterPhase: Equatable {
        case idle
        case downloading(Double)
        case preparing
        case ready
        case failed(String)
    }

    enum Target: String, CaseIterable {
        case muse4bLoop, muse4b, muse4bMini, muse17b, ora19, ora, wsp

        static var selected: Target {
            if let saved = UserDefaults.standard.string(forKey: "glimmerTarget"),
               let parsed = Target(rawValue: saved) {
                return parsed
            }
            // Keep existing Build <=19 testers on their installed Ora 2.5bpw seamlessly;
            // fresh installs default to Muse 4B V4-Loop-Pro (2.1 GB, adaptive looped reasoning).
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            let legacyOraPresent = [Target.ora.slimFileName, Target.ora.fileName].contains {
                FileManager.default.fileExists(atPath: docs.appendingPathComponent($0).path)
            }
            return legacyOraPresent ? .ora : .muse4bLoop
        }

        var otherTargets: [Target] { Self.allCases.filter { $0 != self } }
        var exl3Package: Exl3PackageSpec? {
            switch self {
            case .muse4bLoop: return .muse4BV4Loop
            case .muse4b: return .muse4BV4
            case .muse4bMini: return .muse4BMini
            case .ora19: return .ora19Bpw
            case .muse17b, .ora, .wsp: return nil
            }
        }
        var familyTitle: String {
            switch self {
            case .muse4bLoop: return "Muse 4B V4-Loop-Pro"
            case .muse4b: return "Muse Distill 4B V4"
            case .muse4bMini: return "Muse Distill 4B V2"
            case .muse17b: return "Muse Distill 1.7B"
            case .ora19, .ora, .wsp: return "Muse Glimmer 1.5 30B"
            }
        }
        var shortName: String {
            switch self {
            case .muse4bLoop: return "Muse 4B V4 Loop"
            case .muse4b: return "Muse 4B V4"
            case .muse4bMini: return "Muse 4B Mini"
            case .muse17b: return "Muse 1.7B"
            case .ora19: return "Ora 1.9bpw"
            case .ora: return "Ora 2.5bpw"
            case .wsp: return "WSP IQ3"
            }
        }
        var title: String {
            switch self {
            case .muse4bLoop: return "Muse 4B V4-Loop-Pro (2.0 GB)"
            case .muse4b: return "Muse 4B V4 (1.9 GB)"
            case .muse4bMini: return "Muse 4B Mini (1.1 GB)"
            case .muse17b: return "Muse 1.7B (1 GB)"
            case .ora19: return "Ora 1.9bpw (6.6 GB)"
            case .ora: return "Ora 2.5bpw (8.9 GB)"
            case .wsp: return "WSP IQ3 (11.3 GB)"
            }
        }
        var navigationTitle: String {
            switch self {
            case .muse4bLoop: return "Loopy · 4B V4 Loop"
            case .muse4b: return "Loopy · Muse 4B V4"
            case .muse4bMini: return "Loopy · 4B Mini"
            case .muse17b: return "Loopy · Muse 1.7B"
            case .ora19: return "Loopy · Ora 1.9"
            case .ora: return "Loopy"
            case .wsp: return "Loopy · WSP IQ3"
            }
        }
        var fileName: String {
            switch self {
            case .muse4bLoop: return Exl3PackageSpec.muse4BV4Loop.directoryName
            case .muse4b: return Exl3PackageSpec.muse4BV4.directoryName
            case .muse4bMini: return Exl3PackageSpec.muse4BMini.directoryName
            case .muse17b: return "Muse-Distill-1.7B-Ora-Q4_K.gguf"
            case .ora19: return Exl3PackageSpec.ora19Bpw.directoryName
            case .ora: return "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf"
            case .wsp: return "Muse-Glimmer-1.5-30B-Uncensored-IQ3_S_RCO-WSP-v4-Baked.gguf"
            }
        }
        var slimFileName: String {
            exl3Package != nil ? fileName : String(fileName.dropLast(5)) + ".slim.gguf"
        }
        var fileSize: Int64 {
            switch self {
            case .muse4bLoop: return Exl3PackageSpec.muse4BV4Loop.totalDownloadSize
            case .muse4b: return Exl3PackageSpec.muse4BV4.totalDownloadSize
            case .muse4bMini: return Exl3PackageSpec.muse4BMini.totalDownloadSize
            case .muse17b: return 1_023_621_024
            case .ora19: return Exl3PackageSpec.ora19Bpw.totalDownloadSize
            case .ora: return 8_878_685_888
            case .wsp: return 11_345_303_872
            }
        }
        var fileSHA256: String {
            switch self {
            case .muse4bLoop, .muse4b, .muse4bMini, .ora19: return ""
            case .muse17b: return "37f0bd5212ff31514e74285608f56cad81c17899f51e673636ab4f4e09ece0a7"
            case .ora: return "4d89510f733a0d9ef08eda22157f7ac7df6e1fdd0c3c3186085c9bb68a6567f8"
            case .wsp: return "e8e2b47def4ff68817aa3a04807532d5aa098a33a96b53d68b6126b062d744a2"
            }
        }
        var source: URL {
            switch self {
            case .muse4bLoop:
                return Exl3PackageSpec.muse4BV4Loop.files[0].source
            case .muse4b:
                return Exl3PackageSpec.muse4BV4.files[0].source
            case .muse4bMini:
                return Exl3PackageSpec.muse4BMini.files[0].source
            case .muse17b:
                return URL(string: "https://huggingface.co/thecsguy/Muse-Distill-1.7B-GGUF/resolve/7f2fa70216e018554b3968cccde2131a561d76b5/\(fileName)")!
            case .ora19:
                return Exl3PackageSpec.ora19Bpw.files[0].source
            case .ora:
                return URL(string: "https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/58f7004c2a7fec4c466aa8ea4522209f01e1b626/\(fileName)")!
            case .wsp:
                return URL(string: "https://huggingface.co/jstarks/Muse-Glimmer-1.5-30B-Weight-Space-Programming/resolve/59a53ebf63cf89ebc9b6332a69c8a6a05d0cfebe/\(fileName)")!
            }
        }
        var leanPackSize: Int64 {
            switch self {
            case .muse4bLoop: return 2_017_000_000
            case .muse4b: return 2_017_000_000
            case .muse4bMini: return 1_168_000_000
            case .muse17b: return 860_000_000
            case .ora19: return 6_606_000_000
            case .ora: return 7_920_000_000
            case .wsp: return 9_500_000_000
            }
        }
        // Layers, embeddings, output, tokenizer, shortlist, and runtime sidecars (~2.06 GiB incl. drafter for Loop-Pro).
        var retained: Int64 {
            switch self {
            case .muse4bLoop: return 2_085_000_000
            case .muse4b: return 2_030_000_000
            case .muse4bMini: return 1_180_000_000
            case .muse17b: return 1_050_000_000
            case .ora19: return 6_640_000_000
            case .ora: return 9_060_000_000
            case .wsp: return 11_600_000_000
            }
        }
        var defaultContextLength: UInt32 {
            switch self {
            case .muse4bLoop, .muse4b, .muse4bMini, .muse17b: return 8192
            case .ora19, .ora, .wsp: return 4096
            }
        }
        /// Estimated resident GPU working set (weights + sidecar + drafter + Q8 KV + scratch) in GiB.
        var estimatedWorkingSetGiB: Double {
            switch self {
            case .muse4bLoop: return 2.31
            case .muse4b: return 2.45
            case .muse4bMini: return 1.65
            case .muse17b: return 1.45
            case .ora19: return 6.95
            case .ora: return 8.20
            case .wsp: return 9.80
            }
        }
        var shortSummary: String {
            switch self {
            case .muse4bLoop: return "4.0-bit Tied EXL3 + V5 Loop · adaptive depth reasoning"
            case .muse4b: return "4.0-bit Tied EXL3 · calibrated reasoning & knowledge"
            case .muse4bMini: return "2.07-bit EXL3 · ultra-compact 4B"
            case .muse17b: return "Q4_K GGUF · pocket speed & lowest RAM"
            case .ora19: return "1.9-bit EXL3 · compact 30B MoE"
            case .ora: return "2.5-bit GGUF · full 30B MoE"
            case .wsp: return "IQ3 GGUF · experimental 30B MoE"
            }
        }
        var setupHeadroom: Int64 { min(max(fileSize / 10, 200_000_000), 500_000_000) }
        var setupSize: Int64 { fileSize + retained + setupHeadroom }
        var migrationFreeSpace: Int64 { leanPackSize + setupHeadroom }
        var verifiedKey: String {
            switch self {
            case .muse4bLoop: return "verifiedMuse4BV4Loop"
            case .muse4b: return "verifiedMuse4BV4"
            case .muse4bMini: return "verifiedMuse4BMini"
            case .muse17b: return "verifiedMuse17B"
            case .ora19: return "verifiedOra19"
            case .ora: return "verified"
            case .wsp: return "verifiedWSP"
            }
        }
        var resumeFile: String {
            switch self {
            case .muse4bLoop: return "muse4bV4Loop.resume"
            case .muse4b: return "muse4bV4.resume"
            case .muse4bMini: return "muse4bMini.resume"
            case .muse17b: return "muse17b.resume"
            case .ora19: return "ora19.resume"
            case .ora: return "model.resume"
            case .wsp: return "wsp.resume"
            }
        }

        /// Per-target optional DFlash-2 speculative drafter. Targets that share an artifact
        /// (`fileName` + `fileSHA256`) share one installed drafter on disk.
        var drafter: DrafterSpec? {
            switch self {
            case .muse4bLoop: return .muse4BV4Loop
            case .muse4b: return .muse4BV4
            case .muse4bMini: return .muse4BV2
            case .muse17b: return .muse17B
            case .ora19, .ora, .wsp: return .glimmer30B
            }
        }
    }

    @Published private(set) var target: Target = .selected
    static let sessionID = "loopy.model-download"
    static let drafterSessionID = "loopy.drafter-download"

    @Published private(set) var phase: Phase = .missing
    @Published private(set) var drafterPhase: DrafterPhase = .idle
    /// Set by the app delegate while iOS wakes the app for download events.
    var backgroundCompletion: (() -> Void)?

    let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    var fullModelURL: URL { folder.appendingPathComponent(target.fileName) }
    var slimModelURL: URL { folder.appendingPathComponent(target.slimFileName) }
    var modelURL: URL {
        if target.exl3Package != nil { return fullModelURL }
        return FileManager.default.fileExists(atPath: slimModelURL.path) ? slimModelURL : fullModelURL
    }
    var fullDrafterURL: URL? { target.drafter.map { folder.appendingPathComponent($0.fileName) } }
    var drafterSlimURL: URL? { target.drafter.map { folder.appendingPathComponent($0.slimFileName) } }
    var drafterPath: String? {
        guard drafterPhase == .ready else { return nil }
        if let slim = drafterSlimURL, FileManager.default.fileExists(atPath: slim.path) { return slim.path }
        if let full = fullDrafterURL, FileManager.default.fileExists(atPath: full.path) { return full.path }
        return nil
    }
    var drafterStatusDescription: String {
        guard target.drafter != nil else { return "unavailable" }
        switch drafterPhase {
        case .idle: return "idle"
        case .downloading(let p): return String(format: "downloading %.0f%%", min(max(p, 0), 1) * 100)
        case .preparing: return "preparing"
        case .ready: return drafterPath != nil ? "ready" : "ready (missing file)"
        case .failed(let msg): return "failed (\(msg))"
        }
    }

    private let work = DispatchQueue(label: "loopy.model-store", qos: .userInitiated)
    private let drafterWork = DispatchQueue(label: "loopy.drafter-store", qos: .utility)
    private let support: URL
    private var resumeURL: URL { support.appendingPathComponent(target.resumeFile) }
    private var task: URLSessionDownloadTask?
    private var activeExl3File: RemoteFile?
    private var completedExl3Bytes: Int64 = 0
    private var drafterTask: URLSessionDownloadTask?
    private var activeDrafterSpec: DrafterSpec?
    private var speedMark = (time: Date.distantPast, bytes: Int64(0), rate: 0.0)
    private var moveError: String?
    private var attemptedTargetMigration = false
    private var attemptedDrafterMigration = false
    private lazy var session: URLSession = {
        let config = URLSessionConfiguration.background(withIdentifier: Self.sessionID)
        config.allowsCellularAccess = false
        config.isDiscretionary = false
        config.sessionSendsLaunchEvents = true
        return URLSession(configuration: config, delegate: self, delegateQueue: .main)
    }()
    private lazy var drafterSession: URLSession = {
        let config = URLSessionConfiguration.default
        config.allowsCellularAccess = false
        config.waitsForConnectivity = true
        return URLSession(configuration: config, delegate: self, delegateQueue: .main)
    }()

    override init() {
        support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        try? FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        super.init()
        removeLeftovers()
        restoreSelection()
    }

    var canSwitch: Bool {
        guard !isBusy, task == nil, drafterTask == nil else { return false }
        switch drafterPhase {
        case .preparing, .downloading: return false
        default: return true
        }
    }

    /// Returns true if `candidate` already has a complete prepared slim target on disk
    /// (including preserved runtime sidecars like `loop_sidecar.safetensors` for looped EXL3 packages).
    func isInstalled(_ candidate: Target) -> Bool {
        let fm = FileManager.default
        if let pkg = candidate.exl3Package {
            let dir = folder.appendingPathComponent(pkg.directoryName)
            return pkg.isSlimDirectoryComplete(in: dir, fileManager: fm)
        }
        return fm.fileExists(atPath: folder.appendingPathComponent(candidate.slimFileName).path)
            || fm.fileExists(atPath: folder.appendingPathComponent(candidate.fileName).path)
    }

    /// Called after the engine has let go of the former model and the transfer queues are idle.
    func select(_ new: Target) {
        guard new != target, canSwitch else { return }
        let drafterChanged: Bool
        switch (new.drafter, target.drafter) {
        case let (a?, b?): drafterChanged = !a.sharesArtifact(with: b)
        case (nil, nil): drafterChanged = false
        default: drafterChanged = true
        }
        UserDefaults.standard.set(new.rawValue, forKey: "glimmerTarget")
        target = new
        attemptedTargetMigration = false
        if drafterChanged {
            attemptedDrafterMigration = false
            drafterPhase = .idle
        }
        moveError = nil
        activeExl3File = nil
        completedExl3Bytes = 0
        phase = .missing
        restoreSelection()
    }

    private func restoreSelection() {
        if let pkg = target.exl3Package {
            let dir = folder.appendingPathComponent(pkg.directoryName)
            if hasReadySlimTarget() {
                pruneOrphanedPacks()
                phase = .ready
                checkDrafter(autoPrepare: false)
            } else if hasAllDownloadedExl3Files(pkg, in: dir) {
                prepareExl3Target(pkg, in: dir)
            } else {
                let requested = target
                session.getAllTasks { [weak self] tasks in
                    DispatchQueue.main.async {
                        guard let self, self.target == requested, self.task == nil,
                              let running = tasks.compactMap({ $0 as? URLSessionDownloadTask }).first(where: { $0.state == .running }),
                              let url = running.originalRequest?.url,
                              let file = pkg.files.first(where: { $0.source == url })
                        else { return }
                        self.task = running
                        self.activeExl3File = file
                        self.completedExl3Bytes = self.downloadedExl3Bytes(pkg, in: dir, excluding: file.name)
                        self.phase = .downloading(done: self.completedExl3Bytes + running.countOfBytesReceived, bytesPerSecond: 0)
                    }
                }
            }
            return
        }
        if hasReadySlimTarget() {
            // Remove any stale full GGUF left from an earlier build to keep storage halved.
            if FileManager.default.fileExists(atPath: fullModelURL.path) {
                try? FileManager.default.removeItem(at: fullModelURL)
            }
            if !attemptedTargetMigration && needsMigration(slimModelURL, isDrafter: false) {
                migrateTarget()
            } else {
                pruneOrphanedPacks()
                phase = .ready
                checkDrafter(autoPrepare: false)
            }
        } else if fileLength(fullModelURL) == target.fileSize {
            // Build 2 -> Build 3 seamless migration: rebuild lean pack + slim GGUF and delete full GGUF.
            prepareTarget()
        } else {
            let requested = target
            session.getAllTasks { [weak self] tasks in
                DispatchQueue.main.async {
                    guard let self, self.target == requested, self.task == nil,
                          let running = tasks.compactMap({ $0 as? URLSessionDownloadTask }).first(where: { $0.state == .running })
                    else { return }
                    self.task = running
                    self.phase = .downloading(done: running.countOfBytesReceived, bytesPerSecond: 0)
                }
            }
        }
    }

    var isBusy: Bool {
        switch phase {
        case .downloading, .verifying, .preparing: return true
        case .missing, .ready, .failed: return false
        }
    }

    var canResume: Bool {
        if FileManager.default.fileExists(atPath: resumeURL.path) { return true }
        if let pkg = target.exl3Package {
            let dir = folder.appendingPathComponent(pkg.directoryName)
            return downloadedExl3Bytes(pkg, in: dir, excluding: nil) > 0
        }
        return false
    }

    // MARK: Target actions

    /// Downloads if the model is not there yet, otherwise retries checking and preparing it.
    func start() {
        guard !isBusy else { return }
        if let pkg = target.exl3Package {
            startExl3(pkg)
            return
        }
        if hasReadySlimTarget() {
            if !attemptedTargetMigration && needsMigration(slimModelURL, isDrafter: false) {
                migrateTarget()
            } else {
                pruneOrphanedPacks()
                phase = .ready
                checkDrafter(autoPrepare: false)
            }
            return
        }
        if fileLength(fullModelURL) == target.fileSize {
            prepareTarget()
            return
        }
        let need = target.setupSize
        if let free = freeSpace(), free < need {
            phase = .failed("Not enough storage: \(Self.gb(need)) needed during setup (\(Self.gb(target.retained)) kept afterward), \(Self.gb(free)) free.")
            return
        }
        try? FileManager.default.removeItem(at: fullModelURL)
        if let data = try? Data(contentsOf: resumeURL) {
            try? FileManager.default.removeItem(at: resumeURL)
            task = session.downloadTask(withResumeData: data)
        } else {
            task = session.downloadTask(with: target.source)
        }
        speedMark = (.distantPast, 0, 0)
        moveError = nil
        phase = .downloading(done: 0, bytesPerSecond: 0)
        task?.resume()
    }

    private func startExl3(_ pkg: Exl3PackageSpec) {
        let dir = folder.appendingPathComponent(pkg.directoryName)
        if hasReadySlimTarget() {
            pruneOrphanedPacks()
            phase = .ready
            checkDrafter(autoPrepare: false)
            return
        }
        if hasAllDownloadedExl3Files(pkg, in: dir) {
            prepareExl3Target(pkg, in: dir)
            return
        }
        let alreadyHave = downloadedExl3Bytes(pkg, in: dir, excluding: nil)
        let need = max(target.setupSize - alreadyHave, target.retained + target.setupHeadroom)
        if let free = freeSpace(), free < need {
            phase = .failed("Not enough storage: \(Self.gb(need)) needed during setup (\(Self.gb(target.retained)) kept afterward), \(Self.gb(free)) free.")
            return
        }
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            excludeFromBackup(dir)
        } catch {
            phase = .failed("Could not create model folder: \(error.localizedDescription)")
            return
        }
        moveError = nil
        startNextExl3File(pkg, in: dir)
    }

    private func startNextExl3File(_ pkg: Exl3PackageSpec, in dir: URL) {
        guard let next = pkg.files.first(where: { fileLength(dir.appendingPathComponent($0.name)) != $0.size }) else {
            activeExl3File = nil
            prepareExl3Target(pkg, in: dir)
            return
        }
        let dest = dir.appendingPathComponent(next.name)
        try? FileManager.default.removeItem(at: dest)
        activeExl3File = next
        completedExl3Bytes = downloadedExl3Bytes(pkg, in: dir, excluding: next.name)
        let resumeKey = support.appendingPathComponent("\(target.rawValue)-\(next.name).resume")
        if let data = try? Data(contentsOf: resumeKey) {
            try? FileManager.default.removeItem(at: resumeKey)
            task = session.downloadTask(withResumeData: data)
        } else {
            task = session.downloadTask(with: next.source)
        }
        speedMark = (.distantPast, 0, 0)
        phase = .downloading(done: completedExl3Bytes, bytesPerSecond: 0)
        task?.resume()
    }

    func pauseDownload() {
        task?.cancel(byProducingResumeData: { _ in })
    }

    /// Delete only this target. Keep its drafter if another installed target shares the same spec.
    func deleteFiles() {
        guard canSwitch else { return }
        let fm = FileManager.default
        for url in [slimModelURL, fullModelURL, resumeURL] { try? fm.removeItem(at: url) }
        if let pkg = target.exl3Package {
            for file in pkg.files {
                UserDefaults.standard.removeObject(forKey: pkg.verifiedKey(prefix: target.verifiedKey, file: file))
                try? fm.removeItem(at: support.appendingPathComponent("\(target.rawValue)-\(file.name).resume"))
            }
        }
        UserDefaults.standard.removeObject(forKey: target.verifiedKey)
        attemptedTargetMigration = false
        if let spec = target.drafter {
            let installed: [(id: String, drafter: DrafterSpec?)] = Target.allCases.compactMap { candidate in
                let present = [candidate.slimFileName, candidate.fileName].contains {
                    fm.fileExists(atPath: folder.appendingPathComponent($0).path)
                }
                return present ? (candidate.rawValue, candidate.drafter) : nil
            }
            if !DrafterSpec.shouldRetain(spec, excludingTargetID: target.rawValue, installedTargets: installed) {
                for url in [folder.appendingPathComponent(spec.slimFileName), folder.appendingPathComponent(spec.fileName)] {
                    try? fm.removeItem(at: url)
                }
                UserDefaults.standard.removeObject(forKey: spec.verifiedKey)
                attemptedDrafterMigration = false
                drafterPhase = .idle
            }
        }
        pruneOrphanedPacks()
        phase = .missing
    }

    // MARK: Drafter download & slim prepare (non-blocking background speedup)

    func ensureDrafter() {
        guard phase == .ready, let spec = target.drafter else { return }
        checkDrafter(autoPrepare: true)
        switch drafterPhase {
        case .idle, .failed: break
        case .downloading, .preparing, .ready: return
        }
        if let free = freeSpace(), free < spec.setupFreeSpace {
            drafterPhase = .failed("Not enough free storage for the \(spec.displaySize) fast drafter.")
            return
        }
        let fullURL = folder.appendingPathComponent(spec.fileName)
        try? FileManager.default.removeItem(at: fullURL)
        activeDrafterSpec = spec
        drafterPhase = .downloading(0)
        drafterTask = drafterSession.downloadTask(with: spec.source)
        drafterTask?.resume()
    }

    private func checkDrafter(autoPrepare: Bool) {
        guard let spec = target.drafter else {
            drafterPhase = .idle
            return
        }
        let fullURL = folder.appendingPathComponent(spec.fileName)
        let slimURL = folder.appendingPathComponent(spec.slimFileName)
        if hasReadySlimDrafter(spec) {
            if FileManager.default.fileExists(atPath: fullURL.path) {
                try? FileManager.default.removeItem(at: fullURL)
            }
            if !attemptedDrafterMigration && needsMigration(slimURL, isDrafter: true) {
                // Skip optional in-place drafter migration when free space is tight and keep using the existing files.
                if let free = freeSpace(), free < spec.migrationFreeSpace {
                    attemptedDrafterMigration = true
                    drafterPhase = .ready
                    return
                }
                if autoPrepare { migrateDrafter(spec) }
                return
            }
            drafterPhase = .ready
        } else if autoPrepare && fileLength(fullURL) == spec.fileSize {
            prepareDrafter(spec)
        }
    }

    private func migrateDrafter(_ spec: DrafterSpec) {
        attemptedDrafterMigration = true
        drafterPhase = .preparing
        let slimURL = folder.appendingPathComponent(spec.slimFileName)
        drafterWork.async { [self] in
            if let free = freeSpace(), free < spec.migrationFreeSpace {
                // Tight on free space: keep using the existing drafter file cleanly.
                DispatchQueue.main.async { self.drafterPhase = .ready }
                return
            }
            var err = [CChar](repeating: 0, count: 512)
            let rc = loopy_glimmer_migrate_slim(
                slimURL.path, folder.path, true,
                nil, nil, &err, err.count)
            guard rc == 0 else {
                removeLeftovers()
                if hasReadySlimDrafter(spec) {
                    DispatchQueue.main.async { self.drafterPhase = .ready }
                } else {
                    let msg = String(cString: err)
                    DispatchQueue.main.async { self.drafterPhase = .failed(msg) }
                }
                return
            }
            excludeFromBackup(slimURL)
            for url in contents() where url.pathExtension == "lpack" { excludeFromBackup(url) }
            pruneOrphanedPacks()
            DispatchQueue.main.async { self.drafterPhase = .ready }
        }
    }

    private func prepareDrafter(_ spec: DrafterSpec) {
        drafterPhase = .preparing
        let fullURL = folder.appendingPathComponent(spec.fileName)
        let slimURL = folder.appendingPathComponent(spec.slimFileName)
        excludeFromBackup(fullURL)
        drafterWork.async { [self] in
            if UserDefaults.standard.string(forKey: spec.verifiedKey) != spec.fileSHA256 {
                do {
                    let sum = try sha256(of: fullURL, totalSize: spec.fileSize, reportProgress: false)
                    guard sum == spec.fileSHA256 else {
                        try? FileManager.default.removeItem(at: fullURL)
                        DispatchQueue.main.async { self.drafterPhase = .failed("Drafter download damaged.") }
                        return
                    }
                    UserDefaults.standard.set(sum, forKey: spec.verifiedKey)
                } catch {
                    DispatchQueue.main.async { self.drafterPhase = .failed(error.localizedDescription) }
                    return
                }
            }
            var err = [CChar](repeating: 0, count: 512)
            let rc = loopy_glimmer_prepare_slim(
                fullURL.path, folder.path, slimURL.path, true,
                nil, nil, &err, err.count)
            guard rc == 0 else {
                let msg = String(cString: err)
                DispatchQueue.main.async { self.drafterPhase = .failed(msg) }
                return
            }
            try? FileManager.default.removeItem(at: fullURL)
            excludeFromBackup(slimURL)
            for url in contents() where url.pathExtension == "lpack" { excludeFromBackup(url) }
            pruneOrphanedPacks()
            DispatchQueue.main.async { self.drafterPhase = .ready }
        }
    }

    // MARK: Target verification, migration & slim preparation

    private func migrateTarget() {
        attemptedTargetMigration = true
        phase = .preparing(0)
        work.async { [self] in
            let finishReady = {
                DispatchQueue.main.async {
                    self.phase = .ready
                    self.checkDrafter(autoPrepare: false)
                }
            }
            if let free = freeSpace(), free < target.migrationFreeSpace {
                // Tight on free space: keep using the existing slim target + pack cleanly.
                finishReady()
                return
            }
            var err = [CChar](repeating: 0, count: 512)
            let me = Unmanaged.passUnretained(self).toOpaque()
            let rc = loopy_glimmer_migrate_slim(
                slimModelURL.path, folder.path, false,
                { done, total, user in
                    guard let user, total > 0 else { return true }
                    let store = Unmanaged<ModelStore>.fromOpaque(user).takeUnretainedValue()
                    let fraction = Double(done) / Double(total)
                    DispatchQueue.main.async {
                        if case .preparing(let old) = store.phase, fraction > old { store.phase = .preparing(fraction) }
                    }
                    return true
                },
                me, &err, err.count)
            guard rc == 0 else {
                removeLeftovers()
                if hasReadySlimTarget() {
                    finishReady()
                } else {
                    set(.failed(String(cString: err)))
                }
                return
            }
            for url in contents() where ["lpack", "head1b"].contains(url.pathExtension) { excludeFromBackup(url) }
            pruneOrphanedPacks()
            finishReady()
        }
    }

    private func prepareTarget() {
        phase = .verifying(0)
        excludeFromBackup(fullModelURL)
        work.async { [self] in
            if UserDefaults.standard.string(forKey: target.verifiedKey) != target.fileSHA256 {
                do {
                    let sum = try sha256(of: fullModelURL, totalSize: target.fileSize, reportProgress: true)
                    guard sum == target.fileSHA256 else {
                        try? FileManager.default.removeItem(at: fullModelURL)
                        set(.failed("The model file is damaged and was removed. Download it again."))
                        return
                    }
                    UserDefaults.standard.set(sum, forKey: target.verifiedKey)
                } catch {
                    set(.failed("Could not read the model: \(error.localizedDescription)"))
                    return
                }
            }

            set(.preparing(0))
            var err = [CChar](repeating: 0, count: 512)
            let me = Unmanaged.passUnretained(self).toOpaque()
            let rc = loopy_glimmer_prepare_slim(
                fullModelURL.path, folder.path, slimModelURL.path, false,
                { done, total, user in
                    guard let user, total > 0 else { return true }
                    let store = Unmanaged<ModelStore>.fromOpaque(user).takeUnretainedValue()
                    let fraction = Double(done) / Double(total)
                    DispatchQueue.main.async {
                        if case .preparing(let old) = store.phase, fraction > old { store.phase = .preparing(fraction) }
                    }
                    return true
                },
                me, &err, err.count)
            guard rc == 0 else {
                set(.failed(String(cString: err)))
                return
            }
            // Delete the full GGUF now that lean .lpack + .head1b + slim GGUF are synced.
            try? FileManager.default.removeItem(at: fullModelURL)
            excludeFromBackup(slimModelURL)
            for url in contents() where ["lpack", "head1b"].contains(url.pathExtension) { excludeFromBackup(url) }
            pruneOrphanedPacks()
            set(.ready)
        }
    }

    private func prepareExl3Target(_ pkg: Exl3PackageSpec, in dir: URL) {
        phase = .verifying(0)
        excludeFromBackup(dir)
        let prefix = target.verifiedKey
        let total = max(pkg.totalDownloadSize, 1)
        work.async { [self] in
            var verifiedBytes: Int64 = 0
            for file in pkg.files {
                let url = dir.appendingPathComponent(file.name)
                let key = pkg.verifiedKey(prefix: prefix, file: file)
                if UserDefaults.standard.string(forKey: key) != file.sha256 {
                    do {
                        let base = verifiedBytes
                        let sum = try sha256(of: url, totalSize: total, baseBytes: base, reportProgress: true)
                        guard sum == file.sha256 else {
                            try? FileManager.default.removeItem(at: url)
                            set(.failed("The file \(file.name) is damaged and was removed. Download again to resume."))
                            return
                        }
                        UserDefaults.standard.set(sum, forKey: key)
                    } catch {
                        set(.failed("Could not read \(file.name): \(error.localizedDescription)"))
                        return
                    }
                }
                verifiedBytes += file.size
                set(.verifying(Double(verifiedBytes) / Double(total)))
            }

            set(.preparing(0))
            var err = [CChar](repeating: 0, count: 512)
            let me = Unmanaged.passUnretained(self).toOpaque()
            let rc = loopy_glimmer_prepare_slim(
                dir.path, folder.path, dir.path, false,
                { done, total, user in
                    guard let user, total > 0 else { return true }
                    let store = Unmanaged<ModelStore>.fromOpaque(user).takeUnretainedValue()
                    let fraction = Double(done) / Double(total)
                    DispatchQueue.main.async {
                        if case .preparing(let old) = store.phase, fraction > old { store.phase = .preparing(fraction) }
                    }
                    return true
                },
                me, &err, err.count)
            guard rc == 0 else {
                set(.failed(String(cString: err)))
                return
            }
            excludeFromBackup(dir)
            for url in contents() where ["lpack", "head1b"].contains(url.pathExtension) { excludeFromBackup(url) }
            pruneOrphanedPacks()
            set(.ready)
        }
    }

    private func set(_ new: Phase) {
        DispatchQueue.main.async { self.phase = new }
    }

    private func sha256(of url: URL, totalSize: Int64, baseBytes: Int64 = 0, reportProgress: Bool) throws -> String {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        var done: Int64 = 0
        while true {
            let more = try autoreleasepool { () -> Bool in
                guard let chunk = try file.read(upToCount: 16 << 20), !chunk.isEmpty else { return false }
                hash.update(data: chunk)
                done += Int64(chunk.count)
                return true
            }
            if !more { break }
            if reportProgress { set(.verifying(Double(baseBytes + done) / Double(totalSize))) }
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    // MARK: Files

    private func needsMigration(_ slimURL: URL, isDrafter: Bool) -> Bool {
        loopy_glimmer_needs_migration(slimURL.path, folder.path, isDrafter)
    }

    private func packFingerprint(of url: URL) -> String? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        var buf = [CChar](repeating: 0, count: 40)
        guard loopy_glimmer_pack_fingerprint(url.path, &buf, buf.count) == 0 else { return nil }
        let hex = String(cString: buf)
        return hex.count == 32 ? hex : nil
    }

    /// Removes any `.lpack` / `.head1b` whose fingerprint no longer matches an installed model or drafter.
    private func pruneOrphanedPacks() {
        var keep = Set<String>()
        let targetFiles = Target.allCases.flatMap { [$0.slimFileName, $0.fileName] }
        let drafterFiles = Set(Target.allCases.compactMap(\.drafter)).flatMap { [$0.slimFileName, $0.fileName] }
        let models = (targetFiles + drafterFiles).map { folder.appendingPathComponent($0) }
        for url in models where FileManager.default.fileExists(atPath: url.path) {
            // A missing or unreadable fingerprint is never a reason to discard an installed pack.
            guard let fp = packFingerprint(of: url) else { return }
            keep.insert(fp)
        }
        for url in contents() where ["lpack", "head1b"].contains(url.pathExtension) {
            let stem = url.deletingPathExtension().lastPathComponent
            if !keep.contains(stem) {
                try? FileManager.default.removeItem(at: url)
            }
        }
    }

    private func hasAllDownloadedExl3Files(_ pkg: Exl3PackageSpec, in dir: URL) -> Bool {
        pkg.files.allSatisfy { fileLength(dir.appendingPathComponent($0.name)) == $0.size }
    }

    private func downloadedExl3Bytes(_ pkg: Exl3PackageSpec, in dir: URL, excluding activeName: String?) -> Int64 {
        pkg.files.reduce(0) { sum, file in
            guard file.name != activeName else { return sum }
            return fileLength(dir.appendingPathComponent(file.name)) == file.size ? sum + file.size : sum
        }
    }

    private func hasReadySlimTarget() -> Bool {
        if let pkg = target.exl3Package {
            let dir = folder.appendingPathComponent(pkg.directoryName)
            guard pkg.isSlimDirectoryComplete(in: dir) else { return false }
            if let fp = packFingerprint(of: dir) {
                return FileManager.default.fileExists(atPath: folder.appendingPathComponent("\(fp).lpack").path)
            }
            return false
        }
        guard FileManager.default.fileExists(atPath: slimModelURL.path) else { return false }
        if let fp = packFingerprint(of: slimModelURL) {
            return FileManager.default.fileExists(atPath: folder.appendingPathComponent("\(fp).lpack").path)
        }
        return false
    }

    private func hasReadySlimDrafter(_ spec: DrafterSpec) -> Bool {
        let slimURL = folder.appendingPathComponent(spec.slimFileName)
        guard FileManager.default.fileExists(atPath: slimURL.path) else { return false }
        if let fp = packFingerprint(of: slimURL) {
            return FileManager.default.fileExists(atPath: folder.appendingPathComponent("\(fp).lpack").path)
        }
        return contents().contains { url in
            url.pathExtension == "lpack" && spec.matchesLegacyPackSize(fileLength(url))
        }
    }

    private func contents() -> [URL] {
        (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
    }

    /// Half-written packs or slim files from a run that was closed midway.
    private func removeLeftovers() {
        for url in contents() where url.lastPathComponent.contains(".tmp") {
            try? FileManager.default.removeItem(at: url)
        }
    }

    private func fileLength(_ url: URL) -> Int64? {
        ((try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? NSNumber)?.int64Value
    }

    private func excludeFromBackup(_ url: URL) {
        var url = url
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? url.setResourceValues(values)
    }

    private func freeSpace() -> Int64? {
        try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage
    }

    static func gb(_ bytes: Int64) -> String { String(format: "%.1f GB", Double(bytes) / 1e9) }
}

extension ModelStore: URLSessionDownloadDelegate {
    func urlSession(
        _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
    ) {
        if downloadTask === drafterTask {
            let expected = activeDrafterSpec?.fileSize ?? target.drafter?.fileSize ?? totalBytesExpectedToWrite
            let frac = expected > 0 ? Double(totalBytesWritten) / Double(expected) : 0
            drafterPhase = .downloading(frac)
            return
        }
        guard downloadTask === task else { return }
        let now = Date()
        let elapsed = now.timeIntervalSince(speedMark.time)
        guard elapsed >= 1 else { return }
        let totalDone = (activeExl3File != nil ? completedExl3Bytes : 0) + totalBytesWritten
        if speedMark.bytes > 0 { speedMark.rate = Double(totalDone - speedMark.bytes) / elapsed }
        speedMark = (now, totalDone, max(0, speedMark.rate))
        phase = .downloading(done: totalDone, bytesPerSecond: speedMark.rate)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
        if downloadTask === drafterTask {
            guard let spec = activeDrafterSpec ?? target.drafter else {
                drafterPhase = .failed("Drafter download canceled.")
                return
            }
            guard (200..<300).contains(status), fileLength(location) == spec.fileSize else {
                drafterPhase = .failed("Drafter download failed (HTTP \(status)).")
                return
            }
            let dest = folder.appendingPathComponent(spec.fileName)
            do {
                try? FileManager.default.removeItem(at: dest)
                try FileManager.default.moveItem(at: location, to: dest)
                UserDefaults.standard.removeObject(forKey: spec.verifiedKey)
            } catch {
                drafterPhase = .failed("Could not save drafter: \(error.localizedDescription)")
            }
            return
        }

        if let pkg = target.exl3Package, let file = activeExl3File {
            guard (200..<300).contains(status), fileLength(location) == file.size else {
                moveError = "Download failed for \(file.name) (HTTP \(status)). Try again."
                return
            }
            let dir = folder.appendingPathComponent(pkg.directoryName)
            let dest = dir.appendingPathComponent(file.name)
            do {
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                try? FileManager.default.removeItem(at: dest)
                try FileManager.default.moveItem(at: location, to: dest)
                UserDefaults.standard.removeObject(forKey: pkg.verifiedKey(prefix: target.verifiedKey, file: file))
            } catch {
                moveError = "Could not save \(file.name): \(error.localizedDescription)"
            }
            return
        }

        guard (200..<300).contains(status), fileLength(location) == target.fileSize else {
            moveError = "The download failed (HTTP \(status)). Try again."
            return
        }
        do {
            try? FileManager.default.removeItem(at: fullModelURL)
            try FileManager.default.moveItem(at: location, to: fullModelURL)
            UserDefaults.standard.removeObject(forKey: target.verifiedKey)
        } catch {
            moveError = "Could not save the model: \(error.localizedDescription)"
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if task === drafterTask {
            self.drafterTask = nil
            let spec = activeDrafterSpec ?? target.drafter
            activeDrafterSpec = nil
            if let error = error as NSError? {
                if error.code != NSURLErrorCancelled {
                    drafterPhase = .failed("Drafter download stopped: \(error.localizedDescription)")
                } else {
                    drafterPhase = .idle
                }
            } else if let spec, fileLength(folder.appendingPathComponent(spec.fileName)) == spec.fileSize {
                prepareDrafter(spec)
            }
            return
        }

        self.task = nil
        if let pkg = target.exl3Package {
            let file = activeExl3File
            activeExl3File = nil
            let dir = folder.appendingPathComponent(pkg.directoryName)
            if let error = error as NSError? {
                if let file, let data = error.userInfo[NSURLSessionDownloadTaskResumeData] as? Data {
                    try? data.write(to: support.appendingPathComponent("\(target.rawValue)-\(file.name).resume"))
                }
                phase = error.code == NSURLErrorCancelled
                    ? .missing
                    : .failed("Download stopped: \(error.localizedDescription)")
            } else if let moveError {
                phase = .failed(moveError)
            } else {
                startNextExl3File(pkg, in: dir)
            }
            return
        }

        if let error = error as NSError? {
            if let data = error.userInfo[NSURLSessionDownloadTaskResumeData] as? Data {
                try? data.write(to: resumeURL)
            }
            phase = error.code == NSURLErrorCancelled
                ? .missing
                : .failed("Download stopped: \(error.localizedDescription)")
        } else if let moveError {
            phase = .failed(moveError)
        } else {
            prepareTarget()
        }
    }

    #if os(iOS)
    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        backgroundCompletion?()
        backgroundCompletion = nil
    }
    #endif
}
