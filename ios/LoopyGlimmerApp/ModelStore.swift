import Combine
import CryptoKit
import Foundation

/// Gets the target model (and optional DFlash-2 speculative drafter) onto the phone: downloads the
/// GGUF, verifies SHA-256, builds a lean `.lpack` + `.head1b` + slim GGUF, and deletes the full
/// GGUF after conversion. Both targets can share the same drafter.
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
        case ora, wsp

        static var selected: Target {
            Target(rawValue: UserDefaults.standard.string(forKey: "glimmerTarget") ?? "") ?? .ora
        }

        var other: Target { self == .ora ? .wsp : .ora }
        var title: String { self == .ora ? "Ora" : "WSP IQ3" }
        var fileName: String {
            self == .ora ? "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf"
                : "Muse-Glimmer-1.5-30B-Uncensored-IQ3_S_RCO-WSP-v4-Baked.gguf"
        }
        var slimFileName: String { String(fileName.dropLast(5)) + ".slim.gguf" }
        var fileSize: Int64 { self == .ora ? 8_878_685_888 : 11_345_303_872 }
        var fileSHA256: String {
            self == .ora ? "4d89510f733a0d9ef08eda22157f7ac7df6e1fdd0c3c3186085c9bb68a6567f8"
                : "e8e2b47def4ff68817aa3a04807532d5aa098a33a96b53d68b6126b062d744a2"
        }
        var source: URL {
            let path = self == .ora
                ? "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/58f7004c2a7fec4c466aa8ea4522209f01e1b626"
                : "jstarks/Muse-Glimmer-1.5-30B-Weight-Space-Programming/resolve/59a53ebf63cf89ebc9b6332a69c8a6a05d0cfebe"
            return URL(string: "https://huggingface.co/\(path)/\(fileName)")!
        }
        var leanPackSize: Int64 { self == .ora ? 7_920_000_000 : 9_500_000_000 }
        // Layers, embeddings, output, tokenizer and shortlist. The drafter is shared.
        var retained: Int64 { self == .ora ? 9_060_000_000 : 11_600_000_000 }
        var setupSize: Int64 { fileSize + retained + 500_000_000 }
        var verifiedKey: String { self == .ora ? "verified" : "verifiedWSP" }
        var resumeFile: String { self == .ora ? "model.resume" : "wsp.resume" }
    }

    @Published private(set) var target: Target = .selected
    static let sessionID = "loopy.model-download"

    // Compact DFlash-2 speculative drafter (~887 MiB, 0% accuracy loss via exact target verification).
    static let drafterFileName = "dflash-Muse-Glimmer-1.5-30B-Q2_K_S-MIX.gguf"
    static let drafterSlimFileName = "dflash-Muse-Glimmer-1.5-30B-Q2_K_S-MIX.slim.gguf"
    static let drafterFileSize: Int64 = 930_578_688
    static let drafterFileSHA256 = "119463eefd2066e19f1869dd7f10d89cae71f3a0ae9598b1cfe6bebb3fc0109a"
    static let drafterSource = URL(string:
        "https://huggingface.co/prakharprasad/Muse-Glimmer-1.5-30B-DFlash2-Q2_K_S-MIX-GGUF/resolve/5b446eed53fd6feff4dbba4136fed7ef65015035/\(drafterFileName)")!
    static let drafterSessionID = "loopy.drafter-download"

    @Published private(set) var phase: Phase = .missing
    @Published private(set) var drafterPhase: DrafterPhase = .idle
    /// Set by the app delegate while iOS wakes the app for download events.
    var backgroundCompletion: (() -> Void)?

    let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    var fullModelURL: URL { folder.appendingPathComponent(target.fileName) }
    var slimModelURL: URL { folder.appendingPathComponent(target.slimFileName) }
    var modelURL: URL {
        FileManager.default.fileExists(atPath: slimModelURL.path) ? slimModelURL : fullModelURL
    }
    var fullDrafterURL: URL { folder.appendingPathComponent(Self.drafterFileName) }
    var drafterSlimURL: URL { folder.appendingPathComponent(Self.drafterSlimFileName) }
    var drafterPath: String? {
        guard drafterPhase == .ready else { return nil }
        if FileManager.default.fileExists(atPath: drafterSlimURL.path) { return drafterSlimURL.path }
        if FileManager.default.fileExists(atPath: fullDrafterURL.path) { return fullDrafterURL.path }
        return nil
    }
    var drafterStatusDescription: String {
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
    private var drafterTask: URLSessionDownloadTask?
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

    /// Called after the engine has let go of the former model and the transfer queues are idle.
    func select(_ new: Target) {
        guard new != target, canSwitch else { return }
        UserDefaults.standard.set(new.rawValue, forKey: "glimmerTarget")
        target = new
        attemptedTargetMigration = false
        moveError = nil
        phase = .missing
        restoreSelection()
    }

    private func restoreSelection() {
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

    var canResume: Bool { FileManager.default.fileExists(atPath: resumeURL.path) }

    // MARK: Target actions

    /// Downloads if the model is not there yet, otherwise retries checking and preparing it.
    func start() {
        guard !isBusy else { return }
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

    func pauseDownload() {
        task?.cancel(byProducingResumeData: { _ in })
    }

    /// Delete only this target. Keep the drafter while another model is installed.
    func deleteFiles() {
        guard canSwitch else { return }
        let fm = FileManager.default
        for url in [slimModelURL, fullModelURL, resumeURL] { try? fm.removeItem(at: url) }
        UserDefaults.standard.removeObject(forKey: target.verifiedKey)
        attemptedTargetMigration = false
        let other = target.other
        if ![other.slimFileName, other.fileName].contains(where: { fm.fileExists(atPath: folder.appendingPathComponent($0).path) }) {
            for url in [drafterSlimURL, fullDrafterURL] { try? fm.removeItem(at: url) }
            UserDefaults.standard.removeObject(forKey: "verifiedDrafter")
            attemptedDrafterMigration = false
            drafterPhase = .idle
        }
        pruneOrphanedPacks()
        phase = .missing
    }

    // MARK: Drafter download & slim prepare (non-blocking background speedup)

    func ensureDrafter() {
        guard phase == .ready else { return }
        checkDrafter(autoPrepare: true)
        switch drafterPhase {
        case .idle, .failed: break
        case .downloading, .preparing, .ready: return
        }
        if let free = freeSpace(), free < Self.drafterFileSize * 2 + 500_000_000 {
            drafterPhase = .failed("Not enough free storage for the 0.9 GB fast drafter.")
            return
        }
        try? FileManager.default.removeItem(at: fullDrafterURL)
        drafterPhase = .downloading(0)
        drafterTask = drafterSession.downloadTask(with: Self.drafterSource)
        drafterTask?.resume()
    }

    private func checkDrafter(autoPrepare: Bool) {
        if hasReadySlimDrafter() {
            if FileManager.default.fileExists(atPath: fullDrafterURL.path) {
                try? FileManager.default.removeItem(at: fullDrafterURL)
            }
            if !attemptedDrafterMigration && needsMigration(drafterSlimURL, isDrafter: true) {
                // Skip optional in-place drafter migration when free space is tight (<1 GB, needed
                // for atomic temp-file + rename `.lpack` upgrade) and keep using the existing files.
                if let free = freeSpace(), free < 1_000_000_000 {
                    attemptedDrafterMigration = true
                    drafterPhase = .ready
                    return
                }
                if autoPrepare { migrateDrafter() }
                return
            }
            drafterPhase = .ready
        } else if autoPrepare && fileLength(fullDrafterURL) == Self.drafterFileSize {
            prepareDrafter()
        }
    }

    private func migrateDrafter() {
        attemptedDrafterMigration = true
        drafterPhase = .preparing
        drafterWork.async { [self] in
            let need: Int64 = 1_000_000_000
            if let free = freeSpace(), free < need {
                // Tight on free space: keep using the existing drafter file cleanly.
                DispatchQueue.main.async { self.drafterPhase = .ready }
                return
            }
            var err = [CChar](repeating: 0, count: 512)
            let rc = loopy_glimmer_migrate_slim(
                drafterSlimURL.path, folder.path, true,
                nil, nil, &err, err.count)
            guard rc == 0 else {
                removeLeftovers()
                if hasReadySlimDrafter() {
                    DispatchQueue.main.async { self.drafterPhase = .ready }
                } else {
                    let msg = String(cString: err)
                    DispatchQueue.main.async { self.drafterPhase = .failed(msg) }
                }
                return
            }
            excludeFromBackup(drafterSlimURL)
            for url in contents() where url.pathExtension == "lpack" { excludeFromBackup(url) }
            pruneOrphanedPacks()
            DispatchQueue.main.async { self.drafterPhase = .ready }
        }
    }

    private func prepareDrafter() {
        drafterPhase = .preparing
        excludeFromBackup(fullDrafterURL)
        drafterWork.async { [self] in
            if UserDefaults.standard.string(forKey: "verifiedDrafter") != Self.drafterFileSHA256 {
                do {
                    let sum = try sha256(of: fullDrafterURL, totalSize: Self.drafterFileSize, reportProgress: false)
                    guard sum == Self.drafterFileSHA256 else {
                        try? FileManager.default.removeItem(at: fullDrafterURL)
                        DispatchQueue.main.async { self.drafterPhase = .failed("Drafter download damaged.") }
                        return
                    }
                    UserDefaults.standard.set(sum, forKey: "verifiedDrafter")
                } catch {
                    DispatchQueue.main.async { self.drafterPhase = .failed(error.localizedDescription) }
                    return
                }
            }
            var err = [CChar](repeating: 0, count: 512)
            let rc = loopy_glimmer_prepare_slim(
                fullDrafterURL.path, folder.path, drafterSlimURL.path, true,
                nil, nil, &err, err.count)
            guard rc == 0 else {
                let msg = String(cString: err)
                DispatchQueue.main.async { self.drafterPhase = .failed(msg) }
                return
            }
            try? FileManager.default.removeItem(at: fullDrafterURL)
            excludeFromBackup(drafterSlimURL)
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
            if let free = freeSpace(), free < target.leanPackSize + 500_000_000 {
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

    private func set(_ new: Phase) {
        DispatchQueue.main.async { self.phase = new }
    }

    private func sha256(of url: URL, totalSize: Int64, reportProgress: Bool) throws -> String {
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
            if reportProgress { set(.verifying(Double(done) / Double(totalSize))) }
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

    /// Removes any `.lpack` / `.head1b` whose fingerprint no longer matches an installed model.
    private func pruneOrphanedPacks() {
        var keep = Set<String>()
        let targets = Target.allCases.flatMap { [$0.slimFileName, $0.fileName] }
        let models = targets.map { folder.appendingPathComponent($0) } + [drafterSlimURL, fullDrafterURL]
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

    private func hasReadySlimTarget() -> Bool {
        guard FileManager.default.fileExists(atPath: slimModelURL.path) else { return false }
        if let fp = packFingerprint(of: slimModelURL) {
            return FileManager.default.fileExists(atPath: folder.appendingPathComponent("\(fp).lpack").path)
        }
        return false
    }

    private func hasReadySlimDrafter() -> Bool {
        guard FileManager.default.fileExists(atPath: drafterSlimURL.path) else { return false }
        if let fp = packFingerprint(of: drafterSlimURL) {
            return FileManager.default.fileExists(atPath: folder.appendingPathComponent("\(fp).lpack").path)
        }
        return contents().contains {
            $0.pathExtension == "lpack" && (fileLength($0) ?? 0) > 500_000_000 && (fileLength($0) ?? 0) < 1_500_000_000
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
            drafterPhase = .downloading(Double(totalBytesWritten) / Double(Self.drafterFileSize))
            return
        }
        guard downloadTask === task else { return }
        let now = Date()
        let elapsed = now.timeIntervalSince(speedMark.time)
        guard elapsed >= 1 else { return }
        if speedMark.bytes > 0 { speedMark.rate = Double(totalBytesWritten - speedMark.bytes) / elapsed }
        speedMark = (now, totalBytesWritten, max(0, speedMark.rate))
        phase = .downloading(done: totalBytesWritten, bytesPerSecond: speedMark.rate)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
        if downloadTask === drafterTask {
            guard (200..<300).contains(status), fileLength(location) == Self.drafterFileSize else {
                drafterPhase = .failed("Drafter download failed (HTTP \(status)).")
                return
            }
            do {
                try? FileManager.default.removeItem(at: fullDrafterURL)
                try FileManager.default.moveItem(at: location, to: fullDrafterURL)
                UserDefaults.standard.removeObject(forKey: "verifiedDrafter")
            } catch {
                drafterPhase = .failed("Could not save drafter: \(error.localizedDescription)")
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
            if let error = error as NSError? {
                if error.code != NSURLErrorCancelled {
                    drafterPhase = .failed("Drafter download stopped: \(error.localizedDescription)")
                } else {
                    drafterPhase = .idle
                }
            } else if fileLength(fullDrafterURL) == Self.drafterFileSize {
                prepareDrafter()
            }
            return
        }

        self.task = nil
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
