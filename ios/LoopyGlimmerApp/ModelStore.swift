import Combine
import CryptoKit
import Foundation

/// Gets the target model (and optional DFlash-2 speculative drafter) onto the phone: downloads the
/// GGUF in ranges checked by SHA-256, builds a lean `.lpack` + `.head1b` + slim GGUF, and deletes the full
/// GGUF so the phone keeps ~9 GB instead of ~18 GB.
final class ModelStore: NSObject, ObservableObject {
    enum Phase: Equatable {
        case missing
        case downloading(done: Int64, bytesPerSecond: Double)
        case verifying(Double)
        case preparing(Double)
        case ready
        case failed(String)
        case deleting
    }

    enum DrafterPhase: Equatable {
        case idle
        case downloading(Double)
        case preparing
        case ready
        case failed(String)
    }

    static let fileName = "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf"
    static let slimFileName = "Muse-Glimmer-1.5-30B-Ora-2.5bpw.slim.gguf"
    static let fileSize: Int64 = 8_878_685_888
    static let fileSHA256 = "4d89510f733a0d9ef08eda22157f7ac7df6e1fdd0c3c3186085c9bb68a6567f8"
    static let leanPackSize: Int64 = 8_110_000_000
    /// Room for slim GGUF (~0.97 GB), 1-bit head (~0.17 GB), drafter (~0.93 GB), and slack.
    static let spare: Int64 = 1_500_000_000
    // Pinned to one commit so the downloaded file always matches the checksum above.
    static let source = URL(string:
        "https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/58f7004c2a7fec4c466aa8ea4522209f01e1b626/\(fileName)")!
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

    let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    var fullModelURL: URL { folder.appendingPathComponent(Self.fileName) }
    var slimModelURL: URL { folder.appendingPathComponent(Self.slimFileName) }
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
    private let targetDownload: RangeDownload
    private let drafterDownload: RangeDownload
    private var speedMark = (time: Date.distantPast, bytes: Int64(0), rate: 0.0)
    /// The target model has been loaded once, so packing the drafter no longer competes with that for memory.
    private var mayPrepareDrafter = false
    private var attemptedTargetMigration = false
    private var attemptedDrafterMigration = false
    /// Set by `deleteFiles()`. It is only replaced once `work` and `drafterWork` have stopped.
    private var stop = StopFlag()

    override init() {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        try? FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        targetDownload = RangeDownload(
            source: Self.source, destination: folder.appendingPathComponent(Self.fileName),
            hashes: .bundled(Self.fileName, size: Self.fileSize, sha256: Self.fileSHA256),
            sessionID: Self.sessionID, qos: .userInitiated,
            legacyResume: support.appendingPathComponent("model.resume"))
        drafterDownload = RangeDownload(
            source: Self.drafterSource, destination: folder.appendingPathComponent(Self.drafterFileName),
            hashes: .bundled(Self.drafterFileName, size: Self.drafterFileSize, sha256: Self.drafterFileSHA256),
            sessionID: Self.drafterSessionID, qos: .utility)
        super.init()
        targetDownload.onEvent = { [unowned self] in targetEvent($0) }
        drafterDownload.onEvent = { [unowned self] in drafterEvent($0) }
        removeLeftovers()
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
        } else if fileLength(fullModelURL) == Self.fileSize {
            // Build 2 -> Build 3 seamless migration: rebuild lean pack + slim GGUF and delete full GGUF.
            prepareTarget()
        } else if targetDownload.isWanted {
            phase = .downloading(done: targetDownload.bytesOnDisk, bytesPerSecond: 0)
        }
        if drafterDownload.isWanted, drafterPhase == .idle { drafterPhase = .downloading(drafterFraction) }
    }

    var isBusy: Bool {
        switch phase {
        case .downloading, .verifying, .preparing, .deleting: return true
        case .missing, .ready, .failed: return false
        }
    }

    var canResume: Bool { targetDownload.canResume }

    /// iOS woke the app because transfers of one of the two sessions ended.
    func handleBackgroundEvents(_ sessionID: String, _ completion: @escaping () -> Void) {
        switch sessionID {
        case Self.sessionID: targetDownload.handleBackgroundEvents(completion)
        case Self.drafterSessionID: drafterDownload.handleBackgroundEvents(completion)
        default: completion()
        }
    }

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
        if fileLength(fullModelURL) == Self.fileSize {
            prepareTarget()
            return
        }
        let need = Self.fileSize + Self.leanPackSize + Self.spare - targetDownload.bytesOnDisk
        if let free = freeSpace(), free < need {
            phase = .failed("Not enough storage: \(Self.gb(need)) needed during setup (\(Self.gb(Self.leanPackSize + 1_150_000_000)) kept afterward), \(Self.gb(free)) free.")
            return
        }
        try? FileManager.default.removeItem(at: fullModelURL)
        speedMark = (.distantPast, 0, 0)
        phase = .downloading(done: targetDownload.bytesOnDisk, bytesPerSecond: 0)
        targetDownload.start()
    }

    func pauseDownload() {
        targetDownload.pause()
    }

    /// Frees all model and drafter storage, whatever is going on. The engine must have been unloaded first.
    func deleteFiles() {
        guard phase != .deleting else { return }
        stop.set()
        phase = .deleting
        targetDownload.discard()
        drafterDownload.discard()
        work.async { [self] in
            // Checking and packing stop at their next block. Deleting after that leaves nothing behind.
            drafterWork.sync {}
            removeLeftovers()
            for url in contents() where ["gguf", "lpack", "head1b"].contains(url.pathExtension) {
                try? FileManager.default.removeItem(at: url)
            }
            DispatchQueue.main.async { [self] in
                UserDefaults.standard.removeObject(forKey: "verified")
                UserDefaults.standard.removeObject(forKey: "verifiedDrafter")
                attemptedTargetMigration = false
                attemptedDrafterMigration = false
                stop = StopFlag()
                drafterPhase = .idle
                phase = .missing
            }
        }
    }

    // MARK: Drafter download & slim prepare (non-blocking background speedup)

    func ensureDrafter() {
        guard phase == .ready else { return }
        mayPrepareDrafter = true
        checkDrafter(autoPrepare: true)
        switch drafterPhase {
        case .idle, .failed: break
        case .downloading, .preparing, .ready: return
        }
        if let free = freeSpace(), free < Self.drafterFileSize * 2 + 500_000_000 - drafterDownload.bytesOnDisk {
            drafterPhase = .failed("Not enough free storage for the 0.9 GB fast drafter.")
            return
        }
        try? FileManager.default.removeItem(at: fullDrafterURL)
        drafterPhase = .downloading(drafterFraction)
        drafterDownload.start()
    }

    /// Deletes what there is of the drafter download and starts over. The model stays.
    func restartDrafter() {
        guard phase == .ready, drafterPhase != .preparing, drafterPhase != .ready else { return }
        drafterDownload.discard()
        try? FileManager.default.removeItem(at: fullDrafterURL)
        drafterPhase = .idle
        ensureDrafter()
    }

    private func checkDrafter(autoPrepare: Bool) {
        if hasReadySlimDrafter() {
            if FileManager.default.fileExists(atPath: fullDrafterURL.path) {
                try? FileManager.default.removeItem(at: fullDrafterURL)
            }
            if !attemptedDrafterMigration && needsMigration(drafterSlimURL, isDrafter: true) {
                // Skip optional in-place drafter migration when free space is tight (<200 MB) and
                // keep using the existing drafter file cleanly instead of failing.
                if let free = freeSpace(), free < 200_000_000 {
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
            let need: Int64 = 200_000_000
            if let free = freeSpace(), free < need {
                // Tight on free space: keep using the existing drafter file cleanly.
                DispatchQueue.main.async { self.drafterPhase = .ready }
                return
            }
            var err = [CChar](repeating: 0, count: 512)
            let me = Unmanaged.passUnretained(self).toOpaque()
            let rc = loopy_glimmer_migrate_slim(
                drafterSlimURL.path, folder.path, true,
                { _, _, user in
                    guard let user else { return true }
                    return !Unmanaged<ModelStore>.fromOpaque(user).takeUnretainedValue().stop.isSet
                },
                me, &err, err.count)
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
                        DispatchQueue.main.async {
                            guard self.phase != .deleting else { return }
                            self.drafterDownload.adopt(self.fullDrafterURL)
                            self.drafterPhase = .downloading(0)
                            self.drafterDownload.start()
                        }
                        return
                    }
                    UserDefaults.standard.set(sum, forKey: "verifiedDrafter")
                } catch {
                    DispatchQueue.main.async { self.drafterPhase = .failed(error.localizedDescription) }
                    return
                }
            }
            var err = [CChar](repeating: 0, count: 512)
            let me = Unmanaged.passUnretained(self).toOpaque()
            let rc = loopy_glimmer_prepare_slim(
                fullDrafterURL.path, folder.path, drafterSlimURL.path, true,
                { _, _, user in
                    guard let user else { return true }
                    return !Unmanaged<ModelStore>.fromOpaque(user).takeUnretainedValue().stop.isSet
                },
                me, &err, err.count)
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
                    guard self.phase != .deleting else { return }
                    self.phase = .ready
                    self.checkDrafter(autoPrepare: false)
                }
            }
            if let free = freeSpace(), free < Self.leanPackSize + 500_000_000 {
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
                    return !store.stop.isSet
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
            // If upgrading from Build 2, remove any old full-size .lpack (>8.6 GB) first so we
            // reclaim 9 GB immediately before writing the lean pack.
            for url in contents() where url.pathExtension == "lpack" {
                if (fileLength(url) ?? 0) > 8_600_000_000 {
                    try? FileManager.default.removeItem(at: url)
                }
            }

            if UserDefaults.standard.string(forKey: "verified") != Self.fileSHA256 {
                do {
                    let sum = try sha256(of: fullModelURL, totalSize: Self.fileSize, reportProgress: true)
                    guard sum == Self.fileSHA256 else {
                        // Keep the good ranges and download only the damaged ones again.
                        DispatchQueue.main.async {
                            guard self.phase != .deleting else { return }
                            self.targetDownload.adopt(self.fullModelURL)
                            self.phase = .downloading(done: 0, bytesPerSecond: 0)
                            self.targetDownload.start()
                        }
                        return
                    }
                    UserDefaults.standard.set(sum, forKey: "verified")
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
                    return !store.stop.isSet
                },
                me, &err, err.count)
            guard rc == 0 else {
                set(.failed(String(cString: err)))
                return
            }
            // Delete the original 8.9 GB full GGUF now that lean .lpack + .head1b + slim GGUF are synced.
            try? FileManager.default.removeItem(at: fullModelURL)
            excludeFromBackup(slimModelURL)
            for url in contents() where ["lpack", "head1b"].contains(url.pathExtension) { excludeFromBackup(url) }
            pruneOrphanedPacks()
            set(.ready)
        }
    }

    private func set(_ new: Phase) {
        DispatchQueue.main.async {
            if self.phase != .deleting { self.phase = new }
        }
    }

    private func sha256(of url: URL, totalSize: Int64, reportProgress: Bool) throws -> String {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        var done: Int64 = 0
        while true {
            try stop.check()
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
        for url in [slimModelURL, fullModelURL, drafterSlimURL, fullDrafterURL] {
            if let fp = packFingerprint(of: url) { keep.insert(fp) }
        }
        guard !keep.isEmpty else { return }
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
        return contents().contains { $0.pathExtension == "lpack" && (fileLength($0) ?? 0) > 5_000_000_000 }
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

// MARK: Download events

private extension ModelStore {
    var drafterFraction: Double { Double(drafterDownload.bytesOnDisk) / Double(Self.drafterFileSize) }

    func targetEvent(_ event: RangeDownload.Event) {
        switch event {
        case .progress(let done):
            let now = Date()
            let elapsed = now.timeIntervalSince(speedMark.time)
            guard elapsed >= 1 else { return }
            if speedMark.bytes > 0 { speedMark.rate = Double(done - speedMark.bytes) / elapsed }
            speedMark = (now, done, max(0, speedMark.rate))
            phase = .downloading(done: done, bytesPerSecond: speedMark.rate)
        case .paused:
            phase = .missing
        case .failed(let message):
            phase = .failed(message)
        case .finished:
            // Every range was hashed as stored, so the whole file needs no second pass.
            UserDefaults.standard.set(Self.fileSHA256, forKey: "verified")
            prepareTarget()
        }
    }

    func drafterEvent(_ event: RangeDownload.Event) {
        switch event {
        case .progress:
            drafterPhase = .downloading(drafterFraction)
        case .paused:
            drafterPhase = .idle
        case .failed(let message):
            drafterPhase = .failed(message)
        case .finished:
            UserDefaults.standard.set(Self.drafterFileSHA256, forKey: "verifiedDrafter")
            if mayPrepareDrafter { prepareDrafter() } else { drafterPhase = .idle }
        }
    }
}
