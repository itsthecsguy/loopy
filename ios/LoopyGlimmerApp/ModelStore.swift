import Combine
import CryptoKit
import Foundation

/// Gets the model onto the phone: downloads the GGUF, checks it, and builds the packed copy the fast
/// kernels need. Everything lives in the app's Documents folder, so files can also be copied in from Finder.
final class ModelStore: NSObject, ObservableObject {
    enum Phase: Equatable {
        case missing
        case downloading(done: Int64, bytesPerSecond: Double)
        case verifying(Double)
        case preparing(Double)
        case ready
        case failed(String)
    }

    static let fileName = "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf"
    static let fileSize: Int64 = 8_878_685_888
    static let fileSHA256 = "4d89510f733a0d9ef08eda22157f7ac7df6e1fdd0c3c3186085c9bb68a6567f8"
    static let packSize: Int64 = 9_071_247_360
    /// Room for the 1-bit head cache and some slack.
    static let spare: Int64 = 1_000_000_000
    // Pinned to one commit, so the file always matches the checksum above.
    static let source = URL(string:
        "https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/58f7004c2a7fec4c466aa8ea4522209f01e1b626/\(fileName)")!
    static let sessionID = "loopy.model-download"

    @Published private(set) var phase: Phase = .missing
    /// Set by the app delegate while iOS wakes the app for download events.
    var backgroundCompletion: (() -> Void)?

    let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    var modelURL: URL { folder.appendingPathComponent(Self.fileName) }

    private let work = DispatchQueue(label: "loopy.model-store", qos: .userInitiated)
    private let resumeURL: URL
    private var task: URLSessionDownloadTask?
    private var speedMark = (time: Date.distantPast, bytes: Int64(0), rate: 0.0)
    private var moveError: String?
    private lazy var session: URLSession = {
        let config = URLSessionConfiguration.background(withIdentifier: Self.sessionID)
        config.allowsCellularAccess = false
        config.isDiscretionary = false
        config.sessionSendsLaunchEvents = true
        return URLSession(configuration: config, delegate: self, delegateQueue: .main)
    }()

    override init() {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        try? FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        resumeURL = support.appendingPathComponent("model.resume")
        super.init()
        removeLeftovers()
        if fileLength(modelURL) == Self.fileSize {
            prepare()
        } else {
            // Picks up a download that kept running while the app was closed.
            session.getAllTasks { [weak self] tasks in
                DispatchQueue.main.async {
                    guard let self, self.task == nil,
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

    // MARK: Actions

    /// Downloads if the model is not there yet, otherwise retries checking and preparing it.
    func start() {
        guard !isBusy else { return }
        if fileLength(modelURL) == Self.fileSize {
            prepare()
            return
        }
        let need = Self.fileSize + Self.packSize + Self.spare
        if let free = freeSpace(), free < need {
            phase = .failed("Not enough storage: \(Self.gb(need)) needed, \(Self.gb(free)) free.")
            return
        }
        try? FileManager.default.removeItem(at: modelURL)
        if let data = try? Data(contentsOf: resumeURL) {
            try? FileManager.default.removeItem(at: resumeURL)
            task = session.downloadTask(withResumeData: data)
        } else {
            task = session.downloadTask(with: Self.source)
        }
        speedMark = (.distantPast, 0, 0)
        moveError = nil
        phase = .downloading(done: 0, bytesPerSecond: 0)
        task?.resume()
    }

    func pauseDownload() {
        // The resume data arrives in `didCompleteWithError`.
        task?.cancel(byProducingResumeData: { _ in })
    }

    /// Frees the storage. The engine must have been unloaded first.
    func deleteFiles() {
        guard !isBusy else { return }
        for url in contents() where ["gguf", "lpack", "head1b"].contains(url.pathExtension) {
            try? FileManager.default.removeItem(at: url)
        }
        try? FileManager.default.removeItem(at: resumeURL)
        UserDefaults.standard.removeObject(forKey: "verified")
        phase = .missing
    }

    // MARK: Checking and preparing

    private func prepare() {
        phase = .verifying(0)
        excludeFromBackup(modelURL)
        work.async { [self] in
            if UserDefaults.standard.string(forKey: "verified") != Self.fileSHA256 {
                do {
                    let sum = try sha256(of: modelURL)
                    guard sum == Self.fileSHA256 else {
                        try? FileManager.default.removeItem(at: modelURL)
                        set(.failed("The model file is damaged and was removed. Download it again."))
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
            let rc = loopy_glimmer_prepare(modelURL.path, folder.path, { done, total, user in
                guard let user, total > 0 else { return true }
                let store = Unmanaged<ModelStore>.fromOpaque(user).takeUnretainedValue()
                let fraction = Double(done) / Double(total)
                DispatchQueue.main.async {
                    // Calls come from several threads, so ignore late, smaller values.
                    if case .preparing(let old) = store.phase, fraction > old { store.phase = .preparing(fraction) }
                }
                return true
            }, me, &err, err.count)
            guard rc == 0 else {
                set(.failed(String(cString: err)))
                return
            }
            for url in contents() where url.pathExtension == "lpack" { excludeFromBackup(url) }
            set(.ready)
        }
    }

    private func set(_ new: Phase) {
        DispatchQueue.main.async { self.phase = new }
    }

    private func sha256(of url: URL) throws -> String {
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
            set(.verifying(Double(done) / Double(Self.fileSize)))
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    // MARK: Files

    private func contents() -> [URL] {
        (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
    }

    /// Half-written packs from a run that was closed midway.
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
        let now = Date()
        let elapsed = now.timeIntervalSince(speedMark.time)
        guard elapsed >= 1 else { return }
        if speedMark.bytes > 0 { speedMark.rate = Double(totalBytesWritten - speedMark.bytes) / elapsed }
        speedMark = (now, totalBytesWritten, max(0, speedMark.rate))
        phase = .downloading(done: totalBytesWritten, bytesPerSecond: speedMark.rate)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        // An HTTP error page also ends up here. The temporary file is gone once this returns.
        let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status), fileLength(location) == Self.fileSize else {
            moveError = "The download failed (HTTP \(status)). Try again."
            return
        }
        do {
            try? FileManager.default.removeItem(at: modelURL)
            try FileManager.default.moveItem(at: location, to: modelURL)
            UserDefaults.standard.removeObject(forKey: "verified")
        } catch {
            moveError = "Could not save the model: \(error.localizedDescription)"
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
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
            prepare()
        }
    }

    #if os(iOS)
    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        backgroundCompletion?()
        backgroundCompletion = nil
    }
    #endif
}
