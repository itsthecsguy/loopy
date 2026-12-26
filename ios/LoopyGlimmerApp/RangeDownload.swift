import CryptoKit
import Foundation
import UIKit

/// SHA-256 of a file and of each `chunk`-sized range of it, from `range-hashes.json` in the app bundle.
struct RangeHashes: Decodable {
    let size: Int64
    let sha256: String
    let chunk: Int64
    let chunks: [String]

    static func bundled(_ name: String, size: Int64, sha256: String) -> RangeHashes {
        guard let url = Bundle.main.url(forResource: "range-hashes", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let entry = (try? JSONDecoder().decode([String: RangeHashes].self, from: data))?[name],
              entry.size == size, entry.sha256 == sha256, entry.chunk > 0,
              Int64(entry.chunks.count) == (size + entry.chunk - 1) / entry.chunk
        else { preconditionFailure("range-hashes.json is missing or does not match \(name)") }
        return entry
    }

    func offset(_ i: Int) -> Int64 { Int64(i) * chunk }
    func length(_ i: Int) -> Int64 { min(chunk, size - offset(i)) }
    func length(_ span: Span) -> Int64 { min(Int64(span.count) * chunk, size - offset(span.first)) }
}

/// Neighbouring chunks that one request fetches.
struct Span: Hashable {
    let first: Int
    let count: Int

    init(_ first: Int, _ count: Int) {
        self.first = first
        self.count = count
    }

    /// Reads `text` back, for tasks and files that outlived the app.
    init?(_ text: String?, in hashes: RangeHashes) {
        let parts = (text ?? "").split(separator: "+").compactMap { Int($0) }
        guard parts.count == 2, parts[0] >= 0, parts[1] > 0, parts[0] + parts[1] <= hashes.chunks.count else { return nil }
        self.init(parts[0], parts[1])
    }

    var text: String { "\(first)+\(count)" }
    var chunks: Range<Int> { first..<first + count }
}

/// Tells work on another thread to stop. Setting it also makes the results of that work worthless.
final class StopFlag {
    private let lock = NSLock()
    private var value = false

    var isSet: Bool { lock.withLock { value } }
    func set() { lock.withLock { value = true } }
    func check() throws { if isSet { throw CancellationError() } }
}

/// Downloads one large file in ranges, in a background session, so a fault costs one range at most.
///
/// Every range is requested from the original URL, which redirects to a link that expires after an hour.
/// A finished range is moved into `folder`. Each chunk in it is copied to its place in one partial file,
/// read back from storage and hashed. Only then does `state.json` list the chunk, so the file is complete
/// exactly when every chunk is listed. Everything except `io` work runs on the main thread.
///
/// iOS wakes a suspended app only when its whole queue is done, and then delays what the app adds, by a
/// minute at first and longer each time. It also runs all queued requests at once over HTTP/2. So the app
/// asks for single chunks while it is in front, and queues a few long ranges when it leaves the screen.
final class RangeDownload: NSObject {
    enum Event {
        case progress(Int64)
        case paused
        case failed(String)
        case finished
    }

    private struct Resume: Codable {
        var data: Data
        var bytes: Int64
    }

    private struct State: Codable {
        var sha256: String
        var done: Set<Int> = []
        /// The user asked for the download and it has neither finished, failed nor been paused.
        var wanted = false
        /// `part` began as one long download whose chunks are not all checked yet.
        var unchecked = false
        /// Interrupted ranges, by the text of their span.
        var resume: [String: Resume] = [:]
        /// Bytes per second of the latest run.
        var rate: Double?
    }

    /// Requests in flight in front, and as many again when the app leaves the screen.
    private static let requests = 4
    /// Seconds in which queued ranges should be done. Their links last 3,600.
    private static let linkTime = 3_000.0
    private static let maxTries = 12
    private static let maxDamaged = 4
    /// Description of a task that fetches the whole file instead of one range.
    private static let whole = "whole"

    var onEvent: ((Event) -> Void)?

    private let source: URL
    private let destination: URL
    private let hashes: RangeHashes
    private let sessionID: String
    /// Resume data of the single whole-file download that builds up to 12 used.
    private let legacyResume: URL?
    private let folder: URL
    private let io: DispatchQueue
    private var state: State
    private var session: URLSession!
    private var active: [Span: (task: URLSessionTask, bytes: Int64)] = [:]
    private var wholeTask: (task: URLSessionTask, bytes: Int64)?
    /// Finished ranges in the folder whose chunks are not all in `part` yet.
    private var staged = Set<Span>()
    private var checking = Set<Span>()
    private var cancelled = Set<Int>()
    /// Cancelled by `discard()`, so nothing they still deliver may be kept.
    private var dropped = Set<Int>()
    /// `discard()` ran before iOS listed its transfers, so those belong to the deleted download.
    private var dropsKept = false
    /// Set by `discard()`, which then puts a new one here. Everything asynchronous looks at the one it started with.
    private var stop = StopFlag()
    private var tries: [Span: Int] = [:]
    private var damaged: [Int: Int] = [:]
    private var holdUntil = Date.distantPast
    /// The transfers iOS kept are in `active`.
    private var listed = false
    private var eventsDelivered = false
    private var attached = false
    private var adopting = false
    private var finishing = false
    /// The server has answered a range request with that range.
    private var rangesWork = false
    private var inFront = false
    private var meter: (start: Date, bytes: Int64)?
    private var reported = Date.distantPast
    private var backgroundCompletions: [() -> Void] = []

    private var part: URL { folder.appendingPathComponent("part") }
    private var wholeFile: URL { folder.appendingPathComponent(Self.whole) }
    private var stateFile: URL { folder.appendingPathComponent("state.json") }
    private func incoming(_ span: Span) -> URL { folder.appendingPathComponent("range-\(span.text)") }

    init(
        source: URL, destination: URL, hashes: RangeHashes, sessionID: String, qos: DispatchQoS,
        legacyResume: URL? = nil,
        root: URL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0],
        configuration: URLSessionConfiguration? = nil
    ) {
        self.source = source
        self.destination = destination
        self.hashes = hashes
        self.sessionID = sessionID
        self.legacyResume = legacyResume
        io = DispatchQueue(label: sessionID, qos: qos)
        folder = root.appendingPathComponent("downloads/\(sessionID)")
        state = State(sha256: hashes.sha256)
        super.init()
        load()
        let config = configuration ?? .background(withIdentifier: sessionID)
        config.allowsCellularAccess = false
        config.isDiscretionary = false
        config.sessionSendsLaunchEvents = true
        config.httpMaximumConnectionsPerHost = Self.requests
        session = URLSession(configuration: config, delegate: self, delegateQueue: .main)
        session.getAllTasks { tasks in DispatchQueue.main.async { self.attach(tasks) } }
        for (name, active) in [
            (UIApplication.didBecomeActiveNotification, true), (UIApplication.willResignActiveNotification, false),
        ] {
            NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                self?.inFront = active
                self?.fill()
            }
        }
    }

    var isWanted: Bool { state.wanted }

    var canResume: Bool { bytesOnDisk > 0 || legacyData != nil }

    /// Bytes that do not have to be downloaded again, so they need no further storage either.
    var bytesOnDisk: Int64 {
        var sum = state.done.union(staged.flatMap(\.chunks)).reduce(0) { $0 + hashes.length($1) }
        for (_, r) in state.resume { sum += r.bytes }
        for (_, a) in active { sum += a.bytes }
        let long = max(wholeTask?.bytes ?? 0, Self.length(state.unchecked ? part : wholeFile) ?? 0)
        return min(max(sum, long), hashes.size)
    }

    // MARK: Actions

    func start() {
        guard !state.wanted else { return }
        state.wanted = true
        tries = [:]
        damaged = [:]
        holdUntil = .distantPast
        meter = nil
        save()
        if attached { proceed() }
    }

    /// Stops all transfers and keeps finished ranges, plus resume data for the ones in flight.
    func pause() {
        guard state.wanted else { return }
        halt { self.onEvent?(.paused) }
    }

    /// Stops and deletes everything. Waits for the check in progress to stop, which it does within a block.
    func discard() {
        stop.set()
        for task in active.values.map(\.task) + [wholeTask?.task].compactMap({ $0 }) { drop(task) }
        dropped.formUnion(cancelled)
        if !attached { dropsKept = true }
        io.sync {}
        for data in state.resume.values.map(\.data) + [legacyData].compactMap({ $0 }) { Self.removePartialFile(data) }
        try? FileManager.default.removeItem(at: folder)
        if let legacyResume { try? FileManager.default.removeItem(at: legacyResume) }
        stop = StopFlag()
        state = State(sha256: hashes.sha256)
        active = [:]
        wholeTask = nil
        staged = []
        checking = []
        adopting = false
        finishing = false
    }

    /// Takes over a complete but damaged file, so only its damaged ranges are downloaded again.
    func adopt(_ file: URL) {
        discard()
        save()
        try? FileManager.default.moveItem(at: file, to: wholeFile)
    }

    /// iOS woke the app for this session and waits for `handler` before suspending it again.
    func handleBackgroundEvents(_ handler: @escaping () -> Void) {
        // iOS can call this several times for one wake, and suspends the app when one handler has run.
        backgroundCompletions.append(handler)
        // It closes apps that take longer than about 30 seconds.
        DispatchQueue.main.asyncAfter(deadline: .now() + 25) { self.releaseBackgroundTime() }
    }

    private func halt(_ then: @escaping () -> Void) {
        state.wanted = false
        save()
        let stop = stop
        let group = DispatchGroup()
        for (span, a) in active {
            cancelled.insert(a.task.taskIdentifier)
            group.enter()
            (a.task as? URLSessionDownloadTask)?.cancel { data in
                DispatchQueue.main.async {
                    if stop.isSet {
                        data.map(Self.removePartialFile)
                    } else if let data, a.bytes > 0 {
                        self.state.resume[span.text] = Resume(data: data, bytes: a.bytes)
                    }
                    group.leave()
                }
            }
        }
        active = [:]
        if let w = wholeTask {
            cancelled.insert(w.task.taskIdentifier)
            wholeTask = nil
            group.enter()
            (w.task as? URLSessionDownloadTask)?.cancel { data in
                DispatchQueue.main.async {
                    if stop.isSet { data.map(Self.removePartialFile) } else if let data { self.takeOver(data) }
                    group.leave()
                }
            }
        }
        group.notify(queue: .main) {
            guard !stop.isSet else { return }
            self.save()
            then()
        }
    }

    private func fail(_ message: String) {
        guard state.wanted else { return }
        halt { self.onEvent?(.failed(message)) }
    }

    // MARK: State on disk

    private func load() {
        var url = folder
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? url.setResourceValues(values)
        guard let data = try? Data(contentsOf: stateFile) else { return }
        guard let saved = try? JSONDecoder().decode(State.self, from: data), saved.sha256 == hashes.sha256,
              Self.length(destination) != hashes.size
        else {
            // Left over from another version of the file, or from a download that is complete.
            try? FileManager.default.removeItem(at: folder)
            try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            return
        }
        state = saved
        let have = Self.length(part) ?? 0
        state.done = state.done.filter { hashes.chunks.indices.contains($0) && hashes.offset($0) + hashes.length($0) <= have }
        let files = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        staged = Set(files.filter { $0.hasPrefix("range-") }.compactMap { Span(String($0.dropFirst(6)), in: hashes) })
    }

    private func save() {
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        if let data = try? JSONEncoder().encode(state) { try? data.write(to: stateFile, options: .atomic) }
    }

    private static func length(_ url: URL) -> Int64? {
        ((try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? NSNumber)?.int64Value
    }

    // MARK: Scheduling

    /// Picks up the transfers iOS kept running while the app was closed.
    private func attach(_ tasks: [URLSessionTask]) {
        for task in tasks where task.state == .running || task.state == .suspended {
            if cancelled.contains(task.taskIdentifier) { continue }
            if dropsKept {
                drop(task)
            } else if let span = Span(task.taskDescription, in: hashes) {
                if active[span]?.task.taskIdentifier == task.taskIdentifier { continue }
                if state.wanted, taken.isDisjoint(with: span.chunks) {
                    active[span] = (task, task.countOfBytesReceived)
                } else {
                    cancel(task)
                }
            } else if task.taskDescription == Self.whole {
                if state.wanted { wholeTask = (task, task.countOfBytesReceived) } else { cancel(task) }
            } else if let old = task as? URLSessionDownloadTask {
                // A build up to 12 started this one. Keep its bytes and continue in ranges.
                state.wanted = true
                adopting = true
                cancelled.insert(old.taskIdentifier)
                let stop = stop
                old.cancel { data in
                    DispatchQueue.main.async {
                        guard !stop.isSet else { return data.map(Self.removePartialFile) ?? () }
                        self.adopting = false
                        if let data { self.takeOver(data) }
                        self.proceed()
                    }
                }
            }
        }
        if state.wanted { report(force: true) }
        listed = true
        if eventsDelivered { return settle() }
        // Results of transfers that ended while the app was closed arrive right after this.
        DispatchQueue.main.asyncAfter(deadline: .now() + 1) { self.settle() }
    }

    /// Everything iOS has for this session is known, so missing ranges can be queued without fetching twice.
    private func settle() {
        guard listed else { return }
        attached = true
        dropsKept = false
        proceed()
        guard eventsDelivered else { return }
        eventsDelivered = false
        releaseWhenIdle()
    }

    /// Ranges are queued. Checks what arrived before iOS suspends the app again.
    private func releaseWhenIdle() {
        io.async {
            DispatchQueue.main.async {
                if self.checking.isEmpty, !self.adopting, !self.finishing {
                    self.releaseBackgroundTime()
                } else {
                    self.releaseWhenIdle()
                }
            }
        }
    }

    private func releaseBackgroundTime() {
        backgroundCompletions.forEach { $0() }
        backgroundCompletions = []
    }

    /// Checks what earlier runs left in the folder, then fills the queue.
    private func proceed() {
        guard state.wanted, attached, !adopting else { return }
        if let data = legacyData, let legacyResume {
            try? FileManager.default.removeItem(at: legacyResume)
            takeOver(data)
        }
        if state.unchecked || FileManager.default.fileExists(atPath: wholeFile.path) { return adoptWhole() }
        for span in staged { check(span) }
        fill()
    }

    /// Chunks that are finished or on their way.
    private var taken: Set<Int> {
        state.done.union(staged.flatMap(\.chunks)).union(active.keys.flatMap(\.chunks))
    }

    private func fill() {
        guard state.wanted, attached, !adopting, !finishing, wholeTask == nil else { return }
        if state.done.count == hashes.chunks.count { return finish() }
        // Until the server is known to honour ranges, a second request could fetch the whole file twice.
        let probing = !rangesWork && state.done.isEmpty
        let limit = probing ? 1 : inFront ? Self.requests : 2 * Self.requests
        var taken = taken
        for (text, resume) in state.resume.sorted(by: { $0.key < $1.key }) where active.count < limit {
            state.resume[text] = nil
            guard let span = Span(text, in: hashes), taken.isDisjoint(with: span.chunks) else { continue }
            taken.formUnion(span.chunks)
            begin(span, resume)
        }
        let missing = hashes.chunks.indices.filter { !taken.contains($0) }
        var length = 1
        if !inFront, !probing {
            // All that can arrive before the links expire, or 32 chunks if the speed is not known yet.
            let chunks = state.rate.map { min($0 * Self.linkTime / Double(hashes.chunk), 1e6) } ?? 32
            length = max((min(Int(chunks), missing.count) + Self.requests - 1) / Self.requests, 1)
        }
        var next = 0
        while next < missing.count, active.count < limit {
            var end = next + 1
            while end < missing.count, end - next < length, missing[end] == missing[end - 1] + 1 { end += 1 }
            begin(Span(missing[next], end - next))
            next = end
        }
    }

    private func begin(_ span: Span, _ resume: Resume? = nil, after delay: TimeInterval = 0) {
        let task: URLSessionDownloadTask
        if let resume {
            task = session.downloadTask(withResumeData: resume.data)
        } else {
            let from = hashes.offset(span.first)
            var request = URLRequest(url: source)
            request.setValue("bytes=\(from)-\(from + hashes.length(span) - 1)", forHTTPHeaderField: "Range")
            task = session.downloadTask(with: request)
        }
        task.taskDescription = span.text
        // iOS does the waiting, so a retry also happens while the app is suspended.
        let date = max(Date().addingTimeInterval(delay), holdUntil)
        if date.timeIntervalSinceNow > 0.1 { task.earliestBeginDate = date }
        active[span] = (task, resume?.bytes ?? 0)
        task.resume()
    }

    private func retry(_ span: Span, _ reason: String, _ resume: Resume? = nil) {
        guard state.wanted, taken.isDisjoint(with: span.chunks) else { return }
        let n = tries[span, default: 0] + 1
        tries[span] = n
        guard n < Self.maxTries else {
            return fail("Download stopped: \(reason) Finished parts are kept.")
        }
        begin(span, resume, after: min(pow(2, Double(n - 1)), 600) * .random(in: 1...1.25))
    }

    private func cancel(_ task: URLSessionTask) {
        cancelled.insert(task.taskIdentifier)
        task.cancel()
    }

    private func drop(_ task: URLSessionTask) {
        dropped.insert(task.taskIdentifier)
        cancel(task)
    }

    private func report(force: Bool = false) {
        guard state.wanted, force || Date().timeIntervalSince(reported) >= 0.5 else { return }
        reported = Date()
        let bytes = bytesOnDisk
        if let meter, bytes >= meter.bytes {
            let time = reported.timeIntervalSince(meter.start)
            if time >= 5, !adopting { state.rate = Double(bytes - meter.bytes) / time }
        } else {
            meter = (reported, bytes)
        }
        onEvent?(.progress(bytes))
    }

    // MARK: Checking ranges

    private func check(_ span: Span) {
        guard checking.insert(span).inserted else { return }
        let from = incoming(span), hashes = hashes, part = part, stop = stop
        let todo = span.chunks.filter { !state.done.contains($0) }
        io.async {
            var bad: [Int] = []
            var failure: Error?
            for i in todo where failure == nil {
                do {
                    let at = hashes.offset(i), count = hashes.length(i)
                    try Self.copy(from, at: at - hashes.offset(span.first), to: part, at: at, count: count, stop)
                    if try Self.sha256(part, at: at, count: count, stop) == hashes.chunks[i] {
                        DispatchQueue.main.async {
                            guard !stop.isSet else { return }
                            self.state.done.insert(i)
                            self.save()
                        }
                    } else {
                        bad.append(i)
                    }
                } catch { failure = error }
            }
            DispatchQueue.main.async {
                if !stop.isSet { self.checked(span, bad, failure) }
            }
        }
    }

    private func checked(_ span: Span, _ bad: [Int], _ failure: Error?) {
        checking.remove(span)
        // After an error the range stays in the folder and the next start() checks it again.
        if let failure { return fail(Self.describe(failure)) }
        staged.remove(span)
        try? FileManager.default.removeItem(at: incoming(span))
        for i in bad {
            damaged[i, default: 0] += 1
            if damaged[i, default: 0] >= Self.maxDamaged {
                fail("The download keeps arriving damaged. Finished parts are kept.")
            }
            retry(Span(i, 1), "a part arrived damaged.")
        }
        report()
        fill()
    }

    /// Checks a file that did not arrive in ranges: from a server that ignores them, or from an older build.
    private func adoptWhole() {
        adopting = true
        // With nothing downloaded yet the file becomes the partial file, which needs no extra storage.
        if state.done.isEmpty, FileManager.default.fileExists(atPath: wholeFile.path) {
            state.unchecked = true
            save()
            try? FileManager.default.removeItem(at: part)
            try? FileManager.default.moveItem(at: wholeFile, to: part)
        }
        let from = state.unchecked ? part : wholeFile
        let have = Self.length(from) ?? 0
        let todo = hashes.chunks.indices.filter {
            !state.done.contains($0) && hashes.offset($0) + hashes.length($0) <= have
        }
        let inPlace = state.unchecked, hashes = hashes, part = part, stop = stop
        io.async {
            var failure: Error?
            for i in todo where failure == nil {
                do {
                    let at = hashes.offset(i), count = hashes.length(i)
                    if !inPlace { try Self.copy(from, at: at, to: part, at: at, count: count, stop) }
                    let good = try Self.sha256(part, at: at, count: count, stop) == hashes.chunks[i]
                    DispatchQueue.main.async {
                        guard !stop.isSet, good else { return }
                        self.state.done.insert(i)
                        self.save()
                        self.report()
                    }
                } catch { failure = error }
            }
            DispatchQueue.main.async {
                guard !stop.isSet else { return }
                self.adopting = false
                self.meter = nil
                if let failure { return self.fail(Self.describe(failure)) }
                self.state.unchecked = false
                self.save()
                if !inPlace { try? FileManager.default.removeItem(at: from) }
                self.proceed()
            }
        }
    }

    private func finish() {
        finishing = true
        let part = part, destination = destination, size = hashes.size, stop = stop
        io.async {
            let result = Result {
                try stop.check()
                guard Self.length(part) == size else {
                    throw CocoaError(.fileReadCorruptFile)
                }
                try? FileManager.default.removeItem(at: destination)
                try FileManager.default.moveItem(at: part, to: destination)
            }
            DispatchQueue.main.async {
                guard !stop.isSet else { return }
                self.finishing = false
                switch result {
                case .success:
                    self.discard()
                    self.onEvent?(.finished)
                case .failure(let error):
                    self.fail(Self.describe(error))
                }
            }
        }
    }

    /// Copies past the page cache and flushes the drive, so a listed range survives a power cut.
    private static func copy(
        _ from: URL, at: Int64, to: URL, at target: Int64, count: Int64, _ stop: StopFlag
    ) throws {
        let input = try open(from, O_RDONLY), output = try open(to, O_RDWR | O_CREAT)
        defer { close(input); close(output) }
        try each(input, at, count, stop) { bytes, offset in
            var sent = 0
            while sent < bytes.count {
                let n = pwrite(output, bytes.baseAddress! + sent, bytes.count - sent, target + offset + Int64(sent))
                guard n > 0 else { throw posix() }
                sent += n
            }
        }
        guard fcntl(output, F_FULLFSYNC) == 0 || fsync(output) == 0 else { throw posix() }
    }

    private static func sha256(_ url: URL, at: Int64, count: Int64, _ stop: StopFlag) throws -> String {
        let file = try open(url, O_RDONLY)
        defer { close(file) }
        var hash = SHA256()
        try each(file, at, count, stop) { bytes, _ in hash.update(bufferPointer: UnsafeRawBufferPointer(bytes)) }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func each(
        _ file: Int32, _ at: Int64, _ count: Int64, _ stop: StopFlag,
        _ body: (UnsafeMutableRawBufferPointer, Int64) throws -> Void
    ) throws {
        let size = 1 << 20
        let buffer = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: 16384)
        defer { buffer.deallocate() }
        var done: Int64 = 0
        while done < count {
            let n = pread(file, buffer, Int(min(Int64(size), count - done)), at + done)
            guard n > 0 else { throw n == 0 ? CocoaError(.fileReadCorruptFile) : posix() }
            try body(UnsafeMutableRawBufferPointer(start: buffer, count: n), done)
            done += Int64(n)
            try stop.check()
        }
    }

    private static func open(_ url: URL, _ flags: Int32) throws -> Int32 {
        let file = Darwin.open(url.path, flags, 0o644)
        guard file >= 0 else { throw posix() }
        _ = fcntl(file, F_NOCACHE, 1)
        return file
    }

    private static func posix() -> Error { NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }

    // MARK: Errors

    private static func describe(_ error: Error) -> String {
        isDiskFull(error)
            ? "The phone ran out of storage. Free some space and try again. Finished parts are kept."
            : "Could not save the download: \(error.localizedDescription)"
    }

    private static func isDiskFull(_ error: Error) -> Bool {
        var next: NSError? = error as NSError
        while let e = next {
            if e.domain == NSPOSIXErrorDomain, e.code == Int(ENOSPC) { return true }
            if e.domain == NSCocoaErrorDomain, e.code == NSFileWriteOutOfSpaceError { return true }
            next = e.userInfo[NSUnderlyingErrorKey] as? NSError
        }
        return false
    }

    /// Seconds to wait from a `Retry-After` header, which holds either a number or a date.
    private static func retryAfter(_ response: HTTPURLResponse) -> TimeInterval? {
        guard let text = response.value(forHTTPHeaderField: "Retry-After") else { return nil }
        if let seconds = TimeInterval(text) { return min(max(seconds, 0), 86_400) }
        let format = DateFormatter()
        format.locale = Locale(identifier: "en_US_POSIX")
        format.dateFormat = "EEE, dd MMM yyyy HH:mm:ss zzz"
        return format.date(from: text).map { min(max($0.timeIntervalSinceNow, 0), 86_400) }
    }

    // MARK: Whole-file downloads

    private var legacyData: Data? { legacyResume.flatMap { try? Data(contentsOf: $0) } }

    /// Moves the bytes behind the resume data of a whole-file download into the folder. If they cannot be
    /// found, iOS continues that download itself and its result is checked range by range.
    private func takeOver(_ data: Data) {
        if let file = Self.partialFile(data),
           (try? FileManager.default.moveItem(at: file, to: wholeFile)) != nil {
            return
        }
        guard state.wanted else {
            if let legacyResume { try? data.write(to: legacyResume) }
            return
        }
        let task = session.downloadTask(withResumeData: data)
        task.taskDescription = Self.whole
        wholeTask = (task, 0)
        task.resume()
    }

    private static func removePartialFile(_ data: Data) {
        if let file = partialFile(data) { try? FileManager.default.removeItem(at: file) }
    }

    /// Resume data is an undocumented archive that names a file in one of two folders.
    private static func partialFile(_ data: Data) -> URL? {
        guard let archive = try? NSKeyedUnarchiver(forReadingFrom: data) else { return nil }
        archive.requiresSecureCoding = false
        archive.decodingFailurePolicy = .setErrorAndReturn
        let info = archive.decodeObject(forKey: "NSKeyedArchiveRootObjectKey") as? [String: Any]
        guard let name = info?["NSURLSessionResumeInfoTempFileName"] as? String else { return nil }
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        return [
            FileManager.default.temporaryDirectory,
            caches.appendingPathComponent("com.apple.nsurlsessiond/Downloads/\(Bundle.main.bundleIdentifier ?? "")"),
        ]
        .map { $0.appendingPathComponent(name) }
        .first { FileManager.default.fileExists(atPath: $0.path) }
    }
}

extension RangeDownload: URLSessionDownloadDelegate {
    func urlSession(
        _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
    ) {
        guard !cancelled.contains(downloadTask.taskIdentifier) else { return }
        if downloadTask.taskIdentifier == wholeTask?.task.taskIdentifier {
            wholeTask?.bytes = totalBytesWritten
        } else if let span = Span(downloadTask.taskDescription, in: hashes),
                  active[span]?.task.taskIdentifier == downloadTask.taskIdentifier {
            let status = (downloadTask.response as? HTTPURLResponse)?.statusCode
            if status == 200, totalBytesExpectedToWrite == hashes.size, span.count < hashes.chunks.count {
                // The server ignores ranges and sends everything, so one transfer is enough.
                active[span] = nil
                active.values.forEach { cancel($0.task) }
                active = [:]
                downloadTask.taskDescription = Self.whole
                wholeTask = (downloadTask, totalBytesWritten)
            } else {
                if status == 206 || status == 200 { active[span]?.bytes = min(totalBytesWritten, hashes.length(span)) }
                if status == 206, !rangesWork {
                    rangesWork = true
                    fill()
                }
            }
        }
        report()
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        if dropsKept || dropped.contains(downloadTask.taskIdentifier) { return }
        // The file is gone when this returns, so keep it now and check it later.
        let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 200 || status == 206, let size = Self.length(location) else { return }
        if let span = Span(downloadTask.taskDescription, in: hashes), size == hashes.length(span),
           status == 206 || size == hashes.size {
            guard !staged.contains(span), !state.done.isSuperset(of: span.chunks) else { return }
            if (try? FileManager.default.moveItem(at: location, to: incoming(span))) != nil { staged.insert(span) }
        } else if size == hashes.size {
            try? FileManager.default.removeItem(at: wholeFile)
            try? FileManager.default.moveItem(at: location, to: wholeFile)
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if dropsKept || dropped.remove(task.taskIdentifier) != nil {
            cancelled.remove(task.taskIdentifier)
            return
        }
        let span = Span(task.taskDescription, in: hashes)
        let arrived = span.map(staged.contains) ?? false
        let error = error as NSError?
        let resume = (error?.userInfo[NSURLSessionDownloadTaskResumeData] as? Data)
            .map { Resume(data: $0, bytes: task.countOfBytesReceived) }
        if cancelled.remove(task.taskIdentifier) != nil {
            if state.wanted, let span, arrived { check(span) }
            return
        }
        if task.taskIdentifier == wholeTask?.task.taskIdentifier { wholeTask = nil }
        if let span, active[span]?.task.taskIdentifier == task.taskIdentifier { active[span] = nil }
        if arrived {
            // A transfer from before the app was closed can deliver what a new one is fetching too.
            let have = state.done.union(staged.flatMap(\.chunks))
            for (other, a) in active where have.isSuperset(of: other.chunks) {
                cancel(a.task)
                active[other] = nil
            }
        }
        if span == nil, task.taskDescription == nil { state.wanted = true }
        guard state.wanted else { return }

        if FileManager.default.fileExists(atPath: wholeFile.path) {
            proceed()
        } else if let span, arrived {
            rangesWork = true
            check(span)
        } else if let error {
            if Self.isDiskFull(error) { return fail(Self.describe(error)) }
            if let span {
                if error.code == NSURLErrorCancelled, taken.isDisjoint(with: span.chunks) {
                    // iOS cancels everything when the user swipes the app closed.
                    begin(span, resume)
                } else {
                    retry(span, error.localizedDescription, resume)
                }
            } else if let resume {
                takeOver(resume.data)
                return proceed()
            } else if let next = hashes.chunks.indices.first(where: { !taken.contains($0) }) {
                // A whole-file transfer that cannot be continued. This also limits how often it starts over.
                retry(Span(next, 1), error.localizedDescription)
            }
        } else {
            let response = task.response as? HTTPURLResponse
            let status = response?.statusCode ?? 0
            if [400, 401, 404, 410, 416, 451].contains(status) {
                return fail("The download failed (HTTP \(status)). Finished parts are kept.")
            }
            if let wait = response.flatMap(Self.retryAfter) {
                holdUntil = max(holdUntil, Date().addingTimeInterval(wait))
            }
            if let span { retry(span, "the server answered HTTP \(status).") }
        }
        report()
        fill()
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        eventsDelivered = true
        settle()
    }
}
