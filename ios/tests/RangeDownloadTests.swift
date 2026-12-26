import CryptoKit
import Foundation
import UIKit

let env = ProcessInfo.processInfo.environment
let server = URL(string: "http://127.0.0.1:\(env["PORT"]!)")!
let root = URL(fileURLWithPath: env["ROOT"]!)
let chunk = 262_144
let size = 16 * chunk - 1000
var failures = 0

func expect(_ ok: Bool, _ what: String, line: Int = #line) {
    if !ok {
        failures += 1
        print("  FAILED line \(line): \(what)")
    }
}

/// Lets the main queue run until `done`, for at most `seconds`.
@discardableResult
func wait(_ seconds: Double = 20, until done: () -> Bool = { false }) -> Bool {
    let end = Date().addingTimeInterval(seconds)
    while !done() {
        if Date() > end { return false }
        RunLoop.main.run(until: Date().addingTimeInterval(0.01))
    }
    return true
}

func hex(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }

/// What the server sends, without faults.
let content = try! Data(contentsOf: server.appendingPathComponent("content/\(size)"))
let hashes = RangeHashes(
    size: Int64(size), sha256: hex(content), chunk: Int64(chunk),
    chunks: stride(from: 0, to: size, by: chunk).map { hex(content[$0..<min($0 + chunk, size)]) })

/// One download in a folder of its own, with what it reported.
final class Case {
    let name: String
    let file: URL
    let folder: URL
    let download: RangeDownload
    var finished = false, paused = false
    var failed: String?
    var events = 0

    init(_ name: String, _ faults: String = "", hashes: RangeHashes = hashes, prepare: (URL) -> Void = { _ in }) {
        self.name = name
        file = root.appendingPathComponent("\(name).file")
        folder = root.appendingPathComponent("downloads/\(name)")
        try! FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        prepare(folder)
        download = RangeDownload(
            source: URL(string: "\(server)/\(name)/\(size)?\(faults)")!, destination: file, hashes: hashes,
            sessionID: name, qos: .userInitiated, root: root, configuration: .ephemeral)
        download.onEvent = { [unowned self] event in
            events += 1
            switch event {
            case .progress: break
            case .paused: paused = true
            case .failed(let message): failed = message
            case .finished: finished = true
            }
        }
        inFront(true)
    }

    struct Request: Decodable { let first: Int, last: Int, sent: Int }
    var requests: [Request] {
        let data = try! Data(contentsOf: server.appendingPathComponent("\(name)/log"))
        return try! JSONDecoder().decode([Request].self, from: data)
    }
    var sent: Int { requests.reduce(0) { $0 + $1.sent } }
    /// Chunks listed as done on disk.
    var done: Set<Int> {
        struct State: Decodable { let done: Set<Int> }
        let data = try? Data(contentsOf: folder.appendingPathComponent("state.json"))
        return data.flatMap { try? JSONDecoder().decode(State.self, from: $0) }?.done ?? []
    }
    var filesLeft: [String] { (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? [] }

    func expectFinished(line: Int = #line) {
        expect(wait { finished || failed != nil }, "no end", line: line)
        expect(failed == nil, failed ?? "", line: line)
        expect((try? Data(contentsOf: file)) == content, "wrong content", line: line)
        expect(!filesLeft.contains("part"), "partial file left", line: line)
    }

    /// Nothing may come from the deleted download after this.
    func expectSilence(line: Int = #line) {
        let before = events
        wait(1.5)
        expect(events == before, "\(events - before) late events", line: line)
        expect(filesLeft.isEmpty, "left behind: \(filesLeft)", line: line)
        expect(!download.isWanted && !download.canResume, "still wanted or resumable", line: line)
        expect(!FileManager.default.fileExists(atPath: file.path), "file appeared", line: line)
    }
}

func inFront(_ yes: Bool) {
    NotificationCenter.default.post(
        name: yes ? UIApplication.didBecomeActiveNotification : UIApplication.willResignActiveNotification, object: nil)
}

func writeState(_ folder: URL, _ hashes: RangeHashes, unchecked: Bool = false) {
    let json = #"{"sha256":"\#(hashes.sha256)","done":[],"wanted":true,"unchecked":\#(unchecked),"resume":{}}"#
    try! Data(json.utf8).write(to: folder.appendingPathComponent("state.json"))
}

/// 33 chunks of 64 MiB, as in a long background range. The file is empty and takes no space.
let long = RangeHashes(size: 33 << 26, sha256: "long", chunk: 1 << 26, chunks: Array(repeating: "x", count: 33))
func writeLong(_ url: URL) {
    FileManager.default.createFile(atPath: url.path, contents: nil)
    let file = try! FileHandle(forWritingTo: url)
    try! file.truncate(atOffset: UInt64(long.size))
    try! file.close()
}

/// `discard()` in milliseconds.
func timeDiscard(_ c: Case) -> Double {
    let start = Date()
    c.download.discard()
    return Date().timeIntervalSince(start) * 1000
}

let tests: [(String, () -> Void)] = [
    ("downloads every byte once", {
        let c = Case("plain")
        c.download.start()
        c.expectFinished()
        expect(c.sent == size, "sent \(c.sent)")
        expect(c.requests.count == 16, "\(c.requests.count) requests")
    }),
    ("fetches only a damaged chunk again", {
        let c = Case("corrupt", "corrupt=\(5 * chunk + 7)")
        c.download.start()
        c.expectFinished()
        expect(c.sent == size + chunk, "sent \(c.sent)")
        expect(c.requests.filter { $0.first == 5 * chunk }.count == 2, "chunk 5 was not fetched twice")
    }),
    ("retries 403, 429, 503 and a short answer", {
        let c = Case("errors", "403=0&429=\(3 * chunk)&503=\(7 * chunk)&short=\(9 * chunk)")
        c.download.start()
        c.expectFinished()
        expect(c.sent == size + chunk - 1, "sent \(c.sent)")
    }),
    ("continues a dropped range", {
        let c = Case("drop", "drop=\(4 * chunk)")
        c.download.start()
        c.expectFinished()
        expect(c.sent <= size + chunk / 2, "sent \(c.sent)")
    }),
    ("accepts the whole file from a server without ranges", {
        let c = Case("norange", "norange=1")
        c.download.start()
        c.expectFinished()
        expect(c.requests.count == 1, "\(c.requests.count) requests")
    }),
    ("continues after being killed", {
        let c = Case("kill", "rate=400000")
        let had = c.done
        let before = c.requests.count
        expect(had.count >= 4 && had.count < 16, "\(had.count) chunks before")
        c.expectFinished()
        let again = c.requests[before...].filter { had.contains($0.first / chunk) }
        expect(again.isEmpty, "fetched \(again.count) finished chunks again")
    }),
    ("keeps its progress when paused", {
        let c = Case("pause", "rate=400000")
        c.download.start()
        wait { c.done.count >= 4 }
        c.download.pause()
        expect(wait { c.paused }, "not paused")
        wait(1)  // The server lists requests that were already on their way.
        let requests = c.requests.count
        wait(1)
        expect(c.requests.count == requests, "requests while paused")
        c.download.start()
        c.expectFinished()
        // The server counts what was still on its way when the app paused.
        expect(c.sent <= size + 4 * chunk, "sent \(c.sent)")
    }),
    ("asks for long ranges in the background, each chunk once", {
        let c = Case("background", "rate=400000")
        c.download.start()
        wait { c.done.count >= 2 }
        inFront(false)
        c.expectFinished()
        expect(c.sent == size, "sent \(c.sent)")
        expect(c.requests.contains { $0.last - $0.first > chunk }, "no long range")
    }),
    ("repairs a damaged full file", {
        let c = Case("repair")
        var bad = content
        bad[11 * chunk] ^= 1
        try! bad.write(to: c.file)
        c.download.adopt(c.file)
        c.download.start()
        c.expectFinished()
        expect(c.sent == chunk, "sent \(c.sent)")
    }),
    ("deletes at once while a long range is being checked", {
        let c = Case("discard-check", hashes: long) {
            writeState($0, long)
            writeLong($0.appendingPathComponent("range-0+33"))
        }
        expect(wait { c.filesLeft.contains("part") }, "no check")
        wait(0.2)
        let ms = timeDiscard(c)
        print(String(format: "  waited %.0f ms", ms))
        expect(ms < 500, "main thread blocked")
        c.expectSilence()
    }),
    ("deletes at once while an older file is being checked", {
        let c = Case("discard-adopt", hashes: long) {
            writeState($0, long, unchecked: true)
            writeLong($0.appendingPathComponent("part"))
        }
        wait(1.3)
        let ms = timeDiscard(c)
        print(String(format: "  waited %.0f ms", ms))
        expect(ms < 500, "main thread blocked")
        c.expectSilence()
    }),
    ("drops transfers and resume data that arrive after deleting", {
        let c = Case("late", "rate=200000")
        c.download.start()
        wait { c.done.count >= 1 }
        c.download.pause()
        c.download.discard()
        c.expectSilence()
        expect(!c.paused, "paused event of a deleted download")
        c.download.start()
        wait { c.done.count >= 1 }
        c.download.discard()
        c.expectSilence()
    }),
    ("downloads again right after deleting", {
        let c = Case("again", "rate=2000000")
        c.download.start()
        wait { c.done.count >= 4 }
        c.download.discard()
        c.download.start()
        c.expectFinished()
    }),
]

@main struct Main {
    static func main() {
        if CommandLine.arguments.last == "kill" {
            let c = Case("kill", "rate=400000")
            c.download.start()
            wait { c.done.count >= 4 }
            _exit(9)
        }
        let only = CommandLine.arguments.dropFirst()
        for (name, test) in tests where only.isEmpty || only.contains(where: name.contains) {
            print(name)
            test()
        }
        print(failures == 0 ? "All passed." : "\(failures) checks failed.")
        exit(failures == 0 ? 0 : 1)
    }
}
