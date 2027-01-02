// swiftc ios/LoopyGlimmerApp/ChatFile.swift ios/tests/ChatFileTests.swift -o target/chat-file-tests && target/chat-file-tests
import Foundation

/// A chat of `n` messages in which every message carries the number of the save, so a mix shows.
private func chat(_ save: Int, _ n: Int = 40) -> [String] {
    (0..<n).map { "\(save) message \($0) " + String(repeating: "text ", count: 40) }
}

/// Number of the save that a chat came from. Stops the test if it is a mix of two.
private func number(_ messages: [String]) -> Int {
    let numbers = Set(messages.map { Int($0.prefix { $0 != " " })! })
    precondition(numbers.count == 1, "the file mixes saves \(numbers)")
    return numbers.first!
}

@main
struct ChatFileTests {
    static let folder = FileManager.default.temporaryDirectory.appendingPathComponent("chat-file-tests-\(getpid())")
    static let url = folder.appendingPathComponent("chat.json")
    static let aside = folder.appendingPathComponent("chat-unreadable.json")
    static var names: [String] { try! FileManager.default.contentsOfDirectory(atPath: folder.path).sorted() }

    static func main() throws {
        if CommandLine.arguments.count == 3 { child(CommandLine.arguments[1], CommandLine.arguments[2]) }
        for (name, test) in [
            ("saves stay in order", savesStayInOrder), ("a deleted chat stays deleted", deletedStaysDeleted),
            ("delete a leftover partial file", deletePartial), ("a kill leaves a whole chat", killLeavesAWholeChat), ("a kill after New chat", killAfterDelete),
            ("unreadable files are kept", unreadableFilesAreKept), ("a full disk", fullDisk),
            ("only pieces of a chat are removed", onlyPiecesAreRemoved), ("a failed backup", failedBackup),
            ("something in the way of a write", somethingInTheWay), ("a failed save is tried again", failedSave),
        ] where CommandLine.arguments.count == 1 || CommandLine.arguments[1] == name {
            try? FileManager.default.removeItem(at: folder)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try test()
            print("ok:", name)
        }
        try FileManager.default.removeItem(at: folder)
    }

    static func deletePartial() throws {
        let file = ChatFile<[String]>(url)
        let first = try file.loadIfReadable()
        precondition(first == nil)
        put("chat.json", "unreadable")
        do {
            _ = try file.loadIfReadable()
            fatalError("Unreadable history must stay distinct from a new chat")
        } catch is DecodingError {}
        put("chat.json.part", "interrupted write")
        put("chat.json.part2", "unrelated")
        file.delete()
        precondition(text("chat.json.part") == nil && text("chat.json.part2") == "unrelated")
    }

    /// The file only ever moves forward, and the last save wins.
    static func savesStayInOrder() throws {
        let file = ChatFile<[String]>(url)
        precondition(file.load() == nil)
        var last = 0, done = 0
        for i in 1...2000 {
            file.save(chat(i)) { done += 1 }
            if i % 7 == 0, let data = try? Data(contentsOf: url) {
                let now = number(try JSONDecoder().decode([String].self, from: data))
                precondition(now >= last && now <= i, "save \(now) replaced \(last)")
                last = now
            }
        }
        file.flush()
        precondition(number(file.load()!) == 2000)
        while done < 2000 { RunLoop.main.run(until: Date() + 0.01) }
        precondition(names == ["chat.json"])
    }

    /// Whatever was waiting or being written when the reader starts a new chat.
    static func deletedStaysDeleted() throws {
        let file = ChatFile<[String]>(url)
        for i in 1...300 {
            for _ in 0..<(i % 4) { file.save(chat(i, 400)) }
            if i % 3 == 0 { usleep(UInt32.random(in: 0...2000)) }
            file.delete()
            precondition(!FileManager.default.fileExists(atPath: url.path))
        }
        file.flush()
        precondition(file.load() == nil && names.isEmpty)
        file.save(["9 new"])
        file.flush()
        precondition(file.load() == ["9 new"])
    }

    /// Runs this program again as `mode` and kills it at a random moment. Returns the last line it printed.
    static func killed(_ mode: String) throws -> Int {
        let p = Process(), out = Pipe()
        p.executableURL = URL(fileURLWithPath: CommandLine.arguments[0])
        p.arguments = [mode, folder.path]
        p.standardOutput = out
        try p.run()
        var said = out.fileHandleForReading.availableData
        usleep(UInt32.random(in: 0...30_000))
        kill(p.processIdentifier, SIGKILL)
        p.waitUntilExit()
        said += out.fileHandleForReading.readDataToEndOfFile()
        let whole = String(decoding: said, as: UTF8.self).split(separator: "\n", omittingEmptySubsequences: false).dropLast()
        return Int(whole.last ?? "0")!
    }

    static func child(_ mode: String, _ folder: String) -> Never {
        let file = ChatFile<[String]>(URL(fileURLWithPath: folder).appendingPathComponent("chat.json"))
        let say = { (i: Int) in FileHandle.standardOutput.write("\(i)\n".data(using: .utf8)!) }
        var i = (file.load() ?? nil).map(number) ?? 0
        while true {
            i += 1
            file.save(chat(i, 2000))
            if mode == "delete" {
                usleep(UInt32.random(in: 0...3000))
                file.delete()
                say(i)
            } else if i % 5 == 0 {
                file.flush()
                say(i)
            }
        }
    }

    static func killLeavesAWholeChat() throws {
        var last = 0
        for _ in 0..<150 {
            let flushed = try killed("save")
            let file = ChatFile<[String]>(url)
            let found = file.load().map(number) ?? 0
            precondition(found >= max(flushed, last), "found save \(found) after \(flushed) was written")
            last = found
        }
        precondition(last > 0 && !names.contains("chat-unreadable.json"))
        // A killed write can leave its half file behind, with the chat in it.
        precondition(names == ["chat.json"], "\(names)")
    }

    static func killAfterDelete() throws {
        for _ in 0..<150 {
            let deleted = try killed("delete")
            if let found = ChatFile<[String]>(url).load() { precondition(number(found) > deleted, "chat \(number(found)) came back") }
        }
        ChatFile<[String]>(url).delete()
        precondition(names.isEmpty, "\(names)")
    }

    static func unreadableFilesAreKept() throws {
        for bad in ["not json", "[\"1 cut off", "", "{}"] {
            try Data(bad.utf8).write(to: url)
            let file = ChatFile<[String]>(url)
            precondition(file.load() == nil)
            file.save(["1 new"])
            file.flush()
            precondition(file.load() == ["1 new"])
            let kept = try String(contentsOf: aside, encoding: .utf8)
            precondition(kept == bad)
        }
        // The file is fine but cannot be read right now.
        try JSONEncoder().encode(chat(5)).write(to: url)
        chmod(url.path, 0)
        let file = ChatFile<[String]>(url)
        precondition(file.load() == nil)
        file.save(["1 new"])
        file.flush()
        chmod(aside.path, 0o600)
        let kept = try JSONDecoder().decode([String].self, from: Data(contentsOf: aside))
        precondition(number(kept) == 5)
        precondition(file.load() == ["1 new"] && names == ["chat-unreadable.json", "chat.json"])
    }

    /// A limit on the file size stands in for the full disk.
    static func fullDisk() throws {
        signal(SIGXFSZ, SIG_IGN)
        var old = rlimit()
        getrlimit(RLIMIT_FSIZE, &old)
        let file = ChatFile<[String]>(url)
        file.save(chat(1))
        file.flush()
        var full = rlimit(rlim_cur: 1000, rlim_max: old.rlim_max)
        setrlimit(RLIMIT_FSIZE, &full)
        file.save(chat(2))
        file.flush()
        precondition(number(file.load()!) == 1 && names == ["chat.json"])
        full.rlim_cur = 0
        setrlimit(RLIMIT_FSIZE, &full)
        file.delete()
        precondition(file.load() == nil && names.isEmpty)
        setrlimit(RLIMIT_FSIZE, &old)
        file.save(chat(3))
        file.flush()
        precondition(number(file.load()!) == 3)
    }

    static func put(_ name: String, _ text: String) { try! Data(text.utf8).write(to: folder.appendingPathComponent(name)) }
    static func text(_ name: String) -> String? { try? String(contentsOf: folder.appendingPathComponent(name), encoding: .utf8) }

    static func onlyPiecesAreRemoved() throws {
        let pieces = ["chat.json.part", "chat.json.sb-5177c9c2-0f7W33", "chat.json.sb-00000000-abcdef"]
        let others = [
            "chat.json.backup", "chat.json.part2", "chat.json.part.old", "chat.json.sb-", "chat.json.sb-5177c9c2-0f7W3",
            "chat.json.sb-5177c9c2-0f7W333", "chat.json.sb-5177C9C2-1a2b3c", "chat.json.sb-5177c9c2-0f7W33.txt",
            "my chat.json.sb-5177c9c2-0f7W33", "chatXjson.part", "chat-unreadable.json",
        ]
        for name in pieces + others { put(name, name) }
        // Folders and links stay, also with a name that a piece could have.
        for name in ["chat.json.archive", "chat.json.sb-5177c9c2-folder"] {
            try FileManager.default.createDirectory(at: folder.appendingPathComponent(name), withIntermediateDirectories: true)
            put(name + "/inside", name)
        }
        symlink("chat.json.backup", folder.path + "/chat.json.sb-5177c9c2-linked")
        symlink("nowhere", folder.path + "/chat.json.link")
        let before = names
        precondition(ChatFile<[String]>(url).load() == nil)
        precondition(names == before.filter { !pieces.contains($0) }, "\(names)")
        for name in others { precondition(text(name) == name) }
        precondition(text("chat.json.archive/inside") != nil && text("chat.json.sb-5177c9c2-folder/inside") != nil)
    }

    /// The old file cannot be moved, so it stays, and saving goes on once it can.
    static func failedBackup() throws {
        put("chat.json", "old format")
        try FileManager.default.createDirectory(at: aside, withIntermediateDirectories: true)
        let file = ChatFile<[String]>(url)
        precondition(file.load() == nil)
        for i in 1...3 {
            file.save(["\(i) new"])
            file.flush()
            precondition(text("chat.json") == "old format" && names == ["chat-unreadable.json", "chat.json"], "\(names)")
        }
        // The next launch finds the same.
        let next = ChatFile<[String]>(url)
        precondition(next.load() == nil)
        next.save(["4 new"])
        next.flush()
        precondition(text("chat.json") == "old format")
        // The last save is not lost, even if no other one follows.
        try FileManager.default.removeItem(at: aside)
        next.flush()
        precondition(text("chat-unreadable.json") == "old format" && next.load() == ["4 new"])
        next.save(["5 new"])
        next.flush()
        precondition(text("chat-unreadable.json") == "old format" && next.load() == ["5 new"])

        // New chat still leaves no chat behind, and none comes back.
        try FileManager.default.removeItem(at: aside)
        try FileManager.default.createDirectory(at: aside, withIntermediateDirectories: true)
        put("chat.json", "old format")
        let last = ChatFile<[String]>(url)
        precondition(last.load() == nil)
        last.save(["6 new"])
        last.flush()
        last.delete()
        last.flush()
        precondition(names == ["chat-unreadable.json"], "\(names)")
        last.save(["7 new"])
        last.flush()
        precondition(last.load() == ["7 new"])
    }

    /// Nothing else is written to or removed to make room for a save.
    static func somethingInTheWay() throws {
        let part = folder.path + "/chat.json.part"
        let file = ChatFile<[String]>(url)
        file.save(["1 old"])
        file.flush()
        put("other", "other")
        symlink("other", part)
        file.save(["2 new"])
        file.flush()
        precondition(file.load() == ["1 old"] && text("other") == "other" && names.contains("chat.json.part"))
        unlink(part)
        try FileManager.default.createDirectory(atPath: part, withIntermediateDirectories: true)
        put("chat.json.part/inside", "inside")
        file.save(["3 new"])
        file.flush()
        precondition(file.load() == ["1 old"] && text("chat.json.part/inside") == "inside")
        try FileManager.default.removeItem(atPath: part)
        link(folder.path + "/other", part)
        file.flush()
        precondition(file.load() == ["3 new"] && text("other") == "other" && names == ["chat.json", "other"], "\(names)")
    }

    /// Unless the reader deletes the chat first, also while the write is failing.
    static func failedSave() throws {
        signal(SIGXFSZ, SIG_IGN)
        var old = rlimit()
        getrlimit(RLIMIT_FSIZE, &old)
        var full = rlimit(rlim_cur: 1000, rlim_max: old.rlim_max)
        let file = ChatFile<[String]>(url)
        setrlimit(RLIMIT_FSIZE, &full)
        file.save(chat(1))
        file.flush()
        precondition(names.isEmpty)
        setrlimit(RLIMIT_FSIZE, &old)
        file.flush()
        precondition(number(file.load()!) == 1)
        for i in 2...300 {
            setrlimit(RLIMIT_FSIZE, &full)
            for _ in 0..<(i % 4) { file.save(chat(i, 400)) }
            if i % 3 == 0 { usleep(UInt32.random(in: 0...1000)) }
            file.delete()
            setrlimit(RLIMIT_FSIZE, &old)
            file.flush()
            precondition(names.isEmpty, "chat \(i) came back: \(names)")
        }
    }
}
