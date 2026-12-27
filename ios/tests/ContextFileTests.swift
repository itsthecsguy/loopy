// swiftc ios/LoopyGlimmerApp/ContextFile.swift ios/tests/ContextFileTests.swift -o target/context-file-tests
// CFFIXED_USER_HOME="$(mktemp -d)" target/context-file-tests
import Foundation

@main
struct ContextFileTests {
    static func main() throws {
        let fm = FileManager.default
        let root = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let home = ProcessInfo.processInfo.environment["CFFIXED_USER_HOME"] ?? ""
        precondition(!home.isEmpty && root.path.hasPrefix(home + "/") && !fm.fileExists(atPath: root.path))
        guard let path = ContextFile.path() else { fatalError("failed to prepare context") }
        let live = URL(fileURLWithPath: path)
        let part = live.appendingPathExtension("part")
        let folder = live.deletingLastPathComponent()
        let unrelated = folder.appendingPathComponent("unrelated")
        for url in [live, part, unrelated] { try Data([1]).write(to: url) }
        precondition(ContextFile.canWritePart)
        precondition(ContextFile.path(create: false) == path)
        ContextFile.delete()
        precondition(!fm.fileExists(atPath: path) && !fm.fileExists(atPath: part.path))
        precondition(fm.fileExists(atPath: unrelated.path))

        try fm.createDirectory(at: live, withIntermediateDirectories: false)
        precondition(ContextFile.path() == nil)
        ContextFile.delete()
        precondition(fm.fileExists(atPath: path))
        try fm.removeItem(at: live)
        try fm.createSymbolicLink(at: live, withDestinationURL: unrelated)
        precondition(ContextFile.path() == nil)
        ContextFile.delete()
        precondition(fm.fileExists(atPath: unrelated.path))

        try Data([2]).write(to: live)
        let moved = root.appendingPathComponent("Moved")
        try fm.moveItem(at: folder, to: moved)
        precondition(ContextFile.path(create: false) == nil)
        try fm.createSymbolicLink(at: folder, withDestinationURL: moved)
        precondition(ContextFile.path() == nil && !ContextFile.canWritePart)
        ContextFile.delete()
        precondition(fm.fileExists(atPath: moved.appendingPathComponent("chat.context").path))
    }
}
