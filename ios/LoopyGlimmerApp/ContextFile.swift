import Foundation

/// One disposable copy of the chat. Both names can contain private data.
enum ContextFile {
    private static let folder = FileManager.default
        .urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Context", isDirectory: true)
    private static let file = folder.appendingPathComponent("chat.context")
    private static let part = file.appendingPathExtension("part")
    private static let protection = FileProtectionType.completeUntilFirstUserAuthentication

    private static func isDirectory(_ url: URL) -> Bool {
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        return attrs?[.type] as? FileAttributeType == .typeDirectory
    }

    private static func protected(_ url: URL, type: FileAttributeType) throws -> Bool {
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        guard attrs[.type] as? FileAttributeType == type else { return false }
        #if os(iOS)
        let value = attrs[.protectionKey]
        return value as? FileProtectionType == protection || value as? String == protection.rawValue
        #else
        return true
        #endif
    }

    /// Recheck an existing directory too. A moved or inaccessible folder disables the cache.
    static func path(create: Bool = true) -> String? {
        do {
            var folder = folder
            let fm = FileManager.default
            if create {
                try fm.createDirectory(at: folder, withIntermediateDirectories: true, attributes: [.protectionKey: protection])
                guard isDirectory(folder) else { return nil }
                var values = URLResourceValues()
                values.isExcludedFromBackup = true
                try folder.setResourceValues(values)
            }
            guard try protected(folder, type: .typeDirectory),
                  try folder.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup == true else { return nil }
            do {
                guard try protected(file, type: .typeRegular) else { return nil }
            } catch CocoaError.fileReadNoSuchFile {
                // No previous save.
            }
            return file.path
        } catch {
            return nil
        }
    }

    /// Rust creates the empty file exclusively, then asks before writing even the header.
    static var canWritePart: Bool {
        guard isDirectory(folder), (try? protected(part, type: .typeRegular)) == true else { return false }
        return (try? folder.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup) == true
    }

    static func delete() {
        guard isDirectory(folder) else { return }
        // Never recurse into directories or follow links.
        for url in [file, part] { _ = unlink(url.path) }
    }
}
