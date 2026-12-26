import Foundation

/// Where the engine keeps what it has read of the chat while the app is closed. There is one file, for the
/// chat on screen. It holds that chat in another form, so it is protected like `chat.json`, stays out of
/// backups and is deleted with the chat. The engine refuses a file that does not fit.
enum ContextFile {
    private static let folder = FileManager.default
        .urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Context", isDirectory: true)

    /// Path for the engine, or nil if the file would not be protected or would get into a backup.
    static func path() -> String? {
        do {
            var folder = folder
            // New files get the protection of their folder.
            let protection = [FileAttributeKey.protectionKey: FileProtectionType.completeUntilFirstUserAuthentication]
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true, attributes: protection)
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            try folder.setResourceValues(values)
            guard try folder.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup == true else {
                return nil
            }
            return folder.appendingPathComponent("chat.context").path
        } catch {
            return nil
        }
    }

    /// Leaves the folder, which a loaded engine goes on using.
    static func delete() {
        let files = try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        files?.forEach { try? FileManager.default.removeItem(at: $0) }
    }
}
