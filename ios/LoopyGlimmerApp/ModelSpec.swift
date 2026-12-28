import Foundation

/// Describes a DFlash-2 speculative drafter paired with one or more target models.
/// Supports both the 30B 5-layer drafter (~931 MB) and compact 2-layer drafters (45–61 MiB)
/// for upcoming 1–2 GB distilled targets without hardcoded global file or pack size assumptions.
struct DrafterSpec: Equatable, Hashable {
    let fileName: String
    let fileSize: Int64
    let fileSHA256: String
    let source: URL
    /// `UserDefaults` key storing the verified SHA-256 hex digest for this drafter.
    let verifiedKey: String
    /// Approximate `.lpack` size in bytes, used for migration storage headroom and fallback
    /// legacy pack matching when a slim GGUF fingerprint cannot be read.
    let leanPackSize: Int64

    var slimFileName: String {
        fileName.hasSuffix(".gguf")
            ? String(fileName.dropLast(5)) + ".slim.gguf"
            : fileName + ".slim.gguf"
    }

    /// Free space required during download + slim conversion (full GGUF + converted pack + headroom).
    var setupFreeSpace: Int64 {
        let headroom = min(max(fileSize / 2, 64_000_000), 500_000_000)
        return fileSize + leanPackSize + headroom
    }

    /// Free space required for an atomic in-place `.lpack` migration (temp pack + margin).
    var migrationFreeSpace: Int64 {
        let margin = min(max(leanPackSize / 10, 32_000_000), 250_000_000)
        return leanPackSize + margin
    }

    /// Fallback `.lpack` byte range when a slim GGUF fingerprint cannot be queried.
    var legacyPackSizeRange: ClosedRange<Int64> {
        let lo = max(1_000_000, leanPackSize / 2)
        let hi = max(leanPackSize * 2, lo)
        return lo...hi
    }

    func matchesLegacyPackSize(_ bytes: Int64?) -> Bool {
        guard let bytes else { return false }
        return legacyPackSizeRange.contains(bytes)
    }

    /// Compact human-readable size string (e.g. "0.9 GB", "61 MB").
    var displaySize: String {
        Self.formatSize(fileSize)
    }

    static func formatSize(_ bytes: Int64) -> String {
        if bytes >= 500_000_000 {
            return String(format: "%.1f GB", Double(bytes) / 1e9)
        }
        let mb = max(1, Int((Double(bytes) / 1e6).rounded()))
        return "\(mb) MB"
    }

    /// Returns `true` when another installed target still references `spec` so its files are kept.
    static func shouldRetain(
        _ spec: DrafterSpec,
        excludingTargetID: String,
        installedTargets: [(id: String, drafter: DrafterSpec?)]
    ) -> Bool {
        installedTargets.contains { $0.id != excludingTargetID && $0.drafter == spec }
    }

    /// Shared 5-layer DFlash-2 drafter for Muse Glimmer 1.5 30B (`ora` and `wsp`).
    static let glimmer30B = DrafterSpec(
        fileName: "dflash-Muse-Glimmer-1.5-30B-Q2_K_S-MIX.gguf",
        fileSize: 930_578_688,
        fileSHA256: "119463eefd2066e19f1869dd7f10d89cae71f3a0ae9598b1cfe6bebb3fc0109a",
        source: URL(string:
            "https://huggingface.co/prakharprasad/Muse-Glimmer-1.5-30B-DFlash2-Q2_K_S-MIX-GGUF/resolve/5b446eed53fd6feff4dbba4136fed7ef65015035/dflash-Muse-Glimmer-1.5-30B-Q2_K_S-MIX.gguf")!,
        verifiedKey: "verifiedDrafter",
        leanPackSize: 880_000_000
    )
}
