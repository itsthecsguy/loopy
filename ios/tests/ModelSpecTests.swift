// swiftc ios/LoopyGlimmerApp/ModelSpec.swift ios/tests/ModelSpecTests.swift -o target/model-spec-tests && target/model-spec-tests
import Foundation

@main
struct ModelSpecTests {
    static func main() {
        // 1. Existing 30B shared drafter preserves exact filename, SHA-256, UserDefaults key, and storage bounds.
        let d30 = DrafterSpec.glimmer30B
        precondition(d30.fileName == "dflash-Muse-Glimmer-1.5-30B-Q2_K_S-MIX.gguf")
        precondition(d30.slimFileName == "dflash-Muse-Glimmer-1.5-30B-Q2_K_S-MIX.slim.gguf")
        precondition(d30.fileSize == 930_578_688)
        precondition(d30.verifiedKey == "verifiedDrafter")
        precondition(d30.displaySize == "0.9 GB")
        precondition(d30.matchesLegacyPackSize(887_000_000))
        precondition(!d30.matchesLegacyPackSize(61_000_000))
        precondition(!d30.matchesLegacyPackSize(nil))
        precondition(d30.setupFreeSpace >= d30.fileSize + d30.leanPackSize)
        precondition(d30.migrationFreeSpace >= d30.leanPackSize)

        // 2. Compact 2L drafters for upcoming 1–2 GB targets (4B ~61 MiB, 1.7B ~45 MiB).
        let d4b = DrafterSpec(
            fileName: "dflash2-Muse-Distill-4B-2L.gguf",
            fileSize: 64_000_000,
            fileSHA256: String(repeating: "a", count: 64),
            source: URL(string: "https://example.com/dflash2-Muse-Distill-4B-2L.gguf")!,
            verifiedKey: "verifiedDrafter4B",
            leanPackSize: 60_000_000
        )
        let d17b = DrafterSpec(
            fileName: "dflash2-Muse-Distill-1.7B-2L.gguf",
            fileSize: 47_000_000,
            fileSHA256: String(repeating: "b", count: 64),
            source: URL(string: "https://example.com/dflash2-Muse-Distill-1.7B-2L.gguf")!,
            verifiedKey: "verifiedDrafter1_7B",
            leanPackSize: 44_000_000
        )

        precondition(d4b.slimFileName == "dflash2-Muse-Distill-4B-2L.slim.gguf")
        precondition(d4b.displaySize == "64 MB")
        precondition(d4b.matchesLegacyPackSize(61_000_000))
        precondition(!d4b.matchesLegacyPackSize(887_000_000))
        precondition(d4b.setupFreeSpace < 300_000_000, "61 MiB drafter must not demand 2+ GB free space")
        precondition(d4b.migrationFreeSpace < 150_000_000, "61 MiB drafter migration must not demand 1 GB free")

        precondition(d17b.slimFileName == "dflash2-Muse-Distill-1.7B-2L.slim.gguf")
        precondition(d17b.displaySize == "47 MB")
        precondition(d17b.matchesLegacyPackSize(45_000_000))
        precondition(!d17b.matchesLegacyPackSize(887_000_000))

        // 3. Per-target drafter retention on deletion.
        let installedAll: [(id: String, drafter: DrafterSpec?)] = [
            ("ora", d30),
            ("wsp", d30),
            ("distill4b", d4b),
            ("distill17b", d17b),
        ]
        // Deleting ora keeps shared 30B drafter because wsp still uses it.
        precondition(DrafterSpec.shouldRetain(d30, excludingTargetID: "ora", installedTargets: installedAll))
        // Deleting ora when only distill4b remains does NOT retain the 30B drafter.
        let oraAnd4b: [(id: String, drafter: DrafterSpec?)] = [("ora", d30), ("distill4b", d4b)]
        precondition(!DrafterSpec.shouldRetain(d30, excludingTargetID: "ora", installedTargets: oraAnd4b))
        // Deleting distill4b does NOT retain d4b because no other installed target uses d4b.
        precondition(!DrafterSpec.shouldRetain(d4b, excludingTargetID: "distill4b", installedTargets: installedAll))

        // 4. Size formatting edge cases.
        precondition(DrafterSpec.formatSize(45_000_000) == "45 MB")
        precondition(DrafterSpec.formatSize(61_000_000) == "61 MB")
        precondition(DrafterSpec.formatSize(930_578_688) == "0.9 GB")
        precondition(DrafterSpec.formatSize(1_680_000_000) == "1.7 GB")

        // 5. Ora 1.9bpw EXL3 multi-file package spec (pinned commit + exact sizes & SHA-256s).
        let ora19 = Exl3PackageSpec.ora19Bpw
        precondition(ora19.directoryName == "Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR")
        precondition(ora19.files.count == 8)
        precondition(ora19.totalDownloadSize == 6_635_270_251)
        precondition(ora19.requiredRuntimeFiles.count == 5)
        precondition(ora19.files.filter(\.isWeightShard).count == 3)
        for file in ora19.files {
            precondition(file.sha256.count == 64)
            precondition(file.source.absoluteString.contains("8131e6afa60f6443c59df9e5362cd31376ba7498"))
        }
        // Deleting ora19 keeps shared 30B drafter when ora is still installed.
        let ora19AndOra: [(id: String, drafter: DrafterSpec?)] = [("ora19", d30), ("ora", d30)]
        precondition(DrafterSpec.shouldRetain(d30, excludingTargetID: "ora19", installedTargets: ora19AndOra))
        precondition(!DrafterSpec.shouldRetain(d30, excludingTargetID: "ora19", installedTargets: [("ora19", d30), ("distill4b", d4b)]))
    }
}
