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

        // 6. Real Muse-Distill-4B-V4 / V3 / V2 EXL3 + Muse-Distill-1.7B GGUF drafters & packages.
        let dm4v4 = DrafterSpec.muse4BV4
        precondition(dm4v4.fileName == "dflash-muse-v4-4b-3L-Q3_K-MIX.gguf")
        precondition(dm4v4.fileSize == 118_019_328)
        precondition(dm4v4.displaySize == "118 MB")
        precondition(dm4v4.fileSHA256 == "07b6f2c72506e5945d0bba081154c5e3190ca59633f49acc00f63e0e847f615c")
        precondition(dm4v4.source.absoluteString.contains("thecsguy/Muse-Distill-4B-V4-EXL3/resolve/6c286bd88df7cc7b4978aca12443e45244d97ead"))

        let p4bv4 = Exl3PackageSpec.muse4BV4
        precondition(p4bv4.directoryName == "Muse-Distill-4B-V4-1.89G")
        precondition(p4bv4.files.count == 7)
        precondition(p4bv4.totalDownloadSize == 2_027_522_076)
        precondition(p4bv4.requiredRuntimeFiles.count == 6)
        precondition(p4bv4.files.filter(\.isWeightShard).count == 1)
        for file in p4bv4.files {
            precondition(file.sha256.count == 64)
            precondition(file.source.absoluteString.contains("6c286bd88df7cc7b4978aca12443e45244d97ead/4b-1.89g"))
        }

        let dm4v3 = DrafterSpec.muse4BV3
        precondition(dm4v3.fileName == "dflash-muse-v3-4b-3L-Q3_K-MIX.gguf")
        precondition(dm4v3.fileSize == 118_019_328)
        precondition(dm4v3.displaySize == "118 MB")
        precondition(dm4v3.fileSHA256.count == 64)
        precondition(dm4v3.source.absoluteString.contains("thecsguy/Muse-Distill-4B-V3-EXL3"))

        let p4bv3 = Exl3PackageSpec.muse4BV3
        precondition(p4bv3.directoryName == "Muse-Distill-4B-V3-1.89G")
        precondition(p4bv3.files.count == 8)
        precondition(p4bv3.totalDownloadSize == 2_027_597_260)
        precondition(p4bv3.requiredRuntimeFiles.count == 6)
        precondition(p4bv3.files.filter(\.isWeightShard).count == 2)
        for file in p4bv3.files {
            precondition(file.sha256.count == 64)
            precondition(file.source.absoluteString.contains("03bcaf724d147fac7d63dd6d5872b57256585cd5/4b-1.89g"))
        }

        let dm4 = DrafterSpec.muse4BV2
        precondition(dm4.fileName == "dflash-muse-v2-4b-3L-Q3_K-MIX.gguf")
        precondition(dm4.fileSize == 118_019_328)
        precondition(dm4.displaySize == "118 MB")
        precondition(dm4.fileSHA256.count == 64)
        precondition(dm4.source.absoluteString.contains("thecsguy/Muse-Distill-4B-V2-EXL3"))

        let dm17 = DrafterSpec.muse17B
        precondition(dm17.fileName == "dflash-Muse-Distill-1.7B-2L-KL-Q3_K-MIX.gguf")
        precondition(dm17.fileSize == 52_247_456)
        precondition(dm17.displaySize == "52 MB")
        precondition(dm17.fileSHA256.count == 64)
        precondition(dm17.source.absoluteString.contains("thecsguy/Muse-Distill-1.7B-GGUF"))

        let p4b = Exl3PackageSpec.muse4BV2
        precondition(p4b.directoryName == "Muse-Distill-4B-V2-1.94G")
        precondition(p4b.files.count == 9)
        precondition(p4b.totalDownloadSize == 2_084_299_480)
        precondition(p4b.requiredRuntimeFiles.count == 6)
        precondition(p4b.files.filter(\.isWeightShard).count == 3)
        for file in p4b.files {
            precondition(file.sha256.count == 64)
            precondition(file.source.absoluteString.contains("a00560177316e32f7ae01cd471445c9d73220ea9/4b-1.94g"))
        }

        let p4m = Exl3PackageSpec.muse4BMini
        precondition(p4m.directoryName == "Muse-Distill-4B-V2-1.10G")
        precondition(p4m.files.count == 9)
        precondition(p4m.totalDownloadSize == 1_179_061_868)
        precondition(p4m.requiredRuntimeFiles.count == 6)
        precondition(p4m.files.filter(\.isWeightShard).count == 3)
        for file in p4m.files {
            precondition(file.sha256.count == 64)
            precondition(file.source.absoluteString.contains("a00560177316e32f7ae01cd471445c9d73220ea9/4b-1.10g"))
        }

        // Deleting muse4b (V4) does not affect muse4bMini's V2 drafter or muse17b's drafter.
        precondition(!DrafterSpec.shouldRetain(dm4v4, excludingTargetID: "muse4b", installedTargets: [("muse4b", dm4v4), ("muse4bMini", dm4)]))
        precondition(!DrafterSpec.shouldRetain(dm4v4, excludingTargetID: "muse4b", installedTargets: [("muse4b", dm4v4), ("muse17b", dm17)]))
        precondition(!DrafterSpec.shouldRetain(dm4v3, excludingTargetID: "muse4b", installedTargets: [("muse4b", dm4v3), ("muse4bMini", dm4)]))
        precondition(DrafterSpec.shouldRetain(dm4, excludingTargetID: "muse4b", installedTargets: [("muse4b", dm4), ("muse4bMini", dm4)]))

        // 7. Muse 4B V4-Loop-Pro (pinned commit ab3352b4617ebfcf0ff3cc9adf39e563cf290df2,
        //    1.94 GiB EXL3 K4 + 53.04 MiB loop_sidecar.safetensors + 3L DFlash-2 drafter).
        let dm4v4Loop = DrafterSpec.muse4BV4Loop
        precondition(dm4v4Loop.fileName == "dflash-muse-v4-4b-3L-Q3_K-MIX.gguf")
        precondition(dm4v4Loop.fileSize == 118_019_328)
        precondition(dm4v4Loop.displaySize == "118 MB")
        precondition(dm4v4Loop.fileSHA256 == "07b6f2c72506e5945d0bba081154c5e3190ca59633f49acc00f63e0e847f615c")
        precondition(dm4v4Loop.source.absoluteString ==
            "https://huggingface.co/thecsguy/Muse-Distill-4B-V4-Loop-EXL3/resolve/ab3352b4617ebfcf0ff3cc9adf39e563cf290df2/dflash-muse-v4-4b-3L-Q3_K-MIX.gguf")
        precondition(dm4v4Loop.sharesArtifact(with: dm4v4))
        precondition(!dm4v4Loop.sharesArtifact(with: dm4))
        // Deleting muse4bLoop keeps the shared 3L drafter when muse4b (V4) is still installed, and vice versa.
        precondition(DrafterSpec.shouldRetain(dm4v4Loop, excludingTargetID: "muse4bLoop", installedTargets: [("muse4bLoop", dm4v4Loop), ("muse4b", dm4v4)]))
        precondition(DrafterSpec.shouldRetain(dm4v4, excludingTargetID: "muse4b", installedTargets: [("muse4bLoop", dm4v4Loop), ("muse4b", dm4v4)]))
        precondition(!DrafterSpec.shouldRetain(dm4v4Loop, excludingTargetID: "muse4bLoop", installedTargets: [("muse4bLoop", dm4v4Loop), ("muse4bMini", dm4)]))

        let p4bv4Loop = Exl3PackageSpec.muse4BV4Loop
        precondition(p4bv4Loop.directoryName == "Muse-Distill-4B-V4-Loop-1.94G")
        precondition(p4bv4Loop.files.count == 8)
        precondition(p4bv4Loop.totalDownloadSize == 2_083_142_710)
        precondition(p4bv4Loop.metadataSize == 67_050_586)
        precondition(p4bv4Loop.requiredRuntimeFiles.count == 7)
        precondition(p4bv4Loop.requiredRuntimeFiles.contains(Exl3PackageSpec.loopSidecarName))
        precondition(p4bv4Loop.weightShardFiles == ["model.safetensors"])
        precondition(!p4bv4Loop.weightShardFiles.contains(Exl3PackageSpec.loopSidecarName))
        for file in p4bv4Loop.files {
            precondition(file.sha256.count == 64)
            precondition(file.source.absoluteString.contains("thecsguy/Muse-Distill-4B-V4-Loop-EXL3/resolve/ab3352b4617ebfcf0ff3cc9adf39e563cf290df2/4b-1.94g"))
        }

        let loopModel = p4bv4Loop.files.first { $0.name == "model.safetensors" }!
        precondition(loopModel.size == 2_016_092_124)
        precondition(loopModel.sha256 == "20ee927e78ea0700cf6f2e12a2099f14161e4c7525b287b93ec0f096a9694da8")
        precondition(loopModel.isWeightShard)

        let loopSidecar = p4bv4Loop.files.first { $0.name == "loop_sidecar.safetensors" }!
        precondition(loopSidecar.size == 55_620_634)
        precondition(loopSidecar.sha256 == "02b319df930b4c0d61032f54bdcdc18675a1522d95e0ccd07f512c4529a44975")
        precondition(!loopSidecar.isWeightShard, "loop_sidecar.safetensors must NOT be treated as a deletable weight shard")

        // 8. Slim directory completeness check preserves and requires `loop_sidecar.safetensors`.
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("loopy-loop-spec-test-\(UUID().uuidString)")
        try! fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }

        // Populate slimmed checkpoint directory: manifest + all required runtime files (including loop_sidecar.safetensors),
        // with `model.safetensors` removed after packing into `.lpack`.
        try! Data("{\"fingerprint\":\"deadbeef\"}\n".utf8)
            .write(to: tmpDir.appendingPathComponent(Exl3PackageSpec.slimManifestName))
        for name in p4bv4Loop.requiredRuntimeFiles {
            try! Data("ok".utf8).write(to: tmpDir.appendingPathComponent(name))
        }
        precondition(p4bv4Loop.isSlimDirectoryComplete(in: tmpDir))
        precondition(p4bv4Loop.missingRuntimeFiles(in: tmpDir).isEmpty)

        // Removing `loop_sidecar.safetensors` must immediately flag the slim directory incomplete.
        let sidecarURL = tmpDir.appendingPathComponent(Exl3PackageSpec.loopSidecarName)
        try! fm.removeItem(at: sidecarURL)
        precondition(!p4bv4Loop.isSlimDirectoryComplete(in: tmpDir))
        precondition(p4bv4Loop.missingRuntimeFiles(in: tmpDir) == [Exl3PackageSpec.loopSidecarName])

        // Restoring `loop_sidecar.safetensors` and removing slim manifest must flag manifest missing.
        try! Data("ok".utf8).write(to: sidecarURL)
        let manifestURL = tmpDir.appendingPathComponent(Exl3PackageSpec.slimManifestName)
        try! fm.removeItem(at: manifestURL)
        precondition(!p4bv4Loop.isSlimDirectoryComplete(in: tmpDir))
        precondition(p4bv4Loop.missingRuntimeFiles(in: tmpDir) == [Exl3PackageSpec.slimManifestName])
        precondition(p4bv4Loop.missingRuntimeFiles(in: tmpDir, requireSlimManifest: false).isEmpty)
    }
}
