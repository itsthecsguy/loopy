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

    /// Returns `true` when two specs refer to the exact same on-disk drafter artifact
    /// (same filename and SHA-256, even if hosted in different pinned HuggingFace repos).
    func sharesArtifact(with other: DrafterSpec) -> Bool {
        fileName == other.fileName && fileSHA256 == other.fileSHA256
    }

    /// Returns `true` when another installed target still references `spec` so its files are kept.
    static func shouldRetain(
        _ spec: DrafterSpec,
        excludingTargetID: String,
        installedTargets: [(id: String, drafter: DrafterSpec?)]
    ) -> Bool {
        installedTargets.contains {
            $0.id != excludingTargetID && ($0.drafter.map { $0.sharesArtifact(with: spec) } ?? false)
        }
    }

    /// Shared 5-layer DFlash-2 drafter for Muse Glimmer 1.5 30B (`ora19`, `ora`, and `wsp`).
    static let glimmer30B = DrafterSpec(
        fileName: "dflash-Muse-Glimmer-1.5-30B-Q2_K_S-MIX.gguf",
        fileSize: 930_578_688,
        fileSHA256: "119463eefd2066e19f1869dd7f10d89cae71f3a0ae9598b1cfe6bebb3fc0109a",
        source: URL(string:
            "https://huggingface.co/prakharprasad/Muse-Glimmer-1.5-30B-DFlash2-Q2_K_S-MIX-GGUF/resolve/5b446eed53fd6feff4dbba4136fed7ef65015035/dflash-Muse-Glimmer-1.5-30B-Q2_K_S-MIX.gguf")!,
        verifiedKey: "verifiedDrafter",
        leanPackSize: 880_000_000
    )

    /// 3-layer on-policy KL DFlash-2 drafter for Muse-Distill-4B-V4-Loop-Pro (`muse4bLoop`).
    /// Bit-identical artifact to `muse4BV4`, pinned to the `Muse-Distill-4B-V4-Loop-EXL3` release commit.
    static let muse4BV4Loop = DrafterSpec(
        fileName: "dflash-muse-v4-4b-3L-Q3_K-MIX.gguf",
        fileSize: 118_019_328,
        fileSHA256: "07b6f2c72506e5945d0bba081154c5e3190ca59633f49acc00f63e0e847f615c",
        source: URL(string:
            "https://huggingface.co/thecsguy/Muse-Distill-4B-V4-Loop-EXL3/resolve/ab3352b4617ebfcf0ff3cc9adf39e563cf290df2/dflash-muse-v4-4b-3L-Q3_K-MIX.gguf")!,
        verifiedKey: "verifiedDrafterMuse4BV4",
        leanPackSize: 112_000_000
    )

    /// 3-layer on-policy KL DFlash-2 drafter for Muse-Distill-4B-V4 (`muse4b`).
    static let muse4BV4 = DrafterSpec(
        fileName: "dflash-muse-v4-4b-3L-Q3_K-MIX.gguf",
        fileSize: 118_019_328,
        fileSHA256: "07b6f2c72506e5945d0bba081154c5e3190ca59633f49acc00f63e0e847f615c",
        source: URL(string:
            "https://huggingface.co/thecsguy/Muse-Distill-4B-V4-EXL3/resolve/6c286bd88df7cc7b4978aca12443e45244d97ead/dflash-muse-v4-4b-3L-Q3_K-MIX.gguf")!,
        verifiedKey: "verifiedDrafterMuse4BV4",
        leanPackSize: 112_000_000
    )

    /// 3-layer on-policy KL DFlash-2 drafter for Muse-Distill-4B-V3 (legacy).
    static let muse4BV3 = DrafterSpec(
        fileName: "dflash-muse-v3-4b-3L-Q3_K-MIX.gguf",
        fileSize: 118_019_328,
        fileSHA256: "0cd7a899c4574518755a304f889f511854f4ea739d236d2c1ba1f2d1a23ba18c",
        source: URL(string:
            "https://huggingface.co/thecsguy/Muse-Distill-4B-V3-EXL3/resolve/03bcaf724d147fac7d63dd6d5872b57256585cd5/dflash-muse-v3-4b-3L-Q3_K-MIX.gguf")!,
        verifiedKey: "verifiedDrafterMuse4BV3",
        leanPackSize: 112_000_000
    )

    /// Shared 3-layer on-policy KL DFlash-2 drafter for Muse-Distill-4B-V2 (`muse4bMini`).
    static let muse4BV2 = DrafterSpec(
        fileName: "dflash-muse-v2-4b-3L-Q3_K-MIX.gguf",
        fileSize: 118_019_328,
        fileSHA256: "16b9fe4d4728e88f014b4a7537e4be329f912b308efab23f90a1ba61912aa594",
        source: URL(string:
            "https://huggingface.co/thecsguy/Muse-Distill-4B-V2-EXL3/resolve/a00560177316e32f7ae01cd471445c9d73220ea9/dflash-muse-v2-4b-3L-Q3_K-MIX.gguf")!,
        verifiedKey: "verifiedDrafterMuse4BV2",
        leanPackSize: 112_000_000
    )

    /// 2-layer KL DFlash-2 drafter for Muse-Distill-1.7B (`muse17b`).
    static let muse17B = DrafterSpec(
        fileName: "dflash-Muse-Distill-1.7B-2L-KL-Q3_K-MIX.gguf",
        fileSize: 52_247_456,
        fileSHA256: "f2264181df5caa69d2aaee1828b0e7fad7fb2afaf009acbc37e08644af5627a7",
        source: URL(string:
            "https://huggingface.co/thecsguy/Muse-Distill-1.7B-GGUF/resolve/7f2fa70216e018554b3968cccde2131a561d76b5/dflash-Muse-Distill-1.7B-2L-KL-Q3_K-MIX.gguf")!,
        verifiedKey: "verifiedDrafterMuse17B",
        leanPackSize: 48_000_000
    )
}

/// One immutable file inside a multi-file EXL3 checkpoint directory.
struct RemoteFile: Equatable, Hashable {
    let name: String
    let size: Int64
    let sha256: String
    let source: URL
    /// Base weight shards (`model*.safetensors`, `embed_*.safetensors` + index) are deleted after
    /// `.lpack` slimming; config, tokenizer, and runtime sidecars (such as `loop_sidecar.safetensors`)
    /// remain on disk for runtime loading.
    let isWeightShard: Bool
}

/// Describes a multi-file EXL3 checkpoint directory downloaded into Documents, verified file-by-file,
/// packed into a zero-copy `.lpack`, and slimmed by deleting its redundant `.safetensors` shards.
struct Exl3PackageSpec: Equatable, Hashable {
    static let slimManifestName = "loopy_exl3_slim.json"
    static let loopSidecarName = "loop_sidecar.safetensors"

    let directoryName: String
    let files: [RemoteFile]

    var totalDownloadSize: Int64 {
        files.reduce(0) { $0 + $1.size }
    }

    var metadataSize: Int64 {
        files.filter { !$0.isWeightShard }.reduce(0) { $0 + $1.size }
    }

    var requiredRuntimeFiles: [String] {
        files.filter { !$0.isWeightShard }.map(\.name)
    }

    /// Base weight shards deleted after `.lpack` slimming (never includes config/tokenizer or
    /// `loop_sidecar.safetensors`).
    var weightShardFiles: [String] {
        files.filter(\.isWeightShard).map(\.name)
    }

    /// Returns any missing required runtime files in `dir` (and `loopy_exl3_slim.json` when
    /// `requireSlimManifest` is `true`). Preserved sidecars like `loop_sidecar.safetensors`
    /// are included automatically whenever present in `requiredRuntimeFiles`.
    func missingRuntimeFiles(
        in dir: URL,
        requireSlimManifest: Bool = true,
        fileManager: FileManager = .default
    ) -> [String] {
        var missing: [String] = []
        if requireSlimManifest,
           !fileManager.fileExists(atPath: dir.appendingPathComponent(Self.slimManifestName).path) {
            missing.append(Self.slimManifestName)
        }
        for name in requiredRuntimeFiles {
            if !fileManager.fileExists(atPath: dir.appendingPathComponent(name).path) {
                missing.append(name)
            }
        }
        return missing
    }

    /// Returns `true` when `dir` has the slim manifest and every required runtime file on disk.
    func isSlimDirectoryComplete(in dir: URL, fileManager: FileManager = .default) -> Bool {
        missingRuntimeFiles(in: dir, requireSlimManifest: true, fileManager: fileManager).isEmpty
    }

    func verifiedKey(prefix: String, file: RemoteFile) -> String {
        "\(prefix).\(file.name)"
    }

    /// `oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR` pinned at commit
    /// `8131e6afa60f6443c59df9e5362cd31376ba7498` (6.61 GB text-only EXL3 trellis + HAD128_IQ2_XXS).
    static let ora19Bpw: Exl3PackageSpec = {
        let base = "https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR/resolve/8131e6afa60f6443c59df9e5362cd31376ba7498"
        func f(_ name: String, _ size: Int64, _ sha256: String, weight: Bool) -> RemoteFile {
            RemoteFile(
                name: name,
                size: size,
                sha256: sha256,
                source: URL(string: "\(base)/\(name)")!,
                isWeightShard: weight
            )
        }
        return Exl3PackageSpec(
            directoryName: "Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR",
            files: [
                f("config.json", 226_925, "5363290817c9330441c7bb691e79d06ec217f585f47b9399598ab6e04fe0f1c3", weight: false),
                f("generation_config.json", 178, "2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9", weight: false),
                f("chat_template.jinja", 17_034, "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3", weight: false),
                f("tokenizer_config.json", 79_967, "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f", weight: false),
                f("tokenizer.json", 28_129_897, "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d", weight: false),
                f("model.safetensors.index.json", 186_674, "7f25a74ba97cf36e5a9ec518e091250c01484bb2164f843373ff6aebc9d8d4c4", weight: true),
                f("model-00002-of-00002.safetensors", 1_265_003_464, "b84b4940228e6eae780d6d4a0ad7182147f22aaaef6a98db3d924d10b28326b4", weight: true),
                f("model-00001-of-00002.safetensors", 5_341_626_112, "80885102d029bf9363bc1039545870aa22ed569e289eff787e9895ceb56880a5", weight: true),
            ]
        )
    }()

    /// `thecsguy/Muse-Distill-4B-V4-Loop-EXL3` (`4b-1.94g`, 4.00 bpw Tied EXL3 K4 + 53.04 MiB
    /// `Q8_0+FP16` V5 looped sidecar) pinned at commit `ab3352b4617ebfcf0ff3cc9adf39e563cf290df2`.
    static let muse4BV4Loop: Exl3PackageSpec = {
        let base = "https://huggingface.co/thecsguy/Muse-Distill-4B-V4-Loop-EXL3/resolve/ab3352b4617ebfcf0ff3cc9adf39e563cf290df2/4b-1.94g"
        func f(_ name: String, _ size: Int64, _ sha256: String, weight: Bool) -> RemoteFile {
            RemoteFile(
                name: name,
                size: size,
                sha256: sha256,
                source: URL(string: "\(base)/\(name)")!,
                isWeightShard: weight
            )
        }
        return Exl3PackageSpec(
            directoryName: "Muse-Distill-4B-V4-Loop-1.94G",
            files: [
                f("config.json", 1_998, "fca2888dcd4ed9acc528ad65f9d888de5c9088f06540166232c2b4e7cbf1b063", weight: false),
                f("generation_config.json", 214, "028f9b08bebcba78d1e94fc0ab292061dac9560f6d21f019a7f48a3a7caeb8af", weight: false),
                f("chat_template.jinja", 4_049, "3802169b2a02b81e6adb7ab4f64f91ff02db753c8c3a64a01c35192d3a61d8d7", weight: false),
                f("tokenizer_config.json", 693, "928c3c44a7d2168cede835051a5f630c22b9ef4c6f6bd672d2ba8677af2343b3", weight: false),
                f("tokenizer.json", 11_422_650, "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506", weight: false),
                f("quantization_config.json", 348, "7d60e3f065cb21d72021f5031ad6f5948650d0791035200a946a0595d4aced5f", weight: false),
                // Runtime sidecar is preserved by `loopy_glimmer_prepare_slim` and required after slimming.
                f("loop_sidecar.safetensors", 55_620_634, "02b319df930b4c0d61032f54bdcdc18675a1522d95e0ccd07f512c4529a44975", weight: false),
                f("model.safetensors", 2_016_092_124, "20ee927e78ea0700cf6f2e12a2099f14161e4c7525b287b93ec0f096a9694da8", weight: true),
            ]
        )
    }()

    /// `thecsguy/Muse-Distill-4B-V4-EXL3` (`4b-1.89g`, 4.00 bpw Tied EXL3 K4, calibrated 6-domain RLVR + identity)
    /// pinned at commit `6c286bd88df7cc7b4978aca12443e45244d97ead`.
    static let muse4BV4: Exl3PackageSpec = {
        let base = "https://huggingface.co/thecsguy/Muse-Distill-4B-V4-EXL3/resolve/6c286bd88df7cc7b4978aca12443e45244d97ead/4b-1.89g"
        func f(_ name: String, _ size: Int64, _ sha256: String, weight: Bool) -> RemoteFile {
            RemoteFile(
                name: name,
                size: size,
                sha256: sha256,
                source: URL(string: "\(base)/\(name)")!,
                isWeightShard: weight
            )
        }
        return Exl3PackageSpec(
            directoryName: "Muse-Distill-4B-V4-1.89G",
            files: [
                f("config.json", 1_998, "fca2888dcd4ed9acc528ad65f9d888de5c9088f06540166232c2b4e7cbf1b063", weight: false),
                f("generation_config.json", 214, "028f9b08bebcba78d1e94fc0ab292061dac9560f6d21f019a7f48a3a7caeb8af", weight: false),
                f("chat_template.jinja", 4_049, "3802169b2a02b81e6adb7ab4f64f91ff02db753c8c3a64a01c35192d3a61d8d7", weight: false),
                f("tokenizer_config.json", 693, "928c3c44a7d2168cede835051a5f630c22b9ef4c6f6bd672d2ba8677af2343b3", weight: false),
                f("tokenizer.json", 11_422_650, "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506", weight: false),
                f("quantization_config.json", 348, "7d60e3f065cb21d72021f5031ad6f5948650d0791035200a946a0595d4aced5f", weight: false),
                f("model.safetensors", 2_016_092_124, "20ee927e78ea0700cf6f2e12a2099f14161e4c7525b287b93ec0f096a9694da8", weight: true),
            ]
        )
    }()

    /// `thecsguy/Muse-Distill-4B-V3-EXL3` (`4b-1.89g`, 4.00 bpw Tied EXL3 K4, zero K1.5/IQ2_XXS)
    /// pinned at commit `03bcaf724d147fac7d63dd6d5872b57256585cd5`.
    static let muse4BV3: Exl3PackageSpec = {
        let base = "https://huggingface.co/thecsguy/Muse-Distill-4B-V3-EXL3/resolve/03bcaf724d147fac7d63dd6d5872b57256585cd5/4b-1.89g"
        func f(_ name: String, _ size: Int64, _ sha256: String, weight: Bool) -> RemoteFile {
            RemoteFile(
                name: name,
                size: size,
                sha256: sha256,
                source: URL(string: "\(base)/\(name)")!,
                isWeightShard: weight
            )
        }
        return Exl3PackageSpec(
            directoryName: "Muse-Distill-4B-V3-1.89G",
            files: [
                f("config.json", 1_964, "83e34a98bb61085b40fe2d80e01e66ead12f0e141b5d8b849f2ca1f4cd5a520e", weight: false),
                f("generation_config.json", 214, "028f9b08bebcba78d1e94fc0ab292061dac9560f6d21f019a7f48a3a7caeb8af", weight: false),
                f("chat_template.jinja", 4_049, "3802169b2a02b81e6adb7ab4f64f91ff02db753c8c3a64a01c35192d3a61d8d7", weight: false),
                f("tokenizer_config.json", 693, "928c3c44a7d2168cede835051a5f630c22b9ef4c6f6bd672d2ba8677af2343b3", weight: false),
                f("tokenizer.json", 11_422_650, "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506", weight: false),
                f("quantization_config.json", 316, "ec1ba20be290796b31910fa9d1d9a14a978cab4d18288e690ffec774a1ae3ea8", weight: false),
                f("model.safetensors.index.json", 75_250, "d42418d9203b7c699fbebd2e4c43c32f7775bf08b1bd8ce00ffeab291c260157", weight: true),
                f("model.safetensors", 2_016_092_124, "c973e2045b2a685d37024adef6ec82c36e14f36894c4e81ce5771991e0a32db1", weight: true),
            ]
        )
    }()

    /// `thecsguy/Muse-Distill-4B-V2-EXL3` (`4b-1.94g`, 3.90 bpw K3.5/K4 EXL3 + HAD128_IQ2_XXS)
    /// pinned at commit `a00560177316e32f7ae01cd471445c9d73220ea9`.
    static let muse4BV2: Exl3PackageSpec = {
        let base = "https://huggingface.co/thecsguy/Muse-Distill-4B-V2-EXL3/resolve/a00560177316e32f7ae01cd471445c9d73220ea9/4b-1.94g"
        func f(_ name: String, _ size: Int64, _ sha256: String, weight: Bool) -> RemoteFile {
            RemoteFile(
                name: name,
                size: size,
                sha256: sha256,
                source: URL(string: "\(base)/\(name)")!,
                isWeightShard: weight
            )
        }
        return Exl3PackageSpec(
            directoryName: "Muse-Distill-4B-V2-1.94G",
            files: [
                f("config.json", 2_265, "51b0ca3298278683671dcd782496d377c567a029d68a215928819c7399418e59", weight: false),
                f("generation_config.json", 214, "028f9b08bebcba78d1e94fc0ab292061dac9560f6d21f019a7f48a3a7caeb8af", weight: false),
                f("chat_template.jinja", 4_049, "3802169b2a02b81e6adb7ab4f64f91ff02db753c8c3a64a01c35192d3a61d8d7", weight: false),
                f("tokenizer_config.json", 693, "928c3c44a7d2168cede835051a5f630c22b9ef4c6f6bd672d2ba8677af2343b3", weight: false),
                f("tokenizer.json", 11_422_650, "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506", weight: false),
                f("quantization_config.json", 594, "2eb23808484bdccf1a457d44a5bfff520296ef2bd14a666d0bf8e88690d71b7b", weight: false),
                f("model.safetensors.index.json", 75_347, "25a26b8d7a51d92837478eb3d260410a5cde17240b2fe0acc7bc7c773fb24206", weight: true),
                f("embed_had128_iq2_xxs.safetensors", 100_283_072, "1d148988f9be1237847be117bab344aafc03a87640441988fa603b649f189a16", weight: true),
                f("model.safetensors", 1_972_510_596, "be6d0e3da6ca63d7b7faeae973427d776020fcf4b91ba89fede187e0cba438bf", weight: true),
            ]
        )
    }()

    /// `thecsguy/Muse-Distill-4B-V2-EXL3` (`4b-1.10g`, 2.07 bpw K2/K2.5/K3 EXL3 + HAD128_IQ2_XXS)
    /// pinned at commit `a00560177316e32f7ae01cd471445c9d73220ea9`.
    static let muse4BMini: Exl3PackageSpec = {
        let base = "https://huggingface.co/thecsguy/Muse-Distill-4B-V2-EXL3/resolve/a00560177316e32f7ae01cd471445c9d73220ea9/4b-1.10g"
        func f(_ name: String, _ size: Int64, _ sha256: String, weight: Bool) -> RemoteFile {
            RemoteFile(
                name: name,
                size: size,
                sha256: sha256,
                source: URL(string: "\(base)/\(name)")!,
                isWeightShard: weight
            )
        }
        return Exl3PackageSpec(
            directoryName: "Muse-Distill-4B-V2-1.10G",
            files: [
                f("config.json", 2_271, "1292dab0c75b4e0193a1f62d254e8011ae711a51a6206640a488a1a6c8fdf55d", weight: false),
                f("generation_config.json", 214, "028f9b08bebcba78d1e94fc0ab292061dac9560f6d21f019a7f48a3a7caeb8af", weight: false),
                f("chat_template.jinja", 4_049, "3802169b2a02b81e6adb7ab4f64f91ff02db753c8c3a64a01c35192d3a61d8d7", weight: false),
                f("tokenizer_config.json", 693, "928c3c44a7d2168cede835051a5f630c22b9ef4c6f6bd672d2ba8677af2343b3", weight: false),
                f("tokenizer.json", 11_422_650, "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506", weight: false),
                f("quantization_config.json", 600, "5ca4693ea491cb014702e04a8634503ac43a32b833dfaf262ac88b90c703fe3b", weight: false),
                f("model.safetensors.index.json", 75_347, "5989919792445297f8f6d70f815d201d4c0183ff6010e0b62d678cbcf8955df2", weight: true),
                f("embed_had128_iq2_xxs.safetensors", 100_283_072, "1d148988f9be1237847be117bab344aafc03a87640441988fa603b649f189a16", weight: true),
                f("model.safetensors", 1_067_272_972, "56ff511884bb29c74c1512e021633a53eead632cad461d84f54b19ff18bf69f0", weight: true),
            ]
        )
    }()
}
