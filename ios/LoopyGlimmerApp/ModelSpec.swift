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
}

/// One immutable file inside a multi-file EXL3 checkpoint directory.
struct RemoteFile: Equatable, Hashable {
    let name: String
    let size: Int64
    let sha256: String
    let source: URL
    /// Weight shards (`*.safetensors` + index) are deleted after `.lpack` slimming;
    /// config and tokenizer files remain on disk for runtime loading.
    let isWeightShard: Bool
}

/// Describes a multi-file EXL3 checkpoint directory downloaded into Documents, verified file-by-file,
/// packed into a zero-copy `.lpack`, and slimmed by deleting its redundant `.safetensors` shards.
struct Exl3PackageSpec: Equatable, Hashable {
    static let slimManifestName = "loopy_exl3_slim.json"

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
}
