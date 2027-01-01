import Foundation

enum DeviceFormFactor: String, Equatable {
    case iPhone
    case iPad
    case mac
    case simulator
    case device
}

struct DeviceInfo: Equatable {
    let machine: String
    let marketingName: String
    let chip: String
    let formFactor: DeviceFormFactor

    /// Compact chip label for status capsules (e.g. "A19 Pro", "M4").
    var shortChip: String {
        chip.hasPrefix("Apple ") ? String(chip.dropFirst(6)) : chip
    }

    /// Friendly generic noun ("iPhone", "iPad", "Mac", or "device").
    var deviceNoun: String {
        switch formFactor {
        case .iPhone: return "iPhone"
        case .iPad: return "iPad"
        case .mac: return "Mac"
        case .simulator, .device: return "device"
        }
    }

    var displaySummary: String {
        "\(marketingName) · \(chip)"
    }

    func osLabel(version: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion) -> String {
        let prefix: String
        switch formFactor {
        case .iPad: prefix = "iPadOS"
        case .mac: prefix = "macOS"
        case .iPhone, .simulator, .device: prefix = "iOS"
        }
        return "\(prefix) \(DeviceCatalog.formatOSVersion(version))"
    }

    /// System-prompt runtime line injected via `LoopyGlimmerConfig.runtime_context`.
    func runtimeContext(
        modelName: String,
        residency: String,
        osVersion: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion
    ) -> String {
        "Runtime: 100% local & offline on \(marketingName) · \(chip) GPU · \(osLabel(version: osVersion)) in Loopy (\(modelName), \(residency))."
    }
}

/// Maps `hw.machine` identifiers (e.g. `iPhone18,1`) to human-readable marketing names and Apple Silicon chips.
enum DeviceCatalog {
    static let current: DeviceInfo = {
        var info = utsname()
        uname(&info)
        let machine = withUnsafeBytes(of: &info.machine) {
            String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self)
        }
        let simModel = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"]
        return resolve(machine: machine, simulatorModel: simModel)
    }()

    static func formatOSVersion(_ version: OperatingSystemVersion) -> String {
        if version.patchVersion > 0 {
            return "\(version.majorVersion).\(version.minorVersion).\(version.patchVersion)"
        }
        if version.minorVersion > 0 {
            return "\(version.majorVersion).\(version.minorVersion)"
        }
        return "\(version.majorVersion)"
    }

    static func resolve(machine: String, simulatorModel: String? = nil) -> DeviceInfo {
        if (machine == "arm64" || machine == "x86_64"),
           let sim = simulatorModel, !sim.isEmpty {
            let resolved = resolveHardware(sim)
            return DeviceInfo(
                machine: sim,
                marketingName: resolved.marketingName,
                chip: resolved.chip,
                formFactor: resolved.formFactor
            )
        }
        return resolveHardware(machine)
    }

    private static func resolveHardware(_ machine: String) -> DeviceInfo {
        if let entry = table[machine] {
            return DeviceInfo(
                machine: machine,
                marketingName: entry.name,
                chip: entry.chip,
                formFactor: entry.form
            )
        }
        if machine.hasPrefix("iPhone") {
            return DeviceInfo(machine: machine, marketingName: "iPhone", chip: "Apple Silicon", formFactor: .iPhone)
        }
        if machine.hasPrefix("iPad") {
            return DeviceInfo(machine: machine, marketingName: "iPad", chip: "Apple Silicon", formFactor: .iPad)
        }
        if machine.hasPrefix("Mac") {
            return DeviceInfo(machine: machine, marketingName: "Mac", chip: "Apple Silicon", formFactor: .mac)
        }
        if machine == "arm64" || machine == "x86_64" {
            return DeviceInfo(machine: machine, marketingName: "iOS Simulator", chip: "Apple Silicon", formFactor: .simulator)
        }
        return DeviceInfo(machine: machine, marketingName: "Apple Device", chip: "Apple Silicon", formFactor: .device)
    }

    private struct Entry {
        let name: String
        let chip: String
        let form: DeviceFormFactor
    }

    private static let table: [String: Entry] = [
        // iPhone 17 family
        "iPhone18,1": Entry(name: "iPhone 17 Pro", chip: "Apple A19 Pro", form: .iPhone),
        "iPhone18,2": Entry(name: "iPhone 17 Pro Max", chip: "Apple A19 Pro", form: .iPhone),
        "iPhone18,3": Entry(name: "iPhone 17", chip: "Apple A19", form: .iPhone),
        "iPhone18,4": Entry(name: "iPhone Air", chip: "Apple A19 Pro", form: .iPhone),
        // iPhone 16 family
        "iPhone17,1": Entry(name: "iPhone 16 Pro", chip: "Apple A18 Pro", form: .iPhone),
        "iPhone17,2": Entry(name: "iPhone 16 Pro Max", chip: "Apple A18 Pro", form: .iPhone),
        "iPhone17,3": Entry(name: "iPhone 16", chip: "Apple A18", form: .iPhone),
        "iPhone17,4": Entry(name: "iPhone 16 Plus", chip: "Apple A18", form: .iPhone),
        "iPhone17,5": Entry(name: "iPhone 16e", chip: "Apple A18", form: .iPhone),
        // iPhone 15 family
        "iPhone16,1": Entry(name: "iPhone 15 Pro", chip: "Apple A17 Pro", form: .iPhone),
        "iPhone16,2": Entry(name: "iPhone 15 Pro Max", chip: "Apple A17 Pro", form: .iPhone),
        "iPhone15,4": Entry(name: "iPhone 15", chip: "Apple A16 Bionic", form: .iPhone),
        "iPhone15,5": Entry(name: "iPhone 15 Plus", chip: "Apple A16 Bionic", form: .iPhone),
        // iPhone 14 family
        "iPhone15,2": Entry(name: "iPhone 14 Pro", chip: "Apple A16 Bionic", form: .iPhone),
        "iPhone15,3": Entry(name: "iPhone 14 Pro Max", chip: "Apple A16 Bionic", form: .iPhone),
        "iPhone14,7": Entry(name: "iPhone 14", chip: "Apple A15 Bionic", form: .iPhone),
        "iPhone14,8": Entry(name: "iPhone 14 Plus", chip: "Apple A15 Bionic", form: .iPhone),
        // iPhone 13 & SE 3
        "iPhone14,2": Entry(name: "iPhone 13 Pro", chip: "Apple A15 Bionic", form: .iPhone),
        "iPhone14,3": Entry(name: "iPhone 13 Pro Max", chip: "Apple A15 Bionic", form: .iPhone),
        "iPhone14,4": Entry(name: "iPhone 13 mini", chip: "Apple A15 Bionic", form: .iPhone),
        "iPhone14,5": Entry(name: "iPhone 13", chip: "Apple A15 Bionic", form: .iPhone),
        "iPhone14,6": Entry(name: "iPhone SE (3rd gen)", chip: "Apple A15 Bionic", form: .iPhone),
        // iPad Pro (M4 / M2 / M1)
        "iPad16,3": Entry(name: "iPad Pro 11-inch (M4)", chip: "Apple M4", form: .iPad),
        "iPad16,4": Entry(name: "iPad Pro 11-inch (M4)", chip: "Apple M4", form: .iPad),
        "iPad16,5": Entry(name: "iPad Pro 13-inch (M4)", chip: "Apple M4", form: .iPad),
        "iPad16,6": Entry(name: "iPad Pro 13-inch (M4)", chip: "Apple M4", form: .iPad),
        "iPad14,3": Entry(name: "iPad Pro 11-inch (M2)", chip: "Apple M2", form: .iPad),
        "iPad14,4": Entry(name: "iPad Pro 11-inch (M2)", chip: "Apple M2", form: .iPad),
        "iPad14,5": Entry(name: "iPad Pro 12.9-inch (M2)", chip: "Apple M2", form: .iPad),
        "iPad14,6": Entry(name: "iPad Pro 12.9-inch (M2)", chip: "Apple M2", form: .iPad),
        "iPad13,4": Entry(name: "iPad Pro 11-inch (M1)", chip: "Apple M1", form: .iPad),
        "iPad13,5": Entry(name: "iPad Pro 11-inch (M1)", chip: "Apple M1", form: .iPad),
        "iPad13,6": Entry(name: "iPad Pro 11-inch (M1)", chip: "Apple M1", form: .iPad),
        "iPad13,7": Entry(name: "iPad Pro 11-inch (M1)", chip: "Apple M1", form: .iPad),
        "iPad13,8": Entry(name: "iPad Pro 12.9-inch (M1)", chip: "Apple M1", form: .iPad),
        "iPad13,9": Entry(name: "iPad Pro 12.9-inch (M1)", chip: "Apple M1", form: .iPad),
        "iPad13,10": Entry(name: "iPad Pro 12.9-inch (M1)", chip: "Apple M1", form: .iPad),
        "iPad13,11": Entry(name: "iPad Pro 12.9-inch (M1)", chip: "Apple M1", form: .iPad),
        // iPad Air (M3 / M2 / M1)
        "iPad15,3": Entry(name: "iPad Air 11-inch (M3)", chip: "Apple M3", form: .iPad),
        "iPad15,4": Entry(name: "iPad Air 11-inch (M3)", chip: "Apple M3", form: .iPad),
        "iPad15,5": Entry(name: "iPad Air 13-inch (M3)", chip: "Apple M3", form: .iPad),
        "iPad15,6": Entry(name: "iPad Air 13-inch (M3)", chip: "Apple M3", form: .iPad),
        "iPad14,8": Entry(name: "iPad Air 11-inch (M2)", chip: "Apple M2", form: .iPad),
        "iPad14,9": Entry(name: "iPad Air 11-inch (M2)", chip: "Apple M2", form: .iPad),
        "iPad14,10": Entry(name: "iPad Air 13-inch (M2)", chip: "Apple M2", form: .iPad),
        "iPad14,11": Entry(name: "iPad Air 13-inch (M2)", chip: "Apple M2", form: .iPad),
        "iPad13,16": Entry(name: "iPad Air (M1)", chip: "Apple M1", form: .iPad),
        "iPad13,17": Entry(name: "iPad Air (M1)", chip: "Apple M1", form: .iPad),
        // iPad mini (A17 Pro) & iPad (A16)
        "iPad16,1": Entry(name: "iPad mini (A17 Pro)", chip: "Apple A17 Pro", form: .iPad),
        "iPad16,2": Entry(name: "iPad mini (A17 Pro)", chip: "Apple A17 Pro", form: .iPad),
        "iPad15,7": Entry(name: "iPad (A16)", chip: "Apple A16", form: .iPad),
        "iPad15,8": Entry(name: "iPad (A16)", chip: "Apple A16", form: .iPad),
    ]
}
