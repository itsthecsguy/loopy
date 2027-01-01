// swiftc ios/LoopyGlimmerApp/DeviceCatalog.swift ios/tests/DeviceCatalogTests.swift -o target/device-catalog-tests && target/device-catalog-tests
import Foundation

@main
struct DeviceCatalogTests {
    static func main() {
        // 1. iPhone 17 Pro -> Apple A19 Pro + exact runtime_context string.
        let p17 = DeviceCatalog.resolve(machine: "iPhone18,1")
        precondition(p17.marketingName == "iPhone 17 Pro")
        precondition(p17.chip == "Apple A19 Pro")
        precondition(p17.shortChip == "A19 Pro")
        precondition(p17.formFactor == .iPhone)
        precondition(p17.deviceNoun == "iPhone")
        precondition(p17.displaySummary == "iPhone 17 Pro · Apple A19 Pro")

        let ios26 = OperatingSystemVersion(majorVersion: 26, minorVersion: 0, patchVersion: 0)
        precondition(p17.osLabel(version: ios26) == "iOS 26")
        let ctx = p17.runtimeContext(modelName: "Muse Distill 4B V4", residency: "2.0 GB resident", osVersion: ios26)
        precondition(ctx == "Runtime: 100% local & offline on iPhone 17 Pro · Apple A19 Pro GPU · iOS 26 in Loopy (Muse Distill 4B V4, 2.0 GB resident).")

        // 2. iPad Pro M4 -> iPadOS label + iPad noun (never hardcoded "iPhone").
        let ipadM4 = DeviceCatalog.resolve(machine: "iPad16,5")
        precondition(ipadM4.marketingName == "iPad Pro 13-inch (M4)")
        precondition(ipadM4.chip == "Apple M4")
        precondition(ipadM4.shortChip == "M4")
        precondition(ipadM4.formFactor == .iPad)
        precondition(ipadM4.deviceNoun == "iPad")
        let ipados = OperatingSystemVersion(majorVersion: 26, minorVersion: 1, patchVersion: 2)
        precondition(ipadM4.osLabel(version: ipados) == "iPadOS 26.1.2")

        // 3. Simulator resolves SIMULATOR_MODEL_IDENTIFIER when provided.
        let sim = DeviceCatalog.resolve(machine: "arm64", simulatorModel: "iPhone18,2")
        precondition(sim.marketingName == "iPhone 17 Pro Max")
        precondition(sim.chip == "Apple A19 Pro")
        precondition(sim.formFactor == .iPhone)

        // 4. Future unknown iPhone/iPad identifiers degrade gracefully.
        let futurePhone = DeviceCatalog.resolve(machine: "iPhone20,1")
        precondition(futurePhone.marketingName == "iPhone")
        precondition(futurePhone.formFactor == .iPhone)

        let futurePad = DeviceCatalog.resolve(machine: "iPad20,1")
        precondition(futurePad.marketingName == "iPad")
        precondition(futurePad.deviceNoun == "iPad")
    }
}
