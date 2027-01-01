import Foundation

/// Pure scroll-follow & top-pin state machine for `ChatView`.
/// Keeps long sent messages cleanly pinned at the top of the viewport with zero send jump,
/// tracks when the user manually detaches from the bottom, and drives the "Jump to latest" pill.
struct ChatScrollState: Equatable {
    static let bottomThreshold: Double = 48.0
    static let defaultTurnPadding: Double = 24.0

    var pinnedUserID: UUID?
    var userDetached = false
    var isAtBottom = true
    var distanceFromBottom: Double = 0

    /// Show the floating "Jump to latest" pill whenever the user has scrolled away from the bottom.
    func shouldShowJumpToLatest(hasMessages: Bool) -> Bool {
        hasMessages && !isAtBottom
    }

    /// Dynamic trailing spacer height so a newly sent message (short or 15+ lines) can sit cleanly
    /// pinned at the top of the viewport without overshooting or snapping to the bottom.
    func trailingSpacerHeight(
        viewportHeight: Double,
        activeTurnHeight: Double,
        bottomPadding: Double = defaultTurnPadding
    ) -> Double {
        guard pinnedUserID != nil, viewportHeight > 0 else { return 0 }
        return max(0, viewportHeight - activeTurnHeight - bottomPadding)
    }

    /// Call on Send: pins the newly sent user message at the top and re-engages follow mode.
    mutating func didSend(userMessageID: UUID) {
        pinnedUserID = userMessageID
        userDetached = false
    }

    /// Call when `ScrollGeometry` updates. Only an active user drag/scroll detaches from bottom.
    mutating func updateScrollGeometry(distanceFromBottom rawDistance: Double, isUserDragging: Bool) {
        let clamped = max(0, rawDistance)
        distanceFromBottom = clamped
        let nearBottom = clamped < Self.bottomThreshold
        isAtBottom = nearBottom
        if nearBottom {
            userDetached = false
        } else if isUserDragging {
            userDetached = true
        }
    }

    /// Call when the user taps "Jump to latest".
    mutating func didJumpToLatest() {
        userDetached = false
        pinnedUserID = nil
        isAtBottom = true
        distanceFromBottom = 0
    }

    /// Call when clearing the conversation.
    mutating func reset() {
        pinnedUserID = nil
        userDetached = false
        isAtBottom = true
        distanceFromBottom = 0
    }
}

/// Reasoning effort preference with thermal guardrails (wired into `reasoning_strength` today
/// and ready for the looped 4-tier backend).
enum EffortMode: String, CaseIterable, Identifiable, Equatable {
    case auto
    case deep
    case max
    case ultra

    var id: String { rawValue }

    var title: String {
        switch self {
        case .auto: return "Auto"
        case .deep: return "Deep"
        case .max: return "Max"
        case .ultra: return "Ultra"
        }
    }

    var summary: String {
        switch self {
        case .auto: return "Fast adaptive depth"
        case .deep: return "Balanced deeper thinking"
        case .max: return "Maximum single-pass depth"
        case .ultra: return "Peak depth (thermal-guarded)"
        }
    }

    /// Mapped to `LoopyGlimmerConfig.reasoning_strength` (8 / 32 / 256 / 512).
    var reasoningStrength: UInt32 {
        switch self {
        case .auto: return 8
        case .deep: return 32
        case .max: return 256
        case .ultra: return 512
        }
    }

    /// Thermal guardrail:
    /// - 0 (nominal) / 1 (fair): full requested mode
    /// - 2 (serious): cap `max`/`ultra` -> `deep`
    /// - 3 (critical): cap all modes -> `auto`
    func effective(thermalLevel: Int) -> EffortMode {
        if thermalLevel >= 3 {
            return .auto
        }
        if thermalLevel == 2 {
            return (self == .max || self == .ultra) ? .deep : self
        }
        return self
    }

    func isThermallyCapped(thermalLevel: Int) -> Bool {
        effective(thermalLevel: thermalLevel) != self
    }
}

/// RAM-fit assessment for Model Manager badges using live `os_proc_available_memory()` / GPU working set.
enum MemoryFitLevel: Equatable {
    case fitsRAM
    case tightRAM
    case streamed

    var label: String {
        switch self {
        case .fitsRAM: return "Fits RAM"
        case .tightRAM: return "Tight RAM"
        case .streamed: return "Streamed"
        }
    }

    static func evaluate(estimatedGiB: Double, availableGiB: Double, workingSetGiB: Double) -> MemoryFitLevel {
        let budget = max(availableGiB, workingSetGiB)
        guard budget > 0 else { return .fitsRAM }
        if estimatedGiB <= budget * 0.78 {
            return .fitsRAM
        }
        if estimatedGiB <= budget * 0.96 {
            return .tightRAM
        }
        return .streamed
    }
}
