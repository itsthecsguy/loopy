// swiftc ios/LoopyGlimmerApp/ChatScrollState.swift ios/tests/ChatScrollStateTests.swift -o target/chat-scroll-state-tests && target/chat-scroll-state-tests
import Foundation

@main
struct ChatScrollStateTests {
    static func main() {
        // 1. Top-pinning a 15-line sent message computes exact dynamic trailing turn spacer.
        var state = ChatScrollState()
        precondition(state.isAtBottom)
        precondition(!state.userDetached)
        precondition(!state.shouldShowJumpToLatest(hasMessages: true))
        precondition(state.trailingSpacerHeight(viewportHeight: 700, activeTurnHeight: 120) == 0)

        let msgID = UUID()
        state.didSend(userMessageID: msgID)
        precondition(state.pinnedUserID == msgID)
        precondition(!state.userDetached)
        // 15-line user bubble (~320pt) inside 700pt viewport -> 700 - 320 - 24 = 356pt trailing spacer.
        precondition(state.trailingSpacerHeight(viewportHeight: 700, activeTurnHeight: 320) == 356)
        // As assistant reply grows past viewport height, spacer clamps smoothly to 0.
        precondition(state.trailingSpacerHeight(viewportHeight: 700, activeTurnHeight: 720) == 0)

        // 2. Follow-bottom state machine: user drags away (>48pt) -> detaches and shows Jump to Latest.
        state.updateScrollGeometry(distanceFromBottom: 30, isUserDragging: true)
        precondition(state.isAtBottom)
        precondition(!state.userDetached)
        precondition(!state.shouldShowJumpToLatest(hasMessages: true))

        state.updateScrollGeometry(distanceFromBottom: 120, isUserDragging: true)
        precondition(!state.isAtBottom)
        precondition(state.userDetached)
        precondition(state.shouldShowJumpToLatest(hasMessages: true))
        precondition(!state.shouldShowJumpToLatest(hasMessages: false))

        // Programmatic scroll back to within <48pt clears detached state.
        state.updateScrollGeometry(distanceFromBottom: 10, isUserDragging: false)
        precondition(state.isAtBottom)
        precondition(!state.userDetached)

        // Jump to latest clears pinnedUserID and userDetached.
        state.updateScrollGeometry(distanceFromBottom: 240, isUserDragging: true)
        state.didJumpToLatest()
        precondition(state.pinnedUserID == nil)
        precondition(!state.userDetached)
        precondition(state.isAtBottom)

        // 3. EffortMode thermal guardrails.
        precondition(EffortMode.ultra.effective(thermalLevel: 0) == .ultra)
        precondition(!EffortMode.ultra.isThermallyCapped(thermalLevel: 1))
        precondition(EffortMode.ultra.effective(thermalLevel: 2) == .deep)
        precondition(EffortMode.max.effective(thermalLevel: 2) == .deep)
        precondition(EffortMode.deep.effective(thermalLevel: 2) == .deep)
        precondition(EffortMode.ultra.isThermallyCapped(thermalLevel: 2))
        precondition(EffortMode.deep.effective(thermalLevel: 3) == .auto)
        precondition(EffortMode.auto.effective(thermalLevel: 3) == .auto)
        precondition(!EffortMode.auto.isThermallyCapped(thermalLevel: 3))

        // 4. RAM-fit badge classification (including Muse 4B V4-Loop-Pro 2.31 GiB on 6 GB & 8 GB devices).
        precondition(MemoryFitLevel.evaluate(estimatedGiB: 2.31, availableGiB: 3.4, workingSetGiB: 3.8) == .fitsRAM)
        precondition(MemoryFitLevel.evaluate(estimatedGiB: 2.31, availableGiB: 5.5, workingSetGiB: 5.8) == .fitsRAM)
        precondition(MemoryFitLevel.evaluate(estimatedGiB: 2.45, availableGiB: 5.5, workingSetGiB: 8.0) == .fitsRAM)
        precondition(MemoryFitLevel.evaluate(estimatedGiB: 7.0, availableGiB: 5.5, workingSetGiB: 8.0) == .tightRAM)
        precondition(MemoryFitLevel.evaluate(estimatedGiB: 9.8, availableGiB: 5.5, workingSetGiB: 8.0) == .streamed)
    }
}
