// swiftc ios/LoopyGlimmerApp/ContextSaveJob.swift ios/tests/ContextSaveJobTests.swift -o target/context-tests && target/context-tests
import Foundation

@main
struct ContextSaveJobTests {
    @MainActor static func main() {
        var ended: [Int] = []
        let first = ContextSaveJob()
        first.endBackgroundTask = { ended.append(1) }
        let next = ContextSaveJob()
        next.endBackgroundTask = { ended.append(2) }

        first.expire()
        first.finish()
        precondition(first.isStopped && !next.isStopped)
        precondition(ended == [1])

        next.finish()
        next.expire()
        precondition(ended == [1, 2])

        // Ending a task can itself trigger a callback.
        let reentrant = ContextSaveJob()
        reentrant.endBackgroundTask = {
            ended.append(3)
            reentrant.finish()
        }
        reentrant.finish()
        precondition(ended == [1, 2, 3])
    }
}
