// Checks that a growing answer split into lines still has all of its text.
// swiftc ios/LoopyGlimmerApp/TextLines.swift ios/tests/TextLinesTests.swift -o target/text-lines-tests && target/text-lines-tests

@main
enum TextLinesTests {
    static func main() {
        // Every break that `Text` knows, and none that it does not.
        for br in ["\n", "\r", "\r\n", "\u{C}", "\u{85}", "\u{2028}", "\u{2029}"] {
            check(("a" + br + "b").textLines == ["a", "b"], "break \(br.unicodeScalars.map(\.value))")
        }
        for other in ["\u{B}", "\t", " ", "\u{200B}", "\u{A0}"] {
            check(("a" + other + "b").textLines.count == 1, "no break \(other.unicodeScalars.map(\.value))")
        }
        check("".textLines == [""], "empty")
        check("\n\n".textLines == ["", "", ""], "empty lines count")
        check("  a \n\tb\t".textLines == ["  a ", "\tb\t"], "spaces stay")

        // Random text, arriving in random pieces.
        let parts = ["a", " ", "\t", "word", "\n", "\n\n", "\r\n", "\r", "\u{2028}", "\u{B}", "é", "e\u{301}", "\u{301}", "👨‍👩‍👧", "🇺🇸", "שלום", "العربية"]
        for _ in 0..<2_000 {
            var text = "", before: [Substring] = [""]
            for _ in 0..<Int.random(in: 1...40) {
                text += parts.randomElement()!
                let lines = text.textLines
                check(lines.joined().unicodeScalars.elementsEqual(text.unicodeScalars.filter { !isBreak($0) }), "all text is shown: \(text.debugDescription)")
                // Only the last line may change, or updates would redraw the finished ones.
                check(lines.count >= before.count && lines.prefix(before.count - 1) == before.dropLast(), "finished lines stay: \(text.debugDescription)")
                before = lines
            }
        }
        print("ok")
    }

    static func isBreak(_ c: Unicode.Scalar) -> Bool { [0xA, 0xC, 0xD, 0x85, 0x2028, 0x2029].contains(c.value) }

    static func check(_ ok: Bool, _ what: String) {
        if !ok { fatalError(what) }
    }
}
