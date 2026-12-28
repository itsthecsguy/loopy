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

        checkThinkingChunks()
        print("ok")
    }

    static func checkThinkingChunks() {
        // Empty and whitespace-only thinking blocks must not expose expandable content.
        for blank in ["", " ", "\t", "\n", "\r\n", "  \n\t\r\n  ", "\u{B}\u{C}\u{85}\u{2028}\u{2029}\u{A0}"] {
            check(!blank.hasVisibleContent, "blank has no visible content: \(blank.debugDescription)")
            check(blank.thinkingChunks(trimTrailing: true).isEmpty, "blank trimmed chunks empty")
            check(blank.thinkingChunks(trimTrailing: false).isEmpty, "blank streaming chunks empty")
        }

        // Leading whitespace trimmed in both modes; trailing trimmed only when finished.
        check("\n  hello  \n".hasVisibleContent, "visible content")
        check("\n  hello  \n".thinkingChunks(trimTrailing: true) == ["hello"], "finished trims both ends")
        check("\n  hello  \n".thinkingChunks(trimTrailing: false) == ["hello  ", ""], "streaming keeps trailing")

        // Paragraph breaks and vertical tab behavior match TextLines.
        check("first\n\nsecond".thinkingChunks(trimTrailing: true) == ["first", "", "second"], "paragraph break")
        check("a\u{B}b".thinkingChunks(trimTrailing: true) == ["a\u{B}b"], "vertical tab stays on line")

        // Markdown, code fences, tables, format specifiers, Unicode, emojis and RTL stay intact.
        let special = """
          ```swift
          let x = "%@ %d **bold** _italic_ $x^2$"
          ```
          | col1 | col2 |
          | --- | --- |
          | 👨‍👩‍👧‍👦 | 🇺🇸 e\u{301} שלום العربية |
          """
        let specialChunks = special.thinkingChunks(trimTrailing: true, maxCharacters: 40)
        check(!specialChunks.isEmpty && specialChunks.allSatisfy { $0.count <= 40 }, "special bounded")
        check(specialChunks.joined(separator: " ").contains("👨‍👩‍👧‍👦"), "zwj emoji preserved")
        check(specialChunks.joined(separator: " ").contains("🇺🇸"), "flag preserved")
        check(specialChunks.joined(separator: " ").contains("```swift"), "code fence preserved")

        // Very long unbroken single line (with and without spaces) splits cleanly in O(N) time.
        let longWords = String(repeating: "reasoning step ", count: 2_000) // 30,000 chars, 0 newlines
        let wordChunks = longWords.thinkingChunks(trimTrailing: true, maxCharacters: 400)
        check(wordChunks.count > 70, "long single line split into bounded chunks")
        check(wordChunks.allSatisfy { $0.count <= 400 }, "every word chunk bounded")
        check(wordChunks.joined(separator: " ") == String(longWords.dropLast()), "no words lost")

        let noSpaces = String(repeating: "👨‍👩‍👧‍👦", count: 1_500) + String(repeating: "A", count: 5_000)
        let solidChunks = noSpaces.thinkingChunks(trimTrailing: true, maxCharacters: 400)
        check(solidChunks.allSatisfy { $0.count <= 400 }, "no-space chunks bounded")
        check(solidChunks.joined() == noSpaces, "no-space content exact")

        // Edge cases: leading spaces before a long token, all-space long line, maxCharacters = 1.
        let leadingSpaces = "a\n" + String(repeating: " ", count: 10) + String(repeating: "x", count: 50)
        let leadingChunks = leadingSpaces.thinkingChunks(trimTrailing: true, maxCharacters: 8)
        check(leadingChunks.allSatisfy { $0.count <= 8 }, "leading spaces chunks bounded")
        check("a\n  bcd".thinkingChunks(trimTrailing: true, maxCharacters: 1).allSatisfy { $0.count <= 1 }, "max 1")

        // Streaming fuzz test: prefix chunks stay immutable as tokens arrive, and stay bounded.
        let parts = ["a", " ", "word ", "longerword", "\n", "\n\n", "\r\n", "\t", "é", "e\u{301}", "👨‍👩‍👧‍👦", "🇺🇸", "שלום", "العربية", "```", "|a|b|"]
        for _ in 0..<1_000 {
            var text = ""
            var before: [Substring] = []
            for _ in 0..<Int.random(in: 1...50) {
                text += parts.randomElement()!
                let chunks = text.thinkingChunks(trimTrailing: false, maxCharacters: 16)
                check(chunks.allSatisfy { $0.count <= 16 }, "stream chunk bounded: \(text.debugDescription)")
                if !before.isEmpty {
                    check(
                        chunks.count >= before.count && chunks.prefix(before.count - 1) == before.dropLast(),
                        "finished thinking chunks stay stable: \(text.debugDescription)"
                    )
                }
                before = chunks
            }
            let finalChunks = text.thinkingChunks(trimTrailing: true, maxCharacters: 16)
            check(finalChunks.allSatisfy { $0.count <= 16 }, "final chunk bounded")
            check(finalChunks.isEmpty == !text.hasVisibleContent, "empty matches hasVisibleContent")
        }
    }

    static func isBreak(_ c: Unicode.Scalar) -> Bool { [0xA, 0xC, 0xD, 0x85, 0x2028, 0x2029].contains(c.value) }

    static func check(_ ok: Bool, _ what: String) {
        if !ok { fatalError(what) }
    }
}
