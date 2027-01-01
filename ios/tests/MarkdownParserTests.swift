// swiftc ios/LoopyGlimmerApp/MarkdownParser.swift ios/tests/MarkdownParserTests.swift -o target/markdown-parser-tests && target/markdown-parser-tests
import Foundation

@main
struct MarkdownParserTests {
    static func main() {
        // 1. Scrollable Markdown pipe table parsing.
        let mdTable = """
        Here is the comparison:

        | Model | Size | Speed |
        | --- | ---: | ---: |
        | Muse 4B V4 | 1.9 GB | 78 tok/s |
        | Muse 1.7B | 1.0 GB | 110 tok/s |
        """
        let blocks = MarkdownParser.parse(mdTable)
        precondition(blocks.count == 2)
        precondition(blocks[0] == .text("Here is the comparison:"))
        precondition(blocks[1] == .table(
            headers: ["Model", "Size", "Speed"],
            rows: [
                ["Muse 4B V4", "1.9 GB", "78 tok/s"],
                ["Muse 1.7B", "1.0 GB", "110 tok/s"],
            ]
        ))

        // 2. Display math & nested \boxed{\frac{3}{4}} extraction.
        let mathDoc = """
        Solve:
        $$
        x = \\frac{3}{4} \\implies \\boxed{\\frac{3}{4}}
        $$
        """
        let mathBlocks = MarkdownParser.parse(mathDoc)
        precondition(mathBlocks.count == 2)
        if case .mathBlock(let formatted, let boxed) = mathBlocks[1] {
            precondition(formatted.contains("⇒"))
            precondition(boxed == "3/4")
        } else {
            preconditionFailure("Expected .mathBlock, got \(mathBlocks[1])")
        }

        // 3. Inline \boxed{} and superscripts/Greek symbols.
        let segs = MarkdownMathFormatter.inlineSegments("Therefore $x^2 + \\pi$ gives \\boxed{2103}.")
        precondition(segs.count == 3)
        precondition(segs[0] == .init(kind: .markdown("Therefore x² + π gives ")))
        precondition(segs[1] == .init(kind: .boxed("2103")))
        precondition(segs[2] == .init(kind: .markdown(".")))

        // 4. Standalone \boxed{} line.
        let standalone = MarkdownParser.parse("\\boxed{42}")
        precondition(standalone == [.mathBlock("42", boxedAnswer: "42")])
    }
}
