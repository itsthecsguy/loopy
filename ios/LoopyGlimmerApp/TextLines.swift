extension String {
    /// The lines that one `Text` with this string shows, without the breaks between them.
    var textLines: [Substring] {
        // `Text` does not break at a vertical tab, but `isNewline` includes it.
        split(omittingEmptySubsequences: false) { $0.isNewline && $0 != "\u{B}" }
    }

    /// Whether the string contains any non-whitespace, non-newline character.
    var hasVisibleContent: Bool {
        contains { !$0.isWhitespace && !$0.isNewline }
    }

    /// Splits thinking text into bounded, newline-preserving chunks so SwiftUI can render long
    /// thoughts lazily without allocating one oversized backing store.
    /// When `trimTrailing` is false (while streaming), only leading whitespace is trimmed so
    /// previously emitted chunks remain stable as more text arrives at the end.
    func thinkingChunks(trimTrailing: Bool = true, maxCharacters: Int = 400) -> [Substring] {
        guard let first = firstIndex(where: { !$0.isWhitespace && !$0.isNewline }) else { return [] }
        let slice: Substring
        if trimTrailing, let last = lastIndex(where: { !$0.isWhitespace && !$0.isNewline }) {
            slice = self[first...last]
        } else {
            slice = self[first...]
        }
        let lines = slice.split(omittingEmptySubsequences: false) { $0.isNewline && $0 != "\u{B}" }
        guard maxCharacters > 0 else { return lines }
        var chunks: [Substring] = []
        chunks.reserveCapacity(lines.count)
        for line in lines {
            var start = line.startIndex
            if start == line.endIndex {
                chunks.append(line)
                continue
            }
            while start < line.endIndex {
                guard let limit = line.index(start, offsetBy: maxCharacters, limitedBy: line.endIndex),
                      limit < line.endIndex else {
                    chunks.append(line[start...])
                    break
                }
                if let space = line[start..<limit].lastIndex(where: { $0.isWhitespace }), space > start {
                    chunks.append(line[start..<space])
                    start = line.index(after: space)
                } else {
                    chunks.append(line[start..<limit])
                    start = limit
                }
            }
        }
        return chunks
    }
}
