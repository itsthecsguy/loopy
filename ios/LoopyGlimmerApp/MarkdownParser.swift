import Foundation

/// Parsed Markdown block types shared by streaming and finished rendering so there is zero
/// layout swap jump when a reply completes.
enum MarkdownBlock: Equatable {
    case text(String)
    case heading(String, level: Int)
    case item(String, marker: String, depth: Int)
    case code(String)
    case table(headers: [String], rows: [[String]])
    case mathBlock(String, boxedAnswer: String?)
    case rule
}

/// Pure Foundation Markdown, pipe-table, and LaTeX/`\boxed{}` parser & formatter.
enum MarkdownParser {
    static func parse(_ source: String) -> [MarkdownBlock] {
        var blocks: [MarkdownBlock] = []
        var text: [String] = []
        var code: [String]?
        var tableLines: [String] = []
        var mathLines: [String]?
        var mathEndDelimiter: String?

        func flushText() {
            if !text.isEmpty {
                blocks.append(.text(text.joined(separator: "\n")))
                text = []
            }
        }

        func flushTable() {
            guard !tableLines.isEmpty else { return }
            if let parsed = parsePipeTable(tableLines) {
                blocks.append(.table(headers: parsed.headers, rows: parsed.rows))
            } else {
                blocks.append(.text(tableLines.joined(separator: "\n")))
            }
            tableLines = []
        }

        func flushAll() {
            flushText()
            flushTable()
        }

        func appendMathBlock(_ raw: String) {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return }
            let boxed = MarkdownMathFormatter.extractLastBoxed(trimmed).map(MarkdownMathFormatter.formatLatex)
            let formatted = MarkdownMathFormatter.formatLatex(trimmed)
            blocks.append(.mathBlock(formatted, boxedAnswer: boxed))
        }

        for line in source.components(separatedBy: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            // 1. Inside fenced code block
            if trimmed.hasPrefix("```") {
                if let lines = code {
                    blocks.append(.code(lines.joined(separator: "\n")))
                    code = nil
                } else {
                    flushAll()
                    code = []
                }
                continue
            }
            if code != nil {
                code?.append(line)
                continue
            }

            // 2. Inside multi-line display math block ($$ ... $$ or \[ ... \])
            if let endDelim = mathEndDelimiter {
                if let range = trimmed.range(of: endDelim) {
                    let before = String(trimmed[..<range.lowerBound])
                    if !before.trimmingCharacters(in: .whitespaces).isEmpty {
                        mathLines?.append(before)
                    }
                    appendMathBlock((mathLines ?? []).joined(separator: "\n"))
                    mathLines = nil
                    mathEndDelimiter = nil
                } else {
                    mathLines?.append(line)
                }
                continue
            }

            // 3. Single-line or opening display math: $$...$$ or \[...\]
            if trimmed.hasPrefix("$$") {
                flushAll()
                let afterOpen = String(trimmed.dropFirst(2))
                if let closeRange = afterOpen.range(of: "$$"), !afterOpen.isEmpty {
                    let inner = String(afterOpen[..<closeRange.lowerBound])
                    appendMathBlock(inner)
                } else {
                    mathLines = afterOpen.isEmpty ? [] : [afterOpen]
                    mathEndDelimiter = "$$"
                }
                continue
            }
            if trimmed.hasPrefix("\\[") {
                flushAll()
                let afterOpen = String(trimmed.dropFirst(2))
                if let closeRange = afterOpen.range(of: "\\]") {
                    let inner = String(afterOpen[..<closeRange.lowerBound])
                    appendMathBlock(inner)
                } else {
                    mathLines = afterOpen.isEmpty ? [] : [afterOpen]
                    mathEndDelimiter = "\\]"
                }
                continue
            }

            // 4. Standalone \boxed{...} line
            if trimmed.hasPrefix("\\boxed{"),
               let extracted = MarkdownMathFormatter.matchStandaloneBoxed(trimmed) {
                flushAll()
                let formatted = MarkdownMathFormatter.formatLatex(extracted)
                blocks.append(.mathBlock(formatted, boxedAnswer: formatted))
                continue
            }

            // 5. Pipe table rows
            if isPipeTableRow(trimmed) {
                if tableLines.isEmpty { flushText() }
                tableLines.append(trimmed)
                continue
            }
            if !tableLines.isEmpty {
                flushTable()
            }

            // 6. Standard Markdown blocks
            if trimmed.isEmpty {
                flushText()
            } else if ["---", "***", "___"].contains(trimmed) {
                flushText()
                blocks.append(.rule)
            } else if let m = trimmed.wholeMatch(of: #/(#{1,6})\s+(.+)/#) {
                flushText()
                blocks.append(.heading(String(m.2), level: m.1.count))
            } else if let m = line.wholeMatch(of: #/(\s*)([-*+]|\d{1,3}[.)])\s+(.+)/#) {
                flushText()
                let marker = m.2.first!.isNumber ? String(m.2) : "•"
                blocks.append(.item(String(m.3), marker: marker, depth: min(m.1.count / 2, 4)))
            } else {
                text.append(line)
            }
        }

        // Flush any unclosed streaming block so content is visible immediately with zero jump.
        if let lines = code {
            blocks.append(.code(lines.joined(separator: "\n")))
        }
        if let lines = mathLines {
            appendMathBlock(lines.joined(separator: "\n"))
        }
        flushAll()
        return blocks
    }

    private static func isPipeTableRow(_ trimmed: String) -> Bool {
        trimmed.hasPrefix("|") && trimmed.filter({ $0 == "|" }).count >= 2
    }

    private static func splitTableCells(_ row: String) -> [String] {
        var s = row.trimmingCharacters(in: .whitespaces)
        if s.hasPrefix("|") { s.removeFirst() }
        if s.hasSuffix("|") { s.removeLast() }
        return s.split(separator: "|", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespaces) }
    }

    private static func isSeparatorRow(_ cells: [String]) -> Bool {
        !cells.isEmpty && cells.allSatisfy { cell in
            let stripped = cell.trimmingCharacters(in: .whitespaces)
            guard stripped.count >= 2 else { return false }
            return stripped.allSatisfy { $0 == "-" || $0 == ":" } && stripped.contains("-")
        }
    }

    private static func parsePipeTable(_ lines: [String]) -> (headers: [String], rows: [[String]])? {
        guard lines.count >= 2 else { return nil }
        let headerCells = splitTableCells(lines[0])
        let secondCells = splitTableCells(lines[1])
        let headers: [String]
        let dataStart: Int
        if isSeparatorRow(secondCells) {
            headers = headerCells
            dataStart = 2
        } else {
            // While streaming, line 1 might still be partial; only render as table once separator appears
            // or if every row has matching pipe columns.
            guard lines.count >= 2, secondCells.count == headerCells.count else { return nil }
            headers = headerCells
            dataStart = 1
        }
        guard !headers.isEmpty else { return nil }
        let colCount = headers.count
        let rows: [[String]] = lines[dataStart...].map { line in
            var cells = splitTableCells(line)
            if cells.count < colCount {
                cells.append(contentsOf: Array(repeating: "", count: colCount - cells.count))
            } else if cells.count > colCount {
                cells = Array(cells.prefix(colCount))
            }
            return cells
        }
        return (headers, rows)
    }
}

/// Lightweight LaTeX / `\boxed{}` formatter for readable on-device math rendering.
enum MarkdownMathFormatter {
    struct InlineSegment: Equatable {
        enum Kind: Equatable {
            case markdown(String)
            case boxed(String)
        }
        let kind: Kind
    }

    /// Splits inline text into normal markdown segments (with inline LaTeX normalized)
    /// and highlighted `\boxed{...}` answer badges.
    static func inlineSegments(_ text: String) -> [InlineSegment] {
        var segments: [InlineSegment] = []
        var buffer = ""
        var i = text.startIndex

        func flushBuffer() {
            if !buffer.isEmpty {
                segments.append(InlineSegment(kind: .markdown(formatInlineMath(buffer))))
                buffer = ""
            }
        }

        while i < text.endIndex {
            if text[i...].hasPrefix("\\boxed{"),
               let (inner, afterEnd) = extractBraced(in: text, openingBrace: text.index(i, offsetBy: 6)) {
                flushBuffer()
                segments.append(InlineSegment(kind: .boxed(formatLatex(inner))))
                i = afterEnd
                continue
            }
            // Handle inline `$ \boxed{...} $` or `\( \boxed{...} \)` cleanly without leaving stray delimiters.
            if text[i] == "$",
               let next = text.index(i, offsetBy: 1, limitedBy: text.endIndex),
               next < text.endIndex, text[next] != "$",
               let close = text[next...].firstIndex(of: "$") {
                let inner = String(text[next..<close]).trimmingCharacters(in: .whitespaces)
                if let boxed = matchStandaloneBoxed(inner) {
                    flushBuffer()
                    segments.append(InlineSegment(kind: .boxed(formatLatex(boxed))))
                    i = text.index(after: close)
                    continue
                }
            }
            if text[i...].hasPrefix("\\("),
               let closeRange = text[text.index(i, offsetBy: 2)...].range(of: "\\)") {
                let inner = String(text[text.index(i, offsetBy: 2)..<closeRange.lowerBound]).trimmingCharacters(in: .whitespaces)
                if let boxed = matchStandaloneBoxed(inner) {
                    flushBuffer()
                    segments.append(InlineSegment(kind: .boxed(formatLatex(boxed))))
                    i = closeRange.upperBound
                    continue
                }
            }
            buffer.append(text[i])
            i = text.index(after: i)
        }
        flushBuffer()
        return segments
    }

    static func matchStandaloneBoxed(_ trimmed: String) -> String? {
        guard trimmed.hasPrefix("\\boxed{") else { return nil }
        let braceIdx = trimmed.index(trimmed.startIndex, offsetBy: 6)
        guard let (inner, endIdx) = extractBraced(in: trimmed, openingBrace: braceIdx),
              trimmed[endIdx...].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return nil
        }
        return inner
    }

    static func extractLastBoxed(_ text: String) -> String? {
        var found: String?
        var i = text.startIndex
        while i < text.endIndex {
            if text[i...].hasPrefix("\\boxed{"),
               let (inner, afterEnd) = extractBraced(in: text, openingBrace: text.index(i, offsetBy: 6)) {
                found = inner
                i = afterEnd
                continue
            }
            i = text.index(after: i)
        }
        return found
    }

    /// Formats inline `$...$` and `\(...\)` spans inside regular markdown prose without touching code spans.
    static func formatInlineMath(_ text: String) -> String {
        var out = ""
        var i = text.startIndex
        var inCode = false
        while i < text.endIndex {
            let ch = text[i]
            if ch == "`" {
                inCode.toggle()
                out.append(ch)
                i = text.index(after: i)
                continue
            }
            if !inCode {
                if text[i...].hasPrefix("\\("),
                   let closeRange = text[text.index(i, offsetBy: 2)...].range(of: "\\)") {
                    let inner = String(text[text.index(i, offsetBy: 2)..<closeRange.lowerBound])
                    out.append(formatLatex(inner))
                    i = closeRange.upperBound
                    continue
                }
                if ch == "$",
                   let next = text.index(i, offsetBy: 1, limitedBy: text.endIndex),
                   next < text.endIndex,
                   text[next] != "$",
                   !text[next].isWhitespace,
                   let close = text[next...].firstIndex(of: "$") {
                    let inner = String(text[next..<close])
                    // Avoid turning currency like "$5 and $10" into math unless it contains math tokens or single var.
                    if !inner.isEmpty,
                       !inner.hasSuffix(" "),
                       (inner.contains("\\") || inner.contains("^") || inner.contains("_")
                        || inner.contains("=") || inner.contains("+") || inner.contains("-")
                        || inner.count <= 12) {
                        out.append(formatLatex(inner))
                        i = text.index(after: close)
                        continue
                    }
                }
            }
            out.append(ch)
            i = text.index(after: i)
        }
        return out
    }

    /// Converts common LaTeX math commands into clean, readable Unicode typography.
    static func formatLatex(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        // Strip outer \boxed{...} wrapper when formatting display math content
        while let (prefix, inner, suffix) = replaceCommandWithOneArg(in: s, command: "\\boxed") {
            s = prefix + inner + suffix
        }
        for cmd in ["\\text", "\\textrm", "\\mathrm", "\\mathbf", "\\mathit", "\\operatorname"] {
            while let (prefix, inner, suffix) = replaceCommandWithOneArg(in: s, command: cmd) {
                s = prefix + inner + suffix
            }
        }
        // \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b}
        for cmd in ["\\dfrac", "\\tfrac", "\\frac"] {
            while let (prefix, num, den, suffix) = replaceCommandWithTwoArgs(in: s, command: cmd) {
                let n = formatLatex(num)
                let d = formatLatex(den)
                let nWrapped = needsParens(n) ? "(\(n))" : n
                let dWrapped = needsParens(d) ? "(\(d))" : d
                s = prefix + "\(nWrapped)/\(dWrapped)" + suffix
            }
        }
        // \sqrt{x}
        while let (prefix, inner, suffix) = replaceCommandWithOneArg(in: s, command: "\\sqrt") {
            let formatted = formatLatex(inner)
            let wrapped = formatted.count == 1 ? formatted : "(\(formatted))"
            s = prefix + "√\(wrapped)" + suffix
        }

        // Remove sizing commands
        for strip in ["\\left", "\\right", "\\big", "\\Big", "\\bigg", "\\Bigg", "\\displaystyle"] {
            s = s.replacingOccurrences(of: strip, with: "")
        }

        // Replace LaTeX symbol tokens (longest first to avoid partial prefix matches)
        for (latex, unicode) in latexSymbols {
            s = s.replacingOccurrences(of: latex, with: unicode)
        }

        // Convert ^{...} and ^x to Unicode superscripts when representable
        s = replaceScript(in: s, marker: "^", table: superscriptMap)
        // Convert _{...} and _x to Unicode subscripts when representable
        s = replaceScript(in: s, marker: "_", table: subscriptMap)

        // Clean up escaped spaces and redundant whitespace
        s = s.replacingOccurrences(of: "\\,", with: " ")
            .replacingOccurrences(of: "\\;", with: " ")
            .replacingOccurrences(of: "\\:", with: " ")
            .replacingOccurrences(of: "\\!", with: "")
            .replacingOccurrences(of: "\\quad", with: "  ")
            .replacingOccurrences(of: "\\qquad", with: "    ")
            .replacingOccurrences(of: "\\%", with: "%")
            .replacingOccurrences(of: "\\$", with: "$")
            .replacingOccurrences(of: "\\{", with: "{")
            .replacingOccurrences(of: "\\}", with: "}")

        return s.trimmingCharacters(in: .whitespaces)
    }

    private static func needsParens(_ s: String) -> Bool {
        s.contains(" ") || s.contains("+") || s.contains("-") || s.contains("−")
    }

    private static func extractBraced(in s: String, openingBrace: String.Index) -> (String, String.Index)? {
        guard openingBrace < s.endIndex, s[openingBrace] == "{" else { return nil }
        var depth = 0
        var idx = openingBrace
        let contentStart = s.index(after: openingBrace)
        while idx < s.endIndex {
            let c = s[idx]
            if c == "{" {
                depth += 1
            } else if c == "}" {
                depth -= 1
                if depth == 0 {
                    return (String(s[contentStart..<idx]), s.index(after: idx))
                }
            }
            idx = s.index(after: idx)
        }
        return nil
    }

    private static func replaceCommandWithOneArg(in s: String, command: String) -> (String, String, String)? {
        let needle = command + "{"
        guard let range = s.range(of: needle) else { return nil }
        let braceIdx = s.index(before: range.upperBound)
        guard let (arg, endIdx) = extractBraced(in: s, openingBrace: braceIdx) else { return nil }
        return (String(s[..<range.lowerBound]), arg, String(s[endIdx...]))
    }

    private static func replaceCommandWithTwoArgs(in s: String, command: String) -> (String, String, String, String)? {
        let needle = command + "{"
        guard let range = s.range(of: needle) else { return nil }
        let brace1 = s.index(before: range.upperBound)
        guard let (arg1, after1) = extractBraced(in: s, openingBrace: brace1) else { return nil }
        var brace2 = after1
        while brace2 < s.endIndex && s[brace2].isWhitespace {
            brace2 = s.index(after: brace2)
        }
        guard let (arg2, after2) = extractBraced(in: s, openingBrace: brace2) else { return nil }
        return (String(s[..<range.lowerBound]), arg1, arg2, String(s[after2...]))
    }

    private static func replaceScript(in s: String, marker: Character, table: [Character: Character]) -> String {
        var out = ""
        var i = s.startIndex
        while i < s.endIndex {
            if s[i] == marker {
                let next = s.index(after: i)
                if next < s.endIndex, s[next] == "{",
                   let (inner, afterEnd) = extractBraced(in: s, openingBrace: next) {
                    if !inner.isEmpty, inner.allSatisfy({ table[$0] != nil }) {
                        out.append(contentsOf: inner.compactMap { table[$0] })
                        i = afterEnd
                        continue
                    }
                } else if next < s.endIndex, let mapped = table[s[next]] {
                    out.append(mapped)
                    i = s.index(after: next)
                    continue
                }
            }
            out.append(s[i])
            i = s.index(after: i)
        }
        return out
    }

    private static let latexSymbols: [(String, String)] = [
        ("\\Leftrightarrow", "⇔"), ("\\leftrightarrow", "↔"),
        ("\\Rightarrow", "⇒"), ("\\rightarrow", "→"), ("\\leftarrow", "←"),
        ("\\implies", "⇒"), ("\\iff", "⇔"), ("\\mapsto", "↦"),
        ("\\approx", "≈"), ("\\equiv", "≡"), ("\\propto", "∝"),
        ("\\infty", "∞"), ("\\partial", "∂"), ("\\nabla", "∇"),
        ("\\times", "×"), ("\\cdot", "·"), ("\\div", "÷"),
        ("\\notin", "∉"), ("\\subseteq", "⊆"), ("\\supseteq", "⊇"),
        ("\\subset", "⊂"), ("\\supset", "⊃"),
        ("\\forall", "∀"), ("\\exists", "∃"),
        ("\\ldots", "…"), ("\\cdots", "⋯"), ("\\dots", "…"),
        ("\\Delta", "Δ"), ("\\Gamma", "Γ"), ("\\Lambda", "Λ"),
        ("\\Omega", "Ω"), ("\\Sigma", "Σ"), ("\\Theta", "Θ"), ("\\Phi", "Φ"), ("\\Psi", "Ψ"),
        ("\\alpha", "α"), ("\\beta", "β"), ("\\gamma", "γ"), ("\\delta", "δ"),
        ("\\epsilon", "ε"), ("\\varepsilon", "ε"), ("\\theta", "θ"), ("\\lambda", "λ"),
        ("\\sigma", "σ"), ("\\omega", "ω"), ("\\phi", "φ"), ("\\psi", "ψ"),
        ("\\leq", "≤"), ("\\geq", "≥"), ("\\neq", "≠"),
        ("\\sum", "∑"), ("\\prod", "∏"), ("\\int", "∫"),
        ("\\cup", "∪"), ("\\cap", "∩"), ("\\deg", "°"),
        ("\\pm", "±"), ("\\mp", "∓"), ("\\le", "≤"), ("\\ge", "≥"), ("\\ne", "≠"),
        ("\\pi", "π"), ("\\mu", "μ"), ("\\in", "∈"), ("\\to", "→"),
    ]

    private static let superscriptMap: [Character: Character] = [
        "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
        "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
        "+": "⁺", "-": "⁻", "=": "⁼", "(": "⁽", ")": "⁾",
        "n": "ⁿ", "i": "ⁱ",
    ]

    private static let subscriptMap: [Character: Character] = [
        "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄",
        "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
        "+": "₊", "-": "₋", "=": "₌", "(": "₍", ")": "₎",
        "a": "ₐ", "e": "ₑ", "i": "ᵢ", "j": "ⱼ", "k": "ₖ",
        "n": "ₙ", "o": "ₒ", "r": "ᵣ", "s": "ₛ", "t": "ₜ", "x": "ₓ",
    ]
}
