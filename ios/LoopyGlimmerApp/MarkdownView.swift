import SwiftUI
import UIKit

/// The parts of Markdown that chat models use: headings, lists, code blocks and inline styles.
struct MarkdownView: View {
    enum Block: Equatable {
        case text(String)
        case heading(String, level: Int)
        case item(String, marker: String, depth: Int)
        case code(String)
        case rule
    }

    private let blocks: [Block]

    init(_ source: String) { blocks = Self.parse(source) }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                switch block {
                case .text(let s):
                    inline(s)
                case .heading(let s, let level):
                    inline(s).font(level == 1 ? .title2.bold() : level == 2 ? .title3.bold() : .headline)
                case .item(let s, let marker, let depth):
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(marker).foregroundStyle(.secondary)
                        inline(s)
                    }
                    .padding(.leading, CGFloat(depth) * 16)
                case .code(let s):
                    code(s)
                case .rule:
                    Divider()
                }
            }
        }
        .textSelection(.enabled)
    }

    private func inline(_ s: String) -> Text {
        let options = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        return Text((try? AttributedString(markdown: s, options: options)) ?? AttributedString(s))
    }

    private func code(_ s: String) -> some View {
        ScrollView(.horizontal, showsIndicators: false) {
            Text(s).font(.footnote.monospaced()).fixedSize().padding(12).padding(.trailing, 28)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.secondary.opacity(0.12), in: RoundedRectangle(cornerRadius: 12))
        .overlay(alignment: .topTrailing) {
            Button("Copy code", systemImage: "doc.on.doc") { UIPasteboard.general.string = s }
                .labelStyle(.iconOnly).buttonStyle(.plain).font(.caption).foregroundStyle(.secondary).padding(10)
        }
    }

    static func parse(_ source: String) -> [Block] {
        var blocks: [Block] = []
        var text: [String] = []
        var code: [String]?
        var table: [String] = []
        func flush() {
            if !text.isEmpty { blocks.append(.text(text.joined(separator: "\n"))) }
            if !table.isEmpty { blocks.append(.code(table.joined(separator: "\n"))) }
            text = []
            table = []
        }
        for line in source.components(separatedBy: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") {
                if let lines = code {
                    blocks.append(.code(lines.joined(separator: "\n")))
                    code = nil
                } else {
                    flush()
                    code = []
                }
                continue
            }
            if code != nil {
                code?.append(line)
                continue
            }
            if trimmed.hasPrefix("|") {
                if table.isEmpty { flush() }
                table.append(trimmed)
                continue
            }
            if !table.isEmpty { flush() }
            if trimmed.isEmpty {
                flush()
            } else if ["---", "***", "___"].contains(trimmed) {
                flush()
                blocks.append(.rule)
            } else if let m = trimmed.wholeMatch(of: #/(#{1,6})\s+(.+)/#) {
                flush()
                blocks.append(.heading(String(m.2), level: m.1.count))
            } else if let m = line.wholeMatch(of: #/(\s*)([-*+]|\d{1,3}[.)])\s+(.+)/#) {
                flush()
                let marker = m.2.first!.isNumber ? String(m.2) : "•"
                blocks.append(.item(String(m.3), marker: marker, depth: min(m.1.count / 2, 4)))
            } else {
                text.append(line)
            }
        }
        // A block that is still being written.
        if let lines = code { blocks.append(.code(lines.joined(separator: "\n"))) }
        flush()
        return blocks
    }
}
