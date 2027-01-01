import SwiftUI
import UIKit

/// Incremental block-level Markdown renderer used for BOTH live streaming and finished replies,
/// eliminating end-of-reply reflow jumps while supporting headings, lists, code blocks,
/// scrollable Markdown pipe tables, and `\boxed{}` / LaTeX math formatting.
struct MarkdownView: View, Equatable {
    private let source: String
    private let streaming: Bool
    private let blocks: [MarkdownBlock]

    init(_ source: String, streaming: Bool = false) {
        self.source = source
        self.streaming = streaming
        self.blocks = MarkdownParser.parse(source)
    }

    static func == (lhs: MarkdownView, rhs: MarkdownView) -> Bool {
        lhs.source == rhs.source && lhs.streaming == rhs.streaming
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                MarkdownBlockView(block: block, selectable: !streaming)
                    .equatable()
            }
        }
        .geometryGroup()
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct MarkdownBlockView: View, Equatable {
    let block: MarkdownBlock
    let selectable: Bool

    var body: some View {
        Group {
            switch block {
            case .text(let s):
                inlineView(s)
            case .heading(let s, let level):
                inlineView(s)
                    .font(level == 1 ? .title2.bold() : level == 2 ? .title3.bold() : .headline)
            case .item(let s, let marker, let depth):
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(marker).foregroundStyle(.secondary)
                    inlineView(s)
                }
                .padding(.leading, CGFloat(depth) * 16)
            case .code(let s):
                codeBlock(s)
            case .table(let headers, let rows):
                tableBlock(headers: headers, rows: rows)
            case .mathBlock(let formatted, let boxedAnswer):
                mathBlock(formatted: formatted, boxedAnswer: boxedAnswer)
            case .rule:
                Divider()
            }
        }
        .modifier(ConditionalTextSelection(enabled: selectable))
    }

    @ViewBuilder
    private func inlineView(_ s: String) -> some View {
        let segments = MarkdownMathFormatter.inlineSegments(s)
        let hasBoxed = segments.contains {
            if case .boxed = $0.kind { return true }
            return false
        }
        if !hasBoxed {
            inlineMarkdownText(MarkdownMathFormatter.formatInlineMath(s))
        } else {
            VStack(alignment: .leading, spacing: 6) {
                ForEach(Array(segments.enumerated()), id: \.offset) { _, seg in
                    switch seg.kind {
                    case .markdown(let text):
                        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !trimmed.isEmpty {
                            inlineMarkdownText(trimmed)
                        }
                    case .boxed(let answer):
                        boxedPill(answer)
                    }
                }
            }
        }
    }

    private func inlineMarkdownText(_ s: String) -> Text {
        let options = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        return Text((try? AttributedString(markdown: s, options: options)) ?? AttributedString(s))
    }

    private func boxedPill(_ answer: String) -> some View {
        HStack(spacing: 8) {
            Text(answer)
                .font(.body.monospaced().weight(.semibold))
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(Color.accentColor.opacity(0.14), in: RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .strokeBorder(Color.accentColor.opacity(0.55), lineWidth: 1.25)
        )
    }

    private func mathBlock(formatted: String, boxedAnswer: String?) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            if let boxed = boxedAnswer, boxed == formatted {
                boxedPill(boxed)
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    Text(formatted)
                        .font(.callout.monospaced())
                        .padding(.horizontal, 12)
                        .padding(.vertical, 10)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.secondary.opacity(0.10), in: RoundedRectangle(cornerRadius: 10))
                if let boxed = boxedAnswer {
                    boxedPill(boxed)
                }
            }
        }
    }

    private func codeBlock(_ s: String) -> some View {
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

    private func tableBlock(headers: [String], rows: [[String]]) -> some View {
        ScrollView(.horizontal, showsIndicators: true) {
            Grid(alignment: .leading, horizontalSpacing: 0, verticalSpacing: 0) {
                GridRow {
                    ForEach(Array(headers.enumerated()), id: \.offset) { _, header in
                        inlineMarkdownText(MarkdownMathFormatter.formatInlineMath(header))
                            .font(.footnote.weight(.semibold))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 7)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                .background(Color.secondary.opacity(0.16))

                ForEach(Array(rows.enumerated()), id: \.offset) { rowIdx, row in
                    Divider()
                    GridRow {
                        ForEach(Array(row.enumerated()), id: \.offset) { _, cell in
                            inlineMarkdownText(MarkdownMathFormatter.formatInlineMath(cell))
                                .font(.footnote)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                    .background(rowIdx.isMultiple(of: 2) ? Color.clear : Color.secondary.opacity(0.06))
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .overlay(
                RoundedRectangle(cornerRadius: 10)
                    .strokeBorder(Color.secondary.opacity(0.25), lineWidth: 1)
            )
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct ConditionalTextSelection: ViewModifier {
    let enabled: Bool

    func body(content: Content) -> some View {
        if enabled {
            content.textSelection(.enabled)
        } else {
            content
        }
    }
}
