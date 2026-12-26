extension String {
    /// The lines that one `Text` with this string shows, without the breaks between them.
    var textLines: [Substring] {
        // `Text` does not break at a vertical tab, but `isNewline` includes it.
        split(omittingEmptySubsequences: false) { $0.isNewline && $0 != "\u{B}" }
    }
}
