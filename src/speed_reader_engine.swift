// The speed reader's timing engine: which words to show, for how long, and
// which letter the eye rests on.
//
// Foundation only: no views, no timers.

import Foundation

enum SpeedRead {
    enum CodeBlocks: String, Codable, CaseIterable {
        case pause, skip, read
    }

    struct EngineOptions: Codable, Equatable {
        var wpm: Double = 350
        var chunk: Int = 1
        var longWords: Double = 1
        var commaPause: Double = 1.5
        var sentencePause: Double = 2.5
        var paragraphPause: Double = 3.0
        var headingFactor: Double = 1.5
        var numberFactor: Double = 1.5
        var codeFactor: Double = 1.8
        var holdAverage: Bool = false
        var codeBlocks: CodeBlocks = .pause
        var maxLength: Int = 13
        var focus: Int = 0                // focus letter: -3 (earlier) ... +3 (later) steps

        init() {}
    }

    enum TokenKind: String, Codable {
        case plain, number, code, url, heading, card
    }

    struct Card: Equatable {
        var type: String          // "code" or "table"
        var lang: String
        var lines: [String]
    }

    struct Token: Equatable {
        var text: String
        var pivot: Int            // index in Unicode scalars; -1 for a card
        var ms: Int
        var w0: Int
        var w1: Int
        var sentence: Int
        var para: Int
        var kind: TokenKind
        var badge: String?
        var card: Card?
    }

    struct Word: Equatable {
        var text: String
        var sentence: Int
        var para: Int
    }

    struct Tokenized {
        var words: [Word]
        var tokens: [Token]
        var totalMs: Int
        var options: EngineOptions
        var wordCount: Int { words.count }
    }

    enum Engine {
        static let longStep = 0.06
        static let longFree = 6
        static let longCap = 2.0
        static let minFactor = 0.5
        static let chunkChars = 16
        static let cutSize = 10
        static let ramp: [Double] = [2.0, 1.6, 1.3]

        static let abbreviations: Set<String> = ["e.g.", "i.e.", "vs.", "mr.", "mrs.", "ms.", "dr.", "st.", "cf.", "approx."]
        static let open: Set<Unicode.Scalar> = ["(", "[", "{", "\"", "'", "\u{2018}", "\u{201C}", "\u{00AB}", "<"]
        static let close: Set<Unicode.Scalar> = [")", "]", "}", "\"", "'", "\u{2019}", "\u{201D}", "\u{00BB}", ">"]
        static let sentenceEnd: Set<Unicode.Scalar> = [".", "!", "?", "\u{2026}"]
        static let commaLike: Set<Unicode.Scalar> = [",", ";", ":", "\u{2014}", "\u{2013}"]
        static let trailing: Set<Unicode.Scalar> = [".", ",", ";", ":", "!", "?", "\u{2026}", ")", "]", "}", "\"", "'", "\u{2019}", "\u{201D}", "\u{00BB}"]
        static let splitAfter: Set<Unicode.Scalar> = ["/", "_", "-", "."]

        // MARK: - Character classes (match the JavaScript \p{…} and \s classes)

        static func isLetterOrDigit(_ s: Unicode.Scalar) -> Bool {
            switch s.properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter,
                 .decimalNumber, .letterNumber, .otherNumber:
                return true
            default:
                return false
            }
        }

        static func isNumber(_ s: Unicode.Scalar) -> Bool {
            switch s.properties.generalCategory {
            case .decimalNumber, .letterNumber, .otherNumber: return true
            default: return false
            }
        }

        static func isUpper(_ s: Unicode.Scalar) -> Bool { s.properties.generalCategory == .uppercaseLetter }

        static func isLowerOrDigit(_ s: Unicode.Scalar) -> Bool {
            s.properties.generalCategory == .lowercaseLetter || isNumber(s)
        }

        /// JavaScript's \s: Unicode White_Space without U+0085, plus U+FEFF.
        static func isSpace(_ s: Unicode.Scalar) -> Bool {
            if s.value == 0xFEFF { return true }
            if s.value == 0x85 { return false }
            return s.properties.isWhitespace
        }

        static func scalars(_ s: String) -> [Unicode.Scalar] { Array(s.unicodeScalars) }

        static func string(_ s: [Unicode.Scalar]) -> String {
            var v = String.UnicodeScalarView()
            v.append(contentsOf: s)
            return String(v)
        }

        static func string(_ s: ArraySlice<Unicode.Scalar>) -> String {
            var v = String.UnicodeScalarView()
            v.append(contentsOf: s)
            return String(v)
        }

        /// JavaScript String.prototype.trim().
        static func trim(_ s: String) -> String {
            let c = scalars(s)
            var a = 0, b = c.count
            while a < b && isSpace(c[a]) { a += 1 }
            while b > a && isSpace(c[b - 1]) { b -= 1 }
            return string(c[a..<b])
        }

        static func letterCount(_ s: String) -> Int {
            s.unicodeScalars.reduce(0) { $0 + (isLetterOrDigit($1) ? 1 : 0) }
        }

        /// Index (in Unicode scalars) of the focus letter: 40% into the word, near
        /// the optimal viewing position, where word recognition is fastest
        /// (O'Regan & Jacobs 1992). A group of 2 or 3 words is focused the same
        /// way, usually in the middle word. `focus` moves the letter by whole
        /// steps: one letter on ordinary words, two on a long group.
        static func pivotOf(_ text: String, focus: Int = 0) -> Int {
            let c = scalars(text)
            var start = 0
            while start < c.count && !isLetterOrDigit(c[start]) { start += 1 }
            if start == c.count { return Int((Double(c.count - 1) / 2).rounded(.down)) }
            var end = c.count
            while end > start && !isLetterOrDigit(c[end - 1]) { end -= 1 }
            let len = end - start
            let shift = max(-3, min(3, focus))
            var idx = start + Int((Double(len) * 0.4).rounded(.down))
            idx += shift * max(1, Int((Double(len) * 0.1).rounded(.toNearestOrAwayFromZero)))
            idx = max(start, min(idx, end - 1))
            // Land on a letter: c[start] and c[end - 1] are letters, so both loops stop.
            if shift > 0 {
                while !isLetterOrDigit(c[idx]) { idx += 1 }
            } else {
                while !isLetterOrDigit(c[idx]) { idx -= 1 }
            }
            return idx
        }

        // MARK: - Clean-up and blocks

        static func isJunk(_ s: Unicode.Scalar) -> Bool {
            let cp = s.value
            return cp == 0x23FA || cp == 0x23BF || cp == 0x23F5 || cp == 0x273B || cp == 0x276F ||
                (cp >= 0x2500 && cp <= 0x259F) || cp == 0x25CF || cp == 0xFE0F
        }

        static func normalise(_ text: String) -> String {
            var t = text.precomposedStringWithCanonicalMapping
            t = t.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
            t = t.replacingOccurrences(of: "\t", with: "    ")
            var out = String.UnicodeScalarView()
            for s in t.unicodeScalars { out.append(isJunk(s) ? " " : s) }
            return String(out)
        }

        enum BlockKind { case paragraph, item, heading, code, table }

        struct Block {
            var kind: BlockKind
            var text: String = ""
            var marker: String = ""
            var lang: String = ""
            var lines: [String] = []
        }

        /// Returns (fence mark, language) when the line opens a fenced code block.
        static func fence(_ line: String) -> (String, String)? {
            let c = scalars(line)
            var i = 0
            while i < c.count && isSpace(c[i]) { i += 1 }
            if i > 3 || i >= c.count { return nil }
            let ch = c[i]
            guard ch == "`" || ch == "~" else { return nil }
            var j = i
            while j < c.count && c[j] == ch { j += 1 }
            guard j - i >= 3 else { return nil }
            let mark = string(c[i..<j])
            var k = j
            while k < c.count && isSpace(c[k]) { k += 1 }
            var l = k
            while l < c.count && c[l] != "`" && !isSpace(c[l]) { l += 1 }
            return (mark, string(c[k..<l]))
        }

        static func heading(_ trimmed: String) -> (Int, String)? {
            let c = scalars(trimmed)
            var n = 0
            while n < c.count && c[n] == "#" { n += 1 }
            guard n >= 1 && n <= 6, n < c.count, isSpace(c[n]) else { return nil }
            var i = n
            while i < c.count && isSpace(c[i]) { i += 1 }
            var e = c.count
            while e > i && isSpace(c[e - 1]) { e -= 1 }
            while e > i && c[e - 1] == "#" { e -= 1 }
            while e > i && isSpace(c[e - 1]) { e -= 1 }
            return (n, string(c[i..<e]))
        }

        static func isRule(_ trimmed: String) -> Bool {
            let c = scalars(trimmed)
            guard let first = c.first, first == "-" || first == "*" || first == "_" else { return false }
            var count = 0
            for s in c {
                if s == first { count += 1 } else if !isSpace(s) { return false }
            }
            return count >= 3 && c.last == first
        }

        static func item(_ trimmed: String) -> (String, String)? {
            let c = scalars(trimmed)
            guard !c.isEmpty else { return nil }
            var i: Int
            var marker: String
            if c[0] == "-" || c[0] == "*" || c[0] == "+" || c[0] == "\u{2022}" {
                i = 1
                marker = "\u{2022}"
            } else {
                var d = 0
                while d < c.count && c[d].value >= 0x30 && c[d].value <= 0x39 { d += 1 }
                guard d >= 1 && d <= 3, d < c.count, c[d] == "." || c[d] == ")" else { return nil }
                marker = string(c[0..<d]) + "."
                i = d + 1
            }
            guard i < c.count, isSpace(c[i]) else { return nil }
            while i < c.count && isSpace(c[i]) { i += 1 }
            return (marker, string(c[i...]))
        }

        static func trimBlankEdges(_ lines: [String]) -> [String] {
            var a = 0, b = lines.count
            while a < b && trim(lines[a]).isEmpty { a += 1 }
            while b > a && trim(lines[b - 1]).isEmpty { b -= 1 }
            return Array(lines[a..<b])
        }

        static func parseBlocks(_ text: String) -> [Block] {
            let lines = normalise(text).components(separatedBy: "\n")
            var blocks: [Block] = []
            var current: Block?
            func flush() { if let c = current { blocks.append(c); current = nil } }
            var i = 0
            while i < lines.count {
                defer { i += 1 }
                let line = lines[i]
                if let opened = fence(line) {
                    let (mark, lang) = opened
                    flush()
                    var body: [String] = []
                    i += 1
                    while i < lines.count && !trim(lines[i]).hasPrefix(mark) { body.append(lines[i]); i += 1 }
                    blocks.append(Block(kind: .code, lang: lang, lines: trimBlankEdges(body)))
                    continue
                }
                var trimmed = trim(line)
                while trimmed.hasPrefix(">") { trimmed = trim(string(Array(trimmed.unicodeScalars.dropFirst()))) }
                if trimmed.isEmpty { flush(); continue }
                if let h = heading(trimmed) {
                    flush()
                    if !h.1.isEmpty { blocks.append(Block(kind: .heading, text: h.1)) }
                    continue
                }
                if isRule(trimmed) { flush(); continue }
                if trimmed.hasPrefix("|") {
                    flush()
                    var rows: [String] = []
                    while i < lines.count && trim(lines[i]).hasPrefix("|") { rows.append(trim(lines[i])); i += 1 }
                    i -= 1
                    blocks.append(Block(kind: .table, lines: rows))
                    continue
                }
                if let it = item(trimmed) {
                    flush()
                    current = Block(kind: .item, text: it.1, marker: it.0)
                    continue
                }
                if current != nil { current!.text += " " + trimmed } else { current = Block(kind: .paragraph, text: trimmed) }
            }
            flush()
            return blocks
        }

        // MARK: - Inline markdown

        static func regex(_ pattern: String) -> NSRegularExpression {
            // The patterns are constants; a failure here is a programming error.
            return try! NSRegularExpression(pattern: pattern)
        }

        static let reImage = regex(#"!\[([^\]]*)\]\([^)]*\)"#)
        static let reLink = regex(#"\[([^\]]+)\]\([^)\s]*(?:\s+"[^"]*")?\)"#)
        static let reAutolink = regex(#"<(https?://[^>\s]+)>"#)
        static let reTag = regex(#"</?[A-Za-z][^>]*>"#)
        static let rePathExt = regex(#"\.[A-Za-z0-9]{1,5}(:[0-9]+)*$"#)

        static func replace(_ re: NSRegularExpression, _ s: String, _ template: String) -> String {
            re.stringByReplacingMatches(in: s, options: [], range: NSRange(s.startIndex..., in: s), withTemplate: template)
        }

        struct RawWord { var text: String; var code: Bool }

        static func inlineWords(_ text: String) -> [RawWord] {
            var s = text
            s = replace(reImage, s, "$1")
            s = replace(reLink, s, "$1")
            s = replace(reAutolink, s, "$1")
            s = replace(reTag, s, " ")
            let c = scalars(s)
            var words: [RawWord] = []
            var buf = String.UnicodeScalarView()
            var code = false
            func push() {
                if !buf.isEmpty { words.append(RawWord(text: String(buf), code: code)) }
                buf = String.UnicodeScalarView()
                code = false
            }
            var i = 0
            while i < c.count {
                let ch = c[i]
                if ch == "`" {
                    var run = 1
                    while i + run < c.count && c[i + run] == "`" { run += 1 }
                    let closeAt = findRun(c, from: i + run, run: run)
                    if closeAt >= 0 {
                        var j = i + run
                        while j < closeAt {
                            if isSpace(c[j]) { push() } else { buf.append(c[j]); code = true }
                            j += 1
                        }
                        i = closeAt + run
                        continue
                    }
                    i += run
                    continue
                }
                if isSpace(ch) { push(); i += 1; continue }
                if ch == "*" || ch == "~" { i += 1; continue }
                buf.append(ch)
                i += 1
            }
            push()
            var out: [RawWord] = []
            for w in words {
                let t = w.code ? w.text : stripUnderscores(w.text)
                if !t.isEmpty && !trim(t).isEmpty { out.append(RawWord(text: t, code: w.code)) }
            }
            return out
        }

        static func findRun(_ c: [Unicode.Scalar], from: Int, run: Int) -> Int {
            var i = from
            while i < c.count {
                if c[i] != "`" { i += 1; continue }
                var n = 1
                while i + n < c.count && c[i + n] == "`" { n += 1 }
                if n == run { return i }
                i += n
            }
            return -1
        }

        static func peel(_ word: String) -> (lead: String, core: String, trail: String) {
            let c = scalars(word)
            var a = 0, b = c.count
            while a < b && open.contains(c[a]) { a += 1 }
            while b > a && trailing.contains(c[b - 1]) { b -= 1 }
            return (string(c[0..<a]), string(c[a..<b]), string(c[b...]))
        }

        static func stripUnderscores(_ word: String) -> String {
            let p = peel(word)
            var k = Array(p.core.unicodeScalars)
            while k.first == "_" { k.removeFirst() }
            while k.last == "_" { k.removeLast() }
            return k.isEmpty ? trim(p.lead + p.trail) : p.lead + string(k) + p.trail
        }

        // MARK: - Classification

        struct Classified { var display: String; var core: String; var kind: TokenKind }

        static func classify(_ word: String, fromCode: Bool) -> Classified {
            let p = peel(word)
            let core = p.core
            let lower = core.lowercased()
            if lower.hasPrefix("http://") || lower.hasPrefix("https://") || lower.hasPrefix("www.") {
                var host = core
                if let r = host.range(of: "://") , host[..<r.lowerBound].unicodeScalars.allSatisfy({ ($0.value >= 0x41 && $0.value <= 0x5A) || ($0.value >= 0x61 && $0.value <= 0x7A) }) && r.lowerBound != host.startIndex {
                    host = String(host[r.upperBound...])
                }
                if host.lowercased().hasPrefix("www.") { host = String(host.dropFirst(4)) }
                if let cut = host.firstIndex(where: { $0 == "/" || $0 == "?" || $0 == "#" }) { host = String(host[..<cut]) }
                return Classified(display: p.lead + host + p.trail, core: host, kind: .url)
            }
            let slashes = core.unicodeScalars.filter { $0 == "/" }.count
            let startsPathLike = core.hasPrefix("~") || core.hasPrefix(".") || core.hasPrefix("/")
            let hasExt = rePathExt.firstMatch(in: core, options: [], range: NSRange(core.startIndex..., in: core)) != nil
            let isPath = slashes > 0 && core.utf16.count >= 3 && (startsPathLike || slashes >= 2 || hasExt)
            if fromCode || isPath { return Classified(display: word, core: core, kind: .code) }
            if core.unicodeScalars.contains(where: isNumber) { return Classified(display: word, core: core, kind: .number) }
            return Classified(display: word, core: core, kind: .plain)
        }

        enum Punct { case none, comma, sentence }

        static func punctuationOf(_ word: String) -> Punct {
            let c = scalars(word)
            var b = c.count
            while b > 0 && close.contains(c[b - 1]) { b -= 1 }
            if b == 0 { return .none }
            let last = c[b - 1]
            if sentenceEnd.contains(last) {
                return abbreviations.contains(word.lowercased()) ? .none : .sentence
            }
            if commaLike.contains(last) { return .comma }
            if c.count == 1 && (last == "-" || last == "\u{2014}" || last == "\u{2013}") { return .comma }
            return .none
        }

        // MARK: - Long tokens

        static func splitLong(_ display: String, core: String, maxLength: Int) -> [String] {
            let cc = scalars(core)
            if cc.count <= maxLength { return [display] }
            var lead = "", trail = ""
            if let r = display.range(of: core) {
                lead = String(display[..<r.lowerBound])
                trail = String(display[r.upperBound...])
            }
            var parts: [[Unicode.Scalar]] = []
            var buf: [Unicode.Scalar] = []
            for i in 0..<cc.count {
                let ch = cc[i]
                if i > 0 && !buf.isEmpty && isUpper(ch) && isLowerOrDigit(cc[i - 1]) { parts.append(buf); buf = [] }
                buf.append(ch)
                if splitAfter.contains(ch) && i < cc.count - 1 { parts.append(buf); buf = [] }
            }
            if !buf.isEmpty { parts.append(buf) }
            var merged: [[Unicode.Scalar]] = []
            var cur = parts[0]
            for part in parts.dropFirst() {
                if cur.count + part.count <= maxLength { cur += part } else { merged.append(cur); cur = part }
            }
            merged.append(cur)
            var pieces: [String] = []
            for m in merged {
                if m.count <= maxLength { pieces.append(string(m)); continue }
                let n = Int((Double(m.count) / Double(cutSize)).rounded(.up))
                let size = Int((Double(m.count) / Double(n)).rounded(.up))
                for k in 0..<n {
                    let a = min(k * size, m.count), b = min((k + 1) * size, m.count)
                    if a >= b { continue }
                    let piece = string(m[a..<b])
                    pieces.append(k < n - 1 && (k + 1) * size < m.count ? piece + "-" : piece)
                }
            }
            pieces[0] = lead + pieces[0]
            pieces[pieces.count - 1] = pieces[pieces.count - 1] + trail
            return pieces
        }

        // MARK: - Tokenising

        enum End { case none, item, paragraph }

        struct BlockWord {
            var display: String
            var core: String
            var kind: TokenKind
            var punct: Punct
            var heading = false
            var badge: String?
            var end: End = .none
        }

        static func isSeparatorRow(_ row: String) -> Bool {
            let c = scalars(row)
            return !c.isEmpty && c.allSatisfy { isSpace($0) || $0 == ":" || $0 == "|" || $0 == "-" }
        }

        static func blockWords(_ block: Block) -> [BlockWord] {
            var words: [BlockWord] = []
            func addText(_ text: String, heading: Bool = false) {
                for w in inlineWords(text) {
                    let c = classify(w.text, fromCode: w.code)
                    words.append(BlockWord(display: c.display, core: c.core, kind: c.kind, punct: punctuationOf(c.display), heading: heading))
                }
            }
            switch block.kind {
            case .heading:
                addText(block.text, heading: true)
            case .paragraph, .item:
                addText(block.text)
            case .code:
                for line in block.lines {
                    let start = words.count
                    for part in trim(line).components(separatedBy: CharacterSet.whitespaces) where !part.isEmpty {
                        let core = peel(part).core
                        words.append(BlockWord(display: part, core: core.isEmpty ? part : core, kind: .code, punct: .none))
                    }
                    if words.count > start { words[words.count - 1].punct = .comma }
                }
            case .table:
                for row in block.lines {
                    if isSeparatorRow(row) { continue }
                    var r = row
                    if r.hasPrefix("|") { r.removeFirst() }
                    if r.hasSuffix("|") { r.removeLast() }
                    for cell in r.components(separatedBy: "|") {
                        let start = words.count
                        addText(trim(cell))
                        if words.count > start && words[words.count - 1].punct == .none { words[words.count - 1].punct = .comma }
                    }
                    if !words.isEmpty { words[words.count - 1].punct = .sentence }
                }
            }
            if block.kind == .item && !words.isEmpty { words[0].badge = block.marker }
            if !words.isEmpty { words[words.count - 1].end = block.kind == .item ? .item : .paragraph }
            return words
        }

        static func punctFactor(_ w: BlockWord, _ o: EngineOptions) -> Double {
            var f = 1.0
            if w.punct == .comma { f = max(f, o.commaPause) }
            if w.punct == .sentence { f = max(f, o.sentencePause) }
            if w.end == .item { f = max(f, o.sentencePause) }
            if w.end == .paragraph { f = max(f, o.paragraphPause) }
            return f
        }

        static func kindFactor(_ k: TokenKind, _ o: EngineOptions) -> Double {
            switch k {
            case .code, .url: return o.codeFactor
            case .number: return o.numberFactor
            default: return 1
            }
        }

        static func longFactor(_ letters: Int, _ o: EngineOptions) -> Double {
            let extra = max(0, letters - longFree)
            return min(longCap, 1 + o.longWords * longStep * Double(extra))
        }

        struct Piece {
            var text: String
            var w: Int
            var sentence: Int
            var para: Int
            var raw: Double
            var kind: TokenKind
            var badge: String?
            var stop = false
            var split = false
            var card: Card?
            var ms = 0
        }

        static func resolve(_ options: EngineOptions) -> EngineOptions {
            var o = options
            o.wpm = max(50, min(2000, o.wpm.isFinite && o.wpm > 0 ? o.wpm : 350))
            o.chunk = max(1, min(3, o.chunk))
            o.focus = max(-3, min(3, o.focus))
            return o
        }

        static func tokenize(_ text: String, _ options: EngineOptions = EngineOptions()) -> Tokenized {
            let o = resolve(options)
            let base = 60000 / o.wpm
            var words: [Word] = []
            var pieces: [Piece] = []
            var sentence = 0
            var para = 0
            for block in parseBlocks(text) {
                if (block.kind == .code || block.kind == .table) && o.codeBlocks != .read {
                    if o.codeBlocks == .skip { continue }
                    let label: String
                    if block.kind == .code {
                        let n = block.lines.count
                        label = "code" + (block.lang.isEmpty ? "" : " \u{00B7} " + block.lang) + " \u{00B7} \(n)" + (n == 1 ? " line" : " lines")
                    } else {
                        label = "table \u{00B7} \(block.lines.filter { !isSeparatorRow($0) }.count) rows"
                    }
                    let card = Card(type: block.kind == .code ? "code" : "table", lang: block.lang, lines: block.lines)
                    pieces.append(Piece(text: label, w: words.count, sentence: sentence, para: para, raw: 0, kind: .card, card: card))
                    sentence += 1
                    para += 1
                    continue
                }
                let bw = blockWords(block)
                if bw.isEmpty { continue }
                for w in bw {
                    let wi = words.count
                    words.append(Word(text: w.display, sentence: sentence, para: para))
                    let split = splitLong(w.display, core: w.core, maxLength: o.maxLength)
                    for (p, piece) in split.enumerated() {
                        let last = p == split.count - 1
                        let letters = letterCount(piece)
                        var f = longFactor(letters, o) * kindFactor(w.kind, o)
                        let pause = last ? punctFactor(w, o) : 1
                        f *= w.heading ? max(o.headingFactor, pause) : pause
                        pieces.append(Piece(
                            text: piece, w: wi, sentence: sentence, para: para, raw: base * f,
                            kind: w.heading ? .heading : w.kind, badge: p == 0 ? w.badge : nil,
                            stop: last && (w.punct != .none || w.end != .none), split: split.count > 1))
                    }
                    if w.punct == .sentence || w.end != .none { sentence += 1 }
                }
                para += 1
            }
            var sum = 0.0
            for p in pieces where p.card == nil { sum += p.raw }
            let scale = (o.holdAverage && sum > 0) ? min(1, (Double(words.count) * base) / sum) : 1
            for k in pieces.indices {
                if pieces[k].card != nil { pieces[k].ms = 0; continue }
                pieces[k].ms = Int(max(pieces[k].raw * scale, minFactor * base).rounded(.toNearestOrAwayFromZero))
            }
            let tokens = chunkPieces(pieces, o)
            let total = tokens.reduce(0) { $0 + $1.ms }
            return Tokenized(words: words, tokens: tokens, totalMs: total, options: o)
        }

        static func chunkPieces(_ pieces: [Piece], _ o: EngineOptions) -> [Token] {
            var tokens: [Token] = []
            var i = 0
            while i < pieces.count {
                let p = pieces[i]
                var tok = Token(text: p.text, pivot: p.card != nil ? -1 : pivotOf(p.text, focus: o.focus), ms: p.ms,
                                w0: p.w, w1: p.card != nil ? p.w : p.w + 1, sentence: p.sentence, para: p.para,
                                kind: p.kind, badge: p.badge, card: p.card)
                if o.chunk > 1 && p.card == nil && p.kind == .plain && !p.split && !p.stop {
                    var count = 1
                    var text = p.text
                    var ms = p.ms
                    var j = i + 1
                    while count < o.chunk && j < pieces.count {
                        let q = pieces[j]
                        if q.card != nil || q.kind != .plain || q.split || q.badge != nil || q.para != p.para { break }
                        let joined = text + " " + q.text
                        if joined.unicodeScalars.count > chunkChars { break }
                        text = joined
                        ms += q.ms
                        count += 1
                        j += 1
                        if q.stop { break }
                    }
                    if count > 1 {
                        tok.text = text
                        tok.pivot = pivotOf(text, focus: o.focus)
                        tok.ms = ms
                        tok.w1 = pieces[j - 1].w + 1
                        i = j - 1
                    }
                }
                tokens.append(tok)
                i += 1
            }
            return tokens
        }
    }
}

extension SpeedRead.Engine {
    static func rampFactor(_ shownSinceStart: Int) -> Double {
        shownSinceStart < ramp.count ? ramp[shownSinceStart] : 1
    }

    static func sentenceStart(_ tokens: [SpeedRead.Token], _ index: Int) -> Int {
        if tokens.isEmpty { return 0 }
        var i = max(0, min(index, tokens.count - 1))
        let s = tokens[i].sentence
        while i > 0 && tokens[i - 1].sentence == s { i -= 1 }
        return i
    }

    /// Back to the start of this sentence, or to the previous one when already near its start.
    static func previousSentence(_ tokens: [SpeedRead.Token], _ i: Int) -> Int {
        let start = sentenceStart(tokens, i)
        if i - start > 1 || start == 0 { return start }
        return sentenceStart(tokens, start - 1)
    }

    static func nextSentence(_ tokens: [SpeedRead.Token], _ i: Int) -> Int {
        if tokens.isEmpty { return 0 }
        let s = tokens[min(i, tokens.count - 1)].sentence
        var j = i
        while j < tokens.count && tokens[j].sentence == s { j += 1 }
        return min(j, tokens.count - 1)
    }

    static func remainingMs(_ tokens: [SpeedRead.Token], _ i: Int) -> Int {
        var ms = 0
        var j = max(0, i)
        while j < tokens.count { ms += tokens[j].ms; j += 1 }
        return ms
    }

    static func tokenForWord(_ tokens: [SpeedRead.Token], _ wordIndex: Int) -> Int {
        for (i, t) in tokens.enumerated() where t.w0 <= wordIndex && wordIndex < max(t.w1, t.w0 + 1) {
            return i
        }
        return tokens.isEmpty ? 0 : tokens.count - 1
    }

    /// The sentence around token `i` for the context line, with the range of the shown word.
    static func sentenceWords(_ result: SpeedRead.Tokenized, _ i: Int) -> (words: [String], first: Int, from: Int, to: Int) {
        guard i >= 0 && i < result.tokens.count else { return ([], 0, 0, 0) }
        let t = result.tokens[i]
        var words: [String] = []
        var first = -1
        for (idx, w) in result.words.enumerated() where w.sentence == t.sentence {
            if first < 0 { first = idx }
            words.append(w.text)
        }
        return (words, first, t.w0 - first, max(t.w1, t.w0 + 1) - first)
    }
}
