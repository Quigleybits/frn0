//! Complete UTF-8 codec and SSE2-accelerated terminal output sanitizer.
//!
//! Neutralizes C0 controls, DEL, C1 controls (U+0080..=U+009F), bidi overrides/
//! isolates/marks, zero-width & invisible formatters (U+200B..=U+200D,
//! U+2060..=U+2064, U+FEFF), Unicode tag characters (U+E0000..=U+E007F), and
//! caps consecutive combining marks at `MAX_COMBINING_MARKS` (2 per base cell).

use crate::simd::find_unsafe_byte_sse2;
use crate::width_table::{fast_width, other_char_display_width};

pub const MAX_COMBINING_MARKS: u8 = 2;
pub const LINE_STYLE_TEXT: u8 = 0;
pub const LINE_STYLE_SEL: u8 = 1;
pub const LINE_STYLE_CURSOR: u8 = 2;

#[inline]
pub fn utf8_lead_len(b0: u8) -> usize {
    if b0 < 0x80 {
        1
    } else if (b0 & 0xE0) == 0xC0 {
        2
    } else if (b0 & 0xF0) == 0xE0 {
        3
    } else if (b0 & 0xF8) == 0xF0 {
        4
    } else {
        1
    }
}

#[inline(never)]
pub fn encode_utf8_buf(ch: char, out: &mut [u8; 4]) -> usize {
    ch.encode_utf8(out).len()
}

pub fn decode_utf8(bytes: &[u8]) -> Option<(char, usize)> {
    let b0 = *bytes.first()?;
    if b0 < 0x80 {
        return Some((b0 as char, 1));
    }
    let tail = |i: usize| {
        let x = *bytes.get(i)?;
        ((x & 0xC0) == 0x80).then_some(u32::from(x & 0x3F))
    };
    let mut cp = (u32::from(b0 & 0x1F) << 6) | tail(1)?;
    let mut len = 2;
    if b0 >= 0xE0 {
        // E0 80..=9F is overlong. F0..=FF carry an extra bit here and always pass.
        if cp < 0x20 {
            return None;
        }
        cp = (cp << 6) | tail(2)?;
        len = 3;
        if b0 >= 0xF0 {
            core::hint::cold_path();
            // Keep four lead bits so that F5..=FF decode above U+10FFFF.
            cp = ((cp & 0xFFFF) << 6) | tail(3)?;
            if cp < 0x10000 {
                return None;
            }
            len = 4;
        }
    } else if b0 < 0xC2 {
        return None;
    }
    // Rejects surrogates and values above U+10FFFF.
    Some((char::from_u32(cp)?, len))
}

/// Validates that `bytes` is valid UTF-8 and contains no NUL bytes.
pub fn is_valid_utf8_no_nul(mut bytes: &[u8]) -> bool {
    while !bytes.is_empty() {
        let b = bytes[0];
        if b == 0 {
            return false;
        }
        let len = if b < 0x80 && !matches!(bytes, [_, 1..=0x7F, ..]) {
            1
        } else if b < 0x80 {
            // Unlike display text, all ASCII controls except NUL are legal here.
            crate::simd::ascii_prefix(bytes, 1, 0x7f)
        } else if let Some((_, len)) = decode_utf8(bytes) {
            len
        } else {
            return false;
        };
        let Some(rest) = bytes.get(len..) else {
            return false;
        };
        bytes = rest;
    }
    true
}

/// Trims a trailing incomplete UTF-8 sequence when a bounded read truncated a file.
pub fn trim_utf8_tail(buf: &[u8], truncated: bool) -> usize {
    if !truncated || buf.is_empty() {
        return buf.len();
    }
    let mut end = buf.len();
    let min_end = end.saturating_sub(3);
    while end > min_end && (buf[end - 1] & 0xC0) == 0x80 {
        end -= 1;
    }
    if end > 0 && buf[end - 1] >= 0xC0 {
        let need = utf8_lead_len(buf[end - 1]);
        if buf.len() - (end - 1) < need {
            return end - 1;
        }
    }
    buf.len()
}

/// The ranges of `is_forbidden_unicode` (inclusive, ascending, not touching).
const FORBIDDEN_RANGES: [(u32, u32); 18] = [
    (0x0000, 0x001F),
    (0x007F, 0x009F),
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x061C, 0x061C),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180E, 0x180E),
    (0x200B, 0x200F),
    (0x2028, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF9, 0xFFFB),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE007F),
];

/// Encodes ranges in the packed `width_table` format: ULEB128 `(gap << 3) | min(len - 1, 7)`,
/// followed by ULEB128 `len - 1 - 7` when the low 3-bit tag is 7. Runs at compile time only.
const fn delta_encode(ranges: &[(u32, u32)]) -> ([u8; 64], usize) {
    let mut out = [0u8; 64];
    let mut n = 0usize;
    let mut prev = 0u32;
    let mut r = 0usize;
    while r < ranges.len() {
        let (start, end) = ranges[r];
        assert!(start >= prev && end >= start);
        let gap = start - prev;
        let len_m1 = end - start;
        let tag = if len_m1 < 7 { len_m1 } else { 7 };
        let count = if tag == 7 { 2 } else { 1 };
        let mut k = 0;
        while k < count {
            let mut v = if k == 0 { (gap << 3) | tag } else { len_m1 - 7 };
            loop {
                let b = (v & 0x7F) as u8;
                v >>= 7;
                out[n] = if v != 0 { b | 0x80 } else { b };
                n += 1;
                if v == 0 {
                    break;
                }
            }
            k += 1;
        }
        prev = end + 1;
        r += 1;
    }
    (out, n)
}

const FORBIDDEN_LEN: usize = delta_encode(&FORBIDDEN_RANGES).1;
const FORBIDDEN_DELTA: [u8; FORBIDDEN_LEN] = {
    let (buf, _) = delta_encode(&FORBIDDEN_RANGES);
    let mut out = [0u8; FORBIDDEN_LEN];
    let mut i = 0;
    while i < FORBIDDEN_LEN {
        out[i] = buf[i];
        i += 1;
    }
    out
};

/// Returns true for terminal-hostile or invisible/spoofing code points:
/// - C0 controls (`U+0000..=U+001F`), DEL (`U+007F`), C1 controls (`U+0080..=U+009F`)
/// - Soft hyphen (`U+00AD`), combining grapheme joiner (`U+034F`), invisible fillers
///   (`U+115F..=U+1160`, `U+17B4..=U+17B5`, `U+180E`, `U+3164`, `U+FFA0`)
/// - Bidi overrides, isolates, and marks (`U+061C`, `U+200E..=U+200F`,
///   `U+202A..=U+202E`, `U+2066..=U+2069`)
/// - Zero-width & invisible formatters (`U+200B..=U+200D`, `U+2060..=U+206F`,
///   `U+FEFF`, `U+FFF9..=U+FFFB`, `U+1BCA0..=U+1BCA3`, `U+1D173..=U+1D17A`)
/// - Unicode tag characters (`U+E0000..=U+E007F`)
pub fn is_forbidden_unicode(ch: char) -> bool {
    crate::width_table::contains_delta(ch as u32, &FORBIDDEN_DELTA)
}

/// Decodes one sanitized display unit at the start of `s`, returning
/// `(sanitized_bytes, bytes_consumed, display_width)`.
/// Control bytes, DEL, forbidden Unicode, and invalid UTF-8 map to `("?", blen, 1)`.
pub fn decode_display_unit(s: &[u8]) -> (&[u8], usize, usize) {
    display_unit(s, 0, 0)
}

fn display_unit(s: &[u8], tab_width: usize, ascii_limit: usize) -> (&[u8], usize, usize) {
    let b = s[0];
    if (0x20..=0x7E).contains(&b) {
        if ascii_limit > 0 {
            let n = find_unsafe_byte_sse2(&s[..s.len().min(ascii_limit)]);
            return (&s[..n], n, n);
        }
        return (&s[..1], 1, 1);
    } else if b == b'\t' && tab_width != 0 {
        return (SPACES, 1, tab_width);
    } else if b < 0x80 {
        return (b"?", 1, 1);
    }
    match decode_utf8(s) {
        Some((ch, n)) => {
            let width = match fast_width(ch as u32) {
                Some(w) => w,
                None if is_forbidden_unicode(ch) => return (b"?", n, 1),
                None => other_char_display_width(ch as u32),
            };
            (&s[..n], n, width)
        }
        None => (b"?", 1, 1),
    }
}

/// Sanitizes arbitrary untrusted bytes into displayable UTF-8 bounded by
/// `max_cols` terminal cells, invoking `emit` for each sanitized chunk.
/// Returns the exact number of display columns emitted (`<= max_cols`).
pub fn sanitize_line<F>(bytes: &[u8], max_cols: usize, mut emit: F) -> usize
where
    F: FnMut(&[u8]),
{
    visit_line_window_dyn(bytes, 0, max_cols, usize::MAX, 0, 0, &mut |chunk, _| {
        emit(chunk)
    })
}

/// Computes the exact sanitized display column width of a single line slice
/// (matching `sanitize_line` column accounting for cursor alignment).
pub fn sanitized_display_cols(bytes: &[u8]) -> usize {
    line_prefix(bytes, usize::MAX).1
}

/// Maps a 0-based display column `target_col` on a single line slice (without `\r`/`\n`)
/// to a UTF-8 char-boundary byte offset in `0..=line.len()`, respecting 4-space tab stops
/// and exact Unicode display widths.
pub fn byte_offset_for_display_col(line: &[u8], target_col: usize) -> usize {
    line_prefix(line, target_col).0
}

const SPACES: &[u8; 4] = b"    ";

/// Decode one unit or group at most `ascii_limit` printable ASCII cells.
/// A zero limit disables grouping, so a cursor gets its own unit and
/// column lookup can still consume trailing combining marks.
fn line_unit(rest: &[u8], col: usize, ascii_limit: usize) -> (&[u8], usize, usize) {
    display_unit(rest, 4 - (col & 3), ascii_limit)
}

/// Byte length and width of the longest prefix fitting in `target_col` cells.
/// Consume zero-width marks even at the boundary. A straddling tab or wide
/// glyph stays in the remainder so the renderer can clip it.
#[inline(never)]
fn line_prefix(line: &[u8], target_col: usize) -> (usize, usize) {
    let mut col = 0;
    let mut rest = line;
    while !rest.is_empty() {
        let remaining = target_col - col;
        let (_, blen, w) = line_unit(rest, col, remaining);
        if w > remaining {
            break;
        }
        col += w;
        rest = &rest[blen..];
    }
    (line.len() - rest.len(), col)
}

/// Sanitizes a text selection into `out` (capped at `MAX_OSC52_BYTES`):
/// preserves `\n`, `\t`, and valid non-forbidden UTF-8; strips `\r`; replaces
/// C0/DEL/forbidden Unicode/invalid UTF-8 with `?` (matching screen display).
/// Returns `None` if the sanitized text exceeds `out.len()` or `MAX_OSC52_BYTES`.
#[inline(never)]
pub fn sanitize_selection(mut src: &[u8], out: &mut [u8]) -> Option<usize> {
    let mut c = crate::BufCursor::new(out, crate::path::MAX_OSC52_BYTES);
    while let Some(&b) = src.first() {
        let (chunk, blen): (&[u8], usize) = if b == b'\r' {
            (b"", 1)
        } else if b == b'\n' || b == b'\t' {
            (&src[..1], 1)
        } else {
            let (s, l, _) = decode_display_unit(src);
            (s, l)
        };
        c.push(chunk);
        src = src.get(blen..).unwrap_or(b"");
    }
    c.finish()
}

/// Single-pass sanitized line renderer supporting horizontal `scroll_x`,
/// 4-space tab stops computed from column 0, and an optional cursor at byte
/// offset `cursor_rel` (`usize::MAX` means no cursor; `line.len()` draws EOL cursor).
/// Invokes `emit(bytes, is_cursor)` and returns exact columns emitted (`<= max_cols`).
pub fn visit_line_window<F>(
    line: &[u8],
    scroll_x: usize,
    max_cols: usize,
    cursor_rel: usize,
    mut emit: F,
) -> usize
where
    F: FnMut(&[u8], bool),
{
    visit_line_window_dyn(
        line,
        scroll_x,
        max_cols,
        cursor_rel,
        0,
        0,
        &mut |chunk, st| emit(chunk, st == LINE_STYLE_CURSOR),
    )
}

/// Single-pass sanitized line renderer with optional byte selection range `[sel_a, sel_b)`.
/// Invokes `emit(bytes, style)` with `LINE_STYLE_TEXT` (0), `LINE_STYLE_SEL` (1), or `LINE_STYLE_CURSOR` (2).
pub fn visit_line_window_sel<F>(
    line: &[u8],
    scroll_x: usize,
    max_cols: usize,
    cursor_rel: usize,
    sel_a: usize,
    sel_b: usize,
    mut emit: F,
) -> usize
where
    F: FnMut(&[u8], u8),
{
    visit_line_window_dyn(
        line, scroll_x, max_cols, cursor_rel, sel_a, sel_b, &mut emit,
    )
}

#[inline(never)]
pub fn resolve_cursor_base(line: &[u8], cursor_rel: usize) -> usize {
    let mut base = cursor_rel;
    while let Some(s) = line.get(base..) {
        let Some(&b0) = s.first() else {
            break;
        };
        if b0 < 0x80 || ((b0 & 0xC0) != 0x80 && decode_display_unit(s).2 > 0) {
            return base;
        }
        if base == 0 {
            break;
        }
        base -= 1;
    }
    cursor_rel
}

#[inline(never)]
fn visit_line_window_dyn(
    line: &[u8],
    scroll_x: usize,
    max_cols: usize,
    cursor_rel: usize,
    sel_a: usize,
    sel_b: usize,
    emit: &mut dyn FnMut(&[u8], u8),
) -> usize {
    if max_cols == 0 {
        return 0;
    }
    let (sel_a, sel_b) = if sel_a < sel_b {
        (sel_a, sel_b)
    } else {
        (0, 0)
    };
    let cur_rel = resolve_cursor_base(line, cursor_rel);
    // Hidden bases cannot receive visible marks or carry a cursor style.
    let (mut off, mut col) = if scroll_x == 0 {
        (0, 0)
    } else {
        line_prefix(line, scroll_x)
    };
    let mut rest = &line[off..];
    let mut emitted = 0usize;
    let mut combining_run = 0u8;
    let mut cur_cluster = false;

    while !rest.is_empty() {
        let at_cur = off == cur_rel;
        if !at_cur && emitted == max_cols {
            break;
        }
        let in_sel = off >= sel_a && off < sel_b;
        let text_style = if in_sel {
            LINE_STYLE_SEL
        } else {
            LINE_STYLE_TEXT
        };
        let st = if at_cur {
            LINE_STYLE_CURSOR
        } else {
            text_style
        };

        // Bound the scan itself by the viewport and the next style change.
        let mut limit = max_cols - emitted;
        if cur_rel >= off {
            limit = limit.min(cur_rel - off);
        }
        if off < sel_a {
            limit = limit.min(sel_a - off);
        } else if off < sel_b {
            limit = limit.min(sel_b - off);
        }
        let is_tab = rest[0] == b'\t';
        let (slice, blen, w) = line_unit(rest, col, limit);
        if w == 0 {
            if emitted > 0 && combining_run < MAX_COMBINING_MARKS {
                emit(slice, if cur_cluster { LINE_STYLE_CURSOR } else { st });
                combining_run += 1;
            }
        } else {
            if emitted >= max_cols {
                break;
            }
            if is_tab || col < scroll_x {
                let skip = scroll_x.saturating_sub(col);
                let mut rem = (w - skip).min(max_cols - emitted).min(4);
                if at_cur && skip == 0 && rem > 0 {
                    emit(b" ", LINE_STYLE_CURSOR);
                    emitted += 1;
                    rem -= 1;
                }
                if rem > 0 {
                    emit(&SPACES[..rem], text_style);
                    emitted += rem;
                }
            } else {
                if emitted + w > max_cols {
                    break;
                }
                emit(slice, st);
                emitted += w;
            }
            combining_run = 0;
            cur_cluster = at_cur && !is_tab;
            col += w;
        }
        off += blen;
        rest = &rest[blen..];
    }

    if col >= scroll_x && emitted < max_cols {
        let tail = if cur_rel == line.len() {
            LINE_STYLE_CURSOR
        } else if sel_b > line.len() {
            LINE_STYLE_SEL
        } else {
            0
        };
        if tail != 0 {
            emit(b" ", tail);
            emitted += 1;
        }
    }
    emitted
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_sanitize(input: &[u8], max_cols: usize) -> (String, usize) {
        let mut out = Vec::new();
        let cols = sanitize_line(input, max_cols, |s| out.extend_from_slice(s));
        (
            String::from_utf8(out).expect("sanitizer output must be valid UTF-8"),
            cols,
        )
    }

    #[test]
    fn validation_matches_utf8_and_nul_check_across_blocks() {
        for i in 0..=64 {
            let mut buf = [b'x'; 81];
            for b in 0..=255 {
                buf[i] = b;
                assert_eq!(is_valid_utf8_no_nul(&buf), (1..128).contains(&b));
            }
            let text = "é界🌳".as_bytes();
            buf[i..i + text.len()].copy_from_slice(text);
            assert!(is_valid_utf8_no_nul(&buf));
            assert!(!is_valid_utf8_no_nul(&buf[..i + text.len() - 1]));
        }
    }

    #[test]
    fn decode_matches_core_utf8_for_scalars_and_malformed_sequences() {
        fn check(seq: &[u8]) {
            let want = (1..=seq.len().min(4))
                .find_map(|n| core::str::from_utf8(&seq[..n]).ok())
                .and_then(|s| Some((s.chars().next()?, s.len())));
            assert_eq!(decode_utf8(seq), want, "{seq:02X?}");
        }
        check(&[]);
        for ch in '\0'..=char::MAX {
            let mut buf = [b'x'; 5];
            let len = ch.encode_utf8(&mut buf).len();
            assert_eq!(decode_utf8(&buf), Some((ch, len)));
            assert_eq!(decode_utf8(&buf[..len - 1]), None);
        }
        // Every lead with boundary continuations: overlongs, surrogates, above U+10FFFF, F5..=FF.
        const TAILS: [u8; 10] = [0x00, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xFF];
        for b0 in 0..=255 {
            for b1 in TAILS {
                for b2 in TAILS {
                    for b3 in TAILS {
                        let seq = [b0, b1, b2, b3];
                        (1..=4).for_each(|n| check(&seq[..n]));
                    }
                }
            }
        }
    }

    #[test]
    fn neutralizes_c0_del_c1_bidi_zw_and_tags() {
        // C0 ESC + OSC52 + BEL
        let (s, _) = run_sanitize(b"hi\x1b]52;c;YQ==\x07ok", 80);
        assert_eq!(s, "hi?]52;c;YQ==?ok");
        assert!(!s.contains('\x1b') && !s.contains('\x07'));

        // DEL and C1 controls U+0080..=U+009F
        let (s, _) = run_sanitize("a\x7fb\u{0080}\u{009B}31mc".as_bytes(), 80);
        assert_eq!(s, "a?b??31mc");

        // Bidi overrides/isolates/marks
        let (s, _) = run_sanitize("x\u{202E}y\u{2066}z\u{200E}\u{061C}w".as_bytes(), 80);
        assert_eq!(s, "x?y?z??w");

        // Zero-width & invisible formatters
        let (s, _) = run_sanitize(
            "a\u{200B}\u{200C}\u{200D}\u{2060}\u{2064}\u{FEFF}b".as_bytes(),
            80,
        );
        assert_eq!(s, "a??????b");

        // Unicode tag characters U+E0000..=U+E007F
        let (s, _) = run_sanitize("t\u{E0001}\u{E0041}\u{E007F}u".as_bytes(), 80);
        assert_eq!(s, "t???u");

        // Invisible formatters (soft hyphen, CGJ, deprecated formatters U+206A..=U+206F, annotations)
        let (s, _) = run_sanitize(
            "m\u{00AD}\u{034F}\u{180E}\u{206A}\u{206F}\u{FFF9}\u{FFFB}n".as_bytes(),
            80,
        );
        assert_eq!(s, "m???????n");
    }

    #[test]
    fn caps_stacked_combining_marks_and_drops_orphans() {
        // Orphan leading combining marks are dropped so they cannot attach to pane borders
        let (s, cols) = run_sanitize("\u{0301}\u{0302}ok".as_bytes(), 80);
        assert_eq!(s, "ok");
        assert_eq!(cols, 2);

        // 5 stacked combining marks on 'e' -> capped to MAX_COMBINING_MARKS (2)
        let zalgo = "e\u{0301}\u{0302}\u{0303}\u{0304}\u{0305}x";
        let (s, cols) = run_sanitize(zalgo.as_bytes(), 80);
        assert_eq!(s, "e\u{0301}\u{0302}x");
        assert_eq!(cols, 2);
    }

    #[test]
    fn handles_truncated_utf8_and_wide_clipping() {
        let (s, cols) = run_sanitize(&[b'a', 0xE2, 0x80, b'b'], 80);
        assert_eq!(s, "a??b");
        assert_eq!(cols, 4);

        // Wide char '✅' (2 cols) fits in 3 cols after 'a', does not fit in 2 cols after 'a'
        let (s1, c1) = run_sanitize("a✅b".as_bytes(), 3);
        assert_eq!(s1, "a✅");
        assert_eq!(c1, 3);
        let (s2, c2) = run_sanitize("a✅b".as_bytes(), 2);
        assert_eq!(s2, "a");
        assert_eq!(c2, 1);

        // trim_utf8_tail preserves split UTF-8 at read boundary
        let full = "hello ✅".as_bytes();
        assert_eq!(
            trim_utf8_tail(&full[..full.len() - 1], true),
            full.len() - 3
        );
    }

    #[test]
    fn single_pass_line_window_preserves_tabs_and_horizontal_scroll() {
        let mut out = String::new();
        let cols = visit_line_window(b"a\tb", 0, 10, 1, |s, cur| {
            if cur {
                out.push('[');
                out.push_str(core::str::from_utf8(s).unwrap());
                out.push(']');
            } else {
                out.push_str(core::str::from_utf8(s).unwrap());
            }
        });
        // 'a' (col 0), tab (col 1..4: cursor on col 1 + 2 normal spaces), 'b' (col 4) -> 5 cols
        assert_eq!(out, "a[ ]  b");
        assert_eq!(cols, 5);

        // Horizontal scroll right into tab + long tail with cursor at EOL
        out.clear();
        let cols = visit_line_window(b"a\tbcdef", 2, 10, 7, |s, cur| {
            if cur {
                out.push('[');
                out.push_str(core::str::from_utf8(s).unwrap());
                out.push(']');
            } else {
                out.push_str(core::str::from_utf8(s).unwrap());
            }
        });
        assert_eq!(out, "  bcdef[ ]");
        assert_eq!(cols, 8);
    }

    // Original scalar traversal. Compare styles byte by byte so a run and
    // individually emitted characters are equivalent.
    fn scalar_window(
        line: &[u8],
        left: usize,
        limit: usize,
        cursor: usize,
        a: usize,
        b: usize,
        out: &mut Vec<(u8, u8)>,
    ) -> usize {
        let cursor = resolve_cursor_base(line, cursor);
        let (mut col, mut used, mut pos) = (0, 0, 0);
        let (mut marks, mut cursor_base) = (0, false);
        while pos < line.len() {
            let at_cursor = pos == cursor;
            if !at_cursor && used == limit {
                break;
            }
            let style = if (a..b).contains(&pos) {
                LINE_STYLE_SEL
            } else {
                LINE_STYLE_TEXT
            };
            let tab = line[pos] == b'\t';
            let (bytes, len, width) = if tab {
                (b"    ".as_slice(), 1, 4 - col % 4)
            } else {
                decode_display_unit(&line[pos..])
            };
            if width == 0 {
                if used > 0 && marks < MAX_COMBINING_MARKS {
                    let st = if cursor_base || at_cursor {
                        LINE_STYLE_CURSOR
                    } else {
                        style
                    };
                    out.extend(bytes.iter().map(|&byte| (byte, st)));
                    marks += 1;
                }
            } else if used == limit {
                break;
            } else if col + width > left {
                if tab || col < left {
                    for x in col.max(left)..col + width {
                        if used == limit {
                            break;
                        }
                        out.push((
                            b' ',
                            if at_cursor && x == col {
                                LINE_STYLE_CURSOR
                            } else {
                                style
                            },
                        ));
                        used += 1;
                    }
                } else {
                    if used + width > limit {
                        break;
                    }
                    let st = if at_cursor { LINE_STYLE_CURSOR } else { style };
                    out.extend(bytes.iter().map(|&byte| (byte, st)));
                    used += width;
                }
                marks = 0;
                cursor_base = at_cursor && !tab;
            }
            col += width;
            pos += len;
        }
        if col >= left && used < limit {
            if cursor == line.len() {
                out.push((b' ', LINE_STYLE_CURSOR));
                used += 1;
            } else if a < b && b > line.len() {
                out.push((b' ', LINE_STYLE_SEL));
                used += 1;
            }
        }
        used
    }

    fn scalar_offset(line: &[u8], target: usize) -> usize {
        let (mut pos, mut col) = (0, 0);
        while pos < line.len() {
            let (_, len, width) = decode_display_unit(&line[pos..]);
            col += if line[pos] == b'\t' {
                4 - col % 4
            } else {
                width
            };
            if col > target {
                break;
            }
            pos += len;
        }
        pos
    }

    #[test]
    fn ascii_runs_match_scalar_windows_widths_and_offsets() {
        let (mut expected, mut actual) = (Vec::new(), Vec::new());
        for split in 0..=34 {
            for suffix in [
                b"".as_slice(),
                "\u{301}x".as_bytes(),
                "\u{301}\u{323}\u{302}x".as_bytes(),
                "界e\u{301}".as_bytes(),
                b"\t ~",
                b"\x00\x1bX",
                b"\x7f~",
                "\u{9b}X".as_bytes(),
                "\u{202e}X".as_bytes(),
                b"\x80\xcc\x81\xffX\xe2\x80",
            ] {
                let mut data = vec![b'e'; split];
                data.extend_from_slice(suffix);
                let line = data.as_slice();
                expected.clear();
                let cols = scalar_window(line, 0, usize::MAX, usize::MAX, 0, 0, &mut expected);
                assert_eq!(sanitized_display_cols(line), cols, "{line:?}");
                for left in 0..=cols + 2 {
                    assert_eq!(
                        byte_offset_for_display_col(line, left),
                        scalar_offset(line, left),
                        "{line:?} left={left}"
                    );
                    for limit in [0, 1, 2, 5, 16, 32, 80] {
                        let mut check = |cursor, a, b| {
                            expected.clear();
                            actual.clear();
                            let want =
                                scalar_window(line, left, limit, cursor, a, b, &mut expected);
                            let got = visit_line_window_dyn(
                                line,
                                left,
                                limit,
                                cursor,
                                a,
                                b,
                                &mut |chunk, st| {
                                    actual.extend(chunk.iter().map(|&byte| (byte, st)));
                                },
                            );
                            assert_eq!(
                                (got, &actual),
                                (want, &expected),
                                "{line:?} left={left} limit={limit} cursor={cursor} sel={a}..{b}"
                            );
                        };
                        // The editor shows a cursor or a selection. Also exercise
                        // cursor precedence over a range starting at the split.
                        check(usize::MAX, line.len() + 2, line.len() + 1);
                        for pos in 0..=line.len() {
                            check(pos, 0, 0);
                            check(pos, split, line.len() + 1);
                            for end in pos..=line.len() + 1 {
                                check(usize::MAX, pos, end);
                            }
                        }
                    }
                }
            }
        }
    }

    fn is_forbidden_reference(cp: u32) -> bool {
        matches!(
            cp,
            0x0000..=0x001F
                | 0x007F..=0x009F
                | 0x00AD
                | 0x034F
                | 0x061C
                | 0x115F..=0x1160
                | 0x17B4..=0x17B5
                | 0x180E
                | 0x200B..=0x200F
                | 0x2028..=0x202E
                | 0x2060..=0x206F
                | 0x3164
                | 0xFEFF
                | 0xFFA0
                | 0xFFF9..=0xFFFB
                | 0x1BCA0..=0x1BCA3
                | 0x1D173..=0x1D17A
                | 0xE0000..=0xE007F
        )
    }

    #[test]
    fn forbidden_table_matches_reference_for_every_scalar() {
        for cp in 0..=0x10FFFFu32 {
            if let Some(ch) = char::from_u32(cp) {
                assert!(fast_width(cp).is_none() || !is_forbidden_reference(cp));
                assert_eq!(
                    is_forbidden_unicode(ch),
                    is_forbidden_reference(cp),
                    "U+{cp:04X}"
                );
            }
        }
    }

    #[test]
    fn selection_col_mapping_highlight_and_sanitizer() {
        // ASCII, 4-space tab stop, wide emoji (2 cols), and combining mark (never split!)
        assert_eq!(byte_offset_for_display_col(b"hello", 0), 0);
        assert_eq!(byte_offset_for_display_col(b"hello", 3), 3);
        assert_eq!(byte_offset_for_display_col(b"hello", 99), 5);
        assert_eq!(byte_offset_for_display_col(b"", 4), 0);

        // "a\tb": 'a' col 0, '\t' cols 1..4 (byte 1), 'b' col 4 (byte 2)
        assert_eq!(byte_offset_for_display_col(b"a\tb", 0), 0);
        assert_eq!(byte_offset_for_display_col(b"a\tb", 1), 1);
        assert_eq!(byte_offset_for_display_col(b"a\tb", 3), 1);
        assert_eq!(byte_offset_for_display_col(b"a\tb", 4), 2);
        assert_eq!(byte_offset_for_display_col(b"a\tb", 5), 3);

        // Wide char '✅' (3 UTF-8 bytes, 2 display cols) + 'b'
        let wide = "✅b".as_bytes();
        assert_eq!(byte_offset_for_display_col(wide, 0), 0);
        assert_eq!(byte_offset_for_display_col(wide, 1), 0);
        assert_eq!(byte_offset_for_display_col(wide, 2), 3);
        assert_eq!(byte_offset_for_display_col(wide, 3), 4);

        // Combining mark attached to 'e' stays grouped with 'e'
        let comb = "e\u{0301}x".as_bytes();
        assert_eq!(byte_offset_for_display_col(comb, 0), 0);
        assert_eq!(byte_offset_for_display_col(comb, 1), 3);
        assert_eq!(byte_offset_for_display_col(comb, 2), 4);

        // Selection rendering with SSE2 fast path, wide chars, and EOL newline highlight
        let mut out = String::new();
        let cols =
            visit_line_window_sel("hi ✅ ok".as_bytes(), 0, 20, usize::MAX, 3, 7, |s, st| {
                if st == LINE_STYLE_SEL {
                    out.push('[');
                    out.push_str(core::str::from_utf8(s).unwrap());
                    out.push(']');
                } else {
                    out.push_str(core::str::from_utf8(s).unwrap());
                }
            });
        assert_eq!(out, "hi [✅][ ]ok");
        assert_eq!(cols, 8);

        // Multi-line selection spanning EOL (sel_b > line.len()) highlights trailing newline cell
        out.clear();
        let cols = visit_line_window_sel(b"abc", 0, 10, usize::MAX, 1, 5, |s, st| {
            if st == LINE_STYLE_SEL {
                out.push('[');
                out.push_str(core::str::from_utf8(s).unwrap());
                out.push(']');
            } else {
                out.push_str(core::str::from_utf8(s).unwrap());
            }
        });
        assert_eq!(out, "a[bc][ ]");
        assert_eq!(cols, 4);

        // Selection sanitizer: keeps UTF-8 + \n + \t, strips \r, neutralizes ESC/bidi/C1/tags, enforces 75 KiB cap
        let mut sbuf = vec![0u8; crate::path::MAX_OSC52_BYTES + 16];
        let raw = "a\r\nb\tc ✅ \x1b[31m\u{202e}\u{009b}\u{E0041}".as_bytes();
        let n = sanitize_selection(raw, &mut sbuf).unwrap();
        assert_eq!(&sbuf[..n], "a\nb\tc ✅ ?[31m???".as_bytes());
        assert!(!sbuf[..n].contains(&0x1b));
        assert!(!sbuf[..n].contains(&b'\r'));

        let exact = vec![b'x'; crate::path::MAX_OSC52_BYTES];
        assert_eq!(
            sanitize_selection(&exact, &mut sbuf),
            Some(crate::path::MAX_OSC52_BYTES)
        );
        let over = vec![b'x'; crate::path::MAX_OSC52_BYTES + 1];
        assert_eq!(sanitize_selection(&over, &mut sbuf), None);
    }

    #[test]
    fn combining_mark_cursor_preserves_columns_and_right_edge_end() {
        let render_cur = |line: &[u8], cur_rel: usize| -> (String, usize) {
            let mut out = String::new();
            let mut in_cur = false;
            let cols = visit_line_window(line, 0, 20, cur_rel, |s, cur| {
                if cur != in_cur {
                    out.push(if cur { '[' } else { ']' });
                    in_cur = cur;
                }
                out.push_str(core::str::from_utf8(s).unwrap());
            });
            if in_cur {
                out.push(']');
            }
            (out, cols)
        };

        // Cursor on combining mark '\u{0301}' in "a\u{0301}bc" MUST NOT insert an extra cell!
        let s = "a\u{0301}bc".as_bytes();
        assert_eq!(render_cur(s, 0), ("[a\u{0301}]bc".to_string(), 3));
        assert_eq!(render_cur(s, 1), ("[a\u{0301}]bc".to_string(), 3));
        assert_eq!(render_cur(s, 3), ("a\u{0301}[b]c".to_string(), 3));
        assert_eq!(byte_offset_for_display_col(s, 0), 0);
        assert_eq!(byte_offset_for_display_col(s, 1), 3); // displayed 'b' -> byte 3
        assert_eq!(byte_offset_for_display_col(s, 2), 4); // displayed 'c' -> byte 4

        // Stacked combining marks & wide base glyph keep exact width
        let stacked = "a\u{0301}\u{0323}bc".as_bytes();
        assert_eq!(
            render_cur(stacked, 3),
            ("[a\u{0301}\u{0323}]bc".to_string(), 3)
        );
        let wide_comb = "中\u{0301}b".as_bytes();
        assert_eq!(render_cur(wide_comb, 3), ("[中\u{0301}]b".to_string(), 3));

        // Orphan combining mark at line start never shifts subsequent glyphs
        let orphan = "\u{0301}bc".as_bytes();
        assert_eq!(render_cur(orphan, 0), ("bc".to_string(), 2));
        assert_eq!(byte_offset_for_display_col(orphan, 0), 2);

        // Right-edge endpoint resolution via byte_offset_for_display_col(slice, scroll_x + text_w):
        let line60 = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWX";
        assert_eq!(byte_offset_for_display_col(line60, 46), 46); // all 46 visible ASCII chars
        assert_eq!(byte_offset_for_display_col(line60, 10 + 46), 56); // horizontally scrolled
        let comb_edge = "abcdefghe\u{0301}Z".as_bytes(); // 9 cols visible ('a'..'h' + 'e\u{0301}')
        assert_eq!(byte_offset_for_display_col(comb_edge, 9), 11); // includes combining mark
        let wide_fit = "abcdefgh✅Z".as_bytes(); // 10 cols visible (8 + 2)
        assert_eq!(byte_offset_for_display_col(wide_fit, 10), 11);
        let wide_clip = "abcdefghi✅Z".as_bytes(); // 9 cols visible ('✅' clipped)
        assert_eq!(byte_offset_for_display_col(wide_clip, 10), 9);
    }
}
