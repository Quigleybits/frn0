//! Pure `#![no_std]` zero-allocation single-line editable text field (`LineField`)
//! shared by the top path bar, inline rename, and `Ctrl-N` new-item input.

use crate::editor_buf::{next_char_boundary, prev_char_boundary};
use crate::input::Event;
use crate::sanitize::{MAX_COMBINING_MARKS, decode_display_unit, encode_utf8_buf, is_forbidden_unicode};

/// Style slot indices matching full `frn`'s `ui::field_styles`:
/// - `0`: normal text (`\x1b[0m`)
/// - `1`: reversed selection (`\x1b[7m`)
/// - `2`: bold blue reversed cursor cell (`\x1b[34;7;1m`)
/// - `3`: dim Tab completion hint (`\x1b[90m`)
pub const FIELD_STYLE_TEXT: u8 = 0;
pub const FIELD_STYLE_SEL: u8 = 1;
pub const FIELD_STYLE_CURSOR: u8 = 2;
pub const FIELD_STYLE_HINT: u8 = 3;

/// Single-line UTF-8 text field state operating on a caller-provided byte buffer.
/// Keeps `cur`, `anchor`, and `scroll` strictly on valid UTF-8 char boundaries.
pub struct LineField {
    pub len: usize,
    pub cur: usize,
    pub anchor: Option<usize>,
    pub scroll: usize,
}

impl LineField {
    pub const fn new() -> Self {
        Self {
            len: 0,
            cur: 0,
            anchor: None,
            scroll: 0,
        }
    }

    #[inline]
    pub fn text<'a>(&self, buf: &'a [u8]) -> &'a [u8] {
        &buf[..self.len]
    }

    #[inline]
    pub const fn at_end(&self) -> bool {
        self.cur >= self.len
    }

    #[inline]
    pub fn selection(&self) -> Option<(usize, usize)> {
        let a = self.anchor?;
        if a == self.cur {
            None
        } else {
            Some((a.min(self.cur), a.max(self.cur)))
        }
    }

    #[inline]
    pub fn clear_selection(&mut self) {
        self.anchor = None;
    }

    pub fn select_all(&mut self) {
        if self.len > 0 {
            self.anchor = Some(0);
            self.cur = self.len;
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
        self.cur = 0;
        self.anchor = None;
        self.scroll = 0;
    }

    #[inline(never)]
    pub fn set(&mut self, buf: &mut [u8], text: &[u8]) {
        let take = crate::floor_char_boundary(text, text.len().min(buf.len()));
        crate::copy_trunc(buf, &text[..take]);
        self.len = take;
        self.cur = take;
        self.anchor = None;
        self.scroll = 0;
    }

    #[inline(never)]
    fn splice(&mut self, buf: &mut [u8], a: usize, b: usize, rep: &[u8]) -> bool {
        if !crate::replace_range(buf, &mut self.len, a, b, rep) {
            return false;
        }
        self.cur = a + rep.len();
        self.anchor = None;
        if self.scroll > a {
            self.scroll = a;
        }
        true
    }

    pub fn delete_selection(&mut self, buf: &mut [u8]) -> bool {
        let Some((a, b)) = self.selection() else {
            return false;
        };
        self.splice(buf, a, b, b"")
    }

    pub fn insert_char(&mut self, buf: &mut [u8], ch: char) -> bool {
        if ch < ' ' || ch == '\x7f' || is_forbidden_unicode(ch) {
            return false;
        }
        let mut enc = [0u8; 4];
        let n = encode_utf8_buf(ch, &mut enc);
        let (a, b) = self.selection().unwrap_or((self.cur, self.cur));
        self.splice(buf, a, b, &enc.as_slice()[..n])
    }

    /// `kind`: 0 = char before cursor, 1 = char after cursor, 2 = word before cursor.
    fn delete_unit(&mut self, buf: &mut [u8], kind: u8) -> bool {
        let (a, b) = match self.selection() {
            Some(r) => r,
            None => {
                let s = &buf[..self.len];
                match kind {
                    0 => (prev_char_boundary(s, self.cur), self.cur),
                    1 => (self.cur, next_char_boundary(s, self.cur)),
                    _ => (word_start(s, self.cur), self.cur),
                }
            }
        };
        a < b && self.splice(buf, a, b, b"")
    }

    pub fn backspace(&mut self, buf: &mut [u8]) -> bool {
        self.delete_unit(buf, 0)
    }

    pub fn delete(&mut self, buf: &mut [u8]) -> bool {
        self.delete_unit(buf, 1)
    }

    pub fn delete_word(&mut self, buf: &mut [u8]) -> bool {
        self.delete_unit(buf, 2)
    }

    /// Unified cursor movement (`dir`: `-2`=Home, `-1`=Left, `1`=Right, `2`=End).
    pub fn move_cursor(&mut self, buf: &[u8], dir: i8, select: bool) {
        if !select && (dir == -1 || dir == 1) {
            if let Some((a, b)) = self.selection() {
                self.cur = if dir < 0 { a } else { b };
                self.anchor = None;
                return;
            }
        }
        let target = match dir {
            -2 => 0,
            2 => self.len,
            -1 => prev_char_boundary(&buf[..self.len], self.cur),
            _ => next_char_boundary(&buf[..self.len], self.cur),
        };
        if select {
            if self.anchor.is_none() {
                self.anchor = Some(self.cur);
            }
            self.cur = target;
            if self.anchor == Some(self.cur) {
                self.anchor = None;
            }
        } else {
            self.cur = target;
            self.anchor = None;
        }
    }

    #[inline]
    pub fn move_left(&mut self, buf: &[u8], select: bool) {
        self.move_cursor(buf, -1, select);
    }

    #[inline]
    pub fn move_right(&mut self, buf: &[u8], select: bool) {
        self.move_cursor(buf, 1, select);
    }

    #[inline]
    pub fn move_home(&mut self, select: bool) {
        self.move_cursor(&[], -2, select);
    }

    #[inline]
    pub fn move_end(&mut self, select: bool) {
        self.move_cursor(&[], 2, select);
    }

    /// Handles common text-editing / cursor events on `buf`.
    /// Returns `Some(edited)` if consumed, `None` if not a generic field event.
    #[inline(never)]
    pub fn handle_key(&mut self, buf: &mut [u8], ev: Event) -> Option<bool> {
        let mut edited = false;
        match ev {
            Event::Left | Event::Right | Event::ShiftLeft | Event::ShiftRight
            | Event::Home | Event::End | Event::ShiftHome | Event::ShiftEnd => {
                let (dir, sel) = match ev {
                    Event::Left => (-1, false),
                    Event::Right => (1, false),
                    Event::ShiftLeft => (-1, true),
                    Event::ShiftRight => (1, true),
                    Event::Home => (-2, false),
                    Event::End => (2, false),
                    Event::ShiftHome => (-2, true),
                    _ => (2, true),
                };
                self.move_cursor(buf, dir, sel);
            }
            Event::CtrlA => self.select_all(),
            Event::CtrlU => {
                self.clear();
                edited = true;
            }
            Event::Backspace => edited = self.delete_unit(buf, 0),
            Event::Delete => edited = self.delete_unit(buf, 1),
            Event::CtrlW | Event::AltBackspace => edited = self.delete_unit(buf, 2),
            Event::Char(ch) | Event::PasteChar(ch) => edited = self.insert_char(buf, ch),
            _ => return None,
        }
        Some(edited)
    }

    /// Visits visible styled cells within `width` columns, emitting `(sanitized_bytes, style_id)`
    /// for normal text (`0`), selection (`1`), cursor (`2`), and optional dim hint (`3`).
    /// Returns exact display columns emitted (`<= width`).
    pub fn visit_visible<F>(&mut self, buf: &[u8], hint: &[u8], width: usize, mut emit: F) -> usize
    where
        F: FnMut(&[u8], u8),
    {
        self.visit_visible_dyn(buf, hint, width, &mut emit)
    }

    #[inline(never)]
    fn visit_visible_dyn(
        &mut self,
        buf: &[u8],
        hint: &[u8],
        width: usize,
        emit: &mut dyn FnMut(&[u8], u8),
    ) -> usize {
        if width == 0 {
            self.scroll = 0;
            return 0;
        }
        let s = &buf[..self.len.min(buf.len())];
        if self.scroll > self.cur {
            self.scroll = self.cur;
        }
        let cur_w = s
            .get(self.cur..)
            .filter(|r| !r.is_empty())
            .map_or(1, |r| decode_display_unit(r).2.max(1));
        while self.scroll < self.cur {
            let (mut cols, mut i) = (0usize, self.scroll);
            while i < self.cur {
                let Some(rem) = s.get(i..).filter(|r| !r.is_empty()) else {
                    break;
                };
                let (_, blen, cw) = decode_display_unit(rem);
                cols += cw;
                i += blen;
            }
            if cols + cur_w <= width {
                break;
            }
            self.scroll = next_char_boundary(s, self.scroll);
        }

        let sel = self.selection();
        let mut cx = 0usize;
        let mut i = self.scroll;
        let mut comb = 0u8;

        while let Some(rem) = s.get(i..).filter(|r| !r.is_empty()) {
            let (slice, blen, cw) = decode_display_unit(rem);
            let st = if i == self.cur {
                FIELD_STYLE_CURSOR
            } else if sel.is_some_and(|(a, b)| i >= a && i < b) {
                FIELD_STYLE_SEL
            } else {
                FIELD_STYLE_TEXT
            };
            if !emit_field_unit(width, &mut cx, &mut comb, slice, cw, st, false, emit) {
                break;
            }
            i += blen;
        }

        if self.cur >= s.len() && cx < width {
            let mut rem = if sel.is_none() && !hint.is_empty() { hint } else { b" " };
            let mut first = true;
            comb = 0;
            while !rem.is_empty() {
                let (hs, blen, cw) = decode_display_unit(rem);
                let st = if first { FIELD_STYLE_CURSOR } else { FIELD_STYLE_HINT };
                if !emit_field_unit(width, &mut cx, &mut comb, hs, cw, st, first, emit) {
                    break;
                }
                if cw > 0 || first {
                    first = false;
                }
                rem = rem.get(blen..).unwrap_or(b"");
            }
        }
        cx
    }
}

#[inline(never)]
fn emit_field_unit(
    width: usize,
    cx: &mut usize,
    comb: &mut u8,
    slice: &[u8],
    cw: usize,
    st: u8,
    fallback_cur: bool,
    emit: &mut dyn FnMut(&[u8], u8),
) -> bool {
    if cw == 0 {
        if st == FIELD_STYLE_CURSOR {
            if *cx >= width {
                return false;
            }
            emit(b" ", st);
            *cx += 1;
            *comb = 0;
        } else if *cx > 0 && *comb < MAX_COMBINING_MARKS {
            emit(slice, st);
            *comb += 1;
        }
        return true;
    }
    if *cx + cw > width {
        if fallback_cur && *cx < width {
            emit(b" ", FIELD_STYLE_CURSOR);
            *cx += 1;
        }
        return false;
    }
    emit(slice, st);
    *cx += cw;
    *comb = 0;
    true
}

fn word_start(s: &[u8], mut i: usize) -> usize {
    let mut seen_word = false;
    while i > 0 {
        let p = prev_char_boundary(s, i);
        let is_sep = matches!(s[p], b' ' | b'\t' | b'/');
        if is_sep {
            if seen_word {
                break;
            }
        } else {
            seen_word = true;
        }
        i = p;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_field_edits_selection_utf8_and_word_delete() {
        let mut buf = [0u8; 64];
        let mut f = LineField::new();
        f.set(&mut buf, "/home/quigley/café".as_bytes());
        assert_eq!(f.text(&buf), "/home/quigley/café".as_bytes());
        assert!(f.at_end());

        // Move left across multi-byte UTF-8 'é'
        f.move_left(&buf, false);
        assert!(!f.at_end());
        assert!(f.insert_char(&mut buf, 'X'));
        assert_eq!(f.text(&buf), "/home/quigley/cafXé".as_bytes());

        // Backspace removes 'X', move end, Ctrl-W deletes "café"
        assert!(f.backspace(&mut buf));
        f.move_end(false);
        assert!(f.delete_word(&mut buf));
        assert_eq!(f.text(&buf), b"/home/quigley/");

        // Select all + type replaces entire buffer cleanly
        f.select_all();
        assert_eq!(f.selection(), Some((0, 14)));
        assert!(f.insert_char(&mut buf, 'a'));
        assert_eq!(f.text(&buf), b"a");
        assert_eq!(f.selection(), None);

        // Control chars / newlines rejected cleanly
        assert!(!f.insert_char(&mut buf, '\n'));
        assert!(!f.insert_char(&mut buf, '\x1b'));
        assert_eq!(f.text(&buf), b"a");
    }

    #[test]
    fn line_field_horizontal_scroll_and_hint_rendering() {
        let mut buf = [0u8; 64];
        let mut f = LineField::new();
        f.set(&mut buf, b"/very/long/path/alpha");
        let mut rendered = Vec::new();
        let mut styles = Vec::new();
        f.visit_visible(&buf, b"beta", 8, |s, st| {
            rendered.extend_from_slice(s);
            styles.push(st);
        });
        // Cursor sits on first hint char 'b' in style 2, followed by 'e' in dim style 3
        let out = core::str::from_utf8(&rendered).unwrap();
        assert!(out.ends_with("alphab") || out.contains("alphab"));
        assert!(styles.contains(&FIELD_STYLE_CURSOR));

        // Normal combining marks render cleanly attached to their base char (capped at 2)
        f.set(&mut buf, "cafe\u{0301}\u{0302}\u{0303}".as_bytes());
        let mut comb_out = Vec::new();
        let cols = f.visit_visible(&buf, b"", 16, |s, _| comb_out.extend_from_slice(s));
        let comb_str = core::str::from_utf8(&comb_out).unwrap();
        assert_eq!(comb_str, "cafe\u{0301}\u{0302} ");
        assert_eq!(cols, 5);

        // Replacing a horizontally scrolled selection with multi-byte UTF-8 ('界')
        // MUST clamp `scroll` to the splice start boundary (never inside '界' -> never "??")!
        f.set(&mut buf, b"0123456789abcdef");
        let _ = f.visit_visible(&buf, b"", 6, |_, _| {});
        assert!(f.scroll > 0);
        // Case 1: Select all (0..16) while scrolled right, replace with '界'
        f.select_all();
        assert!(f.insert_char(&mut buf, '界'));
        assert_eq!(f.text(&buf), "界".as_bytes());
        assert_eq!(f.scroll, 0);
        let mut vis = Vec::new();
        f.visit_visible(&buf, b"", 6, |s, _| vis.extend_from_slice(s));
        let vis_str = core::str::from_utf8(&vis).unwrap();
        assert!(vis_str.contains('界') && !vis_str.contains('?'), "unexpected: {vis_str:?}");

        // Case 2: Partial selection starting strictly before `scroll` (`a < scroll < new_end`)
        f.set(&mut buf, b"0123456789abcdef");
        let _ = f.visit_visible(&buf, b"", 6, |_, _| {});
        let s_before = f.scroll;
        assert!(s_before >= 2);
        f.anchor = Some(s_before - 1);
        f.cur = f.len;
        assert!(f.insert_char(&mut buf, '界'));
        assert!(f.scroll <= s_before - 1);
        let mut vis2 = Vec::new();
        f.visit_visible(&buf, b"", 6, |s, _| vis2.extend_from_slice(s));
        let vis2_str = core::str::from_utf8(&vis2).unwrap();
        assert!(vis2_str.contains('界') && !vis2_str.contains('?'), "unexpected: {vis2_str:?}");
    }
}
