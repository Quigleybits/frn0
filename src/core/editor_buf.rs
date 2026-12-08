//! Pure UTF-8 text editor state operating on caller-provided byte buffers.
//!
//! Zero unsafe, zero allocation, exact CRLF/LF round-trip preservation, and
//! accurate Unicode display column calculation via `width_table`.

use crate::crlf::{LineEnding, detect_line_ending, normalize_with_ending, serialize_with_ending};
use crate::sanitize::{
    decode_display_unit, encode_utf8_buf, is_valid_utf8_no_nul, resolve_cursor_base,
    sanitized_display_cols,
};
use crate::simd::count_newlines_sse2;

pub struct EditorState {
    pub len: usize,
    pub cursor: usize,
    pub scroll_line: usize,
    pub scroll_x: usize,
    pub desired_col: usize,
    pub dirty: bool,
    pub loaded: bool,
    pub line_ending: LineEnding,
}

impl EditorState {
    pub const fn new() -> Self {
        Self {
            len: 0,
            cursor: 0,
            scroll_line: 0,
            scroll_x: 0,
            desired_col: 0,
            dirty: false,
            loaded: false,
            line_ending: LineEnding::Lf,
        }
    }

    /// Validates `raw` bytes (UTF-8 / no-NUL / non-mixed CRLF) and, when `commit` is true,
    /// normalizes CRLF to LF into `buf` and resets editor cursor/scroll state.
    #[inline(never)]
    pub fn load_raw_opt(&mut self, raw: &[u8], buf: &mut [u8], commit: bool) -> Result<(), &'static [u8]> {
        if !is_valid_utf8_no_nul(raw) {
            return Err(b"refused: binary or non-UTF-8 file");
        }
        let ending = detect_line_ending(raw);
        if ending == LineEnding::Mixed {
            return Err(b"refused: mixed CRLF/LF (read-only)");
        }
        if !commit {
            return Ok(());
        }
        let Some(nlen) = normalize_with_ending(raw, ending, buf) else {
            return Err(b"refused: file exceeds editor limit");
        };
        self.len = nlen;
        self.cursor = 0;
        self.scroll_line = 0;
        self.scroll_x = 0;
        self.desired_col = 0;
        self.dirty = false;
        self.loaded = true;
        self.line_ending = ending;
        Ok(())
    }

    pub fn load_raw(&mut self, raw: &[u8], buf: &mut [u8]) -> Result<(), &'static [u8]> {
        self.load_raw_opt(raw, buf, true)
    }

    /// Serializes `buf[..self.len]` into `out` preserving exact CRLF/LF ending.
    pub fn serialize(&self, buf: &[u8], out: &mut [u8]) -> Option<usize> {
        serialize_with_ending(&buf[..self.len], self.line_ending, out)
    }

    pub fn line_count(&self, buf: &[u8]) -> usize {
        count_newlines_sse2(&buf[..self.len]) + 1
    }

    #[inline(never)]
    fn cursor_col(&self, buf: &[u8]) -> usize {
        let s = &buf[..self.len.min(buf.len())];
        let cur = self.cursor.min(s.len());
        let start = find_line_start(s, cur).min(cur);
        let mut col = 0usize;
        for &b in &s[start..cur] {
            if (b & 0xC0) != 0x80 {
                col += 1;
            }
        }
        col
    }

    pub fn cursor_line_col(&self, buf: &[u8]) -> (usize, usize) {
        let s = &buf[..self.len];
        let cur = self.cursor.min(self.len);
        (count_newlines_sse2(&s[..cur]), self.cursor_col(buf))
    }

    pub fn cursor_display_col(&self, buf: &[u8]) -> usize {
        let s = &buf[..self.len];
        let cur = self.cursor.min(self.len);
        let start = find_line_start(s, cur);
        let base = start + resolve_cursor_base(&s[start..], cur - start);
        sanitized_display_cols(&s[start..base])
    }

    #[inline(never)]
    pub fn ensure_cursor_visible(&mut self, buf: &[u8], view_rows: usize, text_cols: usize) {
        let s = &buf[..self.len];
        let cur = self.cursor.min(self.len);
        if view_rows > 0 {
            let line = count_newlines_sse2(&s[..cur]);
            if line < self.scroll_line {
                self.scroll_line = line;
            } else if line >= self.scroll_line + view_rows {
                self.scroll_line = line + 1 - view_rows;
            }
        }
        if text_cols > 0 {
            let start = find_line_start(s, cur);
            let base = start + resolve_cursor_base(&s[start..], cur - start);
            let cur_x = sanitized_display_cols(&s[start..base]);
            let wide = base < s.len() && s[base] >= 0x80; // '\n' and ASCII are one cell
            let cur_w =
                if wide { decode_display_unit(&s[base..]).2.max(1) } else { 1 }.min(text_cols);
            if cur_x < self.scroll_x {
                self.scroll_x = if cur_x + cur_w <= text_cols { 0 } else { cur_x };
            } else if cur_x + cur_w > self.scroll_x + text_cols {
                self.scroll_x = cur_x + cur_w - text_cols;
            }
        }
    }

    #[inline(never)]
    fn splice(&mut self, buf: &mut [u8], from: usize, to: usize, rep: &[u8]) -> bool {
        if !crate::replace_range(buf, &mut self.len, from, to, rep) {
            return false;
        }
        self.cursor = from + rep.len();
        self.dirty = true;
        self.desired_col = self.cursor_col(buf);
        true
    }

    pub fn insert_char(&mut self, buf: &mut [u8], ch: char) -> bool {
        let mut enc = [0u8; 4];
        let n = encode_utf8_buf(ch, &mut enc);
        self.splice(buf, self.cursor, self.cursor, &enc.as_slice()[..n])
    }

    fn delete_range(&mut self, buf: &mut [u8], from: usize, to: usize) -> bool {
        from < to && self.splice(buf, from, to, b"")
    }

    /// Neighbouring character boundary of the cursor in direction `fwd`, or `None` at the edge.
    fn char_step(&self, buf: &[u8], fwd: bool) -> Option<usize> {
        let s = &buf[..self.len];
        if fwd {
            (self.cursor < self.len).then(|| next_char_boundary(s, self.cursor))
        } else {
            (self.cursor > 0).then(|| prev_char_boundary(s, self.cursor))
        }
    }

    pub fn move_h(&mut self, buf: &[u8], fwd: bool) {
        if let Some(p) = self.char_step(buf, fwd) {
            self.set_cursor(buf, p);
        }
    }

    pub fn delete_h(&mut self, buf: &mut [u8], fwd: bool) -> bool {
        let Some(p) = self.char_step(buf, fwd) else {
            return false;
        };
        let (from, to) = if fwd { (self.cursor, p) } else { (p, self.cursor) };
        self.delete_range(buf, from, to)
    }

    pub fn backspace(&mut self, buf: &mut [u8]) -> bool {
        self.delete_h(buf, false)
    }

    pub fn delete(&mut self, buf: &mut [u8]) -> bool {
        self.delete_h(buf, true)
    }

    pub fn move_left(&mut self, buf: &[u8]) {
        self.move_h(buf, false);
    }

    pub fn move_right(&mut self, buf: &[u8]) {
        self.move_h(buf, true);
    }

    #[inline(never)]
    pub fn set_cursor(&mut self, buf: &[u8], pos: usize) {
        self.cursor = pos.min(self.len);
        self.desired_col = self.cursor_col(buf);
    }

    /// Moves the cursor to 1-based `(line_1, col_1)` (clamping to the last line and line end).
    #[inline(never)]
    pub fn goto_line_col(&mut self, buf: &[u8], line_1: usize, col_1: usize) {
        let s = &buf[..self.len];
        let mut rem = line_1.saturating_sub(1);
        let mut ls = 0usize;
        loop {
            let le = find_line_end(s, ls);
            if rem == 0 || le >= s.len() {
                let pos = advance_chars(s, ls, le, col_1.saturating_sub(1));
                self.set_cursor(buf, pos);
                return;
            }
            ls = le + 1;
            rem -= 1;
        }
    }

    pub fn move_home(&mut self, buf: &[u8]) {
        self.cursor = find_line_start(&buf[..self.len], self.cursor);
        self.desired_col = 0;
    }

    pub fn move_end(&mut self, buf: &[u8]) {
        let end = find_line_end(&buf[..self.len], self.cursor);
        self.set_cursor(buf, end);
    }

    #[inline(never)]
    pub fn move_vertical(&mut self, buf: &[u8], mut delta: isize) {
        let s = &buf[..self.len];
        while delta != 0 {
            let (ls, le) = if delta < 0 {
                let start = find_line_start(s, self.cursor);
                if start == 0 {
                    break;
                }
                delta += 1;
                (find_line_start(s, start - 1), start - 1)
            } else {
                let end = find_line_end(s, self.cursor);
                if end >= s.len() {
                    break;
                }
                delta -= 1;
                (end + 1, find_line_end(s, end + 1))
            };
            self.cursor = advance_chars(s, ls, le, self.desired_col);
        }
    }
}

#[inline(never)]
fn find_line_start(s: &[u8], mut i: usize) -> usize {
    while i > 0 {
        i -= 1;
        if s[i] == b'\n' {
            return i + 1;
        }
    }
    0
}

#[inline(never)]
pub fn find_line_end(s: &[u8], mut i: usize) -> usize {
    while i < s.len() && s[i] != b'\n' {
        i += 1;
    }
    i
}

#[inline(never)]
pub fn prev_char_boundary(s: &[u8], pos: usize) -> usize {
    let mut i = pos.saturating_sub(1);
    while i > 0 && (s[i] & 0xC0) == 0x80 {
        i -= 1;
    }
    i
}

pub fn next_char_boundary(s: &[u8], pos: usize) -> usize {
    if pos >= s.len() {
        return s.len();
    }
    let mut i = pos + 1;
    while i < s.len() && (s[i] & 0xC0) == 0x80 {
        i += 1;
    }
    i
}

fn advance_chars(s: &[u8], mut i: usize, end: usize, target: usize) -> usize {
    let mut col = 0;
    while i < end && col < target {
        i = next_char_boundary(s, i).min(end);
        col += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_editing_and_crlf_preservation() {
        let mut buf = [0u8; 256];
        let mut ed = EditorState::new();
        ed.load_raw(b"hello\r\nworld", &mut buf).unwrap();
        assert_eq!(ed.line_ending, LineEnding::Crlf);
        assert_eq!(&buf[..ed.len], b"hello\nworld");

        ed.move_end(&buf);
        assert!(ed.insert_char(&mut buf, ' '));
        assert!(ed.insert_char(&mut buf, '✅'));
        assert!(ed.insert_char(&mut buf, '\n'));
        assert!(ed.insert_char(&mut buf, 'é'));
        assert!(ed.insert_char(&mut buf, 'X'));
        assert!(ed.backspace(&mut buf));
        assert_eq!(ed.cursor_line_col(&buf), (1, 1));
        assert_eq!(ed.cursor_display_col(&buf), 1);

        // Move back up to line 0, end: "hello ✅" -> 5 + 1 + 2 = 8 display cols
        ed.move_vertical(&buf, -1);
        ed.move_end(&buf);
        assert_eq!(ed.cursor_display_col(&buf), 8);

        let mut out = [0u8; 256];
        let n = ed.serialize(&buf, &mut out).unwrap();
        assert_eq!(&out[..n], "hello ✅\r\né\r\nworld".as_bytes());
    }

    #[test]
    fn refuses_mixed_crlf_lf_files_cleanly() {
        let mut buf = [0u8; 64];
        let mut ed = EditorState::new();
        let err = ed.load_raw(b"line1\r\nline2\n", &mut buf).unwrap_err();
        assert_eq!(err, b"refused: mixed CRLF/LF (read-only)");
        assert!(!ed.loaded);
    }

    #[test]
    fn horizontal_scroll_tracks_long_lines_tabs_and_short_lines() {
        let mut buf = [0u8; 256];
        let mut ed = EditorState::new();
        let mut raw = vec![b'a'; 100];
        raw.extend_from_slice(b"\nhi");
        ed.load_raw(&raw, &mut buf).unwrap();

        ed.move_end(&buf);
        ed.ensure_cursor_visible(&buf, 10, 40);
        assert_eq!(ed.cursor_display_col(&buf), 100);
        // Cursor at EOL col 100 with width 1 -> scroll_x = 101 - 40 = 61
        assert_eq!(ed.scroll_x, 61);

        // Moving left to col 60 scrolls left smoothly to 60
        for _ in 0..40 {
            ed.move_left(&buf);
        }
        ed.ensure_cursor_visible(&buf, 10, 40);
        assert_eq!(ed.scroll_x, 60);

        // Moving down to short line "hi" resets scroll_x cleanly to 0
        ed.move_vertical(&buf, 1);
        ed.ensure_cursor_visible(&buf, 10, 40);
        assert_eq!(ed.scroll_x, 0);

        // set_cursor updates desired_col and clamps safely
        ed.set_cursor(&buf, 5);
        assert_eq!(ed.cursor_line_col(&buf), (0, 5));
        ed.move_vertical(&buf, 1);
        assert_eq!(ed.cursor_line_col(&buf), (1, 2));
        ed.set_cursor(&buf, 9999);
        assert_eq!(ed.cursor, ed.len);

        // Combining mark at left horizontal scroll boundary keeps base glyph + caret visible.
        let mut comb_buf = [0u8; 256];
        let mut ced = EditorState::new();
        ced.load_raw("abcdefgha\u{0301}bc".as_bytes(), &mut comb_buf).unwrap();
        ced.scroll_x = 9; // left edge sits at 'b' (col 9), leaving base 'a' (col 8) offscreen
        ced.set_cursor(&comb_buf, 9); // cursor on U+0301 (byte 9)
        ced.ensure_cursor_visible(&comb_buf, 5, 5);
        assert_eq!(ced.scroll_x, 8);
        assert_eq!(ced.cursor_display_col(&comb_buf), 8);
        let mut drawn = String::new();
        let mut saw_cur = false;
        crate::sanitize::visit_line_window(
            &comb_buf[..ced.len],
            ced.scroll_x,
            5,
            ced.cursor,
            |s, is_cur| {
                if is_cur {
                    saw_cur = true;
                    drawn.push('[');
                }
                drawn.push_str(core::str::from_utf8(s).unwrap());
                if is_cur {
                    drawn.push(']');
                }
            },
        );
        assert!(saw_cur && drawn == "[a][\u{0301}]bc", "combining caret missing at left edge: {drawn:?}");

        // Wide base glyph + combining mark at horizontal scroll boundary
        let mut wbuf = [0u8; 256];
        let mut wed = EditorState::new();
        wed.load_raw("abcdefgh中\u{0301}b".as_bytes(), &mut wbuf).unwrap();
        wed.scroll_x = 10; // left edge past wide '中' (cols 8..10)
        wed.set_cursor(&wbuf, 11); // cursor on U+0301 (byte 11)
        wed.ensure_cursor_visible(&wbuf, 5, 5);
        assert_eq!(wed.scroll_x, 8);
        assert_eq!(wed.cursor_display_col(&wbuf), 8);
    }

    #[test]
    fn goto_line_col_utf8_clamping_and_edge_cases() {
        let mut buf = [0u8; 256];
        let mut ed = EditorState::new();
        ed.load_raw("alpha\ncafé 😀 end\nlast".as_bytes(), &mut buf).unwrap();

        ed.goto_line_col(&buf, 1, 1);
        assert_eq!(ed.cursor_line_col(&buf), (0, 0));
        assert_eq!(ed.cursor, 0);

        ed.goto_line_col(&buf, 2, 5);
        assert_eq!(ed.cursor_line_col(&buf), (1, 4));
        assert_eq!(ed.desired_col, 4);
        // Line 2 starts at byte 6: "café" = 5 bytes -> col 5 lands on space before emoji.
        assert_eq!(&buf[ed.cursor..ed.cursor + 1], b" ");

        ed.goto_line_col(&buf, 2, 7);
        assert_eq!(ed.cursor_line_col(&buf), (1, 6));
        assert_eq!(&buf[ed.cursor..ed.cursor + 4], b" end");

        // Past-EOL column clamps to line end.
        ed.goto_line_col(&buf, 2, 999);
        assert_eq!(ed.cursor_line_col(&buf), (1, 10));
        assert_eq!(buf[ed.cursor], b'\n');

        // Past-EOF line clamps to last line, col clamps to EOL.
        ed.goto_line_col(&buf, 999, 999);
        assert_eq!(ed.cursor_line_col(&buf), (2, 4));
        assert_eq!(ed.cursor, ed.len);

        // Trailing newline: line 3 is the final empty line at EOF.
        ed.load_raw(b"one\ntwo\n", &mut buf).unwrap();
        ed.goto_line_col(&buf, 3, 1);
        assert_eq!(ed.cursor_line_col(&buf), (2, 0));
        assert_eq!(ed.cursor, ed.len);
        ed.goto_line_col(&buf, 50, 50);
        assert_eq!(ed.cursor_line_col(&buf), (2, 0));
        assert_eq!(ed.cursor, ed.len);

        // Empty buffer never panics.
        ed.load_raw(b"", &mut buf).unwrap();
        ed.goto_line_col(&buf, 1, 1);
        assert_eq!(ed.cursor_line_col(&buf), (0, 0));
        ed.goto_line_col(&buf, 10, 10);
        assert_eq!(ed.cursor_line_col(&buf), (0, 0));
    }
}
