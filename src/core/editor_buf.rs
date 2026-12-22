//! Pure UTF-8 text editor state operating on caller-provided byte buffers.
//!
//! Zero unsafe, zero allocation, exact CRLF/LF round-trip preservation, and
//! accurate Unicode display column calculation via `width_table`.

use crate::crlf::{
    LineEnding, detect_line_ending_and_count, normalize_with_ending, serialize_with_ending,
};
use crate::sanitize::{
    decode_display_unit, encode_utf8_buf, is_valid_utf8_no_nul, resolve_cursor_base,
    sanitized_display_cols,
};
use crate::simd::count_newlines_sse2;

// The binary uses the typed result so it can keep refusal text in its shared dictionary.
#[doc(hidden)]
pub enum LoadFailure {
    Binary,
    Mixed,
    Exceeds,
}

pub struct EditorState {
    pub len: usize,
    pub lines: usize,
    pub cursor: usize,
    pub scroll_line: usize,
    // The wheel can change scroll_line independently of this known row start.
    top_line: usize,
    top_off: usize,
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
            lines: 1,
            cursor: 0,
            scroll_line: 0,
            top_line: 0,
            top_off: 0,
            scroll_x: 0,
            desired_col: 0,
            dirty: false,
            loaded: false,
            line_ending: LineEnding::Lf,
        }
    }

    /// Validates `raw` bytes (UTF-8 / no-NUL / non-mixed CRLF) and, when `commit` is true,
    /// normalizes CRLF to LF into `buf` and resets editor cursor/scroll state.
    pub fn load_raw_opt(&mut self, raw: &[u8], buf: &mut [u8], commit: bool) -> Result<(), &'static [u8]> {
        self.try_load_raw(raw, buf, commit).map_err(|e| match e {
            LoadFailure::Binary => b"refused: binary or non-UTF-8 file".as_slice(),
            LoadFailure::Mixed => b"refused: mixed CRLF/LF (read-only)".as_slice(),
            LoadFailure::Exceeds => b"refused: file exceeds editor limit".as_slice(),
        })
    }

    #[doc(hidden)]
    #[inline(never)]
    pub fn try_load_raw(&mut self, raw: &[u8], buf: &mut [u8], commit: bool) -> Result<(), LoadFailure> {
        if !is_valid_utf8_no_nul(raw) {
            return Err(LoadFailure::Binary);
        }
        let (ending, nl) = detect_line_ending_and_count(raw);
        if ending == LineEnding::Mixed {
            return Err(LoadFailure::Mixed);
        }
        if !commit {
            return Ok(());
        }
        // Only pure CRLF drops one byte per LF. Check before touching the cached prefix.
        if raw.len() > buf.len() && (ending == LineEnding::Lf || raw.len() - nl > buf.len()) {
            return Err(LoadFailure::Exceeds);
        }
        let Some(nlen) = normalize_with_ending(raw, ending, buf) else {
            return Err(LoadFailure::Exceeds);
        };
        self.len = nlen;
        self.lines = nl + 1;
        self.cursor = 0;
        self.scroll_line = 0;
        (self.top_line, self.top_off) = (0, 0);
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

    /// Top byte for drawing and hit tests after ensure_cursor_visible syncs the viewport.
    pub fn top_offset(&self) -> usize {
        self.top_off
    }

    pub fn cursor_line_col(&self, buf: &[u8]) -> (usize, usize) {
        let s = &buf[..self.len];
        let cur = self.cursor.min(self.len);
        (count_newlines_sse2(&s[..cur]), line_start_col(buf, cur).1)
    }

    pub fn cursor_display_col(&self, buf: &[u8]) -> usize {
        let s = &buf[..self.len];
        let cur = self.cursor.min(self.len);
        let start = find_line_start(s, cur);
        let base = start + resolve_cursor_base(&s[start..], cur - start);
        sanitized_display_cols(&s[start..base])
    }

    /// With zero rows and columns, sync a detached view without following the cursor.
    #[inline(never)]
    pub fn ensure_cursor_visible(
        &mut self,
        buf: &[u8],
        view_rows: usize,
        text_cols: usize,
    ) -> (usize, usize) {
        let (s, _) = buf.split_at(self.len);
        let cur = self.cursor.min(self.len);
        let (start, col) = line_start_col(s, cur);
        let (mut row, mut off) = (self.top_line, self.top_off);
        if off > s.len() {
            (row, off) = (0, 0);
        }
        let line = if start >= off {
            row + count_newlines_sse2(&s[off..start])
        } else {
            row - count_newlines_sse2(&s[start..off])
        };
        if view_rows > 0 {
            if line < self.scroll_line {
                self.scroll_line = line;
            } else if line >= self.scroll_line + view_rows {
                self.scroll_line = line + 1 - view_rows;
            }
        }
        self.top_off = if row < self.scroll_line {
            skip_lines(s, off, self.scroll_line - row)
        } else {
            while row > self.scroll_line {
                off = find_line_start(s, off - 1);
                row -= 1;
            }
            off
        };
        self.top_line = self.scroll_line;
        if text_cols > 0 {
            let base = start + resolve_cursor_base(&s[start..], cur - start);
            let cur_x = sanitized_display_cols(&s[start..base]);
            let tail = &s[base..];
            let cur_w = match tail.first() {
                Some(0x80..=0xff) => decode_display_unit(tail).2.max(1).min(text_cols),
                _ => 1,
            };
            if cur_x < self.scroll_x {
                self.scroll_x = if cur_x + cur_w <= text_cols { 0 } else { cur_x };
            } else if cur_x + cur_w > self.scroll_x + text_cols {
                self.scroll_x = cur_x + cur_w - text_cols;
            }
        }
        (line, col)
    }

    #[inline(never)]
    fn splice(&mut self, buf: &mut [u8], from: usize, to: usize, rep: &[u8]) -> bool {
        // Keep the gutter current without rescanning the document after
        // each paste chunk or keystroke. Only successful splices count.
        let Some(cut) = buf.get(from..to) else {
            return false;
        };
        let removed = count_newlines_sse2(cut);
        if !crate::replace_range(buf, &mut self.len, from, to, rep) {
            return false;
        }
        self.lines = self.lines - removed + count_newlines_sse2(rep);
        if from < self.top_off {
            (self.top_line, self.top_off) = (0, 0);
        }
        self.cursor = from + rep.len();
        self.dirty = true;
        self.desired_col = line_start_col(buf, self.cursor).1;
        true
    }

    pub fn insert_char(&mut self, buf: &mut [u8], ch: char) -> bool {
        let mut enc = [0u8; 4];
        let n = encode_utf8_buf(ch, &mut enc);
        self.splice(buf, self.cursor, self.cursor, &enc.as_slice()[..n])
    }

    /// Queue whole decoded scalars in save scratch, up to one input read.
    /// Leave four bytes at the write position for UTF-8 encoding. A rejected
    /// scalar leaves room for a later, smaller one.
    pub fn queue_paste(&self, cap: usize, run: &mut [u8], len: &mut usize, ch: char) -> bool {
        let Some(out) = run.get_mut(*len..).and_then(|dst| dst.first_chunk_mut()) else {
            return false;
        };
        let end = *len + encode_utf8_buf(ch, out);
        let room = cap.saturating_sub(self.len).min(crate::input::INPUT_CAP);
        if end > room || self.cursor > self.len {
            return false;
        }
        *len = end;
        true
    }

    pub fn flush_paste(&mut self, buf: &mut [u8], run: &[u8], len: &mut usize) -> bool {
        if *len == 0 {
            return true;
        }
        let Some(bytes) = run.get(..core::mem::take(len)) else {
            return false;
        };
        self.splice(buf, self.cursor, self.cursor, bytes)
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
        self.desired_col = line_start_col(buf, self.cursor.min(buf.len())).1;
    }

    /// Moves the cursor to 1-based `(line_1, col_1)` (clamping to the last line and line end).
    #[inline(never)]
    pub fn goto_line_col(&mut self, buf: &[u8], line_1: usize, col_1: usize) {
        let s = &buf[..self.len];
        self.top_line = line_1.min(self.lines).saturating_sub(1);
        self.top_off = skip_lines(s, 0, self.top_line);
        self.set_cursor(buf, advance_chars(s, self.top_off, col_1.saturating_sub(1)));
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
            let start = if delta < 0 {
                let start = find_line_start(s, self.cursor);
                if start == 0 {
                    break;
                }
                delta += 1;
                find_line_start(s, start - 1)
            } else {
                let end = find_line_end(s, self.cursor);
                if end >= s.len() {
                    break;
                }
                delta -= 1;
                end + 1
            };
            self.cursor = advance_chars(s, start, self.desired_col);
        }
    }
}

fn find_line_start(s: &[u8], i: usize) -> usize {
    line_start_col(s, i).0
}

#[inline(never)]
fn line_start_col(s: &[u8], end: usize) -> (usize, usize) {
    let (prefix, _) = s.split_at(end);
    let s = crate::simd::skip_ascii_line_suffix(prefix);
    let mut i = s.len();
    let mut col = end - i; // Each skipped byte starts one scalar.
    while i > 0 && s[i - 1] != b'\n' {
        i -= 1;
        col += usize::from(s[i] & 0xc0 != 0x80);
    }
    (i, col)
}

#[inline(never)]
pub fn find_line_end(s: &[u8], i: usize) -> usize {
    let Some(rest) = s.get(i..) else { return i };
    // Bias LF to 127. Every other byte compares <= 126 as an i8.
    i + crate::simd::ascii_prefix(rest, b'\n' + 1, b'\n' - 1)
}

/// Advance from a row start, returning len + 1 for a missing row.
#[inline(never)]
pub fn skip_lines(s: &[u8], mut i: usize, n: usize) -> usize {
    for _ in 0..n {
        if i >= s.len() {
            return s.len() + 1;
        }
        i = find_line_end(s, i) + 1;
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

fn advance_chars(s: &[u8], mut i: usize, mut target: usize) -> usize {
    while target > 0 && i < s.len() && s[i] != b'\n' {
        i = next_char_boundary(s, i);
        target -= 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_line_scan_stops_at_lf_and_high_bytes_in_every_lane() {
        let mut buf = [b'x'; 49];
        assert_eq!(line_start_col(&buf, 0), (0, 0));
        for end in 1..=buf.len() {
            for pos in 0..end {
                for b in 0..=u8::MAX {
                    buf[pos] = b;
                    let start = if b == b'\n' { pos + 1 } else { 0 };
                    let col = end - start - usize::from(b & 0xc0 == 0x80);
                    assert_eq!(line_start_col(&buf, end), (start, col));
                    let stop = matches!(b, b'\n' | 0x80..=0xff);
                    let run = if stop { end - pos - 1 } else { end };
                    let rest = crate::simd::skip_ascii_line_suffix(&buf[..end]);
                    assert_eq!(rest.len(), end - run / 16 * 16);
                }
                buf[pos] = b'x';
            }
        }
    }

    #[test]
    fn detached_view_tracks_edits_before_top() {
        let mut ed = EditorState::new();
        let mut buf = [0; 16];
        ed.load_raw(b"a\r\nbc\r\n", &mut buf).unwrap();
        ed.scroll_line = 2;
        ed.ensure_cursor_visible(&buf, 0, 0);
        assert_eq!(ed.top_offset(), 5);
        assert!(ed.load_raw(b"0123456789abcdef\r\n", &mut buf).is_err());
        assert!(ed.insert_char(&mut buf, '界'));
        assert_eq!(ed.ensure_cursor_visible(&buf, 0, 0), (0, 1));
        assert_eq!(ed.top_offset(), 8);
    }

    #[test]
    fn paste_runs_preserve_events_and_crlf_across_reads_and_resize() {
        use crate::input::{Event, FillResult, InputState};

        let raw =
            "\x1b[200~café\r\n界\re\u{301}\t\0\x13\x7f\u{202e}\x1b[<0;1;2M!\n\x1b[201~\x13\x11";
        let mut expected = "café".chars().map(Event::PasteChar).collect::<Vec<_>>();
        expected.push(Event::Resize);
        expected.extend("\n界\ne\u{301}\t!\n".chars().map(Event::PasteChar));
        expected.extend([Event::PasteEnd, Event::CtrlS]);
        for width in 1..=32 {
            let mut input = InputState::new();
            let mut chunks = raw
                .as_bytes()
                .chunks(width)
                .chain([b"".as_slice(), b"\x13"]);
            let mut resize = false;
            let mut events = Vec::new();
            let mut ed = EditorState::new();
            let mut buf = [0; 128];
            ed.load_raw(b"A\r\nB", &mut buf).unwrap();
            ed.set_cursor(&buf, 1);
            let mut run = [0; 128];
            let mut len = 0;
            loop {
                let ev = input.next_event(
                    || core::mem::take(&mut resize).then_some(Event::Resize),
                    |s, timeout| {
                        assert!(ed.flush_paste(&mut buf, &run, &mut len));
                        let Some(chunk) = chunks.next() else {
                            return FillResult::Eof;
                        };
                        if chunk.is_empty() {
                            assert_eq!(timeout, 50);
                            return FillResult::Timeout;
                        }
                        s.buf.copy_within(s.pos..s.len, 0);
                        s.len -= s.pos;
                        s.pos = 0;
                        s.buf[s.len..s.len + chunk.len()].copy_from_slice(chunk);
                        s.len += chunk.len();
                        FillResult::Read
                    },
                );
                if ev == Event::QuitSignal {
                    break;
                }
                events.push(ev);
                if let Event::PasteChar(ch) = ev {
                    assert!(ed.queue_paste(buf.len(), &mut run, &mut len, ch));
                    resize = ch == 'é';
                } else {
                    assert!(ed.flush_paste(&mut buf, &run, &mut len));
                    if ev == Event::Resize {
                        assert_eq!(&buf[..ed.cursor], "Acafé".as_bytes());
                    }
                }
            }
            assert_eq!(events, expected, "chunk width {width}");
            assert_eq!(&buf[..ed.len], "Acafé\n界\ne\u{301}\t!\n\nB".as_bytes());
            assert_eq!((ed.cursor, ed.desired_col, ed.dirty), (ed.len - 2, 0, true));
            assert_eq!(ed.line_ending, LineEnding::Crlf);
            assert_eq!(ed.lines, ed.line_count(&buf));
            let n = ed.serialize(&buf, &mut run).unwrap();
            assert_eq!(&run[..n], "Acafé\r\n界\r\ne\u{301}\t!\r\n\r\nB".as_bytes());
            assert!(ed.backspace(&mut buf));
            assert!(ed.delete(&mut buf));
            ed.load_raw_opt(b"other", &mut buf, false).unwrap();
            assert_eq!(ed.lines, 3);
            assert_eq!(ed.lines, ed.line_count(&buf));
        }
    }

    #[test]
    fn paste_at_capacity_accepts_exactly_the_same_scalars() {
        const CAP: usize = 1024 * 1024;
        for free in 0..=12 {
            let mut buf = vec![b'x'; CAP];
            let mut reference = buf.clone();
            let mut ed = EditorState::new();
            let mut scalar = EditorState::new();
            for state in [&mut ed, &mut scalar] {
                state.len = CAP - free;
                state.set_cursor(&buf, 2);
            }
            let mut run = [0; 32];
            let mut len = 0;
            for ch in "😀界éa\n".chars() {
                assert_eq!(
                    ed.queue_paste(CAP, &mut run, &mut len, ch),
                    scalar.insert_char(&mut reference, ch),
                    "free={free}, ch={ch:?}"
                );
            }
            assert!(ed.flush_paste(&mut buf, &run, &mut len));
            assert_eq!(len, 0);
            assert_eq!(
                (ed.len, ed.cursor, ed.dirty),
                (scalar.len, scalar.cursor, scalar.dirty)
            );
            assert_eq!(ed.desired_col, scalar.desired_col);
            assert_eq!(ed.lines, ed.line_count(&buf));
            assert!(buf == reference);
            assert!(core::str::from_utf8(&buf[..ed.len]).is_ok());
        }
    }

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
    fn load_errors_keep_their_static_bytes_and_leave_the_buffer_intact() {
        let mut ed = EditorState::new();
        let mut buf = *b"keep";
        let cases: &[(&[u8], &[u8])] = &[
            (b"a\0b", b"refused: binary or non-UTF-8 file"),
            (b"\xff", b"refused: binary or non-UTF-8 file"),
            (b"x\r\ny\n", b"refused: mixed CRLF/LF (read-only)"),
            (b"12345", b"refused: file exceeds editor limit"),
        ];
        for &(raw, expected) in cases {
            let err: &'static [u8] = ed.load_raw(raw, &mut buf).unwrap_err();
            assert_eq!(err, expected);
            assert_eq!(ed.load_raw_opt(raw, &mut buf, true), Err(err));
            let checked = ed.load_raw_opt(raw, &mut buf, false);
            assert_eq!(checked, if raw == b"12345" { Ok(()) } else { Err(err) });
            assert_eq!(&buf, b"keep");
            assert!(!ed.loaded);
        }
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
        assert_eq!(ed.ensure_cursor_visible(&buf, 1, 8), (2, 0));
        assert_eq!(ed.top_offset(), ed.len);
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
