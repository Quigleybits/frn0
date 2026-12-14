//! Zero-`unsafe` terminal lifecycle, DEC 2026 + `CSI ?7l` frame buffer with
//! UTF-8/CSI-safe flushing, and signal-aware `ppoll` input reader with idle-drain paste taint.

use frn0::field::LineField;
use frn0::input::{Event, FillResult, InputState};
use frn0::path::human_size;
use frn0::sanitize::{LINE_STYLE_SEL, visit_line_window_sel};
use frn0::u64_to_dec;

use crate::sys::{
    EAGAIN, EINTR, MmapBytes, POLLERR, POLLHUP, POLLIN, PollFd, STDIN_FD, display_tty_fd,
    enter_raw_terminal, query_winsize, restore_terminal, sys_ppoll, sys_read, take_term_flag,
    take_winch_flag, write_all,
};

pub const FRAME_CAP: usize = 256 * 1024;

pub const SGR_RESET: u8 = 0;
pub const SGR_BOLD: u8 = 1;
pub const SGR_REV: u8 = 7;
pub const SGR_RED: u8 = 31;
pub const SGR_GREEN: u8 = 32;
pub const SGR_YELLOW: u8 = 33;
pub const SGR_BLUE: u8 = 34;
pub const SGR_DIM: u8 = 90;
pub const SGR_BLUE_REV: u8 = 134;
pub const SGR_BLUE_BOLD: u8 = 135;
pub const SGR_CURSOR: u8 = 136;

pub struct Terminal {
    pub cols: u16,
    pub rows: u16,
}

impl Terminal {
    pub fn enter() -> Result<Self, i32> {
        let (cols, rows) = enter_raw_terminal()?;
        Ok(Self { cols, rows })
    }

    pub fn refresh_size(&mut self) {
        let (cols, rows) = query_winsize();
        self.cols = cols;
        self.rows = rows;
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        restore_terminal();
    }
}

// -----------------------------------------------------------------------------
// 256 KiB FrameBuf with complete UTF-8/CSI chunk flushing & guaranteed DEC 2026 close
// -----------------------------------------------------------------------------

pub struct FrameBuf {
    arena: MmapBytes<FRAME_CAP>,
    len: usize,
    remaining_cols: usize,
    write_err: bool,
}

impl FrameBuf {
    pub fn new() -> Self {
        Self {
            arena: MmapBytes::alloc(),
            len: 0,
            remaining_cols: 0,
            write_err: false,
        }
    }

    #[inline(never)]
    fn flush(&mut self) {
        if self.len > 0 && !self.write_err {
            let slice = self
                .arena
                .as_slice()
                .get(..self.len)
                .unwrap_or_else(|| crate::bad_arena_view());
            self.write_err = write_all(display_tty_fd(), slice).is_err();
        }
        self.len = 0;
    }

    /// Starts a synchronized DEC 2026 frame with autowrap disabled (`CSI ?7l`)
    /// so no glyph can ever wrap and scroll the terminal screen.
    pub fn begin_frame(&mut self) {
        self.len = 0;
        self.write_err = false;
        self.push_raw(b"\x1b[?2026h\x1b[?7l\x1b[?25l\x1b[0m\x1b[H");
    }

    pub fn end_frame(&mut self) {
        // After a write error both calls skip I/O and flush clears the buffer.
        self.push_raw(b"\x1b[?2026l");
        self.flush();
        if self.write_err {
            let _ = write_all(display_tty_fd(), b"\x1b[?2026l");
        }
    }

    #[inline(never)]
    pub fn push_raw(&mut self, bytes: &[u8]) {
        if bytes.is_empty() || self.write_err {
            return;
        }
        let n = bytes.len();
        if n > self.arena.len() - self.len {
            self.flush();
            if self.write_err {
                return;
            }
            if n > self.arena.len() {
                self.write_err = write_all(display_tty_fd(), bytes).is_err();
                return;
            }
        }
        let end = self.len + n;
        if let Some(dst) = self.arena.as_mut_slice().get_mut(self.len..end) {
            dst.copy_from_slice(bytes);
            self.len = end;
        }
    }

    pub fn push_byte(&mut self, b: u8) {
        self.push_raw(&[b]);
    }

    #[inline(never)]
    pub fn push_spaces(&mut self, mut count: usize) {
        const BLOCK: usize = 16;
        const SPACES: [u8; BLOCK] = [b' '; BLOCK];
        while count > 0 && !self.write_err {
            // Fixed stores avoid memset. Only the requested prefix enters the frame.
            let Some(room) = self.arena.as_mut_slice().get_mut(self.len..) else {
                return;
            };
            let mut filled = 0;
            let (blocks, _) = room.as_chunks_mut::<BLOCK>();
            for dst in blocks {
                *dst = SPACES;
                filled += BLOCK;
                if filled >= count {
                    self.len += count;
                    return;
                }
            }
            self.len += filled;
            count -= filled;
            // Let push_raw decide whether a short tail fits before flushing.
            if count < BLOCK {
                self.push_raw(&SPACES[..count]);
                return;
            }
            self.flush();
        }
    }

    pub fn start_seg(&mut self, limit: usize) {
        self.remaining_cols = limit;
    }

    pub fn seg_advance(&mut self, cols: usize) {
        self.remaining_cols = self.remaining_cols.saturating_sub(cols);
    }

    #[inline(never)]
    pub fn put(&mut self, bytes: &[u8]) {
        self.put_line_window_sel(bytes, 0, usize::MAX, 0, 0);
    }

    #[inline(never)]
    fn emit_styled(&mut self, last: &mut u8, st: u8, chunk: &[u8], codes: [u8; 4], off_sel: u8) {
        if st != *last {
            if *last != 0 {
                self.sgr(if *last == 1 { off_sel } else { SGR_RESET });
            }
            let c = codes[(st & 3) as usize];
            if c != 0 {
                self.sgr(c);
            }
            *last = st;
        }
        self.push_raw(chunk);
    }

    #[inline(never)]
    pub fn put_line_window_sel(
        &mut self,
        line: &[u8],
        scroll_x: usize,
        cursor_rel: usize,
        sel_a: usize,
        sel_b: usize,
    ) {
        if self.remaining_cols == 0 || self.write_err {
            return;
        }
        let max_cols = self.remaining_cols;
        let mut last = 0u8;
        let written =
            visit_line_window_sel(line, scroll_x, max_cols, cursor_rel, sel_a, sel_b, |chunk, st| {
                self.emit_styled(&mut last, st, chunk, [0, SGR_REV, SGR_BLUE_REV, 0], 27);
            });
        if last != 0 {
            self.sgr(if last == LINE_STYLE_SEL { 27 } else { SGR_RESET });
        }
        self.remaining_cols -= written;
    }

    pub fn seg_remaining(&self) -> usize {
        self.remaining_cols
    }

    #[inline(never)]
    pub fn sgr(&mut self, code: u8) {
        let (base, tail): (u8, &[u8]) = match code {
            SGR_BLUE_REV => (34, b";7m"),
            SGR_BLUE_BOLD => (34, b";1m"),
            SGR_CURSOR => (34, b";7;1m"),
            c => (c, b"m"),
        };
        self.push_csi(base as u64, tail);
    }

    #[inline(never)]
    fn push_csi(&mut self, value: u64, tail: &[u8]) {
        self.push_raw(b"\x1b[");
        self.push_u64_right(value, 0);
        self.push_raw(tail);
    }

    #[inline(never)]
    pub fn seg_spaces(&mut self, n: usize) {
        let sp = n.min(self.remaining_cols);
        self.remaining_cols -= sp;
        self.push_spaces(sp);
    }

    #[inline(never)]
    pub fn put_sgr(&mut self, code: u8, bytes: &[u8]) {
        self.put_sgr_capped(code, bytes, self.seg_remaining());
    }

    #[inline(never)]
    pub fn put_sgr_capped(&mut self, code: u8, bytes: &[u8], max_cols: usize) {
        if max_cols == 0 {
            return;
        }
        if code != 0 {
            self.sgr(code);
        }
        let available = self.remaining_cols.min(max_cols);
        let reserved = self.remaining_cols - available;
        self.remaining_cols = available;
        self.put(bytes);
        self.remaining_cols += reserved;
        if code != 0 {
            self.sgr(0);
        }
    }

    /// `label` followed by `v` in decimal (zero `core::fmt`).
    #[inline(never)]
    pub fn put_num(&mut self, label: &[u8], v: u64) {
        let mut nb = [0u8; 20];
        self.put(label);
        self.put(u64_to_dec(v, &mut nb));
    }

    #[inline(never)]
    pub fn put_size(&mut self, prefix: &[u8], bytes: u64) {
        let mut hbuf = [0u8; 24];
        self.put(prefix);
        self.put(human_size(bytes, &mut hbuf));
    }

    #[inline(never)]
    pub fn put_field(&mut self, field: &mut LineField, buf: &[u8], hint: &[u8]) {
        let max_cols = self.seg_remaining();
        if max_cols == 0 || self.write_err {
            return;
        }
        let mut last = 0u8;
        let used = field.visit_visible(buf, hint, max_cols, |slice, st| {
            self.emit_styled(&mut last, st, slice, [0, SGR_REV, SGR_CURSOR, SGR_DIM], 0);
        });
        if last != 0 {
            self.sgr(SGR_RESET);
        }
        self.remaining_cols -= used.min(max_cols);
    }

    #[inline(never)]
    pub fn end_seg(&mut self) {
        self.push_spaces(self.remaining_cols);
    }

    #[inline(never)]
    pub fn push_u64_right(&mut self, v: u64, width: usize) {
        let mut buf = [0u8; 20];
        let s = u64_to_dec(v, &mut buf);
        if width > s.len() {
            self.push_spaces(width - s.len());
        }
        self.push_raw(s);
    }

    /// Moves the cursor to column 1 of the 1-based `row`.
    #[inline(never)]
    pub fn move_to_row(&mut self, row: u16) {
        self.push_csi(row.max(1) as u64, b";1H");
    }
}

// -----------------------------------------------------------------------------
// Signal-aware ppoll/read bridge over pure `frn0::input::InputDecoder`
// -----------------------------------------------------------------------------

pub struct InputReader {
    state: InputState,
}

impl InputReader {
    pub const fn new() -> Self {
        Self {
            state: InputState::new(),
        }
    }

    pub fn is_pasting_buffered(&self) -> bool {
        (self.state.decoder.in_paste() || self.state.decoder.is_paste_tainted())
            && self.state.pos < self.state.len
    }

    /// Flushes already-queued bytes from the read buffer and non-blocking stdin queue
    /// when opening a destructive unsaved-changes prompt so burst typing cannot accidentally
    /// hit `D` and discard edits.
    #[inline(never)]
    pub fn drain_pending(&mut self) {
        self.state.pos = 0;
        self.state.len = 0;
        let mut tmp = [0u8; 256];
        let mut pfd = [PollFd {
            fd: STDIN_FD,
            events: POLLIN,
            revents: 0,
        }];
        for _ in 0..16u32 {
            match sys_ppoll(&mut pfd, 0) {
                Ok(n) if n > 0 && (pfd[0].revents & POLLIN) != 0 => match sys_read(STDIN_FD, &mut tmp) {
                    Ok(r) if r > 0 => continue,
                    _ => break,
                },
                _ => break,
            }
        }
    }

    #[inline(never)]
    pub fn next_event(&mut self, mut before_read: impl FnMut()) -> Event {
        self.state.next_event(
            || {
                if take_term_flag() {
                    Some(Event::QuitSignal)
                } else if take_winch_flag() {
                    Some(Event::Resize)
                } else {
                    None
                }
            },
            |state, timeout| {
                before_read();
                fill_more_stdin(state, timeout)
            },
        )
    }
}

#[inline(always)]
fn fill_more_stdin(s: &mut InputState, timeout_ms: i32) -> FillResult {
    if s.pos > 0 {
        let rem = s.len - s.pos;
        if rem > 0 {
            frn0::copy_within_bytes(&mut s.buf, s.pos..s.len, 0);
        }
        s.pos = 0;
        s.len = rem;
    }
    if s.len >= s.buf.len() {
        return FillResult::Retry;
    }
    let mut pfd = [PollFd {
        fd: STDIN_FD,
        events: POLLIN,
        revents: 0,
    }];
    match sys_ppoll(&mut pfd, timeout_ms) {
        Ok(0) => FillResult::Timeout,
        Ok(_) if (pfd[0].revents & POLLIN) != 0 => match sys_read(STDIN_FD, &mut s.buf[s.len..]) {
            Ok(0) => FillResult::Eof,
            Ok(n) => {
                s.len += n as usize;
                FillResult::Read
            }
            Err(EINTR) | Err(EAGAIN) => FillResult::Retry,
            Err(_) => FillResult::Eof,
        },
        Ok(_) if (pfd[0].revents & (POLLHUP | POLLERR)) != 0 => FillResult::Eof,
        Ok(_) | Err(EINTR) => FillResult::Retry,
        Err(_) => FillResult::Eof,
    }
}
