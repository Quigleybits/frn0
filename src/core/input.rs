//! Pure, host-testable terminal key & bracketed-paste stream decoder.
//!
//! Decoupled from OS `poll`/`read` I/O so every escape sequence, UTF-8 boundary,
//! and bracketed-paste injection vector is verified in `cargo test`.

use crate::sanitize::{decode_utf8, is_forbidden_unicode, utf8_lead_len};

pub const PASTE_START: &[u8] = b"\x1b[200~";
pub const PASTE_END: &[u8] = b"\x1b[201~";
const PASTE_START_TAIL: &[u8] = b"[200~";

pub const MOUSE_LEFT_DOWN: u8 = 0;
pub const MOUSE_LEFT_DRAG: u8 = 1;
pub const MOUSE_LEFT_UP: u8 = 2;
pub const MOUSE_WHEEL_UP: u8 = 3;
pub const MOUSE_WHEEL_DOWN: u8 = 4;

/// Packs `(kind, col, row)` into 32 bits (`col`, `row` clamped to 14 bits: 0..=16383).
#[inline(always)]
pub const fn pack_mouse(kind: u8, col: u16, row: u16) -> u32 {
    let c = if col > 0x3FFF { 0x3FFF } else { col as u32 };
    let r = if row > 0x3FFF { 0x3FFF } else { row as u32 };
    ((kind as u32) << 28) | (c << 14) | r
}

#[inline(always)]
pub const fn unpack_mouse(packed: u32) -> (u8, u16, u16) {
    (
        (packed >> 28) as u8,
        ((packed >> 14) & 0x3FFF) as u16,
        (packed & 0x3FFF) as u16,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Event {
    // line-field only
    ShiftLeft,
    ShiftHome,
    ShiftEnd,
    CtrlA,
    CtrlW,
    AltBackspace,
    CtrlU,
    // line field and tree
    ShiftRight,
    // text
    Char(char),
    PasteChar(char),
    // line field, editor, tree
    Left,
    Home,
    End,
    Backspace,
    Delete,
    Right,
    // editor and tree
    Up,
    Down,
    Enter,
    PgUp,
    PgDn,
    Tab,
    // tree and prompts
    Esc,
    CtrlC,
    AltUp,
    CtrlN,
    F2,
    AltR,
    CtrlS,
    CtrlLeft,
    CtrlRight,
    // global
    TreeShrink,
    TreeWiden,
    Mouse(u32),
    AltH,
    AltO,
    F1,
    CtrlL,
    CtrlR,
    CtrlQ,
    QuitSignal,
    // These events need no action after the outer loop has handled them.
    PasteEnd,
    Resize,
    None,
}

impl Event {
    /// Vertical step of a navigation key: `Up`/`Down` one line, `PgUp`/`PgDn` one page, else 0.
    #[inline(never)]
    pub fn nav_delta(self, page: isize) -> isize {
        match self {
            Event::PgUp => -page,
            Event::PgDn => page,
            _ => isize::from(self == Event::Down) - isize::from(self == Event::Up),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeStep {
    /// Emitted event and exact number of bytes consumed from input slice.
    Emit(Event, usize),
    /// Input ends mid-sequence; caller should wait briefly for more bytes
    /// and re-call with `final_chunk = true` on timeout.
    NeedMore,
}

pub struct InputDecoder {
    in_paste: bool,
    paste_tainted: bool,
    after_lonely_esc: bool,
    paste_pending_cr: bool,
    /// Exact SGR 1006 DFA state: `0` = off; `2..=7` = active (`(semi + 1) * 2 + has_digit`);
    /// `16` = malformed paste-mode CSI discard.
    /// When `cand_len > 0`, holds a tentative delayed `[<...` candidate in `cand[..cand_len]`,
    /// replayed verbatim on mismatch, 250 ms idle expiry, or EOF.
    /// When `cand_len == 0`, holds a confirmed `\x1b[<...` SGR discard.
    sgr_state: u8,
    cand_len: u8,
    cand_pos: u8,
    cand: [u8; 32],
}

const SGR_START: u8 = 2;
const SGR_READY_TERM: u8 = 7;
const SGR_DONE: u8 = 8;
const SGR_MALFORMED: u8 = 16;

#[inline(never)]
fn is_prefix(pat: &[u8], buf: &[u8]) -> bool {
    buf.len() < pat.len() && pat.starts_with(buf)
}

#[inline(always)]
const fn is_ctrl_non_esc(b: u8) -> bool {
    b != 0x1B && (b < 0x20 || b == 0x7F)
}

/// Scans valid SGR 1006 suffix bytes (`digits ; digits ; digits [Mm]`) starting at `st`.
/// When `paste_mode` is true (`in_paste || paste_tainted`), consumes all non-ESC control bytes
/// and ECMA-48 CSI parameter/intermediate bytes (`0x20..=0x3F`) until any CSI final byte
/// (`0x40..=0x7E`) returns `(SGR_DONE, i + 1)` (transitioning to `SGR_MALFORMED` on any non-SGR
/// byte so later digits cannot promote it back to `SGR_READY_TERM`), while exiting cleanly on
/// `0x1B` or `>= 0x80` so `\x1b[201~` end-paste framing is never swallowed.
/// Returns `(SGR_DONE, consumed)` if terminated, or `(last_st, stopped_at)`.
#[inline(never)]
fn scan_sgr(mut st: u8, bytes: &[u8], paste_mode: bool) -> (u8, usize) {
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if st < SGR_MALFORMED && b >= b'0' && b <= b'9' {
            st |= 1;
        } else if b == b';' && (st == 3 || st == 5) {
            st += 1;
        } else if (b == b'M' || b == b'm') && st == SGR_READY_TERM {
            return (SGR_DONE, i + 1);
        } else if paste_mode {
            if b >= 0x40 && b <= 0x7E {
                return (SGR_DONE, i + 1);
            }
            if b == 0x1B || b >= 0x80 {
                return (st, i);
            }
            st = SGR_MALFORMED;
        } else {
            return (st, i);
        }
        i += 1;
    }
    (st, bytes.len())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FillResult {
    Read,    // read >= 1 bytes into buf
    Timeout, // sys_ppoll returned Ok(0) (genuine quiet window)
    Retry,   // EINTR, EAGAIN, or unhandled poll revents (NOT idle timeout)
    Eof,     // EOF, POLLHUP/POLLERR, or fatal error
}

pub const INPUT_CAP: usize = 512;

#[repr(C)]
pub struct InputState {
    // Hot small fields FIRST (offsets < 0x80 -> 1-byte x86 disp8 encoding!).
    pub pos: usize,
    pub len: usize,
    pub eof: bool,
    pub decoder: InputDecoder,
    pub buf: [u8; INPUT_CAP],
}

impl InputState {
    pub const fn new() -> Self {
        Self {
            pos: 0,
            len: 0,
            eof: false,
            decoder: InputDecoder::new(),
            buf: [0u8; INPUT_CAP],
        }
    }

    /// Pure, signal- and EOF-aware event driver shared by `term::InputReader::next_event`
    /// and host unit tests.
    #[inline(always)]
    pub fn next_event(
        &mut self,
        mut check_signal: impl FnMut() -> Option<Event>,
        mut fill_more: impl FnMut(&mut Self, i32) -> FillResult,
    ) -> Event {
        let mut final_chunk = false;
        loop {
            if let Some(sig) = check_signal() {
                return sig;
            }
            if self.pos >= self.len && !self.decoder.has_replay() {
                if self.eof {
                    if self.decoder.on_eof() {
                        continue;
                    }
                    return Event::QuitSignal;
                }
                final_chunk = false;
                let idle_ms = self.decoder.idle_timeout_ms();
                let result = fill_more(self, idle_ms);
                if result != FillResult::Read {
                    if result == FillResult::Eof {
                        self.eof = true;
                    } else if result == FillResult::Timeout && idle_ms >= 0 {
                        // Only a real idle timeout clears paste taint or an abandoned SGR.
                        self.decoder.on_idle_timeout();
                    }
                    continue;
                }
            }

            let slice = &self.buf.as_slice()[self.pos..self.len];
            match self.decoder.decode(slice, final_chunk) {
                DecodeStep::Emit(ev, n) => {
                    final_chunk = false;
                    self.pos += n;
                    if ev != Event::None {
                        return ev;
                    }
                }
                DecodeStep::NeedMore => {
                    if self.eof {
                        if final_chunk {
                            return Event::QuitSignal;
                        }
                        final_chunk = true;
                        continue;
                    }
                    final_chunk = false;
                    let wait_ms = self.decoder.pending_timeout_ms(slice);
                    match fill_more(self, wait_ms) {
                        FillResult::Read | FillResult::Retry => {}
                        FillResult::Timeout if wait_ms >= 0 => final_chunk = true,
                        FillResult::Timeout => {}
                        FillResult::Eof => {
                            self.eof = true;
                            final_chunk = true;
                        }
                    }
                }
            }
        }
    }
}

impl InputDecoder {
    pub const fn new() -> Self {
        Self {
            in_paste: false,
            paste_tainted: false,
            after_lonely_esc: false,
            paste_pending_cr: false,
            sgr_state: 0,
            cand_len: 0,
            cand_pos: 0,
            cand: [0u8; 32],
        }
    }

    #[inline]
    pub const fn has_replay(&self) -> bool {
        self.sgr_state == 0 && self.cand_pos < self.cand_len
    }

    /// Flushes any tentative delayed `[<...` candidate for replay on stdin EOF.
    /// Returns `true` if replay bytes are now queued.
    #[inline]
    pub fn on_eof(&mut self) -> bool {
        self.sgr_state = 0;
        self.has_replay()
    }

    #[inline(never)]
    fn pop_cand(&mut self) -> DecodeStep {
        let b = self.cand[(self.cand_pos & 31) as usize];
        self.cand_pos += 1;
        if self.cand_pos == self.cand_len {
            self.cand_pos = 0;
            self.cand_len = 0;
        }
        let ev = if is_ctrl_non_esc(b) {
            ctrl_event(b)
        } else {
            Event::Char(b as char)
        };
        DecodeStep::Emit(ev, 0)
    }

    #[inline]
    pub const fn in_paste(&self) -> bool {
        self.in_paste
    }

    #[inline]
    pub const fn is_paste_tainted(&self) -> bool {
        self.paste_tainted
    }

    #[inline]
    pub fn clear_paste_taint(&mut self) {
        self.paste_tainted = false;
    }

    /// Drops the rest of the current burst (until a 50 ms quiet gap) without losing
    /// paste framing: `\x1b[200~`, even split, still enters paste mode.
    #[inline]
    pub fn set_paste_taint(&mut self) {
        self.paste_tainted = true;
    }

    /// Idle poll timeout in milliseconds when the input buffer is empty:
    /// `50` while `paste_tainted`, `250` while outside paste with an active SGR discard
    /// or tentative delayed `[<...` candidate, `-1` otherwise (never expires during active paste).
    #[inline]
    pub const fn idle_timeout_ms(&self) -> i32 {
        if self.paste_tainted {
            50
        } else if !self.in_paste && self.sgr_state != 0 {
            250
        } else {
            -1
        }
    }

    /// Called only on a genuine `ppoll` `Ok(0)` quiet timeout with an empty input buffer.
    #[inline]
    pub fn on_idle_timeout(&mut self) {
        self.paste_tainted = false;
        if !self.in_paste {
            self.sgr_state = 0;
        }
    }

    /// Returns true if `buf` is a recognized incomplete bracketed-paste framing
    /// prefix that MUST wait cleanly rather than expiring on a short Esc timeout.
    pub fn is_paste_framing_prefix(&self, buf: &[u8]) -> bool {
        let clean = !self.in_paste && !self.paste_tainted;
        buf.len() >= if self.in_paste { 1 } else { 2 }
            && ((!self.in_paste && is_prefix(PASTE_START, buf))
                || (!clean && is_prefix(PASTE_END, buf))
                || (self.after_lonely_esc && is_prefix(PASTE_START_TAIL, buf)))
    }

    /// Returns the poll timeout in milliseconds for an incomplete sequence in `buf`:
    /// - `-1` for recognized paste framing prefixes (never expire!)
    /// - `50` for a lone `\x1b` while tainted or lone `[` immediately after lonely ESC
    /// - `25` for a lone `\x1b` (matching `frn`) and other partial escape / UTF-8 sequences
    #[inline(never)]
    pub fn pending_timeout_ms(&self, buf: &[u8]) -> i32 {
        if self.is_paste_framing_prefix(buf) {
            return -1;
        }
        if buf.len() == 1 {
            if buf[0] == 0x1B {
                return if self.paste_tainted { 50 } else { 25 };
            }
            if self.after_lonely_esc && buf[0] == b'[' {
                return 50;
            }
        }
        25
    }

    /// Decodes the next event from `buf`.
    /// When `final_chunk` is `false`, partial UTF-8, partial ESC/CSI/SS3, or
    /// partial `\x1b[200~` / `\x1b[201~` framing prefixes return `DecodeStep::NeedMore`.
    /// When `final_chunk` is `true` (after timeout), a lone `\x1b` resolves
    /// as `Event::Esc` (while arming `after_lonely_esc` so a delayed `[200~` still
    /// enters bracketed paste safely) and truncated sequences are dropped.
    #[inline(never)]
    pub fn decode(&mut self, buf: &[u8], final_chunk: bool) -> DecodeStep {
        if buf.is_empty() && final_chunk {
            self.sgr_state = 0;
        }
        if self.has_replay() {
            return self.pop_cand();
        }
        if buf.is_empty() {
            return DecodeStep::NeedMore;
        }
        if self.sgr_state != 0 {
            let (st, n) = scan_sgr(self.sgr_state, buf, self.in_paste || self.paste_tainted);
            if st == SGR_DONE {
                self.sgr_state = 0;
                // Keep only intervening non-ESC controls in exact arrival order while dropping SGR bytes.
                let mut kept = 0usize;
                for i in 0..self.cand_len as usize {
                    let c = self.cand[i & 31];
                    if is_ctrl_non_esc(c) {
                        self.cand[kept & 31] = c;
                        kept += 1;
                    }
                }
                self.cand_len = kept as u8;
                return DecodeStep::Emit(Event::None, n);
            }
            if n > 0 {
                let start = self.cand_len as usize;
                if start == 0 || start + n <= self.cand.len() {
                    if start > 0 {
                        if let Some(src) = buf.get(..n) {
                            for (i, &b) in src.iter().enumerate() {
                                self.cand[(start + i) & 31] = b;
                            }
                            self.cand_len = (start + n) as u8;
                        }
                    }
                    self.sgr_state = st;
                    return DecodeStep::Emit(Event::None, n);
                }
            } else {
                let b = buf[0];
                if is_ctrl_non_esc(b) {
                    let ev = ctrl_event(b);
                    let start = self.cand_len as usize;
                    if start == 0 {
                        return DecodeStep::Emit(ev, 1);
                    }
                    if ev == Event::None {
                        return DecodeStep::Emit(Event::None, 1);
                    }
                    if start < self.cand.len() {
                        self.cand[start & 31] = b;
                        self.cand_len = (start + 1) as u8;
                        return DecodeStep::Emit(Event::None, 1);
                    }
                }
            }
            self.sgr_state = 0;
            if self.cand_len > 0 {
                return self.pop_cand();
            }
        }
        if self.in_paste {
            self.after_lonely_esc = false;
            return self.decode_paste(buf, final_chunk);
        }
        if self.after_lonely_esc {
            // Checked before taint so a lone-ESC-split `[200~` still opens paste while tainted.
            if buf.starts_with(PASTE_START_TAIL) {
                self.after_lonely_esc = false;
                self.in_paste = true;
                self.paste_pending_cr = false;
                return DecodeStep::Emit(Event::None, PASTE_START_TAIL.len());
            }
            if !self.paste_tainted && buf.starts_with(b"[<") {
                self.after_lonely_esc = false;
                self.cand[0] = b'[';
                self.cand[1] = b'<';
                self.cand_len = 2;
                self.sgr_state = SGR_START;
                return DecodeStep::Emit(Event::None, 2);
            }
            if !final_chunk && is_prefix(PASTE_START_TAIL, buf) {
                return DecodeStep::NeedMore;
            }
            self.after_lonely_esc = false;
        }
        if self.paste_tainted {
            return self.decode_tainted(buf, final_chunk);
        }

        let b = buf[0];
        match b {
            0x1B => self.decode_escape(buf, final_chunk),
            0x80..=0xFF => self.decode_utf8_event(buf, final_chunk, false),
            0x20..=0x7E => DecodeStep::Emit(Event::Char(b as char), 1),
            _ => DecodeStep::Emit(ctrl_event(b), 1),
        }
    }

    #[inline(never)]
    fn decode_paste(&mut self, buf: &[u8], final_chunk: bool) -> DecodeStep {
        let b = buf[0];
        if b == 0x1B {
            if buf.starts_with(PASTE_END) {
                self.in_paste = false;
                self.paste_tainted = true;
                self.paste_pending_cr = false;
                return DecodeStep::Emit(Event::PasteEnd, PASTE_END.len());
            }
            if buf.len() >= 3 && buf[1] == b'[' && buf[2] == b'<' {
                self.sgr_state = SGR_START;
                return DecodeStep::Emit(Event::None, 3);
            }
            let mut drop_len = 1;
            if is_prefix(PASTE_END, buf) {
                if !final_chunk {
                    return DecodeStep::NeedMore;
                }
                drop_len = buf.len();
            }
            self.paste_pending_cr = false;
            // Any ESC inside bracketed paste that is not the exact end marker
            // (or truncated PASTE_END framing at EOF) is discarded as non-command noise.
            return DecodeStep::Emit(Event::None, drop_len);
        }
        if self.paste_pending_cr {
            self.paste_pending_cr = false;
            if b == b'\n' {
                return DecodeStep::Emit(Event::None, 1);
            }
        }
        if b == b'\r' {
            if buf.len() >= 2 && buf[1] == b'\n' {
                return DecodeStep::Emit(Event::PasteChar('\n'), 2);
            }
            self.paste_pending_cr = true;
            return DecodeStep::Emit(Event::PasteChar('\n'), 1);
        }
        if b == b'\n' || b == b'\t' || (b >= 0x20 && b <= 0x7E) {
            return DecodeStep::Emit(Event::PasteChar(b as char), 1);
        }
        if b < 0x20 || b == 0x7F {
            // Control bytes inside paste (including Ctrl-S/Ctrl-Q) are NEVER commands.
            return DecodeStep::Emit(Event::None, 1);
        }
        self.decode_utf8_event(buf, final_chunk, true)
    }

    /// Post-`PASTE_END` burst suppression: drops trailing bytes and commands in the
    /// same read burst (or paste-taint window) so an in-band spoofed `\x1b[201~`
    /// cannot smuggle commands or actions into normal input handling.
    #[inline(never)]
    fn decode_tainted(&mut self, buf: &[u8], final_chunk: bool) -> DecodeStep {
        let step = match buf[0] {
            0x1B => self.decode_escape(buf, final_chunk),
            0x80..=0xFF => self.decode_utf8_event(buf, final_chunk, false),
            _ => return DecodeStep::Emit(Event::None, 1),
        };
        match step {
            DecodeStep::NeedMore => DecodeStep::NeedMore,
            DecodeStep::Emit(_, n) => DecodeStep::Emit(Event::None, n),
        }
    }

    fn decode_utf8_event(&self, buf: &[u8], final_chunk: bool, paste: bool) -> DecodeStep {
        let need = utf8_lead_len(buf[0]);
        if !final_chunk && buf.len() < need {
            return DecodeStep::NeedMore;
        }
        match decode_utf8(buf) {
            Some((ch, blen)) => {
                if is_forbidden_unicode(ch) {
                    DecodeStep::Emit(Event::None, blen)
                } else if paste {
                    DecodeStep::Emit(Event::PasteChar(ch), blen)
                } else {
                    DecodeStep::Emit(Event::Char(ch), blen)
                }
            }
            None => DecodeStep::Emit(Event::None, 1),
        }
    }

    fn decode_escape(&mut self, buf: &[u8], final_chunk: bool) -> DecodeStep {
        if buf.len() == 1 {
            return if final_chunk {
                self.after_lonely_esc = true;
                DecodeStep::Emit(Event::Esc, 1)
            } else {
                DecodeStep::NeedMore
            };
        }
        match buf[1] {
            0x1B => DecodeStep::Emit(Event::Esc, 1),
            b'[' => self.decode_csi(buf, final_chunk),
            b'O' => {
                if buf.len() < 3 {
                    return if final_chunk {
                        // Never trigger external open (`AltO`) on a delayed/truncated SS3 prefix.
                        DecodeStep::Emit(Event::None, buf.len())
                    } else {
                        DecodeStep::NeedMore
                    };
                }
                DecodeStep::Emit(plain_event(buf[2]), 3)
            }
            b'o' => DecodeStep::Emit(Event::AltO, 2),
            b'h' | b'H' => DecodeStep::Emit(Event::AltH, 2),
            b'r' | b'R' => DecodeStep::Emit(Event::AltR, 2),
            b'-' => DecodeStep::Emit(Event::TreeShrink, 2),
            b'=' => DecodeStep::Emit(Event::TreeWiden, 2),
            0x7F | 0x08 => DecodeStep::Emit(Event::AltBackspace, 2),
            _ => DecodeStep::Emit(Event::None, 2),
        }
    }

    fn decode_csi(&mut self, buf: &[u8], final_chunk: bool) -> DecodeStep {
        let need = if buf.get(2) == Some(&b'[') { 4 } else { 3 };
        if buf.len() < need {
            return if final_chunk {
                DecodeStep::Emit(Event::None, buf.len())
            } else {
                DecodeStep::NeedMore
            };
        }
        // Linux console F1: `\x1b[[A`
        if buf[2] == b'[' {
            return DecodeStep::Emit(
                if buf[3] == b'A' {
                    Event::F1
                } else {
                    Event::None
                },
                4,
            );
        }

        let max_scan = buf.len().min(34);
        let mut end = 2usize;
        while end < max_scan {
            let b = buf[end];
            if b < 0x20 || b >= 0x7F {
                break;
            }
            if b >= 0x40 {
                return DecodeStep::Emit(self.interpret_csi(&buf[2..end], b), end + 1);
            }
            end += 1;
        }
        if end == max_scan && !final_chunk && buf.len() < 34 {
            return DecodeStep::NeedMore;
        }
        if buf[2] == b'<' && buf.get(end) != Some(&0x1B) {
            if let Some(slice) = buf.get(3..end) {
                let (st, n) = scan_sgr(SGR_START, slice, false);
                if n == slice.len() {
                    self.sgr_state = st;
                }
            }
        }
        DecodeStep::Emit(Event::None, end)
    }

    fn interpret_csi(&mut self, params: &[u8], final_b: u8) -> Event {
        if let Some((&b'<', rest)) = params.split_first() {
            return parse_sgr_mouse(rest, final_b);
        }
        let mut p1 = 0u16;
        let mut p2 = 0u16;
        let mut eff_ev = 1u16; // The default event is a key press.
        let mut modifier = false;
        let mut sub = false;
        for &b in params {
            if b == b';' {
                // Fields after the modifier cannot affect the key or paste state.
                if modifier {
                    break;
                }
                modifier = true;
                sub = false;
            } else if b == b':' {
                if modifier {
                    eff_ev = 0;
                    if sub {
                        break; // Multiple event subfields invalidate the event type.
                    }
                }
                sub = true;
            } else if b.is_ascii_digit() {
                let d = (b - b'0') as u16;
                match (modifier, sub) {
                    (false, false) if p1 < 1000 => p1 = p1 * 10 + d,
                    (true, false) if p2 < 1000 => p2 = p2 * 10 + d,
                    (true, true) if eff_ev < 100 => eff_ev = eff_ev * 10 + d,
                    _ => {}
                }
            }
        }
        let modi = if p2 != 0 {
            p2
        } else if !modifier && p1 == 5 {
            5
        } else {
            0
        };
        if final_b == b'~' {
            // The two bracketed-paste markers change decoder state; every other `~` key is a constant.
            if !modifier && (p1 == 200 || p1 == 201) {
                let end = p1 == 201;
                self.in_paste = !end;
                self.paste_tainted |= end;
                self.paste_pending_cr = false;
                return if end { Event::PasteEnd } else { Event::None };
            }
            if eff_ev == 3 {
                return Event::None;
            }
            return tilde_event(p1);
        }
        if eff_ev == 3 {
            return Event::None;
        }
        csi_key_event(final_b, modi, p1, eff_ev)
    }
}

/// Keep modified keys together so CSI and SS3 share the plain-key fallback.
#[inline(never)]
fn csi_key_event(final_b: u8, modi: u16, p1: u16, eff_ev: u16) -> Event {
    if final_b == b'u' {
        // interpret_csi filters releases. Only a press may trigger Alt-O.
        return match (p1, modi, eff_ev) {
            (45, 3, _) => Event::TreeShrink,
            (61, 3, _) => Event::TreeWiden,
            (79 | 111, 3 | 4, 1) => Event::AltO,
            _ => Event::None,
        };
    }
    match (modi, final_b) {
        (2, b'C') => Event::ShiftRight,
        (2, b'D') => Event::ShiftLeft,
        (2, b'F') => Event::ShiftEnd,
        (2, b'H') => Event::ShiftHome,
        (3, b'A') => Event::AltUp,
        (5..=6, b'C' | b'D') => match (modi == 6, final_b == b'C') {
            (false, true) => Event::CtrlRight,
            (false, false) => Event::CtrlLeft,
            (true, true) => Event::TreeWiden,
            (true, false) => Event::TreeShrink,
        },
        _ => plain_event(final_b),
    }
}

/// Parses SGR 1006 mouse parameters (`btn;col;row` after `CSI <`) with final `M` (press/drag/wheel)
/// or `m` (release). Returns 0-based `(col, row)` via saturating_sub(1); drops malformed/unknown input.
#[inline(never)]
fn parse_sgr_mouse(params: &[u8], final_b: u8) -> Event {
    if final_b != b'M' && final_b != b'm' {
        return Event::None;
    }
    let (mut p0, mut p1, mut cur) = (0u16, 0u16, 0u32);
    let mut semi = 0u8;
    let mut has_d = false;
    for &b in params {
        if b == b';' {
            if !has_d || semi >= 2 {
                return Event::None;
            }
            p0 = p1;
            p1 = cur as u16;
            cur = 0;
            semi += 1;
            has_d = false;
        } else if b.is_ascii_digit() {
            cur = cur * 10 + (b - b'0') as u32;
            if cur > u16::MAX as u32 {
                return Event::None;
            }
            has_d = true;
        } else {
            return Event::None;
        }
    }
    if semi != 2 || !has_d || p0 >= 128 {
        return Event::None;
    }
    let base = (p0 as u8) & !0x1C;
    let kind = if final_b == b'M' {
        match base {
            0 => MOUSE_LEFT_DOWN,
            32 => MOUSE_LEFT_DRAG,
            64 => MOUSE_WHEEL_UP,
            65 => MOUSE_WHEEL_DOWN,
            _ => return Event::None,
        }
    } else if base == 0 || base == 32 {
        MOUSE_LEFT_UP
    } else {
        return Event::None;
    };
    Event::Mouse(pack_mouse(
        kind,
        p1.saturating_sub(1),
        (cur as u16).saturating_sub(1),
    ))
}

/// Keep DEL out of the dense C0 key lookup.
#[inline(never)]
fn ctrl_event(b: u8) -> Event {
    if b == 0x7f {
        Event::Backspace
    } else {
        c0_event(b)
    }
}

#[inline(never)]
fn c0_event(b: u8) -> Event {
    match b {
        0x01 => Event::CtrlA,
        0x03 => Event::CtrlC,
        0x08 => Event::Backspace,
        0x09 => Event::Tab,
        0x0A | 0x0D => Event::Enter,
        0x0C => Event::CtrlL,
        0x0E => Event::CtrlN,
        0x11 => Event::CtrlQ,
        0x12 => Event::CtrlR,
        0x13 => Event::CtrlS,
        0x15 => Event::CtrlU,
        0x17 => Event::CtrlW,
        _ => Event::None,
    }
}

/// Unmodified CSI / SS3 final byte.
#[inline(never)]
fn plain_event(final_b: u8) -> Event {
    match final_b {
        b'A' => Event::Up,
        b'B' => Event::Down,
        b'C' => Event::Right,
        b'D' => Event::Left,
        b'F' => Event::End,
        b'H' => Event::Home,
        b'P' => Event::F1,
        b'Q' => Event::F2,
        _ => Event::None,
    }
}

/// `CSI <n> ~` keys other than the paste markers.
fn tilde_event(n: u16) -> Event {
    match n {
        1 | 7 => Event::Home,
        3 => Event::Delete,
        4 | 8 => Event::End,
        5 => Event::PgUp,
        6 => Event::PgDn,
        11 => Event::F1,
        12 => Event::F2,
        _ => Event::None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_all(mut data: &[u8]) -> Vec<Event> {
        let mut dec = InputDecoder::new();
        let mut out = Vec::new();
        while !data.is_empty() {
            match dec.decode(data, true) {
                DecodeStep::Emit(ev, n) => {
                    assert!(n > 0);
                    if ev != Event::None {
                        out.push(ev);
                    }
                    data = &data[n..];
                }
                DecodeStep::NeedMore => break,
            }
        }
        out
    }

    #[test]
    fn control_bytes_and_single_byte_decoding() {
        for b in 0..=u8::MAX {
            let ctrl = match b {
                0x01 => Event::CtrlA,
                0x03 => Event::CtrlC,
                0x08 | 0x7f => Event::Backspace,
                0x09 => Event::Tab,
                0x0a | 0x0d => Event::Enter,
                0x0c => Event::CtrlL,
                0x0e => Event::CtrlN,
                0x11 => Event::CtrlQ,
                0x12 => Event::CtrlR,
                0x13 => Event::CtrlS,
                0x15 => Event::CtrlU,
                0x17 => Event::CtrlW,
                _ => Event::None,
            };
            assert_eq!(ctrl_event(b), ctrl, "control {b:#x}");
            let expected = match b {
                0x1b => Event::Esc,
                0x20..=0x7e => Event::Char(char::from(b)),
                _ => ctrl,
            };
            assert_eq!(
                InputDecoder::new().decode(&[b], true),
                DecodeStep::Emit(expected, 1),
                "byte {b:#x}"
            );

            let mut decoder = InputDecoder::new();
            assert_eq!(
                decoder.decode(PASTE_START, true),
                DecodeStep::Emit(Event::None, PASTE_START.len())
            );
            let pasted = match b {
                b'\r' | b'\n' => Event::PasteChar('\n'),
                b'\t' | 0x20..=0x7e => Event::PasteChar(char::from(b)),
                _ => Event::None,
            };
            assert_eq!(
                decoder.decode(&[b], true),
                DecodeStep::Emit(pasted, 1),
                "paste {b:#x}"
            );
            assert_eq!(
                decoder.decode(PASTE_END, true),
                DecodeStep::Emit(Event::PasteEnd, PASTE_END.len())
            );
            assert_eq!(
                decoder.decode(&[b], true),
                DecodeStep::Emit(Event::None, 1),
                "after paste {b:#x}"
            );
        }
    }

    #[test]
    fn ss3_and_csi_key_mappings() {
        for b in 0..=u8::MAX {
            let plain = match b {
                b'A' => Event::Up,
                b'B' => Event::Down,
                b'C' => Event::Right,
                b'D' => Event::Left,
                b'F' => Event::End,
                b'H' => Event::Home,
                b'P' => Event::F1,
                b'Q' => Event::F2,
                _ => Event::None,
            };
            assert_eq!(
                InputDecoder::new().decode(&[0x1b, b'O', b], true),
                DecodeStep::Emit(plain, 3),
                "SS3 {b:#x}"
            );
            let consumed = if (0x20..=0x7e).contains(&b) { 3 } else { 2 };
            assert_eq!(
                InputDecoder::new().decode(&[0x1b, b'[', b], true),
                DecodeStep::Emit(plain, consumed),
                "CSI {b:#x}"
            );
            for modi in 0..=u16::MAX {
                let expected = match (modi, b) {
                    (2, b'C') => Event::ShiftRight,
                    (2, b'D') => Event::ShiftLeft,
                    (2, b'F') => Event::ShiftEnd,
                    (2, b'H') => Event::ShiftHome,
                    (3, b'A') => Event::AltUp,
                    (5, b'C') => Event::CtrlRight,
                    (5, b'D') => Event::CtrlLeft,
                    (6, b'C') => Event::TreeWiden,
                    (6, b'D') => Event::TreeShrink,
                    _ => plain,
                };
                assert_eq!(csi_key_event(b, modi, 1, 1), expected, "CSI {modi} {b:#x}");
            }
        }
    }

    #[test]
    fn csi_u_modifiers_and_event_types() {
        assert!(decode_all(b"\x1b[45;3:3u\x1b[61;3:3u\x1b[111;3:3u").is_empty());
        for key in 0..=u16::MAX {
            for modi in [0, 1, 2, 3, 4, 5, 6, u16::MAX] {
                for ty in [0, 1, 2, 4, u16::MAX] {
                    let expected =
                        if (modi == 3 || modi == 4) && (key == 111 || key == 79) && ty == 1 {
                            Event::AltO
                        } else if modi == 3 && key == 45 {
                            Event::TreeShrink
                        } else if modi == 3 && key == 61 {
                            Event::TreeWiden
                        } else {
                            Event::None
                        };
                    assert_eq!(
                        csi_key_event(b'u', modi, key, ty),
                        expected,
                        "{key};{modi}:{ty}u"
                    );
                }
            }
        }
    }

    #[test]
    fn navigation_steps_preserve_direction_and_ignore_other_keys() {
        for page in [0, 1, 29, isize::MAX] {
            assert_eq!(Event::Up.nav_delta(page), -1);
            assert_eq!(Event::Down.nav_delta(page), 1);
            assert_eq!(Event::PgUp.nav_delta(page), -page);
            assert_eq!(Event::PgDn.nav_delta(page), page);
            assert_eq!(Event::Enter.nav_delta(page), 0);
            assert_eq!(Event::Char('x').nav_delta(page), 0);
        }
    }

    #[test]
    fn decodes_navigation_ctrl_and_f1_variants() {
        let seq = b"\x1b[A\x1b[B\x1b[C\x1b[D\x1b[1;5D\x1b[1;5C\x1bOP\x1b[11~\x1b[[A\x1b[3~\x13\x11\x12\
                    \x1bOQ\x1b[12~\x1b[1;2Q\x1b[1;2C\x1b[1;2D\x1b[1;2H\x1b[1;2F\x1b[1;3A\x1bh\x1br\x1b\x7f\x01\x0c\x0e\x17";
        let events = decode_all(seq);
        assert_eq!(
            events,
            vec![
                Event::Up,
                Event::Down,
                Event::Right,
                Event::Left,
                Event::CtrlLeft,
                Event::CtrlRight,
                Event::F1,
                Event::F1,
                Event::F1,
                Event::Delete,
                Event::CtrlS,
                Event::CtrlQ,
                Event::CtrlR,
                Event::F2,
                Event::F2,
                Event::F2,
                Event::ShiftRight,
                Event::ShiftLeft,
                Event::ShiftHome,
                Event::ShiftEnd,
                Event::AltUp,
                Event::AltH,
                Event::AltR,
                Event::AltBackspace,
                Event::CtrlA,
                Event::CtrlL,
                Event::CtrlN,
                Event::CtrlW,
            ]
        );
    }

    #[test]
    fn bracketed_paste_treats_embedded_and_trailing_burst_controls_as_non_commands() {
        let stream = "\x1b[200~abc\x0c\x0e\x13\x11\x1bOQ\x1b[31m\r\ndef\u{202E}\u{200B}!\x1b[201~\x0c\x0e\x13\x11\x1bOQ\x1b[A\x1b[201~".as_bytes();
        let events = decode_all(stream);
        // Neither embedded controls NOR trailing same-burst controls after in-band \x1b[201~ may execute!
        for forbidden in [
            Event::CtrlS,
            Event::CtrlQ,
            Event::CtrlL,
            Event::CtrlN,
            Event::F2,
            Event::Up,
        ] {
            assert!(
                !events.contains(&forbidden),
                "forbidden event {forbidden:?} leaked from paste"
            );
        }
        let paste_end_pos = events.iter().position(|&e| e == Event::PasteEnd).unwrap();
        assert_eq!(paste_end_pos, events.len() - 1);

        let pasted: String = events[..paste_end_pos]
            .iter()
            .filter_map(|e| match e {
                Event::PasteChar(c) => Some(*c),
                _ => None,
            })
            .collect();
        assert_eq!(pasted, "abcOQ[31m\ndef!");
    }

    #[test]
    fn split_paste_opener_preserved_and_commands_resume_after_taint_cleared() {
        let mut dec = InputDecoder::new();
        // Lone ESC is NOT a paste framing prefix (so normal Esc key resolves on timeout).
        assert!(!dec.is_paste_framing_prefix(b"\x1b"));
        assert_eq!(dec.decode(b"\x1b", false), DecodeStep::NeedMore);
        assert_eq!(dec.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));

        // Partial \x1b[200~ opener prefixes MUST be recognized as paste framing prefixes.
        for prefix in [b"\x1b[".as_slice(), b"\x1b[2", b"\x1b[20", b"\x1b[200"] {
            assert!(dec.is_paste_framing_prefix(prefix));
            assert_eq!(dec.decode(prefix, false), DecodeStep::NeedMore);
        }

        // Once completed, enters paste and drops embedded & trailing burst commands.
        assert_eq!(
            dec.decode(b"\x1b[200~hi\x1b[20", false),
            DecodeStep::Emit(Event::None, 6)
        );
        assert!(dec.in_paste());
        assert!(dec.is_paste_framing_prefix(b"\x1b[20"));
        assert_eq!(dec.decode(b"\x1b[20", false), DecodeStep::NeedMore);
        assert_eq!(
            dec.decode(b"\x1b[201~\x11", false),
            DecodeStep::Emit(Event::PasteEnd, 6)
        );
        assert!(!dec.in_paste());
        assert!(dec.is_paste_tainted());
        // Trailing Ctrl-Q in same burst is suppressed!
        assert_eq!(dec.decode(b"\x11", false), DecodeStep::Emit(Event::None, 1));

        // Once the paste-taint window drains idle, normal commands work again.
        dec.clear_paste_taint();
        assert_eq!(
            dec.decode(b"\x11", false),
            DecodeStep::Emit(Event::CtrlQ, 1)
        );
    }

    #[test]
    fn lone_esc_split_before_paste_opener_and_multi_read_queued_burst_stay_safe() {
        let mut dec = InputDecoder::new();
        // Lone ESC gets a 25ms timeout; even if it expires into Esc, delayed `[200~` enters paste!
        assert_eq!(dec.pending_timeout_ms(b"\x1b"), 25);
        assert_eq!(dec.decode(b"\x1b", false), DecodeStep::NeedMore);
        assert_eq!(dec.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));

        // Delayed tail arrives split across reads (`[20` then `0~`):
        assert_eq!(dec.pending_timeout_ms(b"["), 50);
        assert_eq!(dec.pending_timeout_ms(b"[20"), -1);
        assert_eq!(dec.decode(b"[20", false), DecodeStep::NeedMore);
        assert_eq!(
            dec.decode(b"[200~", false),
            DecodeStep::Emit(Event::None, 5)
        );
        assert!(dec.in_paste());

        // Controls inside paste are dropped; end marker arms paste_tainted
        assert_eq!(dec.decode(b"\x13", false), DecodeStep::Emit(Event::None, 1));
        assert_eq!(dec.decode(b"\x11", false), DecodeStep::Emit(Event::None, 1));
        assert_eq!(
            dec.decode(b"\x1b[201~", false),
            DecodeStep::Emit(Event::PasteEnd, 6)
        );
        assert!(dec.is_paste_tainted());

        // Subsequent queued read bursts stay suppressed until clear_paste_taint() on idle drain
        for chunk in [b"\x13".as_slice(), b"\x11", b"\x1b[A", b"\x1b[201~", b"x"] {
            assert_eq!(
                dec.decode(chunk, false),
                DecodeStep::Emit(Event::None, chunk.len())
            );
        }
        assert!(dec.is_paste_tainted());

        // Physical Esc followed by ordinary `[` then timeout still produces '['
        let mut dec2 = InputDecoder::new();
        assert_eq!(dec2.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(dec2.decode(b"[", false), DecodeStep::NeedMore);
        assert_eq!(
            dec2.decode(b"[", true),
            DecodeStep::Emit(Event::Char('['), 1)
        );
    }

    #[test]
    fn split_read_bracketed_paste_crlf_collapses_to_single_lf() {
        let mut dec = InputDecoder::new();
        let chunks: &[&[u8]] = &[
            b"\x1b[200~a\r",
            b"\nb\r",
            b"\r\nc\r",
            b"\n\nd\r",
            b"\x1b[201~",
        ];
        let mut pasted = String::new();
        let mut ended = false;
        for &(mut c) in chunks {
            while !c.is_empty() {
                match dec.decode(c, false) {
                    DecodeStep::Emit(Event::PasteChar(ch), n) => {
                        pasted.push(ch);
                        c = &c[n..];
                    }
                    DecodeStep::Emit(Event::PasteEnd, n) => {
                        ended = true;
                        c = &c[n..];
                    }
                    DecodeStep::Emit(_, n) => c = &c[n..],
                    DecodeStep::NeedMore => panic!("unexpected NeedMore"),
                }
            }
        }
        assert!(ended);
        // a\r\nb\r\r\nc\r\n\nd\r -> "a\nb\n\nc\n\nd\n"
        assert_eq!(pasted, "a\nb\n\nc\n\nd\n");
    }

    #[test]
    fn decodes_ctrl_c_and_alt_o_without_breaking_ss3_or_paste() {
        let mut dec = InputDecoder::new();
        assert_eq!(
            dec.decode(b"\x03", false),
            DecodeStep::Emit(Event::CtrlC, 1)
        );
        assert_eq!(
            dec.decode(b"\x1bo", false),
            DecodeStep::Emit(Event::AltO, 2)
        );
        // Split SS3 F1 (`\x1bO` + `P`) waits on non-final chunk and still emits F1;
        // Delayed/truncated `\x1bO` MUST emit None (never AltO!), while CSI-u
        // `\x1b[111;3u` and `\x1b[79;3u` unambiguously emit AltO!
        assert_eq!(dec.decode(b"\x1bO", false), DecodeStep::NeedMore);
        assert_eq!(dec.decode(b"\x1bOP", false), DecodeStep::Emit(Event::F1, 3));
        assert_eq!(dec.decode(b"\x1bO", true), DecodeStep::Emit(Event::None, 2));
        assert_eq!(
            dec.decode(b"\x1b[111;3u", false),
            DecodeStep::Emit(Event::AltO, 8)
        );
        assert_eq!(
            dec.decode(b"\x1b[79;3u", false),
            DecodeStep::Emit(Event::AltO, 7)
        );
        assert_eq!(
            dec.decode(b"\x1b[111:79;4u", false),
            DecodeStep::Emit(Event::AltO, 11)
        );
        // CSI-u event types — press (:1) emits AltO; repeat (:2), release (:3),
        // and malformed empty event type (:) MUST NOT launch a second opener!
        assert_eq!(
            dec.decode(b"\x1b[111;3:1u", false),
            DecodeStep::Emit(Event::AltO, 10)
        );
        assert_eq!(
            dec.decode(b"\x1b[111:79;4:1u", false),
            DecodeStep::Emit(Event::AltO, 13)
        );
        assert_eq!(
            dec.decode(b"\x1b[111;3:2u", false),
            DecodeStep::Emit(Event::None, 10)
        );
        assert_eq!(
            dec.decode(b"\x1b[111;3:3u", false),
            DecodeStep::Emit(Event::None, 10)
        );
        assert_eq!(
            dec.decode(b"\x1b[79;3:3u", false),
            DecodeStep::Emit(Event::None, 9)
        );
        assert_eq!(
            dec.decode(b"\x1b[111:79;4:3u", false),
            DecodeStep::Emit(Event::None, 13)
        );
        assert_eq!(
            dec.decode(b"\x1b[111;3:u", false),
            DecodeStep::Emit(Event::None, 9)
        );
        assert_eq!(
            dec.decode(b"\x1b[1;3:3A", false),
            DecodeStep::Emit(Event::None, 8)
        );
        assert_eq!(
            dec.decode(b"\x1b[3;1:3~", false),
            DecodeStep::Emit(Event::None, 8)
        );
        // Both Ctrl-C and Alt-O are suppressed inside bracketed paste.
        assert_eq!(
            dec.decode(b"\x1b[200~", false),
            DecodeStep::Emit(Event::None, 6)
        );
        assert_eq!(dec.decode(b"\x03", false), DecodeStep::Emit(Event::None, 1));
        assert_eq!(
            dec.decode(b"\x1bo", false),
            DecodeStep::Emit(Event::None, 1)
        );
        assert_eq!(
            dec.decode(b"\x1b[201~", false),
            DecodeStep::Emit(Event::PasteEnd, 6)
        );
    }

    #[test]
    fn decodes_sgr_mouse_and_divider_resize_and_drops_malformed() {
        // SGR 1006 press, drag, release, wheel up/down (1-based -> 0-based saturating_sub(1))
        let seq = b"\x1b[<0;1;1M\x1b[<32;31;6M\x1b[<0;45;6m\x1b[<64;10;5M\x1b[<65;60;12M\
                    \x1b[<16;5;3M\x1b[<32;5;3m\x1b[<0;0;0M\x1b[<0;20000;19000M";
        let events = decode_all(seq);
        assert_eq!(
            events,
            vec![
                Event::Mouse(pack_mouse(MOUSE_LEFT_DOWN, 0, 0)),
                Event::Mouse(pack_mouse(MOUSE_LEFT_DRAG, 30, 5)),
                Event::Mouse(pack_mouse(MOUSE_LEFT_UP, 44, 5)),
                Event::Mouse(pack_mouse(MOUSE_WHEEL_UP, 9, 4)),
                Event::Mouse(pack_mouse(MOUSE_WHEEL_DOWN, 59, 11)),
                Event::Mouse(pack_mouse(MOUSE_LEFT_DOWN, 4, 2)),
                Event::Mouse(pack_mouse(MOUSE_LEFT_UP, 4, 2)),
                Event::Mouse(pack_mouse(MOUSE_LEFT_DOWN, 0, 0)),
                Event::Mouse(pack_mouse(MOUSE_LEFT_DOWN, 0x3FFF, 0x3FFF)),
            ]
        );
        assert_eq!(
            unpack_mouse(pack_mouse(MOUSE_LEFT_DRAG, 30, 5)),
            (MOUSE_LEFT_DRAG, 30, 5)
        );

        // Unknown buttons (middle, right, hover 35, horizontal wheel 66/67, extra 128, wheel release)
        // and malformed SGR syntax MUST be ignored cleanly without stalling or mis-dispatching.
        for bad in [
            b"\x1b[<1;5;5M".as_slice(),
            b"\x1b[<2;5;5M",
            b"\x1b[<35;5;5M",
            b"\x1b[<66;5;5M",
            b"\x1b[<67;5;5M",
            b"\x1b[<128;5;5M",
            b"\x1b[<64;5;5m",
            b"\x1b[<2;5;5m",
            b"\x1b[<;5;5M",
            b"\x1b[<0;5M",
            b"\x1b[<0;5;5;1M",
            b"\x1b[<0;99999;5M",
            b"\x1b[<0;1:2;5M",
            b"\x1b[<0;1?2;5M",
            b"\x1b[<0;5;5x",
            b"\x1b[<200~",
            b"\x1b[<A",
        ] {
            let mut dec = InputDecoder::new();
            assert_eq!(
                dec.decode(bad, false),
                DecodeStep::Emit(Event::None, bad.len()),
                "bad SGR seq {bad:?} was not dropped cleanly"
            );
            assert!(!dec.in_paste());
        }
        // Letter inside SGR params terminates CSI at the final byte ('a') cleanly as Event::None
        let mut dec_alpha = InputDecoder::new();
        assert_eq!(
            dec_alpha.decode(b"\x1b[<0;abc;5M", false),
            DecodeStep::Emit(Event::None, 6)
        );

        // Truncated SGR mouse waits on non-final chunk, drops cleanly on final timeout,
        // and enters discard_sgr so trailing suffix bytes never leak as normal keys!
        let mut dec = InputDecoder::new();
        assert_eq!(dec.decode(b"\x1b[<0;10;", false), DecodeStep::NeedMore);
        assert_eq!(
            dec.decode(b"\x1b[<0;10;", true),
            DecodeStep::Emit(Event::None, 8)
        );
        assert_eq!(dec.decode(b"20Mz", false), DecodeStep::Emit(Event::None, 3));
        assert_eq!(
            dec.decode(b"z", false),
            DecodeStep::Emit(Event::Char('z'), 1)
        );

        // Keyboard divider resize: Alt-- / Alt-=, Ctrl-Shift-Left/Right, CSI-u (press/repeat only)
        let resize_seq =
            b"\x1b-\x1b=\x1b[1;6D\x1b[1;6C\x1b[45;3u\x1b[61;3u\x1b[45;3:3u\x1b[61;3:3u";
        assert_eq!(
            decode_all(resize_seq),
            vec![
                Event::TreeShrink,
                Event::TreeWiden,
                Event::TreeShrink,
                Event::TreeWiden,
                Event::TreeShrink,
                Event::TreeWiden,
            ]
        );
    }

    #[test]
    fn overlong_and_delayed_sgr_discard_without_leaking_keys() {
        // 1. Overlong (> 34 B) SGR mouse report discards entire tail until CSI final byte.
        let mut over = Vec::from(b"\x1b[<".as_slice());
        over.extend_from_slice(&[b'0'; 50]);
        over.extend_from_slice(b";50;20Mabc");
        assert_eq!(
            decode_all(&over),
            vec![Event::Char('a'), Event::Char('b'), Event::Char('c')]
        );

        // 2. Delayed/timeout split SGR report across multiple follow-up chunks drops all suffix bytes.
        let mut dec = InputDecoder::new();
        assert_eq!(dec.decode(b"\x1b[<0;1", false), DecodeStep::NeedMore);
        assert_eq!(
            dec.decode(b"\x1b[<0;1", true),
            DecodeStep::Emit(Event::None, 6)
        );
        assert_eq!(dec.decode(b"0;", false), DecodeStep::Emit(Event::None, 2));
        assert_eq!(dec.decode(b"20", false), DecodeStep::Emit(Event::None, 2));
        assert_eq!(dec.decode(b"Mx", false), DecodeStep::Emit(Event::None, 1));
        assert_eq!(
            dec.decode(b"x", false),
            DecodeStep::Emit(Event::Char('x'), 1)
        );

        // 3. Delayed/timeout SGR report interrupted by a fresh ESC sequence recovers cleanly.
        let mut dec2 = InputDecoder::new();
        assert_eq!(
            dec2.decode(b"\x1b[<0;10", true),
            DecodeStep::Emit(Event::None, 7)
        );
        assert_eq!(
            dec2.decode(b";20\x1b[A", false),
            DecodeStep::Emit(Event::None, 3)
        );
        assert_eq!(
            dec2.decode(b"\x1b[A", false),
            DecodeStep::Emit(Event::Up, 3)
        );

        // 4. Fresh ESC immediately after timed-out `\x1b[<` prefix decodes immediately.
        let mut dec3 = InputDecoder::new();
        assert_eq!(
            dec3.decode(b"\x1b[<", true),
            DecodeStep::Emit(Event::None, 3)
        );
        assert_eq!(
            dec3.decode(b"\x1b[B", false),
            DecodeStep::Emit(Event::Down, 3)
        );

        // 5. Truncated SGR interrupted by fresh ESC within 34 B drops prefix and decodes fresh ESC.
        assert_eq!(decode_all(b"\x1b[<0;10\x1b[C"), vec![Event::Right]);

        // 6. Unterminated discard_sgr NEVER swallows Ctrl-Q/Tab,
        // AND keeps discard_sgr armed across control bytes so trailing report suffix (`5M`) NEVER leaks!
        let mut dec4 = InputDecoder::new();
        assert_eq!(
            dec4.decode(b"\x1b[<0;10;", true),
            DecodeStep::Emit(Event::None, 8)
        );
        assert_eq!(
            dec4.decode(b"\x11", false),
            DecodeStep::Emit(Event::CtrlQ, 1)
        );
        // Complete the discarded SGR with valid row digits + M, then test Tab + 5M + Z
        assert_eq!(dec4.decode(b"5M", false), DecodeStep::Emit(Event::None, 2));
        assert_eq!(
            dec4.decode(b"\x1b[<0;10;", true),
            DecodeStep::Emit(Event::None, 8)
        );
        assert_eq!(
            dec4.decode(b"\t5MZ", false),
            DecodeStep::Emit(Event::Tab, 1)
        );
        assert_eq!(dec4.decode(b"5MZ", false), DecodeStep::Emit(Event::None, 2));
        assert_eq!(
            dec4.decode(b"Z", false),
            DecodeStep::Emit(Event::Char('Z'), 1)
        );
        // Suffix bytes before Ctrl-Q + single-chunk `\x1b[<0;10;\t5MZ` + `\x1b[<0;10;\x11`
        assert_eq!(
            dec4.decode(b"\x1b[<0;10", true),
            DecodeStep::Emit(Event::None, 7)
        );
        assert_eq!(
            dec4.decode(b";5\x11", false),
            DecodeStep::Emit(Event::None, 2)
        );
        assert_eq!(
            dec4.decode(b"\x11", false),
            DecodeStep::Emit(Event::CtrlQ, 1)
        );
        assert_eq!(dec4.decode(b"M", false), DecodeStep::Emit(Event::None, 1));
        assert_eq!(decode_all(b"\x1b[<0;10;\x11"), vec![Event::CtrlQ]);
        assert_eq!(
            decode_all(b"\x1b[<0;10;\t5MZ"),
            vec![Event::Tab, Event::Char('Z')]
        );
        assert_eq!(decode_all(b"\x1b[<0;10;\x075MZ"), vec![Event::Char('Z')]);

        // 7. Delayed valid SGR `[<d;d;d[Mm]` after timed-out lone ESC
        // is discarded cleanly, while ordinary text like `[<tag>]` passes through completely intact!
        let mut dec5 = InputDecoder::new();
        assert_eq!(dec5.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        let mut tail = b"[<0;10;5Mx".as_slice();
        let mut got = Vec::new();
        while !tail.is_empty() {
            match dec5.decode(tail, false) {
                DecodeStep::Emit(ev, n) => {
                    if ev != Event::None {
                        got.push(ev);
                    }
                    tail = &tail[n..];
                }
                DecodeStep::NeedMore => panic!("unexpected NeedMore"),
            }
        }
        assert_eq!(got, vec![Event::Char('x')]);

        // Split delayed `[` then `<0;10;` then `5My` after timed-out lone ESC is also discarded.
        let mut dec6 = InputDecoder::new();
        assert_eq!(dec6.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(dec6.decode(b"[", false), DecodeStep::NeedMore);
        assert_eq!(
            dec6.decode(b"[<0;10;", false),
            DecodeStep::Emit(Event::None, 2)
        );
        assert_eq!(
            dec6.decode(b"0;10;", false),
            DecodeStep::Emit(Event::None, 5)
        );
        assert_eq!(dec6.decode(b"5My", false), DecodeStep::Emit(Event::None, 2));
        assert_eq!(
            dec6.decode(b"y", false),
            DecodeStep::Emit(Event::Char('y'), 1)
        );

        // Esc (timeout) followed by ordinary `[<tag>]` MUST NOT drop any character.
        let mut dec7 = InputDecoder::new();
        assert_eq!(dec7.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        let mut tag_rem = b"[<tag>]".as_slice();
        let mut tag_str = String::new();
        while !tag_rem.is_empty() || dec7.has_replay() {
            match dec7.decode(tag_rem, false) {
                DecodeStep::Emit(Event::Char(c), n) => {
                    tag_str.push(c);
                    tag_rem = &tag_rem[n..];
                }
                DecodeStep::Emit(Event::None, n) => tag_rem = &tag_rem[n..],
                other => panic!("unexpected decode for Esc + [<tag>]: {other:?}"),
            }
        }
        assert_eq!(tag_str, "[<tag>]");

        // Esc (timeout) followed by split `[` + `<` + `t` ALSO preserves every character via replay!
        let mut dec8 = InputDecoder::new();
        assert_eq!(dec8.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(dec8.decode(b"[", false), DecodeStep::NeedMore);
        assert_eq!(dec8.decode(b"[<", false), DecodeStep::Emit(Event::None, 2));
        assert_eq!(dec8.idle_timeout_ms(), 250);
        assert_eq!(
            dec8.decode(b"t", false),
            DecodeStep::Emit(Event::Char('['), 0)
        );
        assert_eq!(
            dec8.decode(b"t", false),
            DecodeStep::Emit(Event::Char('<'), 0)
        );
        assert_eq!(
            dec8.decode(b"t", false),
            DecodeStep::Emit(Event::Char('t'), 1)
        );

        // Esc (timeout) followed by `[<` stays tentative across short pause, then replays `[` and `<` on 250 ms idle expiry!
        let mut dec9 = InputDecoder::new();
        assert_eq!(dec9.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(dec9.decode(b"[<", false), DecodeStep::Emit(Event::None, 2));
        assert_eq!(dec9.idle_timeout_ms(), 250);
        dec9.on_idle_timeout();
        assert!(dec9.has_replay());
        assert_eq!(
            dec9.decode(b"", false),
            DecodeStep::Emit(Event::Char('['), 0)
        );
        assert_eq!(
            dec9.decode(b"", false),
            DecodeStep::Emit(Event::Char('<'), 0)
        );
        assert!(!dec9.has_replay());

        // Normal typing of `[<` WITHOUT preceding lone ESC remains ordinary characters.
        assert_eq!(decode_all(b"[<"), vec![Event::Char('['), Event::Char('<')]);
    }

    #[test]
    fn paste_crlf_preserved_across_sgr_and_unterminated_sgr_stays_safe_in_paste() {
        // SGR mouse report between CR and LF inside paste must NOT
        // split CRLF, and control bytes (`\x07`, `\x11`) inside a discarded SGR report must NOT
        // clear discard_sgr or let trailing `5M` enter the editor!
        let single =
            b"\x1b[200~a\r\x1b[<0;1;1M\nb\r\x1b[<0;10;\x075M\nc\x1b[<0;10;\x115Md\x1b[201~";
        let events = decode_all(single);
        let pasted: String = events
            .iter()
            .filter_map(|e| match e {
                Event::PasteChar(c) => Some(*c),
                _ => None,
            })
            .collect();
        assert_eq!(pasted, "a\nb\ncd");

        // Split across reads right between CR, ESC, '[', '<', control byte, `5M`, and LF
        let mut dec = InputDecoder::new();
        let chunks: &[&[u8]] = &[
            b"\x1b[200~a\r",
            b"\x1b",
            b"[",
            b"<0;1;",
            b"1M",
            b"\nb\x1b[<0;10;",
            b"\x07", // BEL inside discarded SGR in paste MUST stay in discard_sgr!
            b"5Mc\x1b[<0;10;",
            b"\x11", // Ctrl-Q inside discarded SGR in paste MUST be dropped AND stay in discard_sgr!
            b"5Md\x1b[201~",
        ];
        let mut buf = Vec::new();
        let mut out = String::new();
        let mut saw_end = false;
        for &c in chunks {
            buf.extend_from_slice(c);
            while !buf.is_empty() {
                match dec.decode(&buf, false) {
                    DecodeStep::Emit(Event::PasteChar(ch), n) => {
                        out.push(ch);
                        buf.drain(..n);
                    }
                    DecodeStep::Emit(Event::PasteEnd, n) => {
                        saw_end = true;
                        buf.drain(..n);
                    }
                    DecodeStep::Emit(Event::None, n) => {
                        buf.drain(..n);
                    }
                    DecodeStep::Emit(ev, _) => panic!("unexpected event in paste: {ev:?}"),
                    DecodeStep::NeedMore => break,
                }
            }
        }
        assert!(buf.is_empty() && saw_end);
        assert_eq!(out, "a\nbcd");
        // And while paste_tainted, unterminated SGR + Ctrl-Q MUST STILL drop Ctrl-Q + suffix safely!
        assert!(dec.is_paste_tainted());
        assert_eq!(
            dec.decode(b"\x1b[<0;10;", true),
            DecodeStep::Emit(Event::None, 8)
        );
        assert_eq!(
            dec.decode(b"\x115M", false),
            DecodeStep::Emit(Event::None, 3)
        );
    }

    #[test]
    fn paste_and_paste_taint_drop_all_mouse_events() {
        let mut dec = InputDecoder::new();
        // Enter paste, send complete + overlong SGR mouse reports surrounded by pasted text.
        // MUST emit zero Event::Mouse AND zero leaked PasteChar from mouse framing!
        assert_eq!(
            dec.decode(b"\x1b[200~", false),
            DecodeStep::Emit(Event::None, 6)
        );
        let mut inner = Vec::from(b"A\x1b[<0;10;5M\x1b[<32;20;5M\x1b[<0;20;5m\x1b[<".as_slice());
        inner.extend_from_slice(&[b'0'; 45]);
        inner.extend_from_slice(b";99;88MB");
        let mut rem = inner.as_slice();
        let mut pasted = String::new();
        while !rem.is_empty() {
            match dec.decode(rem, false) {
                DecodeStep::Emit(Event::PasteChar(c), n) => {
                    pasted.push(c);
                    rem = &rem[n..];
                }
                DecodeStep::Emit(Event::None, n) => rem = &rem[n..],
                DecodeStep::Emit(ev, _) => panic!("unexpected event inside paste: {ev:?}"),
                DecodeStep::NeedMore => panic!("unexpected NeedMore inside paste"),
            }
        }
        assert_eq!(pasted, "AB", "SGR mouse bytes leaked into PasteChar!");

        // Split-across-reads SGR mouse report inside paste + unterminated SGR before PASTE_END.
        let chunks: &[&[u8]] = &[
            b"C\x1b",
            b"[",
            b"<0;1",
            b"0;5",
            b"MD\x1b[<0;9",
            b"\x1b[201~",
        ];
        let mut buf = Vec::new();
        let mut saw_end = false;
        for &c in chunks {
            buf.extend_from_slice(c);
            while !buf.is_empty() {
                match dec.decode(&buf, false) {
                    DecodeStep::Emit(Event::PasteChar(ch), n) => {
                        pasted.push(ch);
                        buf.drain(..n);
                    }
                    DecodeStep::Emit(Event::PasteEnd, n) => {
                        saw_end = true;
                        buf.drain(..n);
                    }
                    DecodeStep::Emit(Event::None, n) => {
                        buf.drain(..n);
                    }
                    DecodeStep::Emit(ev, _) => panic!("unexpected split-paste event: {ev:?}"),
                    DecodeStep::NeedMore => break,
                }
            }
        }
        assert!(
            buf.is_empty() && saw_end,
            "paste did not terminate cleanly after split SGR"
        );
        assert_eq!(
            pasted, "ABCD",
            "split SGR mouse leaked PasteChar inside paste!"
        );
        assert!(dec.is_paste_tainted());

        // Same-burst and follow-up queued mouse events while paste_tainted MUST be dropped!
        for seq in [
            b"\x1b[<0;10;5M".as_slice(),
            b"\x1b[<32;20;5M",
            b"\x1b[<0;20;5m",
            b"\x1b[<64;10;5M",
            b"\x1b[<65;10;5M",
        ] {
            assert_eq!(
                dec.decode(seq, false),
                DecodeStep::Emit(Event::None, seq.len())
            );
        }
        // Split SGR mouse arriving while paste_tainted waits cleanly then drops without firing
        assert_eq!(dec.decode(b"\x1b[<0;1", false), DecodeStep::NeedMore);
        assert_eq!(
            dec.decode(b"\x1b[<0;10;5M", false),
            DecodeStep::Emit(Event::None, 10)
        );
        assert!(dec.is_paste_tainted());

        // Once paste taint drains idle, mouse events decode normally again
        dec.clear_paste_taint();
        assert_eq!(
            dec.decode(b"\x1b[<0;10;5M", false),
            DecodeStep::Emit(Event::Mouse(pack_mouse(MOUSE_LEFT_DOWN, 9, 4)), 10)
        );
    }

    #[test]
    fn delayed_multichunk_sgr_exact_grammar_and_idle_expiry() {
        fn drain_with(dec: &mut InputDecoder, mut data: &[u8], final_chunk: bool) -> Vec<Event> {
            let mut out = Vec::new();
            while !data.is_empty() || dec.has_replay() {
                match dec.decode(data, final_chunk) {
                    DecodeStep::Emit(ev, n) => {
                        assert!(n > 0 || ev != Event::None);
                        if ev != Event::None {
                            out.push(ev);
                        }
                        data = &data[n..];
                    }
                    DecodeStep::NeedMore => break,
                }
            }
            out
        }

        // 1a. 3-chunk delayed SGR after lone ESC across >25 ms timeouts drops report cleanly.
        let mut dec = InputDecoder::new();
        assert_eq!(dec.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(drain_with(&mut dec, b"[<0;", false), vec![]);
        assert_eq!(dec.idle_timeout_ms(), 250);
        assert_eq!(
            drain_with(&mut dec, b"10;5MZ", false),
            vec![Event::Char('Z')]
        );
        assert_eq!(dec.idle_timeout_ms(), -1);

        // 1b. 4-chunk delayed SGR (`\x1b` -> `[<0` -> `;10` -> `;5mW`) across repeated pauses.
        let mut dec4 = InputDecoder::new();
        assert_eq!(dec4.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(drain_with(&mut dec4, b"[<0", false), vec![]);
        assert_eq!(drain_with(&mut dec4, b";10", false), vec![]);
        assert_eq!(
            drain_with(&mut dec4, b";5mW", false),
            vec![Event::Char('W')]
        );
        assert_eq!(dec4.idle_timeout_ms(), -1);

        // 1c. Delayed SGR after lone ESC interrupted by Tab (single-chunk and split) preserves Tab
        // without replaying `[<0;` or `10;5M` as text.
        let mut dec_tab = InputDecoder::new();
        assert_eq!(
            dec_tab.decode(b"\x1b", true),
            DecodeStep::Emit(Event::Esc, 1)
        );
        assert_eq!(
            drain_with(&mut dec_tab, b"[<0;\t10;5MZ", false),
            vec![Event::Tab, Event::Char('Z')]
        );
        assert_eq!(dec_tab.idle_timeout_ms(), -1);

        let mut dec_tab2 = InputDecoder::new();
        assert_eq!(
            dec_tab2.decode(b"\x1b", true),
            DecodeStep::Emit(Event::Esc, 1)
        );
        assert_eq!(drain_with(&mut dec_tab2, b"[<0;", false), vec![]);
        assert_eq!(
            drain_with(&mut dec_tab2, b"\t10;5mQ", false),
            vec![Event::Tab, Event::Char('Q')]
        );
        // Ctrl-Q inside delayed SGR after lone ESC dispatches Ctrl-Q and drops the SGR tail.
        let mut dec_q = InputDecoder::new();
        assert_eq!(dec_q.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(
            drain_with(&mut dec_q, b"[<0;10;\x115MZ", false),
            vec![Event::CtrlQ, Event::Char('Z')]
        );

        // 1d. Ordinary text after lone ESC (`[<tag>]`, `[<1]`) stays untouched.
        let mut dec_lit = InputDecoder::new();
        assert_eq!(
            dec_lit.decode(b"\x1b", true),
            DecodeStep::Emit(Event::Esc, 1)
        );
        assert_eq!(
            drain_with(&mut dec_lit, b"[<1]", false),
            vec![
                Event::Char('['),
                Event::Char('<'),
                Event::Char('1'),
                Event::Char(']')
            ]
        );

        // 2a. Abandoned SGR (`\x1b[<0;10;` + timeout + Tab) followed by `hello` MUST NOT eat `'h'`,
        // and followed by `Make` (before row digits!) MUST NOT eat `'M'`, nor UTF-8 `'é'`.
        let mut dec_ab = InputDecoder::new();
        assert_eq!(
            dec_ab.decode(b"\x1b[<0;10;", true),
            DecodeStep::Emit(Event::None, 8)
        );
        assert_eq!(dec_ab.idle_timeout_ms(), 250);
        assert_eq!(
            drain_with(&mut dec_ab, b"\thello", false),
            vec![
                Event::Tab,
                Event::Char('h'),
                Event::Char('e'),
                Event::Char('l'),
                Event::Char('l'),
                Event::Char('o'),
            ]
        );
        assert_eq!(dec_ab.idle_timeout_ms(), -1);

        assert_eq!(
            dec_ab.decode(b"\x1b[<0;10;", true),
            DecodeStep::Emit(Event::None, 8)
        );
        assert_eq!(
            drain_with(&mut dec_ab, b"Make", false),
            vec![
                Event::Char('M'),
                Event::Char('a'),
                Event::Char('k'),
                Event::Char('e')
            ]
        );

        assert_eq!(
            dec_ab.decode(b"\x1b[<0;10;5", true),
            DecodeStep::Emit(Event::None, 9)
        );
        assert_eq!(
            drain_with(&mut dec_ab, "é".as_bytes(), false),
            vec![Event::Char('é')]
        );

        // 2b. Bounded idle expiry: abandoned `\x1b[<0;10;5` clears on 250 ms idle timeout so later
        // `Make` or `500` is NEVER consumed.
        let mut dec_idle = InputDecoder::new();
        assert_eq!(
            dec_idle.decode(b"\x1b[<0;10;5", true),
            DecodeStep::Emit(Event::None, 9)
        );
        assert_eq!(dec_idle.idle_timeout_ms(), 250);
        dec_idle.on_idle_timeout();
        assert_eq!(dec_idle.idle_timeout_ms(), -1);
        assert_eq!(
            drain_with(&mut dec_idle, b"Make", false),
            vec![
                Event::Char('M'),
                Event::Char('a'),
                Event::Char('k'),
                Event::Char('e')
            ]
        );

        assert_eq!(
            dec_idle.decode(b"\x1b[<0;10;", true),
            DecodeStep::Emit(Event::None, 8)
        );
        assert_eq!(dec_idle.idle_timeout_ms(), 250);
        dec_idle.on_idle_timeout();
        assert_eq!(
            drain_with(&mut dec_idle, b"500", false),
            vec![Event::Char('5'), Event::Char('0'), Event::Char('0')]
        );

        // 2c. Paste taint takes 50 ms priority and also clears abandoned sgr_state outside active paste.
        let mut dec_pt = InputDecoder::new();
        assert_eq!(
            dec_pt.decode(b"\x1b[200~a\x1b[201~", true),
            DecodeStep::Emit(Event::None, 6)
        );
        let _ = drain_with(&mut dec_pt, b"a\x1b[201~", true);
        assert!(dec_pt.is_paste_tainted());
        assert_eq!(
            dec_pt.decode(b"\x1b[<0;10;5", true),
            DecodeStep::Emit(Event::None, 9)
        );
        assert_eq!(dec_pt.idle_timeout_ms(), 50);
        dec_pt.on_idle_timeout();
        assert!(!dec_pt.is_paste_tainted());
        assert_eq!(dec_pt.idle_timeout_ms(), -1);
    }

    #[test]
    fn tentative_sgr_paste_idle_and_malformed_terminators() {
        fn drain_with(dec: &mut InputDecoder, mut data: &[u8], final_chunk: bool) -> Vec<Event> {
            let mut out = Vec::new();
            while !data.is_empty() || dec.has_replay() {
                match dec.decode(data, final_chunk) {
                    DecodeStep::Emit(ev, n) => {
                        assert!(n > 0 || ev != Event::None);
                        if ev != Event::None {
                            out.push(ev);
                        }
                        data = &data[n..];
                    }
                    DecodeStep::NeedMore => break,
                }
            }
            out
        }

        // Active bracketed paste MUST NOT expire sgr_state on the 250 ms idle timer.
        let mut dec_p = InputDecoder::new();
        assert_eq!(
            drain_with(&mut dec_p, b"\x1b[200~A\x1b[<0;10;", false),
            vec![Event::PasteChar('A')]
        );
        assert!(dec_p.in_paste());
        assert_eq!(
            dec_p.idle_timeout_ms(),
            -1,
            "sgr_state must NOT arm 250 ms expiry inside paste"
        );
        dec_p.on_idle_timeout(); // even if called defensively, active paste preserves sgr_state
        assert_eq!(
            drain_with(&mut dec_p, b"5MB\x1b[201~", false),
            vec![Event::PasteChar('B'), Event::PasteEnd]
        );
        // Second paste entered while paste_tainted clears taint (50 ms) without clearing sgr_state.
        assert!(dec_p.is_paste_tainted());
        assert_eq!(
            drain_with(&mut dec_p, b"\x1b[200~\x1b[<0;10;", false),
            vec![]
        );
        assert!(dec_p.in_paste() && dec_p.is_paste_tainted());
        assert_eq!(dec_p.idle_timeout_ms(), 50);
        dec_p.on_idle_timeout();
        assert!(dec_p.in_paste() && !dec_p.is_paste_tainted());
        assert_eq!(dec_p.idle_timeout_ms(), -1);
        assert_eq!(
            drain_with(&mut dec_p, b"5MC\x1b[201~", false),
            vec![Event::PasteChar('C'), Event::PasteEnd]
        );

        // Malformed SGR frames inside active paste discard their final M/m cleanly,
        // while outside paste strict grammar preserves `hello` and `Make` after abandoned SGR.
        let mut dec_m = InputDecoder::new();
        assert_eq!(
            drain_with(
                &mut dec_m,
                b"\x1b[200~P\x1b[<0;10;M\x1b[<0;M\x1b[<0;m\x1b[<M\x1b[<0;10;5;1M\x1b[<;10;5M\x1b[<0;;5MQ\x1b[201~",
                false,
            ),
            vec![Event::PasteChar('P'), Event::PasteChar('Q'), Event::PasteEnd]
        );
        // Split malformed SGR missing row field inside paste:
        dec_m.clear_paste_taint();
        assert_eq!(
            drain_with(&mut dec_m, b"\x1b[200~R\x1b[<0;10;", false),
            vec![Event::PasteChar('R')]
        );
        assert_eq!(
            drain_with(&mut dec_m, b"MS\x1b[201~", false),
            vec![Event::PasteChar('S'), Event::PasteEnd]
        );
        // Outside paste: abandoned `\x1b[<0;10;` + Tab + `hello` still inserts `\thello`.
        dec_m.clear_paste_taint();
        assert_eq!(
            dec_m.decode(b"\x1b[<0;10;", true),
            DecodeStep::Emit(Event::None, 8)
        );
        assert_eq!(
            drain_with(&mut dec_m, b"\thello", false),
            vec![
                Event::Tab,
                Event::Char('h'),
                Event::Char('e'),
                Event::Char('l'),
                Event::Char('l'),
                Event::Char('o'),
            ]
        );

        // `Esc` + timeout + `[<` + pause (<250 ms) + `0;10;5MW` -> only `'W'`.
        let mut d1 = InputDecoder::new();
        assert_eq!(d1.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(drain_with(&mut d1, b"[<", false), vec![]);
        assert_eq!(d1.idle_timeout_ms(), 250);
        assert_eq!(
            drain_with(&mut d1, b"0;10;5MW", false),
            vec![Event::Char('W')]
        );
        assert_eq!(d1.idle_timeout_ms(), -1);

        // `Esc` + timeout + `[<` + `Tab` + `0;10;5MW` (both single-chunk & split) -> Tab + 'W'.
        let mut d2 = InputDecoder::new();
        assert_eq!(d2.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(
            drain_with(&mut d2, b"[<\t0;10;5MW", false),
            vec![Event::Tab, Event::Char('W')]
        );
        let mut d2s = InputDecoder::new();
        assert_eq!(d2s.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(drain_with(&mut d2s, b"[<", false), vec![]);
        assert_eq!(drain_with(&mut d2s, b"\t", false), vec![]);
        assert_eq!(d2s.idle_timeout_ms(), 250);
        assert_eq!(
            drain_with(&mut d2s, b"0;10;5MW", false),
            vec![Event::Tab, Event::Char('W')]
        );

        // `Esc` + timeout + `[<1` + pause (<250 ms) + `]` -> replays exact `"[<1]"`.
        let mut d3 = InputDecoder::new();
        assert_eq!(d3.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(drain_with(&mut d3, b"[<1", false), vec![]);
        assert_eq!(d3.idle_timeout_ms(), 250);
        assert_eq!(
            drain_with(&mut d3, b"]", false),
            vec![
                Event::Char('['),
                Event::Char('<'),
                Event::Char('1'),
                Event::Char(']')
            ]
        );
        assert_eq!(d3.idle_timeout_ms(), -1);

        // `Esc` + timeout + `[<1` + 250 ms idle expiry -> replays `"[<1"`, then `]` emits `']'`.
        let mut d3i = InputDecoder::new();
        assert_eq!(d3i.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(drain_with(&mut d3i, b"[<1", false), vec![]);
        d3i.on_idle_timeout();
        assert!(d3i.has_replay());
        assert_eq!(
            drain_with(&mut d3i, b"", false),
            vec![Event::Char('['), Event::Char('<'), Event::Char('1')]
        );
        assert_eq!(drain_with(&mut d3i, b"]", false), vec![Event::Char(']')]);

        // `Esc` + timeout + `[<1` + EOF (`decode(b"", true)`) -> replays `"[<1"`.
        let mut d3e = InputDecoder::new();
        assert_eq!(d3e.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(drain_with(&mut d3e, b"[<1", false), vec![]);
        assert_eq!(d3e.decode(b"", true), DecodeStep::Emit(Event::Char('['), 0));
        assert_eq!(
            drain_with(&mut d3e, b"", false),
            vec![Event::Char('<'), Event::Char('1')]
        );

        // `Esc` + timeout + `[<1` + fresh ESC `\x1b[A` -> replays `"[<1"`, then emits `Up`.
        let mut d3x = InputDecoder::new();
        assert_eq!(d3x.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(drain_with(&mut d3x, b"[<1", false), vec![]);
        assert_eq!(
            drain_with(&mut d3x, b"\x1b[A", false),
            vec![
                Event::Char('['),
                Event::Char('<'),
                Event::Char('1'),
                Event::Up
            ]
        );

        // `Esc` + timeout + `[<tag>]` (single-chunk and split) -> exact `"[<tag>]"`.
        let mut d4 = InputDecoder::new();
        assert_eq!(d4.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(
            drain_with(&mut d4, b"[<tag>]", false),
            "[<tag>]".chars().map(Event::Char).collect::<Vec<_>>()
        );
        let mut d4s = InputDecoder::new();
        assert_eq!(d4s.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(drain_with(&mut d4s, b"[<", false), vec![]);
        assert_eq!(
            drain_with(&mut d4s, b"tag>]", false),
            "[<tag>]".chars().map(Event::Char).collect::<Vec<_>>()
        );

        // Realistic delayed SGR report (`[<65;1234;5678MZ`) after lone ESC discards cleanly.
        let mut d5 = InputDecoder::new();
        assert_eq!(d5.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(drain_with(&mut d5, b"[<65;1234;", false), vec![]);
        assert_eq!(
            drain_with(&mut d5, b"5678MZ", false),
            vec![Event::Char('Z')]
        );
    }

    #[test]
    fn lossless_overflow_ordered_controls_eof_and_ecma48_paste() {
        fn drain_with(dec: &mut InputDecoder, mut data: &[u8], final_chunk: bool) -> Vec<Event> {
            let mut out = Vec::new();
            while !data.is_empty() || dec.has_replay() {
                match dec.decode(data, final_chunk) {
                    DecodeStep::Emit(ev, n) => {
                        assert!(n > 0 || ev != Event::None);
                        if ev != Event::None {
                            out.push(ev);
                        }
                        data = &data[n..];
                    }
                    DecodeStep::NeedMore => break,
                }
            }
            out
        }

        // 33+-byte tentative candidate after lone ESC replays ALL literal bytes losslessly.
        let mut ov = InputDecoder::new();
        assert_eq!(ov.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        let mut lit = Vec::from(b"[<".as_slice());
        lit.extend_from_slice(&[b'1'; 31]);
        lit.push(b']');
        let expected: Vec<Event> = lit.iter().map(|&b| Event::Char(b as char)).collect();
        assert_eq!(drain_with(&mut ov, &lit, false), expected);

        // Split right across the 32-byte boundary (`[<` + 30 '2's, then `2]`) also stays 100% lossless.
        let mut ov2 = InputDecoder::new();
        assert_eq!(ov2.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        let mut p1 = Vec::from(b"[<".as_slice());
        p1.extend_from_slice(&[b'2'; 30]);
        assert_eq!(drain_with(&mut ov2, &p1, false), vec![]);
        let mut exp2: Vec<Event> = p1.iter().map(|&b| Event::Char(b as char)).collect();
        exp2.push(Event::Char('2'));
        exp2.push(Event::Char(']'));
        assert_eq!(drain_with(&mut ov2, b"2]", false), exp2);

        // Overflow on a control byte at len 32 (`[<` + 30 '3's + Backspace + `]`) preserves exact order.
        let mut ov3 = InputDecoder::new();
        assert_eq!(ov3.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        let mut p3 = Vec::from(b"[<".as_slice());
        p3.extend_from_slice(&[b'3'; 30]);
        assert_eq!(drain_with(&mut ov3, &p3, false), vec![]);
        let mut exp3: Vec<Event> = p3.iter().map(|&b| Event::Char(b as char)).collect();
        exp3.push(Event::Backspace);
        exp3.push(Event::Char(']'));
        assert_eq!(drain_with(&mut ov3, b"\x7f]", false), exp3);

        // Order-preserving Backspace (0x7F and 0x08) and Tab during tentative `[<`.
        for bs in [b"\x7f".as_slice(), b"\x08"] {
            let mut dec = InputDecoder::new();
            assert_eq!(dec.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
            assert_eq!(drain_with(&mut dec, b"[<", false), vec![]);
            assert_eq!(drain_with(&mut dec, bs, false), vec![]);
            assert_eq!(
                drain_with(&mut dec, b"]", false),
                vec![
                    Event::Char('['),
                    Event::Char('<'),
                    Event::Backspace,
                    Event::Char(']')
                ]
            );
        }
        // `Esc` timeout + `[<` + Tab + `]` preserves exact `[<\t]` order!
        let mut dt = InputDecoder::new();
        assert_eq!(dt.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(
            drain_with(&mut dt, b"[<\t]", false),
            vec![
                Event::Char('['),
                Event::Char('<'),
                Event::Tab,
                Event::Char(']')
            ]
        );
        // `Esc` timeout + `[<` + Tab + BEL (no-op) + `0;10;5MW` drops SGR + BEL and keeps Tab + 'W'.
        let mut dm = InputDecoder::new();
        assert_eq!(dm.decode(b"\x1b", true), DecodeStep::Emit(Event::Esc, 1));
        assert_eq!(
            drain_with(&mut dm, b"[<\t\x070;10;5MW", false),
            vec![Event::Tab, Event::Char('W')]
        );

        // `drive_next_event` (exact InputReader loop) flushes tentative `[<1`,
        // pending `NeedMore` (`[`), and controls before returning `QuitSignal` on EOF!
        enum Step<'a> {
            Bytes(&'a [u8]),
            Timeout,
            Eof,
        }
        fn run_reader(steps: &[Step<'_>]) -> (Vec<Event>, usize) {
            let mut state = InputState::new();
            let mut idx = 0usize;
            let mut calls_after_eof = 0usize;
            let mut saw_eof = false;
            let mut events = Vec::new();
            loop {
                let ev = state.next_event(
                    || None,
                    |s, _ms| {
                        if saw_eof {
                            calls_after_eof += 1;
                        }
                        if s.pos > 0 {
                            let rem = s.len - s.pos;
                            s.buf.copy_within(s.pos..s.len, 0);
                            s.pos = 0;
                            s.len = rem;
                        }
                        if idx >= steps.len() {
                            saw_eof = true;
                            return FillResult::Eof;
                        }
                        let st = &steps[idx];
                        idx += 1;
                        match st {
                            Step::Bytes(bytes) => {
                                s.buf[s.len..s.len + bytes.len()].copy_from_slice(bytes);
                                s.len += bytes.len();
                                FillResult::Read
                            }
                            Step::Timeout => FillResult::Timeout,
                            Step::Eof => {
                                saw_eof = true;
                                FillResult::Eof
                            }
                        }
                    },
                );
                events.push(ev);
                if ev == Event::QuitSignal {
                    break;
                }
            }
            (events, calls_after_eof)
        }

        // 3a. EOF while `[<1` is tentative -> replays `[`, `<`, `1`, then QuitSignal (0 polls after EOF!).
        let (evs, after) = run_reader(&[
            Step::Bytes(b"\x1b"),
            Step::Timeout,
            Step::Bytes(b"[<1"),
            Step::Eof,
        ]);
        assert_eq!(
            evs,
            vec![
                Event::Esc,
                Event::Char('['),
                Event::Char('<'),
                Event::Char('1'),
                Event::QuitSignal
            ]
        );
        assert_eq!(after, 0, "InputReader must never poll again after EOF");

        // 3b. EOF during `NeedMore` on bare `[` after lone ESC -> emits `[`, then QuitSignal.
        let (evs_b, after_b) = run_reader(&[
            Step::Bytes(b"\x1b"),
            Step::Timeout,
            Step::Bytes(b"["),
            Step::Eof,
        ]);
        assert_eq!(evs_b, vec![Event::Esc, Event::Char('['), Event::QuitSignal]);
        assert_eq!(after_b, 0);

        // 3c. EOF while `[<\x7f` is tentative -> replays `[`, `<`, Backspace, then QuitSignal.
        let (evs_c, after_c) = run_reader(&[
            Step::Bytes(b"\x1b"),
            Step::Timeout,
            Step::Bytes(b"[<\x7f"),
            Step::Eof,
        ]);
        assert_eq!(
            evs_c,
            vec![
                Event::Esc,
                Event::Char('['),
                Event::Char('<'),
                Event::Backspace,
                Event::QuitSignal
            ]
        );
        assert_eq!(after_c, 0);

        // 3d. EOF during incomplete PASTE_END (`\x1b[200~A\x1b[20`) drops truncated framing cleanly.
        let (evs_p, after_p) = run_reader(&[Step::Bytes(b"\x1b[200~A\x1b[20"), Step::Eof]);
        assert_eq!(evs_p, vec![Event::PasteChar('A'), Event::QuitSignal]);
        assert_eq!(after_p, 0);

        // Full ECMA-48 CSI parameter/intermediate discard inside active paste.
        let mut dp = InputDecoder::new();
        assert_eq!(
            drain_with(
                &mut dp,
                b"\x1b[200~A\x1b[<0;1:2;5MB\x1b[<0;1?2=3;5MC\x1b[<0;1 2;5MD\x1b[201~",
                false,
            ),
            vec![
                Event::PasteChar('A'),
                Event::PasteChar('B'),
                Event::PasteChar('C'),
                Event::PasteChar('D'),
                Event::PasteEnd,
            ]
        );
        // Abandoned `\x1b[<0;1` right before `\x1b[201~` exits paste cleanly without swallowing PASTE_END!
        dp.clear_paste_taint();
        assert_eq!(
            drain_with(&mut dp, b"\x1b[200~A\x1b[<0;1\x1b[201~", false),
            vec![Event::PasteChar('A'), Event::PasteEnd]
        );
        // UTF-8 after abandoned `\x1b[<0;1` inside paste exits cleanly and preserves the UTF-8 char.
        dp.clear_paste_taint();
        assert_eq!(
            drain_with(&mut dp, "\x1b[200~A\x1b[<0;1é\x1b[201~".as_bytes(), false),
            vec![
                Event::PasteChar('A'),
                Event::PasteChar('é'),
                Event::PasteEnd
            ]
        );
    }

    enum ReaderStep<'a> {
        Bytes(&'a [u8]),
        Retry,
        Timeout,
        Eof,
    }

    fn run_input_state(steps: &[ReaderStep<'_>]) -> (Vec<Event>, usize) {
        run_prompt_reader(steps, false)
    }

    /// `prompt`: mirror `main`'s `guard_prompt()` after a prompt-opening Delete / Ctrl-Q burst.
    fn run_prompt_reader(steps: &[ReaderStep<'_>], prompt: bool) -> (Vec<Event>, usize) {
        let mut state = InputState::new();
        let mut idx = 0usize;
        let mut calls_after_eof = 0usize;
        let mut saw_eof = false;
        let mut events = Vec::new();
        loop {
            let ev = state.next_event(
                || None,
                |s, _ms| {
                    if saw_eof {
                        calls_after_eof += 1;
                    }
                    if s.pos > 0 {
                        let rem = s.len - s.pos;
                        s.buf.copy_within(s.pos..s.len, 0);
                        s.pos = 0;
                        s.len = rem;
                    }
                    if idx >= steps.len() {
                        saw_eof = true;
                        return FillResult::Eof;
                    }
                    let st = &steps[idx];
                    idx += 1;
                    match st {
                        ReaderStep::Bytes(bytes) => {
                            s.buf[s.len..s.len + bytes.len()].copy_from_slice(bytes);
                            s.len += bytes.len();
                            FillResult::Read
                        }
                        ReaderStep::Retry => FillResult::Retry,
                        ReaderStep::Timeout => FillResult::Timeout,
                        ReaderStep::Eof => {
                            saw_eof = true;
                            FillResult::Eof
                        }
                    }
                },
            );
            events.push(ev);
            if prompt && matches!(ev, Event::Delete | Event::CtrlQ) && state.pos < state.len {
                state.decoder.set_paste_taint();
            }
            if ev == Event::QuitSignal {
                break;
            }
        }
        (events, calls_after_eof)
    }

    #[test]
    fn quit_signal_preempts_buffered_input_and_eof_still_quits() {
        let mut state = InputState::new();
        state.buf[..3].copy_from_slice(b"abc");
        state.len = 3;
        let mut checks = 0usize;
        let mut fills = 0usize;
        let mut next = |state: &mut InputState| {
            state.next_event(
                || {
                    checks += 1;
                    (checks > 1).then_some(Event::QuitSignal)
                },
                |_, _| {
                    fills += 1;
                    FillResult::Read
                },
            )
        };
        assert_eq!(next(&mut state), Event::Char('a'));
        // A pending INT/TERM wins over buffered keys, with no refill.
        assert_eq!(next(&mut state), Event::QuitSignal);
        assert_eq!((fills, state.pos, state.len), (0, 1, 3));

        // Without a signal, EOF still quits after the buffered keys, with no poll after EOF.
        let mut state = InputState::new();
        let mut fills = 0usize;
        let mut events = Vec::new();
        loop {
            let ev = state.next_event(
                || None,
                |s, _| {
                    fills += 1;
                    if fills > 1 {
                        return FillResult::Eof;
                    }
                    s.buf[..2].copy_from_slice(b"\x11d");
                    s.len = 2;
                    FillResult::Read
                },
            );
            events.push(ev);
            if ev == Event::QuitSignal {
                break;
            }
        }
        assert_eq!(events, [Event::CtrlQ, Event::Char('d'), Event::QuitSignal]);
        assert_eq!(fills, 2);
    }

    #[test]
    fn taint_requires_a_full_idle_wait() {
        use ReaderStep::*;
        // Unlike `run_prompt_reader`, record each requested timeout with the decoder's
        // `(in_paste, paste_tainted)` state. `Timeout` means that whole wait completed, while
        // `Retry` (EINTR / EAGAIN) did not.
        type Trace = (Vec<Event>, Vec<i32>, Vec<(bool, bool)>);
        fn run(steps: &[ReaderStep<'_>]) -> Trace {
            let mut state = InputState::new();
            let (mut idx, mut events) = (0usize, Vec::new());
            let (mut waits, mut modes) = (Vec::new(), Vec::new());
            loop {
                let ev = state.next_event(
                    || None,
                    |s, ms| {
                        waits.push(ms);
                        modes.push((s.decoder.in_paste, s.decoder.paste_tainted));
                        if s.pos > 0 {
                            s.buf.copy_within(s.pos..s.len, 0);
                            s.len -= s.pos;
                            s.pos = 0;
                        }
                        let Some(st) = steps.get(idx) else { return FillResult::Eof };
                        idx += 1;
                        match st {
                            Bytes(b) => {
                                s.buf[s.len..s.len + b.len()].copy_from_slice(b);
                                s.len += b.len();
                                FillResult::Read
                            }
                            Retry => FillResult::Retry,
                            Timeout => FillResult::Timeout,
                            Eof => FillResult::Eof,
                        }
                    },
                );
                events.push(ev);
                // Mirror `guard_prompt()`: a prompt key with input still buffered taints.
                if matches!(ev, Event::Delete | Event::CtrlQ) && state.pos < state.len {
                    state.decoder.set_paste_taint();
                }
                if ev == Event::QuitSignal {
                    return (events, waits, modes);
                }
            }
        }
        let (f, t) = (false, true);
        // Buffered continuation and retried waits stay suppressed. Only the completed 50 ms
        // wait clears the taint, so exactly one fresh key arrives.
        let (events, waits, modes) = run(&[
            Bytes(b"\x1b[3~\r\x13y"),
            Retry,
            Bytes(b"\rq\x11"),
            Retry,
            Timeout,
            Bytes(b"d"),
        ]);
        assert_eq!(events, [Event::Delete, Event::Char('d'), Event::QuitSignal]);
        assert_eq!(waits, [-1, 50, 50, 50, 50, -1, -1]);
        assert_eq!(modes, [(f, f), (f, t), (f, t), (f, t), (f, t), (f, f), (f, f)]);

        // Paste framing in the burst survives a tainted timeout: the body stays paste text.
        let (events, waits, modes) = run(&[
            Bytes(b"\x11\x1b[200~a"),
            Timeout,
            Bytes(b"\rb\x1b[201~"),
            Timeout,
            Bytes(b"d"),
        ]);
        assert_eq!(
            events,
            [
                Event::CtrlQ,
                Event::PasteChar('a'),
                Event::PasteChar('\n'),
                Event::PasteChar('b'),
                Event::PasteEnd,
                Event::Char('d'),
                Event::QuitSignal
            ]
        );
        assert_eq!(waits, [-1, 50, -1, 50, -1, -1]);
        assert_eq!(modes, [(f, f), (t, t), (t, f), (f, t), (f, f), (f, f)]);
    }

    #[test]
    fn prompt_guard_drops_burst_keys_but_keeps_bracketed_paste_framing() {
        use ReaderStep::*;
        fn run(steps: &[ReaderStep<'_>]) -> Vec<Event> {
            run_prompt_reader(steps, true).0
        }
        let pasted = |s: &str| s.chars().map(Event::PasteChar).collect::<Vec<_>>();
        // Same-burst type-ahead never answers the prompt; deliberate keys after a quiet gap do.
        let del_cr = run(&[Bytes(b"\x1b[3~\r\r"), Timeout, Bytes(b"\r")]);
        assert_eq!(del_cr, [Event::Delete, Event::Enter, Event::QuitSignal]);
        let quit_d = run(&[Bytes(b"\x11dDs"), Timeout, Bytes(b"d")]);
        assert_eq!(quit_d, [Event::CtrlQ, Event::Char('d'), Event::QuitSignal]);
        // A lone prompt key leaves later (scripted or human) answers untouched.
        let lone = run(&[Bytes(b"\x1b[3~"), Bytes(b"\r")]);
        assert_eq!(lone, [Event::Delete, Event::Enter, Event::QuitSignal]);
        // Paste opener in the prompt-key burst (whole, or split after `\x1b[` / lone `\x1b`)
        // still enters paste mode, so the body is only PasteChar and C0 bytes stay inert.
        let tail: &[u8] = b"hi\r\x0c\x13\x15\x1b[201~";
        let mut want = vec![Event::Delete];
        want.extend(pasted("hi\n"));
        want.extend([Event::PasteEnd, Event::Enter, Event::QuitSignal]);
        for (first, rest) in [
            (&b"\x1b[3~\x1b[200~"[..], &b""[..]),
            (&b"\x1b[3~\x1b["[..], &b"200~"[..]),
            (&b"\x1b[3~\x1b"[..], &b"[200~"[..]),
        ] {
            for gaps in 0..3 {
                let mut steps = vec![Bytes(first)];
                steps.extend((0..gaps).map(|_| Timeout));
                steps.extend((!rest.is_empty()).then_some(Bytes(rest)));
                steps.extend([Bytes(tail), Timeout, Bytes(b"\r")]);
                assert_eq!(run(&steps), want, "{first:?} {gaps} {rest:?}");
            }
        }
        // > INPUT_CAP / > 4 KiB burst: Ctrl-Q + paste in one write, then quiet `d`; and an
        // unframed 8 KiB type-ahead burst after Delete stays fully suppressed.
        let mut big = b"\x11\x1b[200~".to_vec();
        big.extend(b"dear all, so long\r".repeat(600));
        big.extend(b"\x1b[201~");
        let mut steps: Vec<_> = big.chunks(400).map(Bytes).collect();
        steps.extend([Timeout, Bytes(b"d")]);
        let mut want = vec![Event::CtrlQ];
        want.extend(pasted(&"dear all, so long\n".repeat(600)));
        want.extend([Event::PasteEnd, Event::Char('d'), Event::QuitSignal]);
        assert_eq!(run(&steps), want);
        let mut burst = b"\x1b[3~".to_vec();
        burst.extend(b"\r".repeat(8192));
        let steps: Vec<_> = burst.chunks(400).map(Bytes).collect();
        assert_eq!(run(&steps), [Event::Delete, Event::QuitSignal]);
    }

    #[test]
    fn retries_neither_finish_partial_keys_nor_clear_the_paste_guard() {
        use ReaderStep::*;
        let (events, after_eof) = run_input_state(&[
            Retry,
            Bytes(b"\x1b"),
            Retry,
            Bytes(b"[A"),
            Bytes(b"\x1b[20"),
            Timeout,
            Bytes(b"0~x\x1b[201~"),
            Retry,
            Bytes(b"\x13"),
            Timeout,
            Bytes(b"\x13"),
            Eof,
        ]);
        assert_eq!(
            events,
            [
                Event::Up,
                Event::PasteChar('x'),
                Event::PasteEnd,
                Event::CtrlS,
                Event::QuitSignal
            ]
        );
        assert_eq!(after_eof, 0);
    }

    fn drain_decoder(dec: &mut InputDecoder, mut data: &[u8], final_chunk: bool) -> Vec<Event> {
        let mut out = Vec::new();
        while !data.is_empty() || dec.has_replay() {
            match dec.decode(data, final_chunk) {
                DecodeStep::Emit(ev, n) => {
                    assert!(n > 0 || ev != Event::None);
                    if ev != Event::None {
                        out.push(ev);
                    }
                    data = &data[n..];
                }
                DecodeStep::NeedMore => break,
            }
        }
        out
    }

    #[test]
    fn eof_drops_truncated_paste_end_framing_without_leaking_text() {
        for truncated in [
            b"\x1b[200~A\x1b[20".as_slice(),
            b"\x1b[200~A\x1b[201",
            b"\x1b[200~A\x1b",
        ] {
            let (evs, after_eof) =
                run_input_state(&[ReaderStep::Bytes(truncated), ReaderStep::Eof]);
            assert_eq!(
                evs,
                vec![Event::PasteChar('A'), Event::QuitSignal],
                "truncated paste end {truncated:?} leaked framing bytes on EOF"
            );
            assert_eq!(after_eof, 0, "InputState must never poll after EOF");
        }

        // Split-read truncated PASTE_END followed by EOF must also drop cleanly.
        let (evs_split, after_split) = run_input_state(&[
            ReaderStep::Bytes(b"\x1b[200~A\x1b"),
            ReaderStep::Bytes(b"[20"),
            ReaderStep::Eof,
        ]);
        assert_eq!(evs_split, vec![Event::PasteChar('A'), Event::QuitSignal]);
        assert_eq!(after_split, 0);

        // Non-EOF mismatched ESC prefix inside paste still strips only ESC and pastes `[20X`.
        let (evs_lit, after_lit) = run_input_state(&[
            ReaderStep::Bytes(b"\x1b[200~A\x1b[20X\x1b[201~"),
            ReaderStep::Eof,
        ]);
        assert_eq!(
            evs_lit,
            vec![
                Event::PasteChar('A'),
                Event::PasteChar('['),
                Event::PasteChar('2'),
                Event::PasteChar('0'),
                Event::PasteChar('X'),
                Event::PasteEnd,
                Event::QuitSignal,
            ]
        );
        assert_eq!(after_lit, 0);
        assert_eq!(
            decode_all(b"\x1b[200~A\x1b[20X"),
            vec![
                Event::PasteChar('A'),
                Event::PasteChar('['),
                Event::PasteChar('2'),
                Event::PasteChar('0'),
                Event::PasteChar('X'),
            ]
        );
    }

    #[test]
    fn malformed_paste_taint_sgr_never_eats_typing_after_taint_expires() {
        // End-to-end through InputState::next_event:
        // PASTE_END -> partial SGR (times out) -> malformed `:5` while tainted
        // -> 50 ms idle timeout clearing taint -> `Make` must emit all 4 chars!
        let (evs, after_eof) = run_input_state(&[
            ReaderStep::Bytes(b"\x1b[201~"),
            ReaderStep::Bytes(b"\x1b[<0;10;"),
            ReaderStep::Timeout,
            ReaderStep::Bytes(b":5"),
            ReaderStep::Timeout,
            ReaderStep::Bytes(b"Make"),
            ReaderStep::Eof,
        ]);
        assert_eq!(
            evs,
            vec![
                Event::PasteEnd,
                Event::Char('M'),
                Event::Char('a'),
                Event::Char('k'),
                Event::Char('e'),
                Event::QuitSignal,
            ]
        );
        assert_eq!(after_eof, 0);

        // Direct InputDecoder check proving malformed paste-CSI state cannot be promoted back
        // to SGR_READY_TERM even if paste taint clears without on_idle_timeout().
        let mut dec = InputDecoder::new();
        assert_eq!(
            dec.decode(b"\x1b[201~", false),
            DecodeStep::Emit(Event::PasteEnd, 6)
        );
        assert!(dec.is_paste_tainted());
        assert_eq!(
            dec.decode(b"\x1b[<0;10;", true),
            DecodeStep::Emit(Event::None, 8)
        );
        assert_eq!(dec.decode(b":5", false), DecodeStep::Emit(Event::None, 2));
        dec.clear_paste_taint();
        assert_eq!(
            drain_decoder(&mut dec, b"Make", false),
            vec![
                Event::Char('M'),
                Event::Char('a'),
                Event::Char('k'),
                Event::Char('e')
            ]
        );

        // Digits after malformed paste-CSI once paste taint clears must also pass intact.
        let mut dec_num = InputDecoder::new();
        assert_eq!(
            dec_num.decode(b"\x1b[201~", false),
            DecodeStep::Emit(Event::PasteEnd, 6)
        );
        assert_eq!(
            dec_num.decode(b"\x1b[<0;10;", true),
            DecodeStep::Emit(Event::None, 8)
        );
        assert_eq!(
            dec_num.decode(b":5", false),
            DecodeStep::Emit(Event::None, 2)
        );
        dec_num.clear_paste_taint();
        assert_eq!(
            drain_decoder(&mut dec_num, b"500", false),
            vec![Event::Char('5'), Event::Char('0'), Event::Char('0')]
        );
    }

    #[test]
    fn valid_partial_sgr_during_paste_taint_expires_with_taint_timeout() {
        // End-to-end through InputState::next_event:
        // PASTE_END -> valid-looking partial `\x1b[<0;10;5` (times out)
        // -> 50 ms taint idle timeout clears taint & sgr_state -> `Make` emits all 4 chars!
        let (evs, after_eof) = run_input_state(&[
            ReaderStep::Bytes(b"\x1b[201~"),
            ReaderStep::Bytes(b"\x1b[<0;10;5"),
            ReaderStep::Timeout,
            ReaderStep::Timeout,
            ReaderStep::Bytes(b"Make"),
            ReaderStep::Eof,
        ]);
        assert_eq!(
            evs,
            vec![
                Event::PasteEnd,
                Event::Char('M'),
                Event::Char('a'),
                Event::Char('k'),
                Event::Char('e'),
                Event::QuitSignal,
            ]
        );
        assert_eq!(after_eof, 0);

        // Direct InputDecoder check: on_idle_timeout() clears both paste_tainted and sgr_state.
        let mut dec = InputDecoder::new();
        assert_eq!(
            dec.decode(b"\x1b[201~", false),
            DecodeStep::Emit(Event::PasteEnd, 6)
        );
        assert_eq!(
            dec.decode(b"\x1b[<0;10;5", true),
            DecodeStep::Emit(Event::None, 9)
        );
        assert_eq!(dec.idle_timeout_ms(), 50);
        dec.on_idle_timeout();
        assert!(!dec.is_paste_tainted());
        assert_eq!(dec.idle_timeout_ms(), -1);
        assert_eq!(
            drain_decoder(&mut dec, b"Make", false),
            vec![
                Event::Char('M'),
                Event::Char('a'),
                Event::Char('k'),
                Event::Char('e')
            ]
        );

        // Active paste (`in_paste == true`) malformed CSI discard still discards cleanly
        // and never swallows PASTE_END (`\x1b[201~`).
        let mut dec_p = InputDecoder::new();
        assert_eq!(
            drain_decoder(&mut dec_p, b"\x1b[200~A\x1b[<0;10;:5MB\x1b[201~", false),
            vec![
                Event::PasteChar('A'),
                Event::PasteChar('B'),
                Event::PasteEnd
            ]
        );
        dec_p.on_idle_timeout();
        assert_eq!(
            drain_decoder(&mut dec_p, b"\x1b[200~A\x1b[<0;10;:5\x1b[201~", false),
            vec![Event::PasteChar('A'), Event::PasteEnd]
        );
        dec_p.on_idle_timeout();
        assert_eq!(
            drain_decoder(&mut dec_p, b"\x1b[200~A\x1b[<0;10;", false),
            vec![Event::PasteChar('A')]
        );
        assert_eq!(drain_decoder(&mut dec_p, b":5", false), vec![]);
        assert_eq!(
            drain_decoder(&mut dec_p, b"MB\x1b[201~", false),
            vec![Event::PasteChar('B'), Event::PasteEnd]
        );
        dec_p.on_idle_timeout();
        assert_eq!(
            drain_decoder(&mut dec_p, b"\x1b[200~A\x1b[<0;10;", false),
            vec![Event::PasteChar('A')]
        );
        assert_eq!(drain_decoder(&mut dec_p, b":5", false), vec![]);
        assert_eq!(
            drain_decoder(&mut dec_p, b"\x1b[201~", false),
            vec![Event::PasteEnd]
        );
    }
}
