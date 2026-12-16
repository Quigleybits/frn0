//! Zero-`unsafe` 64 KiB file preview and 1 MiB UTF-8 editor with exact CRLF/LF
//! preservation and hardened atomic saves.

use frn0::crlf::LineEnding;
use frn0::editor_buf::{EditorState, LoadFailure};
use frn0::input::Event;
use frn0::path::{MAX_PATH_BYTES, strip_path_prefix};
use frn0::sanitize::{is_valid_utf8_no_nul, trim_utf8_tail};
use frn0::simd::count_newlines_sse2;

use crate::Status;
use crate::safe_fs::{FileId, FsError, RootDir, read_bounded};
use crate::sys::{MmapBytes, OwnedFd};
use crate::tree::EntryKind;

pub const PREVIEW_CAP: usize = 64 * 1024;
const PREVIEW_PATH_OFF: usize = PREVIEW_CAP;
const PREVIEW_ARENA_CAP: usize = PREVIEW_CAP + MAX_PATH_BYTES + 1;
pub const EDIT_CAP: usize = 1024 * 1024;
const RAW_SLOT_CAP: usize = EDIT_CAP + 4096;
const RAW0_OFF: usize = EDIT_CAP;
const RAW1_OFF: usize = RAW0_OFF + RAW_SLOT_CAP;
const PATH_OFF: usize = RAW1_OFF + RAW_SLOT_CAP;
const PATH_CAP: usize = MAX_PATH_BYTES + 1;
const XATTR_OFF: usize = PATH_OFF + PATH_CAP;
const XATTR_CAP: usize = 128 * 1024;
const SNAP_OFF: usize = XATTR_OFF + XATTR_CAP;
const SNAP_CAP: usize = 128 * 1024;
const EDITOR_ARENA_CAP: usize = SNAP_OFF + SNAP_CAP;

// -----------------------------------------------------------------------------
// Bounded Preview Arena (64 KiB)
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub enum PreviewState {
    Empty,
    Binary {
        total_size: u64,
    },
    Refused(usize),
    Text {
        len: usize,
        line_count: usize,
        total_size: u64,
        partial: bool,
    },
}

pub struct Preview {
    arena: MmapBytes<PREVIEW_ARENA_CAP>,
    path_len: usize,
    pub scroll_line: usize,
    pub state: PreviewState,
}

impl Preview {
    #[inline(never)]
    pub fn new() -> Self {
        Self {
            arena: MmapBytes::alloc(),
            path_len: 0,
            scroll_line: 0,
            state: PreviewState::Empty,
        }
    }

    pub fn clear(&mut self) {
        self.state = PreviewState::Empty;
        self.path_len = 0;
        self.scroll_line = 0;
    }

    pub fn has_file(&self) -> bool {
        self.path_len > 0 && !matches!(self.state, PreviewState::Empty)
    }

    pub fn rel_path(&self) -> &[u8] {
        self.arena
            .as_slice()
            .get(PREVIEW_PATH_OFF..PREVIEW_PATH_OFF + self.path_len)
            .unwrap_or_else(|| crate::bad_arena_view())
    }

    pub fn filename(&self) -> &[u8] {
        basename_of(self.rel_path())
    }

    pub fn text(&self) -> &[u8] {
        match self.state {
            PreviewState::Text { len, .. } => crate::checked_prefix(self.arena.as_slice(), len),
            _ => &[],
        }
    }

    fn decode_refusal(&mut self, err: FsError) -> usize {
        let (out, _) = self.arena.as_mut_slice().split_at_mut(crate::ERROR_MAX);
        err.short_msg().decode(0, out)
    }

    pub fn refusal(&self, len: usize) -> &[u8] {
        crate::checked_prefix(self.arena.as_slice(), len)
    }

    pub fn load(&mut self, root: &RootDir, rel_path: &[u8], kind: EntryKind) {
        if kind == EntryKind::Dir {
            // Keep the last file shown in the right pane when moving onto a folder (matching `frn`).
            return;
        }
        self.set_path(rel_path);
        let err = match kind {
            EntryKind::Symlink => FsError::SymlinkBlocked,
            EntryKind::Other => FsError::NotRegularFile,
            _ => return self.reload(root, None),
        };
        self.state = PreviewState::Refused(self.decode_refusal(err));
    }

    pub fn set_path(&mut self, rel_path: &[u8]) {
        self.scroll_line = 0;
        self.path_len = frn0::copy_trunc(
            &mut self.arena.as_mut_slice()[PREVIEW_PATH_OFF..PREVIEW_PATH_OFF + MAX_PATH_BYTES],
            rel_path,
        );
    }

    /// Only a freshly committed editor has a verified snapshot of the requested file.
    #[inline(never)]
    pub fn reload(&mut self, root: &RootDir, fresh: Option<&Editor>) {
        let (n, total_size) = if let Some(ed) = fresh {
            let raw = ed.orig_bytes();
            let n = raw.len().min(PREVIEW_CAP);
            let (dst, _) = self.arena.as_mut_slice().split_at_mut(n);
            dst.copy_from_slice(crate::checked_prefix(raw, n));
            (n, ed.file_id.size)
        } else {
            let mut id = FileId::zeroed();
            let file = root.open_regular_file(self.rel_path(), &mut id);
            let dst = &mut self.arena.as_mut_slice()[..PREVIEW_CAP];
            match file.and_then(|fd| read_bounded(fd.raw(), dst)) {
                Ok(n) => (n, id.size),
                Err(e) => {
                    self.state = PreviewState::Refused(self.decode_refusal(e));
                    return;
                }
            }
        };
        let raw = crate::checked_prefix(self.arena.as_slice(), n);
        let partial = total_size > n as u64;
        let len = trim_utf8_tail(raw, partial);
        let slice = crate::checked_prefix(raw, len);
        self.state = if fresh.is_none() && !is_valid_utf8_no_nul(slice) {
            PreviewState::Binary { total_size }
        } else {
            let tail = slice.last().is_some_and(|&b| b != b'\n');
            let line_count = count_newlines_sse2(slice) + usize::from(tail);
            self.scroll_line = self.scroll_line.min(line_count.saturating_sub(1));
            PreviewState::Text {
                len,
                line_count,
                total_size,
                partial,
            }
        };
    }
}

fn basename_of(p: &[u8]) -> &[u8] {
    &p[frn0::path::last_slash_plus_one(p)..]
}

// -----------------------------------------------------------------------------
// Bounded UTF-8 Text Editor (1 MiB) wrapping `frn0_core::editor_buf::EditorState`
// -----------------------------------------------------------------------------

pub struct Editor {
    arena: MmapBytes<EDITOR_ARENA_CAP>,
    path_len: usize,
    orig_len: usize,
    // Flip only after a committed load or a verified save. Start with slot 1 free.
    orig_slot: bool,
    // The event loop flushes paste before reusing the work slot for anything else.
    paste_len: usize,
    pub state: EditorState,
    pub file_id: FileId,
    /// The document has no file on disk yet, so the first save must create it.
    pub is_new: bool,
}

struct Buffers<'a> {
    text: &'a mut [u8],
    orig: &'a [u8],
    work: &'a mut [u8],
    path: &'a mut [u8],
    aux: &'a mut [u8],
}

#[inline(always)]
fn buffers(arena: &mut MmapBytes<EDITOR_ARENA_CAP>, orig_slot: bool) -> Buffers<'_> {
    let (text, rest) = arena.as_mut_slice().split_at_mut(EDIT_CAP);
    let (a, rest) = rest.split_at_mut(RAW_SLOT_CAP);
    let (b, rest) = rest.split_at_mut(RAW_SLOT_CAP);
    let (path, aux) = rest.split_at_mut(PATH_CAP);
    let (orig, work) = if orig_slot { (b, a) } else { (a, b) };
    Buffers {
        text,
        orig,
        work,
        path,
        aux,
    }
}

pub enum SaveErr {
    Msg(Status),
    FatalSigMask,
}

impl Editor {
    #[inline(never)]
    pub fn new() -> Self {
        Self {
            arena: MmapBytes::alloc(),
            path_len: 0,
            orig_len: 0,
            orig_slot: false,
            paste_len: 0,
            state: EditorState::new(),
            file_id: FileId::zeroed(),
            is_new: false,
        }
    }

    #[inline(never)]
    pub fn text(&self) -> &[u8] {
        crate::checked_prefix(self.arena.as_slice(), self.state.len)
    }

    pub fn rel_path(&self) -> &[u8] {
        self.arena
            .as_slice()
            .get(PATH_OFF..PATH_OFF + self.path_len)
            .unwrap_or_else(|| crate::bad_arena_view())
    }

    pub fn filename(&self) -> &[u8] {
        basename_of(self.rel_path())
    }

    fn orig_bytes(&self) -> &[u8] {
        let start = if self.orig_slot { RAW1_OFF } else { RAW0_OFF };
        &self.arena.as_slice()[start..start + self.orig_len]
    }

    pub fn line_ending(&self) -> LineEnding {
        self.state.line_ending
    }

    /// Reads and validates a pinned regular file in the idle raw slot.
    /// When `commit == false`, validates non-destructively without modifying any open/dirty document.
    #[inline(never)]
    pub fn load_or_validate_fd(
        &mut self,
        root: &RootDir,
        rel_path: &[u8],
        fd: &OwnedFd,
        id: &FileId,
        commit: bool,
    ) -> Result<(), Status> {
        if commit && (rel_path.is_empty() || rel_path.len() > MAX_PATH_BYTES) {
            return Err(FsError::InvalidPath.short_msg());
        }
        if id.size > EDIT_CAP as u64 {
            return Err(Status::OVERSIZE);
        }
        let b = buffers(&mut self.arena, self.orig_slot);
        let n = read_bounded(fd.raw(), &mut b.work[..EDIT_CAP + 1]).map_err(|e| e.short_msg())?;
        if n > EDIT_CAP {
            return Err(Status::OVERSIZE);
        }
        let mut post_id = FileId::zeroed();
        root.stat_fd_into(fd.raw(), &mut post_id).map_err(|e| e.short_msg())?;
        if !post_id.same_version(id) || post_id.size != n as u64 {
            return Err(Status::CHANGED);
        }
        self.state.try_load_raw(crate::checked_prefix(b.work, n), b.text, commit).map_err(|e| match e {
            LoadFailure::Binary => Status::BINARY,
            LoadFailure::Mixed => Status::MIXED,
            LoadFailure::Exceeds => Status::EXCEEDS,
        })?;
        if !commit {
            return Ok(());
        }
        self.path_len = frn0::copy_trunc(b.path, rel_path);
        self.commit_original(n, post_id);
        Ok(())
    }

    #[inline(never)]
    pub fn load_file(&mut self, root: &RootDir, rel_path: &[u8]) -> Result<(), Status> {
        if rel_path.is_empty() || rel_path.len() > MAX_PATH_BYTES {
            return Err(FsError::InvalidPath.short_msg());
        }
        let mut id = FileId::zeroed();
        let fd = root
            .open_regular_file(rel_path, &mut id)
            .map_err(|e| e.short_msg())?;
        self.load_or_validate_fd(root, rel_path, &fd, &id, true)
    }

    /// Opens an empty LF document for `rel_path`. Nothing reaches the disk before the first save.
    pub fn load_new(&mut self, rel_path: &[u8]) {
        self.clear();
        self.state.loaded = true;
        self.is_new = true;
        self.path_len = frn0::copy_trunc(buffers(&mut self.arena, self.orig_slot).path, rel_path);
    }

    #[inline(never)]
    fn commit_original(&mut self, len: usize, id: FileId) {
        self.orig_slot = !self.orig_slot;
        self.orig_len = len;
        self.file_id = id;
        self.is_new = false;
        self.paste_len = 0;
        self.state.dirty = false;
    }

    pub fn save(&mut self, root: &RootDir) -> Result<(Status, bool), SaveErr> {
        if !self.state.loaded {
            return Err(SaveErr::Msg(Status::NOFILE));
        }
        let b = buffers(&mut self.arena, self.orig_slot);
        let orig = crate::checked_prefix(b.orig, self.orig_len);
        let path = crate::checked_prefix(b.path, self.path_len);
        // Enforce 1 MiB limit on the final CRLF-expanded on-disk payload.
        let Some(ser_len) = self.state.serialize(b.text, &mut b.work[..EDIT_CAP]) else {
            return Err(SaveErr::Msg(Status::OVERSIZE));
        };
        let (attrs, snap) = b.aux.split_at_mut(XATTR_CAP);
        let data = crate::checked_prefix(b.work, ser_len);
        let mut new_id = FileId::zeroed();
        match root.atomic_save(path, self.is_new, &self.file_id, orig, data, attrs, snap, &mut new_id) {
            Ok(outcome) => {
                self.commit_original(ser_len, new_id);
                Ok((outcome.note, outcome.has_warning))
            }
            Err(FsError::FatalSigMask) => Err(SaveErr::FatalSigMask),
            Err(e) => Err(SaveErr::Msg(e.short_msg())),
        }
    }

    pub fn clear(&mut self) {
        self.state = EditorState::new();
        self.file_id = FileId::zeroed();
        self.is_new = false;
        self.path_len = 0;
        self.orig_len = 0;
        self.paste_len = 0;
    }

    /// Updates `rel_path` after renaming the open file or one of its ancestor directories.
    /// Ancestor renames NEVER modify `file_id.ctime`; direct renames of the open file ONLY
    /// apply a worker-verified `(ctime_sec, ctime_nsec)` captured on the pinned descriptor.
    #[inline(never)]
    pub fn on_renamed(&mut self, old_rel: &[u8], new_rel: &[u8], ctime_update: Option<(i64, u32)>) {
        if !self.state.loaded || self.is_new {
            return;
        }
        let Some(suffix) = strip_path_prefix(self.rel_path(), old_rel) else {
            return;
        };
        let is_exact = suffix.is_empty();
        let path = &mut self.arena.as_mut_slice()[PATH_OFF..PATH_OFF + MAX_PATH_BYTES];
        if !frn0::replace_range(path, &mut self.path_len, 0, old_rel.len(), new_rel) {
            return;
        }
        if is_exact {
            if let Some((sec, nsec)) = ctime_update {
                self.file_id.ctime_sec = sec;
                self.file_id.ctime_nsec = nsec;
            }
        }
    }

    /// Rebases the loaded document's relative path when switching from `old_root` to `new_root`,
    /// verifying BOTH lexical containment AND that `new_root` (`RESOLVE_NO_XDEV`) still reaches
    /// the exact same file inode. Commits atomically on `true` and leaves state unchanged on `false`.
    #[inline(never)]
    pub fn rebase_root(
        &mut self,
        new_root: &RootDir,
        old_root: &[u8],
        new_root_path: &[u8],
    ) -> bool {
        if !self.state.loaded {
            return true;
        }
        if self.is_new {
            return false;
        }
        let Buffers { work, path, .. } = buffers(&mut self.arena, self.orig_slot);
        let mut full = frn0::BufCursor::new(work, RAW_SLOT_CAP);
        full.push(old_root);
        if old_root.last() != Some(&b'/') {
            full.push(b"/");
        }
        full.push(crate::checked_prefix(path, self.path_len));
        let Some(len) = full.finish() else {
            return false;
        };
        let under = if new_root_path == b"/" { &b""[..] } else { new_root_path };
        let Some([b'/', rel @ ..]) = strip_path_prefix(crate::checked_prefix(work, len), under) else {
            return false;
        };
        let mut st = FileId::zeroed();
        if rel.is_empty()
            || rel.len() > MAX_PATH_BYTES
            || new_root.stat_rel_into(rel, &mut st).is_err()
            || !st.same_inode(&self.file_id)
        {
            return false;
        }
        self.path_len = frn0::copy_trunc(path, rel);
        true
    }

    pub fn line_count(&self) -> usize {
        self.state.lines
    }

    pub fn set_cursor(&mut self, pos: usize) {
        let s = &mut self.state;
        s.set_cursor(&self.arena.as_slice()[..EDIT_CAP], pos);
    }

    pub fn goto_line_col(&mut self, line_1: usize, col_1: usize) {
        let s = &mut self.state;
        s.goto_line_col(&self.arena.as_slice()[..EDIT_CAP], line_1, col_1);
    }

    pub fn ensure_cursor_visible(&mut self, view_rows: usize, text_cols: usize) -> (usize, usize) {
        let s = &mut self.state;
        s.ensure_cursor_visible(&self.arena.as_slice()[..EDIT_CAP], view_rows, text_cols)
    }

    pub fn flush_paste(&mut self) -> bool {
        let b = buffers(&mut self.arena, self.orig_slot);
        self.state.flush_paste(b.text, b.work, &mut self.paste_len)
    }

    #[inline(never)]
    pub fn handle_key(&mut self, ev: Event, page: isize) -> Result<bool, ()> {
        let s = &mut self.state;
        let b = buffers(&mut self.arena, self.orig_slot);
        let buf = b.text;
        let mut edited = false;
        match ev {
            Event::Left | Event::Right => s.move_h(buf, ev == Event::Right),
            Event::Up | Event::Down | Event::PgUp | Event::PgDn => {
                s.move_vertical(buf, ev.nav_delta(page))
            }
            Event::Home => s.move_home(buf),
            Event::End => s.move_end(buf),
            Event::Backspace | Event::Delete => edited = s.delete_h(buf, ev == Event::Delete),
            Event::Enter | Event::Tab | Event::Char(_) | Event::PasteChar(_) => {
                let ch = match ev {
                    Event::Enter => '\n',
                    Event::Tab => '\t',
                    Event::Char(c) | Event::PasteChar(c)
                        if (c >= ' ' && c != '\x7f') || c == '\n' || c == '\t' =>
                    {
                        c
                    }
                    _ => return Ok(false),
                };
                edited = match ev {
                    Event::PasteChar(_) => s.queue_paste(EDIT_CAP, b.work, &mut self.paste_len, ch),
                    _ => s.insert_char(buf, ch),
                };
                if !edited {
                    return Err(());
                }
            }
            _ => {}
        }
        Ok(edited)
    }
}
