//! Zero-`unsafe` 64 KiB file preview and 1 MiB UTF-8 editor with exact CRLF/LF
//! preservation and hardened atomic saves.

use frn0::crlf::LineEnding;
use frn0::editor_buf::EditorState;
use frn0::input::Event;
use frn0::path::{MAX_PATH_BYTES, strip_path_prefix};
use frn0::sanitize::{is_valid_utf8_no_nul, trim_utf8_tail};
use frn0::simd::count_newlines_sse2;

use crate::safe_fs::{FileId, FsError, RootDir, read_bounded};
use crate::sys::{MmapBytes, OwnedFd};
use crate::tree::EntryKind;

pub const PREVIEW_CAP: usize = 64 * 1024;
const PREVIEW_PATH_OFF: usize = PREVIEW_CAP;
const PREVIEW_ARENA_CAP: usize = PREVIEW_CAP + MAX_PATH_BYTES + 1;
pub const EDIT_CAP: usize = 1024 * 1024;
const SAVE_OFF: usize = EDIT_CAP;
const SAVE_CAP: usize = EDIT_CAP + 4096;
const ORIG_OFF: usize = SAVE_OFF + SAVE_CAP;
const ORIG_CAP: usize = EDIT_CAP;
const PATH_OFF: usize = ORIG_OFF + ORIG_CAP;
const PATH_CAP: usize = MAX_PATH_BYTES + 1;
const XATTR_OFF: usize = PATH_OFF + PATH_CAP;
const XATTR_CAP: usize = 128 * 1024;
const SNAP_OFF: usize = XATTR_OFF + XATTR_CAP;
const SNAP_CAP: usize = 128 * 1024;
const EDITOR_ARENA_CAP: usize = SNAP_OFF + SNAP_CAP;
const ERR_TOO_LARGE: &[u8] = b"refused: exceeds 1 MiB limit";

// -----------------------------------------------------------------------------
// Bounded Preview Arena (64 KiB)
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub enum PreviewState {
    Empty,
    Binary {
        total_size: u64,
    },
    Refused(&'static [u8]),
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
            PreviewState::Text { len, .. } => self
                .arena
                .as_slice()
                .get(..len)
                .unwrap_or_else(|| crate::bad_arena_view()),
            _ => &[],
        }
    }

    pub fn load(&mut self, root: &RootDir, rel_path: &[u8], kind: EntryKind) {
        if kind == EntryKind::Dir {
            // Keep the last file shown in the right pane when moving onto a folder (matching `frn`).
            return;
        }
        self.scroll_line = 0;
        self.path_len = frn0::copy_trunc(
            &mut self.arena.as_mut_slice()[PREVIEW_PATH_OFF..PREVIEW_PATH_OFF + MAX_PATH_BYTES],
            rel_path,
        );
        match kind {
            EntryKind::Symlink => self.state = PreviewState::Refused(FsError::SymlinkBlocked.short_msg()),
            EntryKind::Other => self.state = PreviewState::Refused(FsError::NotRegularFile.short_msg()),
            _ => self.reload(root),
        }
    }

    /// Reads the regular file at the stored path again (same path, fresh content).
    #[inline(never)]
    pub fn reload(&mut self, root: &RootDir) {
        let mut id = FileId::zeroed();
        self.state = match root.open_regular_file(self.rel_path(), &mut id) {
            Err(e) => PreviewState::Refused(e.short_msg()),
            Ok(fd) => match read_bounded(fd.raw(), &mut self.arena.as_mut_slice()[..PREVIEW_CAP]) {
                Err(e) => PreviewState::Refused(e.short_msg()),
                Ok(n) => {
                    let raw = &self.arena.as_slice()[..n];
                    let valid_len = trim_utf8_tail(raw, id.size > n as u64);
                    let slice = &raw[..valid_len];
                    if !is_valid_utf8_no_nul(slice) {
                        PreviewState::Binary {
                            total_size: id.size,
                        }
                    } else {
                        let lc = if slice.is_empty() {
                            0
                        } else {
                            count_newlines_sse2(slice) + usize::from(slice.last() != Some(&b'\n'))
                        };
                        if self.scroll_line >= lc {
                            self.scroll_line = lc.saturating_sub(1);
                        }
                        PreviewState::Text {
                            len: valid_len,
                            line_count: lc,
                            total_size: id.size,
                            partial: id.size > n as u64,
                        }
                    }
                }
            },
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
    pub state: EditorState,
    pub file_id: FileId,
}

pub enum SaveErr {
    Msg(&'static [u8]),
    FatalSigMask,
}

impl Editor {
    #[inline(never)]
    pub fn new() -> Self {
        Self {
            arena: MmapBytes::alloc(),
            path_len: 0,
            orig_len: 0,
            state: EditorState::new(),
            file_id: FileId::zeroed(),
        }
    }

    #[inline]
    fn text_slice(&self) -> &[u8] {
        &self.arena.as_slice()[..EDIT_CAP]
    }

    pub fn text(&self) -> &[u8] {
        self.arena
            .as_slice()
            .get(..self.state.len)
            .unwrap_or_else(|| crate::bad_arena_view())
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

    pub fn line_ending(&self) -> LineEnding {
        self.state.line_ending
    }

    /// Reads and validates a pinned regular file into `SAVE_OFF` via `pread64(0)`.
    /// When `commit == false`, validates non-destructively without modifying any open/dirty document.
    #[inline(never)]
    pub fn load_or_validate_fd(
        &mut self,
        root: &RootDir,
        rel_path: &[u8],
        fd: &OwnedFd,
        id: &FileId,
        commit: bool,
    ) -> Result<(), &'static [u8]> {
        if commit && (rel_path.is_empty() || rel_path.len() > MAX_PATH_BYTES) {
            return Err(FsError::InvalidPath.short_msg());
        }
        if id.size > EDIT_CAP as u64 {
            return Err(ERR_TOO_LARGE);
        }
        let arena = self.arena.as_mut_slice();
        let n = read_bounded(fd.raw(), &mut arena[SAVE_OFF..SAVE_OFF + EDIT_CAP + 1])
            .map_err(|e| e.short_msg())?;
        if n > EDIT_CAP {
            return Err(ERR_TOO_LARGE);
        }
        let mut post_id = FileId::zeroed();
        root.stat_fd_into(fd.raw(), &mut post_id).map_err(|e| e.short_msg())?;
        if !post_id.same_version(id) || post_id.size != n as u64 {
            return Err(b"file changed while loading");
        }
        let (text_buf, rest) = arena.split_at_mut(SAVE_OFF);
        self.state.load_raw_opt(&rest[..n], text_buf, commit)?;
        if !commit {
            return Ok(());
        }
        frn0::copy_within_bytes(arena, SAVE_OFF..SAVE_OFF + n, ORIG_OFF);
        self.path_len = frn0::copy_trunc(&mut arena[PATH_OFF..PATH_OFF + MAX_PATH_BYTES], rel_path);
        self.orig_len = n;
        self.file_id = post_id;
        Ok(())
    }

    #[inline(never)]
    pub fn load_file(&mut self, root: &RootDir, rel_path: &[u8]) -> Result<(), &'static [u8]> {
        if rel_path.is_empty() || rel_path.len() > MAX_PATH_BYTES {
            return Err(FsError::InvalidPath.short_msg());
        }
        let mut id = FileId::zeroed();
        let fd = root
            .open_regular_file(rel_path, &mut id)
            .map_err(|e| e.short_msg())?;
        self.load_or_validate_fd(root, rel_path, &fd, &id, true)
    }

    pub fn save(&mut self, root: &RootDir) -> Result<(&'static [u8], bool), SaveErr> {
        if !self.state.loaded {
            return Err(SaveErr::Msg(b"no file open"));
        }
        let arena = self.arena.as_mut_slice();
        let (text_buf, rest) = arena.split_at_mut(SAVE_OFF);
        // Enforce 1 MiB limit on the final CRLF-expanded on-disk payload.
        let Some(ser_len) = self.state.serialize(text_buf, &mut rest[..EDIT_CAP]) else {
            return Err(SaveErr::Msg(ERR_TOO_LARGE));
        };
        let (ro, rw) = arena.split_at_mut(XATTR_OFF);
        let (xattr_buf, snap_buf) = rw.split_at_mut(XATTR_CAP);
        let mut new_id = FileId::zeroed();
        let res = root.atomic_save(
            &ro[PATH_OFF..PATH_OFF + self.path_len],
            &self.file_id,
            &ro[ORIG_OFF..ORIG_OFF + self.orig_len],
            &ro[SAVE_OFF..SAVE_OFF + ser_len],
            xattr_buf,
            snap_buf,
            &mut new_id,
        );
        match res {
            Ok(outcome) => {
                frn0::copy_within_bytes(arena, SAVE_OFF..SAVE_OFF + ser_len, ORIG_OFF);
                self.orig_len = ser_len;
                self.file_id = new_id;
                self.state.dirty = false;
                Ok((outcome.note.unwrap_or(b"saved"), outcome.has_warning))
            }
            Err(FsError::FatalSigMask) => Err(SaveErr::FatalSigMask),
            Err(e) => Err(SaveErr::Msg(e.short_msg())),
        }
    }

    pub fn clear(&mut self) {
        self.state = EditorState::new();
        self.file_id = FileId::zeroed();
        self.path_len = 0;
        self.orig_len = 0;
    }

    /// Updates `rel_path` after renaming the open file or one of its ancestor directories.
    /// Ancestor renames NEVER modify `file_id.ctime`; direct renames of the open file ONLY
    /// apply a worker-verified `(ctime_sec, ctime_nsec)` captured on the pinned descriptor.
    #[inline(never)]
    pub fn on_renamed(&mut self, old_rel: &[u8], new_rel: &[u8], ctime_update: Option<(i64, u32)>) {
        if !self.state.loaded {
            return;
        }
        let Some(suffix) = strip_path_prefix(self.rel_path(), old_rel) else {
            return;
        };
        let (is_exact, suffix_len) = (suffix.is_empty(), suffix.len());
        let new_len = new_rel.len() + suffix_len;
        if new_len > MAX_PATH_BYTES {
            return;
        }
        let arena = self.arena.as_mut_slice();
        frn0::copy_trunc(&mut arena[SAVE_OFF..], new_rel);
        if suffix_len > 0 {
            frn0::copy_within_bytes(
                arena,
                PATH_OFF + old_rel.len()..PATH_OFF + self.path_len,
                SAVE_OFF + new_rel.len(),
            );
        }
        frn0::copy_within_bytes(arena, SAVE_OFF..SAVE_OFF + new_len, PATH_OFF);
        self.path_len = new_len;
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
        let arena = self.arena.as_mut_slice();
        let sep = usize::from(old_root.last() != Some(&b'/'));
        let full_len = old_root.len() + sep + self.path_len;
        if full_len > SAVE_CAP {
            return false;
        }
        frn0::copy_trunc(&mut arena[SAVE_OFF..], old_root);
        if sep == 1 {
            arena[SAVE_OFF + old_root.len()] = b'/';
        }
        frn0::copy_within_bytes(
            arena,
            PATH_OFF..PATH_OFF + self.path_len,
            SAVE_OFF + old_root.len() + sep,
        );

        let full = &arena[SAVE_OFF..SAVE_OFF + full_len];
        let under = if new_root_path == b"/" { &b""[..] } else { new_root_path };
        let rel_start = match strip_path_prefix(full, under) {
            Some(rest) if rest.len() > 1 => full_len - rest.len() + 1,
            _ => return false,
        };
        let new_rel_len = full_len - rel_start;
        if new_rel_len == 0 || new_rel_len > MAX_PATH_BYTES {
            return false;
        }
        let mut st = FileId::zeroed();
        if new_root.stat_rel_into(&arena[SAVE_OFF + rel_start..SAVE_OFF + full_len], &mut st).is_err()
            || !st.same_inode(&self.file_id)
        {
            return false;
        }
        frn0::copy_within_bytes(arena, SAVE_OFF + rel_start..SAVE_OFF + full_len, PATH_OFF);
        self.path_len = new_rel_len;
        true
    }

    pub fn line_count(&self) -> usize {
        self.state.line_count(self.text_slice())
    }

    pub fn cursor_line_col(&self) -> (usize, usize) {
        self.state.cursor_line_col(self.text_slice())
    }

    pub fn set_cursor(&mut self, pos: usize) {
        let s = &mut self.state;
        s.set_cursor(&self.arena.as_slice()[..EDIT_CAP], pos);
    }

    pub fn goto_line_col(&mut self, line_1: usize, col_1: usize) {
        let s = &mut self.state;
        s.goto_line_col(&self.arena.as_slice()[..EDIT_CAP], line_1, col_1);
    }

    pub fn ensure_cursor_visible(&mut self, view_rows: usize, text_cols: usize) {
        let s = &mut self.state;
        s.ensure_cursor_visible(&self.arena.as_slice()[..EDIT_CAP], view_rows, text_cols);
    }

    #[inline(never)]
    pub fn handle_key(&mut self, ev: Event, page: isize) -> Result<bool, ()> {
        let s = &mut self.state;
        let buf = &mut self.arena.as_mut_slice()[..EDIT_CAP];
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
                if !s.insert_char(buf, ch) {
                    return Err(());
                }
                edited = true;
            }
            _ => {}
        }
        Ok(edited)
    }
}
