#![no_std]
#![no_main]
#![deny(unsafe_code)]

mod edit;
mod safe_fs;
mod sys;
mod term;
mod tree;

use frn0::crlf::LineEnding;
use frn0::editor_buf::{find_line_end as line_end, skip_lines};
use frn0::field::LineField;
use frn0::input::{
    Event, MOUSE_LEFT_DOWN, MOUSE_LEFT_DRAG, MOUSE_LEFT_UP, MOUSE_WHEEL_DOWN, MOUSE_WHEEL_UP,
    unpack_mouse,
};
use frn0::path::{
    CliAction, CliErr, ExternalOpener, MAX_OSC52_BYTES, MAX_PATH_BYTES, encode_osc52, expand_user_path,
    external_opener_for_name, has_unsafe_path_chars, is_path_ancestor_or_eq, last_slash_plus_one,
    parse_cli_args, path_display_name, resolve_trash_dir, split_parent_basename, validate_single_component,
};
use frn0::{copy_trunc, trim_ascii_start};

use crate::edit::{Editor, Preview, PreviewState, SaveErr};
use crate::safe_fs::{
    CopyResolveErr, FileId, FsError, InodeId, PendingSwitch, PinnedItem, RootDir, TARGET_DIR_ONLY,
    open_cli_target, open_path_target, open_target,
};
use crate::sys::{
    MmapBytes, MmapVec, OwnedFd, S_IFMT, S_IFREG, STDERR_FD, STDOUT_FD, WlCopyOutcome, run_wl_copy,
    write_all,
};
use crate::term::{
    FrameBuf, InputReader, SGR_BLUE, SGR_BLUE_BOLD, SGR_BLUE_REV, SGR_BOLD, SGR_DIM, SGR_GREEN,
    SGR_RED, SGR_RESET, SGR_REV, SGR_YELLOW, Terminal,
};
use crate::tree::{Entry, EntryKind, Tree, list_subdirs_matching};

const VERSION_LINE: &[u8] = concat!("frn0 ", env!("CARGO_PKG_VERSION"), "\n").as_bytes();
const VERSION_STR: &[u8] = VERSION_LINE.split_at(VERSION_LINE.len() - 1).0;
const VERSION_COLORED: &[u8] = concat!(
    "\x1b[38;2;137;144;155mfrn0\x1b[90m ",
    env!("CARGO_PKG_VERSION"),
    "\x1b[0m"
)
.as_bytes();
const HELP_CLI: &[u8] = b"Usage: frn0 [+LINE[:COL]] [DIR | FILE[:LINE[:COL]]]\n\
  PATH       Directory or file to edit (default: .)\n\
  --version  Print version\n\
  --help     Print help\n";

const START_TREE: usize = 30;
const MIN_TREE: usize = 12;

// 10 disjoint 4096-byte path slots + 200 KiB scratch in one anonymous mmap (zero stack probes!).
const SLOT_SZ: usize = 4096;
const SLOTS_N: usize = 10;
const SCRATCH_CAP: usize = 200 * 1024;
const UI_ARENA_CAP: usize = SLOT_SZ * SLOTS_N + SCRATCH_CAP;

const S_ROOT: usize = 0;
const S_HOME: usize = 1;
const S_FIELD: usize = 2;
const S_HINT: usize = 3;
const S_TARGET: usize = 4;
const S_TAB: usize = 5;
const S_TMP1: usize = 6;
const S_TMP2: usize = 7;
const S_TRASH: usize = 8;
const S_STATUS: usize = 9;
const STATUS_TEXT: usize = 320; // Reserve the prefix for a name or a Trash detail.

const MAX_TAB_MATCHES: usize = 128;
const POOL_UI_OFF: usize = SLOTS_N * SLOT_SZ + 16 * 1024;

// Zero is empty, followed by FsError discriminants plus one, then generated status IDs.
#[derive(Clone, Copy)]
struct Status(u8);

impl Status {
    const EMPTY: Self = Self(0);

    #[inline(never)]
    fn decode(self, start: usize, out: &mut [u8]) -> usize {
        if self.0 == 0 {
            return start;
        }
        let mut id = self.0;
        let mut rest = STATUS_STREAM;
        while let Some((&len, data)) = rest.split_first() {
            if len == 0 {
                break;
            }
            let Some((msg, tail)) = data.split_at_checked(usize::from(len)) else {
                break;
            };
            if id == 1 {
                return expand_bpe(msg, out, start);
            }
            rest = tail;
            id -= 1;
        }
        expand_bpe(b"i/o error", out, start)
    }
}

include!(concat!(env!("OUT_DIR"), "/help_bpe.rs"));
const _: () = assert!(STATUS_TEXT + 2 * 64 <= SLOT_SZ);
const _: () = assert!(ERROR_COUNT == FsError::FatalSigMask as usize + 1 && HELP_LEN <= SLOT_SZ);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Focus {
    Tree,
    Editor,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RightMode {
    Help,
    Editor,
    Preview,
}

enum FieldMode {
    None,
    PathBar,
    Rename(PinnedItem),
    NewItem { dir_fd: OwnedFd, dir_id: InodeId },
}

struct PendingDelete {
    pin: PinnedItem,
    rel_len: usize,
    name_off: usize,
}

#[derive(Clone, Copy)]
enum PromptAction {
    Quit,
    OpenTreeFile,
    SwitchRoot,
    Delete,
}

#[derive(Clone, Copy)]
enum AfterName {
    /// Enter opens a newly created file and stays on the tree after a rename.
    Enter,
    Move(isize),
    Edit,
}

const MOUSE_IDLE: u8 = 0;
const MOUSE_DIVIDER: u8 = 1;
const MOUSE_SEL_PREVIEW: u8 = 2;
const MOUSE_SEL_EDITOR: u8 = 3;

const RMODE_OTHER: u8 = 0;
const RMODE_HELP: u8 = 1;
const RMODE_PREVIEW_TEXT: u8 = 2;
const RMODE_EDITOR: u8 = 3;

// Two decoded records fit in 128 bytes. A name or Trash detail uses at most STATUS_TEXT.
#[derive(Default)]
struct StatusLine {
    name_len: u16,
    text_len: u8,
    sgr: u8,
}

#[repr(C)]
struct App {
    // Hot small fields + ui + root + frame FIRST (offsets < 0x80 -> 1-byte x86 disp8 encoding!).
    frame: FrameBuf,
    ui: MmapBytes<UI_ARENA_CAP>,
    focus: Focus,
    mouse_mode: u8,
    last_rmode: u8,
    editor_detached: bool,
    fatal_exit: bool,
    prompt: Option<PromptAction>,
    tree_w_override: u16,
    last_tree_w: u16,
    last_right_w: u16,
    last_text_left: u16,
    last_tree_h: u16,
    last_text_h: u16,
    sel_anchor: u32,
    sel_end: u32,
    status: StatusLine,
    root: RootDir,
    tree: Tree,
    sel_down: u64,
    help_top: Option<usize>,
    tab_count: usize,
    tab_idx: usize,
    hint_base: usize,
    hint_skip: usize,
    field: LineField,
    field_mode: FieldMode,
    lens: [usize; SLOTS_N],
    pending_switch: Option<PendingSwitch>,
    pending_delete: Option<PendingDelete>,
    pending_file_id: FileId,
    preview: Preview,
    editor: Editor,
    tab_slots: MmapVec<Entry, MAX_TAB_MATCHES>,
}

impl App {
    fn new(
        mut ui: MmapBytes<UI_ARENA_CAP>,
        pending: PendingSwitch,
        fid: &FileId,
        pos: (usize, usize),
        home: Option<&[u8]>,
        xdg_data_home: Option<&[u8]>,
    ) -> Self {
        let PendingSwitch {
            root,
            canon_len,
            file_fd,
            file_off,
            file_total,
            ..
        } = pending;
        copy_slot_within(&mut ui, S_TARGET, S_ROOT, canon_len);
        let mut lens = [0usize; SLOTS_N];
        lens[S_ROOT] = canon_len;
        {
            let (slots, _) = ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
            if let Some(h) = home.filter(|h| !h.is_empty() && h.len() <= MAX_PATH_BYTES) {
                lens[S_HOME] = copy_trunc(&mut slots[S_HOME], h);
            }
            if let Some(tlen) = resolve_trash_dir(xdg_data_home, home, &mut slots[S_TRASH]) {
                lens[S_TRASH] = tlen;
            }
        }
        // Group UI, preview, frame and tab slots before the cold editor mapping.
        // With top-down mmap, the tree then grows away from these pages.
        let preview = Preview::new();
        let frame = FrameBuf::new();
        let tab_slots = MmapVec::new();
        let mut app = Self {
            focus: Focus::Tree,
            mouse_mode: MOUSE_IDLE,
            last_rmode: RMODE_OTHER,
            editor_detached: false,
            fatal_exit: false,
            status: StatusLine::default(),
            tree_w_override: 0,
            last_tree_w: 0,
            last_right_w: 0,
            last_text_left: 0,
            last_tree_h: 0,
            last_text_h: 0,
            sel_anchor: 0,
            sel_end: 0,
            sel_down: 0,
            tab_count: 0,
            tab_idx: 0,
            hint_base: 0,
            hint_skip: 0,
            help_top: None,
            prompt: None,
            field: LineField::new(),
            field_mode: FieldMode::None,
            lens,
            root,
            pending_switch: None,
            pending_delete: None,
            pending_file_id: FileId::zeroed(),
            ui,
            preview,
            frame,
            editor: Editor::new(),
            tree: Tree::new(),
            tab_slots,
        };
        // A file that does not exist yet has no tree row to select and no preview.
        let is_new = file_fd.is_none() && file_off > 0;
        app.load_root(if is_new { 0 } else { file_off }, file_total, 0);
        if is_new {
            app.editor
                .load_new(slot_sub(&app.ui, S_TARGET, file_off, file_total));
            app.focus_editor(true);
        } else if let Some(fd) = file_fd {
            match app
                .editor
                .load_or_validate_fd(&app.root, app.preview.rel_path(), &fd, fid, true)
            {
                Ok(()) => {
                    if pos.0 > 0 {
                        app.editor.goto_line_col(pos.0, pos.1);
                    }
                    app.focus_editor(true);
                }
                Err(msg) => app.set_status(msg, SGR_RED),
            }
            let fresh = app.editor.state.loaded.then_some(&app.editor);
            app.preview.reload(&app.root, fresh);
        }
        app
    }

    #[inline(never)]
    fn set_status(&mut self, msg: Status, sgr: u8) {
        self.set_status2(Status::EMPTY, msg, sgr);
    }

    #[inline(never)]
    fn set_err(&mut self, e: FsError) {
        if e == FsError::FatalSigMask {
            self.fatal_exit = true;
        }
        self.set_status(e.short_msg(), SGR_RED);
    }

    /// Sets a two-part status: `prefix` then `msg` (both drawn in `sgr`).
    #[inline(never)]
    fn set_status2(&mut self, prefix: Status, msg: Status, sgr: u8) {
        let (slots, _) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
        let out = &mut slots[S_STATUS][STATUS_TEXT..];
        // An empty body hides the entire status, including any prefix.
        let text_len = if msg.0 == 0 {
            0
        } else {
            let n = prefix.decode(0, out);
            msg.decode(n, out) as u8
        };
        self.status = StatusLine { name_len: 0, text_len, sgr };
    }

    /// Red status "not copied: " + `why`.
    #[inline(never)]
    fn not_copied(&mut self, why: Status) {
        self.set_status2(Status::NOT_COPIED, why, SGR_RED);
    }

    /// Success message `msg`, plus the shared tail when the directory fsync failed.
    #[inline(never)]
    fn set_done(&mut self, msg: Status, dir_sync_warn: bool) {
        if dir_sync_warn {
            self.set_status2(msg, Status::DIR_SYNC, SGR_YELLOW);
        } else {
            self.set_status(msg, SGR_GREEN);
        }
    }

    #[inline(never)]
    fn set_path_err(&mut self, e: FsError) {
        self.set_status2(Status::OPEN_PATH, e.short_msg(), SGR_RED);
    }

    // Called for each accepted paste character. Clearing needs no slot access or decoding.
    #[inline(never)]
    fn clear_status(&mut self) {
        self.status = StatusLine::default();
    }

    #[inline(never)]
    fn clear_mouse_state(&mut self) {
        if self.mouse_mode == MOUSE_SEL_EDITOR {
            self.editor_detached = false;
        }
        self.mouse_mode = MOUSE_IDLE;
    }

    #[inline(never)]
    fn resize_tree_by(&mut self, cols: u16, widen: bool) {
        if self.last_right_w > 0 {
            let next = scroll_clamp(self.last_tree_w as usize, widen, 2, cols as usize);
            self.tree_w_override = clamp_tree_width(cols as usize, next) as u16;
        }
    }

    #[inline(never)]
    fn focus_editor(&mut self, clear_status: bool) {
        self.focus = Focus::Editor;
        self.editor_detached = false;
        self.help_top = None;
        if clear_status {
            self.clear_status();
        }
    }

    #[inline(never)]
    fn prompt_switch_root(&mut self) {
        self.close_field();
        self.prompt = Some(PromptAction::SwitchRoot);
    }

    #[inline(never)]
    fn reload_tree_and_preview(&mut self, clamp_sel: bool) {
        let old_sel = self.tree.selected;
        let (_, scratch) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
        let _ = self.tree.reload_preserving(&self.root, None, None, scratch);
        if clamp_sel {
            let vlen = self.tree.visible_len();
            self.tree.selected = if vlen > 0 { old_sel.min(vlen - 1) } else { 0 };
        }
        self.refresh_preview();
    }

    #[inline(never)]
    fn refresh_preview(&mut self) {
        self.clear_mouse_state();
        if self.tree.root_selected {
            return;
        }
        if let Some(idx) = self.tree.selected_entry_idx() {
            let kind = self.tree.entry(idx).kind();
            self.preview
                .load(&self.root, self.tree.entry_path(idx), kind);
        } else if !self.preview.has_file() {
            self.preview.state = PreviewState::Empty;
        }
    }

    fn selected_matches_editor(&self) -> bool {
        self.editor.state.loaded
            && self
                .tree
                .selected_entry_idx()
                .is_some_and(|i| self.tree.entry_path(i) == self.editor.rel_path())
    }

    #[inline(never)]
    fn open_entry_in_editor(&mut self, idx: usize, kind: EntryKind) {
        if kind != EntryKind::File {
            let msg = match kind {
                EntryKind::Symlink => FsError::SymlinkBlocked.short_msg(),
                EntryKind::Other => FsError::NotRegularFile.short_msg(),
                _ => Status::DIR,
            };
            self.set_status(msg, SGR_RED);
            return;
        }
        let plen = copy_slot(&mut self.ui, S_TMP1, self.tree.entry_path(idx));
        self.open_rel_in_editor_slot(S_TMP1, plen, false);
    }

    #[inline(never)]
    fn open_rel_in_editor_slot(&mut self, slot_idx: usize, len: usize, preserve_status: bool) {
        if self.editor.state.loaded
            && !self.editor.is_new
            && self.editor.rel_path() == slot_slice(&self.ui, slot_idx, len)
        {
            self.focus_editor(!preserve_status);
            return;
        }
        if self.editor.state.loaded && self.editor.state.dirty {
            if slot_idx != S_TARGET {
                copy_slot_within(&mut self.ui, slot_idx, S_TARGET, len);
                self.lens[S_TARGET] = len;
            }
            self.prompt = Some(PromptAction::OpenTreeFile);
            return;
        }
        match self
            .editor
            .load_file(&self.root, slot_slice(&self.ui, slot_idx, len))
        {
            Ok(()) => self.focus_editor(!preserve_status),
            Err(msg) => self.set_status(msg, SGR_RED),
        }
    }

    #[inline(never)]
    fn handle_save(&mut self) -> bool {
        if !self.editor.state.loaded {
            self.set_status(Status::NOFILE, SGR_RED);
            return false;
        }
        let was_new = self.editor.is_new;
        if !self.editor.state.dirty && !was_new {
            self.set_status(Status::ALREADY, SGR_GREEN);
            return true;
        }
        match self.editor.save(&self.root) {
            Ok((msg, has_warning)) => {
                self.set_status(msg, if has_warning { SGR_YELLOW } else { SGR_GREEN });
                if was_new {
                    // Show and select the created file in the tree.
                    let n = copy_slot(&mut self.ui, S_TMP1, self.editor.rel_path());
                    let (slots, scratch) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
                    let sel = Some(checked_prefix(&slots[S_TMP1], n));
                    let _ = self.tree.reload_preserving(&self.root, None, sel, scratch);
                    self.refresh_preview();
                } else if self.preview.has_file()
                    && self.preview.rel_path() == self.editor.rel_path()
                {
                    self.preview.reload(&self.root, None);
                } else {
                    self.refresh_preview();
                }
                !has_warning
            }
            Err(SaveErr::FatalSigMask) => {
                self.fatal_exit = true;
                false
            }
            Err(SaveErr::Msg(msg)) => {
                self.set_status(msg, SGR_RED);
                false
            }
        }
    }

    #[inline(never)]
    fn handle_reload(&mut self) {
        let sel_len = self.tree.selected_entry_idx().map_or(0, |idx| {
            copy_slot(&mut self.ui, S_TMP1, self.tree.entry_path(idx))
        });
        let reload_res = {
            let (slots, scratch) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
            let sel = (sel_len > 0).then_some(checked_prefix(&slots[S_TMP1], sel_len));
            self.tree.reload_preserving(&self.root, None, sel, scratch)
        };
        if let Err(e) = reload_res {
            self.set_err(e);
            return;
        }
        if self.editor.state.loaded && !self.editor.state.dirty && !self.editor.is_new {
            let plen = copy_slot(&mut self.ui, S_TMP2, self.editor.rel_path());
            if let Err(msg) = self
                .editor
                .load_file(&self.root, slot_slice(&self.ui, S_TMP2, plen))
            {
                self.set_status(msg, SGR_RED);
                return;
            }
        }
        if self.preview.has_file() {
            self.preview.reload(&self.root, None);
        } else {
            self.refresh_preview();
        }
        self.set_status(Status::RELOAD, SGR_DIM);
    }

    // -------------------------------------------------------------------------
    // Editable Top Path Bar (`Ctrl-L`, `Up`/`Left` at top, `Alt-Up`, `Tab`)
    // -------------------------------------------------------------------------

    #[inline(never)]
    fn reset_tab_hint(&mut self) {
        self.lens[S_HINT] = 0;
        self.hint_skip = 0;
        self.tab_count = 0;
        self.tab_idx = 0;
    }

    #[inline(never)]
    fn finish_enter_field(&mut self, mode: FieldMode) {
        self.field_mode = mode;
        self.reset_tab_hint();
        self.clear_status();
    }

    #[inline(never)]
    fn open_path_bar(&mut self) {
        let root_len = self.lens[S_ROOT];
        let (slots, _) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
        let [root, _, field, ..] = slots;
        self.field
            .set(&mut field[..MAX_PATH_BYTES], checked_prefix(root, root_len));
        self.finish_enter_field(FieldMode::PathBar);
    }

    #[inline(never)]
    fn close_field(&mut self) {
        self.field_mode = FieldMode::None;
        self.reset_tab_hint();
    }

    /// Lists matching subdirectories for the path bar into `tab_slots` and `scratch[16K..]`,
    /// returning `(base_len, match_count)` (or `(0, 0)` on failed path expansion).
    #[inline(never)]
    fn complete_subdirs(&mut self) -> (usize, usize) {
        let root_len = self.lens[S_ROOT];
        let home_len = self.lens[S_HOME];
        let flen = self.field.len;
        let (slots, scratch) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
        let [root, home, field, _, _, _, tmp1, ..] = slots;
        let text = checked_prefix(field, flen);
        let base_len = last_slash_plus_one(text);
        let dir_len = if base_len == 0 {
            copy_trunc(tmp1, checked_prefix(root, root_len))
        } else {
            let h = (home_len > 0).then_some(checked_prefix(home, home_len));
            let Some(n) = expand_user_path(checked_prefix(text, base_len), checked_prefix(root, root_len), h, tmp1) else {
                return (0, 0);
            };
            n
        };
        let (dents, pool) = scratch.split_at_mut(16 * 1024);
        let count = list_subdirs_matching(
            checked_prefix(tmp1.as_slice(), dir_len),
            &field.as_slice()[base_len..flen],
            dents,
            pool,
            &mut self.tab_slots,
        );
        (base_len, count)
    }

    #[inline(never)]
    fn tab_name(&self, i: usize) -> &[u8] {
        let e = self.tab_slots[i];
        let start = POOL_UI_OFF + e.path_off as usize;
        self.ui
            .as_slice()
            .get(start..start + e.path_len as usize)
            .unwrap_or(b"")
    }

    #[inline(never)]
    fn update_path_hint(&mut self) {
        self.reset_tab_hint();
        if !self.field.at_end() || self.field.selection().is_some() || self.field.len == 0 {
            return;
        }
        let (base_len, found) = self.complete_subdirs();
        let partial_len = self.field.len - base_len;
        if found == 0 || partial_len == 0 {
            return;
        }
        let first_len = self.tab_name(0).len();
        if first_len > partial_len && first_len <= 512 {
            let src = POOL_UI_OFF + self.tab_slots[0].path_off as usize;
            frn0::copy_within_bytes(
                self.ui.as_mut_slice(),
                src..src + first_len,
                S_HINT * SLOT_SZ,
            );
            self.lens[S_HINT] = first_len;
            self.hint_base = base_len;
            self.hint_skip = partial_len;
        }
    }

    #[inline(never)]
    fn apply_tab_ui_slice(
        &mut self,
        base_len: usize,
        ui_src_off: usize,
        src_len: usize,
        add_slash: bool,
        refresh_hint: bool,
    ) -> bool {
        let extra = usize::from(add_slash);
        if base_len + src_len + extra > MAX_PATH_BYTES {
            return false;
        }
        let dst = S_FIELD * SLOT_SZ + base_len;
        let mem = self.ui.as_mut_slice();
        frn0::copy_within_bytes(mem, ui_src_off..ui_src_off + src_len, dst);
        if add_slash {
            mem[dst + src_len] = b'/';
        }
        self.field.len = base_len + src_len + extra;
        self.field.cur = self.field.len;
        self.field.anchor = None;
        self.field.scroll = 0;
        self.lens[S_HINT] = 0;
        self.hint_skip = 0;
        if refresh_hint {
            self.update_path_hint();
        }
        true
    }

    #[inline(never)]
    fn path_bar_tab(&mut self) {
        self.field.clear_selection();
        let (base_len, idx, len_override, add_slash, refresh_hint) = if self.tab_count > 1 {
            self.tab_idx = (self.tab_idx + 1) % self.tab_count;
            (self.lens[S_TAB], self.tab_idx, 0usize, false, false)
        } else {
            let (base_len, count) = self.complete_subdirs();
            if count == 0 {
                return;
            }
            let partial_len = self.field.len - base_len;
            if count == 1 {
                (base_len, 0, 0, true, true)
            } else {
                let first = self.tab_name(0);
                let mut common = first.len();
                for i in 1..count {
                    let other = self.tab_name(i);
                    common = frn0::floor_char_boundary(
                        first,
                        frn0::common_ascii_ci(&first[..common], other),
                    );
                }
                if common > partial_len {
                    (base_len, 0, common, false, true)
                } else {
                    self.lens[S_TAB] = base_len;
                    self.tab_count = count;
                    self.tab_idx = 0;
                    (base_len, 0, 0, false, false)
                }
            }
        };
        let e = self.tab_slots[idx];
        let slen = if len_override > 0 {
            len_override
        } else {
            e.path_len as usize
        };
        if !self.apply_tab_ui_slice(
            base_len,
            POOL_UI_OFF + e.path_off as usize,
            slen,
            add_slash,
            refresh_hint,
        ) && !refresh_hint
        {
            self.tab_count = 0;
        }
    }

    fn accept_path_hint(&mut self) {
        let hlen = self.lens[S_HINT];
        let _ = self.apply_tab_ui_slice(self.hint_base, S_HINT * SLOT_SZ, hlen, true, true);
    }

    #[inline(never)]
    fn commit_path_bar(&mut self) {
        let root_len = self.lens[S_ROOT];
        let home_len = self.lens[S_HOME];
        let flen = self.field.len;
        let mut fid = FileId::zeroed();
        let pending = {
            let (slots, _) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
            let [root, home, field, _, target, _, tmp1, ..] = slots;
            let h = (home_len > 0).then_some(checked_prefix(home, home_len));
            let Some(exp_len) = expand_user_path(checked_prefix(field, flen), checked_prefix(root, root_len), h, tmp1) else {
                self.set_path_err(FsError::InvalidPath);
                return;
            };
            match open_path_target(checked_prefix(tmp1, exp_len), target, &mut fid) {
                Ok(v) => v,
                Err(e) => {
                    self.set_path_err(e);
                    return;
                }
            }
        };

        self.lens[S_TARGET] = pending.file_total;
        if let Some(fd) = &pending.file_fd {
            // Validate file readability/UTF-8/size/EOL BEFORE prompting or mutating root/tree.
            if let Err(msg) = self
                .editor
                .load_or_validate_fd(&pending.root, b"", fd, &fid, false)
            {
                self.set_status(msg, SGR_RED);
                return;
            }
            self.pending_file_id = fid;
        }
        self.apply_switch_root(pending, false);
    }

    #[inline(never)]
    fn try_rebase(&mut self, new_root: &RootDir, canon_len: usize) -> bool {
        let old_len = self.lens[S_ROOT];
        let (slots, _) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
        self.editor.rebase_root(
            new_root,
            checked_prefix(&slots[S_ROOT], old_len),
            checked_prefix(&slots[S_TARGET], canon_len),
        )
    }

    /// Keep both pins across a prompt. A dirty document must rebase or receive explicit discard.
    #[inline(never)]
    fn apply_switch_root(&mut self, pending: PendingSwitch, discard_dirty: bool) {
        let dirty = !discard_dirty && self.editor.state.loaded && self.editor.state.dirty;
        let rebased = dirty
            && (pending.file_fd.is_none() || self.pending_file_id.same_inode(&self.editor.file_id))
            && self.try_rebase(&pending.root, pending.canon_len);
        if dirty && !rebased {
            self.pending_switch = Some(pending);
            self.prompt_switch_root();
            return;
        }
        let PendingSwitch {
            root: new_root,
            canon_len,
            file_fd,
            file_off,
            file_total,
            select_child_len,
        } = pending;

        if let Some(fd) = file_fd.as_ref().filter(|_| !rebased) {
            if let Err(msg) = self.editor.load_or_validate_fd(
                &new_root,
                slot_sub(&self.ui, S_TARGET, file_off, file_total),
                fd,
                &self.pending_file_id,
                true,
            ) {
                self.set_status(msg, SGR_RED);
                return;
            }
        } else if !rebased && (discard_dirty || !self.try_rebase(&new_root, canon_len)) {
            self.editor.clear();
        }

        copy_slot_within(&mut self.ui, S_TARGET, S_ROOT, canon_len);
        self.root = new_root;
        self.lens[S_ROOT] = canon_len;
        self.preview.clear();
        self.close_field();
        self.tree.filter_len = 0;
        self.tree.reset();
        self.load_root(file_off, file_total, select_child_len);
        if file_fd.is_some() {
            self.focus_editor(false);
            let fresh = (!rebased).then_some(&self.editor);
            self.preview.reload(&self.root, fresh);
        }
    }

    #[inline(never)]
    fn load_root(&mut self, file_off: usize, file_total: usize, select_child_len: usize) {
        self.focus = Focus::Tree;
        self.clear_status();
        let pin = file_off > 0;
        let target = if pin {
            slot_sub(&self.ui, S_TARGET, file_off, file_total)
        } else {
            slot_slice(&self.ui, S_TMP2, select_child_len)
        };
        let result = self.tree.load_root(&self.root, target, pin);
        if pin {
            self.preview.set_path(target);
            self.clear_mouse_state();
        } else {
            self.refresh_preview();
        }
        if let Err(e) = result {
            self.set_err(e);
        }
    }

    #[inline(never)]
    fn up_root(&mut self) {
        let root_len = self.lens[S_ROOT];
        if root_len <= 1 {
            return;
        }
        let mut fid = FileId::zeroed();
        let mut dummy_pos = (0, 0);
        let (mut pending, child_len) = {
            let (slots, _) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
            let [root, _, _, _, target, _, _, tmp2, ..] = slots;
            let cur = checked_prefix(root, root_len);
            let cut = last_slash_plus_one(cur);
            if cut == 0 {
                return;
            }
            let parent_end = if cut == 1 { 1 } else { cut - 1 };
            let child_len = copy_trunc(tmp2, &cur[cut..]);
            match open_target(
                &cur[..parent_end],
                TARGET_DIR_ONLY,
                None,
                target,
                &mut fid,
                &mut dummy_pos,
            ) {
                Ok(p) => (p, child_len),
                Err(e) => {
                    self.set_path_err(e);
                    return;
                }
            }
        };
        pending.select_child_len = child_len;
        self.lens[S_TARGET] = pending.canon_len;
        self.apply_switch_root(pending, false);
    }

    // -------------------------------------------------------------------------
    // Hardened Inline Rename & Ctrl-N New File / Folder
    // -------------------------------------------------------------------------

    #[inline(never)]
    fn pin_selected_item(&mut self) -> Option<PendingDelete> {
        let idx = self.tree.selected_entry_idx()?;
        let rel = self.tree.entry_path(idx);
        let (parent_rel, base) = split_parent_basename(rel)?;
        let pin = match self.root.pin_item(parent_rel, base) {
            Ok(p) => p,
            Err(e) => {
                self.set_err(e);
                return None;
            }
        };
        let name_off = rel.len() - base.len();
        let rel_len = copy_slot(&mut self.ui, S_TARGET, rel);
        self.lens[S_TARGET] = rel_len;
        Some(PendingDelete {
            pin,
            rel_len,
            name_off,
        })
    }

    #[inline(never)]
    fn start_rename(&mut self) {
        let Some(pd) = self.pin_selected_item() else {
            return;
        };
        let (slots, _) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
        let [_, _, field, _, target, ..] = slots;
        self.field.set(
            &mut field.as_mut_slice()[..256],
            &target.as_slice()[pd.name_off..pd.rel_len],
        );
        self.finish_enter_field(FieldMode::Rename(pd.pin));
    }

    #[inline(never)]
    fn start_new_item(&mut self) {
        let dir_rel = self.tree.creation_folder();
        let Ok((dir_fd, dir_id)) = self.root.open_pinned_dir_rel(dir_rel) else {
            self.set_err(FsError::NotFound);
            return;
        };
        self.lens[S_TARGET] = copy_slot(&mut self.ui, S_TARGET, dir_rel);
        self.field.clear();
        self.finish_enter_field(FieldMode::NewItem { dir_fd, dir_id });
    }

    #[inline(never)]
    fn commit_naming(&mut self, after: AfterName) {
        let tlen = self.lens[S_TARGET];
        let flen = self.field.len;
        let mut dest_len = 0usize;
        let mut open_dest = false;
        let mut dir_sync_warn = false;
        let mut is_create = false;
        let mut mutated = false;
        let mut had_slash = false;
        let mut early_close = false;
        let mut err_out: Option<FsError> = None;

        let (slots, scratch) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
        let [_, _, field, _, target, _, tmp1, ..] = slots;

        match &self.field_mode {
            FieldMode::Rename(pin) => {
                let old_rel = checked_prefix(target, tlen);
                if let Some((parent_rel, old_base)) = split_parent_basename(old_rel) {
                    let raw = &field[..flen.min(256)];
                    let trimmed = trim_ascii_start(raw);
                    if raw == old_base || trimmed.is_empty() {
                        // No-op rename: close field and perform `after` on current row.
                    } else if let Some(new_base) = validate_single_component(trimmed) {
                        let open_file_id = (self.editor.state.loaded
                            && self.editor.rel_path() == old_rel)
                            .then_some(&self.editor.file_id);
                        match self
                            .root
                            .rename_item(old_rel, new_base, pin, open_file_id, tmp1)
                        {
                            Ok(outcome) => {
                                dest_len = if parent_rel == b"." {
                                    new_base.len()
                                } else {
                                    parent_rel.len() + 1 + new_base.len()
                                };
                                let new_rel = checked_prefix(tmp1, dest_len);
                                self.editor
                                    .on_renamed(old_rel, new_rel, outcome.ctime_update);
                                let _ = self.tree.reload_preserving(
                                    &self.root,
                                    Some((old_rel, new_rel)),
                                    Some(new_rel),
                                    scratch,
                                );
                                dir_sync_warn = outcome.dir_sync_warn;
                                open_dest = matches!(after, AfterName::Edit);
                                mutated = true;
                            }
                            Err(e) => err_out = Some(e),
                        }
                    } else {
                        err_out = Some(FsError::InvalidPath);
                    }
                } else {
                    early_close = true;
                }
            }
            FieldMode::NewItem { dir_fd, dir_id } => {
                is_create = true;
                let (d_raw, d_id) = (dir_fd.raw(), *dir_id);
                let trimmed = trim_ascii_start(checked_prefix(field, flen));
                if !trimmed.is_empty() {
                    had_slash = frn0::has_byte(trimmed, b'/');
                    match self
                        .root
                        .create_item(checked_prefix(target, tlen), trimmed, d_raw, &d_id, tmp1)
                    {
                        Ok((created_len, make_dir, outcome)) => {
                            dest_len = created_len;
                            self.tree.clear_filter(&self.root);
                            let _ = self.tree.reload_preserving(
                                &self.root,
                                None,
                                Some(checked_prefix(tmp1, created_len)),
                                scratch,
                            );
                            dir_sync_warn = outcome.dir_sync_warn;
                            open_dest =
                                !make_dir && matches!(after, AfterName::Edit | AfterName::Enter);
                            mutated = true;
                        }
                        Err(e) => err_out = Some(e),
                    }
                }
            }
            _ => return,
        }

        if early_close {
            self.close_field();
            return;
        }
        if let Some(e) = err_out {
            if e == FsError::FatalSigMask {
                self.fatal_exit = true;
                return;
            }
            let unverified = e.is_unverified();
            if unverified || had_slash {
                self.reload_tree_and_preview(false);
            }
            if unverified {
                self.close_field();
            }
            self.set_err(e);
            return;
        }

        self.close_field();
        if mutated {
            self.set_done(
                if is_create { Status::CREATE } else { Status::RENAME },
                dir_sync_warn,
            );
            self.refresh_preview();
        }
        self.finish_after_name(after, dest_len, open_dest, mutated);
    }

    #[inline(never)]
    fn finish_after_name(
        &mut self,
        after: AfterName,
        dest_len: usize,
        open_dest: bool,
        preserve_status: bool,
    ) {
        if open_dest && dest_len > 0 {
            let mut st = FileId::zeroed();
            let is_reg = self
                .root
                .stat_rel_into(slot_slice(&self.ui, S_TMP1, dest_len), &mut st)
                .is_ok()
                && (st.mode & S_IFMT) == S_IFREG;
            if is_reg {
                self.open_rel_in_editor_slot(S_TMP1, dest_len, preserve_status);
            } else if self.editor.state.loaded {
                self.focus_editor(false);
            }
            return;
        }
        match after {
            AfterName::Enter => {}
            AfterName::Move(delta) => {
                if self.tree.move_by(delta) {
                    self.refresh_preview();
                }
            }
            AfterName::Edit => {
                if dest_len == 0 {
                    self.focus_or_open_right();
                }
            }
        }
    }

    #[inline(never)]
    fn focus_or_open_right(&mut self) {
        if let Some(idx) = self.tree.selected_entry_idx() {
            if self.tree.entry(idx).kind() == EntryKind::File {
                self.open_entry_in_editor(idx, EntryKind::File);
                return;
            }
        }
        if self.editor.state.loaded {
            self.focus_editor(false);
        } else if self.preview.has_file() {
            let plen = copy_slot(&mut self.ui, S_TMP1, self.preview.rel_path());
            self.open_rel_in_editor_slot(S_TMP1, plen, false);
        }
    }

    // -------------------------------------------------------------------------
    // Hardened Freedesktop Trash Delete (`Delete` -> `Enter`)
    // -------------------------------------------------------------------------

    #[inline(never)]
    fn start_delete(&mut self) {
        if let Some(pd) = self.pin_selected_item() {
            self.pending_delete = Some(pd);
            self.prompt = Some(PromptAction::Delete);
        }
    }

    #[inline(never)]
    fn confirm_delete(&mut self) {
        let Some(pd) = self.pending_delete.take() else {
            return;
        };
        let trash_len = self.lens[S_TRASH];
        let mut detail_len = 0usize;
        let res = {
            let (slots, scratch) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
            let [_, _, _, _, target, _, tmp1, _, trash, _] = slots;
            self.root.trash_item(
                checked_prefix(target, pd.rel_len),
                checked_prefix(trash, trash_len),
                &pd.pin,
                tmp1,
                &mut detail_len,
                scratch,
            )
        };
        drop(pd.pin);

        let reload = match res {
            Ok(dir_sync_warn) => {
                let name_len = (pd.rel_len - pd.name_off).min(256);
                let src = S_TARGET * SLOT_SZ + pd.name_off;
                frn0::copy_within_bytes(
                    self.ui.as_mut_slice(),
                    src..src + name_len,
                    S_STATUS * SLOT_SZ,
                );
                let deleted_rel = slot_slice(&self.ui, S_TARGET, pd.rel_len);
                if self.editor.state.loaded
                    && !self.editor.state.dirty
                    && is_path_ancestor_or_eq(deleted_rel, self.editor.rel_path())
                {
                    self.editor.clear();
                }
                if self.preview.has_file()
                    && is_path_ancestor_or_eq(deleted_rel, self.preview.rel_path())
                {
                    self.preview.clear();
                }
                self.focus = Focus::Tree;
                self.set_done(Status::TRASH, dir_sync_warn);
                self.status.name_len = name_len as u16;
                true
            }
            Err(FsError::TrashUnverified) if detail_len > 0 => {
                // Display the sanitized conflicting Trash slot name cleanly in red.
                let n = {
                    let (slots, _) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
                    let [_, _, _, _, _, _, tmp1, _, _, status_slot] = slots;
                    frn0::format_trash_unverified_prefix(checked_prefix(tmp1, detail_len), status_slot)
                };
                if n > 0 {
                    self.set_status(Status::CLOSE, SGR_RED);
                    self.status.name_len = n as u16;
                } else {
                    self.set_err(FsError::TrashUnverified);
                }
                true
            }
            Err(e) => {
                self.set_err(e);
                e.is_unverified() || e == FsError::ChangedOnDisk || e == FsError::NotFound
            }
        };
        if reload {
            self.reload_tree_and_preview(true);
        }
    }

    // -------------------------------------------------------------------------
    // Copy Path (`Ctrl-C`: `wl-copy` + OSC 52 fallback) & Hardened External Open
    // -------------------------------------------------------------------------

    #[inline(never)]
    fn copy_live_path(&mut self, rel_len: Option<usize>, expected_item: Option<InodeId>) {
        let res = {
            let (slots, scratch) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
            let [_, _, _, _, _, _, tmp1, tmp2, ..] = slots;
            let rel_opt = rel_len.map(|l| checked_prefix(tmp2, l));
            self.root
                .resolve_live_copy_path(rel_opt, expected_item.as_ref(), tmp1, scratch)
        };
        match res {
            Ok(len) => self.copy_abs_path(S_TMP1, len),
            Err(CopyResolveErr::TooLarge) => self.not_copied(Status::PATH_LONG),
            Err(CopyResolveErr::Fs(e)) => self.not_copied(e.short_msg()),
        }
    }

    /// Copies `len` bytes from `slots[slot]` (when `slot < SLOTS_N`) or `scratch[..len]`
    /// (when `slot == SLOTS_N`) via `wl-copy` with OSC 52 fallback. Sets status on failure.
    #[inline(never)]
    fn send_clipboard(&mut self, slot: usize, len: usize, too_large_msg: Status) -> bool {
        if len == 0 || len > MAX_OSC52_BYTES {
            self.not_copied(too_large_msg);
            return false;
        }
        let outcome = {
            let (slots, scratch) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
            let (data, osc_buf): (&[u8], &mut [u8]) = if slot < SLOTS_N {
                (checked_prefix(&slots[slot], len), scratch)
            } else {
                let (d, o) = scratch.split_at_mut(MAX_OSC52_BYTES + 1);
                (checked_prefix(d, len), o)
            };
            match run_wl_copy(data) {
                WlCopyOutcome::Copied => 0u8,
                WlCopyOutcome::MaskRestoreFailed => 1,
                WlCopyOutcome::Fallback => match encode_osc52(data, osc_buf) {
                    Some(n) if write_all(STDOUT_FD, checked_prefix(osc_buf, n)).is_ok() => 0,
                    _ => 2,
                },
            }
        };
        if outcome == 1 {
            self.fatal_exit = true;
        } else if outcome == 2 {
            self.not_copied(Status::BUSY);
        }
        outcome == 0
    }

    #[inline(never)]
    fn copy_abs_path(&mut self, slot: usize, len: usize) {
        if len == 0 || len > MAX_PATH_BYTES {
            self.not_copied(Status::PATH_LONG);
            return;
        }
        if has_unsafe_path_chars(slot_slice(&self.ui, slot, len)) {
            self.not_copied(FsError::UnsafePath.short_msg());
            return;
        }
        if !self.send_clipboard(slot, len, Status::PATH_LONG) {
            return;
        }
        let name_len = {
            let (slots, _) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
            let (head, tail) = slots.split_at_mut(S_STATUS);
            copy_trunc(&mut tail[0][..256], path_display_name(checked_prefix(&head[slot], len)))
        };
        self.set_status(Status::PATH_COPIED, SGR_GREEN);
        self.status.name_len = name_len as u16;
    }

    #[inline(never)]
    fn copy_text_selection(&mut self) {
        if self.mouse_mode < MOUSE_SEL_PREVIEW {
            return;
        }
        let raw = pane_text(
            &self.editor,
            &self.preview,
            self.mouse_mode == MOUSE_SEL_EDITOR,
        );
        let lo = (self.sel_anchor.min(self.sel_end) as usize).min(raw.len());
        let hi = (self.sel_anchor.max(self.sel_end) as usize).min(raw.len());
        let Some(sel) = raw.get(lo..hi).filter(|s| !s.is_empty()) else {
            return;
        };
        let san_len = {
            let (_, scratch) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
            frn0::sanitize::sanitize_selection(sel, &mut scratch[..MAX_OSC52_BYTES + 1])
        };
        match san_len {
            None => self.not_copied(Status::TOO_LARGE),
            Some(0) => {}
            Some(n) if self.send_clipboard(SLOTS_N, n, Status::TOO_LARGE) => {
                self.set_status(Status::COPIED, SGR_GREEN);
            }
            Some(_) => {}
        }
    }

    #[inline(never)]
    fn launch_external(&mut self, rel_len: Option<usize>, opener: ExternalOpener) {
        let rlen = self.lens[S_ROOT];
        let (res, name_len) = {
            let (slots, scratch) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
            let [root, _, _, _, _, _, tmp1, _, _, status, ..] = slots;
            let rel_opt = rel_len.map(|l| checked_prefix(tmp1, l));
            let res = self.root.open_external(rel_opt, opener, scratch);
            // `open_external` writes only to `scratch`; the path is still in its slot.
            let name = path_display_name(rel_opt.unwrap_or(checked_prefix(root, rlen)));
            let name = &name[..name.len().min(256)];
            let mut c = frn0::BufCursor::new(status, STATUS_TEXT);
            if res.is_err() {
                c.push(b"cannot open ");
            }
            c.push(name);
            (res, c.pos())
        };
        match res {
            Ok(actual) => {
                let msg = match actual {
                    ExternalOpener::AudioMpv => Status::MPV,
                    ExternalOpener::VideoOmacut => Status::OMACUT,
                    ExternalOpener::XdgOpen => Status::XDG,
                };
                self.set_status(msg, SGR_GREEN);
            }
            Err(FsError::FatalSigMask) => {
                self.fatal_exit = true;
                return;
            }
            Err(e @ (FsError::DesktopBlocked | FsError::UnsafePath)) => {
                self.set_status2(Status::BLOCKED, e.short_msg(), SGR_RED);
                return;
            }
            Err(e) => self.set_status2(Status::COLON, e.short_msg(), SGR_RED),
        }
        self.status.name_len = name_len as u16;
    }

    #[inline(never)]
    fn handle_alt_o(&mut self) {
        if self.focus == Focus::Editor && self.editor.state.loaded {
            let plen = copy_slot(&mut self.ui, S_TMP1, self.editor.rel_path());
            self.launch_external(Some(plen), ExternalOpener::XdgOpen);
        } else if self.focus == Focus::Tree {
            if self.tree.root_selected {
                self.launch_external(None, ExternalOpener::XdgOpen);
            } else if let Some(idx) = self.tree.selected_entry_idx() {
                let plen = copy_slot(&mut self.ui, S_TMP1, self.tree.entry_path(idx));
                self.launch_external(Some(plen), ExternalOpener::XdgOpen);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Event Dispatch & Mouse Handling
    // -------------------------------------------------------------------------

    #[inline(never)]
    fn text_byte_pair(&self, col: u16, row: u16) -> u64 {
        let r = (row.saturating_sub(1) as usize).min(self.last_text_h as usize - 1);
        let right_edge = self.last_tree_w + 1 + self.last_right_w;
        let text_w = right_edge.saturating_sub(self.last_text_left) as usize;
        let vx = (col.saturating_sub(self.last_text_left) as usize).min(text_w);
        let is_ed = self.last_rmode == RMODE_EDITOR;
        let buf = pane_text(&self.editor, &self.preview, is_ed);
        let scroll_x = if is_ed { self.editor.state.scroll_x } else { 0 };
        let off = if is_ed {
            skip_lines(buf, self.editor.state.top_offset(), r)
        } else {
            skip_lines(buf, 0, self.preview.scroll_line + r)
        };
        if off > buf.len() {
            let e = buf.len() as u64;
            return (e << 32) | e;
        }
        let (send, _) = line_bounds(buf, off);
        let slice = buf.get(off..send).unwrap_or(b"");
        let lo = (off + frn0::sanitize::byte_offset_for_display_col(slice, scroll_x + vx)) as u64;
        let hi = if col + 1 >= right_edge {
            (off + frn0::sanitize::byte_offset_for_display_col(slice, scroll_x + text_w)) as u64
        } else {
            lo
        };
        (lo << 32) | hi
    }

    #[inline(never)]
    fn handle_mouse(&mut self, packed: u32, cols: u16) {
        let (kind, col, row) = unpack_mouse(packed);
        let tree_w = self.last_tree_w;
        let right_w = self.last_right_w;
        match kind {
            MOUSE_LEFT_DOWN => {
                self.clear_mouse_state();
                if self.help_top.is_some() {
                    if col < tree_w && row >= 1 {
                        self.help_top = None;
                    } else {
                        return;
                    }
                }
                if !matches!(self.field_mode, FieldMode::None) {
                    self.close_field();
                }
                if row == 0 {
                    return;
                }
                if right_w > 0 && col == tree_w {
                    self.mouse_mode = MOUSE_DIVIDER;
                } else if col < tree_w {
                    let r = row - 1;
                    if r < self.last_tree_h {
                        let vis = self.tree.scroll + r as usize;
                        if let Some(entry_idx) = self.tree.visible_entry_idx(vis) {
                            self.focus = Focus::Tree;
                            self.tree.root_selected = false;
                            self.tree.selected = vis;
                            if self.tree.entry(entry_idx).kind() == EntryKind::Dir {
                                match self.tree.activate_dir(&self.root, entry_idx, false) {
                                    Ok(_) => self.clear_status(),
                                    Err(e) => self.set_err(e),
                                }
                            } else {
                                self.clear_status();
                                self.refresh_preview();
                            }
                        }
                    }
                } else if self.last_rmode >= RMODE_PREVIEW_TEXT
                    && row <= self.last_text_h
                    && col >= self.last_text_left
                    && col < cols
                {
                    let down = self.text_byte_pair(col, row);
                    let lo = (down >> 32) as u32;
                    self.mouse_mode = self.last_rmode;
                    if self.last_rmode == RMODE_EDITOR {
                        self.focus = Focus::Editor;
                        self.editor_detached = true;
                        self.editor.set_cursor(lo as usize);
                    }
                    self.sel_down = down;
                    self.sel_anchor = lo;
                    self.sel_end = lo;
                }
            }
            MOUSE_LEFT_DRAG | MOUSE_LEFT_UP => {
                let up = kind == MOUSE_LEFT_UP;
                if self.mouse_mode == MOUSE_DIVIDER {
                    if !up && right_w > 0 {
                        self.tree_w_override = clamp_tree_width(cols as usize, col as usize) as u16;
                    }
                } else if self.mouse_mode >= MOUSE_SEL_PREVIEW && self.last_rmode == self.mouse_mode
                {
                    let cur = self.text_byte_pair(col, row.max(1).min(self.last_text_h));
                    let down = self.sel_down;
                    let (a, b) = if cur < down {
                        (down as u32, (cur >> 32) as u32)
                    } else {
                        (
                            (down >> 32) as u32,
                            if cur > down {
                                cur as u32
                            } else {
                                (down >> 32) as u32
                            },
                        )
                    };
                    self.sel_anchor = a;
                    self.sel_end = b;
                    if self.mouse_mode == MOUSE_SEL_EDITOR {
                        self.editor.set_cursor(b as usize);
                    }
                    if up {
                        self.copy_text_selection();
                    }
                }
                if up {
                    self.clear_mouse_state();
                }
            }
            MOUSE_WHEEL_UP | MOUSE_WHEEL_DOWN => {
                if !matches!(self.field_mode, FieldMode::None) {
                    return;
                }
                let down = kind == MOUSE_WHEEL_DOWN;
                if col < tree_w {
                    if self.help_top.is_none() {
                        self.clear_mouse_state();
                        self.focus = Focus::Tree;
                        if self.tree.move_by(if down { 1 } else { -1 }) {
                            self.clear_status();
                            self.refresh_preview();
                        }
                    }
                } else if col > tree_w && right_w > 0 {
                    let (target, max): (&mut usize, usize) = match self.last_rmode {
                        RMODE_HELP => (self.help_top.get_or_insert(0), HELP_LINES - 1),
                        RMODE_EDITOR => {
                            self.editor_detached = true;
                            let max = self.editor.line_count().saturating_sub(1);
                            (&mut self.editor.state.scroll_line, max)
                        }
                        RMODE_PREVIEW_TEXT => {
                            if let PreviewState::Text { line_count, .. } = self.preview.state {
                                (&mut self.preview.scroll_line, line_count.saturating_sub(1))
                            } else {
                                return;
                            }
                        }
                        _ => return,
                    };
                    *target = scroll_clamp(*target, down, 3, max);
                }
            }
            _ => {}
        }
    }

    #[inline(never)]
    fn handle_event(&mut self, ev: Event, cols: u16, rows: u16) -> bool {
        let view_rows = (rows as usize).saturating_sub(2);
        if ev == Event::QuitSignal {
            return true;
        }
        let is_mouse = matches!(ev, Event::Mouse(..));
        if !is_mouse || self.prompt.is_some() {
            self.clear_mouse_state();
        }
        if matches!(ev, Event::Resize | Event::None | Event::PasteEnd) {
            return false;
        }

        if let Some(action) = self.prompt {
            if is_mouse {
                return false;
            }
            if matches!(action, PromptAction::Delete) {
                match ev {
                    Event::Enter => {
                        self.prompt = None;
                        self.confirm_delete();
                    }
                    Event::Esc => {
                        self.prompt = None;
                        self.pending_delete = None;
                        self.clear_status();
                    }
                    _ => {}
                }
                return false;
            }
            match ev {
                Event::Char('s') | Event::Char('S') => {
                    self.prompt = None;
                    if self.handle_save() {
                        return self.run_prompt_action(action, false);
                    }
                    self.pending_switch = None;
                }
                Event::Char('d') | Event::Char('D') => {
                    self.prompt = None;
                    return self.run_prompt_action(action, true);
                }
                Event::Esc | Event::Char('c') | Event::Char('C') | Event::CtrlQ => {
                    self.prompt = None;
                    self.pending_switch = None;
                    self.clear_status();
                }
                _ => {}
            }
            return false;
        }

        if let Event::Mouse(packed) = ev {
            self.handle_mouse(packed, cols);
            return false;
        }

        if ev == Event::CtrlQ {
            if self.editor.state.loaded && self.editor.state.dirty {
                self.prompt = Some(PromptAction::Quit);
                return false;
            }
            return true;
        }

        if ev == Event::F1 || ev == Event::AltH {
            self.help_top = if self.help_top.is_some() {
                None
            } else {
                Some(0)
            };
            return false;
        }

        if let Some(top) = self.help_top {
            let page = view_rows.max(1) as isize;
            let delta = ev.nav_delta(page);
            if delta != 0 {
                self.help_top = Some(scroll_clamp(
                    top,
                    delta > 0,
                    delta.unsigned_abs(),
                    HELP_LINES - 1,
                ));
            } else if matches!(ev, Event::Esc | Event::ShiftRight) {
                self.help_top = None;
            }
            return false;
        }

        if ev == Event::CtrlS {
            let _ = self.handle_save();
            return false;
        }
        if !matches!(self.field_mode, FieldMode::None) {
            self.handle_field_event(ev);
            return false;
        }

        match ev {
            Event::CtrlR => self.handle_reload(),
            Event::CtrlL => self.open_path_bar(),
            Event::AltO => self.handle_alt_o(),
            Event::CtrlLeft => {
                if self.focus == Focus::Editor {
                    self.focus = Focus::Tree;
                } else if self.editor.state.loaded {
                    let plen = copy_slot(&mut self.ui, S_TMP1, self.editor.rel_path());
                    if self
                        .tree
                        .select_rel_path(&self.root, slot_slice(&self.ui, S_TMP1, plen))
                    {
                        self.refresh_preview();
                    }
                }
            }
            Event::CtrlRight => {
                if self.focus == Focus::Tree {
                    self.focus_or_open_right();
                }
            }
            Event::TreeShrink | Event::TreeWiden => {
                self.resize_tree_by(cols, matches!(ev, Event::TreeWiden));
            }
            _ => match self.focus {
                Focus::Tree => self.handle_tree_event(ev, view_rows),
                Focus::Editor => self.handle_editor_event(ev, view_rows),
            },
        }
        false
    }

    #[inline(never)]
    fn run_prompt_action(&mut self, action: PromptAction, discard: bool) -> bool {
        match action {
            PromptAction::Quit => true,
            PromptAction::OpenTreeFile => {
                if discard {
                    self.editor.clear();
                }
                self.open_rel_in_editor_slot(S_TARGET, self.lens[S_TARGET], false);
                false
            }
            PromptAction::SwitchRoot => {
                if let Some(pending) = self.pending_switch.take() {
                    self.apply_switch_root(pending, discard);
                }
                false
            }
            PromptAction::Delete => false,
        }
    }

    #[inline(never)]
    fn handle_field_event(&mut self, ev: Event) {
        let is_path = matches!(self.field_mode, FieldMode::PathBar);
        let is_rename = matches!(self.field_mode, FieldMode::Rename { .. });
        let cap = if is_rename { 256 } else { MAX_PATH_BYTES };

        if self.field.selection().is_none()
            && matches!(ev, Event::Right | Event::ShiftRight)
            && self.field.at_end()
        {
            let has_hint = is_path && self.lens[S_HINT] > self.hint_skip;
            if ev == Event::Right && has_hint {
                self.accept_path_hint();
                return;
            }
            if (is_path || is_rename) && !has_hint {
                self.field.select_all();
                if ev == Event::Right {
                    self.lens[S_HINT] = 0;
                    self.hint_skip = 0;
                }
                return;
            }
            if ev == Event::Right {
                return;
            }
        }

        match ev {
            Event::Esc => {
                self.close_field();
                self.clear_status();
                return;
            }
            _ if !is_path => {
                let after = match ev {
                    Event::Enter => Some(AfterName::Enter),
                    Event::CtrlRight => Some(AfterName::Edit),
                    Event::Up => Some(AfterName::Move(-1)),
                    Event::Down => Some(AfterName::Move(1)),
                    _ => None,
                };
                if let Some(after) = after {
                    self.commit_naming(after);
                    return;
                }
            }
            Event::CtrlC => {
                if self.field.len > 0 {
                    self.copy_abs_path(S_FIELD, self.field.len);
                } else {
                    self.copy_live_path(None, None);
                }
                return;
            }
            Event::Enter => {
                self.commit_path_bar();
                return;
            }
            Event::Down => {
                self.close_field();
                self.focus = Focus::Tree;
                self.tree.root_selected = false;
                self.tree.selected = 0;
                self.tree.scroll = 0;
                self.refresh_preview();
                return;
            }
            Event::CtrlLeft => {
                self.close_field();
                self.focus = Focus::Tree;
                return;
            }
            Event::CtrlRight => {
                self.close_field();
                self.focus_or_open_right();
                return;
            }
            Event::Tab => {
                self.path_bar_tab();
                return;
            }
            _ => {}
        }

        let (slots, _) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
        let Some(edited) = self.field.handle_key(&mut slots[S_FIELD][..cap], ev) else {
            return;
        };
        if is_path {
            self.update_path_hint();
        }
        if edited {
            self.clear_status();
        }
    }

    #[inline(never)]
    fn handle_tree_event(&mut self, ev: Event, view_rows: usize) {
        match ev {
            Event::AltUp => self.up_root(),
            Event::CtrlN => self.start_new_item(),
            Event::CtrlC => self.copy_selected_path(),
            // `pin_selected_item` returns `None` on the root row, so `start_delete` is a no-op there.
            Event::Delete => self.start_delete(),
            Event::F2 | Event::AltR | Event::ShiftRight => self.rename_or_path_bar(),
            _ => self.handle_tree_nav(ev, view_rows),
        }
    }

    #[inline(never)]
    fn copy_selected_path(&mut self) {
        if self.tree.root_selected {
            self.copy_live_path(None, None);
        } else if let Some(idx) = self.tree.selected_entry_idx() {
            let plen = copy_slot(&mut self.ui, S_TMP2, self.tree.entry_path(idx));
            self.copy_live_path(Some(plen), None);
        }
    }

    #[inline(never)]
    fn rename_or_path_bar(&mut self) {
        if self.tree.root_selected {
            self.open_path_bar();
        } else {
            self.start_rename();
        }
    }

    #[inline(never)]
    fn handle_tree_nav(&mut self, ev: Event, view_rows: usize) {
        let page = view_rows.max(1) as isize;
        let mut changed = false;
        match ev {
            Event::Home => {
                let was_root = self.tree.root_selected;
                let old = self.tree.selected;
                self.tree.root_selected = false;
                self.tree.selected = 0;
                self.tree.scroll = 0;
                changed = was_root || old != 0;
            }
            Event::Up | Event::Down | Event::PgUp | Event::PgDn | Event::End => {
                if ev == Event::End {
                    self.tree.root_selected = false;
                }
                let delta = if ev == Event::End {
                    isize::MAX / 2
                } else {
                    ev.nav_delta(page)
                };
                changed = self.tree.move_by(delta);
            }
            Event::Right | Event::Enter => {
                if self.tree.root_selected {
                    self.open_path_bar();
                    return;
                }
                if let Some(idx) = self.tree.selected_entry_idx() {
                    let kind = self.tree.entry(idx).kind();
                    if kind == EntryKind::Dir {
                        match self.tree.activate_dir(&self.root, idx, ev == Event::Right) {
                            Ok(c) => changed = c,
                            Err(e) => self.set_err(e),
                        }
                    } else if ev == Event::Right {
                        self.start_rename();
                        return;
                    } else {
                        if kind == EntryKind::File {
                            let rel = self.tree.entry_path(idx);
                            let is_bin = matches!(self.preview.state, PreviewState::Binary { .. })
                                && self.preview.rel_path() == rel;
                            if let Some(opener) = external_opener_for_name(rel, is_bin) {
                                let plen = copy_slot(&mut self.ui, S_TMP1, rel);
                                self.launch_external(Some(plen), opener);
                                return;
                            }
                        }
                        self.open_entry_in_editor(idx, kind);
                    }
                }
            }
            Event::Left => changed = self.tree.collapse_or_parent(&self.root),
            Event::Esc => {
                changed = self.tree.clear_filter(&self.root);
                self.clear_status();
            }
            Event::CtrlU => changed = self.tree.clear_filter(&self.root),
            Event::Backspace => changed = self.tree.pop_filter_char(&self.root),
            Event::Char(ch) | Event::PasteChar(ch) if ch >= ' ' && ch != '\x7f' => {
                self.tree.push_filter_char(ch, &self.root);
                changed = true;
            }
            _ => {}
        }
        if changed {
            self.clear_status();
            self.refresh_preview();
        }
    }

    #[inline(never)]
    fn flush_paste(&mut self) {
        if !self.editor.flush_paste() {
            self.set_status(Status::FULL, SGR_RED);
        }
    }

    fn handle_editor_event(&mut self, ev: Event, view_rows: usize) {
        if ev == Event::Esc {
            self.clear_status();
            return;
        }
        if ev == Event::CtrlC {
            if self.editor.state.loaded {
                let plen = copy_slot(&mut self.ui, S_TMP2, self.editor.rel_path());
                let want = self.editor.file_id.inode();
                self.copy_live_path(Some(plen), Some(want));
            }
            return;
        }
        self.editor_detached = false;
        match self.editor.handle_key(ev, view_rows.max(1) as isize) {
            Ok(true) => self.clear_status(),
            Ok(false) => {}
            Err(()) => self.set_status(Status::FULL, SGR_RED),
        }
    }

    // -------------------------------------------------------------------------
    // Exact `frn` Cell-for-Cell ANSI-16 Rendering (Default BG, No `~` Tildes!)
    // -------------------------------------------------------------------------

    #[inline(never)]
    fn render(&mut self, cols: u16, rows: u16) {
        let total_cols = cols as usize;
        let total_rows = rows as usize;
        if total_cols == 0 || total_rows == 0 {
            self.last_tree_w = 0;
            self.last_right_w = 0;
            self.last_tree_h = 0;
            self.last_text_h = 0;
            self.last_rmode = RMODE_OTHER;
            self.frame.begin_frame();
            self.frame.end_frame();
            return;
        }
        let body_h = total_rows.saturating_sub(1);
        let text_h = body_h.saturating_sub(1);
        let prompt_active = self.prompt.is_some();
        let has_tree_footer = matches!(self.field_mode, FieldMode::NewItem { .. })
            || self.tree.filter_len > 0
            || self.tree.truncated;
        let tree_h =
            body_h.saturating_sub(usize::from(has_tree_footer) + usize::from(prompt_active));
        let (tree_w, right_w) = if total_cols <= 2 {
            (total_cols, 0usize)
        } else {
            let target = if self.tree_w_override != 0 {
                self.tree_w_override as usize
            } else {
                START_TREE.min(total_cols * 2 / 5)
            };
            let tw = clamp_tree_width(total_cols, target);
            (tw, total_cols.saturating_sub(tw + 1))
        };
        let show_editor = self.help_top.is_none()
            && self.editor.state.loaded
            && (self.focus == Focus::Editor
                || (self.editor.state.dirty && self.selected_matches_editor()));
        let (mode, rmode, gw_val) = if self.help_top.is_some() {
            (RightMode::Help, RMODE_HELP, 0usize)
        } else if show_editor {
            let gw = compute_gutter_width(self.editor.line_count());
            (RightMode::Editor, RMODE_EDITOR, gw)
        } else {
            match self.preview.state {
                PreviewState::Text { line_count, .. } => {
                    let gw = compute_gutter_width(line_count);
                    (RightMode::Preview, RMODE_PREVIEW_TEXT, gw)
                }
                _ => (RightMode::Preview, RMODE_OTHER, 0),
            }
        };
        let text_x = if gw_val > 1 && gw_val <= right_w {
            gw_val
        } else {
            0
        };
        self.last_tree_w = tree_w as u16;
        self.last_right_w = right_w as u16;
        self.last_text_left = (tree_w + 1 + text_x) as u16;
        self.last_tree_h = tree_h as u16;
        self.last_text_h = text_h as u16;
        self.last_rmode = if right_w > 0 && text_h > 0 {
            rmode
        } else {
            RMODE_OTHER
        };

        self.tree.ensure_scroll(tree_h);
        let mut cursor = (0, 0);
        let mut text_off = match mode {
            RightMode::Editor => {
                let (rows, cols) = if self.focus == Focus::Editor && !self.editor_detached {
                    (text_h, right_w.saturating_sub(gw_val))
                } else {
                    (0, 0)
                };
                cursor = self.editor.ensure_cursor_visible(rows, cols);
                self.editor.state.top_offset()
            }
            RightMode::Preview => skip_lines(self.preview.text(), 0, self.preview.scroll_line),
            RightMode::Help => 0,
        };
        self.frame.begin_frame();
        self.render_top_bar(total_cols);
        let mut preview_last = 0usize;

        if mode == RightMode::Help {
            let (slots, _) = self.ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
            decode_help(&mut slots[S_TMP1]);
        }

        for r in 0..body_h {
            self.frame.move_to_row((r + 2) as u16);
            if prompt_active && r + 1 == body_h {
                self.render_prompt_row(total_cols);
                continue;
            }
            if r < tree_h {
                self.render_tree_row(r, tree_w);
            } else if has_tree_footer && r == tree_h {
                self.render_tree_footer(tree_w);
            } else {
                self.frame.push_spaces(tree_w);
            }
            if right_w > 0 {
                self.frame.push_raw(b"\x1b[90m\xe2\x94\x82\x1b[0m");
                if r < text_h {
                    match mode {
                        RightMode::Help => self.render_help_row(r, right_w),
                        RightMode::Editor => {
                            let line_idx = self.editor.state.scroll_line + r;
                            text_off = self.render_text_row(
                                true,
                                line_idx,
                                text_off,
                                text_x,
                                cursor.0 == line_idx,
                            );
                        }
                        RightMode::Preview => {
                            let before = text_off;
                            text_off = self.render_preview_row(r, text_off, text_x, right_w);
                            if matches!(self.preview.state, PreviewState::Text { .. })
                                && before < self.preview.text().len()
                            {
                                preview_last = self.preview.scroll_line + r + 1;
                            }
                        }
                    }
                } else {
                    self.render_right_status(mode, preview_last, cursor);
                }
            }
        }
        self.frame.end_frame();
    }

    #[inline(never)]
    fn render_top_bar(&mut self, total_cols: usize) {
        // `begin_frame` has just homed the cursor to row 1, column 1.
        let ver_w = VERSION_STR.len().min(total_cols);
        let path_w = total_cols.saturating_sub(ver_w + 1);

        self.frame.start_seg(path_w);
        if matches!(self.field_mode, FieldMode::PathBar) {
            let hlen = self.lens[S_HINT];
            let hint_tail = if self.hint_skip < hlen {
                slot_sub(&self.ui, S_HINT, self.hint_skip, hlen)
            } else {
                b""
            };
            self.frame.put_field(
                &mut self.field,
                slot_slice(&self.ui, S_FIELD, MAX_PATH_BYTES),
                hint_tail,
            );
        } else {
            let sgr = if self.tree.root_selected {
                if self.focus == Focus::Tree {
                    SGR_BLUE_REV
                } else {
                    SGR_BLUE_BOLD
                }
            } else {
                SGR_BLUE
            };
            let rlen = self.lens[S_ROOT];
            self.frame.put_sgr(sgr, slot_slice(&self.ui, S_ROOT, rlen));
        }
        self.frame.end_seg();

        if total_cols > path_w {
            self.frame
                .push_spaces(total_cols.saturating_sub(path_w + ver_w));
            if ver_w == VERSION_STR.len() {
                self.frame.push_raw(VERSION_COLORED);
            } else {
                self.frame.sgr(SGR_DIM);
                self.frame.push_raw(&VERSION_STR[..ver_w]);
                self.frame.sgr(SGR_RESET);
            }
        }
    }

    #[inline(never)]
    fn render_tree_row(&mut self, row: usize, tree_w: usize) {
        if self.tree.filter_len > 0 && self.tree.visible_len() == 0 {
            self.frame.start_seg(tree_w);
            if row == 0 {
                self.frame.put_sgr(SGR_DIM, b"no matches");
            }
            self.frame.end_seg();
            return;
        }
        let vis_idx = self.tree.scroll + row;
        let Some(entry_idx) = self.tree.visible_entry_idx(vis_idx) else {
            self.frame.push_spaces(tree_w);
            return;
        };
        let e = self.tree.entry(entry_idx);
        let is_dir = e.kind() == EntryKind::Dir;
        let renaming = matches!(self.field_mode, FieldMode::Rename { .. })
            && self.tree.entry_path(entry_idx)
                == slot_slice(&self.ui, S_TARGET, self.lens[S_TARGET]);
        let selected = vis_idx == self.tree.selected
            && !matches!(self.field_mode, FieldMode::PathBar)
            && !self.tree.root_selected
            && !renaming;
        let rev = selected && self.focus == Focus::Tree;

        self.frame.start_seg(tree_w);
        if self.tree.filter_len == 0 {
            self.frame.seg_spaces((e.depth() as usize) * 2);
        }
        if is_dir {
            self.frame.put_sgr(
                if rev { SGR_BLUE_REV } else { SGR_BLUE },
                if e.is_expanded() {
                    b"\xe2\x96\xbe "
                } else {
                    b"\xe2\x96\xb8 "
                },
            );
        } else {
            self.frame.seg_spaces(2);
        }

        if renaming {
            self.frame
                .put_field(&mut self.field, slot_slice(&self.ui, S_FIELD, 256), b"");
        } else {
            let name = self.tree.entry_name(entry_idx);
            let fg = frn_file_color(name, is_dir);
            if fg != 0 {
                self.frame.sgr(fg);
            }
            if rev {
                self.frame.sgr(SGR_REV);
            } else if selected {
                self.frame.sgr(SGR_BOLD);
            }
            let label = if self.tree.filter_len > 0 {
                self.tree.entry_path(entry_idx)
            } else {
                name
            };
            self.frame.put(label);
            if fg != 0 || selected {
                self.frame.sgr(SGR_RESET);
            }
        }
        self.frame.end_seg();
    }

    #[inline(never)]
    fn render_tree_footer(&mut self, tree_w: usize) {
        self.frame.start_seg(tree_w);
        let trunc_tag: &[u8] = if !self.tree.truncated {
            b""
        } else if self.tree.trunc_entries {
            b" 16384+ (truncated)"
        } else {
            b" (tree truncated)"
        };
        if matches!(self.field_mode, FieldMode::NewItem { .. }) {
            self.frame.put_sgr(SGR_DIM, b"new: ");
            self.frame.put_field(
                &mut self.field,
                slot_slice(&self.ui, S_FIELD, MAX_PATH_BYTES),
                b"",
            );
        } else if self.tree.filter_len > 0 {
            let query = self.tree.filter_bytes();
            let room = tree_w.saturating_sub(trunc_tag.len());
            if room > 8 {
                self.frame.put_sgr(SGR_DIM, b"filter: ");
                self.frame.put(utf8_tail_slice(query, room - 8));
            } else if room > 0 {
                self.frame.put(utf8_tail_slice(query, room));
            }
            if !trunc_tag.is_empty() {
                self.frame.put_sgr(SGR_YELLOW, trunc_tag);
            }
        } else if let Some((_, tag)) = trunc_tag.split_first() {
            self.frame.put_sgr(SGR_YELLOW, tag);
        }
        self.frame.end_seg();
    }

    #[inline(never)]
    fn render_text_row(
        &mut self,
        is_editor: bool,
        line_idx: usize,
        offset: usize,
        visible_gutter: usize,
        is_current: bool,
    ) -> usize {
        let right_w = usize::from(self.last_right_w);
        let buf = pane_text(&self.editor, &self.preview, is_editor);
        let at_eof = if is_editor {
            offset > buf.len()
                || (offset == buf.len() && line_idx > 0 && buf.last() != Some(&b'\n'))
        } else {
            offset >= buf.len()
        };
        if at_eof {
            self.frame.push_spaces(right_w);
            return buf.len() + 1;
        }

        let (send, end) = line_bounds(buf, offset);
        let slice = buf.get(offset..send).unwrap_or(b"");

        self.frame.start_seg(right_w);
        if visible_gutter != 0 {
            if !is_current {
                self.frame.sgr(SGR_DIM);
            }
            self.frame
                .push_u64_right((line_idx + 1) as u64, visible_gutter - 1);
            self.frame.push_byte(b' ');
            if !is_current {
                self.frame.sgr(SGR_RESET);
            }
            self.frame.seg_advance(visible_gutter);
        }

        let scroll_x = if is_editor {
            self.editor.state.scroll_x
        } else {
            0
        };
        let (sel_a, sel_b) = if self.mouse_mode == MOUSE_SEL_PREVIEW + u8::from(is_editor)
            && self.sel_anchor != self.sel_end
        {
            let lo = self.sel_anchor.min(self.sel_end) as usize;
            let hi = self.sel_anchor.max(self.sel_end) as usize;
            if hi <= offset || lo > end {
                (0, 0)
            } else {
                (
                    lo.saturating_sub(offset).min(slice.len()),
                    hi.saturating_sub(offset),
                )
            }
        } else {
            (0, 0)
        };
        let cur_rel = if sel_a < sel_b {
            usize::MAX
        } else if is_current && self.focus == Focus::Editor {
            self.editor
                .state
                .cursor
                .saturating_sub(offset)
                .min(slice.len())
        } else {
            usize::MAX
        };
        self.frame
            .put_line_window_sel(slice, scroll_x, cur_rel, sel_a, sel_b);
        self.frame.end_seg();
        if end < buf.len() {
            end + 1
        } else {
            buf.len() + 1
        }
    }

    #[inline(never)]
    fn render_preview_row(
        &mut self,
        row: usize,
        text_off: usize,
        visible_gutter: usize,
        right_w: usize,
    ) -> usize {
        if matches!(self.preview.state, PreviewState::Text { .. }) {
            return self.render_text_row(
                false,
                self.preview.scroll_line + row,
                text_off,
                visible_gutter,
                false,
            );
        }
        self.frame.start_seg(right_w);
        if row == 0 {
            match self.preview.state {
                PreviewState::Binary { total_size } => {
                    self.frame.sgr(SGR_DIM);
                    self.frame.put_size(b"binary file, ", total_size);
                    self.frame.sgr(SGR_RESET);
                }
                PreviewState::Refused(n) => self.frame.put_sgr(SGR_RED, self.preview.refusal(n)),
                PreviewState::Empty => {
                    let msg = if self.tree.filter_len > 0 && self.tree.visible_len() == 0 {
                        b"(no matching files)".as_slice()
                    } else if self.tree.visible_len() == 0 {
                        b"(empty directory)".as_slice()
                    } else {
                        b"".as_slice()
                    };
                    if !msg.is_empty() {
                        self.frame.put_sgr(SGR_DIM, msg);
                    }
                }
                PreviewState::Text { .. } => {}
            }
        }
        self.frame.end_seg();
        text_off
    }

    #[inline(never)]
    fn render_help_row(&mut self, row: usize, right_w: usize) {
        let top = self.help_top.unwrap_or(0).min(HELP_LINES - 1);
        self.help_top = Some(top);

        self.frame.start_seg(right_w);
        let help = slot_slice(&self.ui, S_TMP1, HELP_LEN);
        if let Some(rest) = help.get(skip_lines(help, 0, top + row)..) {
            let line = &rest[..line_end(rest, 0)];
            let mut tab = 0usize;
            while tab < line.len() && line[tab] != b'\t' {
                tab += 1;
            }
            if let Some((key, after)) = line.split_at_checked(tab)
                && let Some((_, desc)) = after.split_first()
            {
                self.frame.put(b"  ");
                self.frame.put(key);
                let pad_to = if right_w < 32 { key.len() + 3 } else { 22 };
                self.frame.seg_spaces(pad_to.saturating_sub(2 + key.len()));
                self.frame.put_sgr(SGR_DIM, desc);
            } else if !line.is_empty() {
                self.frame.put_sgr(SGR_BLUE, line);
            }
        }
        self.frame.end_seg();
    }

    #[inline(never)]
    fn emit_inline_status(&mut self, leading_gap: bool) {
        if self.status.text_len == 0 {
            return;
        }
        if leading_gap {
            self.frame.put(b"  ");
        }
        self.frame.sgr(if self.status.sgr != 0 {
            self.status.sgr
        } else {
            SGR_DIM
        });
        if self.status.name_len > 0 {
            self.frame
                .put(slot_slice(&self.ui, S_STATUS, usize::from(self.status.name_len)));
        }
        let end = STATUS_TEXT + usize::from(self.status.text_len);
        self.frame.put(slot_sub(&self.ui, S_STATUS, STATUS_TEXT, end));
        self.frame.sgr(SGR_RESET);
    }

    #[inline(never)]
    fn render_right_status(&mut self, mode: RightMode, preview_last: usize, pos: (usize, usize)) {
        let right_w = usize::from(self.last_right_w);
        self.frame.start_seg(right_w);
        let msg_w = if self.status.text_len == 0 {
            0
        } else {
            2 + usize::from(self.status.name_len) + usize::from(self.status.text_len)
        };

        match mode {
            RightMode::Help => {
                self.frame.put_sgr(
                    SGR_DIM,
                    b"keys: F1, Alt-H, Esc or Shift-Right closes, Up or Down scrolls",
                );
            }
            RightMode::Editor => {
                let (line, col) = pos;
                let is_crlf = self.editor.line_ending() == LineEnding::Crlf;
                let loc_w = 11
                    + compute_gutter_width(line + 1)
                    + compute_gutter_width(col + 1)
                    + if is_crlf { 6 } else { 0 };
                let reserve = msg_w + loc_w + if self.editor.state.dirty { 2 } else { 0 };
                let name_cap = right_w.saturating_sub(reserve);
                self.frame.put_sgr_capped(
                    if self.focus == Focus::Editor {
                        SGR_BLUE
                    } else {
                        0
                    },
                    self.editor.filename(),
                    name_cap,
                );
                if self.editor.state.dirty {
                    self.frame.put_sgr(SGR_YELLOW, b" +");
                }
                self.emit_inline_status(name_cap > 0 || self.editor.state.dirty);
                self.frame.sgr(SGR_DIM);
                self.frame.put_num(b"  ln ", line as u64 + 1);
                self.frame.put_num(b", col ", col as u64 + 1);
                if is_crlf {
                    self.frame.put(b"  CRLF");
                }
                self.frame.sgr(SGR_RESET);
            }
            RightMode::Preview => {
                if self.preview.has_file() {
                    let name_cap = right_w.saturating_sub(msg_w);
                    self.frame
                        .put_sgr_capped(0, self.preview.filename(), name_cap);
                    self.emit_inline_status(name_cap > 0);
                    self.frame.sgr(SGR_DIM);
                    match self.preview.state {
                        PreviewState::Text { total_size, .. }
                        | PreviewState::Binary { total_size } => {
                            self.frame.put_size(b"  ", total_size);
                            if let PreviewState::Text {
                                line_count,
                                partial,
                                ..
                            } = self.preview.state
                            {
                                let first_line = if preview_last > 0 {
                                    self.preview.scroll_line + 1
                                } else {
                                    0
                                };
                                self.frame.put_num(b"  lines ", first_line as u64);
                                self.frame.put_num(b"-", preview_last as u64);
                                self.frame.put_num(b" of ", line_count as u64);
                                if partial {
                                    self.frame.put(b", first 64 KB");
                                }
                            }
                        }
                        _ => {}
                    }
                    self.frame.sgr(SGR_RESET);
                    if self.editor.state.loaded && self.editor.state.dirty {
                        self.frame.sgr(SGR_YELLOW);
                        self.frame.put(b"  ");
                        self.frame.put(self.editor.filename());
                        self.frame.put(b" +");
                        self.frame.sgr(SGR_RESET);
                    }
                } else {
                    if self.status.text_len != 0 {
                        self.emit_inline_status(false);
                        self.frame.put(b"  ");
                    }
                    self.frame.put_sgr(
                        SGR_DIM,
                        b"F1 keys \xc2\xb7 Ctrl-S save \xc2\xb7 Ctrl-Q quit",
                    );
                }
            }
        }
        self.frame.end_seg();
    }

    #[inline(never)]
    fn render_prompt_row(&mut self, total_cols: usize) {
        let is_del = matches!(self.prompt, Some(PromptAction::Delete));
        let (sgr, prefix, suffix): (u8, &[u8], &[u8]) = if is_del {
            (
                SGR_RED,
                b"delete ",
                b"? Enter moves it to the Trash, Esc cancels",
            )
        } else {
            (
                SGR_YELLOW,
                b"",
                b" has unsaved edits: S save, D discard, Esc cancel",
            )
        };
        self.frame.start_seg(total_cols);
        self.frame.sgr(sgr);
        self.frame.put(prefix);
        let name_room = total_cols.saturating_sub(prefix.len() + suffix.len());
        if name_room > 0 {
            let name = if is_del {
                self.pending_delete.as_ref().map_or(&b""[..], |pd| {
                    slot_sub(&self.ui, S_TARGET, pd.name_off, pd.rel_len)
                })
            } else {
                self.editor.rel_path()
            };
            self.frame.put_sgr_capped(0, name, name_room);
        }
        self.frame.put(suffix);
        self.frame.sgr(SGR_RESET);
        self.frame.end_seg();
    }
}

#[inline(never)]
fn pane_text<'a>(editor: &'a Editor, preview: &'a Preview, is_editor: bool) -> &'a [u8] {
    if is_editor {
        editor.text()
    } else {
        preview.text()
    }
}

#[inline(never)]
fn slot_slice(ui: &MmapBytes<UI_ARENA_CAP>, slot: usize, len: usize) -> &[u8] {
    slot_sub(ui, slot, 0, len)
}

// Keep the bounds check, sharing the same cold failure as slot_sub.
#[inline(always)]
fn checked_prefix(buf: &[u8], len: usize) -> &[u8] {
    match buf.get(..len) {
        Some(prefix) => prefix,
        None => bad_arena_view(),
    }
}

#[cold]
#[inline(never)]
pub(crate) fn bad_arena_view() -> ! {
    panic!()
}

#[inline(never)]
fn slot_sub(ui: &MmapBytes<UI_ARENA_CAP>, slot: usize, start: usize, end: usize) -> &[u8] {
    let base = slot * SLOT_SZ;
    ui.as_slice()
        .get(base + start..base + end)
        .unwrap_or_else(|| bad_arena_view())
}

#[inline(never)]
fn copy_slot(ui: &mut MmapBytes<UI_ARENA_CAP>, slot: usize, src: &[u8]) -> usize {
    let base = slot * SLOT_SZ;
    copy_trunc(&mut ui.as_mut_slice()[base..base + MAX_PATH_BYTES], src)
}

#[inline(never)]
fn copy_slot_within(ui: &mut MmapBytes<UI_ARENA_CAP>, src: usize, dst: usize, len: usize) {
    let sb = src * SLOT_SZ;
    frn0::copy_within_bytes(ui.as_mut_slice(), sb..sb + len, dst * SLOT_SZ);
}

#[inline(never)]
fn line_bounds(buf: &[u8], off: usize) -> (usize, usize) {
    let end = line_end(buf, off);
    let send = if end > off && buf.get(end - 1) == Some(&b'\r') {
        end - 1
    } else {
        end
    };
    (send, end)
}

#[inline(never)]
fn scroll_clamp(cur: usize, down: bool, step: usize, max: usize) -> usize {
    if down {
        cur.saturating_add(step).min(max)
    } else {
        cur.saturating_sub(step)
    }
}

#[inline(never)]
fn clamp_tree_width(cols: usize, w: usize) -> usize {
    let max = cols * 3 / 5;
    if max < MIN_TREE {
        cols / 2
    } else {
        w.max(MIN_TREE).min(max)
    }
}

#[inline(never)]
fn compute_gutter_width(lines: usize) -> usize {
    let mut digits = 1usize;
    let mut v = lines.max(1);
    while v >= 10 {
        v /= 10;
        digits += 1;
    }
    digits + 1
}

#[inline(never)]
fn frn_file_color(name: &[u8], is_dir: bool) -> u8 {
    // Packed `<sgr_byte><ext>\0` table (zero relocations, zero stack fat pointers).
    const EXTS: &[u8] =
        b"\x24md\0\x24markdown\0\x24txt\0\x24rst\0\x23json\0\x23toml\0\x23yaml\0\x23yml\0\x23lock\0\x23ini\0\x23cfg\0\x5aenv\0";
    if is_dir {
        return SGR_BLUE;
    }
    if name.first() == Some(&b'.') {
        return SGR_DIM;
    }
    frn0::path::ext_tag(name, EXTS).unwrap_or(0)
}

fn utf8_tail_slice(s: &[u8], max_bytes: usize) -> &[u8] {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && (s[start] & 0xC0) == 0x80 {
        start += 1;
    }
    &s[start..]
}

#[inline(never)]
fn decode_help(out: &mut [u8]) {
    if expand_bpe(HELP_STREAM, out, 0) != HELP_LEN {
        bad_arena_view();
    }
}

fn expand_bpe(stream: &[u8], out: &mut [u8], mut used: usize) -> usize {
    for &t in stream {
        if t < 128 {
            out[used] = t;
            used += 1;
        } else {
            used = expand_bpe(&PAIRS[usize::from(t - 128)], out, used);
        }
    }
    used
}

/// Safe entry point invoked from `sys::frn_main`.
pub fn run_main(args: impl Iterator<Item = &'static [u8]>, env: impl FnOnce() -> (Option<&'static [u8]>, Option<&'static [u8]>)) -> i32 {
    let (fd, msg, code): (i32, &[u8], i32) = match parse_cli_args(args) {
        Ok(CliAction::Run { path, pos }) => return run_app(path.unwrap_or(b"."), pos, env),
        Ok(CliAction::Version) => (STDOUT_FD, VERSION_LINE, 0),
        Ok(CliAction::Help) => (STDOUT_FD, HELP_CLI, 0),
        Err(CliErr::UnknownOption) => (STDERR_FD, b"frn0: unknown option\n", 1),
        Err(CliErr::ExtraArg) => (STDERR_FD, b"frn0: unexpected extra argument\n", 1),
    };
    let _ = write_all(fd, msg);
    code
}

fn run_app(
    root_arg: &[u8],
    preset_pos: Option<(usize, usize)>,
    env: impl FnOnce() -> (Option<&'static [u8]>, Option<&'static [u8]>),
) -> i32 {

    let (home, xdg_data_home) = env();
    let mut ui = MmapBytes::<UI_ARENA_CAP>::alloc();
    let mut fid = FileId::zeroed();
    let mut pos = (0usize, 0usize);
    let pending = {
        let (slots, _) = ui.as_chunks_mut::<SLOT_SZ, SLOTS_N>();
        match open_cli_target(root_arg, preset_pos, &mut slots[S_TARGET], &mut fid, &mut pos) {
            Ok(v) => v,
            Err(e) => {
                let _ = write_all(STDERR_FD, b"frn0: ");
                let n = e.short_msg().decode(0, &mut slots[S_TMP1]);
                let _ = write_all(STDERR_FD, checked_prefix(slots[S_TMP1].as_slice(), n));
                let _ = write_all(STDERR_FD, b"\n");
                core::mem::forget(ui);
                return 1;
            }
        }
    };

    let mut term = match Terminal::enter() {
        Ok(t) => t,
        Err(_) => {
            let _ = write_all(STDERR_FD, b"frn0: stdin is not a terminal\n");
            core::mem::forget((ui, pending));
            return 1;
        }
    };

    let mut app = App::new(ui, pending, &fid, pos, home, xdg_data_home);
    let mut input = InputReader::new();
    app.render(term.cols, term.rows);

    let mut exit_code = 0;
    loop {
        // An ignored control or partial sequence can trigger a refill before
        // the next event. Finish the run before polling, dispatch or redraw.
        let ev = input.next_event(|| app.flush_paste());
        if !matches!(ev, Event::PasteChar(_)) {
            app.flush_paste();
        }
        if ev == Event::Resize {
            term.refresh_size();
        }
        let had_prompt = app.prompt.is_some();
        let quit = app.handle_event(ev, term.cols, term.rows);
        if app.fatal_exit {
            exit_code = 1;
            break;
        }
        if quit {
            break;
        }
        let opened = !had_prompt && app.prompt.is_some();
        if opened {
            input.guard_prompt();
        }
        // A new prompt always renders, even with tainted bytes still buffered.
        if opened || ev == Event::PasteEnd || !input.is_pasting_buffered() {
            if matches!(ev, Event::PasteChar(_)) {
                app.flush_paste();
            }
            app.render(term.cols, term.rows);
        }
    }

    // Restore terminal first; OS reclaims all mmaps and fds atomically on exit_group.
    drop(term);
    if exit_code != 0 {
        let _ = write_all(STDERR_FD, b"frn0: fatal signal mask restore failure\n");
    }
    core::mem::forget(app);
    exit_code
}
