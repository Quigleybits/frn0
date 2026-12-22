//! Zero-`unsafe` arena-backed directory tree with real Rust bounds checks,
//! lazy expansion, bounded SSE2 recursive filter, and explicit truncation flag.

use frn0::path::{MAX_PATH_BYTES, split_parent_basename, strip_path_prefix};
use frn0::sanitize::encode_utf8_buf;
use frn0::simd::ascii_lower;

use crate::safe_fs::{FsError, RootDir};
use crate::sys::{
    AT_FDCWD, DT_DIR, DT_LNK, DT_REG, DT_UNKNOWN, EINTR, MmapBytes, MmapVec, O_CLOEXEC,
    O_DIRECTORY, O_NONBLOCK, O_PATH, O_RDONLY, OwnedFd, S_IFDIR, S_IFLNK, S_IFREG,
    next_real_dirent, sys_close, sys_getdents64, sys_openat,
};

pub const MAX_ENTRIES: usize = 16384;
pub const NAME_POOL_CAP: usize = 1024 * 1024;
pub const MAX_WALK_DEPTH: u8 = 12;
pub const MAX_FILTER_LEN: usize = 64;
const GETDENTS_CAP: usize = 32 * 1024;
const PARENT_OFF: usize = GETDENTS_CAP;
// Keep scratch and the first names together. Entry offsets start at the name pool.
const NAMES_OFF: usize = PARENT_OFF + MAX_PATH_BYTES + 1;
const TREE_ARENA_CAP: usize = NAMES_OFF + NAME_POOL_CAP;

const DEPTH_MASK: u8 = 0x3f;
const FLAG_EXPANDED: u8 = 0x40;
const FLAG_LOADED: u8 = 0x80;

const _: () = assert!(
    DT_DIR as u16 == S_IFDIR >> 12
        && DT_REG as u16 == S_IFREG >> 12
        && DT_LNK as u16 == S_IFLNK >> 12
        && MAX_ENTRIES <= i16::MAX as usize
        && MAX_WALK_DEPTH <= DEPTH_MASK
        && core::mem::size_of::<Entry>() == 16
);

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    Dir = 0,
    File = 1,
    Symlink = 2,
    Other = 3,
}

#[derive(Clone, Copy)]
pub struct Entry {
    pub path_off: u32,
    pub path_len: u16,
    pub name_off: u16,
    pub parent_idx: i16,
    pub first_child: i16,
    pub next_sibling: i16,
    depth_flags: u8,
    pub kind: EntryKind,
}

impl Entry {
    pub const ZERO: Self = Self {
        path_off: 0,
        path_len: 0,
        name_off: 0,
        parent_idx: 0,
        first_child: 0,
        next_sibling: 0,
        depth_flags: 0,
        kind: EntryKind::Dir,
    };
    pub fn kind(&self) -> EntryKind {
        self.kind
    }

    pub fn depth(&self) -> u8 {
        self.depth_flags & DEPTH_MASK
    }

    pub fn is_expanded(&self) -> bool {
        (self.depth_flags & FLAG_EXPANDED) != 0
    }

    pub fn set_expanded(&mut self, v: bool) {
        if v {
            self.depth_flags |= FLAG_EXPANDED;
        } else {
            self.depth_flags &= !FLAG_EXPANDED;
        }
    }

    pub fn is_loaded(&self) -> bool {
        (self.depth_flags & FLAG_LOADED) != 0
    }

    pub fn set_loaded(&mut self) {
        self.depth_flags |= FLAG_LOADED;
    }
}

#[repr(C)]
pub struct Tree {
    entries: MmapVec<Entry, MAX_ENTRIES>,
    // Every visible index is a nonnegative i16 tree link.
    visible: MmapVec<u16, MAX_ENTRIES>,
    arena: MmapBytes<TREE_ARENA_CAP>,
    name_used: usize,
    pub selected: usize,
    pub scroll: usize,
    pub filter_len: usize,
    root_first_child: i16,
    root_loaded: bool,
    full_walk_done: bool,
    hard_truncated: bool,
    pub truncated: bool,
    pub trunc_entries: bool,
    pub root_selected: bool,
    filter: [u8; MAX_FILTER_LEN],
    filter_lower: [u8; MAX_FILTER_LEN],
}

impl Tree {
    #[inline(never)]
    pub fn new() -> Self {
        Self {
            // Top-down mmap puts visible indices and entries just below scratch.
            arena: MmapBytes::alloc(),
            visible: MmapVec::new(),
            entries: MmapVec::new(),
            name_used: 0,
            root_first_child: -1,
            root_loaded: false,
            full_walk_done: false,
            hard_truncated: false,
            truncated: false,
            trunc_entries: false,
            root_selected: false,
            selected: 0,
            scroll: 0,
            filter: [0u8; MAX_FILTER_LEN],
            filter_lower: [0u8; MAX_FILTER_LEN],
            filter_len: 0,
        }
    }

    #[inline]
    fn names(&self) -> &[u8] {
        &self.arena.as_slice()[NAMES_OFF..]
    }

    /// Strict bounds-checked entry access (never silently falls back to entry 0).
    pub fn entry(&self, idx: usize) -> Entry {
        self.entries[idx]
    }

    pub fn visible_len(&self) -> usize {
        self.visible.len()
    }

    pub fn visible_entry_idx(&self, vis: usize) -> Option<usize> {
        self.visible.as_slice().get(vis).map(|&index| index as usize)
    }

    pub fn selected_entry_idx(&self) -> Option<usize> {
        if self.root_selected {
            None
        } else {
            self.visible_entry_idx(self.selected)
        }
    }

    /// Returns the relative directory path where `Ctrl-N` creates new items.
    pub fn creation_folder(&self) -> &[u8] {
        let Some(idx) = self.selected_entry_idx() else {
            return b".";
        };
        let path = self.entry_path(idx);
        if self.entries[idx].kind() == EntryKind::Dir {
            path
        } else {
            split_parent_basename(path).map_or(b".", |(p, _)| p)
        }
    }

    #[inline(never)]
    pub fn reset(&mut self) {
        self.entries.clear();
        self.visible.clear();
        self.name_used = 0;
        self.root_first_child = -1;
        self.root_loaded = false;
        self.full_walk_done = false;
        self.hard_truncated = false;
        self.truncated = false;
        self.trunc_entries = false;
        self.root_selected = false;
        self.selected = 0;
        self.scroll = 0;
    }

    pub fn filter_bytes(&self) -> &[u8] {
        crate::checked_prefix(self.filter.as_slice(), self.filter_len)
    }

    pub fn entry_path(&self, idx: usize) -> &[u8] {
        entry_full(&self.entries[idx], self.arena.as_slice())
    }

    pub fn entry_name(&self, idx: usize) -> &[u8] {
        entry_basename(&self.entries[idx], self.names())
    }

    pub fn load_root(&mut self, root: &RootDir, target: &[u8], pin: bool) -> Result<(), FsError> {
        let res = self.load_dir_children_with(root, -1, pin.then_some(target));
        if target.is_empty() {
            self.rebuild_visible(root);
        } else if !self.select_rel_path(root, target) && pin {
            self.root_selected = true;
        }
        res
    }

    fn load_dir_children(&mut self, root: &RootDir, dir_idx: i16) -> Result<(), FsError> {
        self.load_dir_children_with(root, dir_idx, None)
    }

    fn load_dir_children_with(
        &mut self,
        root: &RootDir,
        dir_idx: i16,
        pin_file: Option<&[u8]>,
    ) -> Result<(), FsError> {
        let (scratch, names) = self.arena.as_mut_slice().split_at_mut(NAMES_OFF);
        let (dents, parent_scratch) = scratch.split_at_mut(PARENT_OFF);
        let (parent_len, child_depth) = if dir_idx < 0 {
            if self.root_loaded {
                return Ok(());
            }
            (0usize, 0u8)
        } else {
            let e = &mut self.entries[dir_idx as usize];
            if e.kind() != EntryKind::Dir || e.is_loaded() {
                return Ok(());
            }
            let edepth = e.depth();
            if edepth >= MAX_WALK_DEPTH {
                self.hard_truncated = true;
                self.truncated = true;
                e.set_loaded();
                return Ok(());
            }
            let plen = e.path_len as usize;
            let start = e.path_off as usize;
            (
                frn0::copy_trunc(parent_scratch, &names[start..start + plen]),
                edepth + 1,
            )
        };

        let parent = crate::checked_prefix(parent_scratch, parent_len);
        let dir_path = if parent.is_empty() {
            b".".as_slice()
        } else {
            parent
        };
        let dir_fd = match root.open_dir(dir_path) {
            Ok(fd) => fd,
            Err(e) => {
                // Record truncation and leave loaded state unset so retry works.
                self.truncated = true;
                return Err(e);
            }
        };
        let start_idx = self.entries.len();
        let start_name_used = self.name_used;

        // Reserve a row first for a verified direct root file target so truncation
        // (entry or name-pool cap) or `.git` skipping can never omit it from the tree.
        if let Some(leaf) = pin_file {
            let _ = alloc_push_entry(
                &mut self.entries,
                names,
                &mut self.name_used,
                b"",
                leaf,
                dir_idx,
                child_depth,
                EntryKind::File,
            );
        }

        let outcome = frn0::drive_dir_batches(
            &mut self.entries,
            dents,
            |entries| entries.is_full(),
            |dents| sys_getdents64(dir_fd.raw(), dents).map(|n| n as usize),
            EINTR,
            |entries, mut rem| {
                while let Some((name, d_type, has_slash)) = next_real_dirent(&mut rem) {
                    if name == b".git" || pin_file == Some(name) {
                        continue;
                    }
                    if has_slash {
                        self.hard_truncated = true;
                        self.truncated = true;
                        continue;
                    }
                    // Classify `DT_UNKNOWN` directly against the already-open listing FD
                    // via `statx(AT_SYMLINK_NOFOLLOW | AT_NO_AUTOMOUNT)` BEFORE allocating path bytes:
                    // - Mount-excluded siblings / vanished children skip cleanly without suppressing
                    //   healthy siblings or truncating the directory.
                    // - Leaf symlinks classify as `DT_LNK` directly without walking ancestors.
                    // - Genuine transient `statx` errors roll back atomically and stay retryable.
                    let dt = if d_type == DT_UNKNOWN {
                        match root.classify_dirent_at(dir_fd.raw(), name) {
                            frn0::DtUnknownOutcome::Type(t) => t,
                            frn0::DtUnknownOutcome::SkipChild => continue,
                            frn0::DtUnknownOutcome::RetryDir => {
                                return frn0::DirBatchStep::IoError;
                            }
                        }
                    } else {
                        d_type
                    };
                    let kind = match dt {
                        DT_DIR => EntryKind::Dir,
                        DT_REG => EntryKind::File,
                        DT_LNK => EntryKind::Symlink,
                        _ => EntryKind::Other,
                    };
                    if !alloc_push_entry(
                        entries,
                        names,
                        &mut self.name_used,
                        parent,
                        name,
                        dir_idx,
                        child_depth,
                        kind,
                    ) {
                        self.hard_truncated = true;
                        self.truncated = true;
                        // Stop reading once no further child of this directory can fit.
                        if frn0::dir_names_exhausted(names.len() - self.name_used, parent_len) {
                            return frn0::DirBatchStep::EntriesFull;
                        }
                        continue;
                    }
                    if entries.is_full() {
                        return frn0::DirBatchStep::EntriesFull;
                    }
                }
                frn0::DirBatchStep::Continue
            },
        );
        match outcome {
            frn0::DirLoadOutcome::Done => {}
            frn0::DirLoadOutcome::EntriesFull => {
                self.hard_truncated = true;
                self.truncated = true;
                self.trunc_entries |= self.entries.is_full();
            }
            frn0::DirLoadOutcome::IoError => {
                // Roll back partial batch atomically; leave `loaded` unset so reload/retry works.
                self.entries.truncate(start_idx);
                self.name_used = start_name_used;
                self.truncated = true;
                return Err(FsError::Io);
            }
        }

        // Commit sorted entries, sibling links, and loaded state together after read completes.
        let end_idx = self.entries.len();
        if end_idx > start_idx {
            let ents = self.entries.as_mut_slice();
            sort_entry_slice(&mut ents[start_idx..end_idx], names);
            let mut i = start_idx;
            while i < end_idx {
                ents[i].next_sibling = if i + 1 < end_idx { (i + 1) as i16 } else { -1 };
                i += 1;
            }
            if dir_idx < 0 {
                self.root_first_child = start_idx as i16;
            } else {
                ents[dir_idx as usize].first_child = start_idx as i16;
            }
        }
        if dir_idx < 0 {
            self.root_loaded = true;
        } else {
            self.entries[dir_idx as usize].set_loaded();
        }
        Ok(())
    }

    #[inline(never)]
    fn ensure_full_walk(&mut self, root: &RootDir) {
        if self.full_walk_done {
            return;
        }
        // Always retry an uncommitted root first; never mark an empty tree complete.
        if !self.root_loaded && self.load_dir_children(root, -1).is_err() {
            self.truncated = true;
            return;
        }
        let mut incomplete = self.hard_truncated;
        let mut idx = 0usize;
        while idx < self.entries.len() {
            if self.entries.is_full() {
                self.hard_truncated = true;
                self.truncated = true;
                self.trunc_entries = true;
                incomplete = true;
                break;
            }
            let e = self.entries[idx];
            if e.kind() == EntryKind::Dir && !e.is_loaded() {
                if self.load_dir_children(root, idx as i16).is_err() {
                    self.truncated = true;
                    incomplete = true;
                }
            }
            idx += 1;
        }
        incomplete |= self.hard_truncated;
        self.full_walk_done = self.root_loaded && !incomplete;
        if self.full_walk_done {
            // Clear transient truncation once the full walk succeeds cleanly!
            self.truncated = false;
        }
    }

    #[inline(never)]
    pub fn rebuild_visible(&mut self, root: &RootDir) {
        let filtering = self.filter_len > 0;
        if filtering {
            self.ensure_full_walk(root);
        }

        self.visible.clear();
        // Each entry occurs at most once, so the whole preorder fits in visible.
        // Children follow their parent in entries, so the parent chain is finite.
        let entries = self.entries.as_slice();
        let mut cur = self.root_first_child;
        while cur >= 0 {
            let mut e = &entries[cur as usize];
            if self.visible.push(cur as u16).is_none() {
                break;
            }
            // Only a loaded directory can have a first child.
            if e.first_child >= 0 && (filtering || e.is_expanded()) {
                cur = e.first_child;
            } else {
                // Climb until this entry has a sibling or we reach the root.
                while e.next_sibling < 0 && e.parent_idx >= 0 {
                    e = &entries[e.parent_idx as usize];
                }
                cur = e.next_sibling;
            }
        }

        self.filter_visible();
        if self.visible.len() == 0 {
            self.selected = 0;
            self.scroll = 0;
        } else if self.selected >= self.visible.len() {
            self.selected = self.visible.len() - 1;
        }
    }

    pub fn ensure_scroll(&mut self, view_rows: usize) {
        if view_rows == 0 || self.visible.len() == 0 {
            self.scroll = 0;
            return;
        }
        if self.selected < self.scroll {
            self.scroll = self.selected;
        } else if self.selected >= self.scroll + view_rows {
            self.scroll = self.selected + 1 - view_rows;
        }
    }

    pub fn move_by(&mut self, delta: isize) -> bool {
        if self.root_selected {
            if delta > 0 && self.visible.len() > 0 {
                self.root_selected = false;
                self.selected = 0;
                return true;
            }
            return false;
        }
        if self.visible.len() == 0 {
            if delta < 0 && self.filter_len == 0 {
                self.root_selected = true;
                return true;
            }
            return false;
        }
        if delta < 0 && self.selected == 0 && self.filter_len == 0 {
            self.root_selected = true;
            return true;
        }
        let old = self.selected;
        self.selected = if delta < 0 {
            old.saturating_sub((-delta) as usize)
        } else {
            old.saturating_add(delta as usize).min(self.visible.len() - 1)
        };
        self.selected != old
    }

    fn set_dir_expanded(&mut self, root: &RootDir, idx: usize, expand: bool) -> Result<(), FsError> {
        if expand && !self.entries[idx].is_loaded() {
            self.load_dir_children(root, idx as i16)?;
        }
        self.entries[idx].set_expanded(expand);
        self.rebuild_visible(root);
        Ok(())
    }

    /// Acts on the directory entry `idx` (the caller has already checked that it is a directory).
    /// `descend == true` (`Right`): expand it when collapsed, else step onto its first child.
    /// `descend == false` (`Enter`): toggle it.
    pub fn activate_dir(&mut self, root: &RootDir, idx: usize, descend: bool) -> Result<bool, FsError> {
        let e = self.entries[idx];
        let expanded = e.is_expanded();
        if descend && expanded {
            let step = e.first_child >= 0 && self.selected + 1 < self.visible.len();
            if step {
                self.selected += 1;
            }
            return Ok(step);
        }
        self.set_dir_expanded(root, idx, !expanded)?;
        Ok(true)
    }

    pub fn collapse_or_parent(&mut self, root: &RootDir) -> bool {
        if self.root_selected {
            return false;
        }
        let Some(idx) = self.selected_entry_idx() else {
            if self.filter_len == 0 {
                self.root_selected = true;
                return true;
            }
            return false;
        };
        let e = self.entries[idx];
        if e.kind() == EntryKind::Dir && e.is_expanded() {
            let _ = self.set_dir_expanded(root, idx, false);
            return true;
        }
        if e.parent_idx >= 0 {
            let target = e.parent_idx as u16;
            if let Some(pos) = self.visible.as_slice().iter().position(|&v| v == target) {
                self.selected = pos;
                return true;
            }
        } else if self.selected == 0 && self.filter_len == 0 {
            self.root_selected = true;
            return true;
        }
        false
    }

    fn find_child_by_name(&self, parent_idx: i16, name: &[u8]) -> Option<usize> {
        let mut cur = if parent_idx < 0 {
            self.root_first_child
        } else {
            self.entries[parent_idx as usize].first_child
        };
        while cur >= 0 {
            let u = cur as usize;
            if self.entry_name(u) == name {
                return Some(u);
            }
            cur = self.entries[u].next_sibling;
        }
        None
    }

    /// Expands all directory components of `rel` (or only ancestors if `expand_leaf == false`).
    fn expand_rel_chain(&mut self, root: &RootDir, rel: &[u8], expand_leaf: bool) {
        if rel.is_empty() || rel == b"." {
            return;
        }
        let mut parent = -1i16;
        let mut start = 0usize;
        let mut i = 0usize;
        while i <= rel.len() {
            if i == rel.len() || rel[i] == b'/' {
                let is_last = i == rel.len();
                if is_last && !expand_leaf {
                    break;
                }
                let comp = &rel[start..i];
                let Some(idx) = self.find_child_by_name(parent, comp) else {
                    break;
                };
                if self.entries[idx].kind() != EntryKind::Dir {
                    break;
                }
                if !self.entries[idx].is_loaded() {
                    if self.load_dir_children(root, idx as i16).is_err() {
                        break;
                    }
                }
                self.entries[idx].set_expanded(true);
                parent = idx as i16;
                start = i + 1;
            }
            i += 1;
        }
    }

    pub fn select_rel_path(&mut self, root: &RootDir, target_rel: &[u8]) -> bool {
        self.expand_rel_chain(root, target_rel, false);
        self.rebuild_visible(root);
        for v in 0..self.visible.len() {
            let idx = self.visible[v] as usize;
            if self.entry_path(idx) == target_rel {
                self.selected = v;
                self.root_selected = false;
                return true;
            }
        }
        false
    }

    /// Reloads the tree from `root` while preserving expanded directories (remapping any
    /// renamed subtree prefix) and optionally selecting `select_rel`.
    #[inline(never)]
    pub fn reload_preserving(
        &mut self,
        root: &RootDir,
        remap: Option<(&[u8], &[u8])>,
        select_rel: Option<&[u8]>,
        scratch: &mut [u8],
    ) -> Result<(), FsError> {
        let mut used = 0usize;
        for i in 0..self.entries.len() {
            let e = self.entries[i];
            if e.kind() == EntryKind::Dir && e.is_expanded() {
                let p = self.entry_path(i);
                let (head, tail) = match remap.and_then(|(o, n)| strip_path_prefix(p, o).map(|t| (n, t))) {
                    Some(ht) => ht,
                    None => (p, &b""[..]),
                };
                if !append_nul_path(scratch, &mut used, head, tail) {
                    break;
                }
            }
        }

        self.reset();
        if let Err(e) = self.load_dir_children(root, -1) {
            self.visible.clear();
            self.selected = 0;
            self.scroll = 0;
            return Err(e);
        }

        let mut pos = 0usize;
        while let Some(ep) = frn0::next_cstr(crate::checked_prefix(scratch, used), &mut pos) {
            self.expand_rel_chain(root, ep, true);
        }
        if let Some(sel) = select_rel {
            let _ = self.select_rel_path(root, sel);
        } else {
            self.rebuild_visible(root);
        }
        Ok(())
    }

    fn reset_filter_view(&mut self, root: &RootDir, new_len: usize) {
        let old_len = self.filter_len;
        self.filter_len = new_len;
        self.root_selected = false;
        self.selected = 0;
        self.scroll = 0;

        // Only push_filter_char grows the filter. Every match of the longer
        // needle also matched its prefix at the same byte offset.
        if old_len == 0
            || new_len <= old_len
            || !self.full_walk_done
            || (self.truncated | self.hard_truncated)
            || self.visible.is_full()
        {
            self.rebuild_visible(root);
        } else {
            self.filter_visible();
        }
    }

    fn filter_visible(&mut self) {
        // Compact either a fresh walk or the previous matches in walk order.
        // The write index never passes the read index.
        let needle = crate::checked_prefix(self.filter_lower.as_slice(), self.filter_len);
        if needle.is_empty() {
            return;
        }
        let arena = self.arena.as_slice();
        let entries = self.entries.as_slice();
        let visible = self.visible.as_mut_slice();
        let mut kept = 0;
        for i in 0..visible.len() {
            let idx = visible[i];
            let e = &entries[idx as usize];
            let is_dir = e.kind() == EntryKind::Dir;
            if frn0::path::filter_accepts_entry(true, is_dir, entry_full(e, arena), needle) {
                visible[kept] = idx;
                kept += 1;
            }
        }
        self.visible.truncate(kept);
    }

    pub fn push_filter_char(&mut self, ch: char, root: &RootDir) {
        let mut tmp = [0u8; 4];
        let n = encode_utf8_buf(ch, &mut tmp);
        if self.filter_len + n > MAX_FILTER_LEN {
            return;
        }
        let mut len = self.filter_len;
        for &b in crate::checked_prefix(tmp.as_slice(), n) {
            self.filter[len] = b;
            self.filter_lower[len] = ascii_lower(b);
            len += 1;
        }
        self.reset_filter_view(root, len);
    }

    pub fn pop_filter_char(&mut self, root: &RootDir) -> bool {
        if self.filter_len == 0 {
            return false;
        }
        let mut len = self.filter_len - 1;
        while len > 0 && (self.filter[len] & 0xC0) == 0x80 {
            len -= 1;
        }
        self.reset_filter_view(root, len);
        true
    }

    #[inline(never)]
    pub fn clear_filter(&mut self, root: &RootDir) -> bool {
        if self.filter_len == 0 {
            return false;
        }
        self.reset_filter_view(root, 0);
        true
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn alloc_push_entry(
    entries: &mut MmapVec<Entry, MAX_ENTRIES>,
    pool: &mut [u8],
    name_used: &mut usize,
    parent: &[u8],
    name: &[u8],
    parent_idx: i16,
    depth: u8,
    kind: EntryKind,
) -> bool {
    let off = *name_used;
    let Some(dst) = pool.get_mut(off..) else {
        return false;
    };
    let Some(total) =
        frn0::path::join_prefixed((!parent.is_empty()).then_some(parent), name, dst)
            .filter(|&n| n > 0)
    else {
        return false;
    };
    let name_off = total - name.len();
    *name_used = off + total;
    let _ = entries.push(Entry {
        path_off: off as u32,
        path_len: total as u16,
        name_off: name_off as u16,
        parent_idx,
        first_child: -1,
        next_sibling: -1,
        depth_flags: depth & DEPTH_MASK,
        kind,
    });
    true
}

/// Safe Shellsort for a contiguous sibling slice (directories first, then
/// case-insensitive ASCII basename with deterministic exact tie-break).
#[inline(never)]
fn sort_entry_slice(entries: &mut [Entry], names: &[u8]) {
    let len = entries.len();
    let mut gap = 1usize;
    while gap < len / 3 {
        gap = gap * 3 + 1;
    }
    while gap >= 1 {
        for i in gap..len {
            let key_dir = entries[i].kind == EntryKind::Dir;
            let key_name = entry_basename(&entries[i], names);
            let mut j = i;
            while let Some(prev) = j.checked_sub(gap) {
                if !comes_after(&entries[prev], key_dir, key_name, names) {
                    break;
                }
                entries.swap(j, prev);
                j = prev;
            }
        }
        gap /= 3;
    }
}

/// Adds the pool offset here, once, so callers pass the whole tree arena.
#[inline(never)]
fn entry_full<'a>(e: &Entry, arena: &'a [u8]) -> &'a [u8] {
    let off = NAMES_OFF + e.path_off as usize;
    match arena.get(off..off + e.path_len as usize) {
        Some(path) => path,
        None => crate::bad_arena_view(),
    }
}

#[inline(never)]
fn entry_basename<'a>(e: &Entry, names: &'a [u8]) -> &'a [u8] {
    let off = e.path_off as usize;
    match names.get(off + e.name_off as usize..off + e.path_len as usize) {
        Some(name) => name,
        None => crate::bad_arena_view(),
    }
}

fn comes_after(a: &Entry, key_dir: bool, key_name: &[u8], names: &[u8]) -> bool {
    let a_dir = a.kind == EntryKind::Dir;
    if a_dir != key_dir {
        return key_dir;
    }
    cmp_names(entry_basename(a, names), key_name) > 0
}

#[inline(never)]
fn append_nul_path(dst: &mut [u8], used: &mut usize, a: &[u8], b: &[u8]) -> bool {
    let Some(rest) = dst.get_mut(*used..) else {
        return false;
    };
    let mut c = frn0::BufCursor::new(rest, rest.len());
    c.push(a);
    c.push(b);
    c.push(b"\0");
    if let Some(n) = c.finish() {
        *used += n;
        true
    } else {
        false
    }
}

#[inline(always)]
fn cmp_names(an: &[u8], bn: &[u8]) -> i32 {
    let mut tie = 0;
    for (&x, &y) in an.iter().zip(bn) {
        if x == y {
            continue;
        }
        // ASCII folding adds 32 to each uppercase byte. Keep the raw difference for ties.
        let raw = i32::from(x) - i32::from(y);
        let upper = i32::from(x.is_ascii_uppercase()) - i32::from(y.is_ascii_uppercase());
        let d = raw + 32 * upper;
        if d != 0 {
            return d;
        }
        if tie == 0 {
            tie = raw;
        }
    }
    if an.len() != bn.len() {
        return if an.len() < bn.len() { -1 } else { 1 };
    }
    tie
}

/// Lists sorted subdirectory names inside `dir_abs` matching `partial` prefix
/// (used by path-bar `Tab` completion and dim hints, zero heap allocation).
/// Exact-case prefix matches win whenever present; falls back to ASCII
/// case-insensitive prefix matching when zero exact-case matches exist.
#[inline(never)]
pub fn list_subdirs_matching(
    dir_abs: &[u8],
    partial: &[u8],
    dents_buf: &mut [u8],
    pool: &mut [u8],
    slots: &mut MmapVec<Entry, { crate::MAX_TAB_MATCHES }>,
) -> usize {
    slots.clear();
    let Ok(raw_fd) = sys_openat(
        AT_FDCWD,
        dir_abs,
        O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NONBLOCK,
        0,
    ) else {
        return 0;
    };
    let dir_fd = OwnedFd::new(raw_fd);
    let mut used = 0usize;
    let mut exact_only = false;

    'batches: loop {
        let nread = match sys_getdents64(dir_fd.raw(), dents_buf) {
            Ok(0) => break,
            Ok(n) => n as usize,
            Err(EINTR) => continue,
            Err(_) => break,
        };
        let mut rem = crate::checked_prefix(dents_buf, nread);
        while let Some((name, d_type, _)) = next_real_dirent(&mut rem) {
            let exact = name.starts_with(partial);
            if !exact && (exact_only || slots.is_full() || !frn0::starts_with_ascii_ci(name, partial)) {
                continue;
            }
            let is_dir = d_type == DT_DIR
                || ((d_type == DT_UNKNOWN || d_type == DT_LNK)
                    && sys_openat(dir_fd.raw(), name, O_PATH | O_DIRECTORY | O_CLOEXEC, 0)
                        .map(|fd| {
                            let _ = sys_close(fd);
                        })
                        .is_ok());
            if !is_dir {
                continue;
            }
            // A first exact match supersedes every folded match, even if
            // the name does not fit. Append at the end without moving a tail.
            if exact && !exact_only {
                slots.clear();
                used = 0;
            }
            exact_only = exact;
            let off = used;
            if frn0::replace_range(pool, &mut used, off, off, name) {
                let _ = slots.push(Entry {
                    path_off: off as u32,
                    path_len: name.len() as u16,
                    ..Entry::ZERO
                });
            }
            if exact_only && slots.is_full() {
                break 'batches;
            }
        }
    }

    sort_entry_slice(slots.as_mut_slice(), pool);
    slots.len()
}
