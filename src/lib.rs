//! Zero-crate `#![no_std]` pure logic core for `frn0`.
//!
//! Host-testable with `cargo test --manifest-path frn0/Cargo.toml --lib`.
//! `#![deny(unsafe_code)]` is enforced crate-wide; only `core/simd.rs` allows
//! unsafe for baseline x86_64 SSE2 intrinsics.

#![cfg_attr(not(test), no_std)]
#![deny(unsafe_code)]

#[path = "core/crlf.rs"]
pub mod crlf;
#[path = "core/editor_buf.rs"]
pub mod editor_buf;
#[path = "core/field.rs"]
pub mod field;
#[path = "core/input.rs"]
pub mod input;
#[path = "core/path.rs"]
pub mod path;
#[path = "core/sanitize.rs"]
pub mod sanitize;
#[path = "core/simd.rs"]
pub mod simd;
#[path = "core/width_table.rs"]
pub mod width_table;

/// Copies `src` (clamped to `dst.len()`) into `dst[..n]` and returns `n`.
/// Centralizing this avoids dozens of out-of-line `SliceIndex` + `copy_from_slice` stubs under `-Oz`.
#[inline(never)]
pub fn copy_trunc(dst: &mut [u8], src: &[u8]) -> usize {
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    while i < n {
        dst[i] = src[i];
        i += 1;
    }
    n
}

/// `buf.copy_within(src, dst)`. One shared instance for both crates: the generic
/// `copy_within` is otherwise compiled once for the library and once for the binary.
#[inline(never)]
pub fn copy_within_bytes(buf: &mut [u8], src: core::ops::Range<usize>, dst: usize) {
    buf.copy_within(src, dst);
}

/// Checked in-place byte splice: replaces `buf[start..end]` (`start <= end <= *len <= buf.len()`)
/// with `rep`, moving the tail `end..*len` at most once and updating `*len`.
/// Returns `false` without mutating `buf` or `*len` on invalid bounds or capacity overflow.
#[inline(never)]
pub fn replace_range(
    buf: &mut [u8],
    len: &mut usize,
    start: usize,
    end: usize,
    rep: &[u8],
) -> bool {
    if start > end || end > *len || *len > buf.len() {
        return false;
    }
    let Some(new_len) = (*len - (end - start)).checked_add(rep.len()) else {
        return false;
    };
    if new_len > buf.len() {
        return false;
    }
    let dst_tail = start + rep.len();
    if dst_tail != end && end < *len {
        copy_within_bytes(buf, end..*len, dst_tail);
    }
    if let Some((slot, _)) = buf.get_mut(start..).and_then(|r| r.split_at_mut_checked(rep.len())) {
        slot.copy_from_slice(rep);
    }
    *len = new_len;
    true
}

/// Checked bounded append cursor: caps the destination slice once on creation,
/// tracks write position and sticky overflow state, and publishes the written length
/// only via `finish() -> Option<usize>` (zero stack arguments per `push`).
pub struct BufCursor<'a> {
    buf: &'a mut [u8],
    pos: usize,
    failed: bool,
}

impl<'a> BufCursor<'a> {
    #[inline(never)]
    pub fn new(dst: &'a mut [u8], max_end: usize) -> Self {
        let lim = max_end.min(dst.len());
        Self {
            buf: &mut dst[..lim],
            pos: 0,
            failed: false,
        }
    }

    #[inline(never)]
    pub fn push(&mut self, src: &[u8]) {
        if self.failed {
            return;
        }
        let Some(end) = self.pos.checked_add(src.len()) else {
            self.failed = true;
            return;
        };
        let Some(dst) = self.buf.get_mut(self.pos..end) else {
            self.failed = true;
            return;
        };
        dst.copy_from_slice(src);
        self.pos = end;
    }

    pub(crate) fn pop_path_component(&mut self) {
        self.pos = path::last_slash_plus_one(&self.buf[..self.pos]).saturating_sub(1);
    }

    /// Writes a directory prefix, including the trailing separator.
    #[inline(never)]
    pub fn push_dir_prefix(&mut self, dir: &[u8]) {
        self.push(dir);
        self.push(b"/");
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn last_byte(&self) -> Option<u8> {
        self.pos.checked_sub(1).and_then(|i| self.buf.get(i).copied())
    }

    #[inline]
    pub fn finish(&self) -> Option<usize> {
        (!self.failed).then_some(self.pos)
    }
}

/// Plain byte scan avoiding `core::slice::memchr::memchr_aligned` bloat.
#[inline(never)]
pub fn has_byte(s: &[u8], target: u8) -> bool {
    for &b in s {
        if b == target {
            return true;
        }
    }
    false
}

/// Length of the longest two-sided ASCII case-insensitive common prefix of `a` and `b`.
#[inline(never)]
pub fn common_ascii_ci(a: &[u8], b: &[u8]) -> usize {
    let lim = a.len().min(b.len());
    let mut k = 0usize;
    while k < lim && simd::ascii_lower(a[k]) == simd::ascii_lower(b[k]) {
        k += 1;
    }
    k
}

/// ASCII case-insensitive prefix test (leaves non-ASCII UTF-8 bytes exact).
pub fn starts_with_ascii_ci(haystack: &[u8], prefix: &[u8]) -> bool {
    common_ascii_ci(haystack, prefix) == prefix.len()
}

/// Largest `n <= cut` at which `s[..n]` ends on a UTF-8 char boundary.
#[inline(never)]
pub fn floor_char_boundary(s: &[u8], mut cut: usize) -> usize {
    while cut > 0 && cut < s.len() && (s[cut] & 0xC0) == 0x80 {
        cut -= 1;
    }
    cut
}

/// Strips leading ASCII spaces and tabs.
#[inline(never)]
pub fn trim_ascii_start(mut s: &[u8]) -> &[u8] {
    while !s.is_empty() && (s[0] == b' ' || s[0] == b'\t') {
        s = &s[1..];
    }
    s
}

/// Formats `n` as ASCII decimal into `buf` without pulling in `core::fmt`.
#[inline(never)]
pub fn u64_to_dec(mut n: u64, buf: &mut [u8; 20]) -> &[u8] {
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    &buf[i..]
}

/// Verdict for post-exchange atomic-save staging cleanup:
/// - `Clean`: entry unlinked and verified `nlink == 0`.
/// - `RetainedWarn`: unlink failed AND BOTH the staged object AND the public recovery directory
///   binding (`parent_fd/priv_name -> priv_ino`) are POSITIVELY verified intact.
/// - `Unverified`: ANY ambiguity (unlink succeeded yet `statx` failed or `nlink != 0`, or
///   failed unlink could not positively verify BOTH the retained object AND the named staging dir)
///   -> MUST keep `dirty = true`!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveCleanupVerdict {
    Clean,
    RetainedWarn,
    Unverified,
}

#[inline(never)]
pub fn classify_save_cleanup(
    unlink_ok: bool,
    stat_after_ok: bool,
    nlink_after: u32,
    staged_intact: bool,
    priv_dir_named: bool,
) -> SaveCleanupVerdict {
    if unlink_ok {
        if stat_after_ok && nlink_after == 0 {
            SaveCleanupVerdict::Clean
        } else {
            SaveCleanupVerdict::Unverified
        }
    } else if staged_intact && priv_dir_named {
        SaveCleanupVerdict::RetainedWarn
    } else {
        SaveCleanupVerdict::Unverified
    }
}

/// Sanitizes a conflicting Trash slot name into `out` (e.g. 64 B in `WorkerReply.detail`),
/// neutralizing C0/DEL/C1/ESC/bidi/ZW/tag chars. When the sanitized name exceeds `out.len()`,
/// keeps `"..."` plus the trailing UTF-8-aligned bytes so numbered suffixes (`.2`, `.3`, etc.)
/// remain visible.
#[inline(never)]
pub fn sanitize_detail_bytes(raw: &[u8], out: &mut [u8]) -> usize {
    if raw.is_empty() || out.is_empty() {
        return 0;
    }
    let mut tmp = [0u8; 256];
    let mut cur = BufCursor::new(&mut tmp, 256);
    crate::sanitize::sanitize_line(raw, 255, |chunk| cur.push(chunk));
    let n = cur.pos();
    let s = &tmp.as_slice()[..n];
    if n <= out.len() {
        return copy_trunc(out, s);
    }
    if out.len() < 4 {
        let end = floor_char_boundary(s, out.len());
        return copy_trunc(out, &s[..end]);
    }
    let mut start = n - (out.len() - 3);
    while start < n && (s[start] & 0xC0) == 0x80 {
        start += 1;
    }
    let mut oc = BufCursor::new(out, out.len());
    oc.push(b"...");
    oc.push(&s[start..]);
    oc.pos()
}

/// Formats `"delete unverified (check Trash: <sanitized-slot>"` (caller pairs with `b")"`)
/// into `out`. Returns `0` when `slot` is empty.
#[inline(never)]
pub fn format_trash_unverified_prefix(slot: &[u8], out: &mut [u8]) -> usize {
    const HEAD: &[u8] = b"delete unverified (check Trash: ";
    let Some((head, tail)) = out.split_at_mut_checked(HEAD.len()) else {
        return 0;
    };
    if slot.is_empty() || tail.is_empty() {
        return 0;
    }
    copy_trunc(head, HEAD);
    let n = sanitize_detail_bytes(slot, tail);
    if n == 0 {
        0
    } else {
        HEAD.len() + n
    }
}

/// Outcome of classifying a `DT_UNKNOWN` dirent directly via `statx(dir_fd, name,
/// AT_SYMLINK_NOFOLLOW | AT_NO_AUTOMOUNT, ...)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DtUnknownOutcome {
    Type(u8),
    SkipChild,
    RetryDir,
}

/// Classifies a single `DT_UNKNOWN` directory entry from a direct `statx` on the open
/// listing-directory FD without walking from `root_fd`:
/// - Different mount/device (`mnt_id != root_mnt_id` or `dev != root_dev`): `SkipChild`
///   (policy-excluded mount boundary — never suppresses healthy siblings or truncates the dir).
/// - `ENOENT`: `SkipChild` (child disappeared mid-listing).
/// - Same mount/device (including in-mount leaf symlinks `S_IFLNK -> DT_LNK`): `Type((mode & S_IFMT) >> 12)`.
/// - Any other `statx` error or missing required mask bits: `RetryDir` (rollback + transient truncation).
#[inline(never)]
pub fn classify_dt_unknown_statx(
    stat_res: Result<(u16, u32, u32, u64, bool), i32>,
    root_dev_major: u32,
    root_dev_minor: u32,
    root_mnt_id: u64,
    enoent: i32,
    s_ifmt: u16,
) -> DtUnknownOutcome {
    match stat_res {
        Ok((mode, dev_maj, dev_min, mnt_id, mask_ok)) => {
            if !mask_ok {
                DtUnknownOutcome::RetryDir
            } else if dev_maj != root_dev_major
                || dev_min != root_dev_minor
                || mnt_id != root_mnt_id
            {
                DtUnknownOutcome::SkipChild
            } else {
                DtUnknownOutcome::Type(((mode & s_ifmt) >> 12) as u8)
            }
        }
        Err(e) if e == enoent => DtUnknownOutcome::SkipChild,
        Err(_) => DtUnknownOutcome::RetryDir,
    }
}

/// Per-batch outcome reported by `drive_dir_batches`'s batch callback. `EntriesFull` means
/// the directory can take no further row: the row arena is full, or `dir_names_exhausted`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirBatchStep {
    Continue,
    EntriesFull,
    IoError,
}

/// `true` once a name pool with `remaining` free bytes cannot store any further child of a
/// directory whose stored path is `parent_len` bytes (`0` at the root). The shortest child
/// needs one name byte, plus `parent/` when nested. Check only after a real rejection: a
/// long name or the path limit can fail while a shorter sibling still fits.
#[inline]
pub const fn dir_names_exhausted(remaining: usize, parent_len: usize) -> bool {
    remaining == 0 || (parent_len != 0 && remaining - 1 <= parent_len)
}

/// Final outcome of `drive_dir_batches` (`EntriesFull` as for `DirBatchStep`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirLoadOutcome {
    Done,
    EntriesFull,
    IoError,
}

/// Drives directory-reading batches with a strict pre-read capacity check:
/// once `is_full(state)` holds, returns `DirLoadOutcome::EntriesFull` immediately
/// without issuing another `read_batch` call (preventing post-capacity I/O errors
/// from rolling back already-accepted entries).
#[inline(always)]
pub fn drive_dir_batches<S>(
    state: &mut S,
    buf: &mut [u8],
    mut is_full: impl FnMut(&S) -> bool,
    mut read_batch: impl FnMut(&mut [u8]) -> Result<usize, i32>,
    eintr: i32,
    mut on_batch: impl FnMut(&mut S, &[u8]) -> DirBatchStep,
) -> DirLoadOutcome {
    loop {
        if is_full(state) {
            return DirLoadOutcome::EntriesFull;
        }
        let nread = match read_batch(buf) {
            Ok(0) => return DirLoadOutcome::Done,
            Ok(n) => n,
            Err(e) if e == eintr => continue,
            Err(_) => return DirLoadOutcome::IoError,
        };
        match on_batch(state, &buf[..nread]) {
            DirBatchStep::Continue => {}
            DirBatchStep::EntriesFull => return DirLoadOutcome::EntriesFull,
            DirBatchStep::IoError => return DirLoadOutcome::IoError,
        }
    }
}

/// Strictly parses a non-negative base-10 file descriptor name from `/proc/self/fd`.
/// Rejects empty slices, non-digits, and values exceeding `i32::MAX`.
#[inline(never)]
pub fn parse_fd_name(name: &[u8]) -> Option<usize> {
    if name.is_empty() {
        return None;
    }
    let mut v = 0u64;
    for &b in name {
        if !b.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((b - b'0') as u64)?;
        if v > i32::MAX as u64 {
            return None;
        }
    }
    Some(v as usize)
}

/// Returns true for security-sensitive xattrs that MUST NEVER be reattached
/// to newly edited file content (matching setuid/setgid stripping).
pub fn is_stripped_xattr(name: &[u8]) -> bool {
    name == b"security.capability"
}

/// Returns true for the Linux POSIX access ACL xattr.
pub fn is_posix_acl_xattr(name: &[u8]) -> bool {
    name == b"system.posix_acl_access"
}

/// Yields the next non-empty NUL-terminated slice from a `flistxattr` buffer.
#[inline(never)]
pub fn next_cstr<'a>(list: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    while let Some(rest) = list.get(*pos..) {
        if rest.is_empty() {
            break;
        }
        let Some(len) = rest.iter().position(|&b| b == 0) else {
            *pos = list.len();
            break;
        };
        *pos += len + 1;
        if len > 0 {
            return Some(&rest[..len]);
        }
    }
    None
}

/// Returns true if a NUL-separated `flistxattr` buffer contains exact `target`.
#[inline(never)]
pub fn xattr_list_contains(list: &[u8], target: &[u8]) -> bool {
    let mut pos = 0usize;
    while let Some(name) = next_cstr(list, &mut pos) {
        if name == target {
            return true;
        }
    }
    false
}

/// Appends a lossless length-prefixed `(name, value)` record into a bounded
/// xattr snapshot buffer (`[name_len: u32 LE][val_len: u32 LE][name][val]`).
/// Returns `false` if the record would overflow `buf` or `u32::MAX`.
#[inline(never)]
pub fn xattr_snap_append(buf: &mut [u8], used: &mut usize, name: &[u8], val: &[u8]) -> bool {
    if name.len() > u32::MAX as usize || val.len() > u32::MAX as usize {
        return false;
    }
    let Some(rest) = buf.get_mut(*used..) else {
        return false;
    };
    let Some((hdr, body)) = rest.split_at_mut_checked(8) else {
        return false;
    };
    let Some((nb, rem)) = body.split_at_mut_checked(name.len()) else {
        return false;
    };
    let Some((vb, _)) = rem.split_at_mut_checked(val.len()) else {
        return false;
    };
    let hdr_u64 = (name.len() as u64) | ((val.len() as u64) << 32);
    hdr.copy_from_slice(&hdr_u64.to_le_bytes());
    nb.copy_from_slice(name);
    vb.copy_from_slice(val);
    *used += 8 + name.len() + val.len();
    true
}

/// Yields the next `(name, value)` record from a snapshot buffer packed by `xattr_snap_append`.
#[inline(never)]
pub fn xattr_snap_next<'a>(snap: &'a [u8], pos: &mut usize) -> Option<(&'a [u8], &'a [u8])> {
    let (hdr, body) = snap.get(*pos..)?.split_at_checked(8)?;
    let nlen = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
    let vlen = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    let (name, rem) = body.split_at_checked(nlen)?;
    let (val, _) = rem.split_at_checked(vlen)?;
    *pos += 8 + nlen + vlen;
    Some((name, val))
}

/// Looks up exact `target` xattr name inside a packed snapshot, returning its exact byte value.
#[inline(never)]
pub fn xattr_snap_find<'a>(snap: &'a [u8], target: &[u8]) -> Option<&'a [u8]> {
    let mut pos = 0usize;
    while let Some((name, val)) = xattr_snap_next(snap, &mut pos) {
        if name == target {
            return Some(val);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{
        is_posix_acl_xattr, is_stripped_xattr, u64_to_dec, xattr_list_contains, xattr_snap_append,
        xattr_snap_find, xattr_snap_next,
    };
    use super::width_table::char_display_width;

    #[test]
    fn rotating_raw_buffers_survive_validation_paste_and_retry() {
        let mut ed = super::editor_buf::EditorState::new();
        let (mut text, mut a, mut b) = ([0; 8], *b"A\r\n.....", *b"preview\n");
        ed.load_raw(&a[..3], &mut text).unwrap();
        assert!(ed.insert_char(&mut text, 'x'));
        ed.load_raw_opt(&b, &mut text, false).unwrap();
        assert!(ed.dirty);
        assert_eq!(ed.serialize(&text, &mut b), Some(4));
        assert_eq!(&b[..4], b"xA\r\n");

        let mut pending = 0;
        assert!(ed.queue_paste(text.len(), &mut a, &mut pending, '\n'));
        assert!(ed.flush_paste(&mut text, &a, &mut pending));
        assert_eq!(ed.serialize(&text, &mut a[..5]), None);
        assert_eq!(&b[..4], b"xA\r\n");
        assert_eq!(ed.serialize(&text, &mut a), Some(6));
        assert_eq!(&a[..6], b"x\r\nA\r\n");
    }

    #[test]
    fn u64_to_dec_edge_cases() {
        let mut buf = [0u8; 20];
        assert_eq!(u64_to_dec(0, &mut buf), b"0");
        assert_eq!(u64_to_dec(42, &mut buf), b"42");
        assert_eq!(u64_to_dec(u64::MAX, &mut buf), b"18446744073709551615");
    }

    #[test]
    fn xattr_policy_strips_capabilities_and_detects_acls() {
        assert!(is_stripped_xattr(b"security.capability"));
        assert!(!is_stripped_xattr(b"user.frn0_tag"));
        assert!(!is_stripped_xattr(b"system.posix_acl_access"));
        assert!(is_posix_acl_xattr(b"system.posix_acl_access"));
        assert!(!is_posix_acl_xattr(b"system.posix_acl_default"));

        let list = b"user.a\0security.capability\0system.posix_acl_access\0";
        assert!(xattr_list_contains(list, b"user.a"));
        assert!(xattr_list_contains(list, b"security.capability"));
        assert!(xattr_list_contains(list, b"system.posix_acl_access"));
        assert!(!xattr_list_contains(list, b"user.b"));
        assert!(!xattr_list_contains(list, b"user"));

        // Lossless bounded xattr snapshot detects any single or paired value mutation and rejects overflow
        let mut snap = [0u8; 96];
        let mut used = 0usize;
        assert!(xattr_snap_append(&mut snap, &mut used, b"user.a", b"val1"));
        assert!(xattr_snap_append(&mut snap, &mut used, b"user.b", b"val2"));
        assert!(xattr_snap_append(&mut snap, &mut used, b"a\xffb", b"c"));
        let filled = &snap[..used];
        assert_eq!(xattr_snap_find(filled, b"user.a"), Some(b"val1".as_slice()));
        assert_eq!(xattr_snap_find(filled, b"user.b"), Some(b"val2".as_slice()));
        assert_eq!(xattr_snap_find(filled, b"a\xffb"), Some(b"c".as_slice()));
        assert_eq!(xattr_snap_find(filled, b"a"), None);

        // Paired mutations to two attributes cannot cancel (exact byte-for-byte comparison)
        let mutated_live: [(&[u8], &[u8]); 3] = [
            (b"user.a", b"val2"),
            (b"user.b", b"val1"),
            (b"a\xffb", b"c"),
        ];
        let mut pos = 0usize;
        let mut exact_match = true;
        while let Some((sn, sv)) = xattr_snap_next(filled, &mut pos) {
            let live_val = mutated_live.iter().find(|(n, _)| *n == sn).map(|(_, v)| *v);
            if live_val != Some(sv) {
                exact_match = false;
            }
        }
        assert!(!exact_match);

        // Bounded overflow fails closed without corrupting existing records
        let before_overflow = used;
        assert!(!xattr_snap_append(&mut snap, &mut used, b"user.huge", &[b'x'; 80]));
        assert_eq!(used, before_overflow);
        assert_eq!(xattr_snap_find(&snap[..used], b"user.huge"), None);
    }

    #[test]
    fn width_table_matches_unicode_width() {
        // Exact width-3 code point in UAX #11 / Unicode 18.0.0:
        assert_eq!(char_display_width('\u{17D8}'), 3);
        // Wide emoji / symbols that naive range checks miss:
        for ch in ['✅', '❌', '⭐', '✨', '⚡', '☕'] {
            assert_eq!(char_display_width(ch), 2, "expected width 2 for U+{:04X}", ch as u32);
        }
        // CJK wide chars:
        for ch in ['中', '文', '日', '本', '語', '한'] {
            assert_eq!(char_display_width(ch), 2);
        }
        // Combining marks and zero-width chars:
        for ch in ['\u{0301}', '\u{0308}', '\u{200D}', '\u{FE0F}', '\u{0591}', '\u{0E31}'] {
            assert_eq!(char_display_width(ch), 0, "expected width 0 for U+{:04X}", ch as u32);
        }
        // Standard ASCII & accented Latin:
        for ch in [' ', 'a', 'Z', '~', 'é', '€'] {
            assert_eq!(char_display_width(ch), 1);
        }
    }

    #[test]
    fn has_byte_scans_slices_accurately() {
        assert!(!crate::has_byte(b"", b'/'));
        assert!(crate::has_byte(b"a/b", b'/'));
        assert!(!crate::has_byte(b"plain.txt", b'/'));
        assert!(crate::has_byte(b"abc\0", 0));
        assert!(!crate::has_byte(b"abc", 0));
    }

    #[test]
    fn starts_with_ascii_ci_handles_case_and_utf8() {
        assert!(crate::starts_with_ascii_ci(b"AI_meetups", b"ai_m"));
        assert!(crate::starts_with_ascii_ci(b"AI_meetups", b"ai_meetups"));
        assert!(crate::starts_with_ascii_ci(b"Work", b"w"));
        assert!(crate::starts_with_ascii_ci(b"windows-rescue", b"W"));
        assert!(!crate::starts_with_ascii_ci(b"ai", b"ai_m"));
        assert!(!crate::starts_with_ascii_ci(b"beta", b"alpha"));
        assert!(crate::starts_with_ascii_ci("CAFé_dir".as_bytes(), "café".as_bytes()));
        assert!(!crate::starts_with_ascii_ci("CAFÉ_dir".as_bytes(), "café".as_bytes()));
    }

    #[test]
    fn replace_range_splices_and_preserves_on_overflow() {
        let mut buf = [0u8; 8];
        buf[..5].copy_from_slice(b"hello");
        let mut len = 5;
        // Replace middle with longer
        assert!(crate::replace_range(&mut buf, &mut len, 1, 4, b"XYZ12"));
        assert_eq!(&buf[..len], b"hXYZ12o");
        // Capacity overflow MUST leave buffer & len untouched
        let snap = buf;
        assert!(!crate::replace_range(&mut buf, &mut len, 1, 2, b"ABCDEF"));
        assert_eq!(len, 7);
        assert_eq!(buf, snap);
        // Delete range
        assert!(crate::replace_range(&mut buf, &mut len, 1, 6, b""));
        assert_eq!(&buf[..len], b"ho");
        // Invalid bounds rejected without mutation
        assert!(!crate::replace_range(&mut buf, &mut len, 2, 1, b"x"));
        assert!(!crate::replace_range(&mut buf, &mut len, 0, 5, b"x"));
        assert_eq!(&buf[..len], b"ho");
    }

    #[test]
    fn parse_fd_name_and_proc_self_fd_high_descriptor() {
        assert_eq!(crate::parse_fd_name(b"0"), Some(0));
        assert_eq!(crate::parse_fd_name(b"3"), Some(3));
        assert_eq!(crate::parse_fd_name(b"1024"), Some(1024));
        assert_eq!(crate::parse_fd_name(b"1050"), Some(1050));
        assert_eq!(crate::parse_fd_name(b"2147483647"), Some(i32::MAX as usize));
        assert_eq!(crate::parse_fd_name(b"2147483648"), None);
        assert_eq!(crate::parse_fd_name(b""), None);
        assert_eq!(crate::parse_fd_name(b"-1"), None);
        assert_eq!(crate::parse_fd_name(b"12a"), None);
        assert_eq!(crate::parse_fd_name(b"999999999999999999999"), None);

        // Exercise live /proc/self/fd enumeration (simulating the close_range fallback),
        // including open descriptors >= 1024 when the process RLIMIT_NOFILE permits.
        let mut hold = Vec::new();
        for _ in 0..1040 {
            match std::fs::File::open("/dev/null") {
                Ok(f) => hold.push(f),
                Err(_) => break,
            }
        }
        let mut saw_low = false;
        let mut saw_high = false;
        for entry in std::fs::read_dir("/proc/self/fd").expect("read /proc/self/fd") {
            let entry = entry.expect("dir entry");
            let name = entry.file_name();
            let fd = crate::parse_fd_name(name.as_encoded_bytes())
                .expect("every /proc/self/fd entry must parse as a valid fd");
            if fd <= 2 {
                saw_low = true;
            }
            if fd >= 1024 {
                saw_high = true;
            }
        }
        drop(hold);
        assert!(saw_low);
        if hold_len_supported() {
            assert!(saw_high, "expected /proc/self/fd enumeration to observe fd >= 1024");
        }
    }

    #[test]
    fn classify_save_cleanup_never_downgrades_ambiguous_identity() {
        use crate::{SaveCleanupVerdict, classify_save_cleanup};
        // Clean unlink + verified nlink == 0 -> Clean
        assert_eq!(classify_save_cleanup(true, true, 0, false, false), SaveCleanupVerdict::Clean);
        // Unlink succeeded, but statx failed -> MUST be Unverified (never RetainedWarn!)
        assert_eq!(classify_save_cleanup(true, false, 0, true, true), SaveCleanupVerdict::Unverified);
        // Unlink succeeded, but nlink != 0 (another entry unlinked!) -> MUST be Unverified!
        assert_eq!(classify_save_cleanup(true, true, 1, true, true), SaveCleanupVerdict::Unverified);
        // Unlink failed AND BOTH staged object AND parent_fd/priv_name verified -> RetainedWarn
        assert_eq!(classify_save_cleanup(false, true, 1, true, true), SaveCleanupVerdict::RetainedWarn);
        // Unlink failed, staged object intact, BUT parent_fd/priv_name renamed/replaced -> MUST be Unverified!
        assert_eq!(classify_save_cleanup(false, true, 1, true, false), SaveCleanupVerdict::Unverified);
        // Unlink failed AND retained object NOT positively verified -> MUST be Unverified!
        assert_eq!(classify_save_cleanup(false, false, 0, false, true), SaveCleanupVerdict::Unverified);
    }

    #[test]
    fn trash_slot_sanitization_and_dt_unknown_classification() {
        use crate::{
            DtUnknownOutcome, classify_dt_unknown_statx, format_trash_unverified_prefix,
            sanitize_detail_bytes,
        };
        // Numbered slot formatting + ANSI/bidi sanitization + tail-preserving truncation
        let mut buf = [0u8; 128];
        let n = format_trash_unverified_prefix(b"foo.2", &mut buf);
        assert_eq!(&buf[..n], b"delete unverified (check Trash: foo.2");

        let mut det = [0u8; 64];
        let dn = sanitize_detail_bytes("\x1b[31mfoo\r\n\u{202e}.3".as_bytes(), &mut det);
        assert!(!det[..dn].contains(&0x1b) && !det[..dn].contains(&b'\r') && !det[..dn].contains(&b'\n'));
        assert!(!det[..dn].windows(3).any(|w| w == "\u{202e}".as_bytes()));
        assert!(det[..dn].ends_with(b".3"));

        let mut long = [b'a'; 90];
        long[87..90].copy_from_slice(b".42");
        let ln = sanitize_detail_bytes(&long, &mut det);
        assert_eq!(ln, 64);
        assert!(det[..ln].starts_with(b"..."));
        assert!(det[..ln].ends_with(b".42"));

        // DT_UNKNOWN direct statx classification
        const S_IFMT: u16 = 0o170000;
        const S_IFDIR: u16 = 0o040000;
        const S_IFREG: u16 = 0o100000;
        const S_IFLNK: u16 = 0o120000;
        // Same-mount regular file / dir / leaf symlink -> exact DT_* without ancestor walk
        assert_eq!(
            classify_dt_unknown_statx(Ok((S_IFREG | 0o644, 8, 1, 42, true)), 8, 1, 42, 2, S_IFMT),
            DtUnknownOutcome::Type(8) // DT_REG
        );
        assert_eq!(
            classify_dt_unknown_statx(Ok((S_IFDIR | 0o755, 8, 1, 42, true)), 8, 1, 42, 2, S_IFMT),
            DtUnknownOutcome::Type(4) // DT_DIR
        );
        assert_eq!(
            classify_dt_unknown_statx(Ok((S_IFLNK | 0o777, 8, 1, 42, true)), 8, 1, 42, 2, S_IFMT),
            DtUnknownOutcome::Type(10) // DT_LNK
        );
        // Mount-excluded sibling (different mnt_id or dev) -> SkipChild (never rolls back healthy siblings!)
        assert_eq!(
            classify_dt_unknown_statx(Ok((S_IFDIR | 0o755, 8, 1, 99, true)), 8, 1, 42, 2, S_IFMT),
            DtUnknownOutcome::SkipChild
        );
        assert_eq!(
            classify_dt_unknown_statx(Ok((S_IFDIR | 0o755, 8, 2, 42, true)), 8, 1, 42, 2, S_IFMT),
            DtUnknownOutcome::SkipChild
        );
        // Vanished child (ENOENT = 2) -> SkipChild
        assert_eq!(
            classify_dt_unknown_statx(Err(2), 8, 1, 42, 2, S_IFMT),
            DtUnknownOutcome::SkipChild
        );
        // Transient statx error (EIO = 5) or missing statx mask -> RetryDir (rollback + retryable!)
        assert_eq!(
            classify_dt_unknown_statx(Err(5), 8, 1, 42, 2, S_IFMT),
            DtUnknownOutcome::RetryDir
        );
        assert_eq!(
            classify_dt_unknown_statx(Ok((S_IFREG | 0o644, 8, 1, 42, false)), 8, 1, 42, 2, S_IFMT),
            DtUnknownOutcome::RetryDir
        );
    }

    #[test]
    fn dir_batches_commit_full_capacity_without_extra_read_or_rollback() {
        use crate::{DirBatchStep, DirLoadOutcome, drive_dir_batches};
        const EINTR: i32 = 4;
        const EIO: i32 = 5;

        // 1. Batch 1 fills exact entry capacity (4/4), and a second getdents64 would fail with EIO.
        // MUST stop before the second read, return EntriesFull, and commit all 4 accepted entries!
        let mut entries: Vec<u8> = Vec::new();
        let cap = 4usize;
        let mut read_calls = 0usize;
        let mut scratch = [0u8; 16];
        let outcome = drive_dir_batches(
            &mut entries,
            &mut scratch,
            |e| e.len() >= cap,
            |buf| {
                read_calls += 1;
                if read_calls == 1 {
                    buf[..4].copy_from_slice(b"abcd");
                    Ok(4)
                } else {
                    Err(EIO)
                }
            },
            EINTR,
            |e, batch| {
                for &item in batch {
                    if e.len() >= cap {
                        return DirBatchStep::EntriesFull;
                    }
                    e.push(item);
                }
                // Deliberately return Continue even though batch just filled the last slot,
                // proving the pre-read capacity check prevents a second getdents64 call!
                DirBatchStep::Continue
            },
        );
        assert_eq!(outcome, DirLoadOutcome::EntriesFull);
        assert_eq!(read_calls, 1, "must NOT issue another getdents64 once capacity is full");
        assert_eq!(entries, b"abcd");

        // 2. Already full on entry (with first read rigged to EIO) -> 0 reads, EntriesFull, no rollback.
        let mut full_entries = vec![b'x'; cap];
        let mut calls2 = 0usize;
        let outcome2 = drive_dir_batches(
            &mut full_entries,
            &mut scratch,
            |e| e.len() >= cap,
            |_| {
                calls2 += 1;
                Err(EIO)
            },
            EINTR,
            |_, _| unreachable!("on_batch must not run when already full"),
        );
        assert_eq!(outcome2, DirLoadOutcome::EntriesFull);
        assert_eq!(calls2, 0);
        assert_eq!(full_entries.len(), cap);

        // 3. Mid-batch fill before a poisoned trailing entry -> early EntriesFull, zero rollback.
        let mut entries3: Vec<u8> = Vec::new();
        let mut calls3 = 0usize;
        let outcome3 = drive_dir_batches(
            &mut entries3,
            &mut scratch,
            |e| e.len() >= 2,
            |buf| {
                calls3 += 1;
                buf[..3].copy_from_slice(b"ab!");
                Ok(3)
            },
            EINTR,
            |e, batch| {
                for &item in batch {
                    if item == b'!' {
                        return DirBatchStep::IoError;
                    }
                    e.push(item);
                    if e.len() >= 2 {
                        return DirBatchStep::EntriesFull;
                    }
                }
                DirBatchStep::Continue
            },
        );
        assert_eq!(outcome3, DirLoadOutcome::EntriesFull);
        assert_eq!(calls3, 1);
        assert_eq!(entries3, b"ab");

        // 4. Genuine EIO while capacity is NOT full -> IoError (caller rolls back).
        let mut entries4: Vec<u8> = Vec::new();
        let mut calls4 = 0usize;
        let outcome4 = drive_dir_batches(
            &mut entries4,
            &mut scratch,
            |e| e.len() >= cap,
            |buf| {
                calls4 += 1;
                match calls4 {
                    1 => Err(EINTR),
                    2 => {
                        buf[..2].copy_from_slice(b"ab");
                        Ok(2)
                    }
                    _ => Err(EIO),
                }
            },
            EINTR,
            |e, batch| {
                e.extend_from_slice(batch);
                DirBatchStep::Continue
            },
        );
        assert_eq!(outcome4, DirLoadOutcome::IoError);
        assert_eq!(calls4, 3);

        // 5. EINTR + partial batch + EOF -> Done.
        let mut entries5: Vec<u8> = Vec::new();
        let mut calls5 = 0usize;
        let outcome5 = drive_dir_batches(
            &mut entries5,
            &mut scratch,
            |e| e.len() >= cap,
            |buf| {
                calls5 += 1;
                match calls5 {
                    1 => Err(EINTR),
                    2 => {
                        buf[..2].copy_from_slice(b"yz");
                        Ok(2)
                    }
                    _ => Ok(0),
                }
            },
            EINTR,
            |e, batch| {
                e.extend_from_slice(batch);
                DirBatchStep::Continue
            },
        );
        assert_eq!(outcome5, DirLoadOutcome::Done);
        assert_eq!(entries5, b"yz");
    }

    #[test]
    fn dir_batches_stop_only_when_no_child_can_fit() {
        use crate::path::join_prefixed;
        use crate::{DirBatchStep, DirLoadOutcome, dir_names_exhausted, drive_dir_batches};
        const EINTR: i32 = 4;
        const EIO: i32 = 5;

        // The predicate agrees with the real join for every small parent/remaining pair.
        for plen in 0..9usize {
            let parent = vec![b'p'; plen];
            for rem in 0..16usize {
                let mut out = vec![0u8; rem];
                let fits = join_prefixed((plen != 0).then_some(&parent[..]), b"x", &mut out)
                    .is_some_and(|n| n > 0);
                assert_eq!(dir_names_exhausted(rem, plen), !fits, "rem {rem} parent {plen}");
            }
        }
        assert!(dir_names_exhausted(0, 0) && !dir_names_exhausted(1, 0));
        assert!(dir_names_exhausted(6, 5) && !dir_names_exhausted(7, 5));
        assert!(dir_names_exhausted(1, usize::MAX) && dir_names_exhausted(usize::MAX, usize::MAX - 1));

        struct St {
            pool: Vec<u8>,
            used: usize,
            rows: Vec<Vec<u8>>,
            hard: bool,
        }
        // Mirrors `alloc_push_entry`: the cursor advances only within the pool slice.
        fn push(s: &mut St, parent: &[u8], name: &[u8]) -> bool {
            let Some(dst) = s.pool.get_mut(s.used..) else { return false };
            let Some(n) = join_prefixed((!parent.is_empty()).then_some(parent), name, dst)
                .filter(|&n| n > 0)
            else {
                return false;
            };
            s.rows.push(dst[..n].to_vec());
            s.used += n;
            true
        }
        // Mirrors the tree's batch loop. Reads past the script fail with EIO.
        let load = |pool: usize, parent: &[u8], pin: Option<&[u8]>, script: &[Result<&[u8], i32>]| {
            let mut s = St { pool: vec![0; pool], used: 0, rows: Vec::new(), hard: false };
            if let Some(p) = pin {
                let _ = push(&mut s, b"", p);
            }
            let mut reads = 0usize;
            let mut buf = [0u8; 128];
            let out = drive_dir_batches(
                &mut s,
                &mut buf,
                |s| s.rows.len() >= 8,
                |b| {
                    let r = script.get(reads).copied().unwrap_or(Err(EIO));
                    reads += 1;
                    r.map(|d| {
                        b[..d.len()].copy_from_slice(d);
                        d.len()
                    })
                },
                EINTR,
                |s, batch| {
                    for name in batch.split(|&c| c == b'\n').filter(|n| !n.is_empty()) {
                        if name == b".git" || name == b"." || pin == Some(name) {
                            continue;
                        }
                        if !push(s, parent, name) {
                            s.hard = true;
                            if dir_names_exhausted(s.pool.len() - s.used, parent.len()) {
                                return DirBatchStep::EntriesFull;
                            }
                            continue;
                        }
                        if s.rows.len() >= 8 {
                            return DirBatchStep::EntriesFull;
                        }
                    }
                    DirBatchStep::Continue
                },
            );
            let rows: Vec<&[u8]> = s.rows.iter().map(|r| &r[..]).collect();
            (out, reads, rows.join(&b','), s.used, s.hard)
        };

        // Nested: a long rejection leaves room, a shorter name in the next batch still fits,
        // and the next rejection (5 B left, 7 B needed) stops before the poisoned third read.
        let (out, reads, rows, used, hard) =
            load(20, b"abcde", None, &[Ok(b"ab\nlongername"), Ok(b"x\nyy\nzzz")]);
        assert_eq!((out, reads, used, hard), (DirLoadOutcome::EntriesFull, 2, 15, true));
        assert_eq!(rows, b"abcde/ab,abcde/x");

        // Nested 7 B left: a two-byte name is refused but a one-byte name exactly fills.
        let (out, reads, rows, used, _) =
            load(15, b"abcde", None, &[Ok(b"ab\nyy\nz\nq"), Ok(b"")]);
        assert_eq!((out, reads, used), (DirLoadOutcome::EntriesFull, 1, 15));
        assert_eq!(rows, b"abcde/ab,abcde/z");

        // Root 1 B left: a later one-byte sibling still fits, then EOF ends the listing.
        let (out, reads, rows, used, hard) = load(4, b"", None, &[Ok(b"abc\nzz\nq"), Ok(b"")]);
        assert_eq!((out, reads, used, hard), (DirLoadOutcome::Done, 2, 4, true));
        assert_eq!(rows, b"abc,q");

        // Root 0 B left: the next real child stops the directory without another read.
        let (out, reads, rows, used, _) = load(3, b"", None, &[Ok(b"abc"), Ok(b"d")]);
        assert_eq!((out, reads, used), (DirLoadOutcome::EntriesFull, 2, 3));
        assert_eq!(rows, b"abc");

        // Exact fill, then only ignored records, a pinned duplicate and EINTR before a clean
        // EOF: the listing stays complete and unflagged.
        let (out, reads, rows, used, hard) =
            load(6, b"", Some(b"pin"), &[Ok(b"abc"), Err(EINTR), Ok(b".git\n.\npin"), Ok(b"")]);
        assert_eq!((out, reads, used, hard), (DirLoadOutcome::Done, 4, 6, false));
        assert_eq!(rows, b"pin,abc");

        // The path limit refuses a name while the pool has room: keep reading.
        let deep = vec![b'd'; crate::path::MAX_PATH_BYTES - 5];
        let (out, reads, rows, _, hard) = load(8192, &deep, None, &[Ok(b"toolong\nabc"), Ok(b"")]);
        assert_eq!((out, reads, hard), (DirLoadOutcome::Done, 2, true));
        assert!(rows.ends_with(b"/abc") && !rows.contains(&b','));

        // An I/O failure before exhaustion still reports IoError for the caller's rollback.
        let (out, reads, _, _, _) = load(20, b"abcde", None, &[Ok(b"ab\nlongername"), Err(EIO)]);
        assert_eq!((out, reads), (DirLoadOutcome::IoError, 2));
    }

    fn hold_len_supported() -> bool {
        // True whenever /proc/self/limits reports soft Max open files > 1060.
        std::fs::read_to_string("/proc/self/limits")
            .ok()
            .and_then(|s| {
                s.lines().find(|l| l.starts_with("Max open files")).and_then(|l| {
                    l.split_whitespace().nth(3).and_then(|v| v.parse::<u64>().ok())
                })
            })
            .is_some_and(|soft| soft > 1060)
    }
}
