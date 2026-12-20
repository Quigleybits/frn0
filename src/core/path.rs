//! Pure relative-path validation and parent/basename splitting.

pub const MAX_PATH_BYTES: usize = 4095;

/// Validates that `rel` is a safe relative path beneath a pinned root directory.
/// Rejects empty paths, paths > `MAX_PATH_BYTES`, leading/trailing `/`, empty
/// components (`//`), embedded NUL bytes, and `.` / `..` components (except
/// exact `"."` when `allow_dot` is true).
pub fn validate_rel_path(rel: &[u8], allow_dot: bool) -> bool {
    valid_components(rel, allow_dot, MAX_PATH_BYTES)
}

#[inline(never)]
fn valid_components(rel: &[u8], allow_dot: bool, max_component: usize) -> bool {
    if rel.is_empty() || rel.len() > MAX_PATH_BYTES {
        return false;
    }
    if rel == b"." {
        return allow_dot;
    }
    let mut comp_start = 0usize;
    let mut i = 0usize;
    loop {
        let at_end = i == rel.len();
        if at_end || rel[i] == b'/' {
            let comp = &rel[comp_start..i];
            if comp.is_empty() || comp.len() > max_component || comp == b"." || comp == b".." {
                return false;
            }
            if at_end {
                return true;
            }
            comp_start = i + 1;
        } else if rel[i] == 0 {
            return false;
        }
        i += 1;
    }
}

/// Byte offset right after the last `/` in `s`, or `0` if `s` has no `/`.
#[inline(never)]
pub fn last_slash_plus_one(s: &[u8]) -> usize {
    let mut i = s.len();
    while i > 0 {
        i -= 1;
        if s[i] == b'/' {
            return i + 1;
        }
    }
    0
}

/// `p` without trailing `/` bytes; a path of only slashes keeps its first byte.
#[inline(never)]
pub fn trim_trailing_slashes(mut p: &[u8]) -> &[u8] {
    while p.len() > 1 && p[p.len() - 1] == b'/' {
        p = &p[..p.len() - 1];
    }
    p
}

/// Parses a 1-based ASCII base-10 `usize` (`None` when empty, non-digit, `0` or overflowing).
fn parse_pos_usize(digits: &[u8]) -> Option<usize> {
    let mut val = 0usize;
    for &d in digits {
        if !d.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add((d - b'0') as usize)?;
    }
    (val > 0).then_some(val)
}

/// Parses the `LINE` or `LINE:COL` tail of a `+LINE[:COL]` argument (both 1-based).
fn parse_plus_place(rest: &[u8]) -> Option<(usize, usize)> {
    match rest.iter().position(|&b| b == b':') {
        Some(i) => Some((parse_pos_usize(&rest[..i])?, parse_pos_usize(&rest[i + 1..])?)),
        None => Some((parse_pos_usize(rest)?, 1)),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum CliAction<'a> {
    Version,
    Help,
    Run {
        path: Option<&'a [u8]>,
        pos: Option<(usize, usize)>,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub enum CliErr {
    UnknownOption,
    ExtraArg,
}

/// Parses `[+LINE[:COL]] [PATH]` with `--` support. A second `--` directly after the first is
/// skipped (`sudoedit` and `less` add their own). With no path after it, a `+LINE` or that
/// second `--` is itself the path.
pub fn parse_cli_args<'a, I: IntoIterator<Item = &'a [u8]>>(args: I) -> Result<CliAction<'a>, CliErr> {
    let (mut path, mut pos) = (None, None);
    let (mut spare, mut literal, mut extra) = (None, false, false);
    for arg in args {
        if core::mem::take(&mut extra) && arg == b"--" {
            spare = Some(arg);
            continue;
        }
        if !literal {
            match arg {
                b"--" => {
                    literal = true;
                    extra = path.is_none() && pos.is_none();
                    continue;
                }
                b"-V" | b"--version" => return Ok(CliAction::Version),
                b"-h" | b"--help" => return Ok(CliAction::Help),
                _ if arg.starts_with(b"-") && arg != b"-" => return Err(CliErr::UnknownOption),
                _ => {}
            }
        }
        if path.is_some() {
            return Err(CliErr::ExtraArg);
        }
        if pos.is_none()
            && let Some(p) = arg.strip_prefix(b"+").and_then(parse_plus_place)
        {
            pos = Some(p);
            spare = Some(arg);
            continue;
        }
        path = Some(arg);
    }
    if path.is_none() && spare.is_some() {
        path = spare;
        pos = None;
    }
    Ok(CliAction::Run { path, pos })
}

/// Splits a trailing `:N` (1-based base-10 `usize >= 1`) from a non-empty filename prefix.
/// Rejects empty prefixes, prefixes ending in `/`, empty/non-digit suffixes, `0`, and overflow.
#[inline(never)]
pub fn split_colon_pos(raw: &[u8]) -> Option<(&[u8], usize)> {
    let mut i = raw.len();
    while i > 0 {
        i -= 1;
        let b = raw[i];
        if b == b':' {
            let (prefix, tail) = raw.split_at_checked(i)?;
            let (_, digits) = tail.split_first()?;
            if prefix.is_empty() || prefix.last() == Some(&b'/') {
                return None;
            }
            return Some((prefix, parse_pos_usize(digits)?));
        }
        if !b.is_ascii_digit() {
            return None;
        }
    }
    None
}

/// Writes optional `prefix` (+ `/`) followed by `child` into `out` (at most `MAX_PATH_BYTES`).
#[inline(never)]
pub fn join_prefixed(prefix: Option<&[u8]>, child: &[u8], out: &mut [u8]) -> Option<usize> {
    let mut c = crate::BufCursor::new(out, MAX_PATH_BYTES);
    if let Some(p) = prefix {
        c.push_dir_prefix(p);
    }
    c.push(child);
    c.finish()
}

/// Writes `parent` + `/` + `child` into `out` (at most `MAX_PATH_BYTES` bytes) and returns
/// the length. A `parent` of exactly `"."` writes `child` alone; an empty `parent` writes `/child`.
pub fn join_path(parent: &[u8], child: &[u8], out: &mut [u8]) -> Option<usize> {
    join_prefixed((parent != b".").then_some(parent), child, out)
}

/// Absolute path of `rel` under the canonical root `root_abs` (`/` + `rel` for the root directory).
pub fn join_abs(root_abs: &[u8], rel: &[u8], out: &mut [u8]) -> Option<usize> {
    join_path(if root_abs == b"/" { b"" } else { root_abs }, rel, out)
}

/// Validates a non-dot relative file path and splits it into `(parent_rel, basename)`.
/// Root-level filenames return `(b".", basename)`.
pub fn split_parent_basename(rel: &[u8]) -> Option<(&[u8], &[u8])> {
    if !validate_rel_path(rel, false) {
        return None;
    }
    // `validate_rel_path` accepted every component, so the basename is not empty, `.` or `..`.
    let cut = last_slash_plus_one(rel);
    Some(if cut == 0 { (&b"."[..], rel) } else { (&rel[..cut - 1], &rel[cut..]) })
}

/// Validates a single inline-rename target name (trims trailing `/` like `frn`,
/// rejects empty, `> 255` bytes, `.`, `..`, embedded `/`, and NUL).
pub fn validate_single_component(mut raw: &[u8]) -> Option<&[u8]> {
    while let Some((&b'/', s)) = raw.split_last() {
        raw = s;
    }
    if raw.is_empty()
        || raw.len() > 255
        || raw == b"."
        || raw == b".."
        || crate::has_byte(raw, b'/')
        || crate::has_byte(raw, 0)
    {
        return None;
    }
    Some(raw)
}

/// Validates a `Ctrl-N` creation path relative to the target folder.
/// Trims leading ASCII spaces; a trailing `/` requests directory creation.
/// Rejects empty names, leading `/`, double `//`, `.`, `..`, NUL, and any component `> 255` B.
#[inline(never)]
pub fn validate_create_rel(raw: &[u8]) -> Option<(&[u8], bool)> {
    let raw = crate::trim_ascii_start(raw);
    let make_dir = raw.last() == Some(&b'/');
    let rel = if make_dir { &raw[..raw.len() - 1] } else { raw };
    if !valid_components(rel, false, 255) {
        return None;
    }
    Some((rel, make_dir))
}

/// Expands a user-entered path bar string (`raw`): trims leading spaces, strips
/// at most one matched outer quote pair (`"..."` or `'...'`), expands `~` / `~/...`
/// via `home`, and resolves relative paths against `root_abs`. Returns byte length written to `out`.
#[inline(never)]
pub fn expand_user_path(
    raw: &[u8],
    root_abs: &[u8],
    home: Option<&[u8]>,
    out: &mut [u8],
) -> Option<usize> {
    let raw = crate::trim_ascii_start(raw);
    let mut end = raw.len();
    while end > 0 && (raw[end - 1] == b' ' || raw[end - 1] == b'\t') {
        end -= 1;
    }
    let end_trimmed = &raw[..end];
    let mut text = if end_trimmed.len() >= 2
        && ((end_trimmed[0] == b'"' && end_trimmed[end_trimmed.len() - 1] == b'"')
            || (end_trimmed[0] == b'\'' && end_trimmed[end_trimmed.len() - 1] == b'\''))
    {
        &end_trimmed[1..end_trimmed.len() - 1]
    } else {
        raw
    };
    if text.is_empty() || crate::has_byte(text, 0) {
        return None;
    }

    let (base, tail) = if let Some((&b'~', after_tilde)) = text.split_first()
        && (after_tilde.is_empty() || after_tilde[0] == b'/')
        && let Some(h) = home.filter(|h| !h.is_empty() && !crate::has_byte(h, 0))
    {
        let mut sub = after_tilde;
        while let Some((&b'/', s)) = sub.split_first() {
            sub = s;
        }
        (h, sub)
    } else if text[0] == b'/' {
        (text, &b""[..])
    } else {
        while let Some(s) = text.strip_prefix(b"./") {
            text = s;
        }
        (root_abs, if text == b"." { &b""[..] } else { text })
    };

    let mut c = crate::BufCursor::new(out, MAX_PATH_BYTES);
    c.push(base);
    if !tail.is_empty() {
        if c.last_byte() != Some(b'/') {
            c.push(b"/");
        }
        c.push(tail);
    }
    c.finish()
}

/// Formats `bytes` into `frn`-style human-readable size (`0 B`, `512 B`, `1.2 KB`, `3.4 MB`, `2.1 GB`)
/// without pulling in `core::fmt` and without overflowing for any `u64` up to `u64::MAX`.
#[inline(never)]
pub fn human_size(bytes: u64, out: &mut [u8; 24]) -> &[u8] {
    let mut nb = [0u8; 20];
    let mut unit = 0usize;
    let mut shift = 0u32;
    while unit < 3 && (bytes >> shift) >= 1024 {
        shift += 10;
        unit += 1;
    }
    let whole = bytes >> shift;
    let frac = if unit > 0 {
        let mask = (1u64 << shift) - 1;
        (((bytes & mask) * 10) >> shift) as u8
    } else {
        0
    };
    let d = crate::u64_to_dec(whole, &mut nb);
    let mut pos = crate::copy_trunc(out, d).min(19);
    if unit > 0 && whole < 100 && frac != 0 {
        out[pos] = b'.';
        out[pos + 1] = b'0' + frac;
        pos += 2;
    }
    out[pos] = b' ';
    pos += 1;
    if unit > 0 {
        out[pos] = b" KMG"[unit & 3];
        pos += 1;
    }
    out[pos] = b'B';
    &out[..pos + 1]
}

/// Returns `true` if a directory along the Trash ancestor chain is trusted against
/// other-UID substitution:
/// - Refuses ANY non-sticky group- or world-writable directory (`(mode & 0o022) != 0 && !sticky`),
///   even when owned by `euid`, because another group member could rename entries inside `0775`.
/// - Refuses directories owned by a third user (`uid != euid && uid != 0`).
/// Cleanly allows `/`, `/home` (`0755`), `$HOME` (`0700`/`0750`/`0755`), `0111` search-only
/// ancestors, and sticky shared directories (`/tmp` `1777`, `1775`).
#[inline(never)]
pub fn is_trusted_trash_ancestor(uid: u32, euid: u32, mode: u16) -> bool {
    let sticky = (mode & 0o1000) != 0;
    let shared_w_no_sticky = (mode & 0o022) != 0 && !sticky;
    let foreign_owner = uid != euid && uid != 0;
    !(shared_w_no_sticky || foreign_owner)
}

/// Advances past the next nonempty slash-delimited component and returns its start and bytes.
#[inline(never)]
pub fn next_path_comp<'a>(s: &'a [u8], pos: &mut usize) -> Option<(usize, &'a [u8])> {
    let mut i = *pos;
    while i < s.len() && s[i] == b'/' {
        i += 1;
    }
    if i >= s.len() {
        *pos = i;
        return None;
    }
    let start = i;
    while i < s.len() && s[i] != b'/' {
        i += 1;
    }
    *pos = i;
    Some((start, &s[start..i]))
}

/// Normalizes an absolute path by collapsing redundant slashes while rejecting `.`, `..`,
/// NUL bytes, bare `/`, and oversized components/paths.
#[inline(never)]
pub fn normalize_abs_no_dots(raw: &[u8], out: &mut [u8]) -> Option<usize> {
    if raw.len() < 2 || raw[0] != b'/' || crate::has_byte(raw, 0) {
        return None;
    }
    let mut c = crate::BufCursor::new(out, MAX_PATH_BYTES);
    let mut i = 0usize;
    while let Some((_, comp)) = next_path_comp(raw, &mut i) {
        if comp == b"." || comp == b".." || comp.len() > 255 {
            return None;
        }
        c.push(b"/");
        c.push(comp);
    }
    let len = c.finish()?;
    (len > 0).then_some(len)
}

/// Lexically resolves a symlink target (`link_target`, absolute or relative) against an
/// absolute `base_dir`, normalizing `.` and `..` without touching the filesystem.
/// Returns `None` on empty/NUL/invalid input or `MAX_PATH_BYTES` overflow.
#[inline(never)]
pub fn resolve_lexical_target(base_dir: &[u8], link_target: &[u8], out: &mut [u8]) -> Option<usize> {
    if base_dir.is_empty()
        || base_dir[0] != b'/'
        || link_target.is_empty()
        || crate::has_byte(base_dir, 0)
        || crate::has_byte(link_target, 0)
    {
        return None;
    }
    let cap = out.len().min(MAX_PATH_BYTES);
    let mut c = crate::BufCursor::new(out, cap);
    let sources: [&[u8]; 2] = if link_target[0] == b'/' {
        [link_target, b""]
    } else {
        [base_dir, link_target]
    };
    for src in sources {
        let mut i = 0usize;
        while let Some((_, comp)) = next_path_comp(src, &mut i) {
            if comp == b"." {
                continue;
            }
            if comp == b".." {
                c.pop_path_component();
                continue;
            }
            if comp.len() >= cap - c.pos() { return None; }
            c.push(b"/");
            c.push(comp);
        }
    }
    if c.pos() == 0 { c.push(b"/"); }
    c.finish()
}

/// Boundary-aware path containment check: returns true if `candidate` equals
/// `ancestor` or lies strictly inside `ancestor/`.
#[inline(never)]
pub fn is_path_ancestor_or_eq(ancestor: &[u8], candidate: &[u8]) -> bool {
    !ancestor.is_empty()
        && ((ancestor == b"/" && candidate.first() == Some(&b'/'))
            || strip_path_prefix(candidate, ancestor).is_some())
}

/// Returns `true` if `a` and `b` are equal or either path is an ancestor directory of the other.
#[inline(never)]
pub fn paths_overlap(a: &[u8], b: &[u8]) -> bool {
    let a = trim_trailing_slashes(a);
    let b = trim_trailing_slashes(b);
    is_path_ancestor_or_eq(a, b) || is_path_ancestor_or_eq(b, a)
}

/// When `prefix` equals `p` or names an ancestor directory of `p`, returns what follows
/// `prefix` in `p` (empty, or starting with `/`).
#[inline(never)]
pub fn strip_path_prefix<'a>(p: &'a [u8], prefix: &[u8]) -> Option<&'a [u8]> {
    let rest = p.strip_prefix(prefix)?;
    (rest.is_empty() || rest[0] == b'/').then_some(rest)
}

/// Resolves the freedesktop Trash directory from `$XDG_DATA_HOME` or `$HOME/.local/share`.
/// Empty, relative, or NUL-containing values are ignored so Trash can never be placed in
/// an untrusted relative CWD.
#[inline(never)]
pub fn resolve_trash_dir(
    xdg_data_home: Option<&[u8]>,
    home: Option<&[u8]>,
    out: &mut [u8],
) -> Option<usize> {
    fn pick<'a>(opt: Option<&'a [u8]>) -> Option<&'a [u8]> {
        opt.filter(|s| !s.is_empty() && s[0] == b'/' && !crate::has_byte(s, 0))
    }
    let (base, suffix): (&[u8], &[u8]) = if let Some(x) = pick(xdg_data_home) {
        (x, b"/Trash")
    } else if let Some(h) = pick(home) {
        (h, b"/.local/share/Trash")
    } else {
        return None;
    };
    let base = trim_trailing_slashes(base);
    let mut c = crate::BufCursor::new(out, MAX_PATH_BYTES);
    if base != b"/" {
        c.push(base);
    }
    c.push(suffix);
    c.finish()
}

/// Truncates a filename to at most 235 bytes on a valid UTF-8 boundary so
/// `.<n>.trashinfo` (`n <= 10_000`) always fits within Linux's 255-byte `NAME_MAX`.
pub fn trash_base_name(leaf: &[u8]) -> &[u8] {
    let raw_cut = leaf.len().min(235);
    let cut = crate::floor_char_boundary(leaf, raw_cut);
    if cut == 0 { &leaf[..raw_cut] } else { &leaf[..cut] }
}

/// Formats a freedesktop `.trashinfo` payload (`[Trash Info]\nPath=...\nDeletionDate=...\n`)
/// with uppercase percent-encoding and UTC `YYYY-MM-DDTHH:MM:SS` via Howard Hinnant's
/// pure-integer `civil_from_days` algorithm (clamping negative epochs to `1970-01-01T00:00:00`).
#[inline(never)]
pub fn format_trashinfo(abs_path: &[u8], epoch_secs: i64, out: &mut [u8]) -> Option<usize> {
    let mut c = crate::BufCursor::new(out, out.len());
    c.push(b"[Trash Info]\nPath=");
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for &b in abs_path {
        let plain = (b | 32).wrapping_sub(b'a') < 26
            || b.wrapping_sub(b'0') < 10
            || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~');
        let enc = [b'%', HEX[(b >> 4) as usize], HEX[(b & 0x0F) as usize]];
        let one = [b];
        c.push(if plain { &one[..] } else { &enc[..] });
    }

    let secs = if epoch_secs < 0 { 0u64 } else { epoch_secs as u64 };
    let z = (secs / 86_400) + 719_468;
    let rem = (secs % 86_400) as u32;
    let era = z / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (yoe as u64 + era * 400 + u64::from(m <= 2)).min(9999) as u32;

    c.push(b"\nDeletionDate=");
    const SEPS: &[u8; 7] = b"\0--T::\n";
    let mins = rem / 60;
    let vals = [year / 100, year % 100, m, d, mins / 60, mins % 60, rem % 60];
    for (v, &sep) in vals.iter().zip(SEPS.iter()) {
        let buf = [b'0' + ((v / 10) % 10) as u8, b'0' + (v % 10) as u8, sep];
        c.push(&buf[..2 + usize::from(sep != 0)]);
    }
    c.finish()
}

/// Cap OSC 52 clipboard payloads at 75 KiB raw (~100 KiB base64), matching full `frn`.
pub const MAX_OSC52_BYTES: usize = 75 * 1024;

/// Encodes `data` as a terminal OSC 52 clipboard sequence (`\x1b]52;c;<base64>\x07`).
/// Fails closed (`None`) if `data.len() > MAX_OSC52_BYTES` or `out` is too small.
#[inline(never)]
pub fn encode_osc52(data: &[u8], out: &mut [u8]) -> Option<usize> {
    if data.len() > MAX_OSC52_BYTES {
        return None;
    }
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut c = crate::BufCursor::new(out, out.len());
    c.push(b"\x1b]52;c;");
    let mut i = 0usize;
    while i < data.len() {
        let rem = data.len() - i;
        let b0 = data[i] as u32;
        let b1 = if rem > 1 { data[i + 1] as u32 } else { 0 };
        let b2 = if rem > 2 { data[i + 2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        let quad = [
            B64[((n >> 18) & 63) as usize],
            B64[((n >> 12) & 63) as usize],
            if rem > 1 { B64[((n >> 6) & 63) as usize] } else { b'=' },
            if rem > 2 { B64[(n & 63) as usize] } else { b'=' },
        ];
        c.push(&quad);
        i += 3;
    }
    c.push(b"\x07");
    c.finish()
}

/// Returns `true` if `path` contains NUL, C0/DEL controls, isolated raw C1 bytes (`0x80..=0x9F`)
/// inside invalid UTF-8 sequences, or any `is_forbidden_unicode` character (bidi overrides,
/// C1 controls, zero-width formatters, line/para separators, tags).
/// Non-UTF-8 raw bytes in `0xA0..=0xFF` remain valid Unix filename bytes.
#[inline(never)]
pub fn has_unsafe_path_chars(mut path: &[u8]) -> bool {
    while !path.is_empty() {
        let b = path[0];
        if b < 0x80 {
            if b < 0x20 || b == 0x7F {
                return true;
            }
            path = &path[1..];
        } else if let Some((ch, n)) = crate::sanitize::decode_utf8(path) {
            if crate::sanitize::is_forbidden_unicode(ch) {
                return true;
            }
            path = &path[n..];
        } else {
            if b <= 0x9F {
                return true;
            }
            path = &path[1..];
        }
    }
    false
}

/// Returns the display basename of an absolute path (or `/` for filesystem root).
pub fn path_display_name(abs: &[u8]) -> &[u8] {
    let abs = trim_trailing_slashes(abs);
    let cut = last_slash_plus_one(abs);
    if cut < abs.len() { &abs[cut..] } else { abs }
}

/// Returns `true` for dynamic-linker `LD_*` environment entries that must be stripped
/// before spawning `wl-copy` or external openers.
pub fn is_ld_env_entry(entry: &[u8]) -> bool {
    entry.starts_with(b"LD_")
}

/// ASCII case-insensitive equality (`b_lower` must be lowercase ASCII).
#[inline(never)]
pub fn eq_ascii_ci(a: &[u8], b_lower: &[u8]) -> bool {
    a.len() == b_lower.len()
        && a.iter()
            .zip(b_lower.iter())
            .all(|(&x, &y)| crate::simd::ascii_lower(x) == y)
}

/// ASCII case-insensitive suffix check (`suffix_lower` must be lowercase ASCII).
pub fn ends_with_ascii_ci(hay: &[u8], suffix_lower: &[u8]) -> bool {
    hay.len() >= suffix_lower.len()
        && eq_ascii_ci(&hay[hay.len() - suffix_lower.len()..], suffix_lower)
}

/// Returns `true` for `.desktop`, `.directory` and `.kdelnk` names, which must NEVER be
/// launched externally. Matches the basename's last extension ASCII case-insensitively,
/// including literal dotfile names and non-UTF-8 stems, after ignoring final ASCII spaces
/// and periods. The check is name-based only; the caller's path is never trimmed.
#[inline(never)]
pub fn is_desktop_entry(path: &[u8]) -> bool {
    let mut base = path_display_name(path);
    while let [rest @ .., b' ' | b'.'] = base {
        base = rest;
    }
    // Each `.` doubles as the nonzero tag byte of its packed record.
    ext_scan(base, b".desktop\0.directory\0.kdelnk\0", 0).is_some()
}

/// External opener dispatch matching full `frn`'s Omarchy defaults + `xdg-open`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalOpener {
    XdgOpen,
    AudioMpv,
    VideoOmacut,
}

/// Looks up the extension of `base` (the bytes after its last `.` at index > 0) in a packed
/// `<tag><ext>\0` table, ASCII case-insensitive, and returns the tag byte of the match.
/// A leading `.` never starts an extension, so dotfiles such as `.mp3` match nothing.
#[inline(always)]
pub fn ext_tag(base: &[u8], table: &[u8]) -> Option<u8> {
    ext_scan(base, table, 1)
}

/// Shared scanner for `ext_tag` and `is_desktop_entry`: the extension starts after the last
/// `.` at index `first` or later and must be nonempty.
#[inline(never)]
fn ext_scan(base: &[u8], table: &[u8], first: usize) -> Option<u8> {
    let mut dot = base.len();
    for (i, &b) in base.iter().enumerate() {
        if b == b'.' && i >= first {
            dot = i;
        }
    }
    let ext = base.get(dot + 1..).filter(|e| !e.is_empty())?;
    let mut pos = 0usize;
    while let Some(rec) = crate::next_cstr(table, &mut pos) {
        if let Some((&tag, want)) = rec.split_first() {
            if eq_ascii_ci(ext, want) {
                return Some(tag);
            }
        }
    }
    None
}

/// Chooses the external opener for `Enter` on a regular file in Tree mode.
/// Ordinary text files return `None` (open in built-in editor).
#[inline(never)]
pub fn external_opener_for_name(name: &[u8], is_binary: bool) -> Option<ExternalOpener> {
    // Packed `<kind_byte><ext>\0` table (1=AudioMpv, 2=VideoOmacut, 3=XdgOpen; 0 relocations).
    const EXTS: &[u8] = b"\
\x01mp3\0\x01wav\0\x01flac\0\x01ogg\0\x01opus\0\x01m4a\0\x01aac\0\
\x02mp4\0\x02mkv\0\x02webm\0\x02mov\0\x02avi\0\
\x03pdf\0\x03png\0\x03jpg\0\x03jpeg\0\x03gif\0\x03webp\0\x03bmp\0\x03svg\0\x03avif\0\x03heic\0";
    match ext_tag(path_display_name(name), EXTS) {
        Some(1) => Some(ExternalOpener::AudioMpv),
        Some(2) => Some(ExternalOpener::VideoOmacut),
        Some(_) => Some(ExternalOpener::XdgOpen),
        None => is_binary.then_some(ExternalOpener::XdgOpen),
    }
}

/// Flat files-only recursive filter predicate: when `filtering` is true, excludes directories
/// so only matching files appear in the flat filtered list.
pub fn filter_accepts_entry(
    filtering: bool,
    is_dir: bool,
    rel_path: &[u8],
    needle_lower: &[u8],
) -> bool {
    !filtering || (!is_dir && crate::simd::contains_ascii_ci_sse2(rel_path, needle_lower))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_valid_relative_paths() {
        assert!(validate_rel_path(b"alpha.txt", false));
        assert!(validate_rel_path(b"sub/hello.txt", false));
        assert!(validate_rel_path(b"a/b/c/.gitignore", false));
        assert!(validate_rel_path(b".", true));
        assert!(!validate_rel_path(b".", false));
    }

    #[test]
    fn parses_cli_args() {
        fn run(line: &str) -> Result<CliAction<'_>, CliErr> {
            parse_cli_args(line.split_whitespace().map(str::as_bytes))
        }
        for (line, path, pos) in [
            ("", None, None),
            ("--", None, None),
            ("file", Some("file"), None),
            ("-- file", Some("file"), None),
            ("-- -- file", Some("file"), None),
            ("-- -- -dash.txt", Some("-dash.txt"), None),
            ("-- -- +57 file", Some("file"), Some((57, 1))),
            ("-- --", Some("--"), None),
            ("-- -- --", Some("--"), None),
            ("+57 file", Some("file"), Some((57, 1))),
            ("-- +57 file", Some("file"), Some((57, 1))),
            ("+57 -- file", Some("file"), Some((57, 1))),
            ("-- +57:10 file", Some("file"), Some((57, 10))),
            ("+57", Some("+57"), None),
            ("-- +57", Some("+57"), None),
            ("-", Some("-"), None),
            ("-- --version", Some("--version"), None),
        ] {
            let path = path.map(str::as_bytes);
            assert_eq!(run(line), Ok(CliAction::Run { path, pos }), "{line:?}");
        }
        for bad in [
            "-- -- -- file",
            "+57 +10 file",
            "+0 file",
            "+ file",
            "+abc file",
            "+5: file",
            "+:5 file",
            "+5:0 file",
            "+1:2:3 file",
            "+99999999999999999999 file",
            "a.txt b.txt",
        ] {
            assert_eq!(run(bad), Err(CliErr::ExtraArg), "{bad:?}");
        }
        for bad in ["-x", "--version=1", "file -x"] {
            assert_eq!(run(bad), Err(CliErr::UnknownOption), "{bad:?}");
        }
        assert_eq!(run("-V"), Ok(CliAction::Version));
        assert_eq!(run("--help"), Ok(CliAction::Help));
        // An empty argument stays an (invalid) path and never becomes the default `.`.
        let empty = CliAction::Run { path: Some(b""), pos: None };
        assert_eq!(parse_cli_args([&b""[..]]), Ok(empty));
    }

    #[test]
    fn rejects_escaping_and_malformed_paths() {
        for bad in [
            &b""[..],
            b"/",
            b"/etc/passwd",
            b"..",
            b"../secret",
            b"a/../b",
            b"a/..",
            b"./a",
            b"a/./b",
            b"a//b",
            b"a/",
            b"foo\0bar",
        ] {
            assert!(!validate_rel_path(bad, true), "expected reject for {bad:?}");
            assert!(split_parent_basename(bad).is_none());
        }
        let too_long = vec![b'a'; MAX_PATH_BYTES + 1];
        assert!(!validate_rel_path(&too_long, false));
    }

    #[test]
    fn splits_parent_and_basename() {
        assert_eq!(split_parent_basename(b"file.rs"), Some((&b"."[..], &b"file.rs"[..])));
        assert_eq!(split_parent_basename(b"src/sandbox.rs"), Some((&b"src"[..], &b"sandbox.rs"[..])));
        assert_eq!(split_parent_basename(b"a/b/c.txt"), Some((&b"a/b"[..], &b"c.txt"[..])));
        assert_eq!(split_parent_basename(b"."), None);
    }

    #[test]
    fn validates_rename_create_and_path_expansion() {
        assert_eq!(validate_single_component(b"hello.txt"), Some(&b"hello.txt"[..]));
        assert_eq!(validate_single_component(b"folder/"), Some(&b"folder"[..]));
        assert_eq!(validate_single_component(b"a/b"), None);
        assert_eq!(validate_single_component(b".."), None);
        assert_eq!(validate_single_component(b"."), None);

        assert_eq!(validate_create_rel(b"  a/b/note.txt"), Some((&b"a/b/note.txt"[..], false)));
        assert_eq!(validate_create_rel(b"new_dir/"), Some((&b"new_dir"[..], true)));
        assert_eq!(validate_create_rel(b"../escape"), None);
        assert_eq!(validate_create_rel(b"a//b"), None);
        assert_eq!(validate_create_rel(b"/abs"), None);

        let mut out = [0u8; 256];
        let n = expand_user_path(b"  \"~/docs/file.md\"  ", b"/work", Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/home/u/docs/file.md");
        let n = expand_user_path(b"'~/single.md'  ", b"/work", Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/home/u/single.md");
        // Unmatched quotes and trailing spaces on unquoted names stay verbatim
        let n = expand_user_path(b"path.rs\"", b"/work", Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/work/path.rs\"");
        let n = expand_user_path(b"\"path.rs", b"/work", Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/work/\"path.rs");
        let n = expand_user_path(b"\"'mixed'\"", b"/work", Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/work/'mixed'");
        let n = expand_user_path(b"\"\"nested\"\"", b"/work", Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/work/\"nested\"");
        let n = expand_user_path(b"trail ", b"/work", Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/work/trail ");
        assert_eq!(expand_user_path(b"\"\"", b"/work", Some(b"/home/u"), &mut out), None);
        let n = expand_user_path(b"~", b"/work", Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/home/u");
        let n = expand_user_path(b"sub/a.txt", b"/work", Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/work/sub/a.txt");
        let n = expand_user_path(b"/etc", b"/work", Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/etc");

        let mut hbuf = [0u8; 24];
        assert_eq!(human_size(512, &mut hbuf), b"512 B");
        assert_eq!(human_size(1536, &mut hbuf), b"1.5 KB");
        // Overflow-free formatting for large u64 values (1 << 61 and u64::MAX)
        assert_eq!(human_size(1024 * 1024 - 1, &mut hbuf), b"1023 KB");
        assert_eq!(human_size(99 * 1024 + 512, &mut hbuf), b"99.5 KB");
        assert_eq!(human_size(100 * 1024 + 512, &mut hbuf), b"100 KB");
        assert_eq!(human_size(1536u64 << 20, &mut hbuf), b"1.5 GB");
        assert_eq!(human_size(1u64 << 61, &mut hbuf), b"2147483648 GB");
        assert_eq!(human_size(u64::MAX, &mut hbuf), b"17179869183 GB");
    }

    #[test]
    fn trash_helpers_resolve_truncate_encode_and_check_ancestors() {
        let mut out = [0u8; 256];
        // resolve_trash_dir: XDG wins when absolute; invalid/relative falls back to HOME
        let n = resolve_trash_dir(Some(b"/tmp/xdg///"), Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/tmp/xdg/Trash");
        let n = resolve_trash_dir(Some(b"relative"), Some(b"/home/u/"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/home/u/.local/share/Trash");
        let n = resolve_trash_dir(Some(b""), Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/home/u/.local/share/Trash");
        let n = resolve_trash_dir(Some(b"/bad\0xdg"), Some(b"/home/u"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/home/u/.local/share/Trash");
        let n = resolve_trash_dir(Some(b"/"), None, &mut out).unwrap();
        assert_eq!(&out[..n], b"/Trash");
        let n = resolve_trash_dir(None, Some(b"/"), &mut out).unwrap();
        assert_eq!(&out[..n], b"/.local/share/Trash");
        assert_eq!(resolve_trash_dir(Some(b"rel"), Some(b"rel_home"), &mut out), None);
        assert_eq!(resolve_trash_dir(None, None, &mut out), None);

        // trash_base_name: <= 235 bytes on UTF-8 char boundary
        let mut long_utf8 = "a".repeat(234);
        long_utf8.push('é'); // bytes 234..236 -> must back off to 234!
        long_utf8.push_str("tail");
        assert_eq!(trash_base_name(long_utf8.as_bytes()).len(), 234);
        assert!(core::str::from_utf8(trash_base_name(long_utf8.as_bytes())).is_ok());
        assert_eq!(trash_base_name(b"short.txt"), b"short.txt");

        // format_trashinfo: percent-encoding + UTC Hinnant dates + negative epoch clamp
        let mut ibuf = [0u8; 256];
        let n = format_trashinfo(b"/tmp/my file%1/a~b_c-d.txt", 0, &mut ibuf).unwrap();
        assert_eq!(
            &ibuf[..n],
            b"[Trash Info]\nPath=/tmp/my%20file%251/a~b_c-d.txt\nDeletionDate=1970-01-01T00:00:00\n"
        );
        // Leap day: 2000-02-29T12:34:56 UTC = 951827696
        let n = format_trashinfo(b"/x", 951_827_696, &mut ibuf).unwrap();
        assert_eq!(
            &ibuf[..n],
            b"[Trash Info]\nPath=/x\nDeletionDate=2000-02-29T12:34:56\n"
        );
        // 2026-12-06T16:41:02 UTC = 1796575262
        let n = format_trashinfo(b"/caf\xc3\xa9", 1_796_575_262, &mut ibuf).unwrap();
        assert_eq!(
            &ibuf[..n],
            b"[Trash Info]\nPath=/caf%C3%A9\nDeletionDate=2026-12-06T16:41:02\n"
        );
        // Negative epoch clamps cleanly to 1970-01-01T00:00:00
        let n = format_trashinfo(b"/neg", -42, &mut ibuf).unwrap();
        assert_eq!(
            &ibuf[..n],
            b"[Trash Info]\nPath=/neg\nDeletionDate=1970-01-01T00:00:00\n"
        );
        assert_eq!(format_trashinfo(b"/too_small", 0, &mut [0u8; 10]), None);

        // is_path_ancestor_or_eq & paths_overlap: boundary-aware bidirectional prefix checks
        assert!(is_path_ancestor_or_eq(b"/a/b", b"/a/b"));
        assert!(is_path_ancestor_or_eq(b"/a/b", b"/a/b/c"));
        assert!(!is_path_ancestor_or_eq(b"/a/b", b"/a/bc"));
        assert!(!is_path_ancestor_or_eq(b"", b"/a"));
        assert!(is_path_ancestor_or_eq(b"/", b"/Trash"));
        assert!(is_path_ancestor_or_eq(b"dir", b"dir/file.txt"));
        assert!(!is_path_ancestor_or_eq(b"dir", b"dir2/file.txt"));
        assert!(paths_overlap(b"/tmp/Trash", b"/tmp/Trash"));
        assert!(paths_overlap(b"/tmp/Trash", b"/tmp/Trash/info"));
        assert!(paths_overlap(b"/tmp/Trash/info", b"/tmp/Trash"));
        assert!(paths_overlap(b"/tmp/Trash/files/sub/a.txt", b"/tmp/Trash"));
        assert!(paths_overlap(b"/tmp", b"/tmp/Trash"));
        assert!(!paths_overlap(b"/tmp/Trash2", b"/tmp/Trash"));
        assert!(!paths_overlap(b"/tmp/Trash", b"/tmp/Trash2"));
        assert!(!paths_overlap(b"", b"/tmp/Trash"));

        // normalize_abs_no_dots & resolve_lexical_target for relative symlinks
        let n = normalize_abs_no_dots(b"//tmp///xdg//Trash///", &mut out).unwrap();
        assert_eq!(&out[..n], b"/tmp/xdg/Trash");
        assert_eq!(normalize_abs_no_dots(b"/", &mut out), None);
        assert_eq!(normalize_abs_no_dots(b"/tmp/../xdg/Trash", &mut out), None);
        assert_eq!(normalize_abs_no_dots(b"/tmp/./Trash", &mut out), None);

        let n = resolve_lexical_target(b"/work/sub", b"../xdg/Trash", &mut out).unwrap();
        assert_eq!(&out[..n], b"/work/xdg/Trash");
        assert!(paths_overlap(&out[..n], b"/work/xdg/Trash"));
        let n = resolve_lexical_target(b"/work/sub", b"./../xdg//Trash/info/a", &mut out).unwrap();
        assert_eq!(&out[..n], b"/work/xdg/Trash/info/a");
        assert!(paths_overlap(&out[..n], b"/work/xdg/Trash"));
        let n = resolve_lexical_target(b"/work/sub", b"../../../../", &mut out).unwrap();
        assert_eq!(&out[..n], b"/");
        let n = resolve_lexical_target(b"/work/sub", b"/abs/../etc/hosts", &mut out).unwrap();
        assert_eq!(&out[..n], b"/etc/hosts");
        assert_eq!(resolve_lexical_target(b"rel", b"a", &mut out), None);
        assert_eq!(resolve_lexical_target(b"/work", b"", &mut out), None);
        assert_eq!(resolve_lexical_target(b"/work", b"a\0b", &mut out), None);
        assert_eq!(resolve_lexical_target(b"/work", b"abcdef", &mut [0u8; 8]), None);

        // Trusted Trash ancestor ownership/permission policy
        assert!(is_trusted_trash_ancestor(0, 1000, 0o0755));      // `/` or `/home`
        assert!(is_trusted_trash_ancestor(0, 1000, 0o1777));      // sticky `/tmp`
        assert!(is_trusted_trash_ancestor(1000, 1000, 0o0700));   // `$HOME`
        assert!(is_trusted_trash_ancestor(1000, 1000, 0o0750));   // group-readable (not writable)
        assert!(is_trusted_trash_ancestor(1000, 1000, 0o0755));   // world-readable (not writable)
        assert!(is_trusted_trash_ancestor(1000, 1000, 0o0111));   // execute-only ancestor
        assert!(is_trusted_trash_ancestor(1000, 1000, 0o1775));   // sticky user-owned group-writable
        assert!(!is_trusted_trash_ancestor(1000, 1000, 0o0775));  // non-sticky user group-writable -> REFUSED
        assert!(!is_trusted_trash_ancestor(1000, 1000, 0o0777));  // non-sticky world-writable -> REFUSED
        assert!(!is_trusted_trash_ancestor(0, 1000, 0o0777));     // non-sticky root world-writable -> REFUSED
        assert!(!is_trusted_trash_ancestor(0, 1000, 0o0775));     // non-sticky root group-writable -> REFUSED
        assert!(!is_trusted_trash_ancestor(1001, 1000, 0o0755));  // third-user owned -> REFUSED
        assert!(is_trusted_trash_ancestor(0, 1000, 0o1775));      // sticky root group-writable
    }

    #[test]
    fn osc52_base64_and_unsafe_path_checks() {
        let mut out = [0u8; 128];
        let n = encode_osc52(b"", &mut out).unwrap();
        assert_eq!(&out[..n], b"\x1b]52;c;\x07");
        let n = encode_osc52(b"f", &mut out).unwrap();
        assert_eq!(&out[..n], b"\x1b]52;c;Zg==\x07");
        let n = encode_osc52(b"fo", &mut out).unwrap();
        assert_eq!(&out[..n], b"\x1b]52;c;Zm8=\x07");
        let n = encode_osc52(b"foo", &mut out).unwrap();
        assert_eq!(&out[..n], b"\x1b]52;c;Zm9v\x07");
        let n = encode_osc52(b"/tmp/a b.txt", &mut out).unwrap();
        assert_eq!(&out[..n], b"\x1b]52;c;L3RtcC9hIGIudHh0\x07");
        assert_eq!(encode_osc52(b"/tmp/too_small", &mut [0u8; 10]), None);
        let huge = vec![b'x'; MAX_OSC52_BYTES + 1];
        let mut huge_out = vec![0u8; 128 * 1024];
        assert_eq!(encode_osc52(&huge, &mut huge_out), None);

        assert!(!has_unsafe_path_chars(b"/home/u/caf\xc3\xa9/notes.txt"));
        assert!(has_unsafe_path_chars(b"/tmp/bad\x1b[31m.txt"));
        assert!(has_unsafe_path_chars(b"/tmp/bad\n.txt"));
        assert!(has_unsafe_path_chars(b"/tmp/bad\0.txt"));
        assert!(has_unsafe_path_chars("/tmp/bidi\u{202e}.txt".as_bytes()));
        assert!(has_unsafe_path_chars("/tmp/ls\u{2028}.txt".as_bytes()));
        assert!(has_unsafe_path_chars("/tmp/zw\u{200b}.txt".as_bytes()));
        // Isolated raw C1 bytes (0x80..=0x9F) in invalid UTF-8 are rejected; raw 0xA0..=0xFF pass.
        assert!(has_unsafe_path_chars(b"/tmp/c1_\x80.txt"));
        assert!(has_unsafe_path_chars(b"/tmp/c1_\x9b31m.txt"));
        assert!(has_unsafe_path_chars(b"/tmp/c1_\x9f.txt"));
        assert!(!has_unsafe_path_chars(b"/tmp/latin1_\xe9_\xff.txt"));

        assert_eq!(path_display_name(b"/"), b"/");
        assert_eq!(path_display_name(b"/tmp/work/"), b"work");
        assert_eq!(path_display_name(b"/tmp/work/file.txt"), b"file.txt");

        // C1: join_abs returns None when root + "/" + rel exceeds MAX_PATH_BYTES (4095)
        let mut jbuf = [0u8; 4096];
        let n = join_abs(b"/", b"etc/hosts", &mut jbuf).unwrap();
        assert_eq!(&jbuf[..n], b"/etc/hosts");
        let long_root = vec![b'a'; 3950];
        let long_rel = vec![b'b'; 200];
        assert_eq!(join_abs(&long_root, &long_rel, &mut jbuf), None);
    }

    #[test]
    fn desktop_refusal_opener_dispatch_ld_filter_and_files_only_filter() {
        assert!(is_desktop_entry(b"evil.desktop"));
        assert!(is_desktop_entry(b"/tmp/FOO.DESKTOP"));
        assert!(is_desktop_entry(b"/tmp/.desktop"));
        assert!(is_desktop_entry(b"/tmp/sub/.Directory"));
        assert!(is_desktop_entry(b"/tmp/\xffbad.desktop"));
        assert!(!is_desktop_entry(b"/tmp/desktop.txt"));
        assert!(!is_desktop_entry(b"/tmp/my.desktop.bak"));

        assert_eq!(external_opener_for_name(b"song.MP3", false), Some(ExternalOpener::AudioMpv));
        assert_eq!(external_opener_for_name(b"track.flac", false), Some(ExternalOpener::AudioMpv));
        assert_eq!(external_opener_for_name(b"clip.mp4", false), Some(ExternalOpener::VideoOmacut));
        assert_eq!(external_opener_for_name(b"movie.MKV", false), Some(ExternalOpener::VideoOmacut));
        assert_eq!(external_opener_for_name(b"doc.pdf", false), Some(ExternalOpener::XdgOpen));
        assert_eq!(external_opener_for_name(b"photo.WEBP", false), Some(ExternalOpener::XdgOpen));
        assert_eq!(external_opener_for_name(b"blob.bin", true), Some(ExternalOpener::XdgOpen));
        assert_eq!(external_opener_for_name(b"notes.txt", false), None);
        assert_eq!(external_opener_for_name(b".mp3", false), None);

        assert!(is_ld_env_entry(b"LD_PRELOAD=/tmp/evil.so"));
        assert!(is_ld_env_entry(b"LD_LIBRARY_PATH=/tmp"));
        assert!(!is_ld_env_entry(b"PATH=/usr/bin"));
        assert!(!is_ld_env_entry(b"OLD_VAR=1"));

        // Flat files-only filter: accepts dirs only when NOT filtering; excludes dirs when filtering
        assert!(filter_accepts_entry(false, true, b"src", b""));
        assert!(!filter_accepts_entry(true, true, b"src", b"src"));
        assert!(filter_accepts_entry(true, false, b"src/main.rs", b"src"));
        assert!(!filter_accepts_entry(true, false, b"src/main.rs", b"xyz"));
    }

    #[test]
    fn desktop_suffixes_trim_only_final_ascii_dots_and_spaces() {
        for p in [
            &b"a.Desktop"[..],
            b"b.DIRECTORY",
            b"c.KdeLnk",
            b".desktop",
            b"/tmp/.Directory",
            b"/tmp/sub/.KDELNK",
            b"/tmp/\xff\xfe.kdelnk",
            b"\xc3(.DeskTop",
            b"x.desktop.",
            b"x.desktop ",
            b"x.Directory. . ..  ",
            b"x.kdelnk .",
            b".desktop ..",
            b"/tmp/x.desktop/",
            b"/tmp/x.kdelnk. //",
            b"x.txt.desktop",
        ] {
            assert!(is_desktop_entry(p), "{p:?}");
        }
        for p in [
            &b""[..],
            b"/",
            b".",
            b"...",
            b"   ",
            b". . .",
            b"/tmp/. .",
            b"desktop",
            b"/tmp/kdelnk",
            b"x.desktop.txt",
            b"x.directory.bak",
            b"x.desktop.bak ",
            b"a.kdelnk/notes",
            b"x.desktop\t",
            b"x.desktop\t.",
            b"x.desktopx",
            b"x.desk top",
            b"x.de",
        ] {
            assert!(!is_desktop_entry(p), "{p:?}");
        }
        // The trim applies to a borrowed basename only; display and lookup names keep their bytes.
        assert_eq!(path_display_name(b"/tmp/x.desktop. "), b"x.desktop. ");
        assert!(ends_with_ascii_ci(b"X.DESKTOP", b".desktop"));
    }

    #[test]
    fn extension_tags_keep_media_and_hidden_name_rules() {
        use ExternalOpener::{AudioMpv, VideoOmacut, XdgOpen};
        let media = [
            ("mp3", AudioMpv), ("wav", AudioMpv), ("flac", AudioMpv), ("ogg", AudioMpv),
            ("opus", AudioMpv), ("m4a", AudioMpv), ("aac", AudioMpv), ("mp4", VideoOmacut),
            ("mkv", VideoOmacut), ("webm", VideoOmacut), ("mov", VideoOmacut), ("avi", VideoOmacut),
            ("pdf", XdgOpen), ("png", XdgOpen), ("jpg", XdgOpen), ("jpeg", XdgOpen), ("gif", XdgOpen),
            ("webp", XdgOpen), ("bmp", XdgOpen), ("svg", XdgOpen), ("avif", XdgOpen), ("heic", XdgOpen),
        ];
        for (ext, want) in media {
            for name in [format!("a.{ext}"), format!("a.b.{}", ext.to_ascii_uppercase())] {
                assert_eq!(external_opener_for_name(name.as_bytes(), false), Some(want), "{name}");
            }
            // A leading dot names a hidden file, not an extension.
            assert_eq!(external_opener_for_name(format!(".{ext}").as_bytes(), false), None);
        }
        assert_eq!(external_opener_for_name(b".a.MP3", false), Some(AudioMpv));
        assert_eq!(external_opener_for_name(b"/m/.a.mp3", false), Some(AudioMpv));
        assert_eq!(external_opener_for_name(b"x.mp3.", false), None);
        assert_eq!(external_opener_for_name(b"x.mp3.", true), Some(XdgOpen));
        assert_eq!(external_opener_for_name(b"x.mp3 ", false), None);
        assert_eq!(external_opener_for_name(b"a.mp3.txt", false), None);
        assert_eq!(external_opener_for_name(b"mp3", false), None);
        assert_eq!(external_opener_for_name(b"x.", false), None);
        assert_eq!(external_opener_for_name(b"", false), None);
        assert_eq!(external_opener_for_name(b"x.desktop", false), None);
        let colors = b"\x24md\0\x23toml\0";
        assert_eq!(ext_tag(b"README.MD", colors), Some(0x24));
        assert_eq!(ext_tag(b"a.b.toml", colors), Some(0x23));
        assert_eq!(ext_tag(b".md", colors), None);
        assert_eq!(ext_tag(b".", colors), None);
        assert_eq!(ext_tag(b"", colors), None);
        assert_eq!(ext_tag(b"x.mdx", colors), None);
    }

    #[test]
    fn split_colon_pos_strict_parsing() {
        assert_eq!(split_colon_pos(b"notes.txt:40"), Some((&b"notes.txt"[..], 40)));
        assert_eq!(split_colon_pos(b"notes:40:12"), Some((&b"notes:40"[..], 12)));
        assert_eq!(split_colon_pos(b"dir/:40:12"), Some((&b"dir/:40"[..], 12)));
        assert_eq!(split_colon_pos(b":40"), None);
        assert_eq!(split_colon_pos(b"dir/:40"), None);
        assert_eq!(split_colon_pos(b"notes:0"), None);
        assert_eq!(split_colon_pos(b"notes:+4"), None);
        assert_eq!(split_colon_pos(b"notes:-1"), None);
        assert_eq!(split_colon_pos(b"dir:10/file"), None);
        assert_eq!(split_colon_pos(b"notes:999999999999999999999999999"), None);
        assert_eq!(split_colon_pos(b"notes:"), None);
        assert_eq!(split_colon_pos(b"notes"), None);
        assert_eq!(split_colon_pos(b""), None);
    }
}
