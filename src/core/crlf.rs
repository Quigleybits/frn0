//! Exact CRLF vs LF line-ending detection, normalization, and serialization.
//!
//! Preserves exact line-ending style (`\r\n` vs `\n`) and exact presence or
//! absence of a trailing newline across open -> edit -> save round-trips.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineEnding {
    Lf,
    Crlf,
    Mixed,
}

/// Detects whether `raw` uses pure CRLF (`\r\n`), pure LF (`\n`), or mixed
/// CRLF + LF endings (`LineEnding::Mixed`).
pub fn detect_line_ending(raw: &[u8]) -> LineEnding {
    detect_line_ending_and_count(raw).0
}

pub(crate) fn detect_line_ending_and_count(raw: &[u8]) -> (LineEnding, usize) {
    #[cfg(target_arch = "x86_64")]
    let (mut crlf, mut bare_lf, mut i, mut nl) = crate::simd::line_ending_masks(raw);
    #[cfg(not(target_arch = "x86_64"))]
    let (mut crlf, mut bare_lf, mut i, mut nl) = (0, 0, 0, 0);
    // The vector and scalar windows both start with a predecessor byte.
    if raw.first() == Some(&b'\n') {
        bare_lf = 1;
        nl += 1;
    }
    while i + 1 < raw.len() {
        if raw[i + 1] == b'\n' {
            nl += 1;
            if raw[i] == b'\r' {
                crlf = 1;
            } else {
                bare_lf = 1;
            }
        }
        i += 1;
    }
    let ending = if crlf == 0 {
        LineEnding::Lf
    } else if bare_lf == 0 {
        LineEnding::Crlf
    } else {
        LineEnding::Mixed
    };
    (ending, nl)
}

/// Normalizes `raw` using an already-detected `ending` into internal LF-delimited bytes
/// inside `out`, returning the written length or `None` if `ending == Mixed` or `out` overflows.
pub fn normalize_with_ending(raw: &[u8], ending: LineEnding, out: &mut [u8]) -> Option<usize> {
    convert(raw, ending, out, false)
}

/// Normalizes `raw` into internal LF-delimited bytes inside `out`.
/// Returns `(written_len, detected_ending)`.
///
/// For CRLF files, `\r\n` pairs are collapsed to `\n` so internal editing and
/// display never render `\r` as `?`. For LF files, bytes are copied verbatim.
/// Trailing newline presence/absence is preserved identically.
pub fn normalize_to_lf(raw: &[u8], out: &mut [u8]) -> Option<(usize, LineEnding)> {
    let ending = detect_line_ending(raw);
    normalize_with_ending(raw, ending, out).map(|len| (len, ending))
}

/// Serializes internal LF-delimited `lf_buf` back to disk bytes according to
/// `ending` into `out`, returning the serialized byte length or `None` if `out`
/// is too small or `ending` is `LineEnding::Mixed`.
pub fn serialize_with_ending(lf_buf: &[u8], ending: LineEnding, out: &mut [u8]) -> Option<usize> {
    convert(lf_buf, ending, out, true)
}

#[inline(never)]
fn convert(raw: &[u8], ending: LineEnding, out: &mut [u8], expand: bool) -> Option<usize> {
    match ending {
        LineEnding::Mixed => return None,
        LineEnding::Lf => {
            out.get_mut(..raw.len())?.copy_from_slice(raw);
            return Some(raw.len());
        }
        LineEnding::Crlf => {}
    }
    let mut w = 0usize;
    for &b in raw {
        if b == b'\n' {
            core::hint::cold_path();
            if expand {
                if out.len() - w < 2 {
                    return None;
                }
                out[w] = b'\r';
                w += 1;
            } else if w != 0 && out[w - 1] == b'\r' {
                w -= 1;
            }
        }
        *out.get_mut(w)? = b;
        w += 1;
    }
    Some(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_leading_lf_and_dense_batches() {
        let raw = [b'\n'; 16_384];
        assert_eq!(
            detect_line_ending_and_count(&raw),
            (LineEnding::Lf, raw.len())
        );
        assert_eq!(
            detect_line_ending_and_count(b"\n\r\n"),
            (LineEnding::Mixed, 2)
        );
    }

    #[test]
    fn crlf_load_checks_normalized_capacity_before_writing() {
        let mut ed = crate::editor_buf::EditorState::new();
        let mut buf = *b"keep";
        let raw = b"\r\r\nx\r\n";
        assert!(ed.load_raw(raw, &mut buf[..3]).is_err());
        assert_eq!(&buf, b"keep");
        ed.load_raw(raw, &mut buf).unwrap();
        assert_eq!(&buf, b"\r\nx\n");
        assert_eq!((ed.len, ed.lines), (4, 3));
    }

    #[test]
    fn round_trips_crlf_and_lf_with_and_without_trailing_newline() {
        let cases: &[(&[u8], LineEnding, &[u8])] = &[
            (b"one\r\ntwo\r\n", LineEnding::Crlf, b"one\ntwo\n"),
            (b"one\r\ntwo", LineEnding::Crlf, b"one\ntwo"),
            (b"one\ntwo\n", LineEnding::Lf, b"one\ntwo\n"),
            (b"one\ntwo", LineEnding::Lf, b"one\ntwo"),
            (b"", LineEnding::Lf, b""),
            (b"single", LineEnding::Lf, b"single"),
        ];

        for &(raw, exp_end, exp_lf) in cases {
            let mut norm = [0u8; 64];
            let (nlen, end) = normalize_to_lf(raw, &mut norm).unwrap();
            assert_eq!(end, exp_end);
            assert_eq!(&norm[..nlen], exp_lf);

            let mut ser = [0u8; 64];
            let slen = serialize_with_ending(&norm[..nlen], end, &mut ser).unwrap();
            assert_eq!(&ser[..slen], raw);
        }
    }

    #[test]
    fn crlf_new_edits_emit_crlf() {
        let raw = b"a\r\nb\r\n";
        let mut norm = [0u8; 64];
        let (nlen, end) = normalize_to_lf(raw, &mut norm).unwrap();
        assert_eq!(end, LineEnding::Crlf);
        assert_eq!(&norm[..nlen], b"a\nb\n");

        // User inserts a new line using '\n' internally
        let edited = b"a\nc\nb\n";
        let mut ser = [0u8; 64];
        let slen = serialize_with_ending(edited, end, &mut ser).unwrap();
        assert_eq!(&ser[..slen], b"a\r\nc\r\nb\r\n");
    }

    #[test]
    fn detects_mixed_crlf_lf_and_refuses_lossy_conversion() {
        for i in 0..=64 {
            let mut raw = [b'x'; 82];
            raw[i..i + 2].copy_from_slice(b"\r\n");
            assert_eq!(detect_line_ending(&raw[..i + 1]), LineEnding::Lf);
            assert_eq!(detect_line_ending(&raw[..i + 2]), LineEnding::Crlf);
            assert_eq!(detect_line_ending(&raw), LineEnding::Crlf);
            raw[i + 17] = b'\n';
            assert_eq!(detect_line_ending(&raw), LineEnding::Mixed);
        }
        assert_eq!(detect_line_ending(b"a\r\nb\n"), LineEnding::Mixed);
        assert_eq!(detect_line_ending(b"a\r\nb\r\nc\n"), LineEnding::Mixed);
        assert_eq!(detect_line_ending(b"a\nb\r\n"), LineEnding::Mixed);
        let mut out = [0u8; 64];
        assert!(normalize_to_lf(b"a\r\nb\n", &mut out).is_none());
        assert!(serialize_with_ending(b"a\nb\n", LineEnding::Mixed, &mut out).is_none());
    }
}
