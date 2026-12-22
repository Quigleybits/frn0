//! Baseline x86_64 SSE2 hot paths implemented via type-checked `core::arch::x86_64`
//! intrinsics (with exact scalar tails and portable non-x86_64 fallback).

#![allow(unsafe_code)]

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[inline(always)]
pub const fn ascii_lower(b: u8) -> u8 {
    if b >= b'A' && b <= b'Z' { b + 32 } else { b }
}

/// Fast-skip safe printable ASCII (`0x20..=0x7E`), returning the index of the
/// first byte `< 0x20` or `>= 0x7F`, or `buf.len()` if all bytes are safe ASCII.
pub fn find_unsafe_byte_sse2(buf: &[u8]) -> usize {
    ascii_prefix(buf, 0x20, 0x7e)
}

/// Bias first..=last to start at -128. Packing four copies lets SSE2 broadcast in one shuffle.
#[inline(always)]
pub(crate) fn ascii_prefix(buf: &[u8], first: u8, last: u8) -> usize {
    let bias = 0x80 - first;
    let word = |b| i32::from_ne_bytes([b; 4]);
    scan_ascii(buf, word(bias), word(last + bias))
}

#[inline(never)]
fn scan_ascii(buf: &[u8], bias: i32, limit: i32) -> usize {
    let len = buf.len();
    let mut idx = 0usize;
    #[cfg(target_arch = "x86_64")]
    while idx + 16 <= len {
        // SAFETY: the complete unaligned load lies inside buf.
        let mask = unsafe {
            let v = _mm_loadu_si128(buf.as_ptr().add(idx).cast());
            let shifted = _mm_add_epi8(v, _mm_set1_epi32(bias));
            _mm_movemask_epi8(_mm_cmpgt_epi8(shifted, _mm_set1_epi32(limit))) as u32
        };
        if mask != 0 {
            return idx + mask.trailing_zeros() as usize;
        }
        idx += 16;
    }
    while idx < len {
        if buf[idx].wrapping_add(bias as u8) as i8 > limit as i8 {
            return idx;
        }
        idx += 1;
    }
    len
}

/// Safety: p must point to 16 readable bytes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn eq16(p: *const u8, b: u8) -> __m128i {
    unsafe { _mm_cmpeq_epi8(_mm_loadu_si128(p.cast()), _mm_set1_epi8(b as i8)) }
}

/// Skip whole ASCII blocks backwards, leaving any block with LF or a high byte
/// in the returned prefix for scalar column counting.
#[inline(always)]
pub(crate) fn skip_ascii_line_suffix(mut buf: &[u8]) -> &[u8] {
    while let Some((prefix, block)) = buf.split_last_chunk::<16>() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the block contains exactly 16 readable bytes.
        let stop = unsafe {
            let v = _mm_loadu_si128(block.as_ptr().cast());
            let lf = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\n' as i8));
            _mm_movemask_epi8(_mm_or_si128(v, lf)) != 0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let stop = block.iter().any(|&b| b == b'\n' || !b.is_ascii());
        if stop {
            break;
        }
        buf = prefix;
    }
    buf
}

/// CRLF and bare LF masks, last predecessor for the scalar tail, and LF count over bytes 1 through i.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn line_ending_masks(raw: &[u8]) -> (i32, i32, usize, usize) {
    let mut i = 0;
    // SAFETY: both loads fit. Each LF lane sees its preceding byte.
    unsafe {
        let zero = _mm_setzero_si128();
        let (mut paired, mut bare, mut counts) = (zero, zero, zero);
        while i + 17 <= raw.len() {
            let p = raw.as_ptr().add(i);
            let bytes = _mm_loadu_si128(p.add(1).cast());
            let lf = _mm_cmpeq_epi8(bytes, _mm_set1_epi8(b'\n' as i8));
            // Subtracting 0xff changes LF from 10 to 11. All other bytes stay the same.
            // Sum absolute differences into 64-bit lanes on every block.
            counts = _mm_add_epi64(counts, _mm_sad_epu8(bytes, _mm_sub_epi8(bytes, lf)));
            let cr = eq16(p, b'\r');
            paired = _mm_or_si128(paired, _mm_and_si128(cr, lf));
            bare = _mm_or_si128(bare, _mm_andnot_si128(cr, lf));
            i += 16;
        }
        let both = _mm_add_epi64(counts, _mm_srli_si128::<8>(counts));
        let nl = _mm_cvtsi128_si64(both) as usize;
        (_mm_movemask_epi8(paired), _mm_movemask_epi8(bare), i, nl)
    }
}

/// SSE2-accelerated case-insensitive ASCII substring search.
/// `needle_lower` MUST already be ASCII-lowercased.
pub fn contains_ascii_ci_sse2(haystack: &[u8], needle_lower: &[u8]) -> bool {
    let nlen = needle_lower.len();
    if nlen == 0 {
        return true;
    }
    let hlen = haystack.len();
    if nlen > hlen {
        return false;
    }

    let first = needle_lower[0];
    let is_alpha = first >= b'a' && first <= b'z';
    let mask = if is_alpha { 0x20 } else { 0 };
    let last_start = hlen - nlen;
    let mut i = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{
            __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128,
            _mm_set1_epi8,
        };
        unsafe {
            let fv = _mm_set1_epi8(first as i8);
            let or_mask = _mm_set1_epi8(mask as i8);
            while i + 16 <= hlen && i <= last_start {
                let v = _mm_loadu_si128(haystack.as_ptr().add(i) as *const __m128i);
                let norm = _mm_or_si128(v, or_mask);
                let eq = _mm_cmpeq_epi8(norm, fv);
                let mut m = _mm_movemask_epi8(eq) as u32;
                while m != 0 {
                    let bit = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let pos = i + bit;
                    if pos > last_start {
                        break;
                    }
                    if nlen == 1 || eq_ascii_ci_tail(haystack, pos, needle_lower) {
                        return true;
                    }
                }
                i += 16;
            }
        }
    }

    while i <= last_start {
        if (haystack[i] | mask) == first
            && (nlen == 1 || eq_ascii_ci_tail(haystack, i, needle_lower))
        {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
fn eq_ascii_ci_tail(haystack: &[u8], pos: usize, needle_lower: &[u8]) -> bool {
    crate::path::eq_ascii_ci(&haystack[pos + 1..pos + needle_lower.len()], &needle_lower[1..])
}

/// Pure baseline SSE2 newline (`0x0A`) counter using `_mm_cmpeq_epi8`,
/// `_mm_sub_epi8`, and `_mm_sad_epu8` horizontal accumulation (zero `popcnt`).
pub fn count_newlines_sse2(buf: &[u8]) -> usize {
    let len = buf.len();
    let mut idx = 0usize;
    let mut total = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            let zero = _mm_setzero_si128();
            while idx + 32 <= len {
                // At most 127 pairs of vectors, so each byte lane sums to at most 254.
                let last = (len - 32).min(idx + 126 * 32);
                let mut acc = zero;
                while idx <= last {
                    // SAFETY: last leaves room for both loads.
                    let p = buf.as_ptr().add(idx);
                    acc = _mm_sub_epi8(acc, eq16(p, b'\n'));
                    acc = _mm_sub_epi8(acc, eq16(p.add(16), b'\n'));
                    idx += 32;
                }
                let sad = _mm_sad_epu8(acc, zero);
                let both = _mm_add_epi64(sad, _mm_srli_si128::<8>(sad));
                total += _mm_cvtsi128_si64(both) as usize;
            }
        }
    }

    while idx < len {
        if buf[idx] == b'\n' {
            total += 1;
        }
        idx += 1;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_unsafe_scalar(buf: &[u8]) -> usize {
        buf.iter().position(|&b| b < 0x20 || b >= 0x7F).unwrap_or(buf.len())
    }

    fn contains_ci_scalar(hay: &[u8], needle_lower: &[u8]) -> bool {
        if needle_lower.is_empty() {
            return true;
        }
        hay.windows(needle_lower.len())
            .any(|w| w.iter().zip(needle_lower).all(|(&a, &b)| ascii_lower(a) == b))
    }

    fn count_nl_scalar(buf: &[u8]) -> usize {
        buf.iter().filter(|&&b| b == b'\n').count()
    }

    #[test]
    fn find_unsafe_matches_scalar_all_lengths_and_offsets() {
        let mut backing = vec![b'A'; 96];
        for offset in 0..16 {
            for len in 0..=65 {
                let slice = &mut backing[offset..offset + len];
                slice.fill(b'~');
                assert_eq!(find_unsafe_byte_sse2(slice), len);
                for pos in 0..len {
                    for &bad in &[0x00u8, 0x09, 0x1B, 0x1F, 0x7F, 0x80, 0xC2, 0xFF] {
                        slice[pos] = bad;
                        assert_eq!(
                            find_unsafe_byte_sse2(slice),
                            find_unsafe_scalar(slice),
                            "offset={offset} len={len} pos={pos} bad={bad:#x}"
                        );
                        slice[pos] = b' ';
                    }
                }
            }
        }
    }

    #[test]
    fn contains_ascii_ci_matches_scalar_all_lengths_and_offsets() {
        let mut backing = vec![b'x'; 96];
        for offset in 0..16 {
            for len in 0..=65 {
                let slice = &mut backing[offset..offset + len];
                for (i, b) in slice.iter_mut().enumerate() {
                    *b = b'a' + (i as u8 % 20);
                }
                if len >= 4 {
                    let mid = len / 2;
                    let end = (mid + 4).min(len);
                    let target = b"SaNd";
                    let n = end - mid;
                    slice[mid..end].copy_from_slice(&target[..n]);
                }
                for needle in [&b""[..], b"s", b"sand", b"SAND".map(ascii_lower).as_slice(), b"zzz", b"x"] {
                    assert_eq!(
                        contains_ascii_ci_sse2(slice, needle),
                        contains_ci_scalar(slice, needle),
                        "offset={offset} len={len} needle={needle:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn count_newlines_matches_scalar_all_lengths_and_batches() {
        let mut backing = vec![b'a'; 96];
        for offset in 0..16 {
            for len in 0..=65 {
                let slice = &mut backing[offset..offset + len];
                for (i, b) in slice.iter_mut().enumerate() {
                    *b = if i % 5 == 0 || i % 17 == 3 { b'\n' } else { b'z' };
                }
                assert_eq!(count_newlines_sse2(slice), count_nl_scalar(slice));
            }
        }
        // Exercise multiple batches of 127 pairs of 16-byte vectors.
        let huge = vec![b'\n'; 9000];
        assert_eq!(count_newlines_sse2(&huge), 9000);
    }
}
