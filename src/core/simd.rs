//! Baseline x86_64 SSE2 hot paths implemented via type-checked `core::arch::x86_64`
//! intrinsics (with exact scalar tails and portable non-x86_64 fallback).

#![allow(unsafe_code)]

#[inline(always)]
pub const fn ascii_lower(b: u8) -> u8 {
    if b >= b'A' && b <= b'Z' { b + 32 } else { b }
}

/// Fast-skip safe printable ASCII (`0x20..=0x7E`), returning the index of the
/// first byte `< 0x20` or `>= 0x7F`, or `buf.len()` if all bytes are safe ASCII.
#[inline(never)]
pub fn find_unsafe_byte_sse2(buf: &[u8]) -> usize {
    let len = buf.len();
    let mut idx = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{
            __m128i, _mm_add_epi8, _mm_cmpgt_epi8, _mm_loadu_si128, _mm_movemask_epi8,
            _mm_set1_epi8,
        };
        // Adding 0x60 maps [0x20..=0x7E] -> [0x80..=0xDE] (-128..=-34 signed).
        // Every unsafe byte (< 0x20 or >= 0x7F) maps to [-33..=+127], strictly > -34 (0xDE).
        unsafe {
            let bias = _mm_set1_epi8(0x60u8 as i8);
            let limit = _mm_set1_epi8(0xDEu8 as i8);
            while idx + 16 <= len {
                let v = _mm_loadu_si128(buf.as_ptr().add(idx) as *const __m128i);
                let shifted = _mm_add_epi8(v, bias);
                let cmp = _mm_cmpgt_epi8(shifted, limit);
                let mask = _mm_movemask_epi8(cmp) as u32;
                if mask != 0 {
                    return idx + mask.trailing_zeros() as usize;
                }
                idx += 16;
            }
        }
    }

    while idx < len {
        let b = buf[idx];
        if b < 0x20 || b >= 0x7F {
            return idx;
        }
        idx += 1;
    }
    len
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
            let or_mask = _mm_set1_epi8(if is_alpha { 0x20 } else { 0x00 });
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
                    if eq_ascii_ci_tail(haystack, pos, needle_lower) {
                        return true;
                    }
                }
                i += 16;
            }
        }
    }

    while i <= last_start {
        if ascii_lower(haystack[i]) == first && eq_ascii_ci_tail(haystack, i, needle_lower) {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
fn eq_ascii_ci_tail(haystack: &[u8], pos: usize, needle_lower: &[u8]) -> bool {
    let mut k = 1usize;
    while k < needle_lower.len() {
        if ascii_lower(haystack[pos + k]) != needle_lower[k] {
            return false;
        }
        k += 1;
    }
    true
}

/// Pure baseline SSE2 newline (`0x0A`) counter using `_mm_cmpeq_epi8`,
/// `_mm_sub_epi8`, and `_mm_sad_epu8` horizontal accumulation (zero `popcnt`).
pub fn count_newlines_sse2(buf: &[u8]) -> usize {
    let len = buf.len();
    let mut idx = 0usize;
    let mut total = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{
            __m128i, _mm_cmpeq_epi8, _mm_cvtsi128_si64, _mm_loadu_si128, _mm_sad_epu8,
            _mm_set1_epi8, _mm_setzero_si128, _mm_srli_si128, _mm_sub_epi8,
        };
        unsafe {
            let nl = _mm_set1_epi8(b'\n' as i8);
            let zero = _mm_setzero_si128();
            while idx + 16 <= len {
                let remaining_chunks = (len - idx) >> 4;
                let batch = if remaining_chunks > 255 { 255 } else { remaining_chunks };
                let mut acc = zero;
                let mut c = 0usize;
                while c < batch {
                    let v = _mm_loadu_si128(buf.as_ptr().add(idx) as *const __m128i);
                    let eq = _mm_cmpeq_epi8(v, nl);
                    // Subtracting 0xFF (-1) adds +1 per matching byte lane (max 255).
                    acc = _mm_sub_epi8(acc, eq);
                    idx += 16;
                    c += 1;
                }
                let sad = _mm_sad_epu8(acc, zero);
                let lo = _mm_cvtsi128_si64(sad) as u64;
                let hi = _mm_cvtsi128_si64(_mm_srli_si128::<8>(sad)) as u64;
                total += (lo + hi) as usize;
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
        // Exercise multi-batch accumulation (> 255 * 16 = 4080 bytes) with all '\n'
        let huge = vec![b'\n'; 9000];
        assert_eq!(count_newlines_sse2(&huge), 9000);
    }
}
