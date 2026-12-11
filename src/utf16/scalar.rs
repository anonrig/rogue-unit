//! Portable (non-SIMD) UTF-16 code: the fallback backend, and the per-code-unit
//! helpers the SIMD backends use for the edges of the input.

use super::simd::REPLACEMENT;

#[inline(always)]
const fn is_surrogate(unit: u16) -> bool {
    unit & 0xF800 == 0xD800
}

#[inline(always)]
const fn is_high(unit: u16) -> bool {
    unit & 0xFC00 == 0xD800
}

#[inline(always)]
const fn is_low(unit: u16) -> bool {
    unit & 0xFC00 == 0xDC00
}

/// `true` if `s[j]` is a lone surrogate. Looks only at `s[j - 1]`, `s[j]` and `s[j + 1]`.
#[cfg_attr(
    not(any(
        all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"),
        all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")),
        feature = "portable-simd"
    )),
    allow(dead_code, reason = "only used by SIMD backends")
)]
#[inline(always)]
pub(crate) fn is_lone_at(s: &[u16], j: usize) -> bool {
    let unit = s[j];
    if !is_surrogate(unit) {
        return false;
    }
    if is_high(unit) {
        !s.get(j + 1).is_some_and(|&next| is_low(next))
    } else {
        !(j > 0 && is_high(s[j - 1]))
    }
}

/// Write `src[j]` to `dst[j]`, replaced by U+FFFD if it is a lone surrogate.
///
/// # Safety
/// `src` must be valid for reading, and `dst` for writing, `len` `u16`s; `j < len`.
/// `dst` may equal `src`.
#[inline(always)]
pub(crate) unsafe fn fix_lane(src: *const u16, dst: *mut u16, len: usize, j: usize) {
    // SAFETY: the caller guarantees `j < len` and that both pointers are valid for `len`
    // code units; `j - 1` and `j + 1` are only read when they are in `0..len`.
    unsafe {
        let unit = *src.add(j);
        let lone = is_surrogate(unit)
            && if is_high(unit) {
                !(j + 1 < len && is_low(*src.add(j + 1)))
            } else {
                !(j > 0 && is_high(*src.add(j - 1)))
            };
        *dst.add(j) = if lone { REPLACEMENT } else { unit };
    }
}

/// `true` if any of the four `u16`s packed in `word` is a surrogate (SWAR).
#[inline(always)]
const fn word_has_surrogate(word: u64) -> bool {
    const LANE_LSB: u64 = 0x0001_0001_0001_0001;
    const LANE_MSB: u64 = 0x8000_8000_8000_8000;
    // A lane is zero iff it was a surrogate: (unit & 0xF800) ^ 0xD800 == 0.
    let x = (word & 0xF800_F800_F800_F800) ^ 0xD800_D800_D800_D800;
    // Classic "has a zero lane" test. It can misreport a lane only above a lane that
    // really is zero (through the borrow), so the answer for the whole word is exact.
    (x.wrapping_sub(LANE_LSB) & !x & LANE_MSB) != 0
}

/// Index of the first lone surrogate, scanning left to right.
pub(crate) fn find_lone(s: &[u16]) -> Option<usize> {
    let len = s.len();
    let mut i = 0;
    while i < len {
        // Skip four code units at a time while none is a surrogate.
        while i + 4 <= len {
            let word = u64::from(s[i])
                | (u64::from(s[i + 1]) << 16)
                | (u64::from(s[i + 2]) << 32)
                | (u64::from(s[i + 3]) << 48);
            if word_has_surrogate(word) {
                break;
            }
            i += 4;
        }
        if i >= len {
            break;
        }
        let unit = s[i];
        if !is_surrogate(unit) {
            i += 1;
        } else if is_high(unit) && i + 1 < len && is_low(s[i + 1]) {
            i += 2;
        } else {
            // A low surrogate here was not consumed by a preceding high one, so it is lone.
            return Some(i);
        }
    }
    None
}

/// Replace lone surrogates in `src[start..len]`, writing the result to `dst[start..len]`.
///
/// # Safety
/// Same as [`super::simd::fix`] without the CPU requirement.
pub(crate) unsafe fn fix(src: *const u16, dst: *mut u16, len: usize, start: usize) {
    for j in start..len {
        // SAFETY: forwarded from the caller; `j < len`.
        unsafe { fix_lane(src, dst, len, j) };
    }
}
