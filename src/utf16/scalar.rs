//! Portable (non-SIMD) UTF-16 code: the fallback backend, and the per-code-unit
//! helpers the SIMD backends use for the edges of the input.

use super::simd::REPLACEMENT;

#[inline(always)]
pub(crate) const fn is_surrogate(unit: u16) -> bool {
    unit & 0xF800 == 0xD800
}

#[inline(always)]
pub(crate) const fn is_high(unit: u16) -> bool {
    unit & 0xFC00 == 0xD800
}

#[inline(always)]
pub(crate) const fn is_low(unit: u16) -> bool {
    unit & 0xFC00 == 0xDC00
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
    let ptr = s.as_ptr();
    let mut i = 0;
    while i < len {
        // Skip four code units at a time while none is a surrogate.
        // Reading a native-endian `u64` preserves every 16-bit lane in native byte order
        // on both little-endian and big-endian targets, and `word_has_surrogate` treats
        // all four lanes symmetrically.
        while i + 4 <= len {
            // SAFETY: `i + 4 <= len`, so `ptr.add(i)` is valid for reading 4 `u16`s (8 bytes).
            let word = unsafe { ptr.add(i).cast::<u64>().read_unaligned() };
            if word_has_surrogate(word) {
                break;
            }
            i += 4;
        }
        // Scan the 4-unit window that triggered the SWAR break before re-testing SWAR.
        let stop = (i + 4).min(len);
        while i < stop {
            // SAFETY: `i < stop <= len`.
            let unit = unsafe { *ptr.add(i) };
            if !is_surrogate(unit) {
                i += 1;
            // SAFETY: `i + 1 < len` is checked before dereferencing `ptr.add(i + 1)`.
            } else if is_high(unit) && i + 1 < len && is_low(unsafe { *ptr.add(i + 1) }) {
                i += 2;
            } else {
                // A low surrogate here was not consumed by a preceding high one, so it is lone.
                return Some(i);
            }
        }
    }
    None
}

/// Replace lone surrogates in `src[start..len]`, writing the result to `dst[start..len]`.
///
/// # Safety
/// Same as [`super::simd::fix`] without the CPU requirement.
pub(crate) unsafe fn fix(src: *const u16, dst: *mut u16, len: usize, start: usize) {
    let in_place = core::ptr::eq(src, dst);
    let mut j = start;
    // If `start > 0` landed on the low half of a valid pair, consume it once; after this,
    // every valid pair is consumed two units at a time so `j` never lands on a paired low.
    if j < len && j > 0 {
        // SAFETY: `0 < j < len`, so `j - 1` and `j` are both in bounds.
        unsafe {
            let unit = *src.add(j);
            if is_low(unit) && is_high(*src.add(j - 1)) {
                if !in_place {
                    *dst.add(j) = unit;
                }
                j += 1;
            }
        }
    }
    while j < len {
        while j + 4 <= len {
            // SAFETY: `j + 4 <= len` and `src`/`dst` are valid for `len` code units.
            let word = unsafe { src.add(j).cast::<u64>().read_unaligned() };
            if word_has_surrogate(word) {
                break;
            }
            if !in_place {
                // SAFETY: `j + 4 <= len` and `dst` is valid for writing `len` code units.
                unsafe { dst.add(j).cast::<u64>().write_unaligned(word) };
            }
            j += 4;
        }
        let stop = (j + 4).min(len);
        while j < stop {
            // SAFETY: `j < stop <= len` and `src`/`dst` are valid for `len` code units.
            unsafe {
                let unit = *src.add(j);
                if !is_surrogate(unit) {
                    if !in_place {
                        *dst.add(j) = unit;
                    }
                    j += 1;
                } else if is_high(unit) && j + 1 < len && is_low(*src.add(j + 1)) {
                    if !in_place {
                        *dst.add(j) = unit;
                        *dst.add(j + 1) = *src.add(j + 1);
                    }
                    j += 2;
                } else {
                    *dst.add(j) = REPLACEMENT;
                    j += 1;
                }
            }
        }
    }
}
