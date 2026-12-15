//! x86 / x86-64 baseline SSE2 backend.
//!
//! SSE2 is part of the `x86_64` baseline, so this backend is always available on x86-64
//! even in `no_std` builds without `-C target-cpu=…` (and on 32-bit `x86` when SSE2 is
//! enabled). Used only when AVX-512, AVX2, and SSE4.1 are unavailable.
//!
//! UTF-16 validation and replacement run at full 128-bit SIMD speed (8 code units per
//! vector) using pure SSE2 instructions (`_mm_sub_epi16`, `_mm_subs_epu16`,
//! `_mm_cmpeq_epi16`, `_mm_slli_si128`/`_mm_srli_si128`, `_mm_packs_epi16`,
//! `_mm_movemask_epi8`). UTF-8 accelerates pure-ASCII stretches at 128 bytes per reduction
//! (`_mm_movemask_epi8`), delegating non-ASCII tails to `core::str::from_utf8` (since
//! Keiser–Lemire's `pshufb` table lookup requires SSSE3).

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m128i, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi16, _mm_loadu_si128, _mm_movemask_epi8,
    _mm_or_si128, _mm_packs_epi16, _mm_set_epi16, _mm_set1_epi16, _mm_setzero_si128,
    _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128, _mm_xor_si128,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi16, _mm_loadu_si128, _mm_movemask_epi8,
    _mm_or_si128, _mm_packs_epi16, _mm_set_epi16, _mm_set1_epi16, _mm_setzero_si128,
    _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128, _mm_xor_si128,
};

use crate::utf16::simd::{
    Utf16Mask, Utf16Vector, find_lone as find_lone_generic, fix as fix_generic,
};

// SAFETY (for every `unsafe` block in the trait impls): the trait methods' contracts
// require the CPU to support SSE2, and only the `#[target_feature(enable = "sse2")]`
// functions at the bottom of this file call them. Pointer arguments are forwarded from
// callers which guarantee their validity.

/// `__m128i` holding 8 `u16`s, for UTF-16 under baseline SSE2.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U16x8(__m128i);

/// A mask: each 16-bit lane all ones or all zeros.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x8(pub(crate) __m128i);

impl Utf16Mask for M16x8 {
    #[inline(always)]
    unsafe fn none() -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_setzero_si128() })
    }
    #[inline(always)]
    unsafe fn from_last(last_set: bool) -> Self {
        // SAFETY: see above.
        Self(unsafe {
            if last_set { _mm_set_epi16(-1, 0, 0, 0, 0, 0, 0, 0) } else { _mm_setzero_si128() }
        })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_or_si128(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_xor_si128(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        // `_mm_andnot_si128(a, b)` is `!a & b`.
        // SAFETY: see above.
        Self(unsafe { _mm_andnot_si128(other.0, self.0) })
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        // `[prev[7], self[0], ..., self[6]]` using pure SSE2 byte shifts.
        // SAFETY: see above.
        Self(unsafe { _mm_or_si128(_mm_slli_si128::<2>(self.0), _mm_srli_si128::<14>(prev.0)) })
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // `[self[1], ..., self[7], next[0]]` using pure SSE2 byte shifts.
        // SAFETY: see above.
        Self(unsafe { _mm_or_si128(_mm_srli_si128::<2>(self.0), _mm_slli_si128::<14>(next.0)) })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm_movemask_epi8(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see above.
        unsafe { (_mm_movemask_epi8(self.0) & 1) != 0 }
    }
    #[inline(always)]
    unsafe fn last_lane_set(self) -> bool {
        // SAFETY: see above.
        unsafe { (_mm_movemask_epi8(self.0) & (1 << 15)) != 0 }
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        // Two mask bits per 16-bit lane.
        // SAFETY: see above.
        let bits = unsafe { _mm_movemask_epi8(self.0) }.cast_unsigned();
        (bits.trailing_zeros() / 2) as usize
    }
    #[inline(always)]
    unsafe fn bitmask4(m: [Self; 4]) -> Option<u64> {
        // SAFETY: see above.
        unsafe {
            let p01 = _mm_packs_epi16(m[0].0, m[1].0);
            let p23 = _mm_packs_epi16(m[2].0, m[3].0);
            let lo = u64::from(_mm_movemask_epi8(p01).cast_unsigned());
            let hi = u64::from(_mm_movemask_epi8(p23).cast_unsigned());
            Some(lo | (hi << 16))
        }
    }
}

impl U16x8 {
    /// Non-zero 16-bit lanes wherever `self` is a surrogate (`0xD800..=0xDFFF`):
    /// `(v - 0xD800) < 0x0800` iff `0x0800 -| (v - 0xD800) != 0`, or directly
    /// `(v & 0xF800) == 0xD800` (which sets all 16 bits, allowing cheap `_mm_movemask_epi8`
    /// without needing SSE4.1's `pminuw`/`ptest`).
    #[inline(always)]
    unsafe fn surrogate_mask(self, f800: __m128i, d800: __m128i) -> __m128i {
        // SAFETY: see above.
        unsafe { _mm_cmpeq_epi16(_mm_and_si128(self.0, f800), d800) }
    }
}

impl Utf16Vector for U16x8 {
    type Mask = M16x8;
    const LANES: usize = 8;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_loadu_si128(ptr.cast::<__m128i>()) })
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see above.
        unsafe { _mm_storeu_si128(ptr.cast::<__m128i>(), self.0) }
    }
    #[inline(always)]
    unsafe fn any_surrogate(self) -> bool {
        // SAFETY: see above.
        unsafe {
            let f800 = _mm_set1_epi16(0xF800u16.cast_signed());
            let d800 = _mm_set1_epi16(0xD800u16.cast_signed());
            _mm_movemask_epi8(self.surrogate_mask(f800, d800)) != 0
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate4(vecs: &[Self; 4]) -> bool {
        // SAFETY: see above.
        unsafe {
            let f800 = _mm_set1_epi16(0xF800u16.cast_signed());
            let d800 = _mm_set1_epi16(0xD800u16.cast_signed());
            let m0 = vecs[0].surrogate_mask(f800, d800);
            let m1 = vecs[1].surrogate_mask(f800, d800);
            let m2 = vecs[2].surrogate_mask(f800, d800);
            let m3 = vecs[3].surrogate_mask(f800, d800);
            _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(m0, m1), _mm_or_si128(m2, m3))) != 0
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate8(ptr: *const u16) -> bool {
        // SAFETY: see above; `ptr` is valid for 64 `u16`s (128 bytes).
        unsafe {
            let f800 = _mm_set1_epi16(0xF800u16.cast_signed());
            let d800 = _mm_set1_epi16(0xD800u16.cast_signed());
            let m0 = Self::load(ptr).surrogate_mask(f800, d800);
            let m1 = Self::load(ptr.add(8)).surrogate_mask(f800, d800);
            let m2 = Self::load(ptr.add(16)).surrogate_mask(f800, d800);
            let m3 = Self::load(ptr.add(24)).surrogate_mask(f800, d800);
            let m4 = Self::load(ptr.add(32)).surrogate_mask(f800, d800);
            let m5 = Self::load(ptr.add(40)).surrogate_mask(f800, d800);
            let m6 = Self::load(ptr.add(48)).surrogate_mask(f800, d800);
            let m7 = Self::load(ptr.add(56)).surrogate_mask(f800, d800);
            let a = _mm_or_si128(_mm_or_si128(m0, m1), _mm_or_si128(m2, m3));
            let b = _mm_or_si128(_mm_or_si128(m4, m5), _mm_or_si128(m6, m7));
            _mm_movemask_epi8(_mm_or_si128(a, b)) != 0
        }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x8, M16x8) {
        // SAFETY: see above.
        unsafe {
            let masked = _mm_and_si128(self.0, _mm_set1_epi16(0xFC00u16.cast_signed()));
            (
                M16x8(_mm_cmpeq_epi16(masked, _mm_set1_epi16(0xD800u16.cast_signed()))),
                M16x8(_mm_cmpeq_epi16(masked, _mm_set1_epi16(0xDC00u16.cast_signed()))),
            )
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x8) -> Self {
        // Pure SSE2 blend: `(mask & 0xFFFD) | (!mask & self)`.
        // SAFETY: see above.
        Self(unsafe {
            let rep = _mm_and_si128(mask.0, _mm_set1_epi16(-3 /* 0xFFFD */));
            let keep = _mm_andnot_si128(mask.0, self.0);
            _mm_or_si128(rep, keep)
        })
    }
}

/// SSE2-accelerated UTF-8 validation: skips pure-ASCII stretches at 128 bytes per reduction
/// using `_mm_movemask_epi8`, falling back to `core::str::from_utf8` once non-ASCII appears.
///
/// # Safety
/// The CPU must support SSE2.
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut offset = 0;

    // SAFETY: every load is guarded by a bounds check against `len`, and SSE2 is enabled.
    unsafe {
        while offset + 128 <= len {
            let a = _mm_or_si128(
                _mm_or_si128(
                    _mm_loadu_si128(ptr.add(offset).cast::<__m128i>()),
                    _mm_loadu_si128(ptr.add(offset + 16).cast::<__m128i>()),
                ),
                _mm_or_si128(
                    _mm_loadu_si128(ptr.add(offset + 32).cast::<__m128i>()),
                    _mm_loadu_si128(ptr.add(offset + 48).cast::<__m128i>()),
                ),
            );
            let b = _mm_or_si128(
                _mm_or_si128(
                    _mm_loadu_si128(ptr.add(offset + 64).cast::<__m128i>()),
                    _mm_loadu_si128(ptr.add(offset + 80).cast::<__m128i>()),
                ),
                _mm_or_si128(
                    _mm_loadu_si128(ptr.add(offset + 96).cast::<__m128i>()),
                    _mm_loadu_si128(ptr.add(offset + 112).cast::<__m128i>()),
                ),
            );
            if _mm_movemask_epi8(_mm_or_si128(a, b)) != 0 {
                break;
            }
            offset += 128;
        }
        while offset + 16 <= len {
            if _mm_movemask_epi8(_mm_loadu_si128(ptr.add(offset).cast::<__m128i>())) != 0 {
                break;
            }
            offset += 16;
        }
    }

    if offset >= len {
        return None;
    }
    core::str::from_utf8(&bytes[offset..]).err().map(|e| offset + e.valid_up_to())
}

/// See [`crate::utf8::locate_error_scalar`].
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_locate_error(bytes: &[u8], block: usize) -> crate::Utf8Error {
    crate::utf8::locate_error_scalar(bytes, block)
}

/// See [`crate::utf8::scalar_to_well_formed_into`].
#[cfg(feature = "alloc")]
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_to_well_formed_into(
    bytes: &[u8],
    first_block: usize,
    out: &mut alloc::vec::Vec<u8>,
) {
    crate::utf8::scalar_to_well_formed_into(bytes, first_block, out);
}

/// See [`find_lone_generic`].
///
/// # Safety
/// The CPU must support SSE2.
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn utf16_find_lone(s: &[u16]) -> Option<usize> {
    // SAFETY: the caller guarantees SSE2 support.
    unsafe { find_lone_generic::<U16x8>(s) }
}

/// See [`fix_generic`].
///
/// # Safety
/// Same as [`fix_generic`]; the CPU must support SSE2.
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn utf16_fix<const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: forwarded from the caller.
    unsafe { fix_generic::<U16x8, IN_PLACE>(src, dst, len, start) }
}
