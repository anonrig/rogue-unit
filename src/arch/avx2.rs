//! x86-64 AVX2 backend.
//!
//! Selected at compile time when AVX2 is enabled (e.g. `-C target-cpu=native`), and
//! otherwise at run time when the `std` feature can detect it.

use core::arch::x86_64::{
    __m128i, __m256i, _mm_loadu_si128, _mm256_alignr_epi8, _mm256_and_si256, _mm256_andnot_si256,
    _mm256_blendv_epi8, _mm256_broadcastsi128_si256, _mm256_cmpeq_epi16, _mm256_loadu_si256,
    _mm256_movemask_epi8, _mm256_or_si256, _mm256_permute2x128_si256, _mm256_set1_epi8,
    _mm256_set1_epi16, _mm256_setzero_si256, _mm256_srli_epi16, _mm256_storeu_si256,
    _mm256_subs_epu8, _mm256_testz_si256, _mm256_xor_si256,
};

use crate::{
    utf8::simd::{Utf8Vector, find_error_block},
    utf16::simd::{Utf16Mask, Utf16Vector, find_lone as find_lone_generic, fix as fix_generic},
};

// SAFETY (for every `unsafe` block in the trait impls): the trait methods' contracts
// require the CPU to support AVX2, and only the `#[target_feature(enable = "avx2")]`
// functions at the bottom of this file call them. Pointer arguments are forwarded from
// callers which guarantee their validity.

/// `__m256i` holding 32 bytes, for UTF-8.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x32(__m256i);

/// `__m256i` holding 16 `u16`s, for UTF-16.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U16x16(__m256i);

impl Utf8Vector for U8x32 {
    const LANES: usize = 32;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_loadu_si256(ptr.cast::<__m256i>()) })
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_set1_epi8(byte.cast_signed()) })
    }
    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see above; `table` is 16 bytes.
        Self(unsafe {
            _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().cast::<__m128i>()))
        })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_or_si256(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_and_si256(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_xor_si256(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn shr4(self) -> Self {
        // AVX2 has no 8-bit shift: shift 16-bit lanes, then drop the bits that crossed over.
        // SAFETY: see above.
        unsafe { Self(_mm256_srli_epi16::<4>(self.0)).and(Self::splat(0x0F)) }
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // `vpshufb` looks up within each 128-bit lane, which is why tables are repeated.
        // SAFETY: see above.
        Self(unsafe { core::arch::x86_64::_mm256_shuffle_epi8(table.0, self.0) })
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        // SAFETY: see above.
        unsafe {
            // [high half of `prev`, low half of `self`]
            let straddle = _mm256_permute2x128_si256::<0x21>(prev.0, self.0);
            Self(match N {
                1 => _mm256_alignr_epi8::<15>(self.0, straddle),
                2 => _mm256_alignr_epi8::<14>(self.0, straddle),
                3 => _mm256_alignr_epi8::<13>(self.0, straddle),
                _ => unreachable!(),
            })
        }
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_subs_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn is_ascii(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm256_movemask_epi8(self.0) == 0 }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm256_testz_si256(self.0, self.0) == 0 }
    }
}

/// A mask: each 16-bit lane all ones or all zeros.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x16(__m256i);

impl Utf16Mask for M16x16 {
    #[inline(always)]
    unsafe fn none() -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_setzero_si256() })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_or_si256(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_xor_si256(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        // `_mm256_andnot_si256(a, b)` is `!a & b`.
        // SAFETY: see above.
        Self(unsafe { _mm256_andnot_si256(other.0, self.0) })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm256_testz_si256(self.0, self.0) == 0 }
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        // Two mask bits per 16-bit lane.
        // SAFETY: see above.
        let bits = unsafe { _mm256_movemask_epi8(self.0) }.cast_unsigned();
        (bits.trailing_zeros() / 2) as usize
    }
}

impl U16x16 {
    /// Lanes which, masked with `mask`, equal `value`.
    #[inline(always)]
    unsafe fn masked_is(self, mask: u16, value: u16) -> M16x16 {
        // SAFETY: see above.
        M16x16(unsafe {
            _mm256_cmpeq_epi16(
                _mm256_and_si256(self.0, _mm256_set1_epi16(mask.cast_signed())),
                _mm256_set1_epi16(value.cast_signed()),
            )
        })
    }
}

impl Utf16Vector for U16x16 {
    type Mask = M16x16;
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_loadu_si256(ptr.cast::<__m256i>()) })
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see above.
        unsafe { _mm256_storeu_si256(ptr.cast::<__m256i>(), self.0) }
    }
    #[inline(always)]
    unsafe fn surrogates(self) -> M16x16 {
        // SAFETY: see above.
        unsafe { self.masked_is(0xF800, 0xD800) }
    }
    #[inline(always)]
    unsafe fn highs(self) -> M16x16 {
        // SAFETY: see above.
        unsafe { self.masked_is(0xFC00, 0xD800) }
    }
    #[inline(always)]
    unsafe fn lows(self) -> M16x16 {
        // SAFETY: see above.
        unsafe { self.masked_is(0xFC00, 0xDC00) }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x16) -> Self {
        // SAFETY: see above.
        Self(unsafe {
            _mm256_blendv_epi8(self.0, _mm256_set1_epi16(-3 /* 0xFFFD */), mask.0)
        })
    }
}

/// See [`find_error_block`].
///
/// # Safety
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: the caller guarantees AVX2 support.
    unsafe { find_error_block::<U8x32>(bytes) }
}

/// See [`find_lone_generic`].
///
/// # Safety
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn utf16_find_lone(s: &[u16]) -> Option<usize> {
    // SAFETY: the caller guarantees AVX2 support.
    unsafe { find_lone_generic::<U16x16>(s) }
}

/// See [`fix_generic`].
///
/// # Safety
/// Same as [`fix_generic`]; the CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn utf16_fix<const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: forwarded from the caller.
    unsafe { fix_generic::<U16x16, IN_PLACE>(src, dst, len, start) }
}
