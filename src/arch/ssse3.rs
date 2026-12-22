//! x86 / x86-64 SSSE3 backend (includes SSE2).
//!
//! Covers post-2006 CPUs with `pshufb` and `palignr` that lack SSE4.1, such as Intel Core 2,
//! Bonnell/Saltwell Atoms, and AMD Bobcat. Selected at compile time when SSSE3 is enabled
//! without SSE4.1 (e.g. `-C target-feature=+ssse3`), and otherwise at run time when the `std`
//! feature can detect it on CPUs without AVX-512, AVX2, or SSE4.1.
//!
//! UTF-16 uses the SSE2 vector: there is nothing in SSSE3 that would make it faster.

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m128i, _mm_adds_epi8, _mm_alignr_epi8, _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128,
    _mm_max_epu8, _mm_min_epu8, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8, _mm_setzero_si128,
    _mm_shuffle_epi8, _mm_srli_epi16, _mm_subs_epu8, _mm_xor_si128,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, _mm_adds_epi8, _mm_alignr_epi8, _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128,
    _mm_max_epu8, _mm_min_epu8, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8, _mm_setzero_si128,
    _mm_shuffle_epi8, _mm_srli_epi16, _mm_subs_epu8, _mm_xor_si128,
};

#[cfg(feature = "alloc")]
use crate::utf8::lossy::Rewrite;
use crate::{
    arch::sse2,
    utf8::simd::{KeiserLemire, Lookup, Utf8Vector, load_short},
};

// SAFETY (for every `unsafe` block in the trait impls): the trait methods' contracts
// require the CPU to support SSSE3 (which implies SSE2), and only functions with
// `#[target_feature]` call them. Pointer arguments are forwarded from callers which guarantee
// their validity.

/// Shuffle indices for zero-padding a `1..=15`-byte tail from an overlapping 16-byte load:
/// `TAIL_SHUFFLE[16 - rem..32 - rem]` shifts the last `rem` bytes down to `0..rem` and fills
/// `rem..16` with `0x00` (because `pshufb` outputs `0` whenever bit 7 of the index is set).
pub(crate) static TAIL_SHUFFLE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
];

/// 16 bytes, for UTF-8.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x16(__m128i);

impl Utf8Vector for U8x16 {
    const LANES: usize = 16;
    type Tables = KeiserLemire<Self>;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_loadu_si128(ptr.cast()) })
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        let rem = len - offset;
        // SAFETY: see above; `0 < rem < 16`.
        unsafe {
            if len >= 16 {
                let indices = Self::load(TAIL_SHUFFLE.as_ptr().add(16 - rem));
                indices.lookup(Self::load(ptr.add(len - 16)))
            } else {
                Self::load(load_short(ptr.add(offset), rem).as_ptr())
            }
        }
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_set1_epi8(byte.cast_signed()) })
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
    unsafe fn max(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_max_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_min_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn eq(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_cmpeq_epi8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_subs_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn saturating_add_signed(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_adds_epi8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe {
            match N {
                1 => _mm_alignr_epi8::<15>(self.0, prev.0),
                2 => _mm_alignr_epi8::<14>(self.0, prev.0),
                3 => _mm_alignr_epi8::<13>(self.0, prev.0),
                _ => unreachable!(),
            }
        })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm_movemask_epi8(_mm_cmpeq_epi8(self.0, _mm_setzero_si128())) != 0xFFFF }
    }
    #[inline(always)]
    unsafe fn any_sign(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm_movemask_epi8(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        // SAFETY: see above.
        let zero = unsafe { _mm_movemask_epi8(_mm_cmpeq_epi8(self.0, _mm_setzero_si128())) };
        zero.trailing_ones() as usize
    }
    #[inline(always)]
    unsafe fn tables() -> KeiserLemire<Self> {
        // SAFETY: see above.
        unsafe { KeiserLemire::new() }
    }
    #[inline(always)]
    unsafe fn check(t: &KeiserLemire<Self>, v: Self, p1: Self, p2: Self, p3: Self) -> Self {
        // SAFETY: see above.
        unsafe { t.check(v, p1, p2, p3) }
    }

    utf8_backend!(@out_of_line U8x16, target_feature(enable = "ssse3"));
}

impl Lookup for U8x16 {
    const HAS_GE: bool = false;

    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see above; `table` is 16 bytes.
        unsafe { Self::load(table.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_shuffle_epi8(table.0, self.0) })
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_and_si128(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn high_nibble(self, mask: Self) -> Self {
        // There is no 8-bit shift: shift 16-bit lanes, then drop the bits that crossed over.
        // SAFETY: see above.
        unsafe { Self(_mm_srli_epi16::<4>(self.0)).and(mask) }
    }
}

#[cfg(feature = "alloc")]
impl Rewrite for U8x16 {
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::_mm_storeu_si128;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::_mm_storeu_si128;
        // SAFETY: see above.
        unsafe { _mm_storeu_si128(ptr.cast(), self.0) }
    }
    #[inline(always)]
    unsafe fn sign_mask64(v: [Self; 4]) -> u64 {
        // SAFETY: see above.
        unsafe { sse2::sign_mask64(v[0].0, v[1].0, v[2].0, v[3].0) }
    }
    #[inline(always)]
    unsafe fn can_follow(t: &KeiserLemire<Self>, v: Self, p1: Self) -> Self {
        // SAFETY: see above.
        unsafe { t.pairs(v, p1).eq(Self::splat(0)) }
    }
}

utf8_backend!(U8x16, #[inline] #[target_feature(enable = "ssse3")]);
utf16_backend!(sse2::U16x8, #[inline] #[target_feature(enable = "ssse3")]);
