//! x86 / x86-64 AVX2 backend.
//!
//! Selected at compile time when AVX2 is enabled (e.g. `-C target-cpu=haswell` or `native`),
//! and otherwise at run time when the `std` feature can detect it.

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m128i, __m256i, _mm_loadu_si128, _mm_shuffle_epi8, _mm256_add_epi8, _mm256_alignr_epi8,
    _mm256_and_si256, _mm256_andnot_si256, _mm256_blendv_epi8, _mm256_broadcastsi128_si256,
    _mm256_cmpeq_epi8, _mm256_cmpeq_epi16, _mm256_cmpgt_epi8, _mm256_loadu_si256, _mm256_max_epu8,
    _mm256_min_epu8, _mm256_min_epu16, _mm256_movemask_epi8, _mm256_or_si256, _mm256_packs_epi16,
    _mm256_permute2x128_si256, _mm256_permute4x64_epi64, _mm256_set_epi16, _mm256_set_m128i,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_shuffle_epi8,
    _mm256_srli_epi16, _mm256_storeu_si256, _mm256_sub_epi8, _mm256_sub_epi16, _mm256_subs_epu8,
    _mm256_subs_epu16, _mm256_testz_si256, _mm256_xor_si256, _mm256_zextsi128_si256,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, __m256i, _mm_loadu_si128, _mm_shuffle_epi8, _mm256_add_epi8, _mm256_alignr_epi8,
    _mm256_and_si256, _mm256_andnot_si256, _mm256_blendv_epi8, _mm256_broadcastsi128_si256,
    _mm256_cmpeq_epi8, _mm256_cmpeq_epi16, _mm256_cmpgt_epi8, _mm256_loadu_si256, _mm256_max_epu8,
    _mm256_min_epu8, _mm256_min_epu16, _mm256_movemask_epi8, _mm256_or_si256, _mm256_packs_epi16,
    _mm256_permute2x128_si256, _mm256_permute4x64_epi64, _mm256_set_epi16, _mm256_set_m128i,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_shuffle_epi8,
    _mm256_srli_epi16, _mm256_storeu_si256, _mm256_sub_epi8, _mm256_sub_epi16, _mm256_subs_epu8,
    _mm256_subs_epu16, _mm256_testz_si256, _mm256_xor_si256, _mm256_zextsi128_si256,
};

#[cfg(feature = "alloc")]
use crate::utf8::simd::to_well_formed_streaming_into;
use crate::{
    arch::sse41,
    utf8::simd::{
        BlockKind, CJK_LEAD_TABLE, Utf8Vector, find_error_block, find_error_non_ascii,
        load_short_padded, locate_error_simd, run_four_byte_inline, run_general_inline,
        run_three_byte_inline, run_two_byte_inline,
    },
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
    #[cfg(feature = "alloc")]
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see above.
        unsafe { _mm256_storeu_si256(ptr.cast::<__m256i>(), self.0) }
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        let rem = len - offset;
        // SAFETY: see above; `0 < rem < 32`. When `len >= 16`, construct the zero-padded
        // 32-byte tail directly in registers with 128-bit `vpshufb` loads instead of
        // copying through a stack array.
        unsafe {
            if rem >= 16 {
                let lo = _mm_loadu_si128(ptr.add(offset).cast::<__m128i>());
                let hi_raw = _mm_loadu_si128(ptr.add(len - 16).cast::<__m128i>());
                let idx =
                    _mm_loadu_si128(sse41::TAIL_SHUFFLE.as_ptr().add(32 - rem).cast::<__m128i>());
                Self(_mm256_set_m128i(_mm_shuffle_epi8(hi_raw, idx), lo))
            } else if len >= 16 {
                let raw = _mm_loadu_si128(ptr.add(len - 16).cast::<__m128i>());
                let idx =
                    _mm_loadu_si128(sse41::TAIL_SHUFFLE.as_ptr().add(16 - rem).cast::<__m128i>());
                Self(_mm256_zextsi128_si256(_mm_shuffle_epi8(raw, idx)))
            } else {
                let buf = load_short_padded::<16>(ptr.add(offset), rem);
                Self(_mm256_zextsi128_si256(_mm_loadu_si128(buf.as_ptr().cast::<__m128i>())))
            }
        }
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
    unsafe fn add(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_add_epi8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_max_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_min_epu8(self.0, other.0) })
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
        Self(unsafe { _mm256_shuffle_epi8(table.0, self.0) })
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
    unsafe fn ge(self, other: Self) -> Self {
        // Unsigned `self >= other` iff `max_epu8(self, other) == self`.
        // SAFETY: see above.
        Self(unsafe { _mm256_cmpeq_epi8(_mm256_max_epu8(self.0, other.0), self.0) })
    }
    #[inline(always)]
    unsafe fn eq(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_cmpeq_epi8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn is_cont(self) -> Self {
        // Signed `-64 > self` is exact for unsigned `0x80..=0xBF`.
        // SAFETY: see above.
        Self(unsafe { _mm256_cmpgt_epi8(_mm256_set1_epi8(-64), self.0) })
    }
    #[inline(always)]
    unsafe fn is_cjk_lead(self) -> Self {
        // `vpshufb` masks indices `< 128` modulo 16, so intersect with `(self & 0xF0) == 0xE0`.
        // SAFETY: see above.
        unsafe {
            let is_e = _mm256_cmpeq_epi8(
                _mm256_and_si256(self.0, _mm256_set1_epi8(0xF0u8.cast_signed())),
                _mm256_set1_epi8(0xE0u8.cast_signed()),
            );
            let tbl = Self::table(&CJK_LEAD_TABLE);
            let sub = _mm256_sub_epi8(self.0, _mm256_set1_epi8(0xE0u8.cast_signed()));
            Self(_mm256_and_si256(is_e, _mm256_shuffle_epi8(tbl.0, sub)))
        }
    }
    #[inline(always)]
    unsafe fn classify_block(v: [Self; 4]) -> BlockKind {
        // SAFETY: see above.
        unsafe {
            let m = v[0].max(v[1]).max(v[2].max(v[3]));
            if m.is_ascii() {
                BlockKind::Ascii
            } else if !m.any_ge(0xE0) {
                BlockKind::TwoByte
            } else if !m.any_ge(0xF0) {
                BlockKind::ThreeByte
            } else {
                BlockKind::General
            }
        }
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
    #[inline(always)]
    unsafe fn any_ge(self, thresh: u8) -> bool {
        // SAFETY: see above; `thresh > 0` for all callers (`0xE0`, `0xF0`).
        unsafe {
            let s = _mm256_subs_epu8(self.0, _mm256_set1_epi8((thresh - 1).cast_signed()));
            _mm256_testz_si256(s, s) == 0
        }
    }
    #[inline(always)]
    unsafe fn any_lt(self, thresh: u8) -> bool {
        // SAFETY: see above.
        unsafe {
            let s = _mm256_subs_epu8(_mm256_set1_epi8(thresh.cast_signed()), self.0);
            _mm256_testz_si256(s, s) == 0
        }
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        // SAFETY: see above.
        let eq_zero =
            unsafe { _mm256_movemask_epi8(_mm256_cmpeq_epi8(self.0, _mm256_setzero_si256())) };
        (!eq_zero).cast_unsigned().trailing_zeros() as usize
    }
    #[inline(always)]
    unsafe fn dispatch_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
        // SAFETY: see above.
        unsafe { avx2_find_error_non_ascii(ptr, len, offset) }
    }
    #[inline(always)]
    unsafe fn dispatch_two_byte(
        ptr: *const u8,
        len: usize,
        offset: &mut usize,
        first: [Self; 4],
        prev_input: &mut Self,
        prev_clean: bool,
    ) -> bool {
        // SAFETY: see above.
        unsafe { avx2_run_two_byte(ptr, len, offset, first, prev_input, prev_clean) }
    }
    #[inline(always)]
    unsafe fn dispatch_three_byte(
        ptr: *const u8,
        len: usize,
        offset: &mut usize,
        first: [Self; 4],
        prev_input: &mut Self,
        prev_clean: bool,
    ) -> bool {
        // SAFETY: see above.
        unsafe { avx2_run_three_byte(ptr, len, offset, first, prev_input, prev_clean) }
    }
    #[inline(always)]
    unsafe fn dispatch_four_byte(
        ptr: *const u8,
        len: usize,
        offset: &mut usize,
        first: [Self; 4],
        prev_input: &mut Self,
        prev_clean: bool,
    ) -> bool {
        // SAFETY: see above.
        unsafe { avx2_run_four_byte(ptr, len, offset, first, prev_input, prev_clean) }
    }
    #[inline(always)]
    unsafe fn dispatch_general(
        ptr: *const u8,
        len: usize,
        offset: &mut usize,
        first: [Self; 4],
        prev_input: &mut Self,
        prev_clean: bool,
        blocks: usize,
    ) -> Option<usize> {
        // SAFETY: see above.
        unsafe { avx2_run_general(ptr, len, offset, first, prev_input, prev_clean, blocks) }
    }
}

#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn avx2_find_error_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
    // SAFETY: caller guarantees AVX2 support.
    unsafe { find_error_non_ascii::<U8x32>(ptr, len, offset) }
}

#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn avx2_run_two_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x32; 4],
    prev_input: &mut U8x32,
    prev_clean: bool,
) -> bool {
    // SAFETY: caller guarantees AVX2 support.
    unsafe { run_two_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn avx2_run_three_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x32; 4],
    prev_input: &mut U8x32,
    prev_clean: bool,
) -> bool {
    // SAFETY: caller guarantees AVX2 support.
    unsafe { run_three_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn avx2_run_four_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x32; 4],
    prev_input: &mut U8x32,
    prev_clean: bool,
) -> bool {
    // SAFETY: caller guarantees AVX2 support.
    unsafe { run_four_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn avx2_run_general(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x32; 4],
    prev_input: &mut U8x32,
    prev_clean: bool,
    blocks: usize,
) -> Option<usize> {
    // SAFETY: caller guarantees AVX2 support.
    unsafe { run_general_inline(ptr, len, offset, first, prev_input, prev_clean, blocks) }
}

/// A mask: each 16-bit lane all ones or all zeros.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x16(pub(crate) __m256i);

impl Utf16Mask for M16x16 {
    #[inline(always)]
    unsafe fn none() -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_setzero_si256() })
    }
    #[inline(always)]
    unsafe fn from_last(last_set: bool) -> Self {
        // SAFETY: see above.
        Self(unsafe {
            if last_set {
                _mm256_set_epi16(-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            } else {
                _mm256_setzero_si256()
            }
        })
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
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see above.
        unsafe {
            let straddle = _mm256_permute2x128_si256::<0x21>(prev.0, self.0);
            Self(_mm256_alignr_epi8::<14>(self.0, straddle))
        }
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // SAFETY: see above.
        unsafe {
            let straddle = _mm256_permute2x128_si256::<0x21>(self.0, next.0);
            Self(_mm256_alignr_epi8::<2>(straddle, self.0))
        }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm256_movemask_epi8(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see above.
        unsafe { (_mm256_movemask_epi8(self.0) & 1) != 0 }
    }
    #[inline(always)]
    unsafe fn last_lane_set(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm256_movemask_epi8(self.0) < 0 }
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        // Two mask bits per 16-bit lane.
        // SAFETY: see above.
        let bits = unsafe { _mm256_movemask_epi8(self.0) }.cast_unsigned();
        (bits.trailing_zeros() / 2) as usize
    }
    #[inline(always)]
    unsafe fn bitmask4(m: [Self; 4]) -> Option<u64> {
        // SAFETY: see above.
        unsafe {
            let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(m[0].0, m[1].0));
            let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(m[2].0, m[3].0));
            let lo = u64::from(_mm256_movemask_epi8(p01).cast_unsigned());
            let hi = u64::from(_mm256_movemask_epi8(p23).cast_unsigned());
            Some(lo | (hi << 32))
        }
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
    unsafe fn any_surrogate(self) -> bool {
        // SAFETY: see above.
        unsafe {
            let s = _mm256_sub_epi16(self.0, _mm256_set1_epi16(0xD800u16.cast_signed()));
            let sat = _mm256_subs_epu16(_mm256_set1_epi16(0x0800), s);
            _mm256_testz_si256(sat, sat) == 0
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate4(vecs: &[Self; 4]) -> bool {
        // Surrogates `0xD800..=0xDFFF` wrap to `0x0000..=0x07FF` after `- 0xD800`; every
        // other code unit wraps to `>= 0x0800`. Unsigned `0x0800 -| min` is non-zero iff
        // `min < 0x0800`.
        // SAFETY: see above.
        unsafe {
            let d800 = _mm256_set1_epi16(0xD800u16.cast_signed());
            let s0 = _mm256_sub_epi16(vecs[0].0, d800);
            let s1 = _mm256_sub_epi16(vecs[1].0, d800);
            let s2 = _mm256_sub_epi16(vecs[2].0, d800);
            let s3 = _mm256_sub_epi16(vecs[3].0, d800);
            let min = _mm256_min_epu16(_mm256_min_epu16(s0, s1), _mm256_min_epu16(s2, s3));
            let sat = _mm256_subs_epu16(_mm256_set1_epi16(0x0800), min);
            _mm256_testz_si256(sat, sat) == 0
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate8(ptr: *const u16) -> bool {
        // SAFETY: see above; `ptr` is valid for 128 `u16`s (256 bytes).
        unsafe {
            let d800 = _mm256_set1_epi16(0xD800u16.cast_signed());
            let s0 = _mm256_sub_epi16(Self::load(ptr).0, d800);
            let s1 = _mm256_sub_epi16(Self::load(ptr.add(16)).0, d800);
            let s2 = _mm256_sub_epi16(Self::load(ptr.add(32)).0, d800);
            let s3 = _mm256_sub_epi16(Self::load(ptr.add(48)).0, d800);
            let s4 = _mm256_sub_epi16(Self::load(ptr.add(64)).0, d800);
            let s5 = _mm256_sub_epi16(Self::load(ptr.add(80)).0, d800);
            let s6 = _mm256_sub_epi16(Self::load(ptr.add(96)).0, d800);
            let s7 = _mm256_sub_epi16(Self::load(ptr.add(112)).0, d800);
            let m0 = _mm256_min_epu16(_mm256_min_epu16(s0, s1), _mm256_min_epu16(s2, s3));
            let m1 = _mm256_min_epu16(_mm256_min_epu16(s4, s5), _mm256_min_epu16(s6, s7));
            let s = _mm256_subs_epu16(_mm256_set1_epi16(0x0800), _mm256_min_epu16(m0, m1));
            _mm256_testz_si256(s, s) == 0
        }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x16, M16x16) {
        // SAFETY: see above.
        unsafe {
            let masked = _mm256_and_si256(self.0, _mm256_set1_epi16(0xFC00u16.cast_signed()));
            (
                M16x16(_mm256_cmpeq_epi16(masked, _mm256_set1_epi16(0xD800u16.cast_signed()))),
                M16x16(_mm256_cmpeq_epi16(masked, _mm256_set1_epi16(0xDC00u16.cast_signed()))),
            )
        }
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

/// See [`locate_error_simd`].
///
/// # Safety
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_locate_error(bytes: &[u8], block: usize) -> crate::Utf8Error {
    // SAFETY: the caller guarantees AVX2 support.
    unsafe { locate_error_simd::<U8x32>(bytes, block) }
}

/// See [`to_well_formed_streaming_into`].
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(feature = "alloc")]
#[target_feature(enable = "avx2")]
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_to_well_formed_into(
    bytes: &[u8],
    first_block: usize,
    out: &mut alloc::vec::Vec<u8>,
) {
    // SAFETY: the caller guarantees AVX2 support.
    unsafe { to_well_formed_streaming_into::<U8x32>(bytes, first_block, out) }
}

/// See [`find_lone_generic`].
///
/// # Safety
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn utf16_find_lone(s: &[u16]) -> Option<usize> {
    // SAFETY: the caller guarantees AVX2 support (which implies SSE4.1).
    unsafe {
        if s.len() < U16x16::LANES {
            find_lone_generic::<sse41::U16x8>(s)
        } else {
            find_lone_generic::<U16x16>(s)
        }
    }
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
    // SAFETY: forwarded from the caller; AVX2 implies SSE4.1.
    unsafe {
        if len - start < U16x16::LANES {
            fix_generic::<sse41::U16x8, IN_PLACE>(src, dst, len, start);
        } else {
            fix_generic::<U16x16, IN_PLACE>(src, dst, len, start);
        }
    }
}
