//! x86-64 AVX-512 backend (`avx512f` + `avx512bw`; `x86-64-v4` servers).
//!
//! Covers Intel Xeon (Skylake-X, Cascade Lake, Ice Lake, Sapphire Rapids, Emerald Rapids,
//! Granite Rapids) and AMD EPYC (Zen 4, Zen 5) without requiring `avx512vbmi`. Selected at
//! compile time when `avx512f` and `avx512bw` are enabled (e.g. `-C target-cpu=x86-64-v4` or
//! `native`), and otherwise at run time when the `std` feature can detect them.

use core::arch::x86_64::{
    __m128i, __m512i, __mmask32, _mm_loadu_si128, _mm512_add_epi8, _mm512_alignr_epi8,
    _mm512_alignr_epi32, _mm512_and_si512, _mm512_broadcast_i32x4, _mm512_cmpeq_epi8_mask,
    _mm512_cmpeq_epi16_mask, _mm512_cmpge_epu8_mask, _mm512_cmplt_epi8_mask,
    _mm512_cmplt_epu8_mask, _mm512_cmplt_epu16_mask, _mm512_loadu_si512, _mm512_mask_mov_epi16,
    _mm512_maskz_loadu_epi8, _mm512_maskz_shuffle_epi8, _mm512_max_epu8, _mm512_min_epu8,
    _mm512_min_epu16, _mm512_movepi8_mask, _mm512_movm_epi8, _mm512_or_si512, _mm512_set1_epi8,
    _mm512_set1_epi16, _mm512_shuffle_epi8, _mm512_srli_epi16, _mm512_storeu_si512,
    _mm512_sub_epi8, _mm512_sub_epi16, _mm512_subs_epu8, _mm512_test_epi8_mask, _mm512_xor_si512,
};

use crate::{
    arch::{avx2, sse41},
    utf8::simd::{
        BlockKind, CJK_LEAD_TABLE, Utf8Vector, find_error_block, find_error_non_ascii,
        locate_error_simd, run_general_inline, run_three_byte_inline, run_two_byte_inline,
        to_well_formed_streaming,
    },
    utf16::simd::{Utf16Mask, Utf16Vector, find_lone as find_lone_generic, fix as fix_generic},
};

// SAFETY (for every `unsafe` block in the trait impls): the trait methods' contracts
// require the CPU to support AVX-512F and AVX-512BW, and only the
// `#[target_feature(enable = "avx512f,avx512bw")]` functions at the bottom of this file
// call them. Pointer arguments are forwarded from callers which guarantee their validity.

/// `__m512i` holding 64 bytes, for UTF-8.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x64(__m512i);

/// `__m512i` holding 32 `u16`s, for UTF-16.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U16x32(__m512i);

impl Utf8Vector for U8x64 {
    const LANES: usize = 64;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_loadu_si512(ptr.cast::<__m512i>()) })
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        let rem = len - offset;
        debug_assert!(rem > 0 && rem < 64);
        let mask = (1u64 << rem) - 1;
        // SAFETY: see above; `0 < rem < 64` and `vmovdqu8` masked-off elements do not read
        // memory or fault, and zero-masking fills lanes `rem..64` with `0x00`.
        Self(unsafe { _mm512_maskz_loadu_epi8(mask, ptr.add(offset).cast::<i8>()) })
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_set1_epi8(byte.cast_signed()) })
    }
    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see above; `table` is 16 bytes.
        Self(unsafe { _mm512_broadcast_i32x4(_mm_loadu_si128(table.as_ptr().cast::<__m128i>())) })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_or_si512(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_and_si512(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_xor_si512(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_add_epi8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_max_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_min_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn shr4(self) -> Self {
        // AVX-512BW has no 8-bit shift: shift 16-bit lanes, then drop the bits that crossed.
        // SAFETY: see above.
        unsafe { Self(_mm512_srli_epi16::<4>(self.0)).and(Self::splat(0x0F)) }
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // `vpshufb` looks up within each 128-bit lane, which is why tables are broadcast.
        // SAFETY: see above.
        Self(unsafe { _mm512_shuffle_epi8(table.0, self.0) })
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        // SAFETY: see above.
        unsafe {
            // Four 128-bit lanes: `[prev lane 3, self lane 0, self lane 1, self lane 2]`.
            let straddle = _mm512_alignr_epi32::<12>(self.0, prev.0);
            Self(match N {
                1 => _mm512_alignr_epi8::<15>(self.0, straddle),
                2 => _mm512_alignr_epi8::<14>(self.0, straddle),
                3 => _mm512_alignr_epi8::<13>(self.0, straddle),
                _ => unreachable!(),
            })
        }
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_subs_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn ge(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_movm_epi8(_mm512_cmpge_epu8_mask(self.0, other.0)) })
    }
    #[inline(always)]
    unsafe fn is_cont(self) -> Self {
        // Signed `i8 < -64` is exact for unsigned `0x80..=0xBF`.
        // SAFETY: see above.
        Self(unsafe { _mm512_movm_epi8(_mm512_cmplt_epi8_mask(self.0, _mm512_set1_epi8(-64))) })
    }
    #[inline(always)]
    unsafe fn is_cjk_lead(self) -> Self {
        // `vpshufb` masks indices `< 128` modulo 16; zero-masking by `(self & 0xF0) == 0xE0`
        // folds the range check into the shuffle instruction itself.
        // SAFETY: see above.
        unsafe {
            let is_e = _mm512_cmpeq_epi8_mask(
                _mm512_and_si512(self.0, _mm512_set1_epi8(0xF0u8.cast_signed())),
                _mm512_set1_epi8(0xE0u8.cast_signed()),
            );
            let tbl = Self::table(&CJK_LEAD_TABLE);
            let sub = _mm512_sub_epi8(self.0, _mm512_set1_epi8(0xE0u8.cast_signed()));
            Self(_mm512_maskz_shuffle_epi8(is_e, tbl.0, sub))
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
        unsafe { _mm512_movepi8_mask(self.0) == 0 }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm512_test_epi8_mask(self.0, self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn any_ge(self, thresh: u8) -> bool {
        // SAFETY: see above.
        unsafe { _mm512_cmpge_epu8_mask(self.0, _mm512_set1_epi8(thresh.cast_signed())) != 0 }
    }
    #[inline(always)]
    unsafe fn any_lt(self, thresh: u8) -> bool {
        // SAFETY: see above.
        unsafe { _mm512_cmplt_epu8_mask(self.0, _mm512_set1_epi8(thresh.cast_signed())) != 0 }
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        // SAFETY: see above.
        unsafe { _mm512_test_epi8_mask(self.0, self.0).trailing_zeros() as usize }
    }
    #[inline(always)]
    unsafe fn dispatch_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
        // SAFETY: see above.
        unsafe { avx512_find_error_non_ascii(ptr, len, offset) }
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
        unsafe { avx512_run_two_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        unsafe { avx512_run_three_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        unsafe { avx512_run_general(ptr, len, offset, first, prev_input, prev_clean, blocks) }
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
#[inline(never)]
unsafe fn avx512_find_error_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
    // SAFETY: caller guarantees AVX-512F and AVX-512BW support.
    unsafe { find_error_non_ascii::<U8x64>(ptr, len, offset) }
}

#[target_feature(enable = "avx512f,avx512bw")]
#[inline(never)]
unsafe fn avx512_run_two_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x64; 4],
    prev_input: &mut U8x64,
    prev_clean: bool,
) -> bool {
    // SAFETY: caller guarantees AVX-512F and AVX-512BW support.
    unsafe { run_two_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[target_feature(enable = "avx512f,avx512bw")]
#[inline(never)]
unsafe fn avx512_run_three_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x64; 4],
    prev_input: &mut U8x64,
    prev_clean: bool,
) -> bool {
    // SAFETY: caller guarantees AVX-512F and AVX-512BW support.
    unsafe { run_three_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[target_feature(enable = "avx512f,avx512bw")]
#[inline(never)]
unsafe fn avx512_run_general(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x64; 4],
    prev_input: &mut U8x64,
    prev_clean: bool,
    blocks: usize,
) -> Option<usize> {
    // SAFETY: caller guarantees AVX-512F and AVX-512BW support.
    unsafe { run_general_inline(ptr, len, offset, first, prev_input, prev_clean, blocks) }
}

/// Native 32-bit AVX-512 opmask (`__mmask32`): bit `j` corresponds to UTF-16 lane `j`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x32(__mmask32);

impl Utf16Mask for M16x32 {
    #[inline(always)]
    unsafe fn none() -> Self {
        Self(0)
    }
    #[inline(always)]
    unsafe fn from_last(last_set: bool) -> Self {
        Self(if last_set { 1u32 << 31 } else { 0 })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        Self(self.0 ^ other.0)
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        Self((self.0 << 1) | (prev.0 >> 31))
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        Self((self.0 >> 1) | ((next.0 & 1) << 31))
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        self.0 != 0
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        (self.0 & 1) != 0
    }
    #[inline(always)]
    unsafe fn last_lane_set(self) -> bool {
        (self.0 >> 31) != 0
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        self.0.trailing_zeros() as usize
    }
}

impl Utf16Vector for U16x32 {
    type Mask = M16x32;
    const LANES: usize = 32;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_loadu_si512(ptr.cast::<__m512i>()) })
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see above.
        unsafe { _mm512_storeu_si512(ptr.cast::<__m512i>(), self.0) }
    }
    #[inline(always)]
    unsafe fn any_surrogate4(vecs: &[Self; 4]) -> bool {
        // Surrogates `0xD800..=0xDFFF` wrap to `0x0000..=0x07FF` after `- 0xD800`; every
        // other code unit wraps to `>= 0x0800`.
        // SAFETY: see above.
        unsafe {
            let d800 = _mm512_set1_epi16(0xD800u16.cast_signed());
            let s0 = _mm512_sub_epi16(vecs[0].0, d800);
            let s1 = _mm512_sub_epi16(vecs[1].0, d800);
            let s2 = _mm512_sub_epi16(vecs[2].0, d800);
            let s3 = _mm512_sub_epi16(vecs[3].0, d800);
            let min = _mm512_min_epu16(_mm512_min_epu16(s0, s1), _mm512_min_epu16(s2, s3));
            _mm512_cmplt_epu16_mask(min, _mm512_set1_epi16(0x0800)) != 0
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate8(ptr: *const u16) -> bool {
        // SAFETY: see above; `ptr` is valid for 256 `u16`s (512 bytes).
        unsafe {
            let d800 = _mm512_set1_epi16(0xD800u16.cast_signed());
            let s0 = _mm512_sub_epi16(Self::load(ptr).0, d800);
            let s1 = _mm512_sub_epi16(Self::load(ptr.add(32)).0, d800);
            let s2 = _mm512_sub_epi16(Self::load(ptr.add(64)).0, d800);
            let s3 = _mm512_sub_epi16(Self::load(ptr.add(96)).0, d800);
            let s4 = _mm512_sub_epi16(Self::load(ptr.add(128)).0, d800);
            let s5 = _mm512_sub_epi16(Self::load(ptr.add(160)).0, d800);
            let s6 = _mm512_sub_epi16(Self::load(ptr.add(192)).0, d800);
            let s7 = _mm512_sub_epi16(Self::load(ptr.add(224)).0, d800);
            let m0 = _mm512_min_epu16(_mm512_min_epu16(s0, s1), _mm512_min_epu16(s2, s3));
            let m1 = _mm512_min_epu16(_mm512_min_epu16(s4, s5), _mm512_min_epu16(s6, s7));
            _mm512_cmplt_epu16_mask(_mm512_min_epu16(m0, m1), _mm512_set1_epi16(0x0800)) != 0
        }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x32, M16x32) {
        // SAFETY: see above.
        unsafe {
            let masked = _mm512_and_si512(self.0, _mm512_set1_epi16(0xFC00u16.cast_signed()));
            (
                M16x32(_mm512_cmpeq_epi16_mask(masked, _mm512_set1_epi16(0xD800u16.cast_signed()))),
                M16x32(_mm512_cmpeq_epi16_mask(masked, _mm512_set1_epi16(0xDC00u16.cast_signed()))),
            )
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x32) -> Self {
        // SAFETY: see above.
        Self(unsafe {
            _mm512_mask_mov_epi16(self.0, mask.0, _mm512_set1_epi16(-3 /* 0xFFFD */))
        })
    }
}

/// See [`find_error_block`].
///
/// # Safety
/// The CPU must support AVX-512F and AVX-512BW.
#[target_feature(enable = "avx512f,avx512bw")]
pub(crate) unsafe fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: the caller guarantees AVX-512F and AVX-512BW support.
    unsafe { find_error_block::<U8x64>(bytes) }
}

/// See [`locate_error_simd`].
///
/// # Safety
/// The CPU must support AVX-512F and AVX-512BW.
#[target_feature(enable = "avx512f,avx512bw")]
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_locate_error(bytes: &[u8], block: usize) -> crate::Utf8Error {
    // SAFETY: the caller guarantees AVX-512F and AVX-512BW support.
    unsafe { locate_error_simd::<U8x64>(bytes, block) }
}

/// See [`to_well_formed_streaming`].
///
/// # Safety
/// The CPU must support AVX-512F and AVX-512BW.
#[target_feature(enable = "avx512f,avx512bw")]
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_to_well_formed_slow(
    bytes: &[u8],
    first_block: usize,
) -> alloc::string::String {
    // SAFETY: the caller guarantees AVX-512F and AVX-512BW support.
    unsafe { to_well_formed_streaming::<U8x64>(bytes, first_block) }
}

/// See [`find_lone_generic`].
///
/// # Safety
/// The CPU must support AVX-512F and AVX-512BW.
#[target_feature(enable = "avx512f,avx512bw")]
pub(crate) unsafe fn utf16_find_lone(s: &[u16]) -> Option<usize> {
    // SAFETY: the caller guarantees AVX-512F and AVX-512BW (which imply AVX2 and SSE4.1).
    unsafe {
        if s.len() < avx2::U16x16::LANES {
            find_lone_generic::<sse41::U16x8>(s)
        } else if s.len() < U16x32::LANES {
            find_lone_generic::<avx2::U16x16>(s)
        } else {
            find_lone_generic::<U16x32>(s)
        }
    }
}

/// See [`fix_generic`].
///
/// # Safety
/// Same as [`fix_generic`]; the CPU must support AVX-512F and AVX-512BW.
#[target_feature(enable = "avx512f,avx512bw")]
pub(crate) unsafe fn utf16_fix<const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: forwarded from the caller; AVX-512F/BW imply AVX2 and SSE4.1.
    unsafe {
        let rem = len - start;
        if rem < avx2::U16x16::LANES {
            fix_generic::<sse41::U16x8, IN_PLACE>(src, dst, len, start);
        } else if rem < U16x32::LANES {
            fix_generic::<avx2::U16x16, IN_PLACE>(src, dst, len, start);
        } else {
            fix_generic::<U16x32, IN_PLACE>(src, dst, len, start);
        }
    }
}
