//! x86-64 AVX-512 backend (`avx512f` + `avx512bw`; `x86-64-v4` servers).
//!
//! Covers Intel Xeon (Skylake-X, Cascade Lake, Ice Lake, Sapphire Rapids, Emerald Rapids,
//! Granite Rapids) and AMD EPYC (Zen 4, Zen 5) without requiring `avx512vbmi`. Selected at
//! compile time when `avx512f` and `avx512bw` are enabled (e.g. `-C target-cpu=x86-64-v4` or
//! `native`), and otherwise at run time when the `std` feature can detect them.
//!
//! The 1+2-byte, 1+3-byte (CJK), and 1+4-byte (emoji) UTF-8 fast tiers operate directly on
//! 64-bit AVX-512 opmasks (`__mmask64` / `u64`), turning cross-lane shifts and boolean checks
//! into single-cycle scalar bit shifts rather than expanding masks back into 512-bit ZMM
//! registers. In-place UTF-16 replacement uses `_mm512_mask_storeu_epi16` to write only lone
//! surrogate lanes.

use core::arch::x86_64::{
    __m128i, __m512i, __mmask32, __mmask64, _mm_loadu_si128, _mm512_add_epi8, _mm512_alignr_epi8,
    _mm512_alignr_epi32, _mm512_and_si512, _mm512_broadcast_i32x4, _mm512_cmpeq_epi8_mask,
    _mm512_cmpeq_epi16_mask, _mm512_cmpge_epu8_mask, _mm512_cmplt_epi8_mask,
    _mm512_cmplt_epu8_mask, _mm512_cmplt_epu16_mask, _mm512_loadu_si512, _mm512_mask_mov_epi8,
    _mm512_mask_mov_epi16, _mm512_mask_permutexvar_epi8, _mm512_mask_storeu_epi16,
    _mm512_maskz_loadu_epi8, _mm512_maskz_mov_epi8, _mm512_maskz_shuffle_epi8, _mm512_max_epu8,
    _mm512_min_epu8, _mm512_min_epu16, _mm512_movepi8_mask, _mm512_movm_epi8, _mm512_or_si512,
    _mm512_permutex2var_epi8, _mm512_set1_epi8, _mm512_set1_epi16, _mm512_setzero_si512,
    _mm512_shuffle_epi8, _mm512_srli_epi16, _mm512_storeu_si512, _mm512_sub_epi8, _mm512_sub_epi16,
    _mm512_subs_epu8, _mm512_test_epi8_mask, _mm512_xor_si512,
};

#[cfg(feature = "alloc")]
use crate::utf8::simd::to_well_formed_streaming_into;
use crate::{
    arch::{avx2, sse41},
    utf8::simd::{
        BYTE_1_HIGH, BYTE_1_LOW, BYTE_2_HIGH, BlockKind, CJK_LEAD_TABLE, TOO_LONG, TOO_SHORT,
        TWO_CONTS, Utf8Vector, find_error_block, find_error_non_ascii, locate_error_simd,
        run_general_inline,
    },
    utf16::simd::{Utf16Mask, Utf16Vector, find_lone as find_lone_generic, fix as fix_generic},
};

// SAFETY (for every `unsafe` block in the trait impls): the trait methods' contracts
// require the CPU to support AVX-512F and AVX-512BW, and only the
// `#[target_feature(enable = "avx512f,avx512bw")]` functions in this file call them.
// Pointer arguments are forwarded from callers which guarantee their validity.

/// How many 256-byte blocks to process per horizontal error check in opmask fast tiers.
const RUN_FAST_MASK: usize = 16;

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
    #[cfg(feature = "alloc")]
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see above.
        unsafe { _mm512_storeu_si512(ptr.cast::<__m512i>(), self.0) }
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
    unsafe fn eq(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_movm_epi8(_mm512_cmpeq_epi8_mask(self.0, other.0)) })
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
    unsafe fn dispatch_four_byte(
        ptr: *const u8,
        len: usize,
        offset: &mut usize,
        first: [Self; 4],
        prev_input: &mut Self,
        prev_clean: bool,
    ) -> bool {
        // SAFETY: see above.
        unsafe { avx512_run_four_byte(ptr, len, offset, first, prev_input, prev_clean) }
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

/// Shift 64-bit opmask `cur` right in lane order by `N` (`1..=3`), pulling the top `N`
/// bits of `prev` into the low `N` bits.
#[inline(always)]
const fn prev_mask<const N: u32>(cur: __mmask64, prev: __mmask64) -> __mmask64 {
    (cur << N) | (prev >> (64 - N))
}

#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn load4_64(ptr: *const u8) -> [U8x64; 4] {
    // SAFETY: caller guarantees `ptr` is valid for 256 bytes and AVX-512F/BW support.
    unsafe {
        [
            U8x64::load(ptr),
            U8x64::load(ptr.add(64)),
            U8x64::load(ptr.add(128)),
            U8x64::load(ptr.add(192)),
        ]
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
#[inline(never)]
unsafe fn avx512_find_error_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
    // SAFETY: caller guarantees AVX-512F and AVX-512BW support.
    unsafe { find_error_non_ascii::<U8x64>(ptr, len, offset) }
}

/// Opmask-native 1+2-byte fast tier: all lead/continuation comparisons stay in `__mmask64`
/// (`k`/`u64` registers) instead of expanding into 512-bit ZMM vectors.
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
    const BLOCK: usize = 256;
    let c0 = _mm512_set1_epi8(0xC0u8.cast_signed());
    let c2 = _mm512_set1_epi8(0xC2u8.cast_signed());
    let e0 = _mm512_set1_epi8(0xE0u8.cast_signed());
    let cont_thresh = _mm512_set1_epi8(-64);

    let mut prev_lead: __mmask64 =
        if prev_clean { 0 } else { _mm512_cmpge_epu8_mask(prev_input.0, c2) };

    // Probe block 0 first so mixed text falls back immediately without rewinding.
    let mut err: __mmask64 = 0;
    for v in first {
        let lead = _mm512_cmpge_epu8_mask(v.0, c2);
        let ge_c0 = _mm512_cmpge_epu8_mask(v.0, c0);
        let cont = _mm512_cmplt_epi8_mask(v.0, cont_thresh);
        // `ge_c0 ^ lead` catches overlong `0xC0`/`0xC1`; `prev_mask::<1>(lead, prev_lead) ^ cont`
        // verifies every lead is followed by a continuation and vice versa.
        err |= (ge_c0 ^ lead) | (prev_mask::<1>(lead, prev_lead) ^ cont);
        prev_lead = lead;
    }
    if err != 0 {
        return false;
    }
    let mut last_v3 = first[3];
    *offset += BLOCK;
    *prev_input = last_v3;

    while *offset + BLOCK <= len {
        let chunk_start = *offset;
        let chunk_end = chunk_start + RUN_FAST_MASK * BLOCK;
        let mut cur_off = chunk_start;
        let mut max_v = _mm512_set1_epi8(0);
        err = 0;
        while cur_off < chunk_end && cur_off + BLOCK <= len {
            // SAFETY: `cur_off + BLOCK <= len`.
            let next = unsafe { load4_64(ptr.add(cur_off)) };
            last_v3 = next[3];
            for v in next {
                let lead = _mm512_cmpge_epu8_mask(v.0, c2);
                let ge_c0 = _mm512_cmpge_epu8_mask(v.0, c0);
                let cont = _mm512_cmplt_epi8_mask(v.0, cont_thresh);
                err |= (ge_c0 ^ lead) | (prev_mask::<1>(lead, prev_lead) ^ cont);
                prev_lead = lead;
            }
            let m01 = _mm512_max_epu8(next[0].0, next[1].0);
            let m23 = _mm512_max_epu8(next[2].0, next[3].0);
            max_v = _mm512_max_epu8(max_v, _mm512_max_epu8(m01, m23));
            cur_off += BLOCK;
        }
        if err != 0 || _mm512_cmpge_epu8_mask(max_v, e0) != 0 {
            return false;
        }
        *offset = cur_off;
        *prev_input = last_v3;
        if _mm512_movepi8_mask(max_v) == 0 {
            return true;
        }
    }
    true
}

/// Opmask-native 1+3-byte CJK fast tier: computes `is_cjk_lead` directly as a `__mmask64`
/// (`0xE1..=0xEC | 0xEE..=0xEF`) without any table lookup or ZMM shuffle.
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
    const BLOCK: usize = 256;
    let c0 = _mm512_set1_epi8(0xC0u8.cast_signed());
    let e0 = _mm512_set1_epi8(0xE0u8.cast_signed());
    let ed = _mm512_set1_epi8(0xEDu8.cast_signed());
    let f0 = _mm512_set1_epi8(0xF0u8.cast_signed());
    let cont_thresh = _mm512_set1_epi8(-64);

    let cjk_lead_mask = |v: __m512i| -> __mmask64 {
        let ge_e0 = _mm512_cmpge_epu8_mask(v, e0);
        let lt_f0 = _mm512_cmplt_epu8_mask(v, f0);
        let bad_e = _mm512_cmpeq_epi8_mask(v, e0) | _mm512_cmpeq_epi8_mask(v, ed);
        (ge_e0 & lt_f0) & !bad_e
    };

    let mut prev_3: __mmask64 = if prev_clean { 0 } else { cjk_lead_mask(prev_input.0) };

    let mut err: __mmask64 = 0;
    for v in first {
        let t = cjk_lead_mask(v.0);
        let ge_c0 = _mm512_cmpge_epu8_mask(v.0, c0);
        let cont = _mm512_cmplt_epi8_mask(v.0, cont_thresh);
        let need_cont = prev_mask::<1>(t, prev_3) | prev_mask::<2>(t, prev_3);
        err |= (ge_c0 ^ t) | (need_cont ^ cont);
        prev_3 = t;
    }
    if err != 0 {
        return false;
    }
    let mut last_v3 = first[3];
    *offset += BLOCK;
    *prev_input = last_v3;

    while *offset + BLOCK <= len {
        let chunk_start = *offset;
        let chunk_end = chunk_start + RUN_FAST_MASK * BLOCK;
        let mut cur_off = chunk_start;
        err = 0;
        while cur_off < chunk_end && cur_off + BLOCK <= len {
            // SAFETY: `cur_off + BLOCK <= len`.
            let next = unsafe { load4_64(ptr.add(cur_off)) };
            last_v3 = next[3];
            for v in next {
                let t = cjk_lead_mask(v.0);
                let ge_c0 = _mm512_cmpge_epu8_mask(v.0, c0);
                let cont = _mm512_cmplt_epi8_mask(v.0, cont_thresh);
                let need_cont = prev_mask::<1>(t, prev_3) | prev_mask::<2>(t, prev_3);
                err |= (ge_c0 ^ t) | (need_cont ^ cont);
                prev_3 = t;
            }
            cur_off += BLOCK;
        }
        if err != 0 {
            return false;
        }
        *offset = cur_off;
        *prev_input = last_v3;
    }
    true
}

/// Opmask-native 1+4-byte fast tier (e.g. emoji): 0 table lookups, 0 ZMM lane shuffles.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline(never)]
unsafe fn avx512_run_four_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x64; 4],
    prev_input: &mut U8x64,
    prev_clean: bool,
) -> bool {
    const BLOCK: usize = 256;
    let c0 = _mm512_set1_epi8(0xC0u8.cast_signed());
    let f0 = _mm512_set1_epi8(0xF0u8.cast_signed());
    let fc = _mm512_set1_epi8(0xFCu8.cast_signed());
    let x90 = _mm512_set1_epi8(0x90u8.cast_signed());
    let cont_thresh = _mm512_set1_epi8(-64);

    let mut prev_4: __mmask64 =
        if prev_clean { 0 } else { _mm512_cmpeq_epi8_mask(_mm512_and_si512(prev_input.0, fc), f0) };
    let mut prev_f0: __mmask64 =
        if prev_clean { 0 } else { _mm512_cmpeq_epi8_mask(prev_input.0, f0) };

    let mut check_block = |blk: [U8x64; 4]| -> __mmask64 {
        let mut e: __mmask64 = 0;
        for v in blk {
            let l4 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(v.0, fc), f0);
            let ge_c0 = _mm512_cmpge_epu8_mask(v.0, c0);
            let cont = _mm512_cmplt_epi8_mask(v.0, cont_thresh);
            let need_cont = prev_mask::<1>(l4, prev_4)
                | prev_mask::<2>(l4, prev_4)
                | prev_mask::<3>(l4, prev_4);
            let is_f0 = _mm512_cmpeq_epi8_mask(v.0, f0);
            let lt_90 = _mm512_cmplt_epu8_mask(v.0, x90);
            e |= (ge_c0 ^ l4) | (need_cont ^ cont) | (prev_mask::<1>(is_f0, prev_f0) & lt_90);
            prev_4 = l4;
            prev_f0 = is_f0;
        }
        e
    };

    if check_block(first) != 0 {
        return false;
    }
    let mut last_v3 = first[3];
    *offset += BLOCK;
    *prev_input = last_v3;

    // Also probe block 1 before committing to a full 16-block chunk, so emoji streams with
    // interleaved 3-byte BMP symbols (ZWJ, VS16, ✨) fall back without wasting a 4 KiB run.
    if *offset + BLOCK <= len {
        // SAFETY: `*offset + BLOCK <= len`.
        let second = unsafe { load4_64(ptr.add(*offset)) };
        if check_block(second) != 0 {
            return false;
        }
        last_v3 = second[3];
        *offset += BLOCK;
        *prev_input = last_v3;
    }

    while *offset + BLOCK <= len {
        let chunk_start = *offset;
        let chunk_end = chunk_start + RUN_FAST_MASK * BLOCK;
        let mut cur_off = chunk_start;
        let mut err: __mmask64 = 0;
        while cur_off < chunk_end && cur_off + BLOCK <= len {
            // SAFETY: `cur_off + BLOCK <= len`.
            let next = unsafe { load4_64(ptr.add(cur_off)) };
            last_v3 = next[3];
            err |= check_block(next);
            cur_off += BLOCK;
        }
        if err != 0 {
            return false;
        }
        *offset = cur_off;
        *prev_input = last_v3;
    }
    true
}

/// 64-entry VBMI lookup table for UTF-8 lead bytes `0xC0..=0xFF`, indexed by `byte & 0x3F`.
/// Gives the exact Keiser–Lemire `b1` classification in one `vpermb`.
static VBMI_LEAD_64: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        let b = 0xC0 + i;
        t[i] = BYTE_1_HIGH[b >> 4] & BYTE_1_LOW[b & 0xF];
        i += 1;
    }
    t
};

/// 64-entry VBMI lookup table for UTF-8 continuation bytes `0x80..=0xBF`, indexed by
/// `byte & 0x3F`. Gives the exact Keiser–Lemire `BYTE_2_HIGH[byte >> 4]` in one `vpermb`.
static VBMI_CONT_64: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        let b = 0x80 + i;
        t[i] = BYTE_2_HIGH[b >> 4];
        i += 1;
    }
    t
};

/// `vpermi2b` index vector selecting `[prev[63], cur[0], cur[1], ..., cur[62]]`.
static VBMI_PREV1_IDX: [u8; 64] = {
    let mut idx = [0u8; 64];
    idx[0] = 63;
    let mut i = 1usize;
    while i < 64 {
        idx[i] = (64 + i - 1) as u8;
        i += 1;
    }
    idx
};

/// `true` if `avx512vbmi` is available alongside `avx512f` + `avx512bw`.
#[inline(always)]
fn has_avx512vbmi() -> bool {
    #[cfg(target_feature = "avx512vbmi")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx512vbmi"), feature = "std"))]
    {
        std::is_x86_feature_detected!("avx512vbmi")
    }
    #[cfg(all(not(target_feature = "avx512vbmi"), not(feature = "std")))]
    {
        false
    }
}

/// VBMI-accelerated general UTF-8 validator (Intel Ice Lake / Sapphire Rapids / Granite
/// Rapids & AMD EPYC Zen 4 / Zen 5): computes `b1` and `b2` via 64-entry `vpermb` tables
/// (zero nibble shifts or masks), `prev::<1>` via single-instruction `vpermi2b`, and
/// `must_be_cont` via scalar opmask shifts (`shld`), folding `(prev_b1 & b2) ^ must` into
/// one `vpternlogq`.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline(never)]
unsafe fn avx512_run_general_vbmi(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x64; 4],
    prev_input: &mut U8x64,
    prev_clean: bool,
    blocks: usize,
) -> Option<usize> {
    const BLOCK: usize = 256;
    let start = *offset;
    // SAFETY: static 64-byte tables are always valid to read.
    let (lead_tbl, cont_tbl, prev1_idx) = unsafe {
        (
            _mm512_loadu_si512(VBMI_LEAD_64.as_ptr().cast::<__m512i>()),
            _mm512_loadu_si512(VBMI_CONT_64.as_ptr().cast::<__m512i>()),
            _mm512_loadu_si512(VBMI_PREV1_IDX.as_ptr().cast::<__m512i>()),
        )
    };
    let too_long = _mm512_set1_epi8(TOO_LONG.cast_signed());
    let two_conts = _mm512_set1_epi8(TWO_CONTS.cast_signed());
    let too_short = _mm512_set1_epi8(TOO_SHORT.cast_signed());
    let bit_7 = _mm512_set1_epi8(0x80u8.cast_signed());
    let cont_thresh = _mm512_set1_epi8(-64);
    let c0 = _mm512_set1_epi8(0xC0u8.cast_signed());
    let e0 = _mm512_set1_epi8(0xE0u8.cast_signed());
    let f0 = _mm512_set1_epi8(0xF0u8.cast_signed());

    let (mut prev_b1, mut prev_e0, mut prev_f0) = if prev_clean {
        (too_long, 0u64, 0u64)
    } else {
        let pv = prev_input.0;
        let is_cont = _mm512_cmplt_epi8_mask(pv, cont_thresh);
        let ge_c0 = _mm512_cmpge_epu8_mask(pv, c0);
        let base = _mm512_mask_mov_epi8(too_long, is_cont, two_conts);
        let b1 = _mm512_mask_permutexvar_epi8(base, ge_c0, pv, lead_tbl);
        (b1, _mm512_cmpge_epu8_mask(pv, e0), _mm512_cmpge_epu8_mask(pv, f0))
    };

    let mut error = _mm512_setzero_si512();
    let mut step = |v: __m512i| {
        let is_cont = _mm512_cmplt_epi8_mask(v, cont_thresh);
        let ge_c0 = _mm512_cmpge_epu8_mask(v, c0);
        let base = _mm512_mask_mov_epi8(too_long, is_cont, two_conts);
        let b1 = _mm512_mask_permutexvar_epi8(base, ge_c0, v, lead_tbl);
        let pb1 = _mm512_permutex2var_epi8(prev_b1, prev1_idx, b1);
        prev_b1 = b1;

        let b2 = _mm512_mask_permutexvar_epi8(too_short, is_cont, v, cont_tbl);
        let ge_e0 = _mm512_cmpge_epu8_mask(v, e0);
        let ge_f0 = _mm512_cmpge_epu8_mask(v, f0);
        let must_k = prev_mask::<2>(ge_e0, prev_e0) | prev_mask::<3>(ge_f0, prev_f0);
        prev_e0 = ge_e0;
        prev_f0 = ge_f0;

        let must = _mm512_maskz_mov_epi8(must_k, bit_7);
        let ve = _mm512_xor_si512(_mm512_and_si512(pb1, b2), must);
        error = _mm512_or_si512(error, ve);
    };

    for v in first {
        step(v.0);
    }
    let mut last_v3 = first[3];
    let mut cur_off = start + BLOCK;
    let run_end = start + blocks * BLOCK;
    while cur_off < run_end && cur_off + BLOCK <= len {
        // SAFETY: `cur_off + BLOCK <= len`.
        let next = unsafe { load4_64(ptr.add(cur_off)) };
        for v in next {
            step(v.0);
        }
        last_v3 = next[3];
        cur_off += BLOCK;
    }

    if _mm512_test_epi8_mask(error, error) != 0 {
        return Some(start);
    }
    *prev_input = last_v3;
    *offset = cur_off;
    None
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
    if has_avx512vbmi() {
        // SAFETY: `has_avx512vbmi()` confirmed AVX-512VBMI support alongside F+BW.
        return unsafe {
            avx512_run_general_vbmi(ptr, len, offset, first, prev_input, prev_clean, blocks)
        };
    }
    // SAFETY: caller guarantees AVX-512F and AVX-512BW support.
    unsafe { run_general_inline(ptr, len, offset, first, prev_input, prev_clean, blocks) }
}

/// Native 32-bit AVX-512 opmask (`__mmask32`): bit `j` corresponds to UTF-16 lane `j`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x32(pub(crate) __mmask32);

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
    unsafe fn any_surrogate(self) -> bool {
        // SAFETY: see above.
        unsafe {
            let s = _mm512_sub_epi16(self.0, _mm512_set1_epi16(0xD800u16.cast_signed()));
            _mm512_cmplt_epu16_mask(s, _mm512_set1_epi16(0x0800)) != 0
        }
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
    #[inline(always)]
    unsafe fn replace_in_place(self, mask: M16x32, ptr: *mut u16) {
        // Masked store writes only the lone surrogate lanes without rewriting clean lanes.
        // SAFETY: see above.
        unsafe {
            if mask.0 != 0 {
                _mm512_mask_storeu_epi16(
                    ptr.cast::<i16>(),
                    mask.0,
                    _mm512_set1_epi16(-3 /* 0xFFFD */),
                );
            }
        }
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

/// See [`to_well_formed_streaming_into`].
///
/// # Safety
/// The CPU must support AVX-512F and AVX-512BW.
#[cfg(feature = "alloc")]
#[target_feature(enable = "avx512f,avx512bw")]
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_to_well_formed_into(
    bytes: &[u8],
    first_block: usize,
    out: &mut alloc::vec::Vec<u8>,
) {
    // SAFETY: the caller guarantees AVX-512F and AVX-512BW support.
    unsafe { to_well_formed_streaming_into::<U8x64>(bytes, first_block, out) }
}

/// Shuffle indices extracting the 64 odd bytes (high bytes of 64 little-endian `u16` code
/// units) from two 512-bit ZMM vectors in one `vpermt2b` instruction (`avx512vbmi`).
static ODD_BYTES_64: [u8; 64] = {
    let mut a = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        a[i] = (2 * i + 1) as u8;
        i += 1;
    }
    a
};

/// Native 64-bit AVX-512 opmask (`__mmask64`): bit `j` corresponds to UTF-16 lane `j`.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct M16x64(__mmask64);

impl Utf16Mask for M16x64 {
    #[inline(always)]
    unsafe fn none() -> Self {
        Self(0)
    }
    #[inline(always)]
    unsafe fn from_last(last_set: bool) -> Self {
        Self(if last_set { 1u64 << 63 } else { 0 })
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
        Self((self.0 << 1) | (prev.0 >> 63))
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        Self((self.0 >> 1) | (next.0 << 63))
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
        (self.0 >> 63) != 0
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        self.0.trailing_zeros() as usize
    }
}

/// 64 UTF-16 code units (128 bytes) packed via single-instruction AVX-512 VBMI `vpermt2b`,
/// checking 512 units (1 KiB) per clean reduction and operating directly on 64-bit opmasks
/// with zero mask-expansion instructions for replacement.
#[derive(Clone, Copy)]
struct U16x64 {
    lo: __m512i,
    hi: __m512i,
}

impl U16x64 {
    #[inline(always)]
    unsafe fn high_bytes(self) -> __m512i {
        // SAFETY: caller guarantees AVX-512F + AVX-512BW + AVX-512VBMI.
        unsafe {
            let idx = _mm512_loadu_si512(ODD_BYTES_64.as_ptr().cast::<__m512i>());
            _mm512_permutex2var_epi8(self.lo, idx, self.hi)
        }
    }
}

impl Utf16Vector for U16x64 {
    type Mask = M16x64;
    const LANES: usize = 64;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: caller guarantees `ptr` is valid for 64 `u16`s (128 bytes).
        unsafe {
            Self {
                lo: _mm512_loadu_si512(ptr.cast::<__m512i>()),
                hi: _mm512_loadu_si512(ptr.add(32).cast::<__m512i>()),
            }
        }
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: caller guarantees `ptr` is valid for 64 `u16`s (128 bytes).
        unsafe {
            _mm512_storeu_si512(ptr.cast::<__m512i>(), self.lo);
            _mm512_storeu_si512(ptr.add(32).cast::<__m512i>(), self.hi);
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate(self) -> bool {
        // SAFETY: AVX-512F/BW/VBMI guaranteed by caller.
        unsafe {
            let s = _mm512_sub_epi8(self.high_bytes(), _mm512_set1_epi8(0xD8u8.cast_signed()));
            _mm512_cmplt_epu8_mask(s, _mm512_set1_epi8(8)) != 0
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate4(vecs: &[Self; 4]) -> bool {
        // SAFETY: AVX-512F/BW/VBMI guaranteed by caller.
        unsafe {
            let d8 = _mm512_set1_epi8(0xD8u8.cast_signed());
            let s0 = _mm512_sub_epi8(vecs[0].high_bytes(), d8);
            let s1 = _mm512_sub_epi8(vecs[1].high_bytes(), d8);
            let s2 = _mm512_sub_epi8(vecs[2].high_bytes(), d8);
            let s3 = _mm512_sub_epi8(vecs[3].high_bytes(), d8);
            let min = _mm512_min_epu8(_mm512_min_epu8(s0, s1), _mm512_min_epu8(s2, s3));
            _mm512_cmplt_epu8_mask(min, _mm512_set1_epi8(8)) != 0
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate8(ptr: *const u16) -> bool {
        // SAFETY: caller guarantees `ptr` is valid for 512 `u16`s (1,024 bytes).
        unsafe {
            let d8 = _mm512_set1_epi8(0xD8u8.cast_signed());
            let s0 = _mm512_sub_epi8(Self::load(ptr).high_bytes(), d8);
            let s1 = _mm512_sub_epi8(Self::load(ptr.add(64)).high_bytes(), d8);
            let s2 = _mm512_sub_epi8(Self::load(ptr.add(128)).high_bytes(), d8);
            let s3 = _mm512_sub_epi8(Self::load(ptr.add(192)).high_bytes(), d8);
            let s4 = _mm512_sub_epi8(Self::load(ptr.add(256)).high_bytes(), d8);
            let s5 = _mm512_sub_epi8(Self::load(ptr.add(320)).high_bytes(), d8);
            let s6 = _mm512_sub_epi8(Self::load(ptr.add(384)).high_bytes(), d8);
            let s7 = _mm512_sub_epi8(Self::load(ptr.add(448)).high_bytes(), d8);
            let m0 = _mm512_min_epu8(_mm512_min_epu8(s0, s1), _mm512_min_epu8(s2, s3));
            let m1 = _mm512_min_epu8(_mm512_min_epu8(s4, s5), _mm512_min_epu8(s6, s7));
            _mm512_cmplt_epu8_mask(_mm512_min_epu8(m0, m1), _mm512_set1_epi8(8)) != 0
        }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x64, M16x64) {
        // SAFETY: AVX-512F/BW/VBMI guaranteed by caller.
        unsafe {
            let masked =
                _mm512_and_si512(self.high_bytes(), _mm512_set1_epi8(0xFCu8.cast_signed()));
            (
                M16x64(_mm512_cmpeq_epi8_mask(masked, _mm512_set1_epi8(0xD8u8.cast_signed()))),
                M16x64(_mm512_cmpeq_epi8_mask(masked, _mm512_set1_epi8(0xDCu8.cast_signed()))),
            )
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x64) -> Self {
        let lo_mask = mask.0 as __mmask32;
        let hi_mask = (mask.0 >> 32) as __mmask32;
        // SAFETY: AVX-512F/BW guaranteed by caller.
        unsafe {
            let repl = _mm512_set1_epi16(-3 /* 0xFFFD */);
            Self {
                lo: _mm512_mask_mov_epi16(self.lo, lo_mask, repl),
                hi: _mm512_mask_mov_epi16(self.hi, hi_mask, repl),
            }
        }
    }
    #[inline(always)]
    unsafe fn replace_in_place(self, mask: M16x64, ptr: *mut u16) {
        let lo_mask = mask.0 as __mmask32;
        let hi_mask = (mask.0 >> 32) as __mmask32;
        // SAFETY: AVX-512F/BW guaranteed by caller; `ptr` is valid for 64 `u16`s.
        unsafe {
            let repl = _mm512_set1_epi16(-3 /* 0xFFFD */);
            if lo_mask != 0 {
                _mm512_mask_storeu_epi16(ptr.cast::<i16>(), lo_mask, repl);
            }
            if hi_mask != 0 {
                _mm512_mask_storeu_epi16(ptr.add(32).cast::<i16>(), hi_mask, repl);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline(never)]
unsafe fn avx512_utf16_find_lone_vbmi(s: &[u16]) -> Option<usize> {
    // SAFETY: caller guarantees AVX-512F + AVX-512BW + AVX-512VBMI.
    unsafe { find_lone_generic::<U16x64>(s) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline(never)]
unsafe fn avx512_utf16_fix_vbmi<const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: caller guarantees AVX-512F + AVX-512BW + AVX-512VBMI and pointer validity.
    unsafe { fix_generic::<U16x64, IN_PLACE>(src, dst, len, start) }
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
        } else if s.len() >= U16x64::LANES && has_avx512vbmi() {
            avx512_utf16_find_lone_vbmi(s)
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
        } else if rem >= U16x64::LANES && has_avx512vbmi() {
            avx512_utf16_fix_vbmi::<IN_PLACE>(src, dst, len, start);
        } else {
            fix_generic::<U16x32, IN_PLACE>(src, dst, len, start);
        }
    }
}
