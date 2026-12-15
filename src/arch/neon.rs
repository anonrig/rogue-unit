//! AArch64 NEON backend (AWS Graviton, Ampere, Nvidia Grace, Apple Silicon, etc.).
//!
//! NEON is part of the AArch64 baseline, so this backend needs no runtime detection.

#[cfg(feature = "alloc")]
use core::arch::aarch64::vst1q_u8;
#[cfg(target_endian = "big")]
use core::arch::aarch64::vuzp1q_u8;
#[cfg(target_endian = "little")]
use core::arch::aarch64::vuzp2q_u8;
use core::arch::aarch64::{
    uint8x16_t, uint16x8_t, vaddq_u8, vandq_u8, vandq_u16, vbicq_u8, vbicq_u16, vbslq_u16,
    vceqq_u8, vceqq_u16, vcgeq_u8, vcltq_s8, vcltzq_s8, vdupq_n_s8, vdupq_n_u8, vdupq_n_u16,
    veorq_u8, veorq_u16, vextq_u8, vextq_u16, vget_lane_u64, vgetq_lane_u8, vgetq_lane_u16,
    vgetq_lane_u64, vld1q_u8, vld1q_u16, vmaxq_u8, vmaxvq_u8, vminq_u8, vminq_u16, vminvq_u8,
    vminvq_u16, vmovn_u16, vorrq_u8, vorrq_u16, vpaddq_u8, vpmaxq_u32, vqsubq_u8, vqtbl1q_u8,
    vreinterpret_u64_u8, vreinterpretq_s8_u8, vreinterpretq_u8_u16, vreinterpretq_u16_u8,
    vreinterpretq_u32_u8, vreinterpretq_u32_u16, vreinterpretq_u64_u8, vreinterpretq_u64_u32,
    vsetq_lane_u8, vsetq_lane_u16, vshrn_n_u16, vshrq_n_u8, vst1q_u16, vsubq_u8, vsubq_u16,
    vtstq_u8, vzip1q_u8, vzip2q_u8,
};

#[cfg(feature = "alloc")]
use crate::utf8::simd::to_well_formed_streaming_into;
use crate::{
    utf8::simd::{
        BlockKind, CJK_LEAD_TABLE, Utf8Vector, find_error_block, find_error_non_ascii,
        load_short_padded, locate_error_simd, run_four_byte_inline, run_general_inline,
        run_three_byte_inline, run_two_byte_inline,
    },
    utf16::simd::{Utf16Mask, Utf16Vector, find_lone as find_lone_generic, fix as fix_generic},
};

// SAFETY (for every `unsafe` block in this file): this module is only compiled for
// AArch64 targets with NEON enabled, so the NEON intrinsics are always available.
// Pointer arguments are forwarded from callers which guarantee their validity.

/// Shuffle indices for zero-padding a `1..=15`-byte tail from an overlapping 16-byte load:
/// `TAIL_SHUFFLE[16 - rem..32 - rem]` shifts the last `rem` bytes down to `0..rem` and fills
/// `rem..16` with `0x00` (because `vqtbl1q_u8` returns `0` for indices `>= 16`).
static TAIL_SHUFFLE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
];

impl Utf8Vector for uint8x16_t {
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vld1q_u8(ptr) }
    }
    #[cfg(feature = "alloc")]
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see the top of the file.
        unsafe { vst1q_u8(ptr, self) }
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        let rem = len - offset;
        // SAFETY: see the top of the file; `0 < rem < 16`.
        unsafe {
            if len >= 16 {
                let raw = vld1q_u8(ptr.add(len - 16));
                let idx = vld1q_u8(TAIL_SHUFFLE.as_ptr().add(16 - rem));
                vqtbl1q_u8(raw, idx)
            } else {
                let buf = load_short_padded::<16>(ptr.add(offset), rem);
                vld1q_u8(buf.as_ptr())
            }
        }
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vdupq_n_u8(byte) }
    }
    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see the top of the file; `table` is 16 bytes.
        unsafe { vld1q_u8(table.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vorrq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vandq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { veorq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vaddq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vmaxq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vminq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn shr4(self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vshrq_n_u8::<4>(self) }
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vqtbl1q_u8(table, self) }
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe {
            match N {
                1 => vextq_u8::<15>(prev, self),
                2 => vextq_u8::<14>(prev, self),
                3 => vextq_u8::<13>(prev, self),
                _ => unreachable!(),
            }
        }
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vqsubq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn ge(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vcgeq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn eq(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vceqq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn is_cont(self) -> Self {
        // Signed `i8 < -64` is exact for unsigned `0x80..=0xBF`.
        // SAFETY: see the top of the file.
        unsafe { vcltq_s8(vreinterpretq_s8_u8(self), vdupq_n_s8(-64)) }
    }
    #[inline(always)]
    unsafe fn is_cjk_lead(self) -> Self {
        // `vqtbl1q_u8` returns 0 for any index `>= 16`, so `self - 0xE0` naturally isolates
        // `0xE0..=0xEF` and the table masks out `0xE0` and `0xED`.
        // SAFETY: see the top of the file.
        unsafe {
            let tbl = vld1q_u8(CJK_LEAD_TABLE.as_ptr());
            vqtbl1q_u8(tbl, vsubq_u8(self, vdupq_n_u8(0xE0)))
        }
    }
    #[inline(always)]
    unsafe fn must_be_cont(prev2: Self, prev3: Self, _t3: Self, _t4: Self, bit_7: Self) -> Self {
        // Single-cycle `cmhs` runs on all 4 NEON ALU pipes on Apple cores (lower latency
        // than `uqsub`).
        // SAFETY: see the top of the file.
        unsafe {
            vandq_u8(
                vorrq_u8(vcgeq_u8(prev2, vdupq_n_u8(0xE0)), vcgeq_u8(prev3, vdupq_n_u8(0xF0))),
                bit_7,
            )
        }
    }
    #[inline(always)]
    unsafe fn classify_block(v: [Self; 4]) -> BlockKind {
        // SAFETY: see the top of the file.
        let m = unsafe { vmaxvq_u8(vmaxq_u8(vmaxq_u8(v[0], v[1]), vmaxq_u8(v[2], v[3]))) };
        if m < 0x80 {
            BlockKind::Ascii
        } else if m < 0xE0 {
            BlockKind::TwoByte
        } else if m < 0xF0 {
            BlockKind::ThreeByte
        } else {
            BlockKind::General
        }
    }
    #[inline(always)]
    unsafe fn is_ascii(self) -> bool {
        // Pairwise `vpmaxq` + `fmov` avoids the 3-cycle horizontal `umaxv` latency on
        // Apple Silicon and ARM Neoverse servers.
        // SAFETY: see the top of the file.
        unsafe {
            let neg = vcltzq_s8(vreinterpretq_s8_u8(self));
            let pair = vpmaxq_u32(vreinterpretq_u32_u8(neg), vreinterpretq_u32_u8(neg));
            vgetq_lane_u64::<0>(vreinterpretq_u64_u32(pair)) == 0
        }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // `vpmaxq_u32` + `fmov` avoids LLVM's `cmtst.4s + addp.2d` / `umaxv` sequences and
        // prevents mask re-canonicalization (`shl #7; cmlt #0`).
        // SAFETY: see the top of the file.
        unsafe {
            let u = vreinterpretq_u32_u8(self);
            vgetq_lane_u64::<0>(vreinterpretq_u64_u32(vpmaxq_u32(u, u))) != 0
        }
    }
    #[inline(always)]
    unsafe fn any_ge(self, thresh: u8) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vmaxvq_u8(self) >= thresh }
    }
    #[inline(always)]
    unsafe fn any_lt(self, thresh: u8) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vminvq_u8(self) < thresh }
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        // SAFETY: see the top of the file.
        let bits = unsafe {
            let nz = vtstq_u8(self, self);
            let raw =
                vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(nz))));
            #[cfg(target_endian = "little")]
            {
                raw
            }
            #[cfg(target_endian = "big")]
            {
                raw.swap_bytes()
            }
        };
        (bits.trailing_zeros() / 4) as usize
    }
    #[inline(always)]
    unsafe fn dispatch_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
        // SAFETY: see the top of the file.
        unsafe { neon_find_error_non_ascii(ptr, len, offset) }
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
        // SAFETY: see the top of the file.
        unsafe { neon_run_two_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        // SAFETY: see the top of the file.
        unsafe { neon_run_three_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        // SAFETY: see the top of the file.
        unsafe { neon_run_four_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        // SAFETY: see the top of the file.
        unsafe { neon_run_general(ptr, len, offset, first, prev_input, prev_clean, blocks) }
    }
}

#[inline(never)]
unsafe fn neon_find_error_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
    // SAFETY: see the top of the file.
    unsafe { find_error_non_ascii::<uint8x16_t>(ptr, len, offset) }
}

#[inline(never)]
unsafe fn neon_run_two_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [uint8x16_t; 4],
    prev_input: &mut uint8x16_t,
    prev_clean: bool,
) -> bool {
    // SAFETY: see the top of the file.
    unsafe { run_two_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[inline(never)]
unsafe fn neon_run_three_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [uint8x16_t; 4],
    prev_input: &mut uint8x16_t,
    prev_clean: bool,
) -> bool {
    // SAFETY: see the top of the file.
    unsafe { run_three_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[inline(never)]
unsafe fn neon_run_four_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [uint8x16_t; 4],
    prev_input: &mut uint8x16_t,
    prev_clean: bool,
) -> bool {
    // SAFETY: see the top of the file.
    unsafe { run_four_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[inline(never)]
unsafe fn neon_run_general(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [uint8x16_t; 4],
    prev_input: &mut uint8x16_t,
    prev_clean: bool,
    blocks: usize,
) -> Option<usize> {
    // SAFETY: see the top of the file.
    unsafe { run_general_inline(ptr, len, offset, first, prev_input, prev_clean, blocks) }
}

/// 16 UTF-16 code units loaded as two plain `uint16x8_t` vectors (`ldp` / `stp`).
///
/// Classification extracts all 16 high bytes with a single `uzp2.16b`, so every surrogate
/// test runs at 16 code units per 16-byte instruction while stores stay plain `stp` instead
/// of `vst2`.
#[derive(Clone, Copy)]
pub(crate) struct U16x16 {
    lo: uint16x8_t,
    hi: uint16x8_t,
}

impl Utf16Mask for uint8x16_t {
    #[inline(always)]
    unsafe fn none() -> Self {
        // SAFETY: see the top of the file.
        unsafe { vdupq_n_u8(0) }
    }
    #[inline(always)]
    unsafe fn from_last(last_set: bool) -> Self {
        // SAFETY: see the top of the file.
        unsafe {
            let z = vdupq_n_u8(0);
            if last_set { vsetq_lane_u8::<15>(0xFF, z) } else { z }
        }
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vorrq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { veorq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vbicq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vextq_u8::<15>(prev, self) }
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vextq_u8::<1>(self, next) }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe {
            let u = vreinterpretq_u32_u8(self);
            vgetq_lane_u64::<0>(vreinterpretq_u64_u32(vpmaxq_u32(u, u))) != 0
        }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vgetq_lane_u8::<0>(self) != 0 }
    }
    #[inline(always)]
    unsafe fn last_lane_set(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vgetq_lane_u8::<15>(self) != 0 }
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        // Narrow each byte to 4 bits: lane `k` becomes bits `4k..4k + 4` of a `u64`.
        // SAFETY: see the top of the file.
        let bits = unsafe {
            let raw = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(
                vreinterpretq_u16_u8(self),
            )));
            #[cfg(target_endian = "little")]
            {
                raw
            }
            #[cfg(target_endian = "big")]
            {
                raw.swap_bytes()
            }
        };
        (bits.trailing_zeros() / 4) as usize
    }
    #[inline(always)]
    unsafe fn bitmask4(m: [Self; 4]) -> Option<u64> {
        static BIT_MASK: [u8; 16] = [
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20,
            0x40, 0x80,
        ];
        // SAFETY: see the top of the file; `BIT_MASK` is 16 bytes.
        unsafe {
            let bm = vld1q_u8(BIT_MASK.as_ptr());
            let s0 = vpaddq_u8(vandq_u8(m[0], bm), vandq_u8(m[1], bm));
            let s1 = vpaddq_u8(vandq_u8(m[2], bm), vandq_u8(m[3], bm));
            let s = vpaddq_u8(s0, s1);
            let s = vpaddq_u8(s, s);
            let raw = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(s));
            #[cfg(target_endian = "little")]
            {
                Some(raw)
            }
            #[cfg(target_endian = "big")]
            {
                Some(raw.swap_bytes())
            }
        }
    }
}

impl U16x16 {
    /// The 16 high bytes of the 16 native-endian code units, packed with one `uzp2`/`uzp1`.
    #[inline(always)]
    unsafe fn high_bytes(self) -> uint8x16_t {
        // SAFETY: see the top of the file.
        #[cfg(target_endian = "little")]
        unsafe {
            vuzp2q_u8(vreinterpretq_u8_u16(self.lo), vreinterpretq_u8_u16(self.hi))
        }
        #[cfg(target_endian = "big")]
        unsafe {
            vuzp1q_u8(vreinterpretq_u8_u16(self.lo), vreinterpretq_u8_u16(self.hi))
        }
    }
}

impl Utf16Vector for U16x16 {
    type Mask = uint8x16_t;
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see the top of the file; 16 `u16`s are 32 bytes.
        unsafe { Self { lo: vld1q_u16(ptr), hi: vld1q_u16(ptr.add(8)) } }
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see the top of the file; 16 `u16`s are 32 bytes.
        unsafe {
            vst1q_u16(ptr, self.lo);
            vst1q_u16(ptr.add(8), self.hi);
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vminvq_u8(vsubq_u8(self.high_bytes(), vdupq_n_u8(0xD8))) < 8 }
    }
    #[inline(always)]
    unsafe fn any_surrogate4(vecs: &[Self; 4]) -> bool {
        // Surrogates have high byte in `0xD8..=0xDF`, which wraps to `0..=7` after `- 0xD8`.
        // SAFETY: see the top of the file.
        unsafe {
            let d8 = vdupq_n_u8(0xD8);
            let s0 = vsubq_u8(vecs[0].high_bytes(), d8);
            let s1 = vsubq_u8(vecs[1].high_bytes(), d8);
            let s2 = vsubq_u8(vecs[2].high_bytes(), d8);
            let s3 = vsubq_u8(vecs[3].high_bytes(), d8);
            vminvq_u8(vminq_u8(vminq_u8(s0, s1), vminq_u8(s2, s3))) < 8
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate8(ptr: *const u16) -> bool {
        // SAFETY: see the top of the file; `ptr` is valid for 128 `u16`s (256 bytes).
        unsafe {
            let d8 = vdupq_n_u8(0xD8);
            let h0 = vsubq_u8(Self::load(ptr).high_bytes(), d8);
            let h1 = vsubq_u8(Self::load(ptr.add(16)).high_bytes(), d8);
            let h2 = vsubq_u8(Self::load(ptr.add(32)).high_bytes(), d8);
            let h3 = vsubq_u8(Self::load(ptr.add(48)).high_bytes(), d8);
            let h4 = vsubq_u8(Self::load(ptr.add(64)).high_bytes(), d8);
            let h5 = vsubq_u8(Self::load(ptr.add(80)).high_bytes(), d8);
            let h6 = vsubq_u8(Self::load(ptr.add(96)).high_bytes(), d8);
            let h7 = vsubq_u8(Self::load(ptr.add(112)).high_bytes(), d8);
            let m0 = vminq_u8(vminq_u8(h0, h1), vminq_u8(h2, h3));
            let m1 = vminq_u8(vminq_u8(h4, h5), vminq_u8(h6, h7));
            vminvq_u8(vminq_u8(m0, m1)) < 8
        }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (uint8x16_t, uint8x16_t) {
        // SAFETY: see the top of the file.
        unsafe {
            let masked = vandq_u8(self.high_bytes(), vdupq_n_u8(0xFC));
            (vceqq_u8(masked, vdupq_n_u8(0xD8)), vceqq_u8(masked, vdupq_n_u8(0xDC)))
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: uint8x16_t) -> Self {
        // Explicit `bic` + `bic #2` + `orr` replaces set lanes (`0xFFFF`) with `0xFFFD`
        // (`!2`) without triggering LLVM's `vbslq_u16` mask-canonicalization (`shl #7; cmlt #0`).
        // SAFETY: see the top of the file.
        unsafe {
            let two = vdupq_n_u16(2);
            let mask_lo = vreinterpretq_u16_u8(vzip1q_u8(mask, mask));
            let mask_hi = vreinterpretq_u16_u8(vzip2q_u8(mask, mask));
            let lo = vorrq_u16(vbicq_u16(self.lo, mask_lo), vbicq_u16(mask_lo, two));
            let hi = vorrq_u16(vbicq_u16(self.hi, mask_hi), vbicq_u16(mask_hi, two));
            Self { lo, hi }
        }
    }
}

/// 8 UTF-16 code units in 16-bit lanes, used for short inputs (8 to 15 code units).
#[derive(Clone, Copy)]
pub(crate) struct U16x8(uint16x8_t);

impl Utf16Mask for uint16x8_t {
    #[inline(always)]
    unsafe fn none() -> Self {
        // SAFETY: see the top of the file.
        unsafe { vdupq_n_u16(0) }
    }
    #[inline(always)]
    unsafe fn from_last(last_set: bool) -> Self {
        // SAFETY: see the top of the file.
        unsafe {
            let z = vdupq_n_u16(0);
            if last_set { vsetq_lane_u16::<7>(0xFFFF, z) } else { z }
        }
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vorrq_u16(self, other) }
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { veorq_u16(self, other) }
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vbicq_u16(self, other) }
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vextq_u16::<7>(prev, self) }
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vextq_u16::<1>(self, next) }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe {
            let u = vreinterpretq_u32_u16(self);
            vgetq_lane_u64::<0>(vreinterpretq_u64_u32(vpmaxq_u32(u, u))) != 0
        }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vgetq_lane_u16::<0>(self) != 0 }
    }
    #[inline(always)]
    unsafe fn last_lane_set(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vgetq_lane_u16::<7>(self) != 0 }
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        // Narrow each 16-bit lane to 8 bits: lane `k` becomes byte `k` of a `u64`.
        // SAFETY: see the top of the file.
        let bits = unsafe {
            let raw = vget_lane_u64::<0>(vreinterpret_u64_u8(vmovn_u16(self)));
            #[cfg(target_endian = "little")]
            {
                raw
            }
            #[cfg(target_endian = "big")]
            {
                raw.swap_bytes()
            }
        };
        (bits.trailing_zeros() / 8) as usize
    }
}

impl Utf16Vector for U16x8 {
    type Mask = uint16x8_t;
    const LANES: usize = 8;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see the top of the file.
        Self(unsafe { vld1q_u16(ptr) })
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see the top of the file.
        unsafe { vst1q_u16(ptr, self.0) }
    }
    #[inline(always)]
    unsafe fn any_surrogate(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vminvq_u16(vsubq_u16(self.0, vdupq_n_u16(0xD800))) < 0x0800 }
    }
    #[inline(always)]
    unsafe fn any_surrogate4(vecs: &[Self; 4]) -> bool {
        // SAFETY: see the top of the file.
        unsafe {
            let d800 = vdupq_n_u16(0xD800);
            let s0 = vsubq_u16(vecs[0].0, d800);
            let s1 = vsubq_u16(vecs[1].0, d800);
            let s2 = vsubq_u16(vecs[2].0, d800);
            let s3 = vsubq_u16(vecs[3].0, d800);
            vminvq_u16(vminq_u16(vminq_u16(s0, s1), vminq_u16(s2, s3))) < 0x0800
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate8(ptr: *const u16) -> bool {
        // SAFETY: see the top of the file.
        unsafe {
            let d800 = vdupq_n_u16(0xD800);
            let s0 = vsubq_u16(vld1q_u16(ptr), d800);
            let s1 = vsubq_u16(vld1q_u16(ptr.add(8)), d800);
            let s2 = vsubq_u16(vld1q_u16(ptr.add(16)), d800);
            let s3 = vsubq_u16(vld1q_u16(ptr.add(24)), d800);
            let s4 = vsubq_u16(vld1q_u16(ptr.add(32)), d800);
            let s5 = vsubq_u16(vld1q_u16(ptr.add(40)), d800);
            let s6 = vsubq_u16(vld1q_u16(ptr.add(48)), d800);
            let s7 = vsubq_u16(vld1q_u16(ptr.add(56)), d800);
            let m0 = vminq_u16(vminq_u16(s0, s1), vminq_u16(s2, s3));
            let m1 = vminq_u16(vminq_u16(s4, s5), vminq_u16(s6, s7));
            vminvq_u16(vminq_u16(m0, m1)) < 0x0800
        }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (uint16x8_t, uint16x8_t) {
        // SAFETY: see the top of the file.
        unsafe {
            let masked = vandq_u16(self.0, vdupq_n_u16(0xFC00));
            (vceqq_u16(masked, vdupq_n_u16(0xD800)), vceqq_u16(masked, vdupq_n_u16(0xDC00)))
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: uint16x8_t) -> Self {
        // SAFETY: see the top of the file.
        Self(unsafe { vbslq_u16(mask, vdupq_n_u16(0xFFFD), self.0) })
    }
}

/// See [`find_error_block`].
#[inline]
pub(crate) fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: see the top of the file.
    unsafe { find_error_block::<uint8x16_t>(bytes) }
}

/// See [`locate_error_simd`].
#[cold]
#[inline(never)]
pub(crate) fn utf8_locate_error(bytes: &[u8], block: usize) -> crate::Utf8Error {
    // SAFETY: see the top of the file.
    unsafe { locate_error_simd::<uint8x16_t>(bytes, block) }
}

/// See [`to_well_formed_streaming_into`].
#[cfg(feature = "alloc")]
#[cold]
#[inline(never)]
pub(crate) fn utf8_to_well_formed_into(
    bytes: &[u8],
    first_block: usize,
    out: &mut alloc::vec::Vec<u8>,
) {
    // SAFETY: see the top of the file.
    unsafe { to_well_formed_streaming_into::<uint8x16_t>(bytes, first_block, out) }
}

/// See [`find_lone_generic`].
#[inline]
pub(crate) fn utf16_find_lone(s: &[u16]) -> Option<usize> {
    // SAFETY: see the top of the file.
    unsafe {
        if s.len() < U16x16::LANES {
            find_lone_generic::<U16x8>(s)
        } else {
            find_lone_generic::<U16x16>(s)
        }
    }
}

/// See [`fix_generic`].
///
/// # Safety
/// Same as [`fix_generic`], minus the CPU requirement.
#[inline]
pub(crate) unsafe fn utf16_fix<const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: forwarded from the caller; see the top of the file for the CPU requirement.
    unsafe {
        if len - start < U16x16::LANES {
            fix_generic::<U16x8, IN_PLACE>(src, dst, len, start);
        } else {
            fix_generic::<U16x16, IN_PLACE>(src, dst, len, start);
        }
    }
}
