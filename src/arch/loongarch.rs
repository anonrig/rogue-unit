//! `loongarch64` LSX (128-bit SIMD) backend.
//!
//! Uses `core::arch::loongarch64` LSX intrinsics (stabilizing in Rust 1.101 via
//! `stdarch_loongarch_simd`), enabled via the opt-in `loongarch-simd` Cargo feature so
//! MSRV 1.89 stays unbroken.
//!
//! UTF-8 uses hardware `vshuf.b` for 16-byte table lookups and `vmskltz.b` for fast ASCII
//! bitmasks. UTF-16 packs 16 high bytes per vector with a single `vpickod.b` instruction
//! (the `loongarch64` equivalent of AArch64 NEON `uzp2.16b`), classifying 16 code units per
//! 128-bit instruction.

#![allow(clippy::incompatible_msrv, reason = "opt-in loongarch-simd feature targets Rust 1.101+")]

use core::arch::loongarch64::{
    lsx_vadd_b, lsx_vand_v, lsx_vandn_v, lsx_vbitsel_v, lsx_vbsll_v, lsx_vbsrl_v, lsx_vilvh_b,
    lsx_vilvl_b, lsx_vinsgr2vr_b, lsx_vld, lsx_vmax_bu, lsx_vmin_bu, lsx_vmskltz_b, lsx_vor_v,
    lsx_vpickod_b, lsx_vpickve2gr_bu, lsx_vpickve2gr_wu, lsx_vreplgr2vr_b, lsx_vreplgr2vr_h,
    lsx_vseq_b, lsx_vshuf_b, lsx_vslt_b, lsx_vslt_bu, lsx_vsrli_b, lsx_vssub_bu, lsx_vst,
    lsx_vsub_b, lsx_vxor_v, m128i,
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

// SAFETY (for every `unsafe` block in the trait impls): the trait methods' contracts
// require the CPU to support LSX, and only the `#[target_feature(enable = "lsx")]`
// functions call them. Pointer arguments are forwarded from callers which guarantee their
// validity.

/// Shuffle indices for zero-padding a `1..=15`-byte tail from an overlapping 16-byte load:
/// `lsx_vshuf_b(zero, raw, idx)` selects `raw[i]` for `0..16` and `zero[0] = 0` for `16`,
/// working identically on both LA64 v1.0 and v1.1 (without relying on out-of-range zeroing).
static TAIL_SHUFFLE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16,
];

/// `m128i` holding 16 bytes, for UTF-8 under `loongarch64` LSX.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x16(m128i);

/// 16 UTF-16 code units loaded as two `m128i` vectors (`lo` = units `0..8`, `hi` = `8..16`).
#[derive(Clone, Copy)]
pub(crate) struct U16x16 {
    lo: m128i,
    hi: m128i,
}

/// 16-bit mask of sign bits across 16 bytes (`vmskltz.b` + extract low 32 bits).
#[inline(always)]
unsafe fn movemask_b(v: m128i) -> u32 {
    // SAFETY: caller guarantees LSX support.
    unsafe { lsx_vpickve2gr_wu::<0>(lsx_vmskltz_b(v)) & 0xFFFF }
}

/// `true` if any byte in `v` is non-zero.
#[inline(always)]
unsafe fn any_nonzero(v: m128i) -> bool {
    // SAFETY: caller guarantees LSX support.
    unsafe {
        let z = lsx_vreplgr2vr_b(0);
        movemask_b(lsx_vseq_b(v, z)) != 0xFFFF
    }
}

impl Utf8Vector for U8x16 {
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vld::<0>(ptr.cast::<i8>()) })
    }
    #[cfg(feature = "alloc")]
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see above.
        unsafe { lsx_vst::<0>(self.0, ptr.cast::<i8>()) }
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        let rem = len - offset;
        // SAFETY: see above; `0 < rem < 16`.
        unsafe {
            if len >= 16 {
                let raw = lsx_vld::<0>(ptr.add(len - 16).cast::<i8>());
                let idx = lsx_vld::<0>(TAIL_SHUFFLE.as_ptr().add(16 - rem).cast::<i8>());
                let zero = lsx_vreplgr2vr_b(0);
                Self(lsx_vshuf_b(zero, raw, idx))
            } else {
                let buf = load_short_padded::<16>(ptr.add(offset), rem);
                Self(lsx_vld::<0>(buf.as_ptr().cast::<i8>()))
            }
        }
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vreplgr2vr_b(i32::from(byte.cast_signed())) })
    }
    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see above; `table` is 16 bytes.
        Self(unsafe { lsx_vld::<0>(table.as_ptr().cast::<i8>()) })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vor_v(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vand_v(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vxor_v(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vadd_b(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vmax_bu(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vmin_bu(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn shr4(self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vsrli_b::<4>(self.0) })
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // `lsx_vshuf_b(hi, lo, idx)` picks from `lo` for `idx in 0..16`, `hi` for `16..32`,
        // and `0` for `idx >= 32`.
        // SAFETY: see above.
        Self(unsafe { lsx_vshuf_b(lsx_vreplgr2vr_b(0), table.0, self.0) })
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe {
            match N {
                1 => lsx_vor_v(lsx_vbsll_v::<1>(self.0), lsx_vbsrl_v::<15>(prev.0)),
                2 => lsx_vor_v(lsx_vbsll_v::<2>(self.0), lsx_vbsrl_v::<14>(prev.0)),
                3 => lsx_vor_v(lsx_vbsll_v::<3>(self.0), lsx_vbsrl_v::<13>(prev.0)),
                _ => unreachable!(),
            }
        })
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vssub_bu(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn ge(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vseq_b(lsx_vmax_bu(self.0, other.0), self.0) })
    }
    #[inline(always)]
    unsafe fn eq(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vseq_b(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn is_cont(self) -> Self {
        // Signed `self < -64` is exact for unsigned `0x80..=0xBF`.
        // SAFETY: see above.
        Self(unsafe { lsx_vslt_b(self.0, lsx_vreplgr2vr_b(-64)) })
    }
    #[inline(always)]
    unsafe fn is_cjk_lead(self) -> Self {
        // Mask with `(self & 0xF0) == 0xE0` so this is exact on both LA64 v1.0 (`idx & 0x1F`)
        // and LA64 v1.1 (`idx >= 64 -> 0`).
        // SAFETY: see above.
        unsafe {
            let is_e = lsx_vseq_b(lsx_vand_v(self.0, Self::splat(0xF0).0), Self::splat(0xE0).0);
            let tbl = Self::table(&CJK_LEAD_TABLE);
            let idx = lsx_vsub_b(self.0, Self::splat(0xE0).0);
            Self(lsx_vand_v(is_e, lsx_vshuf_b(lsx_vreplgr2vr_b(0), tbl.0, idx)))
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
        unsafe { movemask_b(self.0) == 0 }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { any_nonzero(self.0) }
    }
    #[inline(always)]
    unsafe fn any_ge(self, thresh: u8) -> bool {
        // SAFETY: see above.
        unsafe {
            let t = Self::splat(thresh);
            movemask_b(lsx_vslt_bu(self.0, t.0)) != 0xFFFF
        }
    }
    #[inline(always)]
    unsafe fn any_lt(self, thresh: u8) -> bool {
        // SAFETY: see above.
        unsafe {
            let t = Self::splat(thresh);
            movemask_b(lsx_vslt_bu(self.0, t.0)) != 0
        }
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        // SAFETY: see above.
        let eq_zero = unsafe { movemask_b(lsx_vseq_b(self.0, lsx_vreplgr2vr_b(0))) };
        (!eq_zero).trailing_zeros() as usize
    }
    #[inline(always)]
    unsafe fn dispatch_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
        // SAFETY: see above.
        unsafe { lsx_find_error_non_ascii(ptr, len, offset) }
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
        unsafe { lsx_run_two_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        unsafe { lsx_run_three_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        unsafe { lsx_run_four_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        unsafe { lsx_run_general(ptr, len, offset, first, prev_input, prev_clean, blocks) }
    }
}

#[target_feature(enable = "lsx")]
#[inline(never)]
unsafe fn lsx_find_error_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
    // SAFETY: caller guarantees LSX support.
    unsafe { find_error_non_ascii::<U8x16>(ptr, len, offset) }
}

#[target_feature(enable = "lsx")]
#[inline(never)]
unsafe fn lsx_run_two_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x16; 4],
    prev_input: &mut U8x16,
    prev_clean: bool,
) -> bool {
    // SAFETY: caller guarantees LSX support.
    unsafe { run_two_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[target_feature(enable = "lsx")]
#[inline(never)]
unsafe fn lsx_run_three_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x16; 4],
    prev_input: &mut U8x16,
    prev_clean: bool,
) -> bool {
    // SAFETY: caller guarantees LSX support.
    unsafe { run_three_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[target_feature(enable = "lsx")]
#[inline(never)]
unsafe fn lsx_run_four_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x16; 4],
    prev_input: &mut U8x16,
    prev_clean: bool,
) -> bool {
    // SAFETY: caller guarantees LSX support.
    unsafe { run_four_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[target_feature(enable = "lsx")]
#[inline(never)]
unsafe fn lsx_run_general(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x16; 4],
    prev_input: &mut U8x16,
    prev_clean: bool,
    blocks: usize,
) -> Option<usize> {
    // SAFETY: caller guarantees LSX support.
    unsafe { run_general_inline(ptr, len, offset, first, prev_input, prev_clean, blocks) }
}

/// A 16-lane UTF-16 mask: one byte (`0x00` or `0xFF`) per code unit.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x16(pub(crate) m128i);

impl Utf16Mask for M16x16 {
    #[inline(always)]
    unsafe fn none() -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vreplgr2vr_b(0) })
    }
    #[inline(always)]
    unsafe fn from_last(last_set: bool) -> Self {
        // SAFETY: see above.
        Self(unsafe {
            let z = lsx_vreplgr2vr_b(0);
            if last_set { lsx_vinsgr2vr_b::<15>(z, -1) } else { z }
        })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vor_v(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vxor_v(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        // `lsx_vandn_v(a, b)` is `(!a) & b`.
        // SAFETY: see above.
        Self(unsafe { lsx_vandn_v(other.0, self.0) })
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vor_v(lsx_vbsll_v::<1>(self.0), lsx_vbsrl_v::<15>(prev.0)) })
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vor_v(lsx_vbsrl_v::<1>(self.0), lsx_vbsll_v::<15>(next.0)) })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { movemask_b(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see above.
        unsafe { lsx_vpickve2gr_bu::<0>(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn last_lane_set(self) -> bool {
        // SAFETY: see above.
        unsafe { lsx_vpickve2gr_bu::<15>(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        // SAFETY: see above.
        unsafe { movemask_b(self.0) }.trailing_zeros() as usize
    }
    #[inline(always)]
    unsafe fn bitmask4(m: [Self; 4]) -> Option<u64> {
        // SAFETY: see above.
        unsafe {
            let b0 = u64::from(movemask_b(m[0].0));
            let b1 = u64::from(movemask_b(m[1].0));
            let b2 = u64::from(movemask_b(m[2].0));
            let b3 = u64::from(movemask_b(m[3].0));
            Some(b0 | (b1 << 16) | (b2 << 32) | (b3 << 48))
        }
    }
}

impl U16x16 {
    /// Pack the 16 high bytes of 16 little-endian UTF-16 code units with one `vpickod.b`.
    /// Note `lsx_vpickod_b(hi, lo)` places `lo`'s odd bytes in lanes `0..8` and `hi`'s odd
    /// bytes in lanes `8..16`.
    #[inline(always)]
    unsafe fn high_bytes(self) -> m128i {
        // SAFETY: see above.
        unsafe { lsx_vpickod_b(self.hi, self.lo) }
    }
}

impl Utf16Vector for U16x16 {
    type Mask = M16x16;
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see above; `ptr` is valid for 16 `u16`s (32 bytes).
        unsafe {
            Self { lo: lsx_vld::<0>(ptr.cast::<i8>()), hi: lsx_vld::<0>(ptr.add(8).cast::<i8>()) }
        }
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see above; `ptr` is valid for 16 `u16`s (32 bytes).
        unsafe {
            lsx_vst::<0>(self.lo, ptr.cast::<i8>());
            lsx_vst::<0>(self.hi, ptr.add(8).cast::<i8>());
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate(self) -> bool {
        // SAFETY: see above.
        unsafe {
            let d8 = lsx_vreplgr2vr_b(i32::from(0xD8u8.cast_signed()));
            let s = lsx_vsub_b(self.high_bytes(), d8);
            movemask_b(lsx_vslt_bu(s, lsx_vreplgr2vr_b(8))) != 0
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate4(vecs: &[Self; 4]) -> bool {
        // SAFETY: see above.
        unsafe {
            let d8 = lsx_vreplgr2vr_b(i32::from(0xD8u8.cast_signed()));
            let s0 = lsx_vsub_b(vecs[0].high_bytes(), d8);
            let s1 = lsx_vsub_b(vecs[1].high_bytes(), d8);
            let s2 = lsx_vsub_b(vecs[2].high_bytes(), d8);
            let s3 = lsx_vsub_b(vecs[3].high_bytes(), d8);
            let min = lsx_vmin_bu(lsx_vmin_bu(s0, s1), lsx_vmin_bu(s2, s3));
            movemask_b(lsx_vslt_bu(min, lsx_vreplgr2vr_b(8))) != 0
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate8(ptr: *const u16) -> bool {
        // SAFETY: see above; `ptr` is valid for 128 `u16`s (256 bytes).
        unsafe {
            let d8 = lsx_vreplgr2vr_b(i32::from(0xD8u8.cast_signed()));
            let s0 = lsx_vsub_b(Self::load(ptr).high_bytes(), d8);
            let s1 = lsx_vsub_b(Self::load(ptr.add(16)).high_bytes(), d8);
            let s2 = lsx_vsub_b(Self::load(ptr.add(32)).high_bytes(), d8);
            let s3 = lsx_vsub_b(Self::load(ptr.add(48)).high_bytes(), d8);
            let s4 = lsx_vsub_b(Self::load(ptr.add(64)).high_bytes(), d8);
            let s5 = lsx_vsub_b(Self::load(ptr.add(80)).high_bytes(), d8);
            let s6 = lsx_vsub_b(Self::load(ptr.add(96)).high_bytes(), d8);
            let s7 = lsx_vsub_b(Self::load(ptr.add(112)).high_bytes(), d8);
            let m0 = lsx_vmin_bu(lsx_vmin_bu(s0, s1), lsx_vmin_bu(s2, s3));
            let m1 = lsx_vmin_bu(lsx_vmin_bu(s4, s5), lsx_vmin_bu(s6, s7));
            movemask_b(lsx_vslt_bu(lsx_vmin_bu(m0, m1), lsx_vreplgr2vr_b(8))) != 0
        }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x16, M16x16) {
        // SAFETY: see above.
        unsafe {
            let fc = lsx_vreplgr2vr_b(i32::from(0xFCu8.cast_signed()));
            let d8 = lsx_vreplgr2vr_b(i32::from(0xD8u8.cast_signed()));
            let dc = lsx_vreplgr2vr_b(i32::from(0xDCu8.cast_signed()));
            let masked = lsx_vand_v(self.high_bytes(), fc);
            (M16x16(lsx_vseq_b(masked, d8)), M16x16(lsx_vseq_b(masked, dc)))
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x16) -> Self {
        // `lsx_vbitsel_v(a, b, c)` selects `b` where `c == 1` and `a` where `c == 0`.
        // SAFETY: see above.
        unsafe {
            let repl = lsx_vreplgr2vr_h(-3 /* 0xFFFD */);
            let lo_m = lsx_vilvl_b(mask.0, mask.0);
            let hi_m = lsx_vilvh_b(mask.0, mask.0);
            Self { lo: lsx_vbitsel_v(self.lo, repl, lo_m), hi: lsx_vbitsel_v(self.hi, repl, hi_m) }
        }
    }
}

/// `true` if `loongarch64` LSX is available at compile time or run time.
#[inline(always)]
pub(crate) fn has_lsx() -> bool {
    #[cfg(target_feature = "lsx")]
    {
        true
    }
    #[cfg(all(not(target_feature = "lsx"), target_os = "linux", feature = "std"))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        static CACHED: AtomicU8 = AtomicU8::new(0);
        match CACHED.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                unsafe extern "C" {
                    fn getauxval(kind: usize) -> usize;
                }
                const AT_HWCAP: usize = 16;
                const HWCAP_LOONGARCH_LSX: usize = 1 << 4;
                // SAFETY: `getauxval` is provided by glibc and musl on Linux and never faults.
                let supported = (unsafe { getauxval(AT_HWCAP) } & HWCAP_LOONGARCH_LSX) != 0;
                CACHED.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
                supported
            }
        }
    }
    #[cfg(all(not(target_feature = "lsx"), not(all(target_os = "linux", feature = "std"))))]
    {
        false
    }
}

/// See [`find_error_block`].
///
/// # Safety
/// The CPU must support LSX.
#[target_feature(enable = "lsx")]
pub(crate) unsafe fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: the caller guarantees LSX support.
    unsafe { find_error_block::<U8x16>(bytes) }
}

/// See [`locate_error_simd`].
///
/// # Safety
/// The CPU must support LSX.
#[target_feature(enable = "lsx")]
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_locate_error(bytes: &[u8], block: usize) -> crate::Utf8Error {
    // SAFETY: the caller guarantees LSX support.
    unsafe { locate_error_simd::<U8x16>(bytes, block) }
}

/// See [`to_well_formed_streaming_into`].
///
/// # Safety
/// The CPU must support LSX.
#[cfg(feature = "alloc")]
#[target_feature(enable = "lsx")]
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_to_well_formed_into(
    bytes: &[u8],
    first_block: usize,
    out: &mut alloc::vec::Vec<u8>,
) {
    // SAFETY: the caller guarantees LSX support.
    unsafe { to_well_formed_streaming_into::<U8x16>(bytes, first_block, out) }
}

/// See [`find_lone_generic`].
///
/// # Safety
/// The CPU must support LSX.
#[target_feature(enable = "lsx")]
pub(crate) unsafe fn utf16_find_lone(s: &[u16]) -> Option<usize> {
    // SAFETY: the caller guarantees LSX support.
    unsafe { find_lone_generic::<U16x16>(s) }
}

/// See [`fix_generic`].
///
/// # Safety
/// Same as [`fix_generic`]; the CPU must support LSX.
#[target_feature(enable = "lsx")]
pub(crate) unsafe fn utf16_fix<const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: forwarded from the caller.
    unsafe { fix_generic::<U16x16, IN_PLACE>(src, dst, len, start) }
}
