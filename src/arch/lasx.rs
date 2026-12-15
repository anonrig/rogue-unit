//! `loongarch64` LASX (256-bit SIMD) backend.
//!
//! Doubles vector width over LSX (32 bytes / vector for UTF-8, 32 code units / vector for
//! UTF-16 via `xvpickod.b`), enabled via the opt-in `loongarch-simd` Cargo feature
//! (Rust 1.101+). Selected at compile time with `-C target-feature=+lasx` or detected at
//! run time on Linux via `getauxval(AT_HWCAP)` bit 5 (`HWCAP_LOONGARCH_LASX`).

#![allow(clippy::incompatible_msrv, reason = "opt-in loongarch-simd feature targets Rust 1.101+")]

use core::arch::loongarch64::{
    lasx_xvadd_b, lasx_xvand_v, lasx_xvandn_v, lasx_xvbitsel_v, lasx_xvbsll_v, lasx_xvbsrl_v,
    lasx_xvilvh_b, lasx_xvilvl_b, lasx_xvinsgr2vr_w, lasx_xvld, lasx_xvmax_bu, lasx_xvmin_bu,
    lasx_xvmskltz_b, lasx_xvor_v, lasx_xvpermi_q, lasx_xvpickod_b, lasx_xvpickve2gr_wu,
    lasx_xvreplgr2vr_b, lasx_xvreplgr2vr_h, lasx_xvseq_b, lasx_xvshuf_b, lasx_xvslt_b,
    lasx_xvslt_bu, lasx_xvsrli_b, lasx_xvssub_bu, lasx_xvst, lasx_xvsub_b, lasx_xvxor_v, m256i,
};

#[cfg(feature = "alloc")]
use crate::utf8::simd::to_well_formed_streaming_into;
use crate::{
    arch::loongarch as lsx,
    utf8::simd::{
        BlockKind, CJK_LEAD_TABLE, Utf8Vector, find_error_block, find_error_non_ascii,
        load_short_padded, locate_error_simd, run_four_byte_inline, run_general_inline,
        run_three_byte_inline, run_two_byte_inline,
    },
    utf16::simd::{Utf16Mask, Utf16Vector, find_lone as find_lone_generic, fix as fix_generic},
};

// SAFETY (for every `unsafe` block in the trait impls): the trait methods' contracts
// require the CPU to support LASX (which implies LSX), and only the
// `#[target_feature(enable = "lasx")]` functions call them. Pointer arguments are
// forwarded from callers which guarantee their validity.

/// `m256i` holding 32 bytes, for UTF-8 under `loongarch64` LASX.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x32(m256i);

/// 32 UTF-16 code units (64 bytes) loaded as two `m256i` vectors.
#[derive(Clone, Copy)]
pub(crate) struct U16x32 {
    lo: m256i,
    hi: m256i,
}

/// 32-bit sign-bit mask across all 32 bytes (`xvmskltz.b` stores lane 0's 16 bits in word 0
/// and lane 1's 16 bits in word 4).
#[inline(always)]
unsafe fn movemask_b(v: m256i) -> u32 {
    // SAFETY: caller guarantees LASX support.
    unsafe {
        let m = lasx_xvmskltz_b(v);
        let lo = lasx_xvpickve2gr_wu::<0>(m) & 0xFFFF;
        let hi = lasx_xvpickve2gr_wu::<4>(m) & 0xFFFF;
        lo | (hi << 16)
    }
}

/// `true` if any of the 32 bytes in `v` is non-zero.
#[inline(always)]
unsafe fn any_nonzero(v: m256i) -> bool {
    // SAFETY: caller guarantees LASX support.
    unsafe {
        let z = lasx_xvreplgr2vr_b(0);
        movemask_b(lasx_xvseq_b(v, z)) != u32::MAX
    }
}

impl Utf8Vector for U8x32 {
    const LANES: usize = 32;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvld::<0>(ptr.cast::<i8>()) })
    }
    #[cfg(feature = "alloc")]
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see above.
        unsafe { lasx_xvst::<0>(self.0, ptr.cast::<i8>()) }
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        let rem = len - offset;
        // SAFETY: see above; `0 < rem < 32`.
        unsafe {
            let buf = load_short_padded::<32>(ptr.add(offset), rem);
            Self(lasx_xvld::<0>(buf.as_ptr().cast::<i8>()))
        }
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvreplgr2vr_b(i32::from(byte.cast_signed())) })
    }
    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        let mut doubled = [0u8; 32];
        doubled[..16].copy_from_slice(table);
        doubled[16..].copy_from_slice(table);
        // SAFETY: see above; `doubled` is 32 bytes.
        Self(unsafe { lasx_xvld::<0>(doubled.as_ptr().cast::<i8>()) })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvor_v(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvand_v(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvxor_v(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvadd_b(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvmax_bu(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvmin_bu(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn shr4(self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvsrli_b::<4>(self.0) })
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // SAFETY: see above; `self` bytes are `< 16`.
        Self(unsafe { lasx_xvshuf_b(lasx_xvreplgr2vr_b(0), table.0, self.0) })
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        // `xvpermi.q 0x21(self, prev)` forms `[prev_hi, self_lo]` across the 128-bit lanes.
        // SAFETY: see above.
        Self(unsafe {
            let bridge = lasx_xvpermi_q::<0x21>(self.0, prev.0);
            match N {
                1 => lasx_xvor_v(lasx_xvbsll_v::<1>(self.0), lasx_xvbsrl_v::<15>(bridge)),
                2 => lasx_xvor_v(lasx_xvbsll_v::<2>(self.0), lasx_xvbsrl_v::<14>(bridge)),
                3 => lasx_xvor_v(lasx_xvbsll_v::<3>(self.0), lasx_xvbsrl_v::<13>(bridge)),
                _ => unreachable!(),
            }
        })
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvssub_bu(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn ge(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvseq_b(lasx_xvmax_bu(self.0, other.0), self.0) })
    }
    #[inline(always)]
    unsafe fn eq(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvseq_b(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn is_cont(self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvslt_b(self.0, lasx_xvreplgr2vr_b(-64)) })
    }
    #[inline(always)]
    unsafe fn is_cjk_lead(self) -> Self {
        // SAFETY: see above.
        unsafe {
            let is_e = lasx_xvseq_b(lasx_xvand_v(self.0, Self::splat(0xF0).0), Self::splat(0xE0).0);
            let tbl = Self::table(&CJK_LEAD_TABLE);
            let idx = lasx_xvsub_b(self.0, Self::splat(0xE0).0);
            Self(lasx_xvand_v(is_e, lasx_xvshuf_b(lasx_xvreplgr2vr_b(0), tbl.0, idx)))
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
            movemask_b(lasx_xvslt_bu(self.0, t.0)) != u32::MAX
        }
    }
    #[inline(always)]
    unsafe fn any_lt(self, thresh: u8) -> bool {
        // SAFETY: see above.
        unsafe {
            let t = Self::splat(thresh);
            movemask_b(lasx_xvslt_bu(self.0, t.0)) != 0
        }
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        // SAFETY: see above.
        let eq_zero = unsafe { movemask_b(lasx_xvseq_b(self.0, lasx_xvreplgr2vr_b(0))) };
        (!eq_zero).trailing_zeros() as usize
    }
    #[inline(always)]
    unsafe fn dispatch_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
        // SAFETY: see above.
        unsafe { lasx_find_error_non_ascii(ptr, len, offset) }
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
        unsafe { lasx_run_two_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        unsafe { lasx_run_three_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        unsafe { lasx_run_four_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        unsafe { lasx_run_general(ptr, len, offset, first, prev_input, prev_clean, blocks) }
    }
}

#[target_feature(enable = "lasx")]
#[inline(never)]
unsafe fn lasx_find_error_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
    // SAFETY: caller guarantees LASX support.
    unsafe { find_error_non_ascii::<U8x32>(ptr, len, offset) }
}

#[target_feature(enable = "lasx")]
#[inline(never)]
unsafe fn lasx_run_two_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x32; 4],
    prev_input: &mut U8x32,
    prev_clean: bool,
) -> bool {
    // SAFETY: caller guarantees LASX support.
    unsafe { run_two_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[target_feature(enable = "lasx")]
#[inline(never)]
unsafe fn lasx_run_three_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x32; 4],
    prev_input: &mut U8x32,
    prev_clean: bool,
) -> bool {
    // SAFETY: caller guarantees LASX support.
    unsafe { run_three_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[target_feature(enable = "lasx")]
#[inline(never)]
unsafe fn lasx_run_four_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x32; 4],
    prev_input: &mut U8x32,
    prev_clean: bool,
) -> bool {
    // SAFETY: caller guarantees LASX support.
    unsafe { run_four_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[target_feature(enable = "lasx")]
#[inline(never)]
unsafe fn lasx_run_general(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x32; 4],
    prev_input: &mut U8x32,
    prev_clean: bool,
    blocks: usize,
) -> Option<usize> {
    // SAFETY: caller guarantees LASX support.
    unsafe { run_general_inline(ptr, len, offset, first, prev_input, prev_clean, blocks) }
}

/// A 32-lane UTF-16 mask: one byte (`0x00` or `0xFF`) per code unit.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x32(pub(crate) m256i);

impl Utf16Mask for M16x32 {
    #[inline(always)]
    unsafe fn none() -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvreplgr2vr_b(0) })
    }
    #[inline(always)]
    unsafe fn from_last(last_set: bool) -> Self {
        // Lane 31 is the highest byte of word 7 (`0xFF00_0000`).
        // SAFETY: see above.
        Self(unsafe {
            let z = lasx_xvreplgr2vr_b(0);
            if last_set { lasx_xvinsgr2vr_w::<7>(z, 0xFF00_0000u32.cast_signed()) } else { z }
        })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvor_v(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvxor_v(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvandn_v(other.0, self.0) })
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe {
            let bridge = lasx_xvpermi_q::<0x21>(self.0, prev.0);
            lasx_xvor_v(lasx_xvbsll_v::<1>(self.0), lasx_xvbsrl_v::<15>(bridge))
        })
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe {
            let bridge = lasx_xvpermi_q::<0x03>(self.0, next.0);
            lasx_xvor_v(lasx_xvbsrl_v::<1>(self.0), lasx_xvbsll_v::<15>(bridge))
        })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { movemask_b(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see above.
        unsafe { (movemask_b(self.0) & 1) != 0 }
    }
    #[inline(always)]
    unsafe fn last_lane_set(self) -> bool {
        // SAFETY: see above.
        unsafe { (movemask_b(self.0) & (1u32 << 31)) != 0 }
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        // SAFETY: see above.
        unsafe { movemask_b(self.0) }.trailing_zeros() as usize
    }
}

impl U16x32 {
    /// Extract all 32 high bytes in any order (1 instruction, for `any_surrogate*`).
    #[inline(always)]
    unsafe fn high_bytes_unordered(self) -> m256i {
        // SAFETY: see above.
        unsafe { lasx_xvpickod_b(self.hi, self.lo) }
    }

    /// Extract all 32 high bytes in exact index order `0..32` (`lo` units `0..16`, `hi`
    /// units `16..32`).
    #[inline(always)]
    unsafe fn high_bytes_ordered(self) -> m256i {
        // `p0 = [L0 | H0]`, `p1 = [L1 | H1]` -> `xvpickod.b(p1, p0)` = `[odd(L0), odd(L1) | odd(H0), odd(H1)]`.
        // SAFETY: see above.
        unsafe {
            let p0 = lasx_xvpermi_q::<0x20>(self.hi, self.lo);
            let p1 = lasx_xvpermi_q::<0x31>(self.hi, self.lo);
            lasx_xvpickod_b(p1, p0)
        }
    }
}

impl Utf16Vector for U16x32 {
    type Mask = M16x32;
    const LANES: usize = 32;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see above; `ptr` is valid for 32 `u16`s (64 bytes).
        unsafe {
            Self {
                lo: lasx_xvld::<0>(ptr.cast::<i8>()),
                hi: lasx_xvld::<0>(ptr.add(16).cast::<i8>()),
            }
        }
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see above; `ptr` is valid for 32 `u16`s (64 bytes).
        unsafe {
            lasx_xvst::<0>(self.lo, ptr.cast::<i8>());
            lasx_xvst::<0>(self.hi, ptr.add(16).cast::<i8>());
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate(self) -> bool {
        // SAFETY: see above.
        unsafe {
            let d8 = lasx_xvreplgr2vr_b(i32::from(0xD8u8.cast_signed()));
            let s = lasx_xvsub_b(self.high_bytes_unordered(), d8);
            movemask_b(lasx_xvslt_bu(s, lasx_xvreplgr2vr_b(8))) != 0
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate4(vecs: &[Self; 4]) -> bool {
        // SAFETY: see above.
        unsafe {
            let d8 = lasx_xvreplgr2vr_b(i32::from(0xD8u8.cast_signed()));
            let s0 = lasx_xvsub_b(vecs[0].high_bytes_unordered(), d8);
            let s1 = lasx_xvsub_b(vecs[1].high_bytes_unordered(), d8);
            let s2 = lasx_xvsub_b(vecs[2].high_bytes_unordered(), d8);
            let s3 = lasx_xvsub_b(vecs[3].high_bytes_unordered(), d8);
            let min = lasx_xvmin_bu(lasx_xvmin_bu(s0, s1), lasx_xvmin_bu(s2, s3));
            movemask_b(lasx_xvslt_bu(min, lasx_xvreplgr2vr_b(8))) != 0
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate8(ptr: *const u16) -> bool {
        // SAFETY: see above; `ptr` is valid for 256 `u16`s (512 bytes).
        unsafe {
            let d8 = lasx_xvreplgr2vr_b(i32::from(0xD8u8.cast_signed()));
            let s0 = lasx_xvsub_b(Self::load(ptr).high_bytes_unordered(), d8);
            let s1 = lasx_xvsub_b(Self::load(ptr.add(32)).high_bytes_unordered(), d8);
            let s2 = lasx_xvsub_b(Self::load(ptr.add(64)).high_bytes_unordered(), d8);
            let s3 = lasx_xvsub_b(Self::load(ptr.add(96)).high_bytes_unordered(), d8);
            let s4 = lasx_xvsub_b(Self::load(ptr.add(128)).high_bytes_unordered(), d8);
            let s5 = lasx_xvsub_b(Self::load(ptr.add(160)).high_bytes_unordered(), d8);
            let s6 = lasx_xvsub_b(Self::load(ptr.add(192)).high_bytes_unordered(), d8);
            let s7 = lasx_xvsub_b(Self::load(ptr.add(224)).high_bytes_unordered(), d8);
            let m0 = lasx_xvmin_bu(lasx_xvmin_bu(s0, s1), lasx_xvmin_bu(s2, s3));
            let m1 = lasx_xvmin_bu(lasx_xvmin_bu(s4, s5), lasx_xvmin_bu(s6, s7));
            movemask_b(lasx_xvslt_bu(lasx_xvmin_bu(m0, m1), lasx_xvreplgr2vr_b(8))) != 0
        }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x32, M16x32) {
        // SAFETY: see above.
        unsafe {
            let fc = lasx_xvreplgr2vr_b(i32::from(0xFCu8.cast_signed()));
            let d8 = lasx_xvreplgr2vr_b(i32::from(0xD8u8.cast_signed()));
            let dc = lasx_xvreplgr2vr_b(i32::from(0xDCu8.cast_signed()));
            let masked = lasx_xvand_v(self.high_bytes_ordered(), fc);
            (M16x32(lasx_xvseq_b(masked, d8)), M16x32(lasx_xvseq_b(masked, dc)))
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x32) -> Self {
        // SAFETY: see above.
        unsafe {
            let repl = lasx_xvreplgr2vr_h(-3 /* 0xFFFD */);
            let ilvl = lasx_xvilvl_b(mask.0, mask.0);
            let ilvh = lasx_xvilvh_b(mask.0, mask.0);
            let m_lo = lasx_xvpermi_q::<0x20>(ilvh, ilvl);
            let m_hi = lasx_xvpermi_q::<0x31>(ilvh, ilvl);
            Self {
                lo: lasx_xvbitsel_v(self.lo, repl, m_lo),
                hi: lasx_xvbitsel_v(self.hi, repl, m_hi),
            }
        }
    }
}

/// `true` if `loongarch64` LASX (256-bit SIMD) is available at compile time or run time.
#[inline(always)]
pub(crate) fn has_lasx() -> bool {
    #[cfg(target_feature = "lasx")]
    {
        true
    }
    #[cfg(all(not(target_feature = "lasx"), target_os = "linux", feature = "std"))]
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
                const HWCAP_LOONGARCH_LASX: usize = 1 << 5;
                // SAFETY: `getauxval` is provided by glibc and musl on Linux and never faults.
                let supported = (unsafe { getauxval(AT_HWCAP) } & HWCAP_LOONGARCH_LASX) != 0;
                CACHED.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
                supported
            }
        }
    }
    #[cfg(all(not(target_feature = "lasx"), not(all(target_os = "linux", feature = "std"))))]
    {
        false
    }
}

/// See [`find_error_block`].
///
/// # Safety
/// The CPU must support LASX.
#[target_feature(enable = "lasx")]
pub(crate) unsafe fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: the caller guarantees LASX support.
    unsafe { find_error_block::<U8x32>(bytes) }
}

/// See [`locate_error_simd`].
///
/// # Safety
/// The CPU must support LASX.
#[target_feature(enable = "lasx")]
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_locate_error(bytes: &[u8], block: usize) -> crate::Utf8Error {
    // SAFETY: the caller guarantees LASX support.
    unsafe { locate_error_simd::<U8x32>(bytes, block) }
}

/// See [`to_well_formed_streaming_into`].
///
/// # Safety
/// The CPU must support LASX.
#[cfg(feature = "alloc")]
#[target_feature(enable = "lasx")]
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_to_well_formed_into(
    bytes: &[u8],
    first_block: usize,
    out: &mut alloc::vec::Vec<u8>,
) {
    // SAFETY: the caller guarantees LASX support.
    unsafe { to_well_formed_streaming_into::<U8x32>(bytes, first_block, out) }
}

/// See [`find_lone_generic`].
///
/// # Safety
/// The CPU must support LASX.
#[target_feature(enable = "lasx")]
pub(crate) unsafe fn utf16_find_lone(s: &[u16]) -> Option<usize> {
    // SAFETY: the caller guarantees LASX (which implies LSX).
    unsafe {
        if s.len() < U16x32::LANES {
            find_lone_generic::<lsx::U16x16>(s)
        } else {
            find_lone_generic::<U16x32>(s)
        }
    }
}

/// See [`fix_generic`].
///
/// # Safety
/// Same as [`fix_generic`]; the CPU must support LASX.
#[target_feature(enable = "lasx")]
pub(crate) unsafe fn utf16_fix<const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: forwarded from the caller; LASX implies LSX.
    unsafe {
        if len - start < U16x32::LANES {
            fix_generic::<lsx::U16x16, IN_PLACE>(src, dst, len, start);
        } else {
            fix_generic::<U16x32, IN_PLACE>(src, dst, len, start);
        }
    }
}
