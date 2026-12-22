//! `loongarch64` LSX (128-bit SIMD) backend.
//!
//! Uses `core::arch::loongarch64` LSX intrinsics (stable since Rust 1.101), enabled via the
//! opt-in `loongarch-simd` Cargo feature so MSRV 1.89 stays unbroken.
//!
//! UTF-8 uses hardware `vshuf.b` for 16-byte table lookups. UTF-16 packs 16 high bytes per
//! vector with a single `vpickod.b` instruction (the `loongarch64` equivalent of AArch64 NEON
//! `uzp2.16b`), classifying 16 code units per 128-bit instruction.

#![allow(clippy::incompatible_msrv, reason = "opt-in loongarch-simd feature targets Rust 1.101+")]

use core::arch::loongarch64::{
    lsx_bnz_v, lsx_vadd_b, lsx_vand_v, lsx_vandi_b, lsx_vandn_v, lsx_vbitsel_v, lsx_vilvh_b,
    lsx_vilvl_b, lsx_vld, lsx_vmax_bu, lsx_vmin_bu, lsx_vmskltz_b, lsx_vmsknz_b, lsx_vor_v,
    lsx_vpickev_b, lsx_vpickod_b, lsx_vpickve2gr_bu, lsx_vpickve2gr_hu, lsx_vpickve2gr_wu,
    lsx_vreplgr2vr_b, lsx_vreplgr2vr_h, lsx_vsadd_b, lsx_vseq_b, lsx_vseq_h, lsx_vshuf_b,
    lsx_vsle_bu, lsx_vslt_bu, lsx_vsrli_b, lsx_vssub_bu, lsx_vst, lsx_vsub_b, lsx_vxor_v, m128i,
};

#[cfg(feature = "alloc")]
use crate::utf8::lossy::Rewrite;
use crate::{
    utf8::simd::{KeiserLemire, Lookup, Utf8Vector, load_short},
    utf16::simd::{REPLACEMENT, Utf16Mask, Utf16Vector},
};

// SAFETY (for every `unsafe` block in the trait impls): the trait methods' contracts
// require the CPU to support LSX, and only functions with `#[target_feature]` call them.
// Pointer arguments are forwarded from callers which guarantee their validity.

/// `SHIFT[n..n + 16]` are the indices with which [`shift`] selects the 16 bytes from byte `n`
/// of two vectors in a row.
pub(crate) static SHIFT: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];

/// Load 16 bytes.
#[inline(always)]
unsafe fn load(ptr: *const u8) -> m128i {
    // SAFETY: see above.
    unsafe { lsx_vld::<0>(ptr.cast()) }
}

/// The 16 bytes from byte `n` of `low` and `high`, in a row.
#[inline(always)]
unsafe fn shift(low: m128i, high: m128i, n: usize) -> m128i {
    // The indices are below 32, so LA64 v1.0, which ignores the bits above those, and v1.1 agree.
    // SAFETY: see above; `n <= 16`.
    unsafe { lsx_vshuf_b(high, low, load(SHIFT.as_ptr().add(n))) }
}

/// 16 bytes, for UTF-8.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x16(m128i);

impl Utf8Vector for U8x16 {
    const LANES: usize = 16;
    type Tables = KeiserLemire<Self>;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { load(ptr) })
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        let rem = len - offset;
        // SAFETY: see above; `0 < rem < 16`.
        unsafe {
            if len >= 16 {
                Self(shift(load(ptr.add(len - 16)), Self::splat(0).0, 16 - rem))
            } else {
                Self::load(load_short(ptr.add(offset), rem).as_ptr())
            }
        }
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vreplgr2vr_b(i32::from(byte.cast_signed())) })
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
    unsafe fn eq(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vseq_b(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vssub_bu(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn saturating_add_signed(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vsadd_b(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { shift(prev.0, self.0, 16 - N) })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { lsx_bnz_v(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn any_sign(self) -> bool {
        // SAFETY: see above.
        unsafe { lsx_bnz_v(lsx_vandi_b::<0x80>(self.0)) != 0 }
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        // SAFETY: see above.
        unsafe { lsx_vpickve2gr_wu::<0>(lsx_vmsknz_b(self.0)) }.trailing_zeros() as usize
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

    utf8_backend!(@out_of_line U8x16, target_feature(enable = "lsx"));
}

impl Lookup for U8x16 {
    const HAS_GE: bool = true;

    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see above; `table` is 16 bytes.
        Self(unsafe { load(table.as_ptr()) })
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vshuf_b(table.0, table.0, self.0) })
    }
    #[inline(always)]
    unsafe fn low_nibble(self, _mask: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vandi_b::<0x0F>(self.0) })
    }
    #[inline(always)]
    unsafe fn high_nibble(self, _mask: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vsrli_b::<4>(self.0) })
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vand_v(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn ge(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vsle_bu(other.0, self.0) })
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vadd_b(self.0, other.0) })
    }
}

#[cfg(feature = "alloc")]
impl Rewrite for U8x16 {
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see above.
        unsafe { lsx_vst::<0>(self.0, ptr.cast()) }
    }
    #[inline(always)]
    unsafe fn sign_mask64(v: [Self; 4]) -> u64 {
        // SAFETY: see above.
        unsafe { bitmask64(v[0].0, v[1].0, v[2].0, v[3].0) }
    }
    #[inline(always)]
    unsafe fn can_follow(t: &KeiserLemire<Self>, v: Self, p1: Self) -> Self {
        // SAFETY: see above.
        unsafe { t.pairs(v, p1).eq(Self::splat(0)) }
    }
}

/// The sign bits of 64 bytes.
#[inline(always)]
unsafe fn bitmask64(a: m128i, b: m128i, c: m128i, d: m128i) -> u64 {
    // SAFETY: see above.
    let [a, b, c, d] = unsafe {
        [
            lsx_vpickve2gr_hu::<0>(lsx_vmskltz_b(a)),
            lsx_vpickve2gr_hu::<0>(lsx_vmskltz_b(b)),
            lsx_vpickve2gr_hu::<0>(lsx_vmskltz_b(c)),
            lsx_vpickve2gr_hu::<0>(lsx_vmskltz_b(d)),
        ]
    };
    u64::from(a | (b << 16)) | (u64::from(c | (d << 16)) << 32)
}

/// `unit` in every lane, as it would be if loaded from memory.
#[inline(always)]
unsafe fn splat_unit<const LE: bool>(unit: u16) -> m128i {
    let unit = if LE { unit } else { unit.swap_bytes() };
    // SAFETY: see above.
    unsafe { lsx_vreplgr2vr_h(i32::from(unit.cast_signed())) }
}

/// 16 code units, as they are in memory.
#[derive(Clone, Copy)]
pub(crate) struct U16x16(m128i, m128i);

/// A mask with a byte (`0x00` or `0xFF`) for each of 16 code units.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x16(m128i);

impl U16x16 {
    /// The high byte of each code unit.
    #[inline(always)]
    unsafe fn high_bytes<const LE: bool>(self) -> m128i {
        // The results from the second argument come first.
        // SAFETY: see above.
        unsafe { if LE { lsx_vpickod_b(self.1, self.0) } else { lsx_vpickev_b(self.1, self.0) } }
    }
}

impl Utf16Mask for M16x16 {
    #[inline(always)]
    unsafe fn splat(set: bool) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vreplgr2vr_b(-i32::from(set)) })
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
        // `lsx_vandn_v(a, b)` is `!a & b`.
        // SAFETY: see above.
        Self(unsafe { lsx_vandn_v(other.0, self.0) })
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { shift(prev.0, self.0, 15) })
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { shift(self.0, next.0, 1) })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { lsx_bnz_v(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see above.
        unsafe { lsx_vpickve2gr_bu::<0>(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn bitmask4(m: [Self; 4]) -> Option<u64> {
        // SAFETY: see above.
        Some(unsafe { bitmask64(m[0].0, m[1].0, m[2].0, m[3].0) })
    }
}

impl<const LE: bool> Utf16Vector<LE> for U16x16 {
    type Mask = M16x16;
    type Probe = m128i;
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        let ptr = ptr.cast::<u8>();
        // SAFETY: see above; 16 code units are 32 bytes.
        unsafe { Self(load(ptr), load(ptr.add(16))) }
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see above; 16 code units are 32 bytes.
        unsafe {
            lsx_vst::<0>(self.0, ptr.cast());
            lsx_vst::<16>(self.1, ptr.cast());
        }
    }
    #[inline(always)]
    unsafe fn probe(self) -> m128i {
        // The high byte of a surrogate is `0xD8..=0xDF`, which wraps to `0..=7`.
        // SAFETY: see above.
        unsafe { lsx_vsub_b(self.high_bytes::<LE>(), U8x16::splat(0xD8).0) }
    }
    #[inline(always)]
    unsafe fn combine(a: m128i, b: m128i) -> m128i {
        // SAFETY: see above.
        unsafe { lsx_vmin_bu(a, b) }
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: m128i) -> bool {
        // SAFETY: see above.
        unsafe { lsx_bnz_v(lsx_vslt_bu(probe, U8x16::splat(8).0)) != 0 }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x16, M16x16) {
        // SAFETY: see above.
        unsafe {
            let masked = lsx_vandi_b::<0xFC>(self.high_bytes::<LE>());
            (
                M16x16(lsx_vseq_b(masked, U8x16::splat(0xD8).0)),
                M16x16(lsx_vseq_b(masked, U8x16::splat(0xDC).0)),
            )
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x16) -> Self {
        // `lsx_vbitsel_v(a, b, mask)` is `b` where `mask` is set.
        // SAFETY: see above.
        unsafe {
            let replacement = splat_unit::<LE>(REPLACEMENT);
            Self(
                lsx_vbitsel_v(self.0, replacement, lsx_vilvl_b(mask.0, mask.0)),
                lsx_vbitsel_v(self.1, replacement, lsx_vilvh_b(mask.0, mask.0)),
            )
        }
    }

    utf16_backend!(@out_of_line U16x16, target_feature(enable = "lsx"));
}

/// 8 code units in 16-bit lanes, for inputs of 8 to 15.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U16x8(m128i);

/// A mask: each 16-bit lane all ones or all zeros.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x8(m128i);

impl Utf16Mask for M16x8 {
    #[inline(always)]
    unsafe fn splat(set: bool) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vreplgr2vr_b(-i32::from(set)) })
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
        // SAFETY: see above.
        Self(unsafe { lsx_vandn_v(other.0, self.0) })
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { shift(prev.0, self.0, 14) })
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { shift(self.0, next.0, 2) })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { lsx_bnz_v(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see above.
        unsafe { lsx_vpickve2gr_bu::<0>(self.0) != 0 }
    }
}

impl<const LE: bool> Utf16Vector<LE> for U16x8 {
    type Mask = M16x8;
    type Probe = m128i;
    const LANES: usize = 8;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see above.
        Self(unsafe { load(ptr.cast()) })
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see above.
        unsafe { lsx_vst::<0>(self.0, ptr.cast()) }
    }
    #[inline(always)]
    unsafe fn probe(self) -> m128i {
        // SAFETY: see above.
        unsafe {
            lsx_vseq_h(lsx_vand_v(self.0, splat_unit::<LE>(0xF800)), splat_unit::<LE>(0xD800))
        }
    }
    #[inline(always)]
    unsafe fn combine(a: m128i, b: m128i) -> m128i {
        // SAFETY: see above.
        unsafe { lsx_vor_v(a, b) }
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: m128i) -> bool {
        // SAFETY: see above.
        unsafe { lsx_bnz_v(probe) != 0 }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x8, M16x8) {
        // SAFETY: see above.
        unsafe {
            let masked = lsx_vand_v(self.0, splat_unit::<LE>(0xFC00));
            (
                M16x8(lsx_vseq_h(masked, splat_unit::<LE>(0xD800))),
                M16x8(lsx_vseq_h(masked, splat_unit::<LE>(0xDC00))),
            )
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x8) -> Self {
        // SAFETY: see above.
        Self(unsafe { lsx_vbitsel_v(self.0, splat_unit::<LE>(REPLACEMENT), mask.0) })
    }

    utf16_backend!(@out_of_line U16x8, target_feature(enable = "lsx"));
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

utf8_backend!(U8x16, #[inline] #[target_feature(enable = "lsx")]);
utf16_backend!(U16x16 | U16x8, #[inline] #[target_feature(enable = "lsx")]);
