//! `loongarch64` LASX (256-bit SIMD) backend.
//!
//! Doubles vector width over LSX (32 bytes / vector for UTF-8, 32 code units / vector for
//! UTF-16 via `xvpickod.b`), enabled via the opt-in `loongarch-simd` Cargo feature
//! (Rust 1.101+). Selected at compile time with `-C target-feature=+lasx` or detected at
//! run time on Linux via `getauxval(AT_HWCAP)` bit 5 (`HWCAP_LOONGARCH_LASX`).

#![allow(clippy::incompatible_msrv, reason = "opt-in loongarch-simd feature targets Rust 1.101+")]

use core::{
    arch::loongarch64::{
        lasx_concat_128, lasx_xbnz_v, lasx_xvadd_b, lasx_xvand_v, lasx_xvandi_b, lasx_xvandn_v,
        lasx_xvbitsel_v, lasx_xvilvh_b, lasx_xvilvl_b, lasx_xvld, lasx_xvmax_bu, lasx_xvmin_bu,
        lasx_xvmsknz_b, lasx_xvor_v, lasx_xvpermi_q, lasx_xvpickev_b, lasx_xvpickod_b,
        lasx_xvpickve2gr_wu, lasx_xvreplgr2vr_b, lasx_xvreplgr2vr_h, lasx_xvsadd_b, lasx_xvseq_b,
        lasx_xvshuf_b, lasx_xvsle_bu, lasx_xvslt_bu, lasx_xvsrli_b, lasx_xvssub_bu, lasx_xvst,
        lasx_xvsub_b, lasx_xvxor_v, lsx_vld, m256i,
    },
    ptr::from_ref,
};

#[cfg(feature = "alloc")]
use core::arch::loongarch64::lasx_xvmskltz_b;

#[cfg(feature = "alloc")]
use crate::utf8::lossy::Rewrite;
use crate::{
    arch::loongarch::{self as lsx, SHIFT},
    utf8::simd::{KeiserLemire, Lookup, Utf8Vector, load_short},
    utf16::simd::{REPLACEMENT, Utf16Mask, Utf16Vector},
};

// SAFETY (for every `unsafe` block in the trait impls): the trait methods' contracts
// require the CPU to support LASX (which implies LSX), and only functions with
// `#[target_feature]` call them. Pointer arguments are forwarded from callers which guarantee
// their validity.

/// The 16 bytes at `ptr`, in both lanes.
#[inline(always)]
unsafe fn load_twice(ptr: *const u8) -> m256i {
    // SAFETY: see above.
    unsafe {
        let v = lsx_vld::<0>(ptr.cast());
        lasx_concat_128(v, v)
    }
}

/// The vector that starts `n` bytes (at most 16) before the one after `prev`, which is `v`.
#[inline(always)]
unsafe fn shift_in(v: m256i, prev: m256i, n: usize) -> m256i {
    // Shuffles stay within 128-bit lanes, so each lane needs the one before it.
    // SAFETY: see above.
    unsafe {
        let before = lasx_xvpermi_q::<0x21>(v, prev);
        lasx_xvshuf_b(v, before, load_twice(SHIFT.as_ptr().add(16 - n)))
    }
}

/// The sign bit of each byte.
#[cfg(feature = "alloc")]
#[inline(always)]
unsafe fn sign_mask(v: m256i) -> u32 {
    // SAFETY: see above.
    unsafe { pack_mask(lasx_xvmskltz_b(v)) }
}

/// The 32 bits of a mask of which the low 16 bits of each lane are set.
#[inline(always)]
unsafe fn pack_mask(mask: m256i) -> u32 {
    // SAFETY: see above.
    unsafe { lasx_xvpickve2gr_wu::<0>(mask) | (lasx_xvpickve2gr_wu::<4>(mask) << 16) }
}

/// 32 bytes, for UTF-8.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x32(m256i);

impl Utf8Vector for U8x32 {
    const LANES: usize = 32;
    type Tables = KeiserLemire<Self>;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvld::<0>(ptr.cast()) })
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        let rem = len - offset;
        // SAFETY: see above; `0 < rem < 32`.
        unsafe {
            let ptr = ptr.add(offset);
            let (low, high) = match rem {
                17.. => (*ptr.cast::<[u8; 16]>(), load_short(ptr.add(16), rem - 16)),
                16 => (*ptr.cast::<[u8; 16]>(), [0; 16]),
                _ => (load_short(ptr, rem), [0; 16]),
            };
            let (low, high) = (from_ref(&low).cast(), from_ref(&high).cast());
            Self(lasx_concat_128(lsx_vld::<0>(low), lsx_vld::<0>(high)))
        }
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvreplgr2vr_b(i32::from(byte.cast_signed())) })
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
    unsafe fn eq(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvseq_b(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvssub_bu(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn saturating_add_signed(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvsadd_b(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { shift_in(self.0, prev.0, N) })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { lasx_xbnz_v(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn any_sign(self) -> bool {
        // SAFETY: see above.
        unsafe { lasx_xbnz_v(lasx_xvandi_b::<0x80>(self.0)) != 0 }
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        // SAFETY: see above.
        unsafe { pack_mask(lasx_xvmsknz_b(self.0)) }.trailing_zeros() as usize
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

    utf8_backend!(@out_of_line U8x32, target_feature(enable = "lasx"));
}

impl Lookup for U8x32 {
    const HAS_GE: bool = true;

    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see above; `table` is 16 bytes.
        Self(unsafe { load_twice(table.as_ptr()) })
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvshuf_b(table.0, table.0, self.0) })
    }
    #[inline(always)]
    unsafe fn low_nibble(self, _mask: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvandi_b::<0x0F>(self.0) })
    }
    #[inline(always)]
    unsafe fn high_nibble(self, _mask: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvsrli_b::<4>(self.0) })
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvand_v(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn ge(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvsle_bu(other.0, self.0) })
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvadd_b(self.0, other.0) })
    }
}

#[cfg(feature = "alloc")]
impl Rewrite for U8x32 {
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see above.
        unsafe { lasx_xvst::<0>(self.0, ptr.cast()) }
    }
    #[inline(always)]
    unsafe fn sign_mask64(v: [Self; 4]) -> u64 {
        // SAFETY: see above.
        unsafe { u64::from(sign_mask(v[0].0)) | (u64::from(sign_mask(v[1].0)) << 32) }
    }
    #[inline(always)]
    unsafe fn can_follow(t: &KeiserLemire<Self>, v: Self, p1: Self) -> Self {
        // SAFETY: see above.
        unsafe { t.pairs(v, p1).eq(Self::splat(0)) }
    }
}

/// 32 code units, as they are in memory.
#[derive(Clone, Copy)]
pub(crate) struct U16x32(m256i, m256i);

/// A mask with a byte (`0x00` or `0xFF`) for each of 32 code units.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x32(m256i);

impl U16x32 {
    /// The high byte of each code unit, but not in order: the lanes of the two vectors alternate.
    #[inline(always)]
    unsafe fn high_bytes_unordered<const LE: bool>(self) -> m256i {
        // SAFETY: see above.
        unsafe {
            if LE { lasx_xvpickod_b(self.1, self.0) } else { lasx_xvpickev_b(self.1, self.0) }
        }
    }
    /// The high byte of each code unit.
    #[inline(always)]
    unsafe fn high_bytes<const LE: bool>(self) -> m256i {
        // SAFETY: see above.
        unsafe {
            Self(lasx_xvpermi_q::<0x20>(self.1, self.0), lasx_xvpermi_q::<0x31>(self.1, self.0))
                .high_bytes_unordered::<LE>()
        }
    }
}

impl Utf16Mask for M16x32 {
    #[inline(always)]
    unsafe fn splat(set: bool) -> Self {
        // SAFETY: see above.
        Self(unsafe { lasx_xvreplgr2vr_b(-i32::from(set)) })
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
        Self(unsafe { shift_in(self.0, prev.0, 1) })
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe {
            let after = lasx_xvpermi_q::<0x03>(self.0, next.0);
            lasx_xvshuf_b(after, self.0, load_twice(SHIFT.as_ptr().add(1)))
        })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { lasx_xbnz_v(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see above.
        unsafe { lasx_xvpickve2gr_wu::<0>(self.0) & 1 != 0 }
    }
}

/// `unit` in every lane, as it would be if loaded from memory.
#[inline(always)]
unsafe fn splat_unit<const LE: bool>(unit: u16) -> m256i {
    let unit = if LE { unit } else { unit.swap_bytes() };
    // SAFETY: see above.
    unsafe { lasx_xvreplgr2vr_h(i32::from(unit.cast_signed())) }
}

impl<const LE: bool> Utf16Vector<LE> for U16x32 {
    type Mask = M16x32;
    type Probe = m256i;
    const LANES: usize = 32;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see above; 32 code units are 64 bytes.
        unsafe { Self(lasx_xvld::<0>(ptr.cast()), lasx_xvld::<32>(ptr.cast())) }
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see above; 32 code units are 64 bytes.
        unsafe {
            lasx_xvst::<0>(self.0, ptr.cast());
            lasx_xvst::<32>(self.1, ptr.cast());
        }
    }
    #[inline(always)]
    unsafe fn probe(self) -> m256i {
        // The high byte of a surrogate is `0xD8..=0xDF`, which wraps to `0..=7`.
        // SAFETY: see above.
        unsafe { lasx_xvsub_b(self.high_bytes_unordered::<LE>(), U8x32::splat(0xD8).0) }
    }
    #[inline(always)]
    unsafe fn combine(a: m256i, b: m256i) -> m256i {
        // SAFETY: see above.
        unsafe { lasx_xvmin_bu(a, b) }
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: m256i) -> bool {
        // SAFETY: see above.
        unsafe { lasx_xbnz_v(lasx_xvslt_bu(probe, U8x32::splat(8).0)) != 0 }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x32, M16x32) {
        // SAFETY: see above.
        unsafe {
            let masked = lasx_xvandi_b::<0xFC>(self.high_bytes::<LE>());
            (
                M16x32(lasx_xvseq_b(masked, U8x32::splat(0xD8).0)),
                M16x32(lasx_xvseq_b(masked, U8x32::splat(0xDC).0)),
            )
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x32) -> Self {
        // SAFETY: see above.
        unsafe {
            let replacement = splat_unit::<LE>(REPLACEMENT);
            let (low, high) = (lasx_xvilvl_b(mask.0, mask.0), lasx_xvilvh_b(mask.0, mask.0));
            Self(
                lasx_xvbitsel_v(self.0, replacement, lasx_xvpermi_q::<0x20>(high, low)),
                lasx_xvbitsel_v(self.1, replacement, lasx_xvpermi_q::<0x31>(high, low)),
            )
        }
    }
    #[inline(always)]
    unsafe fn all_paired<const COPY: bool>(src: *const u16, dst: *mut u16, blocks: usize) -> bool {
        // Unlike the provided method, this loads the code units before the ones it checks too. It
        // does not matter that their high bytes are not in order then, because they are in the
        // same order in both, and that saves all the shuffles across lanes.
        // SAFETY: see above.
        unsafe {
            let (high, low) = (U8x32::splat(0xD8).0, U8x32::splat(0xDC).0);
            let mut mismatch = U8x32::splat(0).0;
            for at in (0..blocks * 128).step_by(32) {
                let before = <Self as Utf16Vector<LE>>::load(src.add(at).sub(1));
                let v = <Self as Utf16Vector<LE>>::load(src.add(at));
                if COPY {
                    <Self as Utf16Vector<LE>>::store(v, dst.add(at));
                }
                let before = lasx_xvandi_b::<0xFC>(before.high_bytes_unordered::<LE>());
                let v = lasx_xvandi_b::<0xFC>(v.high_bytes_unordered::<LE>());
                let (after_high, is_low) = (lasx_xvseq_b(before, high), lasx_xvseq_b(v, low));
                mismatch = lasx_xvor_v(mismatch, lasx_xvxor_v(after_high, is_low));
            }
            lasx_xbnz_v(mismatch) == 0
        }
    }

    utf16_backend!(@out_of_line U16x32, target_feature(enable = "lasx"));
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

utf8_backend!(U8x32, #[inline] #[target_feature(enable = "lasx")]);
utf16_backend!(U16x32 | lsx::U16x16 | lsx::U16x8, #[inline] #[target_feature(enable = "lasx")]);
