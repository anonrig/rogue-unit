//! Backend built on the experimental `core::simd` portable SIMD API (nightly only).
//!
//! The same endian-independent source compiles to NEON on AArch64, SSE/AVX on x86/x86-64,
//! SIMD128 on WebAssembly, VMX/VSX on `powerpc64`/`powerpc64le`, z/Vector on `s390x`,
//! LSX on `loongarch64`, and RVV on `riscv64`. It is used by the dispatcher only on targets
//! without a hand-written backend, and is always available to the tests and benchmarks.

use core::simd::{
    Mask, Select,
    cmp::{SimdOrd, SimdPartialEq, SimdPartialOrd},
    i8x16,
    num::{SimdInt, SimdUint},
    simd_swizzle, u8x16, u16x8,
};

#[cfg(feature = "alloc")]
use crate::utf8::simd::to_well_formed_streaming_into;
use crate::{
    utf8::simd::{
        BlockKind, CJK_LEAD_TABLE, Utf8Vector, find_error_block, load_short_padded,
        locate_error_simd,
    },
    utf16::simd::{Utf16Mask, Utf16Vector, find_lone as find_lone_generic, fix as fix_generic},
};

// SAFETY (for every `unsafe` block in this file): `core::simd` compiles to whatever the
// target supports, so there is no CPU requirement. Pointer arguments are forwarded from
// callers which guarantee their validity.

impl Utf8Vector for u8x16 {
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see the top of the file.
        Self::from_array(unsafe { ptr.cast::<[u8; 16]>().read_unaligned() })
    }
    #[cfg(feature = "alloc")]
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see the top of the file.
        unsafe { ptr.cast::<[u8; 16]>().write_unaligned(self.to_array()) }
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        // SAFETY: see the top of the file; `0 < len - offset < 16`.
        Self::from_array(unsafe { load_short_padded::<16>(ptr.add(offset), len - offset) })
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        Self::splat(byte)
    }
    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        Self::from_array(*table)
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        self | other
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        self & other
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        self ^ other
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        self + other
    }
    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        self.simd_max(other)
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        self.simd_min(other)
    }
    #[inline(always)]
    unsafe fn shr4(self) -> Self {
        self >> 4
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        table.swizzle_dyn(self)
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        // Indices `0..16` select from `prev`, `16..32` from `self`.
        match N {
            1 => simd_swizzle!(
                prev,
                self,
                [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
            ),
            2 => simd_swizzle!(
                prev,
                self,
                [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
            ),
            3 => simd_swizzle!(
                prev,
                self,
                [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
            ),
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        SimdUint::saturating_sub(self, other)
    }
    #[inline(always)]
    unsafe fn ge(self, other: Self) -> Self {
        self.simd_ge(other).to_simd().cast()
    }
    #[inline(always)]
    unsafe fn eq(self, other: Self) -> Self {
        self.simd_eq(other).to_simd().cast()
    }
    #[inline(always)]
    unsafe fn is_cont(self) -> Self {
        self.cast::<i8>().simd_lt(i8x16::splat(-64)).to_simd().cast()
    }
    #[inline(always)]
    unsafe fn is_cjk_lead(self) -> Self {
        Self::from_array(CJK_LEAD_TABLE).swizzle_dyn(self - Self::splat(0xE0))
    }
    #[inline(always)]
    unsafe fn classify_block(v: [Self; 4]) -> BlockKind {
        let m = v[0].simd_max(v[1]).simd_max(v[2].simd_max(v[3])).reduce_max();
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
        self.simd_lt(Self::splat(0x80)).all()
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        self.simd_ne(Self::splat(0)).any()
    }
    #[inline(always)]
    unsafe fn any_ge(self, thresh: u8) -> bool {
        self.simd_ge(Self::splat(thresh)).any()
    }
    #[inline(always)]
    unsafe fn any_lt(self, thresh: u8) -> bool {
        self.simd_lt(Self::splat(thresh)).any()
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        self.simd_ne(Self::splat(0)).to_bitmask().trailing_zeros() as usize
    }
}

impl Utf16Mask for Mask<i16, 8> {
    #[inline(always)]
    unsafe fn none() -> Self {
        Self::splat(false)
    }
    #[inline(always)]
    unsafe fn from_last(last_set: bool) -> Self {
        Self::from_array([false, false, false, false, false, false, false, last_set])
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        self | other
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        self ^ other
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        self & !other
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        let shifted = simd_swizzle!(prev.to_simd(), self.to_simd(), [7, 8, 9, 10, 11, 12, 13, 14]);
        // SAFETY: every lane of `prev.to_simd()` and `self.to_simd()` is `0` or `-1`.
        unsafe { Self::from_simd_unchecked(shifted) }
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        let shifted = simd_swizzle!(self.to_simd(), next.to_simd(), [1, 2, 3, 4, 5, 6, 7, 8]);
        // SAFETY: every lane of `self.to_simd()` and `next.to_simd()` is `0` or `-1`.
        unsafe { Self::from_simd_unchecked(shifted) }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        Mask::any(self)
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        self.test(0)
    }
    #[inline(always)]
    unsafe fn last_lane_set(self) -> bool {
        self.test(7)
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        self.to_bitmask().trailing_zeros() as usize
    }
    #[inline(always)]
    unsafe fn bitmask4(m: [Self; 4]) -> Option<u64> {
        let b0 = m[0].to_bitmask();
        let b1 = m[1].to_bitmask();
        let b2 = m[2].to_bitmask();
        let b3 = m[3].to_bitmask();
        Some(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
    }
}

impl Utf16Vector for u16x8 {
    type Mask = Mask<i16, 8>;
    const LANES: usize = 8;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see the top of the file.
        Self::from_array(unsafe { ptr.cast::<[u16; 8]>().read_unaligned() })
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see the top of the file.
        unsafe { ptr.cast::<[u16; 8]>().write_unaligned(self.to_array()) }
    }
    #[inline(always)]
    unsafe fn any_surrogate(self) -> bool {
        (self - Self::splat(0xD800)).simd_lt(Self::splat(0x0800)).any()
    }
    #[inline(always)]
    unsafe fn any_surrogate4(vecs: &[Self; 4]) -> bool {
        let d800 = Self::splat(0xD800);
        let s0 = vecs[0] - d800;
        let s1 = vecs[1] - d800;
        let s2 = vecs[2] - d800;
        let s3 = vecs[3] - d800;
        s0.simd_min(s1).simd_min(s2.simd_min(s3)).simd_lt(Self::splat(0x0800)).any()
    }
    #[inline(always)]
    unsafe fn any_surrogate8(ptr: *const u16) -> bool {
        let d800 = Self::splat(0xD800);
        // SAFETY: see the top of the file.
        unsafe {
            let s0 = Self::load(ptr) - d800;
            let s1 = Self::load(ptr.add(8)) - d800;
            let s2 = Self::load(ptr.add(16)) - d800;
            let s3 = Self::load(ptr.add(24)) - d800;
            let s4 = Self::load(ptr.add(32)) - d800;
            let s5 = Self::load(ptr.add(40)) - d800;
            let s6 = Self::load(ptr.add(48)) - d800;
            let s7 = Self::load(ptr.add(56)) - d800;
            let m0 = s0.simd_min(s1).simd_min(s2.simd_min(s3));
            let m1 = s4.simd_min(s5).simd_min(s6.simd_min(s7));
            m0.simd_min(m1).simd_lt(Self::splat(0x0800)).any()
        }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (Self::Mask, Self::Mask) {
        let masked = self & Self::splat(0xFC00);
        (masked.simd_eq(Self::splat(0xD800)), masked.simd_eq(Self::splat(0xDC00)))
    }
    #[inline(always)]
    unsafe fn replace(self, mask: Self::Mask) -> Self {
        mask.select(Self::splat(0xFFFD), self)
    }
}

/// See [`find_error_block`].
#[inline]
pub(crate) fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: see the top of the file.
    unsafe { find_error_block::<u8x16>(bytes) }
}

/// See [`locate_error_simd`].
#[cold]
#[inline(never)]
pub(crate) fn utf8_locate_error(bytes: &[u8], block: usize) -> crate::Utf8Error {
    // SAFETY: see the top of the file.
    unsafe { locate_error_simd::<u8x16>(bytes, block) }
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
    unsafe { to_well_formed_streaming_into::<u8x16>(bytes, first_block, out) }
}

/// See [`find_lone_generic`].
#[inline]
pub(crate) fn utf16_find_lone(s: &[u16]) -> Option<usize> {
    // SAFETY: see the top of the file.
    unsafe { find_lone_generic::<u16x8>(s) }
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
    // SAFETY: forwarded from the caller.
    unsafe { fix_generic::<u16x8, IN_PLACE>(src, dst, len, start) }
}
