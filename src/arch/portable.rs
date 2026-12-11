//! Backend built on the experimental `core::simd` portable SIMD API (nightly only).
//!
//! The same source compiles to NEON on AArch64, SSE/AVX on x86-64, and SIMD128 on
//! WebAssembly. It is used by the dispatcher only on targets without a hand-written
//! backend, and is always available to the tests and benchmarks.

use core::simd::{
    Mask, Select,
    cmp::{SimdPartialEq, SimdPartialOrd},
    num::SimdUint,
    simd_swizzle, u8x16, u16x8,
};

use crate::{
    utf8::simd::{Utf8Vector, find_error_block},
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
    unsafe fn is_ascii(self) -> bool {
        self.simd_lt(Self::splat(0x80)).all()
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        self.simd_ne(Self::splat(0)).any()
    }
}

impl Utf16Mask for Mask<i16, 8> {
    #[inline(always)]
    unsafe fn none() -> Self {
        Self::splat(false)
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
    unsafe fn any(self) -> bool {
        Mask::any(self)
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        self.to_bitmask().trailing_zeros() as usize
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
    unsafe fn surrogates(self) -> Self::Mask {
        (self & Self::splat(0xF800)).simd_eq(Self::splat(0xD800))
    }
    #[inline(always)]
    unsafe fn highs(self) -> Self::Mask {
        (self & Self::splat(0xFC00)).simd_eq(Self::splat(0xD800))
    }
    #[inline(always)]
    unsafe fn lows(self) -> Self::Mask {
        (self & Self::splat(0xFC00)).simd_eq(Self::splat(0xDC00))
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
