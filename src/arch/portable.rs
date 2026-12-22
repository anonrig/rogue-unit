//! Backend built on the experimental `core::simd` portable SIMD API (nightly only).
//!
//! The same endian-independent source compiles to NEON on AArch64, SSE/AVX on x86/x86-64,
//! SIMD128 on WebAssembly, VMX/VSX on `powerpc64`/`powerpc64le`, z/Vector on `s390x`,
//! LSX on `loongarch64`, and RVV on `riscv64`. It is used by the dispatcher only on targets
//! without a hand-written backend, and is always available to the tests and benchmarks.
//!
//! `Simd::swizzle_dyn` looks up one byte at a time on the targets this is meant for, so the
//! general UTF-8 tier is the one without lookups.

use core::simd::{
    Mask, Select,
    cmp::{SimdOrd, SimdPartialEq, SimdPartialOrd},
    num::{SimdInt, SimdUint},
    simd_swizzle, u8x16, u16x8,
};

#[cfg(feature = "alloc")]
use crate::utf8::{lossy::Rewrite, simd::can_follow_without_lookup};
use crate::{
    utf8::simd::{Compare, Utf8Vector, check_without_lookup, load_short},
    utf16::simd::{REPLACEMENT, Utf16Mask, Utf16Vector},
};

// SAFETY (for every `unsafe` block in this file): `core::simd` compiles to whatever the
// target supports, so there is no CPU requirement. Pointer arguments are forwarded from
// callers which guarantee their validity.

/// `0xFF` in the lanes that are set in `mask`, `0x00` in the others.
#[inline(always)]
fn to_bytes(mask: Mask<i8, 16>) -> u8x16 {
    mask.to_simd().cast()
}

/// The `N` bytes (1 to 3) before the last 16, and those except the last `N`.
#[inline(always)]
fn prev_bytes<const N: usize>(this: u8x16, prev: u8x16) -> u8x16 {
    // Indices `0..16` select from `prev`, `16..32` from `this`.
    match N {
        1 => simd_swizzle!(
            prev,
            this,
            [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
        ),
        2 => simd_swizzle!(
            prev,
            this,
            [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
        ),
        3 => simd_swizzle!(
            prev,
            this,
            [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
        ),
        _ => unreachable!(),
    }
}

impl Utf8Vector for u8x16 {
    const LANES: usize = 16;
    type Tables = ();

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see the top of the file.
        Self::from_array(unsafe { ptr.cast::<[u8; 16]>().read_unaligned() })
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        // SAFETY: see the top of the file; `0 < len - offset < 16`.
        Self::from_array(unsafe { load_short(ptr.add(offset), len - offset) })
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        Self::splat(byte)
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
    unsafe fn max(self, other: Self) -> Self {
        self.simd_max(other)
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        self.simd_min(other)
    }
    #[inline(always)]
    unsafe fn eq(self, other: Self) -> Self {
        to_bytes(self.simd_eq(other))
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        SimdUint::saturating_sub(self, other)
    }
    #[inline(always)]
    unsafe fn saturating_add_signed(self, other: Self) -> Self {
        SimdInt::saturating_add(self.cast::<i8>(), other.cast::<i8>()).cast()
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        prev_bytes::<N>(self, prev)
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        self.simd_ne(Self::splat(0)).any()
    }
    #[inline(always)]
    unsafe fn any_sign(self) -> bool {
        self.cast::<i8>().is_negative().any()
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        self.simd_ne(Self::splat(0)).to_bitmask().trailing_zeros() as usize
    }
    #[inline(always)]
    unsafe fn tables() {}
    #[inline(always)]
    unsafe fn check((): &(), v: Self, p1: Self, p2: Self, p3: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { check_without_lookup(v, p1, p2, p3) }
    }

    utf8_backend!(@out_of_line u8x16);
}

impl Compare for u8x16 {
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        self & other
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        self & !other
    }
    #[inline(always)]
    unsafe fn gt_signed(self, other: Self) -> Self {
        to_bytes(self.cast::<i8>().simd_gt(other.cast::<i8>()))
    }
}

#[cfg(feature = "alloc")]
impl Rewrite for u8x16 {
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see the top of the file.
        unsafe { ptr.cast::<[u8; 16]>().write_unaligned(self.to_array()) }
    }
    #[inline(always)]
    unsafe fn sign_mask64(v: [Self; 4]) -> u64 {
        bitmask64(v.map(|v| v.cast::<i8>().is_negative()))
    }
    #[inline(always)]
    unsafe fn can_follow((): &(), v: Self, p1: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { can_follow_without_lookup(v, p1) }
    }
}

/// One bit for each of 64 lanes.
#[inline(always)]
fn bitmask64(masks: [Mask<i8, 16>; 4]) -> u64 {
    let [a, b, c, d] = masks.map(Mask::to_bitmask);
    a | (b << 16) | (c << 32) | (d << 48)
}

/// 16 code units, as they are in memory.
///
/// Surrogates are told by their high bytes, which one shuffle packs into one vector, so that one
/// instruction compares 16 code units.
#[derive(Clone, Copy)]
pub(crate) struct U16x16(u8x16, u8x16);

/// A mask with a byte (`0x00` or `0xFF`) for each of 16 code units.
#[derive(Clone, Copy)]
pub(crate) struct M16x16(u8x16);

impl U16x16 {
    /// The high byte of each code unit.
    #[inline(always)]
    fn high_bytes<const LE: bool>(self) -> u8x16 {
        if LE {
            simd_swizzle!(
                self.0,
                self.1,
                [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
            )
        } else {
            simd_swizzle!(
                self.0,
                self.1,
                [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
            )
        }
    }
}

impl Utf16Mask for M16x16 {
    #[inline(always)]
    unsafe fn splat(set: bool) -> Self {
        Self(u8x16::splat(if set { 0xFF } else { 0 }))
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
        Self(prev_bytes::<1>(self.0, prev.0))
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        Self(simd_swizzle!(self.0, next.0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]))
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        self.0.simd_ne(u8x16::splat(0)).any()
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        self.0[0] != 0
    }
    #[inline(always)]
    unsafe fn bitmask4(m: [Self; 4]) -> Option<u64> {
        Some(bitmask64(m.map(|m| m.0.simd_ne(u8x16::splat(0)))))
    }
}

impl<const LE: bool> Utf16Vector<LE> for U16x16 {
    type Mask = M16x16;
    type Probe = u8x16;
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        let ptr = ptr.cast::<u8>();
        // SAFETY: see the top of the file; 16 code units are 32 bytes.
        unsafe { Self(Utf8Vector::load(ptr), Utf8Vector::load(ptr.add(16))) }
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see the top of the file; 16 code units are 32 bytes.
        unsafe { ptr.cast::<[[u8; 16]; 2]>().write_unaligned([self.0.into(), self.1.into()]) }
    }
    #[inline(always)]
    unsafe fn probe(self) -> u8x16 {
        // The high byte of a surrogate is `0xD8..=0xDF`, which wraps to `0..=7`.
        self.high_bytes::<LE>() - u8x16::splat(0xD8)
    }
    #[inline(always)]
    unsafe fn combine(a: u8x16, b: u8x16) -> u8x16 {
        a.simd_min(b)
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: u8x16) -> bool {
        probe.simd_lt(u8x16::splat(8)).any()
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x16, M16x16) {
        let masked = self.high_bytes::<LE>() & u8x16::splat(0xFC);
        (
            M16x16(to_bytes(masked.simd_eq(u8x16::splat(0xD8)))),
            M16x16(to_bytes(masked.simd_eq(u8x16::splat(0xDC)))),
        )
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x16) -> Self {
        let mask = mask.0;
        let low = simd_swizzle!(mask, mask, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]);
        let high =
            simd_swizzle!(mask, mask, [8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15]);
        let [a, b] = if LE { REPLACEMENT.to_le_bytes() } else { REPLACEMENT.to_be_bytes() };
        let replacement = u8x16::from_array([a, b, a, b, a, b, a, b, a, b, a, b, a, b, a, b]);
        let select = |mask: u8x16, v: u8x16| (replacement & mask) | (v & !mask);
        Self(select(low, self.0), select(high, self.1))
    }

    utf16_backend!(@out_of_line U16x16);
}

/// 8 code units in 16-bit lanes, for inputs of 8 to 15.
#[derive(Clone, Copy)]
pub(crate) struct U16x8(u16x8);

/// `unit` in every lane, as it would be if loaded from memory.
#[inline(always)]
fn splat_unit<const LE: bool>(unit: u16) -> u16x8 {
    u16x8::splat(if LE { unit.to_le() } else { unit.to_be() })
}

impl Utf16Mask for Mask<i16, 8> {
    #[inline(always)]
    unsafe fn splat(set: bool) -> Self {
        Self::splat(set)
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
        // SAFETY: every lane of a mask is `0` or `-1`.
        unsafe { Self::from_simd_unchecked(shifted) }
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        let shifted = simd_swizzle!(self.to_simd(), next.to_simd(), [1, 2, 3, 4, 5, 6, 7, 8]);
        // SAFETY: every lane of a mask is `0` or `-1`.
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
}

impl<const LE: bool> Utf16Vector<LE> for U16x8 {
    type Mask = Mask<i16, 8>;
    type Probe = Mask<i16, 8>;
    const LANES: usize = 8;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see the top of the file.
        Self(u16x8::from_array(unsafe { ptr.cast::<[u16; 8]>().read_unaligned() }))
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see the top of the file.
        unsafe { ptr.cast::<[u16; 8]>().write_unaligned(self.0.to_array()) }
    }
    #[inline(always)]
    unsafe fn probe(self) -> Mask<i16, 8> {
        (self.0 & splat_unit::<LE>(0xF800)).simd_eq(splat_unit::<LE>(0xD800))
    }
    #[inline(always)]
    unsafe fn combine(a: Mask<i16, 8>, b: Mask<i16, 8>) -> Mask<i16, 8> {
        a | b
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: Mask<i16, 8>) -> bool {
        probe.any()
    }
    #[inline(always)]
    unsafe fn classify(self) -> (Mask<i16, 8>, Mask<i16, 8>) {
        let masked = self.0 & splat_unit::<LE>(0xFC00);
        (masked.simd_eq(splat_unit::<LE>(0xD800)), masked.simd_eq(splat_unit::<LE>(0xDC00)))
    }
    #[inline(always)]
    unsafe fn replace(self, mask: Mask<i16, 8>) -> Self {
        Self(mask.select(splat_unit::<LE>(REPLACEMENT), self.0))
    }

    utf16_backend!(@out_of_line U16x8);
}

utf8_backend!(u8x16, #[inline(always)]);
utf16_backend!(U16x16 | U16x8, #[inline(always)]);
