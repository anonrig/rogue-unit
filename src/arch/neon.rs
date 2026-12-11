//! AArch64 NEON backend (every Apple Silicon Mac).
//!
//! NEON is part of the AArch64 baseline, so this backend needs no runtime detection.

use core::arch::aarch64::{
    uint8x16_t, uint8x16x2_t, uint16x8_t, vandq_u8, vandq_u16, vbicq_u8, vbicq_u16, vbslq_u8,
    vbslq_u16, vceqq_u8, vceqq_u16, vdupq_n_u8, vdupq_n_u16, veorq_u8, veorq_u16, vextq_u8,
    vget_lane_u64, vld1q_u8, vld1q_u16, vld2q_u8, vmaxvq_u8, vmaxvq_u32, vmovn_u16, vorrq_u8,
    vorrq_u16, vqsubq_u8, vqtbl1q_u8, vreinterpret_u64_u8, vreinterpretq_u16_u8,
    vreinterpretq_u32_u8, vreinterpretq_u32_u16, vshrn_n_u16, vshrq_n_u8, vst1q_u16, vst2q_u8,
};

use crate::{
    utf8::simd::{Utf8Vector, find_error_block},
    utf16::simd::{Utf16Mask, Utf16Vector, find_lone as find_lone_generic, fix as fix_generic},
};

// SAFETY (for every `unsafe` block in this file): this module is only compiled for
// AArch64 targets with NEON enabled, so the NEON intrinsics are always available.
// Pointer arguments are forwarded from callers which guarantee their validity.

impl Utf8Vector for uint8x16_t {
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vld1q_u8(ptr) }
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
    unsafe fn is_ascii(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vmaxvq_u8(self) < 0x80 }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // A 32-bit horizontal max is cheaper than an 8-bit one on Apple cores.
        // SAFETY: see the top of the file.
        unsafe { vmaxvq_u32(vreinterpretq_u32_u8(self)) != 0 }
    }
}

/// 16 UTF-16 code units, de-interleaved by `vld2q_u8` into their low bytes (`.0.0[0]`)
/// and high bytes (`.0.0[1]`). Every question the algorithm asks is answered by the high
/// byte alone, so one 16-byte operation classifies 16 code units.
#[derive(Clone, Copy)]
pub(crate) struct U16x16(uint8x16x2_t);

impl Utf16Mask for uint8x16_t {
    #[inline(always)]
    unsafe fn none() -> Self {
        // SAFETY: see the top of the file.
        unsafe { vdupq_n_u8(0) }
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
    unsafe fn any(self) -> bool {
        // A 32-bit horizontal max is cheaper than an 8-bit one on Apple cores.
        // SAFETY: see the top of the file.
        unsafe { vmaxvq_u32(vreinterpretq_u32_u8(self)) != 0 }
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        // Narrow each byte to 4 bits: lane `k` becomes bits `4k..4k + 4` of a `u64`.
        // SAFETY: see the top of the file.
        let bits = unsafe {
            vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(self))))
        };
        (bits.trailing_zeros() / 4) as usize
    }
}

impl U16x16 {
    /// Lanes whose high byte, masked with `mask`, equals `value`.
    #[inline(always)]
    unsafe fn high_byte_is(self, mask: u8, value: u8) -> uint8x16_t {
        // SAFETY: see the top of the file.
        unsafe { vceqq_u8(vandq_u8(self.0.1, vdupq_n_u8(mask)), vdupq_n_u8(value)) }
    }
}

impl Utf16Vector for U16x16 {
    type Mask = uint8x16_t;
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see the top of the file; 16 `u16`s are 32 bytes.
        Self(unsafe { vld2q_u8(ptr.cast::<u8>()) })
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see the top of the file; re-interleaves the bytes.
        unsafe { vst2q_u8(ptr.cast::<u8>(), self.0) }
    }
    #[inline(always)]
    unsafe fn surrogates(self) -> uint8x16_t {
        // SAFETY: see the top of the file.
        unsafe { self.high_byte_is(0xF8, 0xD8) }
    }
    #[inline(always)]
    unsafe fn highs(self) -> uint8x16_t {
        // SAFETY: see the top of the file.
        unsafe { self.high_byte_is(0xFC, 0xD8) }
    }
    #[inline(always)]
    unsafe fn lows(self) -> uint8x16_t {
        // SAFETY: see the top of the file.
        unsafe { self.high_byte_is(0xFC, 0xDC) }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: uint8x16_t) -> Self {
        // U+FFFD is low byte 0xFD, high byte 0xFF.
        // SAFETY: see the top of the file.
        unsafe {
            Self(uint8x16x2_t(vbslq_u8(mask, vdupq_n_u8(0xFD), self.0.0), vorrq_u8(mask, self.0.1)))
        }
    }
}

/// 8 UTF-16 code units in 16-bit lanes. Used to replace lone surrogates, and to find them
/// in inputs too short for [`U16x16`] (10 to 17 code units).
#[derive(Clone, Copy)]
pub(crate) struct U16x8(uint16x8_t);

impl Utf16Mask for uint16x8_t {
    #[inline(always)]
    unsafe fn none() -> Self {
        // SAFETY: see the top of the file.
        unsafe { vdupq_n_u16(0) }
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
    unsafe fn any(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vmaxvq_u32(vreinterpretq_u32_u16(self)) != 0 }
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        // Narrow each 16-bit lane to 8 bits: lane `k` becomes byte `k` of a `u64`.
        // SAFETY: see the top of the file.
        let bits = unsafe { vget_lane_u64::<0>(vreinterpret_u64_u8(vmovn_u16(self))) };
        (bits.trailing_zeros() / 8) as usize
    }
}

impl U16x8 {
    /// Lanes which, masked with `mask`, equal `value`.
    #[inline(always)]
    unsafe fn masked_is(self, mask: u16, value: u16) -> uint16x8_t {
        // SAFETY: see the top of the file.
        unsafe { vceqq_u16(vandq_u16(self.0, vdupq_n_u16(mask)), vdupq_n_u16(value)) }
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
    unsafe fn surrogates(self) -> uint16x8_t {
        // SAFETY: see the top of the file.
        unsafe { self.masked_is(0xF800, 0xD800) }
    }
    #[inline(always)]
    unsafe fn highs(self) -> uint16x8_t {
        // SAFETY: see the top of the file.
        unsafe { self.masked_is(0xFC00, 0xD800) }
    }
    #[inline(always)]
    unsafe fn lows(self) -> uint16x8_t {
        // SAFETY: see the top of the file.
        unsafe { self.masked_is(0xFC00, 0xDC00) }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: uint16x8_t) -> Self {
        // SAFETY: see the top of the file.
        Self(unsafe { vbslq_u16(mask, vdupq_n_u16(0xFFFD), self.0) })
    }
}

/// Inputs shorter than this use [`U16x8`] instead of [`U16x16`].
const SHORT_UTF16: usize = U16x16::LANES + 2;

/// See [`find_error_block`].
#[inline]
pub(crate) fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: see the top of the file.
    unsafe { find_error_block::<uint8x16_t>(bytes) }
}

/// See [`find_lone_generic`].
#[inline]
pub(crate) fn utf16_find_lone(s: &[u16]) -> Option<usize> {
    // SAFETY: see the top of the file.
    unsafe {
        if s.len() < SHORT_UTF16 {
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
    // `U16x16`'s de-interleaving store (`vst2q_u8`) costs more than its narrower
    // comparisons save when every block is written, so replacing uses 16-bit lanes.
    unsafe { fix_generic::<U16x8, IN_PLACE>(src, dst, len, start) }
}
