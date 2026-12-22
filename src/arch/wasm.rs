//! WebAssembly SIMD128 backend (`wasm32` and `wasm64` with `-C target-feature=+simd128`,
//! plus optional `+relaxed-simd`).
//!
//! Covers server/edge WebAssembly runtimes (Wasmtime/WASI, Cloudflare Workers, Fastly
//! Compute, Deno, Node.js, Bun) as well as browsers, on stable Rust. WebAssembly has no
//! runtime SIMD feature detection, so this backend is selected at compile time when
//! `simd128` is enabled.
//!
//! The instructions are chosen by what V8 turns them into on both x86-64 and AArch64. On the
//! latter, `i8x16.bitmask` takes about 7 instructions and `v128.any_true` 2, so the former is
//! only used where a bit for each lane is needed.

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32 as arch;
#[cfg(target_arch = "wasm64")]
use core::arch::wasm64 as arch;

#[cfg(not(target_feature = "relaxed-simd"))]
use arch::v128_bitselect;
use arch::{
    i8x16_add_sat, i8x16_bitmask, i8x16_eq, i8x16_ne, i8x16_shuffle, i8x16_splat, i8x16_sub,
    i8x16_swizzle, i16x8_eq, i16x8_extend_high_i8x16, i16x8_extend_low_i8x16, i16x8_extract_lane,
    u8x16_extract_lane, u8x16_max, u8x16_min, u8x16_shr, u8x16_splat, u8x16_sub_sat, u16x8_splat,
    v128, v128_and, v128_andnot, v128_any_true, v128_load, v128_or, v128_store, v128_xor,
};
#[cfg(target_feature = "relaxed-simd")]
use arch::{i8x16_relaxed_swizzle, i16x8_relaxed_laneselect};

use core::hint::black_box;

#[cfg(feature = "alloc")]
use crate::utf8::lossy::Rewrite;
use crate::{
    utf8::simd::{KeiserLemire, Lookup, Utf8Vector, load_short},
    utf16::{
        scalar::{is_high, read},
        simd::{REPLACEMENT, Utf16Mask, Utf16Vector},
    },
};

// SAFETY (for every `unsafe` block in this file): this module is only compiled for
// `wasm32` / `wasm64` targets with `simd128` enabled. Pointer arguments are forwarded from
// callers which guarantee their validity.

/// Shuffle indices for zero-padding a `1..=15`-byte tail from an overlapping 16-byte load:
/// `TAIL_SHUFFLE[16 - rem..32 - rem]` shifts the last `rem` bytes down to `0..rem` and fills
/// `rem..16` with `0x00` (because `i8x16.swizzle` returns `0` for indices `>= 16`).
static TAIL_SHUFFLE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
];

/// 16 bytes, for UTF-8.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x16(v128);

impl Utf8Vector for U8x16 {
    const LANES: usize = 16;
    type Tables = KeiserLemire<Self>;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see the top of the file.
        Self(unsafe { v128_load(ptr.cast()) })
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        let rem = len - offset;
        // SAFETY: see the top of the file; `0 < rem < 16`.
        unsafe {
            if len >= 16 {
                let indices = Self::load(TAIL_SHUFFLE.as_ptr().add(16 - rem));
                Self(i8x16_swizzle(Self::load(ptr.add(len - 16)).0, indices.0))
            } else {
                Self::load(load_short(ptr.add(offset), rem).as_ptr())
            }
        }
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        Self(u8x16_splat(byte))
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        Self(v128_or(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        Self(v128_xor(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        Self(u8x16_max(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        Self(u8x16_min(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn eq(self, other: Self) -> Self {
        Self(i8x16_eq(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        Self(u8x16_sub_sat(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn saturating_add_signed(self, other: Self) -> Self {
        Self(i8x16_add_sat(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        let (a, b) = (prev.0, self.0);
        Self(match N {
            1 => i8x16_shuffle::<15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30>(
                a, b,
            ),
            2 => i8x16_shuffle::<14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(
                a, b,
            ),
            3 => i8x16_shuffle::<13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28>(
                a, b,
            ),
            _ => unreachable!(),
        })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        v128_any_true(self.0)
    }
    #[inline(always)]
    unsafe fn any_sign(self) -> bool {
        v128_any_true(v128_and(self.0, u8x16_splat(0x80)))
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        i8x16_bitmask(i8x16_ne(self.0, u8x16_splat(0))).trailing_zeros() as usize
    }
    #[inline(always)]
    unsafe fn tables() -> KeiserLemire<Self> {
        // SAFETY: see the top of the file.
        unsafe { KeiserLemire::new() }
    }
    #[inline(always)]
    unsafe fn check(t: &KeiserLemire<Self>, v: Self, p1: Self, p2: Self, p3: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { t.check(v, p1, p2, p3) }
    }

    utf8_backend!(@out_of_line U8x16);
}

impl Lookup for U8x16 {
    const HAS_GE: bool = false;

    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see the top of the file; `table` is 16 bytes.
        unsafe { Self::load(table.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // The indices are `< 16`. For those `i8x16.relaxed_swizzle` is the same, and on x86 it
        // needs no instruction to clamp them.
        #[cfg(target_feature = "relaxed-simd")]
        {
            Self(i8x16_relaxed_swizzle(table.0, self.0))
        }
        #[cfg(not(target_feature = "relaxed-simd"))]
        {
            Self(i8x16_swizzle(table.0, self.0))
        }
    }
    #[inline(always)]
    unsafe fn high_nibble(self, _mask: Self) -> Self {
        Self(u8x16_shr(self.0, 4))
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        Self(v128_and(self.0, other.0))
    }
}

#[cfg(feature = "alloc")]
impl Rewrite for U8x16 {
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see the top of the file.
        unsafe { v128_store(ptr.cast(), self.0) }
    }
    #[inline(always)]
    unsafe fn sign_mask64(v: [Self; 4]) -> u64 {
        bitmask64(v[0].0, v[1].0, v[2].0, v[3].0)
    }
    #[inline(always)]
    unsafe fn can_follow(t: &KeiserLemire<Self>, v: Self, p1: Self) -> Self {
        // SAFETY: see the top of the file.
        Self(i8x16_eq(unsafe { t.pairs(v, p1) }.0, u8x16_splat(0)))
    }
}

/// The sign bits of 64 bytes.
#[inline(always)]
fn bitmask64(a: v128, b: v128, c: v128, d: v128) -> u64 {
    let low = u64::from(i8x16_bitmask(a)) | (u64::from(i8x16_bitmask(b)) << 16);
    let high = u64::from(i8x16_bitmask(c)) | (u64::from(i8x16_bitmask(d)) << 16);
    low | (high << 32)
}

/// Each lane of `v` replaced by the one of `with` where `mask` is set.
#[inline(always)]
fn select(mask: v128, with: v128, v: v128) -> v128 {
    // Every lane of `mask` is all ones or all zeros, so the relaxed instruction is the same.
    #[cfg(target_feature = "relaxed-simd")]
    {
        i16x8_relaxed_laneselect(with, v, mask)
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    {
        v128_bitselect(with, v, mask)
    }
}

/// `byte` in every lane, in a local.
///
/// LLVM likes to repeat a `v128.const` in a loop instead, and engines do not move it out of
/// there. V8 needs up to three instructions for one on x86-64.
#[inline(always)]
fn splat_local(byte: u8) -> v128 {
    u8x16_splat(black_box(byte))
}

/// `unit` in every lane, as it would be if loaded from memory.
#[inline(always)]
fn splat_unit<const LE: bool>(unit: u16) -> v128 {
    u16x8_splat(if LE { unit } else { unit.swap_bytes() })
}

/// 16 code units, as they are in memory.
///
/// Surrogates are told by their high bytes, which one `i8x16.shuffle` packs into one vector
/// (`uzp2` on AArch64), so that one instruction compares 16 code units.
#[derive(Clone, Copy)]
pub(crate) struct U16x16(v128, v128);

/// A mask with a byte (`0x00` or `0xFF`) for each of 16 code units.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x16(v128);

impl U16x16 {
    /// The high byte of each code unit.
    #[inline(always)]
    fn high_bytes<const LE: bool>(self) -> v128 {
        let (a, b) = (self.0, self.1);
        if LE {
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(a, b)
        } else {
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(a, b)
        }
    }
}

impl Utf16Mask for M16x16 {
    #[inline(always)]
    unsafe fn splat(set: bool) -> Self {
        Self(i8x16_splat(-i8::from(set)))
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        Self(v128_or(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        Self(v128_xor(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        // `v128_andnot(a, b)` is `a & !b`.
        Self(v128_andnot(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see the top of the file.
        Self(unsafe { U8x16(self.0).prev::<1>(U8x16(prev.0)) }.0)
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        Self(i8x16_shuffle::<1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16>(self.0, next.0))
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        v128_any_true(self.0)
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        u8x16_extract_lane::<0>(self.0) != 0
    }
    #[inline(always)]
    unsafe fn bitmask4(m: [Self; 4]) -> Option<u64> {
        Some(bitmask64(m[0].0, m[1].0, m[2].0, m[3].0))
    }
    #[inline(always)]
    fn take_lane(bitmask: &mut u64) -> usize {
        // The highest bit, because V8 calls a C function to count zeros from the other end on
        // AArch64, and that makes it slow to do anything else in the same loop, too.
        let zeros = bitmask.leading_zeros();
        *bitmask &= u64::MAX >> 1 >> zeros;
        63 - zeros as usize
    }
}

impl<const LE: bool> Utf16Vector<LE> for U16x16 {
    type Mask = M16x16;
    type Probe = v128;
    const LANES: usize = 16;
    const ONE_LOOP: bool = true;
    const PATIENCE: usize = 8;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see the top of the file; 16 code units are two vectors.
        unsafe { Self(v128_load(ptr.cast()), v128_load(ptr.add(8).cast())) }
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see the top of the file; 16 code units are two vectors.
        unsafe {
            v128_store(ptr.cast(), self.0);
            v128_store(ptr.add(8).cast(), self.1);
        }
    }
    #[inline(always)]
    unsafe fn probe(self) -> v128 {
        // The high byte of a surrogate is `0xD8..=0xDF`, which wraps to `0..=7`.
        i8x16_sub(self.high_bytes::<LE>(), u8x16_splat(0xD8))
    }
    #[inline(always)]
    unsafe fn combine(a: v128, b: v128) -> v128 {
        u8x16_min(a, b)
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: v128) -> bool {
        v128_any_true(u8x16_sub_sat(u8x16_splat(8), probe))
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x16, M16x16) {
        let masked = v128_and(self.high_bytes::<LE>(), u8x16_splat(0xFC));
        (M16x16(i8x16_eq(masked, u8x16_splat(0xD8))), M16x16(i8x16_eq(masked, u8x16_splat(0xDC))))
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x16) -> Self {
        // Sign extension duplicates each byte of the mask. It is a single instruction on AArch64,
        // unlike the shuffle that does the same, which V8 needs to make a table for.
        let (low, high) = (i16x8_extend_low_i8x16(mask.0), i16x8_extend_high_i8x16(mask.0));
        let replacement = splat_unit::<LE>(REPLACEMENT);
        Self(select(low, replacement, self.0), select(high, replacement, self.1))
    }
    #[inline(always)]
    unsafe fn all_paired<const COPY: bool>(src: *const u16, dst: *mut u16, blocks: usize) -> bool {
        // The provided method, but with the constants in locals.
        // SAFETY: see the top of the file.
        unsafe {
            let (mask, high, low) = (splat_local(0xFC), splat_local(0xD8), splat_local(0xDC));
            let classify = |at: usize| {
                let v = <Self as Utf16Vector<LE>>::load(src.add(at));
                if COPY {
                    <Self as Utf16Vector<LE>>::store(v, dst.add(at));
                }
                let masked = v128_and(v.high_bytes::<LE>(), mask);
                (M16x16(i8x16_eq(masked, high)), M16x16(i8x16_eq(masked, low)))
            };
            let mut prev = M16x16::splat(is_high(read::<LE>(src.sub(1))));
            let mut mismatch = M16x16::splat(false);
            for at in (0..blocks * 64).step_by(64) {
                let ((h0, l0), (h1, l1)) = (classify(at), classify(at + 16));
                let ((h2, l2), (h3, l3)) = (classify(at + 32), classify(at + 48));
                let first = h0.prev1(prev).xor(l0).or(h1.prev1(h0).xor(l1));
                let last = h2.prev1(h1).xor(l2).or(h3.prev1(h2).xor(l3));
                mismatch = mismatch.or(first.or(last));
                prev = h3;
            }
            !mismatch.any()
        }
    }

    utf16_backend!(@out_of_line U16x16);
}

/// 8 code units in 16-bit lanes, for inputs of 8 to 15.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U16x8(v128);

/// A mask: each 16-bit lane all ones or all zeros.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x8(v128);

impl Utf16Mask for M16x8 {
    #[inline(always)]
    unsafe fn splat(set: bool) -> Self {
        Self(i8x16_splat(-i8::from(set)))
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        Self(v128_or(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        Self(v128_xor(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        Self(v128_andnot(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see the top of the file.
        Self(unsafe { U8x16(self.0).prev::<2>(U8x16(prev.0)) }.0)
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        Self(i8x16_shuffle::<2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17>(
            self.0, next.0,
        ))
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        v128_any_true(self.0)
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        i16x8_extract_lane::<0>(self.0) != 0
    }
}

impl<const LE: bool> Utf16Vector<LE> for U16x8 {
    type Mask = M16x8;
    type Probe = v128;
    const LANES: usize = 8;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see the top of the file.
        Self(unsafe { v128_load(ptr.cast()) })
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see the top of the file.
        unsafe { v128_store(ptr.cast(), self.0) }
    }
    #[inline(always)]
    unsafe fn probe(self) -> v128 {
        i16x8_eq(v128_and(self.0, splat_unit::<LE>(0xF800)), splat_unit::<LE>(0xD800))
    }
    #[inline(always)]
    unsafe fn combine(a: v128, b: v128) -> v128 {
        v128_or(a, b)
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: v128) -> bool {
        v128_any_true(probe)
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x8, M16x8) {
        let masked = v128_and(self.0, splat_unit::<LE>(0xFC00));
        (
            M16x8(i16x8_eq(masked, splat_unit::<LE>(0xD800))),
            M16x8(i16x8_eq(masked, splat_unit::<LE>(0xDC00))),
        )
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x8) -> Self {
        Self(select(mask.0, splat_unit::<LE>(REPLACEMENT), self.0))
    }

    utf16_backend!(@out_of_line U16x8);
}

utf8_backend!(U8x16, #[inline(always)]);
utf16_backend!(U16x16 | U16x8, #[inline(always)]);
