//! WebAssembly SIMD128 backend (`wasm32` and `wasm64` with `-C target-feature=+simd128`,
//! plus optional `+relaxed-simd`).
//!
//! Covers server/edge WebAssembly runtimes (Wasmtime/WASI, Cloudflare Workers, Fastly
//! Compute, Deno, Node.js, Bun) as well as browsers, on stable Rust. WebAssembly has no
//! runtime SIMD feature detection, so this backend is selected at compile time when
//! `simd128` is enabled.

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32 as arch;
#[cfg(target_arch = "wasm64")]
use core::arch::wasm64 as arch;

#[cfg(not(target_feature = "relaxed-simd"))]
use arch::v128_bitselect;
use arch::{
    i8x16_add, i8x16_bitmask, i8x16_eq, i8x16_lt, i8x16_ne, i8x16_shuffle, i8x16_splat, i8x16_sub,
    i8x16_swizzle, u8x16_extract_lane, u8x16_ge, u8x16_lt, u8x16_max, u8x16_min,
    u8x16_replace_lane, u8x16_shr, u8x16_splat, u8x16_sub_sat, u16x8_splat, v128, v128_and,
    v128_andnot, v128_any_true, v128_load, v128_or, v128_store, v128_xor,
};
#[cfg(target_feature = "relaxed-simd")]
use arch::{i8x16_relaxed_swizzle, i16x8_relaxed_laneselect};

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
// `wasm32` / `wasm64` targets with `simd128` enabled. Pointer arguments are forwarded from
// callers which guarantee their validity.

/// Shuffle indices for zero-padding a `1..=15`-byte tail from an overlapping 16-byte load:
/// `TAIL_SHUFFLE[16 - rem..32 - rem]` shifts the last `rem` bytes down to `0..rem` and fills
/// `rem..16` with `0x00` (because `i8x16.swizzle` returns `0` for indices `>= 16`).
static TAIL_SHUFFLE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
];

/// `v128` holding 16 bytes, for UTF-8.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x16(v128);

/// 16 UTF-16 code units loaded as two `v128` vectors (`lo` = units `0..8`, `hi` = `8..16`).
///
/// Classification extracts all 16 high bytes with a single `i8x16.shuffle` (`uzp2.16b` on
/// AArch64 hosts), doubling UTF-16 SIMD throughput to 16 code units per 128-bit instruction.
#[derive(Clone, Copy)]
pub(crate) struct U16x16 {
    lo: v128,
    hi: v128,
}

impl Utf8Vector for U8x16 {
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see the top of the file.
        Self(unsafe { v128_load(ptr.cast::<v128>()) })
    }
    #[cfg(feature = "alloc")]
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see the top of the file.
        unsafe { v128_store(ptr.cast::<v128>(), self.0) }
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        let rem = len - offset;
        // SAFETY: see the top of the file; `0 < rem < 16`.
        unsafe {
            if len >= 16 {
                let raw = v128_load(ptr.add(len - 16).cast::<v128>());
                let idx = v128_load(TAIL_SHUFFLE.as_ptr().add(16 - rem).cast::<v128>());
                Self(i8x16_swizzle(raw, idx))
            } else {
                let buf = load_short_padded::<16>(ptr.add(offset), rem);
                Self(v128_load(buf.as_ptr().cast::<v128>()))
            }
        }
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        Self(u8x16_splat(byte))
    }
    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see the top of the file; `table` is 16 bytes.
        Self(unsafe { v128_load(table.as_ptr().cast::<v128>()) })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        Self(v128_or(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        Self(v128_and(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        Self(v128_xor(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        Self(i8x16_add(self.0, other.0))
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
    unsafe fn shr4(self) -> Self {
        Self(u8x16_shr(self.0, 4))
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // Every caller passes indices `< 16`, so `i8x16.relaxed_swizzle` avoids x86 host
        // bounds-clamping instructions while staying identical for in-range indices.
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
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        Self(match N {
            1 => i8x16_shuffle::<15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30>(
                prev.0, self.0,
            ),
            2 => i8x16_shuffle::<14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(
                prev.0, self.0,
            ),
            3 => i8x16_shuffle::<13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28>(
                prev.0, self.0,
            ),
            _ => unreachable!(),
        })
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        Self(u8x16_sub_sat(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn ge(self, other: Self) -> Self {
        Self(u8x16_ge(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn eq(self, other: Self) -> Self {
        Self(i8x16_eq(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn is_cont(self) -> Self {
        // Signed `i8 < -64` is exact for unsigned `0x80..=0xBF`.
        Self(i8x16_lt(self.0, i8x16_splat(-64)))
    }
    #[inline(always)]
    unsafe fn is_cjk_lead(self) -> Self {
        // `i8x16.swizzle` returns 0 for any index `>= 16`, so `self - 0xE0` naturally isolates
        // `0xE0..=0xEF` and `CJK_LEAD_TABLE` masks out `0xE0` and `0xED`.
        // SAFETY: see the top of the file.
        let tbl = unsafe { Self::table(&CJK_LEAD_TABLE) };
        Self(i8x16_swizzle(tbl.0, i8x16_sub(self.0, u8x16_splat(0xE0))))
    }
    #[inline(always)]
    unsafe fn classify_block(v: [Self; 4]) -> BlockKind {
        // SAFETY: see the top of the file.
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
        i8x16_bitmask(self.0) == 0
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        v128_any_true(self.0)
    }
    #[inline(always)]
    unsafe fn any_ge(self, thresh: u8) -> bool {
        v128_any_true(u8x16_ge(self.0, u8x16_splat(thresh)))
    }
    #[inline(always)]
    unsafe fn any_lt(self, thresh: u8) -> bool {
        v128_any_true(u8x16_lt(self.0, u8x16_splat(thresh)))
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        i8x16_bitmask(i8x16_ne(self.0, u8x16_splat(0))).trailing_zeros() as usize
    }
    #[inline(always)]
    unsafe fn dispatch_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
        // SAFETY: see the top of the file.
        unsafe { wasm_find_error_non_ascii(ptr, len, offset) }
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
        unsafe { wasm_run_two_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        unsafe { wasm_run_three_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        unsafe { wasm_run_four_byte(ptr, len, offset, first, prev_input, prev_clean) }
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
        unsafe { wasm_run_general(ptr, len, offset, first, prev_input, prev_clean, blocks) }
    }
}

#[inline(never)]
unsafe fn wasm_find_error_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
    // SAFETY: see the top of the file.
    unsafe { find_error_non_ascii::<U8x16>(ptr, len, offset) }
}

#[inline(never)]
unsafe fn wasm_run_two_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x16; 4],
    prev_input: &mut U8x16,
    prev_clean: bool,
) -> bool {
    // SAFETY: see the top of the file.
    unsafe { run_two_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[inline(never)]
unsafe fn wasm_run_three_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x16; 4],
    prev_input: &mut U8x16,
    prev_clean: bool,
) -> bool {
    // SAFETY: see the top of the file.
    unsafe { run_three_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[inline(never)]
unsafe fn wasm_run_four_byte(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x16; 4],
    prev_input: &mut U8x16,
    prev_clean: bool,
) -> bool {
    // SAFETY: see the top of the file.
    unsafe { run_four_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
}

#[inline(never)]
unsafe fn wasm_run_general(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [U8x16; 4],
    prev_input: &mut U8x16,
    prev_clean: bool,
    blocks: usize,
) -> Option<usize> {
    // SAFETY: see the top of the file.
    unsafe { run_general_inline(ptr, len, offset, first, prev_input, prev_clean, blocks) }
}

/// A 16-lane UTF-16 mask: one byte (`0x00` or `0xFF`) per code unit.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x16(pub(crate) v128);

impl Utf16Mask for M16x16 {
    #[inline(always)]
    unsafe fn none() -> Self {
        Self(u8x16_splat(0))
    }
    #[inline(always)]
    unsafe fn from_last(last_set: bool) -> Self {
        let z = u8x16_splat(0);
        Self(if last_set { u8x16_replace_lane::<15>(z, 0xFF) } else { z })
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
        Self(i8x16_shuffle::<15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30>(
            prev.0, self.0,
        ))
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
    unsafe fn last_lane_set(self) -> bool {
        u8x16_extract_lane::<15>(self.0) != 0
    }
    #[inline(always)]
    unsafe fn first_set(self) -> usize {
        i8x16_bitmask(self.0).trailing_zeros() as usize
    }
    #[inline(always)]
    unsafe fn bitmask4(m: [Self; 4]) -> Option<u64> {
        let b0 = u64::from(i8x16_bitmask(m[0].0));
        let b1 = u64::from(i8x16_bitmask(m[1].0));
        let b2 = u64::from(i8x16_bitmask(m[2].0));
        let b3 = u64::from(i8x16_bitmask(m[3].0));
        Some(b0 | (b1 << 16) | (b2 << 32) | (b3 << 48))
    }
}

impl U16x16 {
    /// Extract the 16 high bytes of 16 little-endian UTF-16 code units into one `v128`.
    #[inline(always)]
    fn high_bytes(self) -> v128 {
        i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(self.lo, self.hi)
    }
}

impl Utf16Vector for U16x16 {
    type Mask = M16x16;
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see the top of the file; `ptr` is valid for 16 `u16`s (32 bytes).
        unsafe {
            Self { lo: v128_load(ptr.cast::<v128>()), hi: v128_load(ptr.add(8).cast::<v128>()) }
        }
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see the top of the file; `ptr` is valid for 16 `u16`s (32 bytes).
        unsafe {
            v128_store(ptr.cast::<v128>(), self.lo);
            v128_store(ptr.add(8).cast::<v128>(), self.hi);
        }
    }
    #[inline(always)]
    unsafe fn any_surrogate(self) -> bool {
        let s = i8x16_sub(self.high_bytes(), u8x16_splat(0xD8));
        v128_any_true(u8x16_lt(s, u8x16_splat(8)))
    }
    #[inline(always)]
    unsafe fn any_surrogate4(vecs: &[Self; 4]) -> bool {
        let d8 = u8x16_splat(0xD8);
        let s0 = i8x16_sub(vecs[0].high_bytes(), d8);
        let s1 = i8x16_sub(vecs[1].high_bytes(), d8);
        let s2 = i8x16_sub(vecs[2].high_bytes(), d8);
        let s3 = i8x16_sub(vecs[3].high_bytes(), d8);
        let min = u8x16_min(u8x16_min(s0, s1), u8x16_min(s2, s3));
        v128_any_true(u8x16_lt(min, u8x16_splat(8)))
    }
    #[inline(always)]
    unsafe fn any_surrogate8(ptr: *const u16) -> bool {
        // SAFETY: see the top of the file; `ptr` is valid for 128 `u16`s (256 bytes).
        unsafe {
            let d8 = u8x16_splat(0xD8);
            let s0 = i8x16_sub(Self::load(ptr).high_bytes(), d8);
            let s1 = i8x16_sub(Self::load(ptr.add(16)).high_bytes(), d8);
            let s2 = i8x16_sub(Self::load(ptr.add(32)).high_bytes(), d8);
            let s3 = i8x16_sub(Self::load(ptr.add(48)).high_bytes(), d8);
            let s4 = i8x16_sub(Self::load(ptr.add(64)).high_bytes(), d8);
            let s5 = i8x16_sub(Self::load(ptr.add(80)).high_bytes(), d8);
            let s6 = i8x16_sub(Self::load(ptr.add(96)).high_bytes(), d8);
            let s7 = i8x16_sub(Self::load(ptr.add(112)).high_bytes(), d8);
            let m0 = u8x16_min(u8x16_min(s0, s1), u8x16_min(s2, s3));
            let m1 = u8x16_min(u8x16_min(s4, s5), u8x16_min(s6, s7));
            v128_any_true(u8x16_lt(u8x16_min(m0, m1), u8x16_splat(8)))
        }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x16, M16x16) {
        let masked = v128_and(self.high_bytes(), u8x16_splat(0xFC));
        (M16x16(i8x16_eq(masked, u8x16_splat(0xD8))), M16x16(i8x16_eq(masked, u8x16_splat(0xDC))))
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x16) -> Self {
        let repl = u16x8_splat(0xFFFD);
        let lo_m = i8x16_shuffle::<0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7>(mask.0, mask.0);
        let hi_m = i8x16_shuffle::<8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15>(
            mask.0, mask.0,
        );
        #[cfg(target_feature = "relaxed-simd")]
        {
            Self {
                lo: i16x8_relaxed_laneselect(repl, self.lo, lo_m),
                hi: i16x8_relaxed_laneselect(repl, self.hi, hi_m),
            }
        }
        #[cfg(not(target_feature = "relaxed-simd"))]
        {
            Self {
                lo: v128_bitselect(repl, self.lo, lo_m),
                hi: v128_bitselect(repl, self.hi, hi_m),
            }
        }
    }
}

/// See [`find_error_block`].
#[inline]
pub(crate) fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: see the top of the file.
    unsafe { find_error_block::<U8x16>(bytes) }
}

/// See [`locate_error_simd`].
#[cold]
#[inline(never)]
pub(crate) fn utf8_locate_error(bytes: &[u8], block: usize) -> crate::Utf8Error {
    // SAFETY: see the top of the file.
    unsafe { locate_error_simd::<U8x16>(bytes, block) }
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
    unsafe { to_well_formed_streaming_into::<U8x16>(bytes, first_block, out) }
}

/// See [`find_lone_generic`].
#[inline]
pub(crate) fn utf16_find_lone(s: &[u16]) -> Option<usize> {
    // SAFETY: see the top of the file.
    unsafe { find_lone_generic::<U16x16>(s) }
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
    unsafe { fix_generic::<U16x16, IN_PLACE>(src, dst, len, start) }
}
