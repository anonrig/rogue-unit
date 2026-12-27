//! AArch64 NEON backend (AWS Graviton, Ampere, Nvidia Grace, Apple Silicon, etc.).
//!
//! NEON is part of the AArch64 baseline, so this backend needs no runtime detection.

use core::arch::aarch64::{
    uint8x16_t, uint16x8_t, vabaq_u8, vabdq_u8, vaddq_u8, vandq_u8, vandq_u16, vbicq_u8, vbicq_u16,
    vbslq_u8, vbslq_u16, vceqq_u8, vceqq_u16, vcgeq_u8, vcgtq_u8, vcltzq_s8, vdupq_n_u8,
    vdupq_n_u16, veorq_u8, veorq_u16, vextq_u8, vextq_u16, vget_lane_u64, vgetq_lane_u8,
    vgetq_lane_u16, vgetq_lane_u64, vld1q_u8, vmaxq_u8, vmaxvq_u8, vminq_u8, vminvq_u8, vorrq_u8,
    vorrq_u16, vpmaxq_u32, vqaddq_s8, vqsubq_u8, vqtbl1q_u8, vreinterpret_u64_u8,
    vreinterpretq_s8_u8, vreinterpretq_u8_s8, vreinterpretq_u8_u16, vreinterpretq_u16_u8,
    vreinterpretq_u32_u8, vreinterpretq_u64_u8, vreinterpretq_u64_u32, vshrn_n_u16, vshrq_n_u8,
    vsriq_n_u8, vst1q_u8, vsubq_u8, vtstq_u8, vuzp1q_u8, vuzp2q_u8, vzip1q_u8, vzip2q_u8,
};
use core::arch::asm;

#[cfg(feature = "alloc")]
use core::arch::aarch64::{vceqzq_u8, vpaddq_u8};

#[cfg(feature = "alloc")]
use crate::utf8::lossy::Rewrite;
use crate::{
    utf8::simd::{BlockKind, KeiserLemire, Lookup, Utf8Vector, load_short},
    utf16::{
        scalar::{is_high, read},
        simd::{REPLACEMENT, Utf16Mask, Utf16Vector, load4, store4},
    },
};

// SAFETY (for every `unsafe` block in this file): this module is only compiled for
// AArch64 targets with NEON enabled, so the NEON intrinsics are always available.
// Pointer arguments are forwarded from callers which guarantee their validity.

/// Shuffle indices for zero-padding a `1..=15`-byte tail from an overlapping 16-byte load:
/// `TAIL_SHUFFLE[16 - rem..32 - rem]` shifts the last `rem` bytes down to `0..rem` and fills
/// `rem..16` with `0x00` (because `vqtbl1q_u8` returns `0` for indices `>= 16`).
static TAIL_SHUFFLE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
];

impl Utf8Vector for uint8x16_t {
    const LANES: usize = 16;
    type Tables = KeiserLemire<Self>;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vld1q_u8(ptr) }
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        let rem = len - offset;
        // SAFETY: see the top of the file; `0 < rem < 16`.
        unsafe {
            if len >= 16 {
                let raw = vld1q_u8(ptr.add(len - 16));
                let idx = vld1q_u8(TAIL_SHUFFLE.as_ptr().add(16 - rem));
                vqtbl1q_u8(raw, idx)
            } else {
                vld1q_u8(load_short(ptr.add(offset), rem).as_ptr())
            }
        }
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vdupq_n_u8(byte) }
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
    unsafe fn max(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vmaxq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vminq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn eq(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vceqq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vqsubq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn saturating_add_signed(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe {
            vreinterpretq_u8_s8(vqaddq_s8(vreinterpretq_s8_u8(self), vreinterpretq_s8_u8(other)))
        }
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
    unsafe fn any(self) -> bool {
        // `vpmaxq_u32` + `fmov` avoids LLVM's `cmtst.4s + addp.2d` / `umaxv` sequences and
        // prevents mask re-canonicalization (`shl #7; cmlt #0`).
        // SAFETY: see the top of the file.
        unsafe {
            let u = vreinterpretq_u32_u8(self);
            vgetq_lane_u64::<0>(vreinterpretq_u64_u32(vpmaxq_u32(u, u))) != 0
        }
    }
    #[inline(always)]
    unsafe fn any_sign(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { Utf8Vector::any(vcltzq_s8(vreinterpretq_s8_u8(self))) }
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        // Narrow each lane to 4 bits: lane `k` becomes bits `4k..4k + 4` of a `u64`.
        // SAFETY: see the top of the file.
        let bits = unsafe {
            let nibbles = vshrn_n_u16::<4>(vreinterpretq_u16_u8(vtstq_u8(self, self)));
            u64::from_le(vget_lane_u64::<0>(vreinterpret_u64_u8(nibbles)))
        };
        (bits.trailing_zeros() / 4) as usize
    }
    #[inline(always)]
    unsafe fn classify(self) -> BlockKind {
        // SAFETY: see the top of the file.
        match unsafe { vmaxvq_u8(self) } {
            0x00..=0x7F => BlockKind::Ascii,
            0x80..=0xDF => BlockKind::TwoByte,
            0xE0..=0xEF => BlockKind::ThreeByte,
            0xF0..=0xFF => BlockKind::General,
        }
    }
    #[inline(always)]
    unsafe fn long_run(ptr: *const u8, len: usize, off: usize, three: bool) -> usize {
        if off < 64 || len - off < LONG_LEAST {
            return off;
        }
        // SAFETY: forwarded from the caller.
        unsafe {
            if three { long_run::<true>(ptr, len, off) } else { long_run::<false>(ptr, len, off) }
        }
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

    utf8_backend!(@out_of_line uint8x16_t);
}

impl Lookup for uint8x16_t {
    const HAS_GE: bool = true;

    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see the top of the file; `table` is 16 bytes.
        unsafe { vld1q_u8(table.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vqtbl1q_u8(table, self) }
    }
    #[inline(always)]
    unsafe fn high_nibble(self, _mask: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vshrq_n_u8::<4>(self) }
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vandq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn ge(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vcgeq_u8(self, other) }
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vaddq_u8(self, other) }
    }
}

#[cfg(feature = "alloc")]
impl Rewrite for uint8x16_t {
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see the top of the file.
        unsafe { vst1q_u8(ptr, self) }
    }
    #[inline(always)]
    unsafe fn sign_mask64(v: [Self; 4]) -> u64 {
        // SAFETY: see the top of the file.
        unsafe { bitmask64(v.map(|v| vcltzq_s8(vreinterpretq_s8_u8(v)))) }
    }
    #[inline(always)]
    unsafe fn can_follow(t: &KeiserLemire<Self>, v: Self, p1: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vceqzq_u8(t.pairs(v, p1)) }
    }
}

/// One bit for each of the 64 bytes of `mask`, which must all be `0x00` or `0xFF`.
#[cfg(feature = "alloc")]
#[inline(always)]
unsafe fn bitmask64(mask: [uint8x16_t; 4]) -> u64 {
    static BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: see the top of the file; `BITS` is 16 bytes.
    unsafe {
        let bits = vld1q_u8(BITS.as_ptr());
        let [a, b, c, d] = mask.map(|mask| vandq_u8(mask, bits));
        let sum = vpaddq_u8(vpaddq_u8(a, b), vpaddq_u8(c, d));
        u64::from_le(vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(sum, sum))))
    }
}

/// `mask`, but LLVM does not know anymore that each lane is all ones or all zeros. It would use
/// that to "simplify" what is done with the mask, to two or three times as many instructions.
#[inline(always)]
unsafe fn opaque(mut mask: uint8x16_t) -> uint8x16_t {
    // SAFETY: this is no instruction at all.
    unsafe { asm!("/* {:v} */", inout(vreg) mask, options(pure, nomem, nostack, preserves_flags)) };
    mask
}

/// 16 code units, as they are in memory.
///
/// Surrogates are told by their high bytes, which one `uzp2` (or `uzp1`, if they come first)
/// packs into one vector, so that one instruction compares 16 code units. Stores are plain
/// `stp`s.
#[derive(Clone, Copy)]
pub(crate) struct U16x16(uint8x16_t, uint8x16_t);

impl U16x16 {
    /// The high byte of each code unit.
    #[inline(always)]
    unsafe fn high_bytes<const LE: bool>(self) -> uint8x16_t {
        // SAFETY: see the top of the file.
        unsafe { if LE { vuzp2q_u8(self.0, self.1) } else { vuzp1q_u8(self.0, self.1) } }
    }
}

impl Utf16Mask for uint8x16_t {
    #[inline(always)]
    unsafe fn splat(set: bool) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vdupq_n_u8(if set { 0xFF } else { 0 }) }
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
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vextq_u8::<15>(prev, self) }
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vextq_u8::<1>(self, next) }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { Utf8Vector::any(self) }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vgetq_lane_u8::<0>(self) != 0 }
    }
    #[inline(always)]
    unsafe fn differ4(a: [Self; 4], b: [Self; 4]) -> bool {
        // `uaba` (add the absolute difference) does the work of an `eor` and an `orr`. It adds 255
        // to a lane that differs, which is -1, so 4 of them cannot cancel each other out.
        // SAFETY: see the top of the file.
        unsafe {
            let first = vabaq_u8(vabdq_u8(a[0], b[0]), a[1], b[1]);
            Utf8Vector::any(vabaq_u8(vabaq_u8(first, a[2], b[2]), a[3], b[3]))
        }
    }
    #[inline(always)]
    unsafe fn bitmask4(m: [Self; 4]) -> Option<u64> {
        // Each byte gets the bits of one lane of the 4 masks, twice, and `shrn` drops one of those.
        // In assembly, because LLVM knows what is in the masks, and makes something longer of it.
        let [mut m0, mut m1, mut m2, mut m3] = m;
        // SAFETY: see the top of the file.
        unsafe {
            asm!(
                "sri {m3:v}.16b, {m2:v}.16b, #1",
                "sri {m1:v}.16b, {m0:v}.16b, #1",
                "sri {m3:v}.16b, {m1:v}.16b, #2",
                "sri {m3:v}.16b, {m3:v}.16b, #4",
                "shrn {m3:v}.8b, {m3:v}.8h, #4",
                m0 = inout(vreg) m0,
                m1 = inout(vreg) m1,
                m2 = inout(vreg) m2,
                m3 = inout(vreg) m3,
                options(pure, nomem, nostack, preserves_flags)
            );
            let _ = (m0, m1, m2);
            Some(u64::from_le(vgetq_lane_u64::<0>(vreinterpretq_u64_u8(m3))))
        }
    }
    #[inline(always)]
    fn take_lane(bitmask: &mut u64) -> usize {
        // The highest bit, because it takes two instructions to count zeros from the other end. Bit
        // `4 * j + k` is for lane `j` of `m[k]`, so with this many zeros before it, `j` is
        // `15 - zeros / 4` and `k` is `3 - zeros % 4`.
        let zeros = bitmask.leading_zeros();
        *bitmask &= u64::MAX >> 1 >> zeros;
        63 - (zeros % 4 * 16 + zeros / 4) as usize
    }
}

impl<const LE: bool> Utf16Vector<LE> for U16x16 {
    type Mask = uint8x16_t;
    type Probe = uint8x16_t;
    const LANES: usize = 16;
    const ONE_LOOP: bool = true;
    // Measured on an Apple M5. CPUs that are not as wide most likely have less to lose.
    const PATIENCE: usize = if cfg!(target_vendor = "apple") { 16 } else { 8 };

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        let ptr = ptr.cast::<u8>();
        // SAFETY: see the top of the file; 16 code units are 32 bytes.
        unsafe { Self(vld1q_u8(ptr), vld1q_u8(ptr.add(16))) }
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        let ptr = ptr.cast::<u8>();
        // SAFETY: see the top of the file; 16 code units are 32 bytes.
        unsafe {
            vst1q_u8(ptr, self.0);
            vst1q_u8(ptr.add(16), self.1);
        }
    }
    // Not on watches with 32-bit pointers: those leave the upper half of the register undefined.
    #[cfg(all(target_vendor = "apple", target_pointer_width = "64"))]
    #[inline(always)]
    unsafe fn load4_to_copy(ptr: *const u16) -> [Self; 4] {
        // `ldnp` is `ldp` with the hint that this memory is not needed again soon. That makes an M5
        // copy up to a third faster from the L2 cache or memory. Apple's `memcpy` does it too.
        let (v0, v1, v2, v3, v4, v5, v6, v7);
        // SAFETY: see the top of the file; this reads the 128 bytes of the block.
        unsafe {
            asm!(
                "ldnp {v0:q}, {v1:q}, [{ptr}]",
                "ldnp {v2:q}, {v3:q}, [{ptr}, #32]",
                "ldnp {v4:q}, {v5:q}, [{ptr}, #64]",
                "ldnp {v6:q}, {v7:q}, [{ptr}, #96]",
                ptr = in(reg) ptr,
                v0 = lateout(vreg) v0,
                v1 = lateout(vreg) v1,
                v2 = lateout(vreg) v2,
                v3 = lateout(vreg) v3,
                v4 = lateout(vreg) v4,
                v5 = lateout(vreg) v5,
                v6 = lateout(vreg) v6,
                v7 = lateout(vreg) v7,
                options(pure, readonly, nostack, preserves_flags)
            );
        }
        [Self(v0, v1), Self(v2, v3), Self(v4, v5), Self(v6, v7)]
    }
    #[inline(always)]
    unsafe fn probe(self) -> uint8x16_t {
        // The high byte of a surrogate is `0xD8..=0xDF`, which wraps to `0..=7`.
        // SAFETY: see the top of the file.
        unsafe { vsubq_u8(self.high_bytes::<LE>(), vdupq_n_u8(0xD8)) }
    }
    #[inline(always)]
    unsafe fn combine(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        // SAFETY: see the top of the file.
        unsafe { vminq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: uint8x16_t) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vminvq_u8(probe) < 8 }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (uint8x16_t, uint8x16_t) {
        // SAFETY: see the top of the file.
        unsafe {
            let masked = vandq_u8(self.high_bytes::<LE>(), vdupq_n_u8(0xFC));
            (vceqq_u8(masked, vdupq_n_u8(0xD8)), vceqq_u8(masked, vdupq_n_u8(0xDC)))
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: uint8x16_t) -> Self {
        // SAFETY: see the top of the file.
        unsafe {
            let mask = opaque(mask);
            let with = opaque(vreinterpretq_u8_u16(splat_unit::<LE>(REPLACEMENT)));
            Self(
                vbslq_u8(vzip1q_u8(mask, mask), with, self.0),
                vbslq_u8(vzip2q_u8(mask, mask), with, self.1),
            )
        }
    }
    #[inline(always)]
    unsafe fn all_paired<const COPY: bool>(src: *const u16, dst: *mut u16, blocks: usize) -> bool {
        // Like the provided method, but `uaba` (add the absolute difference) does the work of
        // an `eor` and an `orr`. It adds 255 to a lane for a mismatch, which is -1, so a lane
        // cannot wrap around to 0 in less than 256 blocks. It has a latency of several cycles,
        // so there is one accumulator for each vector of a block.
        // SAFETY: see the top of the file.
        unsafe {
            let before = is_high(read::<LE>(src.sub(1)));
            let mut prev = <uint8x16_t as Utf16Mask>::splat(before);
            let mut mismatch = [vdupq_n_u8(0); 4];
            for b in 0..blocks {
                let at = 64 * b;
                let v = if COPY {
                    let v = <Self as Utf16Vector<LE>>::load4_to_copy(src.add(at));
                    store4::<LE, Self>(&v, dst.add(at));
                    v
                } else {
                    load4::<LE, Self>(src.add(at))
                };
                for (v, mismatch) in v.into_iter().zip(&mut mismatch) {
                    let (high, low) = <Self as Utf16Vector<LE>>::classify(v);
                    *mismatch = vabaq_u8(*mismatch, high.prev1(prev), low);
                    prev = high;
                }
            }
            let [a, b, c, d] = mismatch;
            !Utf8Vector::any(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d)))
        }
    }

    utf16_backend!(@out_of_line U16x16);
}

/// 8 code units in 16-bit lanes, for inputs of 8 to 15.
#[derive(Clone, Copy)]
pub(crate) struct U16x8(uint16x8_t);

/// `unit` in every lane, as it would be if loaded from memory.
#[inline(always)]
unsafe fn splat_unit<const LE: bool>(unit: u16) -> uint16x8_t {
    // SAFETY: see the top of the file.
    unsafe { vdupq_n_u16(if LE { unit.to_le() } else { unit.to_be() }) }
}

impl Utf16Mask for uint16x8_t {
    #[inline(always)]
    unsafe fn splat(set: bool) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vdupq_n_u16(if set { 0xFFFF } else { 0 }) }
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
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vextq_u16::<7>(prev, self) }
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // SAFETY: see the top of the file.
        unsafe { vextq_u16::<1>(self, next) }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { Utf8Vector::any(vreinterpretq_u8_u16(self)) }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see the top of the file.
        unsafe { vgetq_lane_u16::<0>(self) != 0 }
    }
}

impl<const LE: bool> Utf16Vector<LE> for U16x8 {
    type Mask = uint16x8_t;
    type Probe = uint16x8_t;
    const LANES: usize = 8;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see the top of the file.
        Self(unsafe { vreinterpretq_u16_u8(vld1q_u8(ptr.cast())) })
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see the top of the file.
        unsafe { vst1q_u8(ptr.cast(), vreinterpretq_u8_u16(self.0)) }
    }
    #[inline(always)]
    unsafe fn probe(self) -> uint16x8_t {
        // SAFETY: see the top of the file.
        unsafe { vceqq_u16(vandq_u16(self.0, splat_unit::<LE>(0xF800)), splat_unit::<LE>(0xD800)) }
    }
    #[inline(always)]
    unsafe fn combine(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
        // SAFETY: see the top of the file.
        unsafe { vorrq_u16(a, b) }
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: uint16x8_t) -> bool {
        // SAFETY: see the top of the file.
        unsafe { probe.any() }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (uint16x8_t, uint16x8_t) {
        // SAFETY: see the top of the file.
        unsafe {
            let masked = vandq_u16(self.0, splat_unit::<LE>(0xFC00));
            (
                vceqq_u16(masked, splat_unit::<LE>(0xD800)),
                vceqq_u16(masked, splat_unit::<LE>(0xDC00)),
            )
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: uint16x8_t) -> Self {
        // SAFETY: see the top of the file.
        Self(unsafe { vbslq_u16(mask, splat_unit::<LE>(REPLACEMENT), self.0) })
    }

    utf16_backend!(@out_of_line U16x8);
}

utf8_backend!(uint8x16_t, #[inline(always)]);
utf16_backend!(U16x16 | U16x8, #[inline(always)]);

/// Fewer bytes than this are left to the tiers that go straight on.
const LONG_LEAST: usize = 2048;

/// The two uppermost bits of 128 bytes, 16 from each of 8 places `stride` apart, in two vectors.
/// A lane holds what stands at the same distance from each place, so the byte before is in the
/// lane before.
#[inline(always)]
unsafe fn upper_bits(x: &[uint8x16_t; 8]) -> (uint8x16_t, uint8x16_t) {
    // SAFETY: NEON is there, see the head of this file.
    unsafe {
        let a = vsriq_n_u8::<4>(vsriq_n_u8::<2>(x[0], x[1]), vsriq_n_u8::<2>(x[2], x[3]));
        let b = vsriq_n_u8::<4>(vsriq_n_u8::<2>(x[4], x[5]), vsriq_n_u8::<2>(x[6], x[7]));
        let odd = vdupq_n_u8(0xAA);
        (vbslq_u8(odd, a, vshrq_n_u8::<1>(b)), vbslq_u8(odd, vaddq_u8(a, a), b))
    }
}

#[inline(always)]
unsafe fn load8(at: *const u8, stride: usize) -> [uint8x16_t; 8] {
    // SAFETY: forwarded from the caller.
    unsafe {
        [
            vld1q_u8(at),
            vld1q_u8(at.add(stride)),
            vld1q_u8(at.add(2 * stride)),
            vld1q_u8(at.add(3 * stride)),
            vld1q_u8(at.add(4 * stride)),
            vld1q_u8(at.add(5 * stride)),
            vld1q_u8(at.add(6 * stride)),
            vld1q_u8(at.add(7 * stride)),
        ]
    }
}

#[inline(always)]
unsafe fn most(x: &[uint8x16_t; 8], c: uint8x16_t) -> uint8x16_t {
    // SAFETY: NEON is there.
    unsafe {
        let m = |a: uint8x16_t, b: uint8x16_t| vmaxq_u8(veorq_u8(a, c), veorq_u8(b, c));
        vmaxq_u8(vmaxq_u8(m(x[0], x[1]), m(x[2], x[3])), vmaxq_u8(m(x[4], x[5]), m(x[6], x[7])))
    }
}

/// See [`Utf8Vector::long_run`].
#[inline(never)]
unsafe fn long_run<const THREE: bool>(ptr: *const u8, len: usize, mut off: usize) -> usize {
    // SAFETY: every load is within `len`, and `off` is at least 16.
    unsafe {
        // `x ^ 0x1E` is above 0xDD just for 0xC0, 0xC1 and 0xE0 to 0xFF. `x ^ 0x22` or `x ^ 0x2F`
        // is above 0xCE just for 0xC0 to 0xE0, 0xED and 0xF0 to 0xFF.
        let (c1, c2, bound) = if THREE { (0x22, 0x2F, 0xCE) } else { (0x1E, 0x1E, 0xDD) };
        let (c1, c2) = (vdupq_n_u8(c1), vdupq_n_u8(c2));
        let mut rows = 4;
        while len - off >= 128 * rows {
            let stride = 16 * rows;
            let start = ptr.add(off);
            let (b7, b6) = upper_bits(&load8(start.sub(16), stride));
            let mut lead = vandq_u8(b7, b6);
            let (mut wrong, mut top, mut any) = (vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0));
            for r in 0..rows {
                let x = load8(start.add(16 * r), stride);
                top = vmaxq_u8(top, most(&x, c1));
                if THREE {
                    top = vmaxq_u8(top, most(&x, c2));
                }
                let (b7, b6) = upper_bits(&x);
                let now = vandq_u8(b7, b6);
                let mut asked = vextq_u8::<15>(lead, now);
                if THREE {
                    asked = vorrq_u8(asked, vextq_u8::<14>(lead, now));
                }
                wrong = vorrq_u8(wrong, veorq_u8(asked, vbicq_u8(b7, b6)));
                any = vorrq_u8(any, b7);
                lead = now;
            }
            if vmaxvq_u8(vorrq_u8(wrong, vcgtq_u8(top, vdupq_n_u8(bound)))) != 0 {
                return off;
            }
            off += 128 * rows;
            if vmaxvq_u8(any) == 0 {
                return off; // all of it ASCII, which has a quicker tier
            }
            rows = if len - off >= 256 * rows { (2 * rows).min(32) } else { rows };
            while rows > 4 && len - off < 128 * rows {
                rows /= 2;
            }
        }
        off
    }
}
