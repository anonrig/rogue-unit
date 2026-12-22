//! x86 / x86-64 baseline SSE2 backend.
//!
//! SSE2 is part of the `x86_64` baseline, so this backend is always available on x86-64, even
//! in `no_std` builds without `-C target-cpu=…` (and on 32-bit `x86` when SSE2 is enabled). It is
//! used only when AVX-512, AVX2, SSE4.1 and SSSE3 are unavailable, but its UTF-16 vector is also
//! what those use for short strings (and SSE4.1 and SSSE3 for all of them).
//!
//! There is no `pshufb` before SSSE3, so the general UTF-8 tier uses comparisons and saturating
//! arithmetic instead of the Keiser–Lemire lookups. The other tiers do not need lookups.

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m128i, _mm_add_epi8, _mm_adds_epi8, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi8,
    _mm_cmpeq_epi16, _mm_cmpgt_epi8, _mm_loadu_si128, _mm_max_epu8, _mm_min_epu8,
    _mm_movemask_epi8, _mm_or_si128, _mm_packs_epi16, _mm_set1_epi8, _mm_set1_epi16,
    _mm_setzero_si128, _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128, _mm_subs_epu8,
    _mm_xor_si128,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, _mm_add_epi8, _mm_adds_epi8, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi8,
    _mm_cmpeq_epi16, _mm_cmpgt_epi8, _mm_loadu_si128, _mm_max_epu8, _mm_min_epu8,
    _mm_movemask_epi8, _mm_or_si128, _mm_packs_epi16, _mm_set1_epi8, _mm_set1_epi16,
    _mm_setzero_si128, _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128, _mm_subs_epu8,
    _mm_xor_si128,
};

#[cfg(feature = "alloc")]
use crate::utf8::{lossy::Rewrite, simd::can_follow_without_lookup};
use crate::{
    utf8::simd::{Compare, Utf8Vector, check_without_lookup, load_short},
    utf16::simd::{REPLACEMENT, Utf16Mask, Utf16Vector},
};

// SAFETY (for every `unsafe` block in the trait impls): the trait methods' contracts
// require the CPU to support SSE2, and only functions with `#[target_feature]` call them.
// Pointer arguments are forwarded from callers which guarantee their validity.

/// 16 bytes, for UTF-8.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x16(__m128i);

impl Utf8Vector for U8x16 {
    const LANES: usize = 16;
    type Tables = ();

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_loadu_si128(ptr.cast()) })
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        // SAFETY: see above; `0 < len - offset < 16`.
        unsafe { Self::load(load_short(ptr.add(offset), len - offset).as_ptr()) }
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_set1_epi8(byte.cast_signed()) })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_or_si128(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_xor_si128(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_max_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_min_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn eq(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_cmpeq_epi8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_subs_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn saturating_add_signed(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_adds_epi8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe {
            let (this, prev) = match N {
                1 => (_mm_slli_si128::<1>(self.0), _mm_srli_si128::<15>(prev.0)),
                2 => (_mm_slli_si128::<2>(self.0), _mm_srli_si128::<14>(prev.0)),
                3 => (_mm_slli_si128::<3>(self.0), _mm_srli_si128::<13>(prev.0)),
                _ => unreachable!(),
            };
            _mm_or_si128(this, prev)
        })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm_movemask_epi8(_mm_cmpeq_epi8(self.0, _mm_setzero_si128())) != 0xFFFF }
    }
    #[inline(always)]
    unsafe fn any_sign(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm_movemask_epi8(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        // SAFETY: see above.
        let zero = unsafe { _mm_movemask_epi8(_mm_cmpeq_epi8(self.0, _mm_setzero_si128())) };
        zero.trailing_ones() as usize
    }
    #[inline(always)]
    unsafe fn tables() {}
    #[inline(always)]
    unsafe fn check((): &(), v: Self, p1: Self, p2: Self, p3: Self) -> Self {
        // SAFETY: see above.
        unsafe { check_without_lookup(v, p1, p2, p3) }
    }

    utf8_backend!(@out_of_line U8x16, target_feature(enable = "sse2"));
}

impl Compare for U8x16 {
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_and_si128(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_andnot_si128(other.0, self.0) })
    }
    #[inline(always)]
    unsafe fn gt_signed(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_cmpgt_epi8(self.0, other.0) })
    }
}

#[cfg(feature = "alloc")]
impl Rewrite for U8x16 {
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see above.
        unsafe { _mm_storeu_si128(ptr.cast(), self.0) }
    }
    #[inline(always)]
    unsafe fn sign_mask64(v: [Self; 4]) -> u64 {
        // SAFETY: see above.
        unsafe { sign_mask64(v[0].0, v[1].0, v[2].0, v[3].0) }
    }
    #[inline(always)]
    unsafe fn can_follow((): &(), v: Self, p1: Self) -> Self {
        // SAFETY: see above.
        unsafe { can_follow_without_lookup(v, p1) }
    }
}

/// The sign bits of 64 bytes.
#[cfg(feature = "alloc")]
#[inline(always)]
pub(crate) unsafe fn sign_mask64(a: __m128i, b: __m128i, c: __m128i, d: __m128i) -> u64 {
    // SAFETY: see above.
    let [a, b, c, d] = unsafe {
        [_mm_movemask_epi8(a), _mm_movemask_epi8(b), _mm_movemask_epi8(c), _mm_movemask_epi8(d)]
    };
    let low = u64::from(a.cast_unsigned() | (b.cast_unsigned() << 16));
    let high = u64::from(c.cast_unsigned() | (d.cast_unsigned() << 16));
    low | (high << 32)
}

/// 8 code units, in 16-bit lanes.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U16x8(__m128i);

/// A mask: each 16-bit lane all ones or all zeros.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x8(__m128i);

/// `unit` in every lane, as it would be if loaded from memory.
#[inline(always)]
unsafe fn splat_unit<const LE: bool>(unit: u16) -> __m128i {
    let unit = if LE { unit } else { unit.swap_bytes() };
    // SAFETY: see above.
    unsafe { _mm_set1_epi16(unit.cast_signed()) }
}

impl Utf16Mask for M16x8 {
    #[inline(always)]
    unsafe fn splat(set: bool) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_set1_epi16(-i16::from(set)) })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_or_si128(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_xor_si128(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_andnot_si128(other.0, self.0) })
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_or_si128(_mm_slli_si128::<2>(self.0), _mm_srli_si128::<14>(prev.0)) })
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_or_si128(_mm_srli_si128::<2>(self.0), _mm_slli_si128::<14>(next.0)) })
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm_movemask_epi8(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm_movemask_epi8(self.0) & 1 != 0 }
    }
    #[inline(always)]
    unsafe fn bitmask4(m: [Self; 4]) -> Option<u64> {
        // SAFETY: see above.
        unsafe {
            let low = _mm_movemask_epi8(_mm_packs_epi16(m[0].0, m[1].0)).cast_unsigned();
            let high = _mm_movemask_epi8(_mm_packs_epi16(m[2].0, m[3].0)).cast_unsigned();
            Some(u64::from(low | (high << 16)))
        }
    }
}

impl<const LE: bool> Utf16Vector<LE> for U16x8 {
    type Mask = M16x8;
    type Probe = __m128i;
    const LANES: usize = 8;
    const RELOADS: bool = true;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm_loadu_si128(ptr.cast()) })
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see above.
        unsafe { _mm_storeu_si128(ptr.cast(), self.0) }
    }
    #[inline(always)]
    unsafe fn probe(self) -> __m128i {
        // The high byte of a surrogate is `0xD8..=0xDF`, which wraps to `0..=7` when `0xD8` is
        // subtracted. Low bytes are treated the same and ignored at the end, because there is
        // no unsigned minimum of 16-bit lanes before SSE4.1.
        // SAFETY: see above.
        unsafe { _mm_add_epi8(self.0, _mm_set1_epi8(0xD8u8.wrapping_neg().cast_signed())) }
    }
    #[inline(always)]
    unsafe fn combine(a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: see above.
        unsafe { _mm_min_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: __m128i) -> bool {
        // SAFETY: see above.
        unsafe {
            let below_8 = _mm_cmpeq_epi8(_mm_min_epu8(probe, _mm_set1_epi8(7)), probe);
            _mm_movemask_epi8(below_8) & (if LE { 0xAAAA } else { 0x5555 }) != 0
        }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x8, M16x8) {
        // SAFETY: see above.
        unsafe {
            let masked = _mm_and_si128(self.0, splat_unit::<LE>(0xFC00));
            (
                M16x8(_mm_cmpeq_epi16(masked, splat_unit::<LE>(0xD800))),
                M16x8(_mm_cmpeq_epi16(masked, splat_unit::<LE>(0xDC00))),
            )
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x8) -> Self {
        // SAFETY: see above.
        Self(unsafe {
            let replacement = _mm_and_si128(mask.0, splat_unit::<LE>(REPLACEMENT));
            _mm_or_si128(replacement, _mm_andnot_si128(mask.0, self.0))
        })
    }
    #[inline(always)]
    unsafe fn all_paired<const COPY: bool>(src: *const u16, dst: *mut u16, blocks: usize) -> bool {
        // Unlike the provided method, this loads the code units before the ones it checks too,
        // because shifting a mask by a lane takes three instructions without SSSE3.
        // SAFETY: see above.
        unsafe {
            let mask = splat_unit::<LE>(0xFC00);
            let (high, low) = (splat_unit::<LE>(0xD800), splat_unit::<LE>(0xDC00));
            let mut mismatch = _mm_setzero_si128();
            for at in (0..blocks * 32).step_by(8) {
                let before = _mm_loadu_si128(src.add(at).sub(1).cast());
                let v = _mm_loadu_si128(src.add(at).cast());
                if COPY {
                    _mm_storeu_si128(dst.add(at).cast(), v);
                }
                let after_high = _mm_cmpeq_epi16(_mm_and_si128(before, mask), high);
                let is_low = _mm_cmpeq_epi16(_mm_and_si128(v, mask), low);
                mismatch = _mm_or_si128(mismatch, _mm_xor_si128(after_high, is_low));
            }
            _mm_movemask_epi8(mismatch) == 0
        }
    }

    utf16_backend!(@out_of_line U16x8, target_feature(enable = "sse2"));
}

utf8_backend!(U8x16, #[inline] #[target_feature(enable = "sse2")]);
utf16_backend!(U16x8, #[inline] #[target_feature(enable = "sse2")]);
