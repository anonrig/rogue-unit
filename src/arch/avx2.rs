//! x86 / x86-64 AVX2 backend.
//!
//! Selected at compile time when AVX2 is enabled (e.g. `-C target-cpu=haswell` or `native`),
//! and otherwise at run time when the `std` feature can detect it.

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m256i, _mm_loadu_si128, _mm_shuffle_epi8, _mm256_add_epi8, _mm256_adds_epi8,
    _mm256_alignr_epi8, _mm256_and_si256, _mm256_andnot_si256, _mm256_blendv_epi8,
    _mm256_broadcastsi128_si256, _mm256_cmpeq_epi8, _mm256_cmpeq_epi16, _mm256_loadu_si256,
    _mm256_max_epu8, _mm256_min_epu8, _mm256_movemask_epi8, _mm256_or_si256, _mm256_packs_epi16,
    _mm256_permute2x128_si256, _mm256_permute4x64_epi64, _mm256_set_m128i, _mm256_set1_epi8,
    _mm256_set1_epi16, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16,
    _mm256_storeu_si256, _mm256_subs_epu8, _mm256_testz_si256, _mm256_xor_si256,
    _mm256_zextsi128_si256,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256i, _mm_loadu_si128, _mm_shuffle_epi8, _mm256_add_epi8, _mm256_adds_epi8,
    _mm256_alignr_epi8, _mm256_and_si256, _mm256_andnot_si256, _mm256_blendv_epi8,
    _mm256_broadcastsi128_si256, _mm256_cmpeq_epi8, _mm256_cmpeq_epi16, _mm256_loadu_si256,
    _mm256_max_epu8, _mm256_min_epu8, _mm256_movemask_epi8, _mm256_or_si256, _mm256_packs_epi16,
    _mm256_permute2x128_si256, _mm256_permute4x64_epi64, _mm256_set_m128i, _mm256_set1_epi8,
    _mm256_set1_epi16, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16,
    _mm256_storeu_si256, _mm256_subs_epu8, _mm256_testz_si256, _mm256_xor_si256,
    _mm256_zextsi128_si256,
};

#[cfg(feature = "alloc")]
use crate::utf8::lossy::Rewrite;
use crate::{
    arch::{sse2, ssse3::TAIL_SHUFFLE},
    utf8::simd::{KeiserLemire, Lookup, Utf8Vector, load_short},
    utf16::simd::{REPLACEMENT, Utf16Mask, Utf16Vector},
};

// SAFETY (for every `unsafe` block in the trait impls): the trait methods' contracts
// require the CPU to support AVX2, and only functions with `#[target_feature]` call them.
// Pointer arguments are forwarded from callers which guarantee their validity.

/// 32 bytes, for UTF-8.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x32(__m256i);

impl Utf8Vector for U8x32 {
    const LANES: usize = 32;
    type Tables = KeiserLemire<Self>;

    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_loadu_si256(ptr.cast()) })
    }
    #[inline(always)]
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
        let rem = len - offset;
        // SAFETY: see above; `0 < rem < 32`. When `len >= 16`, construct the zero-padded
        // 32-byte tail directly in registers with 128-bit `vpshufb` loads instead of
        // copying through a stack array.
        unsafe {
            if len >= 16 {
                let last = _mm_loadu_si128(ptr.add(len - 16).cast());
                let shuffle = TAIL_SHUFFLE.as_ptr();
                if rem >= 16 {
                    let first = _mm_loadu_si128(ptr.add(offset).cast());
                    let indices = _mm_loadu_si128(shuffle.add(32 - rem).cast());
                    Self(_mm256_set_m128i(_mm_shuffle_epi8(last, indices), first))
                } else {
                    let indices = _mm_loadu_si128(shuffle.add(16 - rem).cast());
                    Self(_mm256_zextsi128_si256(_mm_shuffle_epi8(last, indices)))
                }
            } else {
                let bytes = load_short(ptr.add(offset), rem);
                Self(_mm256_zextsi128_si256(_mm_loadu_si128(bytes.as_ptr().cast())))
            }
        }
    }
    #[inline(always)]
    unsafe fn splat(byte: u8) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_set1_epi8(byte.cast_signed()) })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_or_si256(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_xor_si256(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_max_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_min_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn eq(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_cmpeq_epi8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_subs_epu8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn saturating_add_signed(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_adds_epi8(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
        // SAFETY: see above.
        unsafe {
            // [high half of `prev`, low half of `self`]
            let straddle = _mm256_permute2x128_si256::<0x21>(prev.0, self.0);
            Self(match N {
                1 => _mm256_alignr_epi8::<15>(self.0, straddle),
                2 => _mm256_alignr_epi8::<14>(self.0, straddle),
                3 => _mm256_alignr_epi8::<13>(self.0, straddle),
                _ => unreachable!(),
            })
        }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm256_testz_si256(self.0, self.0) == 0 }
    }
    #[inline(always)]
    unsafe fn any_sign(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm256_movemask_epi8(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn first_nonzero(self) -> usize {
        // SAFETY: see above.
        let zero =
            unsafe { _mm256_movemask_epi8(_mm256_cmpeq_epi8(self.0, _mm256_setzero_si256())) };
        zero.trailing_ones() as usize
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

    utf8_backend!(@out_of_line U8x32, target_feature(enable = "avx2"));
}

impl Lookup for U8x32 {
    const HAS_GE: bool = false;

    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see above; `table` is 16 bytes.
        Self(unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().cast())) })
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // `vpshufb` looks up within each 128-bit lane, which is why tables are repeated.
        // SAFETY: see above.
        Self(unsafe { _mm256_shuffle_epi8(table.0, self.0) })
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_and_si256(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn high_nibble(self, mask: Self) -> Self {
        // AVX2 has no 8-bit shift: shift 16-bit lanes, then drop the bits that crossed over.
        // SAFETY: see above.
        unsafe { Self(_mm256_srli_epi16::<4>(self.0)).and(mask) }
    }
}

#[cfg(feature = "alloc")]
impl Rewrite for U8x32 {
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: see above.
        unsafe { _mm256_storeu_si256(ptr.cast(), self.0) }
    }
    #[inline(always)]
    unsafe fn sign_mask64(v: [Self; 4]) -> u64 {
        // SAFETY: see above.
        let (low, high) = unsafe { (_mm256_movemask_epi8(v[0].0), _mm256_movemask_epi8(v[1].0)) };
        u64::from(low.cast_unsigned()) | (u64::from(high.cast_unsigned()) << 32)
    }
    #[inline(always)]
    unsafe fn can_follow(t: &KeiserLemire<Self>, v: Self, p1: Self) -> Self {
        // SAFETY: see above.
        unsafe { t.pairs(v, p1).eq(Self::splat(0)) }
    }
}

/// 16 code units, in 16-bit lanes.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U16x16(__m256i);

/// A mask: each 16-bit lane all ones or all zeros.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M16x16(__m256i);

/// `unit` in every lane, as it would be if loaded from memory.
#[inline(always)]
unsafe fn splat_unit<const LE: bool>(unit: u16) -> __m256i {
    let unit = if LE { unit } else { unit.swap_bytes() };
    // SAFETY: see above.
    unsafe { _mm256_set1_epi16(unit.cast_signed()) }
}

impl Utf16Mask for M16x16 {
    #[inline(always)]
    unsafe fn splat(set: bool) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_set1_epi16(-i16::from(set)) })
    }
    #[inline(always)]
    unsafe fn or(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_or_si256(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_xor_si256(self.0, other.0) })
    }
    #[inline(always)]
    unsafe fn and_not(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_andnot_si256(other.0, self.0) })
    }
    #[inline(always)]
    unsafe fn prev1(self, prev: Self) -> Self {
        // SAFETY: see above.
        unsafe {
            let straddle = _mm256_permute2x128_si256::<0x21>(prev.0, self.0);
            Self(_mm256_alignr_epi8::<14>(self.0, straddle))
        }
    }
    #[inline(always)]
    unsafe fn next1(self, next: Self) -> Self {
        // SAFETY: see above.
        unsafe {
            let straddle = _mm256_permute2x128_si256::<0x21>(self.0, next.0);
            Self(_mm256_alignr_epi8::<2>(straddle, self.0))
        }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm256_movemask_epi8(self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn lane0_set(self) -> bool {
        // SAFETY: see above.
        unsafe { _mm256_movemask_epi8(self.0) & 1 != 0 }
    }
    #[inline(always)]
    unsafe fn bitmask4(m: [Self; 4]) -> Option<u64> {
        // SAFETY: see above.
        let (low, high) = unsafe {
            let low = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(m[0].0, m[1].0));
            let high = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(m[2].0, m[3].0));
            (_mm256_movemask_epi8(low), _mm256_movemask_epi8(high))
        };
        Some(u64::from(low.cast_unsigned()) | (u64::from(high.cast_unsigned()) << 32))
    }
}

impl<const LE: bool> Utf16Vector<LE> for U16x16 {
    type Mask = M16x16;
    type Probe = __m256i;
    const LANES: usize = 16;
    const RELOADS: bool = true;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_loadu_si256(ptr.cast()) })
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see above.
        unsafe { _mm256_storeu_si256(ptr.cast(), self.0) }
    }
    #[inline(always)]
    unsafe fn probe(self) -> __m256i {
        // The high byte of a surrogate is `0xD8..=0xDF`, which wraps to `0..=7` when `0xD8` is
        // subtracted. Low bytes are treated the same and ignored at the end.
        // SAFETY: see above.
        unsafe { _mm256_add_epi8(self.0, _mm256_set1_epi8(0xD8u8.wrapping_neg().cast_signed())) }
    }
    #[inline(always)]
    unsafe fn combine(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: see above.
        unsafe { _mm256_min_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: __m256i) -> bool {
        // SAFETY: see above.
        unsafe {
            // 0 in every lane unless the high byte is less than 8.
            let below_8 = _mm256_subs_epu8(splat_unit::<LE>(0x0800), probe);
            _mm256_testz_si256(below_8, below_8) == 0
        }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M16x16, M16x16) {
        // SAFETY: see above.
        unsafe {
            let masked = _mm256_and_si256(self.0, splat_unit::<LE>(0xFC00));
            (
                M16x16(_mm256_cmpeq_epi16(masked, splat_unit::<LE>(0xD800))),
                M16x16(_mm256_cmpeq_epi16(masked, splat_unit::<LE>(0xDC00))),
            )
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M16x16) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm256_blendv_epi8(self.0, splat_unit::<LE>(REPLACEMENT), mask.0) })
    }
    #[inline(always)]
    unsafe fn all_paired<const COPY: bool>(src: *const u16, dst: *mut u16, blocks: usize) -> bool {
        // Unlike the provided method, this loads the code units before the ones it checks too,
        // because shifting a mask by a lane takes two shuffles, which compete for one port.
        // SAFETY: see above.
        unsafe {
            let mask = splat_unit::<LE>(0xFC00);
            let (high, low) = (splat_unit::<LE>(0xD800), splat_unit::<LE>(0xDC00));
            let mut mismatch = _mm256_setzero_si256();
            for at in (0..blocks * 64).step_by(16) {
                let before = _mm256_loadu_si256(src.add(at).sub(1).cast());
                let v = _mm256_loadu_si256(src.add(at).cast());
                if COPY {
                    _mm256_storeu_si256(dst.add(at).cast(), v);
                }
                let after_high = _mm256_cmpeq_epi16(_mm256_and_si256(before, mask), high);
                let is_low = _mm256_cmpeq_epi16(_mm256_and_si256(v, mask), low);
                mismatch = _mm256_or_si256(mismatch, _mm256_xor_si256(after_high, is_low));
            }
            _mm256_testz_si256(mismatch, mismatch) != 0
        }
    }

    utf16_backend!(@out_of_line U16x16, target_feature(enable = "avx2"));
}

utf8_backend!(U8x32, #[inline] #[target_feature(enable = "avx2")]);
utf16_backend!(U16x16 | sse2::U16x8, #[inline] #[target_feature(enable = "avx2")]);
