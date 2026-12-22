//! x86-64 AVX-512 backend (`avx512f` + `avx512bw`; `x86-64-v4` servers).
//!
//! Covers Intel Xeon (Skylake-X, Cascade Lake, Ice Lake, Sapphire Rapids, Emerald Rapids,
//! Granite Rapids) and AMD EPYC (Zen 4, Zen 5). Selected at compile time when `avx512f` and
//! `avx512bw` are enabled (e.g. `-C target-cpu=x86-64-v4` or `native`), and otherwise at run
//! time when the `std` feature can detect them.
//!
//! `avx512vbmi` (all of those except Skylake-X and Cascade Lake) is not required, but used if
//! it is there: [`U8x64Vbmi`] looks up with `vpermb`, and [`U16x64`] packs high bytes with
//! `vpermt2b`.
//!
//! Boolean operations here are written as usual: LLVM combines them into `vpternlogq`s.

use core::arch::x86_64::{
    __m512i, __mmask32, __mmask64, _mm_loadu_si128, _mm512_add_epi8, _mm512_adds_epi8,
    _mm512_alignr_epi8, _mm512_alignr_epi32, _mm512_and_si512, _mm512_broadcast_i32x4,
    _mm512_cmpeq_epi8_mask, _mm512_cmpeq_epi16_mask, _mm512_cmplt_epu8_mask, _mm512_loadu_si512,
    _mm512_mask_mov_epi16, _mm512_mask_storeu_epi16, _mm512_maskz_loadu_epi8, _mm512_max_epu8,
    _mm512_min_epu8, _mm512_movepi8_mask, _mm512_movm_epi8, _mm512_or_si512,
    _mm512_permutex2var_epi8, _mm512_permutexvar_epi8, _mm512_set1_epi8, _mm512_set1_epi16,
    _mm512_setzero_si512, _mm512_shuffle_epi8, _mm512_srli_epi16, _mm512_storeu_si512,
    _mm512_subs_epu8, _mm512_test_epi8_mask, _mm512_xor_si512,
};

#[cfg(feature = "alloc")]
use crate::utf8::lossy::Rewrite;
use crate::{
    arch::{avx2, sse2},
    utf8::simd::{KeiserLemire, Lookup, Utf8Vector},
    utf16::simd::{REPLACEMENT, Utf16Mask, Utf16Vector},
};

// SAFETY (for every `unsafe` block in the trait impls): the trait methods' contracts
// require the CPU to support AVX-512F and AVX-512BW, and AVX-512VBMI for the types that say
// so, and only functions with `#[target_feature]` call them. Pointer arguments are forwarded
// from callers which guarantee their validity.

/// `true` if `avx512vbmi` is available alongside `avx512f` + `avx512bw`.
#[inline(always)]
fn has_avx512vbmi() -> bool {
    #[cfg(target_feature = "avx512vbmi")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx512vbmi"), feature = "std"))]
    {
        std::is_x86_feature_detected!("avx512vbmi")
    }
    #[cfg(all(not(target_feature = "avx512vbmi"), not(feature = "std")))]
    {
        false
    }
}

/// 64 bytes, for UTF-8.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x64(__m512i);

/// [`U8x64`] on CPUs with `avx512vbmi`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x64Vbmi(__m512i);

/// What [`U8x64`] and [`U8x64Vbmi`] have in common, which is all but the lookups.
macro_rules! u8x64 {
    ($V:ident, $feature:meta) => {
        impl Utf8Vector for $V {
            const LANES: usize = 64;
            type Tables = KeiserLemire<Self>;

            #[inline(always)]
            unsafe fn load(ptr: *const u8) -> Self {
                // SAFETY: see above.
                Self(unsafe { _mm512_loadu_si512(ptr.cast()) })
            }
            #[inline(always)]
            unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self {
                let rem = len - offset;
                debug_assert!(rem > 0 && rem < 64);
                // SAFETY: see above; `0 < rem < 64`. Lanes that are masked off are not read,
                // and become zeros.
                Self(unsafe { _mm512_maskz_loadu_epi8((1 << rem) - 1, ptr.add(offset).cast()) })
            }
            #[inline(always)]
            unsafe fn splat(byte: u8) -> Self {
                // SAFETY: see above.
                Self(unsafe { _mm512_set1_epi8(byte.cast_signed()) })
            }
            #[inline(always)]
            unsafe fn or(self, other: Self) -> Self {
                // SAFETY: see above.
                Self(unsafe { _mm512_or_si512(self.0, other.0) })
            }
            #[inline(always)]
            unsafe fn xor(self, other: Self) -> Self {
                // SAFETY: see above.
                Self(unsafe { _mm512_xor_si512(self.0, other.0) })
            }
            #[inline(always)]
            unsafe fn max(self, other: Self) -> Self {
                // SAFETY: see above.
                Self(unsafe { _mm512_max_epu8(self.0, other.0) })
            }
            #[inline(always)]
            unsafe fn min(self, other: Self) -> Self {
                // SAFETY: see above.
                Self(unsafe { _mm512_min_epu8(self.0, other.0) })
            }
            #[inline(always)]
            unsafe fn eq(self, other: Self) -> Self {
                // SAFETY: see above.
                Self(unsafe { _mm512_movm_epi8(_mm512_cmpeq_epi8_mask(self.0, other.0)) })
            }
            #[inline(always)]
            unsafe fn saturating_sub(self, other: Self) -> Self {
                // SAFETY: see above.
                Self(unsafe { _mm512_subs_epu8(self.0, other.0) })
            }
            #[inline(always)]
            unsafe fn saturating_add_signed(self, other: Self) -> Self {
                // SAFETY: see above.
                Self(unsafe { _mm512_adds_epi8(self.0, other.0) })
            }
            #[inline(always)]
            unsafe fn prev<const N: usize>(self, prev: Self) -> Self {
                // SAFETY: see above.
                unsafe {
                    // Four 128-bit lanes: `[prev lane 3, self lane 0, self lane 1, self lane 2]`.
                    let straddle = _mm512_alignr_epi32::<12>(self.0, prev.0);
                    Self(match N {
                        1 => _mm512_alignr_epi8::<15>(self.0, straddle),
                        2 => _mm512_alignr_epi8::<14>(self.0, straddle),
                        3 => _mm512_alignr_epi8::<13>(self.0, straddle),
                        _ => unreachable!(),
                    })
                }
            }
            #[inline(always)]
            unsafe fn any(self) -> bool {
                // SAFETY: see above.
                unsafe { _mm512_test_epi8_mask(self.0, self.0) != 0 }
            }
            #[inline(always)]
            unsafe fn any_sign(self) -> bool {
                // SAFETY: see above.
                unsafe { _mm512_movepi8_mask(self.0) != 0 }
            }
            #[inline(always)]
            unsafe fn first_nonzero(self) -> usize {
                // SAFETY: see above.
                unsafe { _mm512_test_epi8_mask(self.0, self.0).trailing_zeros() as usize }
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

            utf8_backend!(@out_of_line $V, $feature);
        }

        #[cfg(feature = "alloc")]
        impl Rewrite for $V {
            #[inline(always)]
            unsafe fn store(self, ptr: *mut u8) {
                // SAFETY: see above.
                unsafe { _mm512_storeu_si512(ptr.cast(), self.0) }
            }
            #[inline(always)]
            unsafe fn sign_mask64(v: [Self; 4]) -> u64 {
                // SAFETY: see above.
                unsafe { _mm512_movepi8_mask(v[0].0) }
            }
            #[inline(always)]
            unsafe fn can_follow(t: &KeiserLemire<Self>, v: Self, p1: Self) -> Self {
                // SAFETY: see above.
                unsafe { t.pairs(v, p1).eq(Self::splat(0)) }
            }
        }
    };
}
u8x64!(U8x64, target_feature(enable = "avx512f,avx512bw"));
u8x64!(U8x64Vbmi, target_feature(enable = "avx512f,avx512bw,avx512vbmi"));

impl Lookup for U8x64 {
    const HAS_GE: bool = false;

    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see above; `table` is 16 bytes.
        Self(unsafe { _mm512_broadcast_i32x4(_mm_loadu_si128(table.as_ptr().cast())) })
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // `vpshufb` looks up within each 128-bit lane, which is why tables are broadcast.
        // SAFETY: see above.
        Self(unsafe { _mm512_shuffle_epi8(table.0, self.0) })
    }
    #[inline(always)]
    unsafe fn high_nibble(self, mask: Self) -> Self {
        // There is no 8-bit shift: shift 16-bit lanes, then drop the bits that crossed over.
        // SAFETY: see above.
        unsafe { Self(_mm512_srli_epi16::<4>(self.0)).and(mask) }
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_and_si512(self.0, other.0) })
    }
}

impl Lookup for U8x64Vbmi {
    const HAS_GE: bool = false;

    #[inline(always)]
    unsafe fn table(table: &[u8; 16]) -> Self {
        // SAFETY: see above; `table` is 16 bytes.
        Self(unsafe { _mm512_broadcast_i32x4(_mm_loadu_si128(table.as_ptr().cast())) })
    }
    #[inline(always)]
    unsafe fn lookup(self, table: Self) -> Self {
        // `vpermb` looks up in all 64 bytes, by the low 6 bits of each index. The table is there
        // 4 times, so only the low 4 matter, and nothing has to be masked off first.
        // SAFETY: see above.
        Self(unsafe { _mm512_permutexvar_epi8(self.0, table.0) })
    }
    #[inline(always)]
    unsafe fn low_nibble(self, _mask: Self) -> Self {
        self
    }
    #[inline(always)]
    unsafe fn high_nibble(self, _mask: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_srli_epi16::<4>(self.0) })
    }
    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_and_si512(self.0, other.0) })
    }
}

/// 32 code units, in 16-bit lanes.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U16x32(__m512i);

/// 64 code units, as they are in memory, on CPUs with `avx512vbmi`.
#[derive(Clone, Copy)]
pub(crate) struct U16x64(__m512i, __m512i);

/// A bit for each of 32 lanes.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M32(__mmask32);

/// A bit for each of 64 lanes.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M64(__mmask64);

macro_rules! bitmask {
    ($M:ident, $bits:ty) => {
        impl Utf16Mask for $M {
            #[inline(always)]
            unsafe fn splat(set: bool) -> Self {
                Self(if set { <$bits>::MAX } else { 0 })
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
                Self((self.0 << 1) | (prev.0 >> (<$bits>::BITS - 1)))
            }
            #[inline(always)]
            unsafe fn next1(self, next: Self) -> Self {
                Self((self.0 >> 1) | (next.0 << (<$bits>::BITS - 1)))
            }
            #[inline(always)]
            unsafe fn any(self) -> bool {
                self.0 != 0
            }
            #[inline(always)]
            unsafe fn lane0_set(self) -> bool {
                self.0 & 1 != 0
            }
        }
    };
}
bitmask!(M32, __mmask32);
bitmask!(M64, __mmask64);

/// A bit for each byte of a vector that is the high byte of a code unit.
const fn high_bytes<const LE: bool>() -> __mmask64 {
    if LE { 0xAAAA_AAAA_AAAA_AAAA } else { 0x5555_5555_5555_5555 }
}

/// `unit` in every lane, as it would be if loaded from memory.
#[inline(always)]
unsafe fn splat_unit<const LE: bool>(unit: u16) -> __m512i {
    let unit = if LE { unit } else { unit.swap_bytes() };
    // SAFETY: see above.
    unsafe { _mm512_set1_epi16(unit.cast_signed()) }
}

/// Subtract `0xD8` from the bytes of `v`. The high byte of a surrogate is `0xD8..=0xDF`, which
/// wraps to `0..=7`. Low bytes are treated the same, and are ignored by [`any_below_8`].
#[inline(always)]
unsafe fn minus_d8(v: __m512i) -> __m512i {
    // SAFETY: see above.
    unsafe { _mm512_add_epi8(v, _mm512_set1_epi8(0xD8u8.wrapping_neg().cast_signed())) }
}

/// `true` if the high byte of any code unit is `< 8`.
#[inline(always)]
unsafe fn any_below_8<const LE: bool>(v: __m512i) -> bool {
    // SAFETY: see above.
    unsafe { _mm512_cmplt_epu8_mask(v, _mm512_set1_epi8(8)) & high_bytes::<LE>() != 0 }
}

impl<const LE: bool> Utf16Vector<LE> for U16x32 {
    type Mask = M32;
    type Probe = __m512i;
    const LANES: usize = 32;
    const RELOADS: bool = true;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_loadu_si512(ptr.cast()) })
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see above.
        unsafe { _mm512_storeu_si512(ptr.cast(), self.0) }
    }
    #[inline(always)]
    unsafe fn probe(self) -> __m512i {
        // SAFETY: see above.
        unsafe { minus_d8(self.0) }
    }
    #[inline(always)]
    unsafe fn combine(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: see above.
        unsafe { _mm512_min_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: __m512i) -> bool {
        // SAFETY: see above.
        unsafe { any_below_8::<LE>(probe) }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M32, M32) {
        // SAFETY: see above.
        unsafe {
            let masked = _mm512_and_si512(self.0, splat_unit::<LE>(0xFC00));
            (
                M32(_mm512_cmpeq_epi16_mask(masked, splat_unit::<LE>(0xD800))),
                M32(_mm512_cmpeq_epi16_mask(masked, splat_unit::<LE>(0xDC00))),
            )
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M32) -> Self {
        // SAFETY: see above.
        Self(unsafe { _mm512_mask_mov_epi16(self.0, mask.0, splat_unit::<LE>(REPLACEMENT)) })
    }
    #[inline(always)]
    unsafe fn replace_in_place(self, mask: M32, ptr: *mut u16) -> bool {
        // SAFETY: see above.
        unsafe {
            if mask.0 != 0 {
                _mm512_mask_storeu_epi16(ptr.cast(), mask.0, splat_unit::<LE>(REPLACEMENT));
            }
        }
        mask.0 != 0
    }
    #[inline(always)]
    unsafe fn all_paired<const COPY: bool>(src: *const u16, dst: *mut u16, blocks: usize) -> bool {
        // Unlike the provided method, this stays in vector registers: comparing into an opmask
        // and moving that to a general-purpose register compete for one port each. It loads the
        // code units before the ones it checks too, instead of shifting a mask by a lane.
        //
        // `0xD8..=0xDB` (or `0xDC..=0xDF`) are moved to the 4 lowest values of an `i8`. Then
        // only those are negative after adding 124, with saturation.
        // SAFETY: see above.
        unsafe {
            let high_to_min = _mm512_set1_epi8((0x80u8.wrapping_sub(0xD8)).cast_signed());
            let low_to_min = _mm512_set1_epi8((0x80u8.wrapping_sub(0xDC)).cast_signed());
            let rest = _mm512_set1_epi8(124);
            let mut mismatch = _mm512_setzero_si512();
            for at in (0..blocks * 128).step_by(32) {
                let before = _mm512_loadu_si512(src.add(at).sub(1).cast());
                let v = _mm512_loadu_si512(src.add(at).cast());
                if COPY {
                    _mm512_storeu_si512(dst.add(at).cast(), v);
                }
                let after_high = _mm512_adds_epi8(_mm512_add_epi8(before, high_to_min), rest);
                let is_low = _mm512_adds_epi8(_mm512_add_epi8(v, low_to_min), rest);
                mismatch = _mm512_or_si512(mismatch, _mm512_xor_si512(after_high, is_low));
            }
            _mm512_movepi8_mask(mismatch) & high_bytes::<LE>() == 0
        }
    }

    utf16_backend!(@out_of_line U16x32, target_feature(enable = "avx512f,avx512bw"));
}

/// Indices of the high bytes of 64 code units in two vectors.
struct HighBytes<const LE: bool>;

impl<const LE: bool> HighBytes<LE> {
    const INDICES: [u8; 64] = {
        let mut indices = [0; 64];
        let mut k = 0;
        while k < 64 {
            indices[k] = 2 * k as u8 + LE as u8;
            k += 1;
        }
        indices
    };
}

impl<const LE: bool> Utf16Vector<LE> for U16x64 {
    type Mask = M64;
    type Probe = __m512i;
    const LANES: usize = 64;

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> Self {
        // SAFETY: see above; 64 code units are 128 bytes.
        unsafe { Self(_mm512_loadu_si512(ptr.cast()), _mm512_loadu_si512(ptr.add(32).cast())) }
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u16) {
        // SAFETY: see above; 64 code units are 128 bytes.
        unsafe {
            _mm512_storeu_si512(ptr.cast(), self.0);
            _mm512_storeu_si512(ptr.add(32).cast(), self.1);
        }
    }
    #[inline(always)]
    unsafe fn probe(self) -> __m512i {
        // Packing the high bytes first would save nothing here: that is 3 uops on Intel.
        // SAFETY: see above.
        unsafe { _mm512_min_epu8(minus_d8(self.0), minus_d8(self.1)) }
    }
    #[inline(always)]
    unsafe fn combine(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: see above.
        unsafe { _mm512_min_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn any_surrogate(probe: __m512i) -> bool {
        // SAFETY: see above.
        unsafe { any_below_8::<LE>(probe) }
    }
    #[inline(always)]
    unsafe fn classify(self) -> (M64, M64) {
        // SAFETY: see above; there are 64 indices.
        unsafe {
            let indices = _mm512_loadu_si512(HighBytes::<LE>::INDICES.as_ptr().cast());
            let high_bytes = _mm512_permutex2var_epi8(self.0, indices, self.1);
            let masked = _mm512_and_si512(high_bytes, _mm512_set1_epi8(0xFCu8.cast_signed()));
            (
                M64(_mm512_cmpeq_epi8_mask(masked, _mm512_set1_epi8(0xD8u8.cast_signed()))),
                M64(_mm512_cmpeq_epi8_mask(masked, _mm512_set1_epi8(0xDCu8.cast_signed()))),
            )
        }
    }
    #[inline(always)]
    unsafe fn replace(self, mask: M64) -> Self {
        // SAFETY: see above.
        unsafe {
            let replacement = splat_unit::<LE>(REPLACEMENT);
            Self(
                _mm512_mask_mov_epi16(self.0, mask.0 as __mmask32, replacement),
                _mm512_mask_mov_epi16(self.1, (mask.0 >> 32) as __mmask32, replacement),
            )
        }
    }
    #[inline(always)]
    unsafe fn replace_in_place(self, mask: M64, ptr: *mut u16) -> bool {
        // SAFETY: see above.
        unsafe {
            let (low, high) = (M32(mask.0 as __mmask32), M32((mask.0 >> 32) as __mmask32));
            <U16x32 as Utf16Vector<LE>>::replace_in_place(U16x32(self.0), low, ptr)
                | <U16x32 as Utf16Vector<LE>>::replace_in_place(U16x32(self.1), high, ptr.add(32))
        }
    }

    utf16_backend!(@out_of_line U16x64, target_feature(enable = "avx512f,avx512bw,avx512vbmi"));
}

/// Without `avx512vbmi`.
mod bw {
    use super::{U8x64, U16x32, avx2, sse2};
    utf8_backend!(U8x64, #[inline] #[target_feature(enable = "avx512f,avx512bw")]);
    utf16_backend!(U16x32 | avx2::U16x16 | sse2::U16x8, #[inline] #[target_feature(enable = "avx512f,avx512bw")]);
}

/// With `avx512vbmi`.
mod vbmi {
    use super::{U8x64Vbmi, U16x32, U16x64, avx2, sse2};
    utf8_backend!(U8x64Vbmi, #[inline] #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]);
    utf16_backend!(U16x64 | U16x32 | avx2::U16x16 | sse2::U16x8, #[inline] #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]);
}

/// See [`crate::utf8::simd::find_error_block`].
///
/// # Safety
/// The CPU must support AVX-512F and AVX-512BW.
#[inline]
pub(crate) unsafe fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: forwarded from the caller, and checked for `avx512vbmi`.
    unsafe {
        if has_avx512vbmi() {
            vbmi::utf8_find_error_block(bytes)
        } else {
            bw::utf8_find_error_block(bytes)
        }
    }
}

/// See [`crate::utf8::simd::locate_error`].
///
/// # Safety
/// The CPU must support AVX-512F and AVX-512BW.
#[inline]
pub(crate) unsafe fn utf8_locate_error(bytes: &[u8], block: usize) -> crate::Utf8Error {
    // SAFETY: forwarded from the caller, and checked for `avx512vbmi`.
    unsafe {
        if has_avx512vbmi() {
            vbmi::utf8_locate_error(bytes, block)
        } else {
            bw::utf8_locate_error(bytes, block)
        }
    }
}

/// See [`crate::utf8::lossy::to_well_formed_into`].
///
/// # Safety
/// The CPU must support AVX-512F and AVX-512BW.
#[cfg(feature = "alloc")]
#[inline]
pub(crate) unsafe fn utf8_to_well_formed_into(
    bytes: &[u8],
    block: usize,
    out: &mut alloc::vec::Vec<u8>,
) {
    // SAFETY: forwarded from the caller, and checked for `avx512vbmi`.
    unsafe {
        if has_avx512vbmi() {
            vbmi::utf8_to_well_formed_into(bytes, block, out);
        } else {
            bw::utf8_to_well_formed_into(bytes, block, out);
        }
    }
}

/// See [`crate::utf16::scalar::find_lone`].
///
/// # Safety
/// `ptr` must be valid for reading `len` code units. The CPU must support AVX-512F and AVX-512BW.
#[inline]
pub(crate) unsafe fn utf16_find_lone<const LE: bool>(ptr: *const u16, len: usize) -> Option<usize> {
    // SAFETY: forwarded from the caller, and checked for `avx512vbmi`.
    unsafe {
        if has_avx512vbmi() {
            vbmi::utf16_find_lone::<LE>(ptr, len)
        } else {
            bw::utf16_find_lone::<LE>(ptr, len)
        }
    }
}

/// See [`crate::utf16::simd::fix`].
///
/// # Safety
/// Same as [`crate::utf16::simd::fix`]; the CPU must support AVX-512F and AVX-512BW.
#[inline]
pub(crate) unsafe fn utf16_fix<const LE: bool, const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: forwarded from the caller, and checked for `avx512vbmi`.
    unsafe {
        if has_avx512vbmi() {
            vbmi::utf16_fix::<LE, IN_PLACE>(src, dst, len, start);
        } else {
            bw::utf16_fix::<LE, IN_PLACE>(src, dst, len, start);
        }
    }
}
