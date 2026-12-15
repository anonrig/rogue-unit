//! UTF-16LE and UTF-16BE byte-slice (`&[u8]`) well-formedness and `toWellFormed`.
//!
//! Operates directly on raw byte slices without requiring `u16` alignment or pre-swapping
//! the input buffer. Odd-length byte slices are never well-formed (they have a trailing
//! incomplete byte at `bytes.len() - 1`).
//!
//! When the requested endianness matches native byte order and the slice is 2-byte aligned,
//! functions delegate straight to the native `&[u16]` SIMD kernels at zero extra cost.
//! Otherwise, both validation and replacement run over unaligned 16-bit code units using
//! zero-swap SIMD kernels on AArch64 NEON (`vuzp2q_u8`/`vuzp1q_u8`), x86 / x86-64
//! (AVX-512, AVX2, SSE2), and WebAssembly SIMD128 (+ `relaxed-simd`), with a zero-swap
//! `u64` SWAR fallback on other targets and for short tails.

#[cfg(feature = "alloc")]
use alloc::{borrow::Cow, vec::Vec};

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(target_feature = "sse2", feature = "std")
    ),
    all(
        target_arch = "loongarch64",
        feature = "loongarch-simd",
        any(
            target_feature = "lsx",
            target_feature = "lasx",
            all(target_os = "linux", feature = "std")
        )
    )
))]
use super::simd::Utf16Mask;
use super::{scalar, simd::REPLACEMENT};

/// U+FFFD encoded in `LE` (true) or `BE` (false) byte order, viewed as a native `u16`.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(target_feature = "sse2", feature = "std")
    ),
    all(
        target_arch = "loongarch64",
        feature = "loongarch-simd",
        any(
            target_feature = "lsx",
            target_feature = "lasx",
            all(target_os = "linux", feature = "std")
        )
    )
))]
#[inline(always)]
const fn repl_ne_u16<const LE: bool>() -> u16 {
    u16::from_ne_bytes(if LE { REPLACEMENT.to_le_bytes() } else { REPLACEMENT.to_be_bytes() })
}

/// Decode the `u16` code unit at byte offset `2 * idx` in `ptr`.
///
/// # Safety
/// `ptr` must be valid for reading `2 * idx + 2` bytes.
#[inline(always)]
unsafe fn read_unit<const LE: bool>(ptr: *const u8, idx: usize) -> u16 {
    // SAFETY: forwarded from the caller.
    let pair = unsafe { [*ptr.add(2 * idx), *ptr.add(2 * idx + 1)] };
    if LE { u16::from_le_bytes(pair) } else { u16::from_be_bytes(pair) }
}

/// Write `unit` at byte offset `2 * idx` in `ptr`.
///
/// # Safety
/// `ptr` must be valid for writing `2 * idx + 2` bytes.
#[inline(always)]
unsafe fn write_unit<const LE: bool>(ptr: *mut u8, idx: usize, unit: u16) {
    let [b0, b1] = if LE { unit.to_le_bytes() } else { unit.to_be_bytes() };
    // SAFETY: forwarded from the caller.
    unsafe {
        *ptr.add(2 * idx) = b0;
        *ptr.add(2 * idx + 1) = b1;
    }
}

/// `true` if `LE` matches the target's native byte order.
#[inline(always)]
const fn is_native_endian<const LE: bool>() -> bool {
    cfg!(target_endian = "little") == LE
}

/// View `bytes` as `&[u16]` if `LE` matches native endianness, `bytes.len()` is even, and
/// `bytes.as_ptr()` is 2-byte aligned.
#[inline(always)]
fn as_native_u16_slice<const LE: bool>(bytes: &[u8]) -> Option<&[u16]> {
    if is_native_endian::<LE>()
        && (bytes.len() & 1) == 0
        && (bytes.as_ptr() as usize).is_multiple_of(align_of::<u16>())
    {
        // SAFETY: native endian, even length, and 2-byte aligned.
        Some(unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), bytes.len() / 2) })
    } else {
        None
    }
}

/// Mutable counterpart to [`as_native_u16_slice`].
#[inline(always)]
fn as_native_u16_slice_mut<const LE: bool>(bytes: &mut [u8]) -> Option<&mut [u16]> {
    if is_native_endian::<LE>()
        && (bytes.len() & 1) == 0
        && (bytes.as_ptr() as usize).is_multiple_of(align_of::<u16>())
    {
        // SAFETY: native endian, even length, and 2-byte aligned.
        Some(unsafe {
            core::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<u16>(), bytes.len() / 2)
        })
    } else {
        None
    }
}

/// Zero-swap SWAR surrogate check for 4 UTF-16 code units packed in a `u64`: tests
/// `(lane & 0xF800) == 0xD800` (native endian) or `(lane & 0x00F8) == 0x00D8` (swapped).
#[inline(always)]
fn swar_has_surrogate<const LE: bool>(raw: u64) -> bool {
    const LANE_LSB: u64 = 0x0001_0001_0001_0001;
    const LANE_MSB: u64 = 0x8000_8000_8000_8000;
    let mask = if is_native_endian::<LE>() { 0xF800_F800_F800_F800 } else { 0x00F8_00F8_00F8_00F8 };
    let val = if is_native_endian::<LE>() { 0xD800_D800_D800_D800 } else { 0x00D8_00D8_00D8_00D8 };
    let x = (raw & mask) ^ val;
    (x.wrapping_sub(LANE_LSB) & !x & LANE_MSB) != 0
}

/// Endian-parametric zero-swap SWAR scanner: tests 4 code units (8 bytes) per `u64` load.
///
/// # Safety
/// `ptr` must be valid for reading `2 * unit_len` bytes.
#[inline]
unsafe fn find_lone_bytes_swar<const LE: bool>(ptr: *const u8, unit_len: usize) -> Option<usize> {
    let mut i = 0;
    // SAFETY: every read is bounded by `unit_len`.
    unsafe {
        while i < unit_len {
            while i + 4 <= unit_len {
                let raw = ptr.add(i * 2).cast::<u64>().read_unaligned();
                if swar_has_surrogate::<LE>(raw) {
                    break;
                }
                i += 4;
            }
            let stop = (i + 4).min(unit_len);
            while i < stop {
                let unit = read_unit::<LE>(ptr, i);
                if !scalar::is_surrogate(unit) {
                    i += 1;
                } else if scalar::is_high(unit)
                    && i + 1 < unit_len
                    && scalar::is_low(read_unit::<LE>(ptr, i + 1))
                {
                    i += 2;
                } else {
                    return Some(i);
                }
            }
        }
    }
    None
}

/// Endian-parametric zero-swap SWAR replacement for `src[2*start..2*unit_len]` into `dst`.
///
/// # Safety
/// `src` must be valid for reading `2 * unit_len` bytes, `dst` valid for writing
/// `2 * unit_len` bytes (either equal to `src` or non-overlapping), and `start <= unit_len`.
#[inline]
unsafe fn fix_units_swar<const LE: bool>(
    src: *const u8,
    dst: *mut u8,
    unit_len: usize,
    start: usize,
) {
    let in_place = core::ptr::eq(src, dst);
    let mut j = start;
    // SAFETY: forwarded from the caller; every index stays within `unit_len`.
    unsafe {
        if j < unit_len && j > 0 {
            let unit = read_unit::<LE>(src, j);
            if scalar::is_low(unit) && scalar::is_high(read_unit::<LE>(src, j - 1)) {
                if !in_place {
                    write_unit::<LE>(dst, j, unit);
                }
                j += 1;
            }
        }
        while j < unit_len {
            while j + 4 <= unit_len {
                let raw = src.add(j * 2).cast::<u64>().read_unaligned();
                if swar_has_surrogate::<LE>(raw) {
                    break;
                }
                if !in_place {
                    dst.add(j * 2).cast::<u64>().write_unaligned(raw);
                }
                j += 4;
            }
            let stop = (j + 4).min(unit_len);
            while j < stop {
                let unit = read_unit::<LE>(src, j);
                if !scalar::is_surrogate(unit) {
                    if !in_place {
                        write_unit::<LE>(dst, j, unit);
                    }
                    j += 1;
                } else if scalar::is_high(unit)
                    && j + 1 < unit_len
                    && scalar::is_low(read_unit::<LE>(src, j + 1))
                {
                    if !in_place {
                        write_unit::<LE>(dst, j, unit);
                        write_unit::<LE>(dst, j + 1, read_unit::<LE>(src, j + 1));
                    }
                    j += 2;
                } else {
                    write_unit::<LE>(dst, j, REPLACEMENT);
                    j += 1;
                }
            }
        }
    }
}

/// Unaligned, endian-parametric SIMD vector of `LANES` UTF-16 code units stored in raw
/// bytes (`2 * LANES` bytes). Reuses each backend's [`Utf16Mask`].
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(target_feature = "sse2", feature = "std")
    ),
    all(
        target_arch = "loongarch64",
        feature = "loongarch-simd",
        any(
            target_feature = "lsx",
            target_feature = "lasx",
            all(target_os = "linux", feature = "std")
        )
    )
))]
trait BytesVec<const LE: bool>: Copy {
    type Mask: Utf16Mask;
    const LANES: usize;

    unsafe fn load(ptr: *const u8) -> Self;
    unsafe fn store(self, ptr: *mut u8);
    unsafe fn any_surrogate(self) -> bool;
    unsafe fn any_surrogate4(v: &[Self; 4]) -> bool;
    unsafe fn any_surrogate8(ptr: *const u8) -> bool;
    unsafe fn classify(self) -> (Self::Mask, Self::Mask);
    unsafe fn replace(self, mask: Self::Mask) -> Self;
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(target_feature = "sse2", feature = "std")
    ),
    all(
        target_arch = "loongarch64",
        feature = "loongarch-simd",
        any(
            target_feature = "lsx",
            target_feature = "lasx",
            all(target_os = "linux", feature = "std")
        )
    )
))]
#[inline(always)]
unsafe fn load4_bytes<const LE: bool, V: BytesVec<LE>>(ptr: *const u8) -> [V; 4] {
    let b = 2 * V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe { [V::load(ptr), V::load(ptr.add(b)), V::load(ptr.add(2 * b)), V::load(ptr.add(3 * b))] }
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(target_feature = "sse2", feature = "std")
    ),
    all(
        target_arch = "loongarch64",
        feature = "loongarch-simd",
        any(
            target_feature = "lsx",
            target_feature = "lasx",
            all(target_os = "linux", feature = "std")
        )
    )
))]
#[inline(always)]
unsafe fn store4_bytes<const LE: bool, V: BytesVec<LE>>(v: [V; 4], ptr: *mut u8) {
    let b = 2 * V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        v[0].store(ptr);
        v[1].store(ptr.add(b));
        v[2].store(ptr.add(2 * b));
        v[3].store(ptr.add(3 * b));
    }
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(target_feature = "sse2", feature = "std")
    ),
    all(
        target_arch = "loongarch64",
        feature = "loongarch-simd",
        any(
            target_feature = "lsx",
            target_feature = "lasx",
            all(target_os = "linux", feature = "std")
        )
    )
))]
#[inline(always)]
unsafe fn check_byte_block<const LE: bool, V: BytesVec<LE>>(
    ptr: *const u8,
    i: usize,
    cur: [V; 4],
    carried_hi: &mut V::Mask,
) -> Option<usize> {
    let lanes = V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        let (h0, l0) = cur[0].classify();
        let (h1, l1) = cur[1].classify();
        let (h2, l2) = cur[2].classify();
        let (h3, l3) = cur[3].classify();
        let m0 = h0.prev1(*carried_hi).xor(l0);
        let m1 = h1.prev1(h0).xor(l1);
        let m2 = h2.prev1(h1).xor(l2);
        let m3 = h3.prev1(h2).xor(l3);
        if m0.or(m1).or(m2.or(m3)).any() {
            let (k, m) = if m0.any() {
                (0, m0)
            } else if m1.any() {
                (1, m1)
            } else if m2.any() {
                (2, m2)
            } else {
                (3, m3)
            };
            let pos = i + k * lanes + m.first_set();
            return Some(if pos > 0 && scalar::is_high(read_unit::<LE>(ptr, pos - 1)) {
                pos - 1
            } else {
                pos
            });
        }
        *carried_hi = h3;
        None
    }
}

/// Generic zero-swap SIMD byte-slice validator for any [`BytesVec`].
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(target_feature = "sse2", feature = "std")
    ),
    all(
        target_arch = "loongarch64",
        feature = "loongarch-simd",
        any(
            target_feature = "lsx",
            target_feature = "lasx",
            all(target_os = "linux", feature = "std")
        )
    )
))]
#[inline(always)]
unsafe fn find_lone_bytes_simd<const LE: bool, V: BytesVec<LE>>(
    ptr: *const u8,
    unit_len: usize,
) -> Option<usize> {
    let lanes = V::LANES;
    let block = 4 * lanes;
    if unit_len < lanes {
        // SAFETY: forwarded from the caller.
        return unsafe { find_lone_bytes_swar::<LE>(ptr, unit_len) };
    }

    // SAFETY: every load is bounded by `2 * unit_len` bytes and CPU support is guaranteed.
    unsafe {
        if unit_len < block {
            let v0 = V::load(ptr);
            if unit_len == lanes {
                if !v0.any_surrogate() {
                    return None;
                }
            } else if unit_len <= 2 * lanes
                && !v0.any_surrogate()
                && !V::load(ptr.add((unit_len - lanes) * 2)).any_surrogate()
            {
                return None;
            }
        }

        let mut i = 0usize;
        let mut carried_hi = V::Mask::none();

        while i + 2 * block <= unit_len && !V::any_surrogate8(ptr.add(i * 2)) {
            i += 2 * block;
        }

        while i + block <= unit_len {
            let cur = load4_bytes::<LE, V>(ptr.add(i * 2));
            if !V::any_surrogate4(&cur) {
                if carried_hi.last_lane_set() {
                    return Some(i - 1);
                }
                carried_hi = V::Mask::none();
                i += block;
                while i + 2 * block <= unit_len && !V::any_surrogate8(ptr.add(i * 2)) {
                    i += 2 * block;
                }
                continue;
            }
            if let Some(lone) = check_byte_block::<LE, V>(ptr, i, cur, &mut carried_hi) {
                return Some(lone);
            }
            i += block;
        }

        while i + lanes <= unit_len {
            let (hi, lo) = V::load(ptr.add(i * 2)).classify();
            let m = hi.prev1(carried_hi).xor(lo);
            if m.any() {
                let pos = i + m.first_set();
                return Some(if pos > 0 && scalar::is_high(read_unit::<LE>(ptr, pos - 1)) {
                    pos - 1
                } else {
                    pos
                });
            }
            carried_hi = hi;
            i += lanes;
        }

        if carried_hi.last_lane_set() {
            if i == unit_len || !scalar::is_low(read_unit::<LE>(ptr, i)) {
                return Some(i - 1);
            }
            i += 1;
        }
        find_lone_bytes_swar::<LE>(ptr.add(i * 2), unit_len - i).map(|off| i + off)
    }
}

/// Patch lone surrogates in one 4-vector byte block (after `cur` has already been copied
/// to `dst` when `!IN_PLACE`).
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(target_feature = "sse2", feature = "std")
    ),
    all(
        target_arch = "loongarch64",
        feature = "loongarch-simd",
        any(
            target_feature = "lsx",
            target_feature = "lasx",
            all(target_os = "linux", feature = "std")
        )
    )
))]
#[inline(always)]
unsafe fn fix_byte_block<const LE: bool, V: BytesVec<LE>, const IN_PLACE: bool>(
    src: *const u8,
    dst: *mut u8,
    start: usize,
    i: usize,
    cur: [V; 4],
    carried_hi: &mut V::Mask,
) {
    let lanes = V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        if !IN_PLACE {
            store4_bytes::<LE, V>(cur, dst.add(i * 2));
        }
        let (h0, l0) = cur[0].classify();
        let (h1, l1) = cur[1].classify();
        let (h2, l2) = cur[2].classify();
        let (h3, l3) = cur[3].classify();
        let ph0 = h0.prev1(*carried_hi);
        let ph1 = h1.prev1(h0);
        let ph2 = h2.prev1(h1);
        let ph3 = h3.prev1(h2);
        *carried_hi = h3;

        let m0 = ph0.xor(l0);
        let m1 = ph1.xor(l1);
        let m2 = ph2.xor(l2);
        let m3 = ph3.xor(l3);
        if !m0.or(m1).or(m2.or(m3)).any() {
            return;
        }

        if let Some(mut bits) = V::Mask::bitmask4([m0, m1, m2, m3])
            && bits.count_ones() <= 8
        {
            while bits != 0 {
                let pos = i + bits.trailing_zeros() as usize;
                let is_hi = pos > 0 && scalar::is_high(read_unit::<LE>(src, pos - 1));
                let target = pos - usize::from(is_hi);
                if target >= start {
                    write_unit::<LE>(dst, target, REPLACEMENT);
                }
                bits &= bits - 1;
            }
            return;
        }

        let lph0 = ph0.and_not(l0);
        let lph1 = ph1.and_not(l1);
        let lph2 = ph2.and_not(l2);
        let lph3 = ph3.and_not(l3);
        if i > start && lph0.lane0_set() {
            write_unit::<LE>(dst, i - 1, REPLACEMENT);
        }
        let lone = [
            l0.and_not(ph0).or(lph0.next1(lph1)),
            l1.and_not(ph1).or(lph1.next1(lph2)),
            l2.and_not(ph2).or(lph2.next1(lph3)),
            l3.and_not(ph3).or(lph3.next1(V::Mask::none())),
        ];
        for (k, &lk) in lone.iter().enumerate() {
            if lk.any() {
                cur[k].replace(lk).store(dst.add((i + k * lanes) * 2));
            }
        }
    }
}

/// Generic zero-swap SIMD byte-slice replacement for any [`BytesVec`].
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(target_feature = "sse2", feature = "std")
    ),
    all(
        target_arch = "loongarch64",
        feature = "loongarch-simd",
        any(
            target_feature = "lsx",
            target_feature = "lasx",
            all(target_os = "linux", feature = "std")
        )
    )
))]
#[inline(always)]
unsafe fn fix_bytes_simd<const LE: bool, V: BytesVec<LE>, const IN_PLACE: bool>(
    src: *const u8,
    dst: *mut u8,
    unit_len: usize,
    start: usize,
) {
    let lanes = V::LANES;
    let block = 4 * lanes;
    // SAFETY: forwarded from the caller.
    unsafe {
        if unit_len - start < lanes {
            fix_units_swar::<LE>(src, dst, unit_len, start);
            return;
        }

        let mut carried_hi =
            V::Mask::from_last(start > 0 && scalar::is_high(read_unit::<LE>(src, start - 1)));
        let mut i = start;

        while i + block <= unit_len {
            let cur = load4_bytes::<LE, V>(src.add(i * 2));
            if !V::any_surrogate4(&cur) {
                if carried_hi.last_lane_set() {
                    if i > start {
                        write_unit::<LE>(dst, i - 1, REPLACEMENT);
                    }
                    carried_hi = V::Mask::none();
                }
                if !IN_PLACE {
                    store4_bytes::<LE, V>(cur, dst.add(i * 2));
                }
                i += block;
                if IN_PLACE {
                    while i + 2 * block <= unit_len && !V::any_surrogate8(src.add(i * 2)) {
                        i += 2 * block;
                    }
                }
                continue;
            }
            fix_byte_block::<LE, V, IN_PLACE>(src, dst, start, i, cur, &mut carried_hi);
            i += block;
        }

        while i + lanes <= unit_len {
            let v = V::load(src.add(i * 2));
            let (h, l) = v.classify();
            let ph = h.prev1(carried_hi);
            let lph = ph.and_not(l);
            if i > start && lph.lane0_set() {
                write_unit::<LE>(dst, i - 1, REPLACEMENT);
            }
            let lone = l.and_not(ph).or(lph.next1(V::Mask::none()));
            if !IN_PLACE || lone.any() {
                v.replace(lone).store(dst.add(i * 2));
            }
            carried_hi = h;
            i += lanes;
        }

        if carried_hi.last_lane_set() {
            if i == unit_len || !scalar::is_low(read_unit::<LE>(src, i)) {
                if i > start {
                    write_unit::<LE>(dst, i - 1, REPLACEMENT);
                }
            } else {
                if !IN_PLACE {
                    write_unit::<LE>(dst, i, read_unit::<LE>(src, i));
                }
                i += 1;
            }
        }
        if i < unit_len {
            fix_units_swar::<LE>(src, dst, unit_len, i);
        }
    }
}

// ---------------------------------------------------------------------------
// Backend implementations of `BytesVec`
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon_bytes {
    use core::arch::aarch64::{
        uint8x16_t, vandq_u8, vbslq_u8, vceqq_u8, vdupq_n_u8, vdupq_n_u16, vld1q_u8, vminq_u8,
        vminvq_u8, vreinterpretq_u8_u16, vst1q_u8, vsubq_u8, vuzp1q_u8, vuzp2q_u8, vzip1q_u8,
        vzip2q_u8,
    };

    use super::{BytesVec, find_lone_bytes_simd, fix_bytes_simd, repl_ne_u16};

    #[derive(Clone, Copy)]
    struct BytesNeon(uint8x16_t, uint8x16_t);

    impl BytesNeon {
        #[inline(always)]
        unsafe fn hi<const LE: bool>(self) -> uint8x16_t {
            // `vld1q_u8` preserves byte order in memory regardless of host endianness:
            // odd bytes (`uzp2`) are LE high bytes; even bytes (`uzp1`) are BE high bytes.
            // SAFETY: NEON is baseline on AArch64.
            unsafe { if LE { vuzp2q_u8(self.0, self.1) } else { vuzp1q_u8(self.0, self.1) } }
        }
    }

    impl<const LE: bool> BytesVec<LE> for BytesNeon {
        type Mask = uint8x16_t;
        const LANES: usize = 16;

        #[inline(always)]
        unsafe fn load(ptr: *const u8) -> Self {
            // SAFETY: caller guarantees `ptr` is valid for 32 bytes.
            unsafe { Self(vld1q_u8(ptr), vld1q_u8(ptr.add(16))) }
        }
        #[inline(always)]
        unsafe fn store(self, ptr: *mut u8) {
            // SAFETY: caller guarantees `ptr` is valid for 32 bytes.
            unsafe {
                vst1q_u8(ptr, self.0);
                vst1q_u8(ptr.add(16), self.1);
            }
        }
        #[inline(always)]
        unsafe fn any_surrogate(self) -> bool {
            // SAFETY: NEON is baseline on AArch64.
            unsafe { vminvq_u8(vsubq_u8(self.hi::<LE>(), vdupq_n_u8(0xD8))) < 8 }
        }
        #[inline(always)]
        unsafe fn any_surrogate4(v: &[Self; 4]) -> bool {
            // SAFETY: NEON is baseline on AArch64.
            unsafe {
                let d8 = vdupq_n_u8(0xD8);
                let s0 = vsubq_u8(v[0].hi::<LE>(), d8);
                let s1 = vsubq_u8(v[1].hi::<LE>(), d8);
                let s2 = vsubq_u8(v[2].hi::<LE>(), d8);
                let s3 = vsubq_u8(v[3].hi::<LE>(), d8);
                vminvq_u8(vminq_u8(vminq_u8(s0, s1), vminq_u8(s2, s3))) < 8
            }
        }
        #[inline(always)]
        unsafe fn any_surrogate8(ptr: *const u8) -> bool {
            // SAFETY: caller guarantees `ptr` is valid for 256 bytes.
            unsafe {
                let d8 = vdupq_n_u8(0xD8);
                let s0 = vsubq_u8(<Self as BytesVec<LE>>::load(ptr).hi::<LE>(), d8);
                let s1 = vsubq_u8(<Self as BytesVec<LE>>::load(ptr.add(32)).hi::<LE>(), d8);
                let s2 = vsubq_u8(<Self as BytesVec<LE>>::load(ptr.add(64)).hi::<LE>(), d8);
                let s3 = vsubq_u8(<Self as BytesVec<LE>>::load(ptr.add(96)).hi::<LE>(), d8);
                let s4 = vsubq_u8(<Self as BytesVec<LE>>::load(ptr.add(128)).hi::<LE>(), d8);
                let s5 = vsubq_u8(<Self as BytesVec<LE>>::load(ptr.add(160)).hi::<LE>(), d8);
                let s6 = vsubq_u8(<Self as BytesVec<LE>>::load(ptr.add(192)).hi::<LE>(), d8);
                let s7 = vsubq_u8(<Self as BytesVec<LE>>::load(ptr.add(224)).hi::<LE>(), d8);
                let m0 = vminq_u8(vminq_u8(s0, s1), vminq_u8(s2, s3));
                let m1 = vminq_u8(vminq_u8(s4, s5), vminq_u8(s6, s7));
                vminvq_u8(vminq_u8(m0, m1)) < 8
            }
        }
        #[inline(always)]
        unsafe fn classify(self) -> (uint8x16_t, uint8x16_t) {
            // SAFETY: NEON is baseline on AArch64.
            unsafe {
                let masked = vandq_u8(self.hi::<LE>(), vdupq_n_u8(0xFC));
                (vceqq_u8(masked, vdupq_n_u8(0xD8)), vceqq_u8(masked, vdupq_n_u8(0xDC)))
            }
        }
        #[inline(always)]
        unsafe fn replace(self, mask: uint8x16_t) -> Self {
            // SAFETY: NEON is baseline on AArch64.
            unsafe {
                let repl = vreinterpretq_u8_u16(vdupq_n_u16(repl_ne_u16::<LE>()));
                Self(
                    vbslq_u8(vzip1q_u8(mask, mask), repl, self.0),
                    vbslq_u8(vzip2q_u8(mask, mask), repl, self.1),
                )
            }
        }
    }

    #[inline]
    pub(super) unsafe fn find_lone<const LE: bool>(
        ptr: *const u8,
        unit_len: usize,
    ) -> Option<usize> {
        // SAFETY: forwarded from the caller; NEON is baseline on AArch64.
        unsafe { find_lone_bytes_simd::<LE, BytesNeon>(ptr, unit_len) }
    }

    #[inline]
    pub(super) unsafe fn fix<const LE: bool, const IN_PLACE: bool>(
        src: *const u8,
        dst: *mut u8,
        unit_len: usize,
        start: usize,
    ) {
        // SAFETY: forwarded from the caller; NEON is baseline on AArch64.
        unsafe { fix_bytes_simd::<LE, BytesNeon, IN_PLACE>(src, dst, unit_len, start) }
    }
}

#[cfg(all(
    any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
    target_feature = "simd128"
))]
mod wasm_bytes {
    #[cfg(target_arch = "wasm32")]
    use core::arch::wasm32 as arch;
    #[cfg(target_arch = "wasm64")]
    use core::arch::wasm64 as arch;

    #[cfg(target_feature = "relaxed-simd")]
    use arch::i16x8_relaxed_laneselect;
    #[cfg(not(target_feature = "relaxed-simd"))]
    use arch::v128_bitselect;
    use arch::{
        i8x16_eq, i8x16_shuffle, i8x16_sub, u8x16_lt, u8x16_min, u8x16_splat, u16x8_splat, v128,
        v128_and, v128_any_true, v128_load, v128_store,
    };

    use crate::arch::wasm::M16x16;

    use super::{BytesVec, find_lone_bytes_simd, fix_bytes_simd, repl_ne_u16};

    #[derive(Clone, Copy)]
    struct BytesWasm(v128, v128);

    impl BytesWasm {
        #[inline(always)]
        fn hi<const LE: bool>(self) -> v128 {
            if LE {
                i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(
                    self.0, self.1,
                )
            } else {
                i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(
                    self.0, self.1,
                )
            }
        }
    }

    impl<const LE: bool> BytesVec<LE> for BytesWasm {
        type Mask = M16x16;
        const LANES: usize = 16;

        #[inline(always)]
        unsafe fn load(ptr: *const u8) -> Self {
            // SAFETY: caller guarantees `ptr` is valid for 32 bytes.
            unsafe { Self(v128_load(ptr.cast::<v128>()), v128_load(ptr.add(16).cast::<v128>())) }
        }
        #[inline(always)]
        unsafe fn store(self, ptr: *mut u8) {
            // SAFETY: caller guarantees `ptr` is valid for 32 bytes.
            unsafe {
                v128_store(ptr.cast::<v128>(), self.0);
                v128_store(ptr.add(16).cast::<v128>(), self.1);
            }
        }
        #[inline(always)]
        unsafe fn any_surrogate(self) -> bool {
            let s = i8x16_sub(self.hi::<LE>(), u8x16_splat(0xD8));
            v128_any_true(u8x16_lt(s, u8x16_splat(8)))
        }
        #[inline(always)]
        unsafe fn any_surrogate4(v: &[Self; 4]) -> bool {
            let d8 = u8x16_splat(0xD8);
            let s0 = i8x16_sub(v[0].hi::<LE>(), d8);
            let s1 = i8x16_sub(v[1].hi::<LE>(), d8);
            let s2 = i8x16_sub(v[2].hi::<LE>(), d8);
            let s3 = i8x16_sub(v[3].hi::<LE>(), d8);
            let min = u8x16_min(u8x16_min(s0, s1), u8x16_min(s2, s3));
            v128_any_true(u8x16_lt(min, u8x16_splat(8)))
        }
        #[inline(always)]
        unsafe fn any_surrogate8(ptr: *const u8) -> bool {
            let d8 = u8x16_splat(0xD8);
            // SAFETY: caller guarantees `ptr` is valid for 256 bytes.
            unsafe {
                let s0 = i8x16_sub(<Self as BytesVec<LE>>::load(ptr).hi::<LE>(), d8);
                let s1 = i8x16_sub(<Self as BytesVec<LE>>::load(ptr.add(32)).hi::<LE>(), d8);
                let s2 = i8x16_sub(<Self as BytesVec<LE>>::load(ptr.add(64)).hi::<LE>(), d8);
                let s3 = i8x16_sub(<Self as BytesVec<LE>>::load(ptr.add(96)).hi::<LE>(), d8);
                let s4 = i8x16_sub(<Self as BytesVec<LE>>::load(ptr.add(128)).hi::<LE>(), d8);
                let s5 = i8x16_sub(<Self as BytesVec<LE>>::load(ptr.add(160)).hi::<LE>(), d8);
                let s6 = i8x16_sub(<Self as BytesVec<LE>>::load(ptr.add(192)).hi::<LE>(), d8);
                let s7 = i8x16_sub(<Self as BytesVec<LE>>::load(ptr.add(224)).hi::<LE>(), d8);
                let m0 = u8x16_min(u8x16_min(s0, s1), u8x16_min(s2, s3));
                let m1 = u8x16_min(u8x16_min(s4, s5), u8x16_min(s6, s7));
                v128_any_true(u8x16_lt(u8x16_min(m0, m1), u8x16_splat(8)))
            }
        }
        #[inline(always)]
        unsafe fn classify(self) -> (M16x16, M16x16) {
            let masked = v128_and(self.hi::<LE>(), u8x16_splat(0xFC));
            (
                M16x16(i8x16_eq(masked, u8x16_splat(0xD8))),
                M16x16(i8x16_eq(masked, u8x16_splat(0xDC))),
            )
        }
        #[inline(always)]
        unsafe fn replace(self, mask: M16x16) -> Self {
            let repl = u16x8_splat(repl_ne_u16::<LE>());
            let lo_m =
                i8x16_shuffle::<0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7>(mask.0, mask.0);
            let hi_m = i8x16_shuffle::<8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15>(
                mask.0, mask.0,
            );
            #[cfg(target_feature = "relaxed-simd")]
            {
                Self(
                    i16x8_relaxed_laneselect(repl, self.0, lo_m),
                    i16x8_relaxed_laneselect(repl, self.1, hi_m),
                )
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                Self(v128_bitselect(repl, self.0, lo_m), v128_bitselect(repl, self.1, hi_m))
            }
        }
    }

    #[inline]
    pub(super) unsafe fn find_lone<const LE: bool>(
        ptr: *const u8,
        unit_len: usize,
    ) -> Option<usize> {
        // SAFETY: forwarded from the caller; SIMD128 is enabled at compile time.
        unsafe { find_lone_bytes_simd::<LE, BytesWasm>(ptr, unit_len) }
    }

    #[inline]
    pub(super) unsafe fn fix<const LE: bool, const IN_PLACE: bool>(
        src: *const u8,
        dst: *mut u8,
        unit_len: usize,
        start: usize,
    ) {
        // SAFETY: forwarded from the caller; SIMD128 is enabled at compile time.
        unsafe { fix_bytes_simd::<LE, BytesWasm, IN_PLACE>(src, dst, unit_len, start) }
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(target_feature = "sse2", feature = "std")
))]
mod sse2_bytes {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::{
        __m128i, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi16, _mm_loadu_si128,
        _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi16, _mm_storeu_si128,
    };
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi16, _mm_loadu_si128,
        _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi16, _mm_storeu_si128,
    };

    use crate::arch::sse2::M16x8;

    use super::{BytesVec, find_lone_bytes_simd, fix_bytes_simd, repl_ne_u16};

    #[derive(Clone, Copy)]
    struct BytesSse2(__m128i);

    impl<const LE: bool> BytesVec<LE> for BytesSse2 {
        type Mask = M16x8;
        const LANES: usize = 8;

        #[inline(always)]
        unsafe fn load(ptr: *const u8) -> Self {
            // SAFETY: caller guarantees `ptr` is valid for 16 bytes and SSE2 is enabled.
            Self(unsafe { _mm_loadu_si128(ptr.cast::<__m128i>()) })
        }
        #[inline(always)]
        unsafe fn store(self, ptr: *mut u8) {
            // SAFETY: caller guarantees `ptr` is valid for 16 bytes and SSE2 is enabled.
            unsafe { _mm_storeu_si128(ptr.cast::<__m128i>(), self.0) }
        }
        #[inline(always)]
        unsafe fn any_surrogate(self) -> bool {
            // SAFETY: SSE2 is enabled.
            unsafe {
                let f8 = _mm_set1_epi16((if LE { 0xF800u16 } else { 0x00F8 }).cast_signed());
                let d8 = _mm_set1_epi16((if LE { 0xD800u16 } else { 0x00D8 }).cast_signed());
                _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(self.0, f8), d8)) != 0
            }
        }
        #[inline(always)]
        unsafe fn any_surrogate4(v: &[Self; 4]) -> bool {
            // SAFETY: SSE2 is enabled.
            unsafe {
                let f8 = _mm_set1_epi16((if LE { 0xF800u16 } else { 0x00F8 }).cast_signed());
                let d8 = _mm_set1_epi16((if LE { 0xD800u16 } else { 0x00D8 }).cast_signed());
                let s0 = _mm_cmpeq_epi16(_mm_and_si128(v[0].0, f8), d8);
                let s1 = _mm_cmpeq_epi16(_mm_and_si128(v[1].0, f8), d8);
                let s2 = _mm_cmpeq_epi16(_mm_and_si128(v[2].0, f8), d8);
                let s3 = _mm_cmpeq_epi16(_mm_and_si128(v[3].0, f8), d8);
                _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(s0, s1), _mm_or_si128(s2, s3))) != 0
            }
        }
        #[inline(always)]
        unsafe fn any_surrogate8(ptr: *const u8) -> bool {
            // SAFETY: caller guarantees `ptr` is valid for 128 bytes and SSE2 is enabled.
            unsafe {
                let f8 = _mm_set1_epi16((if LE { 0xF800u16 } else { 0x00F8 }).cast_signed());
                let d8 = _mm_set1_epi16((if LE { 0xD800u16 } else { 0x00D8 }).cast_signed());
                let s0 =
                    _mm_cmpeq_epi16(_mm_and_si128(<Self as BytesVec<LE>>::load(ptr).0, f8), d8);
                let s1 = _mm_cmpeq_epi16(
                    _mm_and_si128(<Self as BytesVec<LE>>::load(ptr.add(16)).0, f8),
                    d8,
                );
                let s2 = _mm_cmpeq_epi16(
                    _mm_and_si128(<Self as BytesVec<LE>>::load(ptr.add(32)).0, f8),
                    d8,
                );
                let s3 = _mm_cmpeq_epi16(
                    _mm_and_si128(<Self as BytesVec<LE>>::load(ptr.add(48)).0, f8),
                    d8,
                );
                let s4 = _mm_cmpeq_epi16(
                    _mm_and_si128(<Self as BytesVec<LE>>::load(ptr.add(64)).0, f8),
                    d8,
                );
                let s5 = _mm_cmpeq_epi16(
                    _mm_and_si128(<Self as BytesVec<LE>>::load(ptr.add(80)).0, f8),
                    d8,
                );
                let s6 = _mm_cmpeq_epi16(
                    _mm_and_si128(<Self as BytesVec<LE>>::load(ptr.add(96)).0, f8),
                    d8,
                );
                let s7 = _mm_cmpeq_epi16(
                    _mm_and_si128(<Self as BytesVec<LE>>::load(ptr.add(112)).0, f8),
                    d8,
                );
                let m0 = _mm_or_si128(_mm_or_si128(s0, s1), _mm_or_si128(s2, s3));
                let m1 = _mm_or_si128(_mm_or_si128(s4, s5), _mm_or_si128(s6, s7));
                _mm_movemask_epi8(_mm_or_si128(m0, m1)) != 0
            }
        }
        #[inline(always)]
        unsafe fn classify(self) -> (M16x8, M16x8) {
            // SAFETY: SSE2 is enabled.
            unsafe {
                let fc = _mm_set1_epi16((if LE { 0xFC00u16 } else { 0x00FC }).cast_signed());
                let d8 = _mm_set1_epi16((if LE { 0xD800u16 } else { 0x00D8 }).cast_signed());
                let dc = _mm_set1_epi16((if LE { 0xDC00u16 } else { 0x00DC }).cast_signed());
                let m = _mm_and_si128(self.0, fc);
                (M16x8(_mm_cmpeq_epi16(m, d8)), M16x8(_mm_cmpeq_epi16(m, dc)))
            }
        }
        #[inline(always)]
        unsafe fn replace(self, mask: M16x8) -> Self {
            // SAFETY: SSE2 is enabled.
            Self(unsafe {
                let repl = _mm_set1_epi16(repl_ne_u16::<LE>().cast_signed());
                _mm_or_si128(_mm_and_si128(mask.0, repl), _mm_andnot_si128(mask.0, self.0))
            })
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn find_lone<const LE: bool>(
        ptr: *const u8,
        unit_len: usize,
    ) -> Option<usize> {
        // SAFETY: `#[target_feature(enable = "sse2")]` guarantees SSE2.
        unsafe { find_lone_bytes_simd::<LE, BytesSse2>(ptr, unit_len) }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn fix<const LE: bool, const IN_PLACE: bool>(
        src: *const u8,
        dst: *mut u8,
        unit_len: usize,
        start: usize,
    ) {
        // SAFETY: `#[target_feature(enable = "sse2")]` guarantees SSE2.
        unsafe { fix_bytes_simd::<LE, BytesSse2, IN_PLACE>(src, dst, unit_len, start) }
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(
        target_feature = "avx2",
        all(target_feature = "avx512f", target_feature = "avx512bw"),
        feature = "std"
    )
))]
mod avx2_bytes {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::{
        __m256i, _mm256_and_si256, _mm256_blendv_epi8, _mm256_cmpeq_epi16, _mm256_loadu_si256,
        _mm256_or_si256, _mm256_set1_epi16, _mm256_storeu_si256, _mm256_testz_si256,
    };
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_blendv_epi8, _mm256_cmpeq_epi16, _mm256_loadu_si256,
        _mm256_or_si256, _mm256_set1_epi16, _mm256_storeu_si256, _mm256_testz_si256,
    };

    use crate::arch::avx2::M16x16;

    use super::{BytesVec, find_lone_bytes_simd, fix_bytes_simd, repl_ne_u16};

    #[derive(Clone, Copy)]
    struct BytesAvx2(__m256i);

    impl<const LE: bool> BytesVec<LE> for BytesAvx2 {
        type Mask = M16x16;
        const LANES: usize = 16;

        #[inline(always)]
        unsafe fn load(ptr: *const u8) -> Self {
            // SAFETY: caller guarantees `ptr` is valid for 32 bytes and AVX2 is enabled.
            Self(unsafe { _mm256_loadu_si256(ptr.cast::<__m256i>()) })
        }
        #[inline(always)]
        unsafe fn store(self, ptr: *mut u8) {
            // SAFETY: caller guarantees `ptr` is valid for 32 bytes and AVX2 is enabled.
            unsafe { _mm256_storeu_si256(ptr.cast::<__m256i>(), self.0) }
        }
        #[inline(always)]
        unsafe fn any_surrogate(self) -> bool {
            // SAFETY: AVX2 is enabled.
            unsafe {
                let f8 = _mm256_set1_epi16((if LE { 0xF800u16 } else { 0x00F8 }).cast_signed());
                let d8 = _mm256_set1_epi16((if LE { 0xD800u16 } else { 0x00D8 }).cast_signed());
                let eq = _mm256_cmpeq_epi16(_mm256_and_si256(self.0, f8), d8);
                _mm256_testz_si256(eq, eq) == 0
            }
        }
        #[inline(always)]
        unsafe fn any_surrogate4(v: &[Self; 4]) -> bool {
            // SAFETY: AVX2 is enabled.
            unsafe {
                let f8 = _mm256_set1_epi16((if LE { 0xF800u16 } else { 0x00F8 }).cast_signed());
                let d8 = _mm256_set1_epi16((if LE { 0xD800u16 } else { 0x00D8 }).cast_signed());
                let s0 = _mm256_cmpeq_epi16(_mm256_and_si256(v[0].0, f8), d8);
                let s1 = _mm256_cmpeq_epi16(_mm256_and_si256(v[1].0, f8), d8);
                let s2 = _mm256_cmpeq_epi16(_mm256_and_si256(v[2].0, f8), d8);
                let s3 = _mm256_cmpeq_epi16(_mm256_and_si256(v[3].0, f8), d8);
                let any = _mm256_or_si256(_mm256_or_si256(s0, s1), _mm256_or_si256(s2, s3));
                _mm256_testz_si256(any, any) == 0
            }
        }
        #[inline(always)]
        unsafe fn any_surrogate8(ptr: *const u8) -> bool {
            // SAFETY: caller guarantees `ptr` is valid for 256 bytes and AVX2 is enabled.
            unsafe {
                let f8 = _mm256_set1_epi16((if LE { 0xF800u16 } else { 0x00F8 }).cast_signed());
                let d8 = _mm256_set1_epi16((if LE { 0xD800u16 } else { 0x00D8 }).cast_signed());
                let s0 = _mm256_cmpeq_epi16(
                    _mm256_and_si256(<Self as BytesVec<LE>>::load(ptr).0, f8),
                    d8,
                );
                let s1 = _mm256_cmpeq_epi16(
                    _mm256_and_si256(<Self as BytesVec<LE>>::load(ptr.add(32)).0, f8),
                    d8,
                );
                let s2 = _mm256_cmpeq_epi16(
                    _mm256_and_si256(<Self as BytesVec<LE>>::load(ptr.add(64)).0, f8),
                    d8,
                );
                let s3 = _mm256_cmpeq_epi16(
                    _mm256_and_si256(<Self as BytesVec<LE>>::load(ptr.add(96)).0, f8),
                    d8,
                );
                let s4 = _mm256_cmpeq_epi16(
                    _mm256_and_si256(<Self as BytesVec<LE>>::load(ptr.add(128)).0, f8),
                    d8,
                );
                let s5 = _mm256_cmpeq_epi16(
                    _mm256_and_si256(<Self as BytesVec<LE>>::load(ptr.add(160)).0, f8),
                    d8,
                );
                let s6 = _mm256_cmpeq_epi16(
                    _mm256_and_si256(<Self as BytesVec<LE>>::load(ptr.add(192)).0, f8),
                    d8,
                );
                let s7 = _mm256_cmpeq_epi16(
                    _mm256_and_si256(<Self as BytesVec<LE>>::load(ptr.add(224)).0, f8),
                    d8,
                );
                let m0 = _mm256_or_si256(_mm256_or_si256(s0, s1), _mm256_or_si256(s2, s3));
                let m1 = _mm256_or_si256(_mm256_or_si256(s4, s5), _mm256_or_si256(s6, s7));
                let any = _mm256_or_si256(m0, m1);
                _mm256_testz_si256(any, any) == 0
            }
        }
        #[inline(always)]
        unsafe fn classify(self) -> (M16x16, M16x16) {
            // SAFETY: AVX2 is enabled.
            unsafe {
                let fc = _mm256_set1_epi16((if LE { 0xFC00u16 } else { 0x00FC }).cast_signed());
                let d8 = _mm256_set1_epi16((if LE { 0xD800u16 } else { 0x00D8 }).cast_signed());
                let dc = _mm256_set1_epi16((if LE { 0xDC00u16 } else { 0x00DC }).cast_signed());
                let m = _mm256_and_si256(self.0, fc);
                (M16x16(_mm256_cmpeq_epi16(m, d8)), M16x16(_mm256_cmpeq_epi16(m, dc)))
            }
        }
        #[inline(always)]
        unsafe fn replace(self, mask: M16x16) -> Self {
            // SAFETY: AVX2 is enabled.
            Self(unsafe {
                _mm256_blendv_epi8(
                    self.0,
                    _mm256_set1_epi16(repl_ne_u16::<LE>().cast_signed()),
                    mask.0,
                )
            })
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn find_lone<const LE: bool>(
        ptr: *const u8,
        unit_len: usize,
    ) -> Option<usize> {
        // SAFETY: `#[target_feature(enable = "avx2")]` guarantees AVX2.
        unsafe { find_lone_bytes_simd::<LE, BytesAvx2>(ptr, unit_len) }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn fix<const LE: bool, const IN_PLACE: bool>(
        src: *const u8,
        dst: *mut u8,
        unit_len: usize,
        start: usize,
    ) {
        // SAFETY: `#[target_feature(enable = "avx2")]` guarantees AVX2.
        unsafe { fix_bytes_simd::<LE, BytesAvx2, IN_PLACE>(src, dst, unit_len, start) }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    any(all(target_feature = "avx512f", target_feature = "avx512bw"), feature = "std")
))]
mod avx512_bytes {
    use core::arch::x86_64::{
        __m512i, _mm512_and_si512, _mm512_cmpeq_epi16_mask, _mm512_loadu_si512,
        _mm512_mask_mov_epi16, _mm512_set1_epi16, _mm512_storeu_si512,
    };

    use crate::arch::avx512::M16x32;

    use super::{BytesVec, find_lone_bytes_simd, fix_bytes_simd, repl_ne_u16};

    #[derive(Clone, Copy)]
    struct BytesAvx512(__m512i);

    impl<const LE: bool> BytesVec<LE> for BytesAvx512 {
        type Mask = M16x32;
        const LANES: usize = 32;

        #[inline(always)]
        unsafe fn load(ptr: *const u8) -> Self {
            // SAFETY: caller guarantees `ptr` is valid for 64 bytes and AVX-512F/BW are enabled.
            Self(unsafe { _mm512_loadu_si512(ptr.cast::<__m512i>()) })
        }
        #[inline(always)]
        unsafe fn store(self, ptr: *mut u8) {
            // SAFETY: caller guarantees `ptr` is valid for 64 bytes and AVX-512F/BW are enabled.
            unsafe { _mm512_storeu_si512(ptr.cast::<__m512i>(), self.0) }
        }
        #[inline(always)]
        unsafe fn any_surrogate(self) -> bool {
            // SAFETY: AVX-512F/BW are enabled.
            unsafe {
                let f8 = _mm512_set1_epi16((if LE { 0xF800u16 } else { 0x00F8 }).cast_signed());
                let d8 = _mm512_set1_epi16((if LE { 0xD800u16 } else { 0x00D8 }).cast_signed());
                _mm512_cmpeq_epi16_mask(_mm512_and_si512(self.0, f8), d8) != 0
            }
        }
        #[inline(always)]
        unsafe fn any_surrogate4(v: &[Self; 4]) -> bool {
            // SAFETY: AVX-512F/BW are enabled.
            unsafe {
                let f8 = _mm512_set1_epi16((if LE { 0xF800u16 } else { 0x00F8 }).cast_signed());
                let d8 = _mm512_set1_epi16((if LE { 0xD800u16 } else { 0x00D8 }).cast_signed());
                let m0 = _mm512_cmpeq_epi16_mask(_mm512_and_si512(v[0].0, f8), d8);
                let m1 = _mm512_cmpeq_epi16_mask(_mm512_and_si512(v[1].0, f8), d8);
                let m2 = _mm512_cmpeq_epi16_mask(_mm512_and_si512(v[2].0, f8), d8);
                let m3 = _mm512_cmpeq_epi16_mask(_mm512_and_si512(v[3].0, f8), d8);
                (m0 | m1 | m2 | m3) != 0
            }
        }
        #[inline(always)]
        unsafe fn any_surrogate8(ptr: *const u8) -> bool {
            // SAFETY: caller guarantees `ptr` is valid for 512 bytes and AVX-512F/BW are enabled.
            unsafe {
                let f8 = _mm512_set1_epi16((if LE { 0xF800u16 } else { 0x00F8 }).cast_signed());
                let d8 = _mm512_set1_epi16((if LE { 0xD800u16 } else { 0x00D8 }).cast_signed());
                let m0 = _mm512_cmpeq_epi16_mask(
                    _mm512_and_si512(<Self as BytesVec<LE>>::load(ptr).0, f8),
                    d8,
                );
                let m1 = _mm512_cmpeq_epi16_mask(
                    _mm512_and_si512(<Self as BytesVec<LE>>::load(ptr.add(64)).0, f8),
                    d8,
                );
                let m2 = _mm512_cmpeq_epi16_mask(
                    _mm512_and_si512(<Self as BytesVec<LE>>::load(ptr.add(128)).0, f8),
                    d8,
                );
                let m3 = _mm512_cmpeq_epi16_mask(
                    _mm512_and_si512(<Self as BytesVec<LE>>::load(ptr.add(192)).0, f8),
                    d8,
                );
                let m4 = _mm512_cmpeq_epi16_mask(
                    _mm512_and_si512(<Self as BytesVec<LE>>::load(ptr.add(256)).0, f8),
                    d8,
                );
                let m5 = _mm512_cmpeq_epi16_mask(
                    _mm512_and_si512(<Self as BytesVec<LE>>::load(ptr.add(320)).0, f8),
                    d8,
                );
                let m6 = _mm512_cmpeq_epi16_mask(
                    _mm512_and_si512(<Self as BytesVec<LE>>::load(ptr.add(384)).0, f8),
                    d8,
                );
                let m7 = _mm512_cmpeq_epi16_mask(
                    _mm512_and_si512(<Self as BytesVec<LE>>::load(ptr.add(448)).0, f8),
                    d8,
                );
                (m0 | m1 | m2 | m3 | m4 | m5 | m6 | m7) != 0
            }
        }
        #[inline(always)]
        unsafe fn classify(self) -> (M16x32, M16x32) {
            // SAFETY: AVX-512F/BW are enabled.
            unsafe {
                let fc = _mm512_set1_epi16((if LE { 0xFC00u16 } else { 0x00FC }).cast_signed());
                let d8 = _mm512_set1_epi16((if LE { 0xD800u16 } else { 0x00D8 }).cast_signed());
                let dc = _mm512_set1_epi16((if LE { 0xDC00u16 } else { 0x00DC }).cast_signed());
                let m = _mm512_and_si512(self.0, fc);
                (M16x32(_mm512_cmpeq_epi16_mask(m, d8)), M16x32(_mm512_cmpeq_epi16_mask(m, dc)))
            }
        }
        #[inline(always)]
        unsafe fn replace(self, mask: M16x32) -> Self {
            // SAFETY: AVX-512F/BW are enabled.
            Self(unsafe {
                _mm512_mask_mov_epi16(
                    self.0,
                    mask.0,
                    _mm512_set1_epi16(repl_ne_u16::<LE>().cast_signed()),
                )
            })
        }
    }

    #[target_feature(enable = "avx512f", enable = "avx512bw")]
    pub(super) unsafe fn find_lone<const LE: bool>(
        ptr: *const u8,
        unit_len: usize,
    ) -> Option<usize> {
        // SAFETY: `#[target_feature]` guarantees AVX-512F + AVX-512BW.
        unsafe { find_lone_bytes_simd::<LE, BytesAvx512>(ptr, unit_len) }
    }

    #[target_feature(enable = "avx512f", enable = "avx512bw")]
    pub(super) unsafe fn fix<const LE: bool, const IN_PLACE: bool>(
        src: *const u8,
        dst: *mut u8,
        unit_len: usize,
        start: usize,
    ) {
        // SAFETY: `#[target_feature]` guarantees AVX-512F + AVX-512BW.
        unsafe { fix_bytes_simd::<LE, BytesAvx512, IN_PLACE>(src, dst, unit_len, start) }
    }
}

#[cfg(all(
    target_arch = "loongarch64",
    feature = "loongarch-simd",
    any(
        target_feature = "lsx",
        target_feature = "lasx",
        all(target_os = "linux", feature = "std")
    )
))]
#[allow(clippy::incompatible_msrv, reason = "opt-in loongarch-simd feature targets Rust 1.101+")]
mod lsx_bytes {
    use core::arch::loongarch64::{
        lsx_vand_v, lsx_vbitsel_v, lsx_vilvh_b, lsx_vilvl_b, lsx_vld, lsx_vmin_bu, lsx_vmskltz_b,
        lsx_vpickev_b, lsx_vpickod_b, lsx_vpickve2gr_wu, lsx_vreplgr2vr_b, lsx_vreplgr2vr_h,
        lsx_vseq_b, lsx_vslt_bu, lsx_vst, lsx_vsub_b, m128i,
    };

    use crate::arch::loongarch::M16x16;

    use super::{BytesVec, find_lone_bytes_simd, fix_bytes_simd, repl_ne_u16};

    #[derive(Clone, Copy)]
    struct BytesLsx(m128i, m128i);

    impl BytesLsx {
        #[inline(always)]
        unsafe fn hi<const LE: bool>(self) -> m128i {
            // `lsx_vpickod_b(hi, lo)` extracts odd bytes (LE high bytes); `lsx_vpickev_b(hi, lo)`
            // extracts even bytes (BE high bytes) directly without byte-swapping.
            // SAFETY: caller guarantees LSX support.
            unsafe {
                if LE { lsx_vpickod_b(self.1, self.0) } else { lsx_vpickev_b(self.1, self.0) }
            }
        }
    }

    #[inline(always)]
    unsafe fn movemask_b(v: m128i) -> u32 {
        // SAFETY: caller guarantees LSX support.
        unsafe { lsx_vpickve2gr_wu::<0>(lsx_vmskltz_b(v)) & 0xFFFF }
    }

    impl<const LE: bool> BytesVec<LE> for BytesLsx {
        type Mask = M16x16;
        const LANES: usize = 16;

        #[inline(always)]
        unsafe fn load(ptr: *const u8) -> Self {
            // SAFETY: caller guarantees `ptr` is valid for 32 bytes and LSX is enabled.
            unsafe { Self(lsx_vld::<0>(ptr.cast::<i8>()), lsx_vld::<0>(ptr.add(16).cast::<i8>())) }
        }
        #[inline(always)]
        unsafe fn store(self, ptr: *mut u8) {
            // SAFETY: caller guarantees `ptr` is valid for 32 bytes and LSX is enabled.
            unsafe {
                lsx_vst::<0>(self.0, ptr.cast::<i8>());
                lsx_vst::<0>(self.1, ptr.add(16).cast::<i8>());
            }
        }
        #[inline(always)]
        unsafe fn any_surrogate(self) -> bool {
            // SAFETY: LSX is enabled.
            unsafe {
                let d8 = lsx_vreplgr2vr_b(i32::from(0xD8u8.cast_signed()));
                let s = lsx_vsub_b(self.hi::<LE>(), d8);
                movemask_b(lsx_vslt_bu(s, lsx_vreplgr2vr_b(8))) != 0
            }
        }
        #[inline(always)]
        unsafe fn any_surrogate4(v: &[Self; 4]) -> bool {
            // SAFETY: LSX is enabled.
            unsafe {
                let d8 = lsx_vreplgr2vr_b(i32::from(0xD8u8.cast_signed()));
                let s0 = lsx_vsub_b(v[0].hi::<LE>(), d8);
                let s1 = lsx_vsub_b(v[1].hi::<LE>(), d8);
                let s2 = lsx_vsub_b(v[2].hi::<LE>(), d8);
                let s3 = lsx_vsub_b(v[3].hi::<LE>(), d8);
                let min = lsx_vmin_bu(lsx_vmin_bu(s0, s1), lsx_vmin_bu(s2, s3));
                movemask_b(lsx_vslt_bu(min, lsx_vreplgr2vr_b(8))) != 0
            }
        }
        #[inline(always)]
        unsafe fn any_surrogate8(ptr: *const u8) -> bool {
            // SAFETY: caller guarantees `ptr` is valid for 256 bytes and LSX is enabled.
            unsafe {
                let d8 = lsx_vreplgr2vr_b(i32::from(0xD8u8.cast_signed()));
                let s0 = lsx_vsub_b(<Self as BytesVec<LE>>::load(ptr).hi::<LE>(), d8);
                let s1 = lsx_vsub_b(<Self as BytesVec<LE>>::load(ptr.add(32)).hi::<LE>(), d8);
                let s2 = lsx_vsub_b(<Self as BytesVec<LE>>::load(ptr.add(64)).hi::<LE>(), d8);
                let s3 = lsx_vsub_b(<Self as BytesVec<LE>>::load(ptr.add(96)).hi::<LE>(), d8);
                let s4 = lsx_vsub_b(<Self as BytesVec<LE>>::load(ptr.add(128)).hi::<LE>(), d8);
                let s5 = lsx_vsub_b(<Self as BytesVec<LE>>::load(ptr.add(160)).hi::<LE>(), d8);
                let s6 = lsx_vsub_b(<Self as BytesVec<LE>>::load(ptr.add(192)).hi::<LE>(), d8);
                let s7 = lsx_vsub_b(<Self as BytesVec<LE>>::load(ptr.add(224)).hi::<LE>(), d8);
                let m0 = lsx_vmin_bu(lsx_vmin_bu(s0, s1), lsx_vmin_bu(s2, s3));
                let m1 = lsx_vmin_bu(lsx_vmin_bu(s4, s5), lsx_vmin_bu(s6, s7));
                movemask_b(lsx_vslt_bu(lsx_vmin_bu(m0, m1), lsx_vreplgr2vr_b(8))) != 0
            }
        }
        #[inline(always)]
        unsafe fn classify(self) -> (M16x16, M16x16) {
            // SAFETY: LSX is enabled.
            unsafe {
                let fc = lsx_vreplgr2vr_b(i32::from(0xFCu8.cast_signed()));
                let d8 = lsx_vreplgr2vr_b(i32::from(0xD8u8.cast_signed()));
                let dc = lsx_vreplgr2vr_b(i32::from(0xDCu8.cast_signed()));
                let masked = lsx_vand_v(self.hi::<LE>(), fc);
                (M16x16(lsx_vseq_b(masked, d8)), M16x16(lsx_vseq_b(masked, dc)))
            }
        }
        #[inline(always)]
        unsafe fn replace(self, mask: M16x16) -> Self {
            // SAFETY: LSX is enabled.
            unsafe {
                let repl = lsx_vreplgr2vr_h(i32::from(repl_ne_u16::<LE>().cast_signed()));
                let lo_m = lsx_vilvl_b(mask.0, mask.0);
                let hi_m = lsx_vilvh_b(mask.0, mask.0);
                Self(lsx_vbitsel_v(self.0, repl, lo_m), lsx_vbitsel_v(self.1, repl, hi_m))
            }
        }
    }

    #[target_feature(enable = "lsx")]
    pub(super) unsafe fn find_lone<const LE: bool>(
        ptr: *const u8,
        unit_len: usize,
    ) -> Option<usize> {
        // SAFETY: `#[target_feature(enable = "lsx")]` guarantees LSX.
        unsafe { find_lone_bytes_simd::<LE, BytesLsx>(ptr, unit_len) }
    }

    #[target_feature(enable = "lsx")]
    pub(super) unsafe fn fix<const LE: bool, const IN_PLACE: bool>(
        src: *const u8,
        dst: *mut u8,
        unit_len: usize,
        start: usize,
    ) {
        // SAFETY: `#[target_feature(enable = "lsx")]` guarantees LSX.
        unsafe { fix_bytes_simd::<LE, BytesLsx, IN_PLACE>(src, dst, unit_len, start) }
    }
}

// ---------------------------------------------------------------------------
// Dispatch and public entry points
// ---------------------------------------------------------------------------

/// Find the first lone surrogate code-unit index in `unit_len` UTF-16LE/BE code units
/// starting at `ptr` (no alignment required).
#[inline]
fn find_lone_units<const LE: bool>(ptr: *const u8, unit_len: usize) -> Option<usize> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `ptr` is valid for `2 * unit_len` bytes and NEON is baseline on AArch64.
    return unsafe { neon_bytes::find_lone::<LE>(ptr, unit_len) };

    #[cfg(all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ))]
    // SAFETY: `ptr` is valid for `2 * unit_len` bytes and SIMD128 is enabled.
    return unsafe { wasm_bytes::find_lone::<LE>(ptr, unit_len) };

    #[allow(unreachable_code)]
    {
        #[cfg(all(
            target_arch = "x86_64",
            any(all(target_feature = "avx512f", target_feature = "avx512bw"), feature = "std")
        ))]
        if crate::arch::has_avx512() {
            // SAFETY: AVX-512F + AVX-512BW verified above.
            return unsafe { avx512_bytes::find_lone::<LE>(ptr, unit_len) };
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(
                target_feature = "avx2",
                all(target_feature = "avx512f", target_feature = "avx512bw"),
                feature = "std"
            )
        ))]
        if crate::arch::has_avx2() {
            // SAFETY: AVX2 verified above.
            return unsafe { avx2_bytes::find_lone::<LE>(ptr, unit_len) };
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(target_feature = "sse2", feature = "std")
        ))]
        if crate::arch::has_sse2() {
            // SAFETY: SSE2 verified above.
            return unsafe { sse2_bytes::find_lone::<LE>(ptr, unit_len) };
        }
        #[cfg(all(
            target_arch = "loongarch64",
            feature = "loongarch-simd",
            any(
                target_feature = "lsx",
                target_feature = "lasx",
                all(target_os = "linux", feature = "std")
            )
        ))]
        if crate::arch::loongarch::has_lsx() {
            // SAFETY: LSX verified above.
            return unsafe { lsx_bytes::find_lone::<LE>(ptr, unit_len) };
        }
        // SAFETY: `ptr` is valid for `2 * unit_len` bytes.
        unsafe { find_lone_bytes_swar::<LE>(ptr, unit_len) }
    }
}

/// Replace lone surrogates in `src[2*start..2*unit_len]` into `dst[2*start..2*unit_len]`.
///
/// # Safety
/// `src` must be valid for reading `2 * unit_len` bytes, `dst` valid for writing
/// `2 * unit_len` bytes (either equal to `src` when `IN_PLACE` or non-overlapping), and
/// `start <= unit_len`.
#[inline]
unsafe fn fix_units<const LE: bool, const IN_PLACE: bool>(
    src: *const u8,
    dst: *mut u8,
    unit_len: usize,
    start: usize,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: forwarded from the caller; NEON is baseline on AArch64.
        unsafe { neon_bytes::fix::<LE, IN_PLACE>(src, dst, unit_len, start) };
        return;
    }

    #[cfg(all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ))]
    {
        // SAFETY: forwarded from the caller; SIMD128 is enabled.
        unsafe { wasm_bytes::fix::<LE, IN_PLACE>(src, dst, unit_len, start) };
        return;
    }

    #[allow(unreachable_code)]
    {
        #[cfg(all(
            target_arch = "x86_64",
            any(all(target_feature = "avx512f", target_feature = "avx512bw"), feature = "std")
        ))]
        if crate::arch::has_avx512() {
            // SAFETY: AVX-512F + AVX-512BW verified above.
            unsafe { avx512_bytes::fix::<LE, IN_PLACE>(src, dst, unit_len, start) };
            return;
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(
                target_feature = "avx2",
                all(target_feature = "avx512f", target_feature = "avx512bw"),
                feature = "std"
            )
        ))]
        if crate::arch::has_avx2() {
            // SAFETY: AVX2 verified above.
            unsafe { avx2_bytes::fix::<LE, IN_PLACE>(src, dst, unit_len, start) };
            return;
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(target_feature = "sse2", feature = "std")
        ))]
        if crate::arch::has_sse2() {
            // SAFETY: SSE2 verified above.
            unsafe { sse2_bytes::fix::<LE, IN_PLACE>(src, dst, unit_len, start) };
            return;
        }
        #[cfg(all(
            target_arch = "loongarch64",
            feature = "loongarch-simd",
            any(
                target_feature = "lsx",
                target_feature = "lasx",
                all(target_os = "linux", feature = "std")
            )
        ))]
        if crate::arch::loongarch::has_lsx() {
            // SAFETY: LSX verified above.
            unsafe { lsx_bytes::fix::<LE, IN_PLACE>(src, dst, unit_len, start) };
            return;
        }
        // SAFETY: forwarded from the caller.
        unsafe { fix_units_swar::<LE>(src, dst, unit_len, start) };
    }
}

/// Return the **byte offset** of the first lone surrogate (or trailing odd byte) in
/// `bytes`, interpreted as UTF-16LE (`LE = true`) or UTF-16BE (`LE = false`).
#[inline]
pub(crate) fn first_lone_byte_offset<const LE: bool>(bytes: &[u8]) -> Option<usize> {
    if let Some(units) = as_native_u16_slice::<LE>(bytes) {
        return crate::arch::utf16_find_lone(units).map(|idx| idx * 2);
    }

    let unit_len = bytes.len() / 2;
    if let Some(idx) = find_lone_units::<LE>(bytes.as_ptr(), unit_len) {
        return Some(idx * 2);
    }
    if (bytes.len() & 1) != 0 { Some(bytes.len() - 1) } else { None }
}

/// Replace lone surrogates in `bytes` in place (returns `true` if anything changed).
///
/// # Panics
/// If `bytes.len()` is odd.
#[inline]
pub(crate) fn to_well_formed_bytes_in_place<const LE: bool>(bytes: &mut [u8]) -> bool {
    assert_eq!(bytes.len() & 1, 0, "UTF-16 byte slice must have an even length");
    if let Some(units) = as_native_u16_slice_mut::<LE>(bytes) {
        return super::to_well_formed_in_place(units);
    }
    let unit_len = bytes.len() / 2;
    let Some(first) = find_lone_units::<LE>(bytes.as_ptr(), unit_len) else {
        return false;
    };
    let ptr = bytes.as_mut_ptr();
    // SAFETY: `ptr` is valid for `2 * unit_len` bytes, in-place is allowed.
    unsafe { fix_units::<LE, true>(ptr, ptr, unit_len, first) };
    true
}

/// Copy `src` to `dst` replacing lone surrogates with U+FFFD (preserving LE/BE byte order).
///
/// # Panics
/// If `src.len() != dst.len()` or `src.len()` is odd.
#[inline]
pub(crate) fn to_well_formed_bytes_into<const LE: bool>(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len(), "`src` and `dst` must have the same length");
    assert_eq!(src.len() & 1, 0, "UTF-16 byte slice must have an even length");
    if let (Some(s), Some(d)) = (as_native_u16_slice::<LE>(src), as_native_u16_slice_mut::<LE>(dst))
    {
        super::to_well_formed_into(s, d);
        return;
    }
    let unit_len = src.len() / 2;
    // SAFETY: equal even lengths; `&mut` guarantees non-overlap.
    unsafe { fix_units::<LE, false>(src.as_ptr(), dst.as_mut_ptr(), unit_len, 0) };
}

/// Return `Cow::Borrowed(bytes)` if well-formed, otherwise allocate a fixed byte buffer.
///
/// # Panics
/// If `bytes.len()` is odd.
#[cfg(feature = "alloc")]
#[inline]
pub(crate) fn to_well_formed_bytes<const LE: bool>(bytes: &[u8]) -> Cow<'_, [u8]> {
    assert_eq!(bytes.len() & 1, 0, "UTF-16 byte slice must have an even length");
    let Some(first_byte) = first_lone_byte_offset::<LE>(bytes) else {
        return Cow::Borrowed(bytes);
    };
    let mut out = Vec::<u8>::with_capacity(bytes.len());
    let src = bytes.as_ptr();
    let dst = out.as_mut_ptr();
    let unit_len = bytes.len() / 2;
    let first_unit = first_byte / 2;
    // SAFETY: `out` has capacity for `bytes.len()` bytes; prefix `[0..first_byte)` is copied
    // and `[first_unit..unit_len)` is completely written before `set_len`.
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, first_byte);
        if is_native_endian::<LE>()
            && (src as usize).is_multiple_of(align_of::<u16>())
            && (dst as usize).is_multiple_of(align_of::<u16>())
        {
            crate::arch::utf16_fix::<false>(
                src.cast::<u16>(),
                dst.cast::<u16>(),
                unit_len,
                first_unit,
            );
        } else {
            fix_units::<LE, false>(src, dst, unit_len, first_unit);
        }
        out.set_len(bytes.len());
    }
    Cow::Owned(out)
}
