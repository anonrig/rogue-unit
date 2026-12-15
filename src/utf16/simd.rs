//! Backend-independent SIMD lone-surrogate detection and replacement.
//!
//! A code unit `s[j]` is a *lone surrogate* if it is
//!
//! - a high (leading) surrogate `0xD800..=0xDBFF` not followed by a low surrogate, or
//! - a low (trailing) surrogate `0xDC00..=0xDFFF` not preceded by a high surrogate.
//!
//! Every adjacent pair `(s[j - 1], s[j])` is *mismatched* iff `is_high(s[j - 1]) != is_low(s[j])`.
//! By carrying each vector's `is_high` mask across vector boundaries (`prev1`) instead of issuing
//! overlapping memory loads, every code unit is loaded from memory **once**, aligned when the
//! input is aligned:
//!
//! - `find_lone` stops at the first mismatched pair `(pos - 1, pos)`: if `s[pos - 1]` is a high
//!   surrogate then `pos - 1` is the first lone surrogate, otherwise `pos` is a lone low surrogate.
//! - `fix` derives the exact per-lane lone mask directly from `is_high`, `is_low`, and `prev_high`:
//!   `lone_low = is_low & !prev_high` and `lone_prev_high = prev_high & !is_low` (shifted left by
//!   one lane via `next1`), still with zero extra memory loads.
//!
//! Clean regions (no surrogates at all) run in a dedicated tight loop checking `8 * LANES` code
//! units per horizontal reduction.

use super::scalar;

/// U+FFFD REPLACEMENT CHARACTER.
pub(crate) const REPLACEMENT: u16 = 0xFFFD;

/// How many blocks to stay in the surrogate-present loop before re-testing for clean text.
const PAIRED_RUN: usize = 32;

/// How many blocks to stay in the branchless replacement loop after two consecutive blocks
/// contained lone surrogates.
const BROKEN_RUN: usize = 16;

/// One bit of information per code unit: a comparison result.
///
/// All methods are `unsafe`: implementations use CPU-specific instructions, so
/// the caller must make sure the CPU supports them.
pub(crate) trait Utf16Mask: Copy {
    /// The mask with no lane set.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn none() -> Self;
    /// A mask with only the last lane (`LANES - 1`) set iff `last_set`, and all others clear.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn from_last(last_set: bool) -> Self;
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn or(self, other: Self) -> Self;
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn xor(self, other: Self) -> Self;
    /// `self & !other`.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn and_not(self, other: Self) -> Self;
    /// Shift lanes right by 1, bringing in `prev`'s last lane at index 0:
    /// `[prev[LANES - 1], self[0], ..., self[LANES - 2]]`.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn prev1(self, prev: Self) -> Self;
    /// Shift lanes left by 1, bringing in `next`'s first lane at index `LANES - 1`:
    /// `[self[1], ..., self[LANES - 1], next[0]]`.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn next1(self, next: Self) -> Self;
    /// `true` if any lane is set.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn any(self) -> bool;
    /// `true` if lane 0 is set.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn lane0_set(self) -> bool;
    /// `true` if the last lane (`LANES - 1`) is set.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn last_lane_set(self) -> bool;
    /// Index of the first set lane, for a mask which has at least one.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn first_set(self) -> usize;
    /// Pack 4 masks (each of `LANES` lanes, up to 64 total) into a `u64` bitmask (bit
    /// `k * LANES + j` is lane `j` of `m[k]`), if the backend can do so cheaply.
    ///
    /// # Safety
    /// The CPU must support the backend.
    #[inline(always)]
    unsafe fn bitmask4(_m: [Self; 4]) -> Option<u64> {
        None
    }
}

/// `LANES` consecutive UTF-16 code units.
///
/// The operations are the questions the algorithm asks, not raw arithmetic, so each
/// backend can answer them its own way: NEON loads 16 code units with `ldp` and packs
/// their high bytes with `uzp2`, classifying 16 units per 16-byte instruction while still
/// storing with plain `stp`.
///
/// All methods are `unsafe`: implementations use CPU-specific instructions, so
/// the caller must make sure the CPU supports them.
pub(crate) trait Utf16Vector: Copy {
    /// The comparison results for a vector.
    type Mask: Utf16Mask;
    /// Number of code units.
    const LANES: usize;

    /// # Safety
    /// `ptr` must be valid for reading `LANES` `u16`s (no alignment needed), and the CPU
    /// must support the backend.
    unsafe fn load(ptr: *const u16) -> Self;
    /// # Safety
    /// `ptr` must be valid for writing `LANES` `u16`s (no alignment needed), and the CPU
    /// must support the backend.
    unsafe fn store(self, ptr: *mut u16);
    /// `true` if any lane of `self` is a surrogate (`0xD800..=0xDFFF`).
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn any_surrogate(self) -> bool;
    /// `true` if any lane of the 4 vectors is a surrogate (`0xD800..=0xDFFF`).
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn any_surrogate4(v: &[Self; 4]) -> bool;
    /// `true` if any of the `8 * LANES` code units at `ptr` is a surrogate.
    ///
    /// # Safety
    /// `ptr` must be valid for reading `8 * LANES` `u16`s, and the CPU must support the backend.
    unsafe fn any_surrogate8(ptr: *const u16) -> bool;
    /// Returns `(highs, lows)`: masks of high (`0xD800..=0xDBFF`) and low (`0xDC00..=0xDFFF`)
    /// surrogate lanes.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn classify(self) -> (Self::Mask, Self::Mask);
    /// `self` with the lanes set in `mask` replaced by U+FFFD.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn replace(self, mask: Self::Mask) -> Self;
    /// Write U+FFFD to every lane set in `mask` at `ptr` (for in-place replacement;
    /// backends with masked stores like AVX-512 can override this to avoid rewriting clean
    /// lanes).
    ///
    /// # Safety
    /// `ptr` must be valid for writing `LANES` `u16`s, already containing `self`, and the
    /// CPU must support the backend.
    #[inline(always)]
    unsafe fn replace_in_place(self, mask: Self::Mask, ptr: *mut u16) {
        // SAFETY: forwarded from the caller.
        unsafe {
            if mask.any() {
                self.replace(mask).store(ptr);
            }
        }
    }
}

/// Load four consecutive vectors at `ptr`.
///
/// # Safety
/// `ptr` must be valid for reading `4 * LANES` `u16`s, and the CPU must support the backend.
#[inline(always)]
unsafe fn load4<V: Utf16Vector>(ptr: *const u16) -> [V; 4] {
    let l = V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe { [V::load(ptr), V::load(ptr.add(l)), V::load(ptr.add(2 * l)), V::load(ptr.add(3 * l))] }
}

/// Store four consecutive vectors to `ptr`.
///
/// # Safety
/// `ptr` must be valid for writing `4 * LANES` `u16`s, and the CPU must support the backend.
#[inline(always)]
unsafe fn store4<V: Utf16Vector>(v: [V; 4], ptr: *mut u16) {
    let l = V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        v[0].store(ptr);
        v[1].store(ptr.add(l));
        v[2].store(ptr.add(2 * l));
        v[3].store(ptr.add(3 * l));
    }
}

/// Given the index `pos` of the first mismatched pair `(pos - 1, pos)`, return the index
/// of the first lone surrogate (`pos - 1` if `s[pos - 1]` is a high surrogate, else `pos`).
#[inline(always)]
fn resolve_mismatch(s: &[u16], pos: usize) -> usize {
    if pos > 0 && scalar::is_high(s[pos - 1]) { pos - 1 } else { pos }
}

/// Check a 4-vector block `cur` at `i`, returning `Some(lone_index)` on mismatch or
/// updating `carried_hi` on success.
#[inline(always)]
unsafe fn check_paired_block<V: Utf16Vector>(
    s: &[u16],
    i: usize,
    cur: [V; 4],
    carried_hi: &mut V::Mask,
) -> Option<usize> {
    let lanes = V::LANES;
    // SAFETY: the caller guarantees the CPU supports the backend.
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
            return Some(resolve_mismatch(s, i + k * lanes + m.first_set()));
        }
        *carried_hi = h3;
        None
    }
}

/// Check two consecutive 4-vector blocks (`8 * LANES` code units) at `i` with a single
/// horizontal mismatch check, returning `Some(lone_index)` on mismatch or updating
/// `carried_hi` on success.
#[inline(always)]
unsafe fn check_paired_double_block<V: Utf16Vector>(
    s: &[u16],
    i: usize,
    b0: [V; 4],
    b1: [V; 4],
    carried_hi: &mut V::Mask,
) -> Option<usize> {
    let lanes = V::LANES;
    // SAFETY: the caller guarantees the CPU supports the backend.
    unsafe {
        let (h0, l0) = b0[0].classify();
        let (h1, l1) = b0[1].classify();
        let (h2, l2) = b0[2].classify();
        let (h3, l3) = b0[3].classify();
        let m0 = h0.prev1(*carried_hi).xor(l0);
        let m1 = h1.prev1(h0).xor(l1);
        let m2 = h2.prev1(h1).xor(l2);
        let m3 = h3.prev1(h2).xor(l3);
        let (h4, l4) = b1[0].classify();
        let (h5, l5) = b1[1].classify();
        let (h6, l6) = b1[2].classify();
        let (h7, l7) = b1[3].classify();
        let m4 = h4.prev1(h3).xor(l4);
        let m5 = h5.prev1(h4).xor(l5);
        let m6 = h6.prev1(h5).xor(l6);
        let m7 = h7.prev1(h6).xor(l7);
        let any0 = m0.or(m1).or(m2.or(m3));
        let any1 = m4.or(m5).or(m6.or(m7));
        if any0.or(any1).any() {
            let (k, m) = if any0.any() {
                if m0.any() {
                    (0, m0)
                } else if m1.any() {
                    (1, m1)
                } else if m2.any() {
                    (2, m2)
                } else {
                    (3, m3)
                }
            } else if m4.any() {
                (4, m4)
            } else if m5.any() {
                (5, m5)
            } else if m6.any() {
                (6, m6)
            } else {
                (7, m7)
            };
            return Some(resolve_mismatch(s, i + k * lanes + m.first_set()));
        }
        *carried_hi = h7;
        None
    }
}

/// Index of the first lone surrogate in `s`, or `None` if `s` is well-formed UTF-16.
///
/// # Safety
/// The CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn find_lone<V: Utf16Vector>(s: &[u16]) -> Option<usize> {
    let lanes = V::LANES;
    let block = 4 * lanes;
    let len = s.len();
    let ptr = s.as_ptr();
    if len < lanes {
        return scalar::find_lone(s);
    }

    // SAFETY: the caller guarantees the CPU supports the backend. Every load is bounded by
    // `i + width <= len`.
    unsafe {
        // Short-input fast path (`LANES <= len < 4 * LANES`): when `len == LANES`, classify
        // only if `any_surrogate` fires; when `len <= 2 * LANES`, load both vectors once and
        // return immediately on clean text (the overwhelming majority of short strings).
        if len < block {
            let v0 = V::load(ptr);
            if len == lanes {
                if !v0.any_surrogate() {
                    return None;
                }
                let (hi, lo) = v0.classify();
                let mismatch = hi.prev1(V::Mask::none()).xor(lo);
                if mismatch.any() {
                    return Some(resolve_mismatch(s, mismatch.first_set()));
                }
                return if hi.last_lane_set() { Some(lanes - 1) } else { None };
            } else if len <= 2 * lanes {
                let v1 = V::load(ptr.add(len - lanes));
                if !v0.any_surrogate() && !v1.any_surrogate() {
                    return None;
                }
            }
        }

        let mut carried_hi = V::Mask::none();
        let mut i = 0;

        // Fast path for clean text (no surrogates): check 8 vectors per reduction before
        // entering the general loop.
        while i + 2 * block <= len && !V::any_surrogate8(ptr.add(i)) {
            i += 2 * block;
        }

        while i + block <= len {
            let cur = load4::<V>(ptr.add(i));
            if !V::any_surrogate4(&cur) {
                if carried_hi.last_lane_set() {
                    return Some(i - 1);
                }
                carried_hi = V::Mask::none();
                i += block;
                while i + 2 * block <= len && !V::any_surrogate8(ptr.add(i)) {
                    i += 2 * block;
                }
                continue;
            }

            // Surrogates present: stay in the tight paired loop for `PAIRED_RUN` blocks
            // (batching 2 blocks per horizontal mismatch check) before re-testing clean.
            if let Some(lone) = check_paired_block(s, i, cur, &mut carried_hi) {
                return Some(lone);
            }
            i += block;
            let run_end = i + (PAIRED_RUN - 1) * block;
            while i + 2 * block <= len && i + block < run_end {
                let b0 = load4::<V>(ptr.add(i));
                let b1 = load4::<V>(ptr.add(i + block));
                if let Some(lone) = check_paired_double_block(s, i, b0, b1, &mut carried_hi) {
                    return Some(lone);
                }
                i += 2 * block;
            }
            while i < run_end && i + block <= len {
                let next = load4::<V>(ptr.add(i));
                if let Some(lone) = check_paired_block(s, i, next, &mut carried_hi) {
                    return Some(lone);
                }
                i += block;
            }
        }

        // Remaining full vectors (0..3 vectors).
        while i + lanes <= len {
            let vec = V::load(ptr.add(i));
            let (hi, lo) = vec.classify();
            let mismatch = hi.prev1(carried_hi).xor(lo);
            if mismatch.any() {
                return Some(resolve_mismatch(s, i + mismatch.first_set()));
            }
            carried_hi = hi;
            i += lanes;
        }

        // Check if the last SIMD lane was a high surrogate, then finish the scalar tail.
        if carried_hi.last_lane_set() {
            if i == len || !scalar::is_low(s[i]) {
                return Some(i - 1);
            }
            i += 1;
        }
        scalar::find_lone(&s[i..]).map(|off| i + off)
    }
}

/// Buffer parameters shared across [`fix`] helpers.
#[derive(Clone, Copy)]
struct FixBuf {
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
}

/// Patch lone surrogates in `buf.dst[i..i + 4 * LANES]` (and `buf.dst[i - 1]` if
/// `i > buf.start`) given the 64-bit mismatch bitmask `bits` for pairs `(i + r - 1, i + r)`.
///
/// # Safety
/// `buf.src` and `buf.dst` must be valid through `i + 4 * LANES`, and `buf.dst` must already
/// contain `buf.src[i..i + 4 * LANES]`.
#[inline(always)]
unsafe fn patch_bitmask(buf: FixBuf, i: usize, mut bits: u64) {
    // SAFETY: forwarded from the caller; every `pos` is in `i..i + 64`.
    unsafe {
        while bits != 0 {
            let r = bits.trailing_zeros() as usize;
            let pos = i + r;
            let is_hi = pos > 0 && scalar::is_high(*buf.src.add(pos - 1));
            let target = pos - usize::from(is_hi);
            if target >= buf.start {
                *buf.dst.add(target) = REPLACEMENT;
            }
            bits &= bits - 1;
        }
    }
}

/// Branchlessly replace lone surrogates in `cur` and store to `buf.dst[i..]`.
/// When `CHECK_LONE` is `true`, returns whether any lone surrogate was present.
///
/// # Safety
/// Same as [`fix_paired_block`].
#[inline(always)]
unsafe fn fix_broken_block<V: Utf16Vector, const CHECK_LONE: bool>(
    buf: FixBuf,
    cur: [V; 4],
    i: usize,
    carried_hi: &mut V::Mask,
) -> bool {
    let lanes = V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        let (h0, l0) = cur[0].classify();
        let (h1, l1) = cur[1].classify();
        let (h2, l2) = cur[2].classify();
        let (h3, l3) = cur[3].classify();
        let ph0 = h0.prev1(*carried_hi);
        let ph1 = h1.prev1(h0);
        let ph2 = h2.prev1(h1);
        let ph3 = h3.prev1(h2);
        *carried_hi = h3;

        let lph0 = ph0.and_not(l0);
        let lph1 = ph1.and_not(l1);
        let lph2 = ph2.and_not(l2);
        let lph3 = ph3.and_not(l3);
        let boundary = i > buf.start && lph0.lane0_set();
        if boundary {
            *buf.dst.add(i - 1) = REPLACEMENT;
        }
        let lone0 = l0.and_not(ph0).or(lph0.next1(lph1));
        let lone1 = l1.and_not(ph1).or(lph1.next1(lph2));
        let lone2 = l2.and_not(ph2).or(lph2.next1(lph3));
        let lone3 = l3.and_not(ph3).or(lph3.next1(V::Mask::none()));

        cur[0].replace(lone0).store(buf.dst.add(i));
        cur[1].replace(lone1).store(buf.dst.add(i + lanes));
        cur[2].replace(lone2).store(buf.dst.add(i + 2 * lanes));
        cur[3].replace(lone3).store(buf.dst.add(i + 3 * lanes));
        if CHECK_LONE { boundary || lone0.or(lone1).or(lone2.or(lone3)).any() } else { true }
    }
}

/// Process one 4-vector block in `Paired` mode, returning `true` if the block was dense
/// enough with lone surrogates to warrant the branchless `Broken` loop.
#[inline(always)]
unsafe fn fix_paired_block<V: Utf16Vector, const IN_PLACE: bool>(
    buf: FixBuf,
    cur: [V; 4],
    i: usize,
    carried_hi: &mut V::Mask,
) -> bool {
    let lanes = V::LANES;
    // SAFETY: the caller guarantees `buf.src` and `buf.dst` are valid through `i + 4 * lanes`
    // and that the CPU supports the backend.
    unsafe {
        if !IN_PLACE {
            store4(cur, buf.dst.add(i));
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
            return false;
        }

        if let Some(bits) = V::Mask::bitmask4([m0, m1, m2, m3]) {
            patch_bitmask(buf, i, bits);
            // Bitmask patching is faster than full SIMD blend up to ~8 lone surrogates per
            // 64-unit block; only escalate to the branchless SIMD loop for denser errors.
            return bits.count_ones() > 8;
        }

        let lph0 = ph0.and_not(l0);
        let lph1 = ph1.and_not(l1);
        let lph2 = ph2.and_not(l2);
        let lph3 = ph3.and_not(l3);
        if i > buf.start && lph0.lane0_set() {
            *buf.dst.add(i - 1) = REPLACEMENT;
        }
        let lone0 = l0.and_not(ph0).or(lph0.next1(lph1));
        let lone1 = l1.and_not(ph1).or(lph1.next1(lph2));
        let lone2 = l2.and_not(ph2).or(lph2.next1(lph3));
        let lone3 = l3.and_not(ph3).or(lph3.next1(V::Mask::none()));

        // Both `IN_PLACE` and `!IN_PLACE` already have `cur[0..4]` in `buf.dst[i..]`, so
        // only vectors (or lanes, on AVX-512 masked stores) with lone surrogates are written.
        cur[0].replace_in_place(lone0, buf.dst.add(i));
        cur[1].replace_in_place(lone1, buf.dst.add(i + lanes));
        cur[2].replace_in_place(lone2, buf.dst.add(i + 2 * lanes));
        cur[3].replace_in_place(lone3, buf.dst.add(i + 3 * lanes));
        true
    }
}

/// Run up to `PAIRED_RUN` blocks in `Paired` mode, escalating to a branchless `Broken`
/// loop if two consecutive blocks are densely broken.
#[inline(always)]
unsafe fn run_surrogate_blocks<V: Utf16Vector, const IN_PLACE: bool>(
    buf: FixBuf,
    i: &mut usize,
    first: [V; 4],
    carried_hi: &mut V::Mask,
    broken_streak: &mut u32,
) {
    let block = 4 * V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        if *broken_streak >= 2 {
            // Dedicated branchless loop for dense lone surrogates: no horizontal reduction
            // until the last block of the run. Sound both out-of-place and in-place because
            // replacing a lone surrogate with U+FFFD never changes neighbor classification.
            let mut cur = first;
            let mut left = BROKEN_RUN;
            loop {
                left -= 1;
                let last = left == 0 || *i + 2 * block > buf.len;
                let had_lone = if last {
                    fix_broken_block::<V, true>(buf, cur, *i, carried_hi)
                } else {
                    fix_broken_block::<V, false>(buf, cur, *i, carried_hi)
                };
                *i += block;
                if last {
                    *broken_streak = if had_lone { 2 } else { 0 };
                    return;
                }
                cur = load4::<V>(buf.src.add(*i));
            }
        }

        let mut dense = fix_paired_block::<V, IN_PLACE>(buf, first, *i, carried_hi);
        *broken_streak = if dense { *broken_streak + 1 } else { 0 };
        *i += block;
        let run_end = *i + (PAIRED_RUN - 1) * block;
        while *i < run_end && *i + block <= buf.len {
            let cur = load4::<V>(buf.src.add(*i));
            if *broken_streak >= 2 {
                let mut block_vecs = cur;
                let mut left = BROKEN_RUN;
                loop {
                    left -= 1;
                    let last = left == 0 || *i + 2 * block > buf.len;
                    let had_lone = if last {
                        fix_broken_block::<V, true>(buf, block_vecs, *i, carried_hi)
                    } else {
                        fix_broken_block::<V, false>(buf, block_vecs, *i, carried_hi)
                    };
                    *i += block;
                    if last {
                        *broken_streak = if had_lone { 2 } else { 0 };
                        return;
                    }
                    block_vecs = load4::<V>(buf.src.add(*i));
                }
            }
            dense = fix_paired_block::<V, IN_PLACE>(buf, cur, *i, carried_hi);
            *broken_streak = if dense { *broken_streak + 1 } else { 0 };
            *i += block;
        }
    }
}

/// Write `src[start..len]` to `dst[start..len]`, with lone surrogates replaced by U+FFFD.
///
/// When `IN_PLACE` is `true`, `dst` must equal `src`, and clean/well-formed blocks are
/// not written.
///
/// # Safety
/// - `src` must be valid for reading `len` `u16`s.
/// - `dst` must be valid for writing `len` `u16`s, and either be `src` (with `IN_PLACE`) or
///   not overlap it.
/// - `start <= len`.
/// - The CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn fix<V: Utf16Vector, const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    let lanes = V::LANES;
    let block = 4 * lanes;
    let buf = FixBuf { src, dst, len, start };
    // SAFETY: the caller guarantees `src` and `dst` are valid for `len` code units and that
    // the CPU supports the backend.
    unsafe {
        if len - start < lanes {
            scalar::fix(src, dst, len, start);
            return;
        }

        let mut carried_hi = V::Mask::from_last(start > 0 && scalar::is_high(*src.add(start - 1)));
        let mut i = start;
        let mut broken_streak = 0u32;

        while i + block <= len {
            let cur = load4::<V>(src.add(i));
            if broken_streak < 2 && !V::any_surrogate4(&cur) {
                if carried_hi.last_lane_set() {
                    if i > start {
                        *dst.add(i - 1) = REPLACEMENT;
                    }
                    carried_hi = V::Mask::none();
                }
                if !IN_PLACE {
                    store4(cur, dst.add(i));
                }
                i += block;
                broken_streak = 0;

                // Tight clean loop: no surrogates, no carried high surrogate.
                if IN_PLACE {
                    while i + 2 * block <= len && !V::any_surrogate8(src.add(i)) {
                        i += 2 * block;
                    }
                } else {
                    while i + block <= len {
                        let next = load4::<V>(src.add(i));
                        if V::any_surrogate4(&next) {
                            run_surrogate_blocks::<V, IN_PLACE>(
                                buf,
                                &mut i,
                                next,
                                &mut carried_hi,
                                &mut broken_streak,
                            );
                            break;
                        }
                        store4(next, dst.add(i));
                        i += block;
                    }
                }
                continue;
            }

            run_surrogate_blocks::<V, IN_PLACE>(
                buf,
                &mut i,
                cur,
                &mut carried_hi,
                &mut broken_streak,
            );
        }

        // Remaining full vectors (0..3 vectors).
        while i + lanes <= len {
            let v = V::load(src.add(i));
            let (h, l) = v.classify();
            let ph = h.prev1(carried_hi);
            let lph = ph.and_not(l);
            if i > start && lph.lane0_set() {
                *dst.add(i - 1) = REPLACEMENT;
            }
            let lone = l.and_not(ph).or(lph.next1(V::Mask::none()));
            if IN_PLACE {
                v.replace_in_place(lone, dst.add(i));
            } else {
                v.replace(lone).store(dst.add(i));
            }
            carried_hi = h;
            i += lanes;
        }

        // Final scalar tail.
        if carried_hi.last_lane_set() {
            if i == len || !scalar::is_low(*src.add(i)) {
                if i > start {
                    *dst.add(i - 1) = REPLACEMENT;
                }
            } else {
                if !IN_PLACE {
                    *dst.add(i) = *src.add(i);
                }
                i += 1;
            }
        }
        if i < len {
            scalar::fix(src, dst, len, i);
        }
    }
}
