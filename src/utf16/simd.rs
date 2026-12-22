//! Backend-independent SIMD lone-surrogate detection and replacement.
//!
//! A code unit `s[j]` is a *lone surrogate* if it is
//!
//! - a high (leading) surrogate `0xD800..=0xDBFF` not followed by a low surrogate, or
//! - a low (trailing) surrogate `0xDC00..=0xDFFF` not preceded by a high surrogate.
//!
//! So `s` is well-formed iff every pair of neighbours *matches*: `is_high(s[j - 1]) ==
//! is_low(s[j])`, where there is no high surrogate before `s` and no low one after it. A pair
//! that does not match has one lone surrogate: `s[j - 1]` if that is a high one, or else
//! `s[j]`.
//!
//! Input is processed in blocks of 4 vectors. Text without surrogates is only tested for
//! that, 8 vectors at a time. Where there are surrogates, [`Utf16Vector::all_paired`] tests
//! runs of blocks for pairs that do not match. Inputs shorter than a block, and what is left
//! after the last whole block, are covered with vectors that overlap. The scalar code finds
//! the exact place in a block that has a lone surrogate.
//!
//! Everything is generic over the byte order of the code units in memory (`LE`) and makes no
//! assumption about alignment, so the same kernels serve `&[u16]` and UTF-16LE/BE bytes.
//!
//! These functions only get a backend's CPU features by being inlined into its entry points,
//! so all of them are `#[inline(always)]`, and they do not use closures, which cannot be.

use core::ptr::null_mut;

use super::scalar::{self, is_high, is_low, read, write};
use crate::utf8::simd::NONE;

/// U+FFFD REPLACEMENT CHARACTER.
pub(crate) const REPLACEMENT: u16 = 0xFFFD;

/// Longest run of blocks to test for pairs before testing for text without surrogates again.
const MAX_RUN: usize = 16;

/// The first of those runs after text without surrogates. They double in length.
const MIN_RUN: usize = 4;

/// How many blocks to keep looking at one by one after a lone surrogate.
const CAREFUL_RUN: usize = 8;

/// How many blocks to stay in the branchless replacement loop after two consecutive blocks
/// contained many lone surrogates.
const BROKEN_RUN: usize = 16;

/// One bit of information per code unit: a comparison result.
///
/// # Safety (of every method)
/// Implementations use CPU-specific instructions, so the caller must make sure the CPU
/// supports them.
pub(crate) trait Utf16Mask: Copy {
    /// Every lane set, or none.
    unsafe fn splat(set: bool) -> Self;
    unsafe fn or(self, other: Self) -> Self;
    unsafe fn xor(self, other: Self) -> Self;
    /// `self & !other`.
    unsafe fn and_not(self, other: Self) -> Self;
    /// `[prev[LANES - 1], self[0], ..., self[LANES - 2]]`.
    unsafe fn prev1(self, prev: Self) -> Self;
    /// `[self[1], ..., self[LANES - 1], next[0]]`.
    unsafe fn next1(self, next: Self) -> Self;
    /// `true` if any lane is set.
    unsafe fn any(self) -> bool;
    /// `true` if lane 0 is set.
    unsafe fn lane0_set(self) -> bool;
    /// Pack 4 masks into a bitmask (bit `k * LANES + j` is lane `j` of `m[k]`), if they fit
    /// and the backend can do so cheaply.
    #[inline(always)]
    unsafe fn bitmask4(_m: [Self; 4]) -> Option<u64> {
        None
    }
}

/// `LANES` consecutive UTF-16 code units, which are little-endian in memory iff `LE`.
///
/// The operations are the questions the algorithm asks, not raw arithmetic, so each
/// backend can answer them its own way: NEON packs the high bytes of 16 code units into one
/// vector with `uzp2`, AVX-512 compares into opmasks, AVX2 compares 16-bit lanes.
///
/// # Safety (of every method)
/// Same as [`Utf16Mask`]. Pointers must be valid for the code units described, and need no
/// alignment.
pub(crate) trait Utf16Vector<const LE: bool>: Copy {
    /// The comparison results for a vector.
    type Mask: Utf16Mask;
    /// What it takes to tell if there are any surrogates in one or more vectors.
    type Probe: Copy;
    /// Number of code units.
    const LANES: usize;

    unsafe fn load(ptr: *const u16) -> Self;
    unsafe fn store(self, ptr: *mut u16);
    /// The [`Probe`](Self::Probe) for this vector.
    unsafe fn probe(self) -> Self::Probe;
    /// One for the vectors of both `a` and `b`.
    unsafe fn combine(a: Self::Probe, b: Self::Probe) -> Self::Probe;
    /// `true` if any lane of those vectors is a surrogate.
    unsafe fn any_surrogate(probe: Self::Probe) -> bool;
    /// Masks of the high (`0xD800..=0xDBFF`) and the low (`0xDC00..=0xDFFF`) surrogates.
    unsafe fn classify(self) -> (Self::Mask, Self::Mask);
    /// `self` with the lanes set in `mask` replaced by U+FFFD.
    unsafe fn replace(self, mask: Self::Mask) -> Self;
    /// Write U+FFFD to every lane set in `mask` at `ptr`, which already contains `self`.
    #[inline(always)]
    unsafe fn replace_in_place(self, mask: Self::Mask, ptr: *mut u16) {
        // SAFETY: forwarded from the caller.
        unsafe {
            if mask.any() {
                self.replace(mask).store(ptr);
            }
        }
    }
    /// `true` if every code unit of the `blocks` (at most [`MAX_RUN`]) blocks at `src` matches
    /// the one before it. There must be a code unit before `src`. With `COPY`, also copies the
    /// blocks to `dst`, which is not used otherwise.
    #[inline(always)]
    unsafe fn all_paired<const COPY: bool>(src: *const u16, dst: *mut u16, blocks: usize) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe {
            let mut prev = Self::Mask::splat(is_high(read::<LE>(src.sub(1))));
            let mut mismatch = Self::Mask::splat(false);
            for b in 0..blocks {
                let v = load4::<LE, Self>(src.add(b * 4 * Self::LANES));
                if COPY {
                    store4(&v, dst.add(b * 4 * Self::LANES));
                }
                mismatch = mismatch.or(mismatches::<LE, Self>(&v, &mut prev));
            }
            !mismatch.any()
        }
    }
    /// [`find_lone_from_inline`], compiled out of line with the backend's CPU features, so that
    /// text without surrogates and short inputs do not pay for its register spills.
    unsafe fn find_lone_from(ptr: *const u16, len: usize, at: usize) -> usize;
}

// Where there is something to do for each vector of a block, the functions below spell that out:
// LLVM does not unroll loops for all backends, and copies the vectors to the stack if it does not.

/// Load the 4 vectors of the block at `ptr`.
#[inline(always)]
unsafe fn load4<const LE: bool, V: Utf16Vector<LE>>(ptr: *const u16) -> [V; 4] {
    let l = V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe { [V::load(ptr), V::load(ptr.add(l)), V::load(ptr.add(2 * l)), V::load(ptr.add(3 * l))] }
}

/// Store the block `v` at `ptr`.
#[inline(always)]
unsafe fn store4<const LE: bool, V: Utf16Vector<LE>>(v: &[V; 4], ptr: *mut u16) {
    // SAFETY: forwarded from the caller.
    unsafe {
        v[0].store(ptr);
        v[1].store(ptr.add(V::LANES));
        v[2].store(ptr.add(2 * V::LANES));
        v[3].store(ptr.add(3 * V::LANES));
    }
}

/// The probe for 4 vectors.
#[inline(always)]
unsafe fn probe4<const LE: bool, V: Utf16Vector<LE>>(v: &[V; 4]) -> V::Probe {
    // SAFETY: forwarded from the caller.
    unsafe {
        let (a, b) =
            (V::combine(v[0].probe(), v[1].probe()), V::combine(v[2].probe(), v[3].probe()));
        V::combine(a, b)
    }
}

/// `true` if any code unit of the block at `ptr` is a surrogate.
#[inline(always)]
unsafe fn any_in_block<const LE: bool, V: Utf16Vector<LE>>(ptr: *const u16) -> bool {
    // SAFETY: forwarded from the caller.
    unsafe { V::any_surrogate(probe4(&load4::<LE, V>(ptr))) }
}

/// `true` if any code unit of the two blocks at `ptr` is a surrogate.
#[inline(always)]
unsafe fn any_in_2_blocks<const LE: bool, V: Utf16Vector<LE>>(ptr: *const u16) -> bool {
    // SAFETY: forwarded from the caller.
    unsafe {
        let a = probe4(&load4::<LE, V>(ptr));
        let b = probe4(&load4::<LE, V>(ptr.add(4 * V::LANES)));
        V::any_surrogate(V::combine(a, b))
    }
}

/// `true` if there is a high surrogate just before index `at`.
#[inline(always)]
unsafe fn high_before<const LE: bool>(ptr: *const u16, at: usize) -> bool {
    // SAFETY: the caller guarantees that `ptr` is valid for reading `at` code units.
    at > 0 && is_high(unsafe { read::<LE>(ptr.add(at - 1)) })
}

/// The lanes of the block `v` that follow a high surrogate, and those that are a low one. `prev`
/// has the high surrogates of the vector before `v`, and is updated to those of its last vector.
#[inline(always)]
unsafe fn classify_block<const LE: bool, V: Utf16Vector<LE>>(
    v: &[V; 4],
    prev: &mut V::Mask,
) -> ([V::Mask; 4], [V::Mask; 4]) {
    // SAFETY: forwarded from the caller.
    unsafe {
        let (h0, l0) = v[0].classify();
        let (h1, l1) = v[1].classify();
        let (h2, l2) = v[2].classify();
        let (h3, l3) = v[3].classify();
        let after_high = [h0.prev1(*prev), h1.prev1(h0), h2.prev1(h1), h3.prev1(h2)];
        *prev = h3;
        (after_high, [l0, l1, l2, l3])
    }
}

/// The lanes of the block `v`, all in one mask, that do not match the code unit before them. See
/// [`classify_block`] for `prev`.
#[inline(always)]
unsafe fn mismatches<const LE: bool, V: Utf16Vector<LE>>(
    v: &[V; 4],
    prev: &mut V::Mask,
) -> V::Mask {
    // SAFETY: forwarded from the caller.
    unsafe {
        let (h, l) = classify_block::<LE, V>(v, prev);
        h[0].xor(l[0]).or(h[1].xor(l[1])).or(h[2].xor(l[2]).or(h[3].xor(l[3])))
    }
}

/// `true` if `LANES <= len < 4 * LANES` code units are well-formed.
#[inline(always)]
unsafe fn is_well_formed_short<const LE: bool, V: Utf16Vector<LE>>(
    ptr: *const u16,
    len: usize,
) -> bool {
    let lanes = V::LANES;
    // SAFETY: forwarded from the caller; every vector is within `len`.
    unsafe {
        let none = V::Mask::splat(false);
        // The vectors at the end overlap the ones at the start, which check the pair that ends
        // in the first lane of the former. That lane is ignored, because the code unit
        // before it is in none of the vectors at the end.
        let lane0 = none.prev1(V::Mask::splat(true));
        let mismatch = if len == lanes {
            let v = V::load(ptr);
            if !V::any_surrogate(v.probe()) {
                return true;
            }
            let (high, low) = v.classify();
            high.prev1(none).xor(low)
        } else if len < 2 * lanes {
            let (first, last) = (V::load(ptr), V::load(ptr.add(len - lanes)));
            if !V::any_surrogate(V::combine(first.probe(), last.probe())) {
                return true;
            }
            let ((h0, l0), (h1, l1)) = (first.classify(), last.classify());
            h0.prev1(none).xor(l0).or(h1.prev1(none).xor(l1).and_not(lane0))
        } else {
            let first = [V::load(ptr), V::load(ptr.add(lanes))];
            let last = [V::load(ptr.add(len - 2 * lanes)), V::load(ptr.add(len - lanes))];
            if !V::any_surrogate(probe4(&[first[0], first[1], last[0], last[1]])) {
                return true;
            }
            let ((h0, l0), (h1, l1)) = (first[0].classify(), first[1].classify());
            let ((h2, l2), (h3, l3)) = (last[0].classify(), last[1].classify());
            let first = h0.prev1(none).xor(l0).or(h1.prev1(h0).xor(l1));
            first.or(h2.prev1(none).xor(l2).and_not(lane0)).or(h3.prev1(h2).xor(l3))
        };
        !mismatch.any() & !is_high(read::<LE>(ptr.add(len - 1)))
    }
}

/// Returns [`NONE`] if the `len` code units at `ptr` are well-formed and that is cheap to find out.
/// Otherwise returns an index for [`Utf16Vector::find_lone_from`] to start at.
///
/// # Safety
/// `ptr` must be valid for reading `len` code units, `len` must be at least `V::LANES`, and the
/// CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn skip_clean<const LE: bool, V: Utf16Vector<LE>>(
    ptr: *const u16,
    len: usize,
) -> usize {
    let block = 4 * V::LANES;
    // SAFETY: forwarded from the caller; every block is within `len`.
    unsafe {
        if len < block {
            return if is_well_formed_short::<LE, V>(ptr, len) { NONE } else { 0 };
        }
        // Counting the end of each step, not its start, makes the loop shorter.
        let mut end = 2 * block;
        while end <= len && !any_in_2_blocks::<LE, V>(ptr.add(end - 2 * block)) {
            end += 2 * block;
        }
        let mut at = end - 2 * block;
        if at + block <= len && !any_in_block::<LE, V>(ptr.add(at)) {
            at += block;
        }
        if at == len || (at + block > len && !any_in_block::<LE, V>(ptr.add(len - block))) {
            return NONE;
        }
        at
    }
}

/// The first lone surrogate, given that it is in the block at `at`, or just before that.
#[cold]
#[inline(never)]
unsafe fn find_lone_near<const LE: bool>(ptr: *const u16, len: usize, at: usize) -> usize {
    // SAFETY: forwarded from the caller.
    unsafe {
        let at = at - usize::from(high_before::<LE>(ptr, at));
        scalar::find_lone::<LE>(ptr.add(at), len - at).map_or(NONE, |lone| at + lone)
    }
}

/// Index of the first lone surrogate in the `len` code units at `ptr`, or [`NONE`] if they are
/// well-formed UTF-16. There must not be any surrogates before `at`.
///
/// # Safety
/// `ptr` must be valid for reading `len` code units, and the CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn find_lone_from_inline<const LE: bool, V: Utf16Vector<LE>>(
    ptr: *const u16,
    len: usize,
    mut at: usize,
) -> usize {
    let block = 4 * V::LANES;
    // SAFETY: forwarded from the caller; every block is within `len`.
    unsafe {
        if len < block {
            return find_lone_near::<LE>(ptr, len, 0);
        }
        if at == 0 {
            // `all_paired` needs a code unit before the ones it checks.
            let v = load4::<LE, V>(ptr);
            if mismatches::<LE, V>(&v, &mut V::Mask::splat(false)).any() {
                return find_lone_near::<LE>(ptr, len, 0);
            }
            at = block;
        }
        let mut blocks = MIN_RUN;
        while at + block <= len {
            let run = blocks.min((len - at) / block);
            if !V::all_paired::<false>(ptr.add(at), null_mut(), run) {
                while V::all_paired::<false>(ptr.add(at), null_mut(), 1) {
                    at += block;
                }
                return find_lone_near::<LE>(ptr, len, at);
            }
            at += run * block;
            blocks = (blocks * 2).min(MAX_RUN);
            if at + block <= len && !any_in_block::<LE, V>(ptr.add(at)) {
                // A high surrogate is lone if what follows it has no surrogates.
                if high_before::<LE>(ptr, at) {
                    return at - 1;
                }
                at += block;
                while at + 2 * block <= len && !any_in_2_blocks::<LE, V>(ptr.add(at)) {
                    at += 2 * block;
                    // That is so much text without surrogates that the next ones may well be on
                    // their own again.
                    blocks = MIN_RUN;
                }
            }
        }

        if at < len {
            let last = len - block;
            let v = load4::<LE, V>(ptr.add(last));
            let mut prev = V::Mask::splat(high_before::<LE>(ptr, last));
            if mismatches::<LE, V>(&v, &mut prev).any() {
                return find_lone_near::<LE>(ptr, len, last);
            }
        }
        if high_before::<LE>(ptr, len) { len - 1 } else { NONE }
    }
}

/// The arguments of [`fix`].
#[derive(Clone, Copy)]
struct Buffers {
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
}

/// Write the vector at index `at`, given only what is around it: for short inputs, and for what
/// is left after the last whole block, where vectors overlap.
///
/// It does not matter if some of it has been written before, even in place: replacing a lone
/// surrogate does not change which of its neighbours are lone.
#[inline(always)]
unsafe fn fix_vector<const LE: bool, V: Utf16Vector<LE>, const IN_PLACE: bool>(
    buf: Buffers,
    at: usize,
) {
    let end = at + V::LANES;
    // SAFETY: forwarded from the caller; the vector is within `buf.len`.
    unsafe {
        let v = V::load(buf.src.add(at));
        let (high, low) = v.classify();
        let low_after = end < buf.len && is_low(read::<LE>(buf.src.add(end)));
        let after_high = high.prev1(V::Mask::splat(high_before::<LE>(buf.src, at)));
        let before_low = low.next1(V::Mask::splat(low_after));
        let lone = low.and_not(after_high).or(high.and_not(before_low));
        if IN_PLACE {
            v.replace_in_place(lone, buf.dst.add(at));
        } else {
            v.replace(lone).store(buf.dst.add(at));
        }
    }
}

/// Replace the lone surrogates of the pairs that end in the block at index `at`, given a bit
/// for each one that does not match.
#[inline(always)]
unsafe fn patch<const LE: bool>(buf: Buffers, at: usize, mut mismatch: u64) {
    while mismatch != 0 {
        let end = at + mismatch.trailing_zeros() as usize;
        // SAFETY: forwarded from the caller; the pair is within the block at `at`.
        unsafe {
            let lone = end - usize::from(high_before::<LE>(buf.src, end));
            if lone >= buf.start {
                write::<LE>(buf.dst.add(lone), REPLACEMENT);
            }
        }
        mismatch &= mismatch - 1;
    }
}

/// The lone surrogates of the block `v` at index `at`, except a high surrogate in the last lane,
/// which depends on the next block. Replaces the one in the last lane of the block before it.
///
/// `after_high[k]` has the lanes of `v[k]` that follow a high surrogate, and `low[k]` the low
/// surrogates.
#[inline(always)]
unsafe fn lone_masks<const LE: bool, M: Utf16Mask>(
    buf: Buffers,
    at: usize,
    after_high: [M; 4],
    low: [M; 4],
) -> [M; 4] {
    // SAFETY: forwarded from the caller.
    unsafe {
        // Lanes that follow a lone high surrogate.
        let unpaired = [
            after_high[0].and_not(low[0]),
            after_high[1].and_not(low[1]),
            after_high[2].and_not(low[2]),
            after_high[3].and_not(low[3]),
        ];
        if at > buf.start && unpaired[0].lane0_set() {
            write::<LE>(buf.dst.add(at - 1), REPLACEMENT);
        }
        let none = M::splat(false);
        [
            low[0].and_not(after_high[0]).or(unpaired[0].next1(unpaired[1])),
            low[1].and_not(after_high[1]).or(unpaired[1].next1(unpaired[2])),
            low[2].and_not(after_high[2]).or(unpaired[2].next1(unpaired[3])),
            low[3].and_not(after_high[3]).or(unpaired[3].next1(none)),
        ]
    }
}

/// Write the block `v` at index `at`, which has surrogates, or just the lone ones if not `ALL`.
/// Returns how many of those there are; if that is more than 8, [`fix_broken_block`] would be
/// faster.
#[inline(always)]
unsafe fn fix_paired_block<const LE: bool, V: Utf16Vector<LE>, const ALL: bool>(
    buf: Buffers,
    v: [V; 4],
    at: usize,
    prev: &mut V::Mask,
) -> u32 {
    // SAFETY: forwarded from the caller; the block is within `buf.len`.
    unsafe {
        if ALL {
            store4(&v, buf.dst.add(at));
        }
        let (after_high, low) = classify_block::<LE, V>(&v, prev);
        let m = [
            after_high[0].xor(low[0]),
            after_high[1].xor(low[1]),
            after_high[2].xor(low[2]),
            after_high[3].xor(low[3]),
        ];
        if !m[0].or(m[1]).or(m[2].or(m[3])).any() {
            return 0;
        }
        if let Some(mismatch) = V::Mask::bitmask4(m) {
            patch::<LE>(buf, at, mismatch);
            return mismatch.count_ones();
        }
        let lone = lone_masks::<LE, _>(buf, at, after_high, low);
        let dst = buf.dst.add(at);
        v[0].replace_in_place(lone[0], dst);
        v[1].replace_in_place(lone[1], dst.add(V::LANES));
        v[2].replace_in_place(lone[2], dst.add(2 * V::LANES));
        v[3].replace_in_place(lone[3], dst.add(3 * V::LANES));
        // Without a bitmask there is no cheap way to count them, or to replace just a few.
        u32::MAX
    }
}

/// Write the block `v` at index `at` without branches, however many lone surrogates it has.
/// With `LOOK`, returns `true` if it has any.
#[inline(always)]
unsafe fn fix_broken_block<const LE: bool, V: Utf16Vector<LE>, const LOOK: bool>(
    buf: Buffers,
    v: [V; 4],
    at: usize,
    prev: &mut V::Mask,
) -> bool {
    // SAFETY: forwarded from the caller; the block is within `buf.len`.
    unsafe {
        let (after_high, low) = classify_block::<LE, V>(&v, prev);
        let lone = lone_masks::<LE, _>(buf, at, after_high, low);
        let dst = buf.dst.add(at);
        v[0].replace(lone[0]).store(dst);
        v[1].replace(lone[1]).store(dst.add(V::LANES));
        v[2].replace(lone[2]).store(dst.add(2 * V::LANES));
        v[3].replace(lone[3]).store(dst.add(3 * V::LANES));
        !LOOK || lone[0].or(lone[1]).or(lone[2].or(lone[3])).any()
    }
}

/// Write `src[start..len]` to `dst[start..len]`, with lone surrogates replaced by U+FFFD.
///
/// With `IN_PLACE`, `dst` must equal `src`, and blocks without lone surrogates are not written.
///
/// # Safety
/// - `src` must be valid for reading `len` code units.
/// - `dst` must be valid for writing `len` code units, and either be `src` (with `IN_PLACE`) or
///   not overlap it.
/// - `start <= len - V::LANES`.
/// - The CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn fix<const LE: bool, V: Utf16Vector<LE>, const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    let lanes = V::LANES;
    let block = 4 * lanes;
    let buf = Buffers { src, dst, len, start };
    // SAFETY: forwarded from the caller; every block and vector is within `start..len`.
    unsafe {
        if len - start < block {
            let last = len - lanes;
            if len - start >= 2 * lanes {
                let at = [start, start + lanes, last - lanes, last];
                return fix_4_vectors::<LE, V, IN_PLACE>(buf, at);
            }
            let (a, b) = (V::load(src.add(start)), V::load(src.add(last)));
            if V::any_surrogate(V::combine(a.probe(), b.probe())) {
                fix_vector::<LE, V, IN_PLACE>(buf, start);
                fix_vector::<LE, V, IN_PLACE>(buf, last);
            } else if !IN_PLACE {
                a.store(dst.add(start));
                b.store(dst.add(last));
            }
            return;
        }

        let mut at = start;
        let mut blocks = MIN_RUN;
        while at + block <= len {
            let clean = at;
            // No surrogates. See `skip_clean` for the way this counts.
            if IN_PLACE {
                let mut end = at + 2 * block;
                while end <= len && !any_in_2_blocks::<LE, V>(src.add(end - 2 * block)) {
                    end += 2 * block;
                }
                at = end - 2 * block;
            }
            let mut end = at + block;
            while end <= len {
                let v = load4::<LE, V>(src.add(end - block));
                if V::any_surrogate(probe4(&v)) {
                    break;
                }
                if !IN_PLACE {
                    store4(&v, dst.add(end - block));
                }
                end += block;
            }
            at = end - block;
            if end > len {
                break;
            }

            // See `find_lone_from_inline`.
            if at > clean + block {
                blocks = MIN_RUN;
            }
            at = fix_surrogates::<LE, V, IN_PLACE>(buf, at, &mut blocks);
            // The last of those may be a high surrogate, which nothing has been done about yet.
            if high_before::<LE>(src, at) && (at == len || !is_low(read::<LE>(src.add(at)))) {
                write::<LE>(dst.add(at - 1), REPLACEMENT);
            }
        }
        if at < len {
            let last = len - block;
            let at = [last, last + lanes, last + 2 * lanes, last + 3 * lanes];
            fix_4_vectors::<LE, V, IN_PLACE>(buf, at);
        }
    }
}

/// Write the 4 vectors at the indices `at`, which must be in increasing order. See [`fix_vector`].
#[inline(always)]
unsafe fn fix_4_vectors<const LE: bool, V: Utf16Vector<LE>, const IN_PLACE: bool>(
    buf: Buffers,
    at: [usize; 4],
) {
    // SAFETY: forwarded from the caller.
    unsafe {
        let v = [
            V::load(buf.src.add(at[0])),
            V::load(buf.src.add(at[1])),
            V::load(buf.src.add(at[2])),
            V::load(buf.src.add(at[3])),
        ];
        if V::any_surrogate(probe4(&v)) {
            fix_vector::<LE, V, IN_PLACE>(buf, at[0]);
            fix_vector::<LE, V, IN_PLACE>(buf, at[1]);
            fix_vector::<LE, V, IN_PLACE>(buf, at[2]);
            fix_vector::<LE, V, IN_PLACE>(buf, at[3]);
        } else if !IN_PLACE {
            v[0].store(buf.dst.add(at[0]));
            v[1].store(buf.dst.add(at[1]));
            v[2].store(buf.dst.add(at[2]));
            v[3].store(buf.dst.add(at[3]));
        }
    }
}

/// Write blocks from index `at`, where there are surrogates: `blocks` of them, or more if they have
/// a lot of lone surrogates. Returns the index after those, and updates `blocks` for the next call.
#[inline(always)]
unsafe fn fix_surrogates<const LE: bool, V: Utf16Vector<LE>, const IN_PLACE: bool>(
    buf: Buffers,
    mut at: usize,
    blocks: &mut usize,
) -> usize {
    let block = 4 * V::LANES;
    let Buffers { src, dst, len, .. } = buf;
    // SAFETY: forwarded from the caller; every block is within `len`.
    unsafe {
        // Nothing but pairs, most likely. (There must be a code unit before them.)
        if at > 0 {
            let run = (*blocks).min((len - at) / block);
            let end = at + run * block;
            let paired = if IN_PLACE {
                V::all_paired::<false>(src.add(at), null_mut(), run)
            } else {
                V::all_paired::<true>(src.add(at), dst.add(at), run)
            };
            if paired {
                *blocks = (*blocks * 2).min(MAX_RUN);
                return end;
            }
            // Everything has been copied, so only the lone surrogates are left to write.
            let mut prev = V::Mask::splat(high_before::<LE>(src, at));
            let mut bad_blocks = 0;
            while at < end {
                let v = load4::<LE, V>(src.add(at));
                let lone = fix_paired_block::<LE, V, false>(buf, v, at, &mut prev);
                bad_blocks += usize::from(lone > 0);
                at += block;
            }
            if 8 * bad_blocks <= run {
                return end;
            }
            *blocks = MIN_RUN;
        }

        // Lone surrogates, until there are none for a while.
        let mut prev = V::Mask::splat(high_before::<LE>(src, at));
        let mut left = CAREFUL_RUN;
        // Consecutive blocks with many of them.
        let mut broken = 0;
        while left > 0 && at + block <= len {
            if broken < 2 {
                let v = load4::<LE, V>(src.add(at));
                let lone = if IN_PLACE {
                    fix_paired_block::<LE, V, false>(buf, v, at, &mut prev)
                } else {
                    fix_paired_block::<LE, V, true>(buf, v, at, &mut prev)
                };
                at += block;
                left = if lone > 0 { CAREFUL_RUN } else { left - 1 };
                broken = if lone > 8 { broken + 1 } else { 0 };
            } else {
                // Only look for lone surrogates in the last block of a run.
                let run = BROKEN_RUN.min((len - at) / block);
                for _ in 1..run {
                    let v = load4::<LE, V>(src.add(at));
                    fix_broken_block::<LE, V, false>(buf, v, at, &mut prev);
                    at += block;
                }
                let v = load4::<LE, V>(src.add(at));
                if !fix_broken_block::<LE, V, true>(buf, v, at, &mut prev) {
                    broken = 0;
                }
                at += block;
            }
        }
    }
    at
}
