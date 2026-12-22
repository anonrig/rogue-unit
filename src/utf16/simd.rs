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
//! Input is processed in blocks of 4 vectors:
//!
//! - Text without surrogates is only tested for that.
//! - Where there are some, [`Utf16Vector::all_paired`] tests runs of blocks for pairs that do not
//!   match. The scalar code then finds the first lone surrogate.
//! - To replace them, [`fix_block`] tests one block at a time, and writes U+FFFD where needed.
//! - Where there are many, [`fix_dense_blocks`] replaces them without looking for them first.
//!
//! Which of these comes next is a guess from what the text has been like so far. To decide that
//! for each block would take more time than it saves, because a CPU often cannot predict the
//! branch that depends on it.
//!
//! Inputs shorter than a block, and what is left after the last whole block, are covered with
//! vectors that overlap.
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

/// Longest run of blocks to test for pairs with one [`Utf16Vector::all_paired`].
const MAX_RUN: usize = 16;

// How to guess what comes next, in numbers of blocks.

/// How long to check for pairs at first, if that is all there is to do. See [`next_patience`].
const LEAST_PATIENCE: usize = 4;
const PATIENCE_GROWTH: usize = 4;
const MAX_PATIENCE: usize = 1024;

/// [`Utf16Vector::all_paired`] is the fastest way to check for pairs, but all of its blocks have
/// to be done again if there is a lone surrogate. So [`fix`] does not use it until it has been this
/// many times [`Utf16Vector::PATIENCE`] since the last one.
const CALM: usize = 16;

/// If there are this many lone surrogates in a block, [`fix`] replaces those in the next blocks
/// without looking where they are.
const DENSE: usize = 2;

/// How long to do that before looking if there still are any.
const DENSE_RUN: usize = 16;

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
    /// `true` if any lane of `a[k]` differs from the one of `b[k]`.
    #[inline(always)]
    unsafe fn differ4(a: [Self; 4], b: [Self; 4]) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe {
            let (x, y) = (a[0].xor(b[0]).or(a[1].xor(b[1])), a[2].xor(b[2]).or(a[3].xor(b[3])));
            x.or(y).any()
        }
    }
    /// Pack 4 masks into a bitmask with a bit for each lane, if they fit and the backend can do so
    /// cheaply. See [`take_lane`](Self::take_lane) for their order.
    #[inline(always)]
    unsafe fn bitmask4(_m: [Self; 4]) -> Option<u64> {
        None
    }
    /// Remove a bit from a [`bitmask4`](Self::bitmask4), which must not be 0. Returns which lane it
    /// is for: `k * LANES + j` for lane `j` of `m[k]`.
    #[inline(always)]
    fn take_lane(bitmask: &mut u64) -> usize {
        let bit = bitmask.trailing_zeros();
        *bitmask &= *bitmask - 1;
        bit as usize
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
    /// Whether [`fix`] should load code units again, from one further back or on, instead of
    /// shifting a mask by a lane. That is better if such a shift takes more than one instruction.
    const RELOADS: bool = false;
    /// Whether [`fix`] should load all blocks in the same place, no matter what it does with them.
    ///
    /// Some CPUs (Apple's) learn what to load ahead by the address of the instruction that loads,
    /// and start over when another loop does. Otherwise, a loop for each kind of text is better,
    /// because it has less to do for each block.
    const ONE_LOOP: bool = false;
    /// About how many blocks can be checked for pairs, instead of only for surrogates, until that
    /// has cost as much time as a branch that the CPU did not predict.
    const PATIENCE: usize = 4;

    unsafe fn load(ptr: *const u16) -> Self;
    unsafe fn store(self, ptr: *mut u16);
    /// [`load4`], for a block that is going to be stored somewhere else.
    #[inline(always)]
    unsafe fn load4_to_copy(ptr: *const u16) -> [Self; 4] {
        // SAFETY: forwarded from the caller.
        unsafe { load4::<LE, Self>(ptr) }
    }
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
    /// Write U+FFFD to every lane set in `mask` at `ptr`, which already contains `self`. Returns
    /// `true` if there are any.
    #[inline(always)]
    unsafe fn replace_in_place(self, mask: Self::Mask, ptr: *mut u16) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe {
            let any = mask.any();
            if any {
                self.replace(mask).store(ptr);
            }
            any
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
pub(crate) unsafe fn load4<const LE: bool, V: Utf16Vector<LE>>(ptr: *const u16) -> [V; 4] {
    let l = V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe { [V::load(ptr), V::load(ptr.add(l)), V::load(ptr.add(2 * l)), V::load(ptr.add(3 * l))] }
}

/// Load the block at `ptr`, which is going to be stored somewhere else unless `IN_PLACE`.
#[inline(always)]
unsafe fn load_block<const LE: bool, V: Utf16Vector<LE>, const IN_PLACE: bool>(
    ptr: *const u16,
) -> [V; 4] {
    // SAFETY: forwarded from the caller.
    unsafe { if IN_PLACE { load4::<LE, V>(ptr) } else { V::load4_to_copy(ptr) } }
}

/// Store the block `v` at `ptr`.
#[inline(always)]
pub(crate) unsafe fn store4<const LE: bool, V: Utf16Vector<LE>>(v: &[V; 4], ptr: *mut u16) {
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

/// [`classify_block`] for the block `v` at `ptr`, by loading it again from one code unit further
/// back, so there must be one before `ptr`.
#[inline(always)]
unsafe fn classify_block_at<const LE: bool, V: Utf16Vector<LE>>(
    v: &[V; 4],
    ptr: *const u16,
) -> ([V::Mask; 4], [V::Mask; 4]) {
    // SAFETY: forwarded from the caller.
    unsafe {
        let before = load4::<LE, V>(ptr.sub(1));
        let after_high = [
            before[0].classify().0,
            before[1].classify().0,
            before[2].classify().0,
            before[3].classify().0,
        ];
        (after_high, [v[0].classify().1, v[1].classify().1, v[2].classify().1, v[3].classify().1])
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

/// For how many blocks to check for pairs where there are some, before looking for text without
/// surrogates again: `least`, or several times as many as the last time (`patience`) if there were
/// so few `clean` code units without surrogates since then that it was not worth looking for them.
#[inline(always)]
fn next_patience<const LE: bool, V: Utf16Vector<LE>>(
    least: usize,
    patience: usize,
    clean: usize,
) -> usize {
    if clean < V::PATIENCE * 4 * V::LANES {
        (patience * PATIENCE_GROWTH).clamp(least, MAX_PATIENCE)
    } else {
        least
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
        // The end of the last whole block.
        let end = len / block * block;
        let mut patience = LEAST_PATIENCE;
        while at < end {
            let until = end.min(at + patience * block);
            while at < until {
                let run = MAX_RUN.min((until - at) / block);
                if !V::all_paired::<false>(ptr.add(at), null_mut(), run) {
                    while V::all_paired::<false>(ptr.add(at), null_mut(), 1) {
                        at += block;
                    }
                    return find_lone_near::<LE>(ptr, len, at);
                }
                at += run * block;
            }
            if at < end && !any_in_block::<LE, V>(ptr.add(at)) {
                // A high surrogate is lone if what follows it has no surrogates.
                if high_before::<LE>(ptr, at) {
                    return at - 1;
                }
                at += block;
                while at + 2 * block <= end && !any_in_2_blocks::<LE, V>(ptr.add(at)) {
                    at += 2 * block;
                }
            }
            patience = next_patience::<LE, V>(LEAST_PATIENCE, patience, at - until);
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

/// Replace the lone surrogates of the pairs that end in the block at index `at`, given a bit for
/// each one that does not match. Returns how many there are.
#[inline(always)]
unsafe fn patch<const LE: bool, M: Utf16Mask>(buf: Buffers, at: usize, mut mismatch: u64) -> usize {
    let mut count = 0;
    while mismatch != 0 {
        let end = at + M::take_lane(&mut mismatch);
        // SAFETY: forwarded from the caller; the pair ends in the block at `at`.
        unsafe {
            let lone = end - usize::from(!is_low(read::<LE>(buf.src.add(end))));
            write::<LE>(buf.dst.add(lone), REPLACEMENT);
        }
        count += 1;
    }
    count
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

/// Replace the lone surrogates of the pairs that end in the block `v` at index `at`, which has been
/// stored already. Returns how many there are, or in how many vectors if the backend has no
/// [`Utf16Mask::bitmask4`].
///
/// That includes a high surrogate at the end of the block before this one, but not one at the end
/// of this block: see [`fix_before`]. See [`classify_block`] for `prev`.
#[inline(always)]
unsafe fn fix_block<const LE: bool, V: Utf16Vector<LE>>(
    buf: Buffers,
    at: usize,
    v: &[V; 4],
    prev: &mut V::Mask,
) -> usize {
    // SAFETY: forwarded from the caller; the block is within `buf.len`.
    unsafe {
        let (after_high, low) = if V::RELOADS && at > 0 {
            classify_block_at::<LE, V>(v, buf.src.add(at))
        } else {
            classify_block::<LE, V>(v, prev)
        };
        if !V::Mask::differ4(after_high, low) {
            return 0;
        }
        let mismatch = V::Mask::bitmask4([
            after_high[0].xor(low[0]),
            after_high[1].xor(low[1]),
            after_high[2].xor(low[2]),
            after_high[3].xor(low[3]),
        ]);
        if let Some(mismatch) = mismatch {
            return patch::<LE, V::Mask>(buf, at, mismatch);
        }
        let lone = lone_masks::<LE, _>(buf, at, after_high, low);
        let dst = buf.dst.add(at);
        usize::from(v[0].replace_in_place(lone[0], dst))
            + usize::from(v[1].replace_in_place(lone[1], dst.add(V::LANES)))
            + usize::from(v[2].replace_in_place(lone[2], dst.add(2 * V::LANES)))
            + usize::from(v[3].replace_in_place(lone[3], dst.add(3 * V::LANES)))
    }
}

/// Replace the code unit before index `at` if it is a high surrogate and there is no low one at
/// `at`. That completes what [`fix_block`] did for the block before `at`, unless the one at `at`
/// is next.
#[inline(always)]
unsafe fn fix_before<const LE: bool>(buf: Buffers, at: usize) {
    // SAFETY: forwarded from the caller; both code units are within `buf.start..buf.len`.
    unsafe {
        if at > buf.start
            && high_before::<LE>(buf.src, at)
            && (at == buf.len || !is_low(read::<LE>(buf.src.add(at))))
        {
            write::<LE>(buf.dst.add(at - 1), REPLACEMENT);
        }
    }
}

/// The lone surrogates of a vector, given its high and low ones, the high ones of the vector
/// before it and the low ones of the vector after it.
#[inline(always)]
unsafe fn lone_mask<M: Utf16Mask>(high_before: M, high: M, low: M, low_after: M) -> M {
    // SAFETY: forwarded from the caller.
    unsafe {
        let lone_low = low.and_not(high.prev1(high_before));
        let lone_high = high.and_not(low.next1(low_after));
        // No lane is in both. Some CPUs (AArch64 with SHA3) have an instruction for `a ^ (b & !c)`.
        lone_low.xor(lone_high)
    }
}

/// The lone surrogates of the vector `v` at `ptr`, by loading it again from one code unit further
/// back and on.
///
/// It does not matter if the code unit before it has been replaced: then it was not part of a pair.
#[inline(always)]
unsafe fn lone_at<const LE: bool, V: Utf16Vector<LE>>(v: V, ptr: *const u16) -> V::Mask {
    // SAFETY: forwarded from the caller.
    unsafe {
        let (high, low) = v.classify();
        let (after_high, _) = V::load(ptr.sub(1)).classify();
        let (_, before_low) = V::load(ptr.add(1)).classify();
        low.and_not(after_high).or(high.and_not(before_low))
    }
}

/// Store the block `v` at `ptr`, with the lanes set in `lone` replaced by U+FFFD.
#[inline(always)]
unsafe fn replace4<const LE: bool, V: Utf16Vector<LE>>(
    v: &[V; 4],
    lone: [V::Mask; 4],
    ptr: *mut u16,
) {
    // SAFETY: forwarded from the caller.
    unsafe {
        v[0].replace(lone[0]).store(ptr);
        v[1].replace(lone[1]).store(ptr.add(V::LANES));
        v[2].replace(lone[2]).store(ptr.add(2 * V::LANES));
        v[3].replace(lone[3]).store(ptr.add(3 * V::LANES));
    }
}

/// Write the `blocks > 0` blocks from index `at > 0`, without any branch that depends on them.
/// There must be a vector after them. Returns `true` if there are any lone surrogates in the last
/// vector of each block, a sample of a quarter of the text. See [`classify_block`] for `prev`.
#[inline(always)]
unsafe fn fix_dense_blocks<const LE: bool, V: Utf16Vector<LE>, const IN_PLACE: bool>(
    buf: Buffers,
    at: usize,
    blocks: usize,
    prev: &mut V::Mask,
) -> bool {
    let l = V::LANES;
    // SAFETY: forwarded from the caller; every vector is within `buf.len`.
    unsafe {
        let mut any = V::Mask::splat(false);
        fix_before::<LE>(buf, at);
        if V::RELOADS {
            for b in 0..blocks {
                let at = at + b * 4 * l;
                let v = load4::<LE, V>(buf.src.add(at));
                let lone = [
                    lone_at::<LE, V>(v[0], buf.src.add(at)),
                    lone_at::<LE, V>(v[1], buf.src.add(at + l)),
                    lone_at::<LE, V>(v[2], buf.src.add(at + 2 * l)),
                    lone_at::<LE, V>(v[3], buf.src.add(at + 3 * l)),
                ];
                replace4(&v, lone, buf.dst.add(at));
                any = any.or(lone[3]);
            }
            return any.any();
        }
        // Which lanes are lone depends on the next vector, so this is one vector ahead.
        let mut v0 = V::load(buf.src.add(at));
        let (mut high0, mut low0) = v0.classify();
        for b in 0..blocks {
            let at = at + b * 4 * l;
            let [v1, v2, v3, v4] = load_block::<LE, V, IN_PLACE>(buf.src.add(at + l));
            let ((high1, low1), (high2, low2)) = (v1.classify(), v2.classify());
            let ((high3, low3), (high4, low4)) = (v3.classify(), v4.classify());
            let lone = [
                lone_mask(*prev, high0, low0, low1),
                lone_mask(high0, high1, low1, low2),
                lone_mask(high1, high2, low2, low3),
                lone_mask(high2, high3, low3, low4),
            ];
            replace4(&[v0, v1, v2, v3], lone, buf.dst.add(at));
            any = any.or(lone[3]);
            *prev = high3;
            (v0, high0, low0) = (v4, high4, low4);
        }
        any.any()
    }
}

/// Write blocks from index `at > 0` as long as there are many lone surrogates in them. Returns the
/// index after those. See [`classify_block`] for `prev`.
#[inline(always)]
unsafe fn fix_dense<const LE: bool, V: Utf16Vector<LE>, const IN_PLACE: bool>(
    buf: Buffers,
    mut at: usize,
    prev: &mut V::Mask,
) -> usize {
    let block = 4 * V::LANES;
    while at + block + V::LANES <= buf.len {
        let run = DENSE_RUN.min((buf.len - at - V::LANES) / block);
        // SAFETY: forwarded from the caller; the blocks and a vector after them are within
        // `buf.len`.
        let dense = unsafe { fix_dense_blocks::<LE, V, IN_PLACE>(buf, at, run, prev) };
        at += run * block;
        if !dense {
            break;
        }
    }
    at
}

/// Write blocks from index `at` as long as they have no surrogates. Returns the index after those.
#[inline(always)]
unsafe fn copy_clean<const LE: bool, V: Utf16Vector<LE>, const IN_PLACE: bool>(
    buf: Buffers,
    mut at: usize,
) -> usize {
    let block = 4 * V::LANES;
    while at <= buf.len - block {
        // SAFETY: forwarded from the caller; the block is within `buf.len`.
        unsafe {
            let v = load_block::<LE, V, IN_PLACE>(buf.src.add(at));
            if V::any_surrogate(probe4(&v)) {
                break;
            }
            if !IN_PLACE {
                store4(&v, buf.dst.add(at));
            }
        }
        at += block;
    }
    at
}

/// Write the blocks from index `at > 0` to `end`, but stop before the first run of them that has a
/// lone surrogate. Returns the index after those that are done.
#[inline(always)]
unsafe fn copy_pairs<const LE: bool, V: Utf16Vector<LE>, const IN_PLACE: bool>(
    buf: Buffers,
    mut at: usize,
    end: usize,
) -> usize {
    let block = 4 * V::LANES;
    while at < end {
        let run = MAX_RUN.min((end - at) / block);
        // SAFETY: forwarded from the caller; every block is within `buf.len`.
        let paired = unsafe {
            if IN_PLACE {
                V::all_paired::<false>(buf.src.add(at), null_mut(), run)
            } else {
                V::all_paired::<true>(buf.src.add(at), buf.dst.add(at), run)
            }
        };
        if !paired {
            break;
        }
        at += run * block;
    }
    at
}

/// Write `src[start..len]` to `dst[start..len]`, with lone surrogates replaced by U+FFFD.
///
/// With `IN_PLACE`, `dst` must equal `src`, and only lone surrogates are written, or the vectors
/// that have some.
///
/// `start` must be 0, or the index of the first lone surrogate.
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
        // The end of the last whole block.
        let end = start + (len - start) / block * block;
        // If `checking`, the blocks up to the index `until` are checked for pairs. Otherwise they
        // are searched for surrogates, up to `end`.
        let (mut checking, mut until) = (false, end);
        // The high surrogates of the vector before `at`, if `checking`.
        let mut prev = V::Mask::splat(false);
        // For how many blocks to do that after finding pairs.
        let mut patience = 0;
        // Where it ended the last time. At first, that is so far back that it does not matter.
        let mut checked = start.wrapping_sub(V::PATIENCE * block);
        // Where it is long enough ago that there was a lone surrogate. There is one at `start`
        // unless that is 0.
        let calm_after = CALM * V::PATIENCE * block;
        let mut calm = if start == 0 { 0 } else { start + calm_after };
        loop {
            while at < until {
                if !V::ONE_LOOP && !checking {
                    at = copy_clean::<LE, V, IN_PLACE>(buf, at);
                    if at == end {
                        break;
                    }
                }
                let v = load_block::<LE, V, IN_PLACE>(src.add(at));
                if !IN_PLACE {
                    store4(&v, dst.add(at));
                }
                if checking || !V::ONE_LOOP || V::any_surrogate(probe4(&v)) {
                    if !checking {
                        prev = V::Mask::splat(high_before::<LE>(src, at));
                    }
                    let lone = fix_block::<LE, V>(buf, at, &v, &mut prev);
                    at += block;
                    if lone > 0 {
                        if !checking {
                            // The next block may well have none, unless the last one had some too.
                            let more = if at - block == checked { V::PATIENCE } else { 0 };
                            (checking, until) = (true, end.min(at + more * block));
                        }
                        if lone >= DENSE {
                            at = fix_dense::<LE, V, IN_PLACE>(buf, at, &mut prev);
                        }
                        calm = at + calm_after;
                        until = until.min(calm);
                    } else if !checking {
                        let clean = (at - block).wrapping_sub(checked);
                        patience = next_patience::<LE, V>(V::PATIENCE, patience, clean);
                        (checking, until) = (true, end.min(at + patience * block));
                        // With `ONE_LOOP`, leaving it is only worth it if this is going to take
                        // longer than the first time.
                        if (patience > V::PATIENCE || !V::ONE_LOOP) && at >= calm {
                            at = copy_pairs::<LE, V, IN_PLACE>(buf, at, until);
                            if at < until {
                                prev = V::Mask::splat(high_before::<LE>(src, at));
                                calm = at + calm_after;
                                until = until.min(calm);
                            }
                        }
                    }
                } else {
                    at += block;
                }
            }
            if !checking {
                break;
            }
            fix_before::<LE>(buf, at);
            checked = at;
            (checking, until) = (false, end);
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
