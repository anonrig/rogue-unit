//! Backend-independent SIMD lone-surrogate detection and replacement.
//!
//! A code unit `s[j]` is a *lone surrogate* if it is
//!
//! - a high (leading) surrogate `0xD800..=0xDBFF` not followed by a low surrogate, or
//! - a low (trailing) surrogate `0xDC00..=0xDFFF` not preceded by a high surrogate.
//!
//! That definition only looks at `s[j - 1]`, `s[j]` and `s[j + 1]`, so it can be computed
//! for a whole vector at once from three overlapping unaligned loads, with no
//! carried state and no branches:
//!
//! ```text
//! lone = (is_high(cur) & !is_low(next)) | (is_low(cur) & !is_high(prev))
//! ```
//!
//! This is the same as walking the string and pairing surrogates left to right:
//! a high surrogate followed by a low one always pairs with it, so no code unit can
//! be part of two pairs.
//!
//! Most text has no surrogates at all, so each block of `4 * LANES` code units is
//! first checked with a single load per vector, and the three-load check only runs
//! for blocks that contain a surrogate.
//!
//! [`fix`] uses the same mask to replace lone surrogates with U+FFFD, which is
//! `String.prototype.toWellFormed`. It works in place too: replacing a lone surrogate
//! never changes whether a neighbour is lone (a lone high surrogate is never followed by
//! a low one, and a lone low surrogate is never preceded by a high one).

use super::scalar;

/// U+FFFD REPLACEMENT CHARACTER.
pub(crate) const REPLACEMENT: u16 = 0xFFFD;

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
    /// `true` if any lane is set.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn any(self) -> bool;
    /// Index of the first set lane, for a mask which has at least one.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn first_set(self) -> usize;
}

/// `LANES` consecutive UTF-16 code units.
///
/// The operations are the questions the algorithm asks, not raw arithmetic, so each
/// backend can answer them its own way: NEON de-interleaves the code units on load and
/// only looks at their high bytes, which classifies 16 units per 16-byte operation.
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
    /// Lanes which are surrogates: `unit & 0xF800 == 0xD800`.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn surrogates(self) -> Self::Mask;
    /// Lanes which are high surrogates: `unit & 0xFC00 == 0xD800`.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn highs(self) -> Self::Mask;
    /// Lanes which are low surrogates: `unit & 0xFC00 == 0xDC00`.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn lows(self) -> Self::Mask;
    /// `self` with the lanes set in `mask` replaced by U+FFFD.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn replace(self, mask: Self::Mask) -> Self;
}

/// Mask of the pairs `(first[k], second[k])` which are mismatched: exactly one of
/// "`first[k]` is a high surrogate" and "`second[k]` is a low surrogate" holds.
///
/// A string has no lone surrogates if and only if no adjacent pair is mismatched (and it
/// neither starts with a low nor ends with a high surrogate). This costs about half as
/// much as [`lone`], so it is used to rule out whole blocks first.
#[inline(always)]
unsafe fn mismatched<V: Utf16Vector>(first: V, second: V) -> V::Mask {
    // SAFETY: the caller guarantees the CPU supports the backend.
    unsafe { first.highs().xor(second.lows()) }
}

/// Mask of the lanes of `cur` which are lone surrogates, given the vectors that start
/// one code unit before (`prev`) and one code unit after (`next`) it.
#[inline(always)]
unsafe fn lone<V: Utf16Vector>(prev: V, cur: V, next: V) -> V::Mask {
    // SAFETY: the caller guarantees the CPU supports the backend.
    unsafe { cur.highs().and_not(next.lows()).or(cur.lows().and_not(prev.highs())) }
}

/// How much work a block needs, from least to most.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Level {
    /// Test for surrogates first (one load, two operations per vector).
    Clean,
    /// Surrogates are likely, but in pairs: start with the pair check.
    Paired,
    /// Lone surrogates are likely: compute the per-lane mask straight away.
    Broken,
}

/// How many blocks stay at a higher level after it was needed, before trying the cheaper
/// checks again. Text is locally uniform, so skipping checks that would fail pays off.
const STAY: u32 = 4;

/// Chooses each block's starting level from what recent blocks needed.
struct Adaptive {
    level: Level,
    left: u32,
    /// What the previous block needed.
    last: Level,
}

impl Adaptive {
    #[inline(always)]
    fn new() -> Self {
        Self { level: Level::Clean, left: 0, last: Level::Clean }
    }

    /// Record that the block started at `self.level` and needed `needed`.
    #[inline(always)]
    fn update(&mut self, needed: Level) {
        // One block with lone surrogates is usually an isolated error: only start blocks at
        // `Broken` once two in a row have needed it.
        let target = if needed == Level::Broken && self.last != Level::Broken {
            Level::Paired
        } else {
            needed
        };
        self.last = needed;
        if target > self.level {
            self.level = target;
            self.left = STAY;
        } else if self.left > 0 {
            self.left -= 1;
        } else {
            self.level = Level::Clean;
        }
    }
}

/// Load four consecutive vectors at `ptr[i..]`, at offset `delta` (`-1`, `0` or `+1`).
///
/// # Safety
/// `ptr[i + delta .. i + delta + 4 * LANES]` must be readable, and the CPU must support
/// the backend.
#[inline(always)]
unsafe fn load4<V: Utf16Vector>(ptr: *const u16) -> [V; 4] {
    let l = V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe { [V::load(ptr), V::load(ptr.add(l)), V::load(ptr.add(2 * l)), V::load(ptr.add(3 * l))] }
}

/// `true` if the block's last code unit and the one after it are a mismatched pair.
/// One scalar pair is cheaper than another de-interleaving load and five vector operations.
///
/// # Safety
/// `block[4 * LANES]` must be readable.
#[inline(always)]
unsafe fn last_pair_mismatched<V: Utf16Vector>(block: *const u16) -> bool {
    let last = 4 * V::LANES - 1;
    // SAFETY: forwarded from the caller.
    let (unit, next) = unsafe { (*block.add(last), *block.add(last + 1)) };
    (unit & 0xFC00 == 0xD800) != (next & 0xFC00 == 0xDC00)
}

/// `true` if any lane of the block is a surrogate.
#[inline(always)]
unsafe fn any_surrogate<V: Utf16Vector>(cur: &[V; 4]) -> bool {
    // SAFETY: the caller guarantees the CPU supports the backend.
    unsafe {
        cur[0]
            .surrogates()
            .or(cur[1].surrogates())
            .or(cur[2].surrogates().or(cur[3].surrogates()))
            .any()
    }
}

/// `true` if any pair that a lone surrogate in the block would break is mismatched:
/// pairs `(j - 1, j)` for every lane `j` of the block, plus the pair of its last unit with
/// the unit after it. `false` means no lane of the block is a lone surrogate.
///
/// # Safety
/// `block[-1 ..= 4 * LANES]` must be readable, and the CPU must support the backend.
#[inline(always)]
unsafe fn any_mismatched<V: Utf16Vector>(block: *const u16, prev: &[V; 4], cur: &[V; 4]) -> bool {
    // SAFETY: the caller guarantees the CPU supports the backend.
    unsafe {
        mismatched(prev[0], cur[0])
            .or(mismatched(prev[1], cur[1]))
            .or(mismatched(prev[2], cur[2]).or(mismatched(prev[3], cur[3])))
            .any()
            || last_pair_mismatched::<V>(block)
    }
}

/// Index of the first lone surrogate in `s`, or `None` if `s` is well-formed UTF-16.
///
/// # Safety
/// The CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn find_lone<V: Utf16Vector>(s: &[u16]) -> Option<usize> {
    let lanes = V::LANES;
    let len = s.len();
    let ptr = s.as_ptr();
    if len < lanes + 2 {
        return scalar::find_lone(s);
    }
    // Lane 0 has no previous code unit to load, so check it on its own. After that,
    // every vector starting at `i >= 1` can load `ptr[i - 1..]`.
    if scalar::is_lone_at(s, 0) {
        return Some(0);
    }

    // SAFETY: the caller guarantees the CPU supports the backend. Vectors are only loaded
    // at `i >= 1` with `i + lanes + 1 <= len` (for blocks, `i + 4 * lanes + 1 <= len`), so
    // every read of `ptr[i - 1 ..= i + lanes]` is in bounds.
    unsafe {
        let mut adaptive = Adaptive::new();
        let mut i = 1;
        while i + 4 * lanes < len {
            let block = ptr.add(i);
            let cur = load4::<V>(block);
            let mut needed = adaptive.level;
            if needed == Level::Clean && any_surrogate(&cur) {
                needed = Level::Paired;
            }
            if needed > Level::Clean {
                // Text with surrogates is almost always well-formed (emoji, historic
                // scripts), so the pair check settles most blocks.
                let prev = load4::<V>(block.sub(1));
                if any_mismatched(block, &prev, &cur) {
                    let next = load4::<V>(block.add(1));
                    for k in 0..4 {
                        let lone = lone(prev[k], cur[k], next[k]);
                        if lone.any() {
                            return Some(i + k * lanes + lone.first_set());
                        }
                    }
                }
            }
            adaptive.update(needed.min(Level::Paired));
            i += 4 * lanes;
        }
        // At most four more vectors; the last one may overlap the previous ones, which is
        // harmless since lanes are independent. They cover every lane but the last.
        while i < len - 1 {
            let at = i.min(len - lanes - 1);
            let lone =
                lone(V::load(ptr.add(at - 1)), V::load(ptr.add(at)), V::load(ptr.add(at + 1)));
            if lone.any() {
                // Lanes before `i` are known not to be lone, so this is the first one.
                return Some(at + lone.first_set());
            }
            i = at + lanes;
        }
        if scalar::is_lone_at(s, len - 1) { Some(len - 1) } else { None }
    }
}

/// Write `src[start..len]` to `dst[start..len]`, with lone surrogates replaced by U+FFFD.
///
/// When `IN_PLACE` is `true`, `dst` must equal `src`, and blocks without lone surrogates are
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
    // SAFETY: the caller guarantees the pointers are valid for `len` code units and that
    // the CPU supports the backend. Vectors are only loaded at `i >= 1` with
    // `i + lanes + 1 <= len` (`i + 4 * lanes + 1 <= len` for blocks), so every read of
    // `src[i - 1 ..= i + lanes]` and write of `dst[i .. i + lanes]` is in bounds.
    unsafe {
        if len < lanes + 2 {
            scalar::fix(src, dst, len, start);
            return;
        }
        let mut i = start;
        if i == 0 {
            scalar::fix_lane(src, dst, len, 0);
            i = 1;
        }

        let mut adaptive = Adaptive::new();
        while i + 4 * lanes < len {
            let block = src.add(i);
            let out = dst.add(i);
            let cur = load4::<V>(block);
            let mut needed = adaptive.level;
            if needed == Level::Clean && any_surrogate(&cur) {
                needed = Level::Paired;
            }
            // `prev` and `next` are loaded before this block is stored. In place,
            // `src[i - 1]` may already have been replaced; that is fine, see the module docs.
            let mut prev = None;
            if needed == Level::Paired {
                let p = load4::<V>(block.sub(1));
                if any_mismatched(block, &p, &cur) {
                    needed = Level::Broken;
                }
                prev = Some(p);
            }
            if needed == Level::Broken {
                let prev = prev.unwrap_or_else(|| load4::<V>(block.sub(1)));
                let next = load4::<V>(block.add(1));
                let mut any_lone = V::Mask::none();
                for k in 0..4 {
                    let lone = lone(prev[k], cur[k], next[k]);
                    cur[k].replace(lone).store(out.add(k * lanes));
                    any_lone = any_lone.or(lone);
                }
                // A block started at `Broken` may not have needed it: let the level decay.
                if !any_lone.any() {
                    needed = Level::Paired;
                }
            } else if !IN_PLACE {
                for (k, v) in cur.into_iter().enumerate() {
                    v.store(out.add(k * lanes));
                }
            }
            adaptive.update(needed);
            i += 4 * lanes;
        }
        // The rest, as in `find_lone`: the last vector may overlap already-written lanes, and
        // recomputes the same values for them (U+FFFD is not a surrogate).
        while i < len - 1 {
            let at = i.min(len - lanes - 1);
            let v = V::load(src.add(at));
            let lone = lone(V::load(src.add(at - 1)), v, V::load(src.add(at + 1)));
            v.replace(lone).store(dst.add(at));
            i = at + lanes;
        }
        if i < len {
            scalar::fix_lane(src, dst, len, len - 1);
        }
    }
}
