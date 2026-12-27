//! Backend-independent SIMD UTF-8 validation.
//!
//! Every check here is a function of a byte and the one to three bytes before it. Those
//! earlier bytes are read with *overlapping unaligned loads*, not shuffled out of registers:
//! a shuffle competes with the checks themselves for the vector ALUs (on most Intel cores,
//! for a single port), while load ports would otherwise sit idle. It also means that a check
//! needs nothing from the block before it, so the tiers below can be switched at any block.
//!
//! Input is processed in blocks of 4 vectors. The largest byte in a block picks a tier:
//!
//! 1. **ASCII** (`< 0x80`): skipped 16 vectors at a time.
//! 2. **1- and 2-byte** (`< 0xE0`: Latin, Cyrillic, Greek, Arabic, Hebrew): 6 instructions per
//!    vector.
//! 3. **1- and 3-byte** (`< 0xF0`, e.g. Chinese and Japanese): 9 instructions per vector.
//!    `0xE0` and `0xED`, whose second byte is restricted, are left to the general tier.
//! 4. **General**: the Keiser–Lemire lookup algorithm (2021), 13 to 16 instructions per vector,
//!    or the same rules without lookups for backends that have none.
//!
//! These functions only get a backend's CPU features by being inlined into its entry points,
//! so all of them are `#[inline(always)]`, and no vectors are used in closures, which cannot be.
//!
//! Tiers 2 and 3 only ever *reject* too much, never too little: what they reject is checked
//! again by the general tier, which decides.

use core::ops::RangeInclusive;

/// What the largest byte of a block says about it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlockKind {
    /// Every byte is `< 0x80`.
    Ascii,
    /// Every byte is `< 0xE0`: at most 2-byte sequences.
    TwoByte,
    /// Every byte is `< 0xF0`: at most 3-byte sequences.
    ThreeByte,
    /// There are bytes `>= 0xF0`.
    General,
}

/// A SIMD vector of `LANES` bytes.
///
/// # Safety (of every method)
/// Implementations use CPU-specific instructions, so the caller must make sure the CPU
/// supports them. Pointers must be valid for the bytes described, and need no alignment.
pub(crate) trait Utf8Vector: Copy {
    /// Number of bytes in the vector: 16, 32 or 64.
    const LANES: usize;
    /// The constants [`check`](Self::check) needs, loaded once per run of blocks.
    type Tables: Copy;

    /// Load `LANES` bytes.
    unsafe fn load(ptr: *const u8) -> Self;
    /// Load the last `len - offset` bytes (`0 < len - offset < LANES`) of the `len` bytes at
    /// `ptr`, followed by zeros.
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self;
    /// Every lane set to `byte`.
    unsafe fn splat(byte: u8) -> Self;
    unsafe fn or(self, other: Self) -> Self;
    unsafe fn xor(self, other: Self) -> Self;
    /// Unsigned maximum.
    unsafe fn max(self, other: Self) -> Self;
    /// Unsigned minimum.
    unsafe fn min(self, other: Self) -> Self;
    /// `0xFF` where equal, `0x00` elsewhere.
    unsafe fn eq(self, other: Self) -> Self;
    /// Unsigned saturating subtraction.
    unsafe fn saturating_sub(self, other: Self) -> Self;
    /// *Signed* saturating addition.
    unsafe fn saturating_add_signed(self, other: Self) -> Self;
    /// The vector that starts `N` bytes (1 to 3) before `self`, where `prev` is the vector
    /// before `self`. Only for the start of the input, where nothing can be loaded from
    /// before it.
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self;
    /// `true` if any lane is non-zero.
    unsafe fn any(self) -> bool;
    /// `true` if any lane is `>= 0x80`, i.e. has its sign bit set.
    unsafe fn any_sign(self) -> bool;
    /// Index of the first non-zero lane, if there is one.
    unsafe fn first_nonzero(self) -> usize;

    /// Classify a block by `self`, the lane-wise maximum of its vectors.
    #[inline(always)]
    unsafe fn classify(self) -> BlockKind {
        // SAFETY: forwarded from the caller.
        unsafe {
            if !self.any_sign() {
                BlockKind::Ascii
            } else if !self.saturating_sub(Self::splat(0xE0 - 0x80)).any_sign() {
                BlockKind::TwoByte
            } else if !self.saturating_sub(Self::splat(0xF0 - 0x80)).any_sign() {
                BlockKind::ThreeByte
            } else {
                BlockKind::General
            }
        }
    }

    /// The constants for [`check`](Self::check).
    unsafe fn tables() -> Self::Tables;
    /// The full rules. Non-zero lanes mark errors in `v`, given the vectors that start 1, 2
    /// and 3 bytes before it.
    ///
    /// A sequence that is cut short is reported at the first byte that does not continue
    /// it, so one at the very end of the input is not reported: see [`is_cut`].
    unsafe fn check(t: &Self::Tables, v: Self, p1: Self, p2: Self, p3: Self) -> Self;

    /// How far from `off` the text is sure to be right and all of 1- and 2-byte sequences, or
    /// if `three` of 1- and 3-byte ones. Goes in long strides, and only where many bytes are
    /// left. May stop at any whole block, for any reason; `off` itself is always a right answer.
    /// `off` must be at least a block, and [`Narrow::can_start`] there.
    #[inline(always)]
    unsafe fn long_run(_ptr: *const u8, _len: usize, off: usize, _three: bool) -> usize {
        off
    }

    /// [`find_error_from_inline`], compiled out of line with the backend's CPU features, so that
    /// ASCII and short inputs do not pay for its register spills.
    unsafe fn find_error_from(ptr: *const u8, len: usize, start: usize) -> usize;
}

/// A vector with a 16-entry byte lookup (`pshufb`, ...), for [`KeiserLemire`].
#[allow(dead_code, reason = "not every target has such a backend")]
pub(crate) trait Lookup: Utf8Vector {
    /// If there is an instruction for [`ge`](Self::ge).
    const HAS_GE: bool;

    /// `table`, repeated in each 16-byte lane of the vector.
    unsafe fn table(table: &[u8; 16]) -> Self;
    /// `table[i]` for each byte `i` of `self`, which has to come from one of the next two.
    unsafe fn lookup(self, table: Self) -> Self;
    /// The low nibble of each byte. `mask` is `0x0F` in every lane.
    #[inline(always)]
    unsafe fn low_nibble(self, mask: Self) -> Self {
        // SAFETY: forwarded from the caller.
        unsafe { self.and(mask) }
    }
    /// The high nibble of each byte. `mask` is `0x0F` in every lane.
    unsafe fn high_nibble(self, mask: Self) -> Self;
    unsafe fn and(self, other: Self) -> Self;
    /// `0xFF` where `self >= other`, `0x00` elsewhere. Only used with [`HAS_GE`](Self::HAS_GE).
    #[inline(always)]
    unsafe fn ge(self, _other: Self) -> Self {
        unreachable!()
    }
    /// Wrapping addition. Only used with [`HAS_GE`](Self::HAS_GE).
    #[inline(always)]
    unsafe fn add(self, _other: Self) -> Self {
        unreachable!()
    }
}

// Error bits. Each names a pair of (previous byte, current byte) patterns that is invalid.
// `TWO_CONTS` is not an error if one of the two bytes before those is the lead of a long
// enough sequence.
const TOO_LONG: u8 = 1 << 1; // 0_______ 10______
const OVERLONG_3: u8 = 1 << 2; // 11100000 100_____
const TOO_LARGE: u8 = 1 << 3; // 11110100 1001____ and larger
const SURROGATE: u8 = 1 << 4; // 11101101 101_____
const OVERLONG_2: u8 = 1 << 5; // 1100000_ 10______
const TOO_LARGE_1000: u8 = 1 << 6; // 11110101 1000____ and larger
const OVERLONG_4: u8 = 1 << 6; // 11110000 1000____

/// The three Keiser–Lemire tables. `TWO_CONTS` (10______ 10______) and `TOO_SHORT`
/// (11______ 0_______ | 11______ 11______) are parameters because backends differ in how
/// they can test for `TWO_CONTS` most cheaply.
struct LookupTables {
    /// Indexed by the high nibble of the previous byte.
    prev_high: [u8; 16],
    /// Indexed by the low nibble of the previous byte.
    prev_low: [u8; 16],
    /// Indexed by the high nibble of the current byte.
    this_high: [u8; 16],
}

impl LookupTables {
    const fn new(two_conts: u8, too_short: u8) -> Self {
        let carry = too_short | TOO_LONG | two_conts;
        let large = carry | TOO_LARGE | TOO_LARGE_1000;
        let cont = TOO_LONG | OVERLONG_2 | two_conts;
        Self {
            prev_high: [
                // 0_______: ASCII
                TOO_LONG,
                TOO_LONG,
                TOO_LONG,
                TOO_LONG,
                TOO_LONG,
                TOO_LONG,
                TOO_LONG,
                TOO_LONG,
                // 10______: continuation
                two_conts,
                two_conts,
                two_conts,
                two_conts,
                // 1100____ and 1101____: 2-byte lead
                too_short | OVERLONG_2,
                too_short,
                // 1110____: 3-byte lead
                too_short | OVERLONG_3 | SURROGATE,
                // 1111____: 4-byte lead, or above every lead
                too_short | TOO_LARGE | TOO_LARGE_1000 | OVERLONG_4,
            ],
            prev_low: [
                carry | OVERLONG_3 | OVERLONG_2 | OVERLONG_4, // ____0000
                carry | OVERLONG_2,                           // ____0001
                carry,
                carry,
                carry | TOO_LARGE, // ____0100
                large,
                large,
                large,
                large,
                large,
                large,
                large,
                large,
                large | SURROGATE, // ____1101
                large,
                large,
            ],
            this_high: [
                // 0_______: ASCII
                too_short,
                too_short,
                too_short,
                too_short,
                too_short,
                too_short,
                too_short,
                too_short,
                cont | OVERLONG_3 | TOO_LARGE_1000 | OVERLONG_4, // 1000____
                cont | OVERLONG_3 | TOO_LARGE,                   // 1001____
                cont | SURROGATE | TOO_LARGE,                    // 101_____
                cont | SURROGATE | TOO_LARGE,
                // 11______: another lead
                too_short,
                too_short,
                too_short,
                too_short,
            ],
        }
    }
}

/// For backends that learn whether a byte has to be the third or fourth one of a sequence from the
/// sign bit of a saturating subtraction.
static LOOKUPS_SIGN: LookupTables = LookupTables::new(1 << 7, 1 << 0);

/// For backends that learn the same from a comparison. That is 0 or -1, so adding it to a
/// `TWO_CONTS` of 1 clears that.
static LOOKUPS_ONE: LookupTables = LookupTables::new(1 << 0, 1 << 7);

/// The constants of the Keiser–Lemire check.
#[derive(Clone, Copy)]
#[allow(dead_code, reason = "not every target has a backend that uses it")]
pub(crate) struct KeiserLemire<V> {
    prev_high: V,
    prev_low: V,
    this_high: V,
    nibble: V,
    third_byte: V,
    fourth_byte: V,
    sign: V,
}

#[allow(dead_code, reason = "not every target has a backend that uses it")]
impl<V: Lookup> KeiserLemire<V> {
    #[inline(always)]
    pub(crate) unsafe fn new() -> Self {
        let (tables, bias) = if V::HAS_GE { (&LOOKUPS_ONE, 0) } else { (&LOOKUPS_SIGN, 0x80) };
        // SAFETY: the caller guarantees the CPU supports the backend.
        unsafe {
            Self {
                prev_high: V::table(&tables.prev_high),
                prev_low: V::table(&tables.prev_low),
                this_high: V::table(&tables.this_high),
                nibble: V::splat(0x0F),
                third_byte: V::splat(0xE0 - bias),
                fourth_byte: V::splat(0xF0 - bias),
                sign: V::splat(0x80),
            }
        }
    }

    /// What is wrong with each byte of `v`, given only the byte before it.
    #[inline(always)]
    pub(crate) unsafe fn pairs(&self, v: V, p1: V) -> V {
        // SAFETY: the caller guarantees the CPU supports the backend.
        unsafe {
            p1.high_nibble(self.nibble)
                .lookup(self.prev_high)
                .and(p1.low_nibble(self.nibble).lookup(self.prev_low))
                .and(v.high_nibble(self.nibble).lookup(self.this_high))
        }
    }

    /// See [`Utf8Vector::check`].
    #[inline(always)]
    pub(crate) unsafe fn check(&self, v: V, p1: V, p2: V, p3: V) -> V {
        // SAFETY: the caller guarantees the CPU supports the backend.
        unsafe {
            if V::HAS_GE {
                let needed = p2.ge(self.third_byte).or(p3.ge(self.fourth_byte));
                self.pairs(v, p1).add(needed)
            } else {
                let needed =
                    p2.saturating_sub(self.third_byte).or(p3.saturating_sub(self.fourth_byte));
                self.pairs(v, p1).xor(needed.and(self.sign))
            }
        }
    }
}

/// A vector without a byte lookup, for [`check_without_lookup`].
pub(crate) trait Compare: Utf8Vector {
    unsafe fn and(self, other: Self) -> Self;
    /// `self & !other`.
    unsafe fn and_not(self, other: Self) -> Self;
    /// `0xFF` where `self > other` as *signed* bytes, `0x00` elsewhere.
    unsafe fn gt_signed(self, other: Self) -> Self;
}

/// The general tier with comparisons and saturating arithmetic only. See [`Utf8Vector::check`].
#[allow(dead_code, reason = "most backends have a lookup")]
#[inline(always)]
pub(crate) unsafe fn check_without_lookup<V: Compare>(v: V, p1: V, p2: V, p3: V) -> V {
    // SAFETY: the caller guarantees the CPU supports the backend.
    unsafe {
        // Like in the narrow tiers: the sign bit of `x` marks continuation bytes, that of
        // `needed` the bytes that have to be one, and `0xC0` and `0xC1` become 0 and 1.
        let x = v.saturating_add_signed(V::splat(0x40));
        let needed = p1
            .saturating_sub(V::splat(0xC0 - 0x80))
            .or(p2.saturating_sub(V::splat(0xE0 - 0x80)))
            .or(p3.saturating_sub(V::splat(0xF0 - 0x80)));
        let mismatch = needed.xor(x).and(V::splat(0x80));
        let too_low = V::splat(2).saturating_sub(x);
        let too_high = v.saturating_sub(V::splat(0xF4));
        mismatch.or(too_low.or(too_high)).or(bad_second_byte(v, p1))
    }
}

/// [`crate::utf8::lossy::Rewrite::can_follow`] to go with [`check_without_lookup`].
#[cfg(feature = "alloc")]
#[allow(dead_code, reason = "most backends have a lookup")]
#[inline(always)]
pub(crate) unsafe fn can_follow_without_lookup<V: Compare>(v: V, p1: V) -> V {
    // SAFETY: the caller guarantees the CPU supports the backend.
    unsafe {
        // `p1` must be `0xC2..=0xF4`: not too low, nor too high.
        let low_enough = p1.saturating_sub(V::splat(0xF4)).eq(V::splat(0));
        let too_low = p1.saturating_sub(V::splat(0xC1)).eq(V::splat(0));
        low_enough.and_not(too_low.or(bad_second_byte(v, p1)))
    }
}

/// What is wrong with the continuation bytes of `v` after a lead, if anything, given the bytes
/// before them: the lowest and highest second bytes depend on the lead. Non-zero lanes mark
/// errors. Other lanes can be non-zero too if there is another error there.
#[allow(dead_code, reason = "most backends have a lookup")]
#[inline(always)]
unsafe fn bad_second_byte<V: Compare>(v: V, p1: V) -> V {
    // SAFETY: the caller guarantees the CPU supports the backend.
    unsafe {
        // Signed comparisons are exact for continuation bytes.
        let below_a0 = V::splat(0xA0).gt_signed(v);
        let below_90 = V::splat(0x90).gt_signed(v);
        let overlong_3 = p1.eq(V::splat(0xE0)).and(below_a0);
        let surrogate = p1.eq(V::splat(0xED)).and_not(below_a0);
        let overlong_4 = p1.eq(V::splat(0xF0)).and(below_90);
        let too_large = p1.eq(V::splat(0xF4)).and_not(below_90);
        overlong_3.or(surrogate).or(overlong_4.or(too_large))
    }
}

/// The `len` bytes (`0 < len < 16`) at `ptr`, followed by zeros.
///
/// They are put together in integer registers, not in a buffer: a vector that is loaded from
/// bytes which were just stored in smaller pieces has to wait for those stores to finish.
///
/// # Safety
/// `ptr` must be valid for reading `len` bytes.
#[inline(always)]
pub(crate) unsafe fn load_short(ptr: *const u8, len: usize) -> [u8; 16] {
    debug_assert!(len > 0 && len < 16);
    // SAFETY: forwarded from the caller; every load is within `len` bytes.
    let (low, high) = unsafe {
        if len >= 8 {
            let first = u64::from_le(ptr.cast::<u64>().read_unaligned());
            // Shift out the bytes that `first` has too. That can be all of them.
            let last = u64::from_le(ptr.add(len - 8).cast::<u64>().read_unaligned());
            (first, last >> 1 >> (127 - 8 * len))
        } else if len >= 4 {
            // The bytes that are in both are the same, so it does not matter that they overlap.
            let first = u32::from_le(ptr.cast::<u32>().read_unaligned());
            let last = u32::from_le(ptr.add(len - 4).cast::<u32>().read_unaligned());
            (u64::from(first) | (u64::from(last) << (8 * (len - 4))), 0)
        } else {
            let (mid, end) = (len / 2, len - 1);
            let last =
                (u64::from(*ptr.add(mid)) << (8 * mid)) | (u64::from(*ptr.add(end)) << (8 * end));
            (u64::from(*ptr) | last, 0)
        }
    };
    // SAFETY: any bytes are valid for the array, which has the same size.
    unsafe { core::mem::transmute([low.to_le(), high.to_le()]) }
}

/// Is given every block as it is loaded, whether it turns out to be valid or not. Lossy
/// decoding copies them with it; validation uses `()`, which does nothing.
pub(crate) trait Sink<V>: Copy {
    /// Longest run of blocks between two looks at the accumulated errors. Long runs are
    /// cheaper, but all of a run is wasted if there is an error in it.
    const MAX_RUN: usize;
    /// `true` if `block` does nothing, so that blocks need not be given to it.
    const ONLY_CHECKS: bool = false;

    /// `v` is the block `off` bytes from the start of the input.
    ///
    /// # Safety
    /// The CPU must support the backend of `V`. Implementations can have further conditions.
    unsafe fn block(self, off: usize, v: &[V; 4]);
}

impl<V> Sink<V> for () {
    const MAX_RUN: usize = 16;
    const ONLY_CHECKS: bool = true;

    #[inline(always)]
    unsafe fn block(self, _off: usize, _v: &[V; 4]) {}
}

/// How many general runs to do, at most, before trying a cheaper tier again.
const MAX_PENALTY: u32 = 8;

/// Load the 4 vectors of the block at `ptr`.
#[inline(always)]
unsafe fn load4<V: Utf8Vector>(ptr: *const u8) -> [V; 4] {
    let l = V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe { [V::load(ptr), V::load(ptr.add(l)), V::load(ptr.add(2 * l)), V::load(ptr.add(3 * l))] }
}

/// The vector that starts `N` bytes before the one at `ptr`, which is `v`. If it is the
/// `first` of the input, zeros (ASCII) take the place of the bytes before it.
#[inline(always)]
pub(crate) unsafe fn before<V: Utf8Vector, const N: usize>(ptr: *const u8, v: V, first: bool) -> V {
    // SAFETY: forwarded from the caller. There are `N` readable bytes before `ptr` unless
    // `first`.
    unsafe { if first { v.prev::<N>(V::splat(0)) } else { V::load(ptr.sub(N)) } }
}

/// The general tier on the vector at `ptr`, which is `v`. Non-zero lanes mark errors.
#[inline(always)]
unsafe fn check_at<V: Utf8Vector>(t: &V::Tables, ptr: *const u8, v: V, first: bool) -> V {
    // SAFETY: forwarded from the caller.
    unsafe {
        let (p1, p2) = (before::<V, 1>(ptr, v, first), before::<V, 2>(ptr, v, first));
        V::check(t, v, p1, p2, before::<V, 3>(ptr, v, first))
    }
}

/// `true` if the sequence that the bytes before `end` are in continues past `end`.
#[inline(always)]
pub(crate) unsafe fn is_cut(ptr: *const u8, end: usize) -> bool {
    // SAFETY: the caller guarantees that `ptr` is valid for reading `end` bytes.
    unsafe {
        end >= 3
            && (*ptr.add(end - 1) >= 0xC0)
                | (*ptr.add(end - 2) >= 0xE0)
                | (*ptr.add(end - 3) >= 0xF0)
    }
}

/// All 4 vectors of the block at `off`, or'ed.
#[inline(always)]
unsafe fn or_block<V: Utf8Vector>(ptr: *const u8, off: usize, sink: impl Sink<V>) -> V {
    // SAFETY: forwarded from the caller.
    unsafe {
        let v = load4::<V>(ptr.add(off));
        sink.block(off, &v);
        v[0].or(v[1]).or(v[2].or(v[3]))
    }
}

/// How many of the 4 blocks from `off` are ASCII, up to the first one that is not.
#[inline(always)]
unsafe fn ascii_blocks<V: Utf8Vector>(ptr: *const u8, off: usize, sink: impl Sink<V>) -> usize {
    let block = 4 * V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        let a = or_block(ptr, off, sink);
        let b = or_block(ptr, off + block, sink);
        let c = or_block(ptr, off + 2 * block, sink);
        let d = or_block(ptr, off + 3 * block, sink);
        // One test for 16 vectors.
        if !a.or(b).or(c.or(d)).any_sign() {
            return 4;
        }
        // Where the first other block is cannot be predicted, so this does not branch on it.
        let (b, c) = (a.or(b), a.or(b).or(c));
        usize::from(!a.any_sign()) + usize::from(!b.any_sign()) + usize::from(!c.any_sign())
    }
}

/// The general tier on the block at `ptr`, which is `v`. Non-zero lanes mark errors.
#[inline(always)]
unsafe fn check_block<V: Utf8Vector>(t: &V::Tables, ptr: *const u8, v: &[V; 4], first: bool) -> V {
    let lanes = V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        let a = check_at(t, ptr, v[0], first).or(check_at(t, ptr.add(lanes), v[1], false));
        let b = check_at(t, ptr.add(2 * lanes), v[2], false);
        a.or(b.or(check_at(t, ptr.add(3 * lanes), v[3], false)))
    }
}

/// `true` if the general tier finds no errors in `blocks` blocks from `off`.
#[inline(always)]
unsafe fn general_run<V: Utf8Vector>(
    t: &V::Tables,
    ptr: *const u8,
    off: usize,
    blocks: usize,
    sink: impl Sink<V>,
) -> bool {
    // SAFETY: forwarded from the caller.
    unsafe {
        let v = load4::<V>(ptr.add(off));
        sink.block(off, &v);
        let mut error = check_block(t, ptr.add(off), &v, off == 0);
        for b in 1..blocks {
            let off = off + b * 4 * V::LANES;
            let v = load4::<V>(ptr.add(off));
            sink.block(off, &v);
            error = error.or(check_block(t, ptr.add(off), &v, false));
        }
        !error.any()
    }
}

/// What the narrow tiers (2: `THREE = false`, 3: `THREE = true`) have seen so far.
#[derive(Clone, Copy)]
struct Narrow<V, const THREE: bool> {
    /// The sign bit marks a continuation byte that no lead asks for, or the other way around.
    mismatch: V,
    /// Maximum of the bytes.
    max: V,
    /// Minimum of the bytes `+| 0x40` (signed).
    min: V,
}

impl<V: Utf8Vector, const THREE: bool> Narrow<V, THREE> {
    #[inline(always)]
    unsafe fn new() -> Self {
        // SAFETY: forwarded from the caller.
        unsafe { Self { mismatch: V::splat(0), max: V::splat(0), min: V::splat(0xFF) } }
    }

    /// Sets the sign bit of the lanes of `v`, the vector at `ptr`, that are a continuation byte
    /// but should not be one, or the other way around. `x` is `v +| 0x40`.
    #[inline(always)]
    unsafe fn mismatch(ptr: *const u8, v: V, x: V, first: bool) -> V {
        // SAFETY: forwarded from the caller.
        unsafe {
            let p1 = before::<V, 1>(ptr, v, first);
            if THREE {
                // A continuation is needed one and two bytes after a lead `>= 0xE0`.
                let p2 = before::<V, 2>(ptr, v, first);
                let needed = p1.max(p2).saturating_sub(V::splat(0xE0 - 0x80));
                needed.xor(x).or(v.eq(V::splat(0xED)))
            } else {
                // ... and one byte after a lead `>= 0xC0`.
                p1.saturating_sub(V::splat(0xC0 - 0x80)).xor(x)
            }
        }
    }

    #[inline(always)]
    unsafe fn add_block(&mut self, ptr: *const u8, off: usize, sink: impl Sink<V>, first: bool) {
        // SAFETY: forwarded from the caller.
        unsafe {
            let ptr = ptr.add(off);
            let v = load4::<V>(ptr);
            sink.block(off, &v);
            // A signed saturating `+ 0x40` does two jobs. It sends continuation bytes
            // `0x80..=0xBF` to `0xC0..=0xFF`, and every other byte below `0x80`, so the sign
            // bit says whether a byte is a continuation. And it sends the leads, in order,
            // to `0x00..=0x3F`, below every other byte, so a minimum finds the lowest lead.
            let x40 = V::splat(0x40);
            let x = [
                v[0].saturating_add_signed(x40),
                v[1].saturating_add_signed(x40),
                v[2].saturating_add_signed(x40),
                v[3].saturating_add_signed(x40),
            ];
            let lanes = V::LANES;
            let a = Self::mismatch(ptr, v[0], x[0], first);
            let a = a.or(Self::mismatch(ptr.add(lanes), v[1], x[1], false));
            let b = Self::mismatch(ptr.add(2 * lanes), v[2], x[2], false);
            let b = b.or(Self::mismatch(ptr.add(3 * lanes), v[3], x[3], false));
            self.mismatch = self.mismatch.or(a.or(b));
            self.max = self.max.max(v[0].max(v[1]).max(v[2].max(v[3])));
            self.min = self.min.min(x[0].min(x[1]).min(x[2].min(x[3])));
        }
    }

    /// `true` if there may be an error, or anything else this tier does not cover.
    #[inline(always)]
    unsafe fn failed(&self) -> bool {
        // The largest byte that is covered, and the lowest lead that is not, both placed so
        // that the sign bit of a saturating subtraction is the answer.
        let (above, below) = if THREE { (0xF0 - 0x80, 0xE0) } else { (0xE0 - 0x80, 0xC1) };
        // SAFETY: forwarded from the caller.
        unsafe {
            self.mismatch
                .or(self.max.saturating_sub(V::splat(above)))
                .or(V::splat(below - 0xC0 + 0x80).saturating_sub(self.min))
                .any_sign()
        }
    }

    /// `true` if the sequences that the 3 bytes before `off` are in are all ones that this
    /// tier covers, so that it can take over at `off`.
    #[inline(always)]
    unsafe fn can_start(ptr: *const u8, off: usize) -> bool {
        let covered = |b: u8| {
            b < 0xC0
                || if THREE {
                    matches!(b, 0xE1..=0xEC | 0xEE..=0xEF)
                } else {
                    matches!(b, 0xC2..=0xDF)
                }
        };
        // SAFETY: the caller guarantees that `ptr` is valid for reading `off` bytes, and that
        // `off` is a multiple of the block size.
        unsafe {
            off == 0
                || covered(*ptr.add(off - 1))
                    & covered(*ptr.add(off - 2))
                    & covered(*ptr.add(off - 3))
        }
    }

    /// Run this tier over whole blocks from `off`: in runs of increasing length or, if `once`, over
    /// just one block.
    ///
    /// Returns where it stopped, and `false` if that is because of something that this tier does
    /// not cover.
    #[inline(always)]
    unsafe fn run<S: Sink<V>>(
        ptr: *const u8,
        len: usize,
        mut off: usize,
        sink: S,
        once: bool,
    ) -> (usize, bool) {
        let block = 4 * V::LANES;
        let mut blocks = 1;
        let mut tried = false;
        // SAFETY: forwarded from the caller; every block is within `len`.
        unsafe {
            loop {
                let run = blocks.min((len - off) / block);
                if run == 0 {
                    return (off, true);
                }
                let mut seen = Self::new();
                seen.add_block(ptr, off, sink, off == 0);
                for b in 1..run {
                    seen.add_block(ptr, off + b * block, sink, false);
                }
                if seen.failed() {
                    return (off, false);
                }
                off += run * block;
                if once || (run >= 4 && !seen.max.any_sign()) {
                    return (off, true);
                }
                blocks = (blocks * 2).min(S::MAX_RUN);
                // Only once this tier has held for 15 blocks: on mixed text a failed try costs up to 24%.
                if S::ONLY_CHECKS && !tried && blocks == S::MAX_RUN {
                    tried = true;
                    off = V::long_run(ptr, len, off, THREE);
                }
            }
        }
    }
}

/// Validate whole blocks of the `len` bytes at `ptr`, from `off`, up to the first error.
///
/// Returns how far it got, and `true` if that is every whole block. Every sequence that ends
/// before the returned offset is valid. On `false`, the error is in the vector at that offset
/// or in the sequence that crosses it, and `sink` has been given all of the vector.
///
/// # Safety
/// `ptr` must be valid for reading `len` bytes, `off` must be a multiple of the block size,
/// `ptr[..off]` must be ASCII, the CPU must support the backend `V`, and every whole block
/// of the input must meet the conditions of `sink`.
#[inline(always)]
pub(crate) unsafe fn scan_blocks<V: Utf8Vector, S: Sink<V>>(
    ptr: *const u8,
    len: usize,
    mut off: usize,
    sink: S,
) -> (usize, bool) {
    let block = 4 * V::LANES;
    // Blocks in the next general run. It starts small so that early errors are found early.
    let mut blocks = 1;
    // General runs to do before the next attempt at a narrow tier.
    let mut wait = 0;
    let mut penalty = 0;
    // SAFETY: forwarded from the caller; every block is within `len`.
    unsafe {
        let tables = V::tables();
        while off + block <= len {
            let v = load4::<V>(ptr.add(off));
            sink.block(off, &v);
            let kind = v[0].max(v[1]).max(v[2].max(v[3])).classify();
            if kind == BlockKind::Ascii {
                if is_cut(ptr, off) {
                    return (off, false);
                }
                off += block;
                let start = off;
                // Counting the end of each step, not its start, makes the loop shorter.
                let mut end = off + 4 * block;
                while end <= len {
                    let ascii = ascii_blocks::<V>(ptr, end - 4 * block, sink);
                    end += ascii * block;
                    if ascii < 4 {
                        break;
                    }
                }
                off = end - 4 * block;
                // Two blocks of ASCII: the next one that is not may well be on its own, so it is not
                // worth it to stay in the tier for it.
                if off > start {
                    blocks = 1;
                }
                wait = 0;
                continue;
            }
            if wait == 0 {
                let start = off;
                let once = blocks == 1;
                let narrow = match kind {
                    BlockKind::TwoByte if Narrow::<V, false>::can_start(ptr, off) => {
                        Some(Narrow::<V, false>::run(ptr, len, off, sink, once))
                    }
                    BlockKind::ThreeByte if Narrow::<V, true>::can_start(ptr, off) => {
                        Some(Narrow::<V, true>::run(ptr, len, off, sink, once))
                    }
                    _ => None,
                };
                if let Some((end, done)) = narrow {
                    off = end;
                    if done {
                        blocks = blocks.max(2);
                        continue;
                    }
                    // Back off from mixed text, where the narrow tiers keep failing early.
                    penalty = if off - start >= 8 * block {
                        1
                    } else {
                        (2 * penalty + 1).min(MAX_PENALTY)
                    };
                    wait = penalty;
                    blocks = blocks.max(4);
                }
            }
            let run = blocks.min((len - off) / block);
            if !general_run::<V>(&tables, ptr, off, run, sink) {
                return (skip_vectors::<V>(&tables, ptr, len, off), false);
            }
            off += run * block;
            blocks = (blocks * 2).min(S::MAX_RUN);
            wait = wait.saturating_sub(1);
        }
    }
    (off, true)
}

/// [`find_error_block`] from `start`, for at least one block of input. Returns [`NONE`] instead
/// of `None`.
///
/// # Safety
/// Same as [`scan_blocks`], and `len` must be at least the block size.
#[inline(always)]
pub(crate) unsafe fn find_error_from_inline<V: Utf8Vector>(
    ptr: *const u8,
    len: usize,
    start: usize,
) -> usize {
    let lanes = V::LANES;
    let block = 4 * lanes;
    // SAFETY: forwarded from the caller. The last loads end at `len` and, because at least
    // one block is before them, have 3 bytes before them.
    unsafe {
        let (off, complete) = scan_blocks::<V, ()>(ptr, len, start, ());
        if !complete {
            return off;
        }
        if off < len {
            // Check the last bytes along with some that have been checked already.
            let tables = V::tables();
            let error = if len >= block + 3 {
                let last = ptr.add(len - block);
                check_block(&tables, last, &load4::<V>(last), false)
            } else {
                let last = ptr.add(len - lanes);
                check_at(&tables, last, V::load(last), false)
            };
            if error.any() {
                return off;
            }
        }
        if is_cut(ptr, len) { off } else { NONE }
    }
}

/// The general tier on the bytes from `off` to `len`, less than a vector, after `prev`. Zeros
/// take the place of the bytes after them. They are ASCII, so they end any sequence that is cut.
#[inline(always)]
unsafe fn check_tail<V: Utf8Vector>(
    t: &V::Tables,
    ptr: *const u8,
    off: usize,
    len: usize,
    prev: V,
) -> V {
    // SAFETY: forwarded from the caller.
    unsafe {
        let v = V::load_tail(ptr, off, len);
        V::check(t, v, v.prev::<1>(prev), v.prev::<2>(prev), v.prev::<3>(prev))
    }
}

/// [`find_error_block`] for less than one block.
#[inline(always)]
unsafe fn find_error_short<V: Utf8Vector>(ptr: *const u8, len: usize) -> Option<usize> {
    const { assert!(V::LANES <= super::SHORT, "the check for ASCII loads whole vectors") };
    let lanes = V::LANES;
    if len == 0 {
        return None;
    }
    // SAFETY: the caller guarantees `ptr` is valid for reading `len` bytes, every load is
    // within them, and the CPU supports the backend.
    unsafe {
        // Shorter ASCII inputs have been dealt with before they get here.
        if len >= super::SHORT && lanes > 16 {
            let mut any = V::load(ptr).or(V::load(ptr.add(len - lanes)));
            if len >= 2 * lanes {
                any = any.or(V::load(ptr.add(lanes))).or(V::load(ptr.add(len - 2 * lanes)));
            }
            if !any.any_sign() {
                return None;
            }
        }

        let tables = V::tables();
        if len < lanes {
            let error = check_tail::<V>(&tables, ptr, 0, len, V::splat(0));
            return if error.any() { Some(0) } else { None };
        }
        let first = V::load(ptr);
        let mut error = check_at(&tables, ptr, first, true);
        if len >= lanes + 3 {
            let mut off = lanes;
            while off + lanes < len {
                let at = ptr.add(off);
                error = error.or(check_at(&tables, at, V::load(at), false));
                off += lanes;
            }
            let at = ptr.add(len - lanes);
            error = error.or(check_at(&tables, at, V::load(at), false));
        } else if len > lanes {
            error = error.or(check_tail::<V>(&tables, ptr, lanes, len, first));
        }
        if error.any() || is_cut(ptr, len) { Some(0) } else { None }
    }
}

/// Returns `None` if `bytes` is valid UTF-8.
///
/// Otherwise returns an offset at or before the first error, such that every sequence that
/// *ends* before the offset is valid. [`locate_error`] finds the exact error from it.
///
/// # Safety
/// The CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn find_error_block<V: Utf8Vector>(bytes: &[u8]) -> Option<usize> {
    let block = 4 * V::LANES;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    // SAFETY: the caller guarantees the CPU supports the backend. Every load is within `len`.
    unsafe {
        if len < block {
            return find_error_short::<V>(ptr, len);
        }
        // Like in `scan_blocks`.
        let (mut end, mut ascii) = (4 * block, 4);
        while ascii == 4 && end <= len {
            ascii = ascii_blocks::<V>(ptr, end - 4 * block, ());
            end += ascii * block;
        }
        let mut off = end - 4 * block;
        if ascii == 4 {
            while off + block <= len && !or_block::<V>(ptr, off, ()).any_sign() {
                off += block;
            }
            if off == len || (off + block > len && !or_block::<V>(ptr, len - block, ()).any_sign())
            {
                return None;
            }
        }
        found(V::find_error_from(ptr, len, off))
    }
}

/// What functions that are not inlined return instead of `None`. WebAssembly returns an
/// `Option<usize>` through memory, for which the caller needs a stack frame.
pub(crate) const NONE: usize = usize::MAX;

/// `at` as an `Option`, which is `None` if it is [`NONE`].
#[inline(always)]
pub(crate) const fn found(at: usize) -> Option<usize> {
    if at == NONE { None } else { Some(at) }
}

/// The start of the sequence that contains `bytes[at - 1]`, at most 3 bytes before `at`
/// if everything before that is valid.
#[inline(always)]
pub(crate) fn sequence_start(bytes: &[u8], at: usize) -> usize {
    let mut start = at.saturating_sub(1);
    while start > 0 && bytes[start] & 0xC0 == 0x80 {
        start -= 1;
    }
    start
}

/// The start of the first vector from `off` on that has an error, or of the last `len - off` bytes
/// if those are less than a vector.
///
/// # Safety
/// `ptr` must be valid for reading `len` bytes, every sequence that ends before `off` must be
/// valid, and the CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn skip_vectors<V: Utf8Vector>(
    t: &V::Tables,
    ptr: *const u8,
    len: usize,
    mut off: usize,
) -> usize {
    // SAFETY: forwarded from the caller; every vector is within `len`.
    unsafe {
        while off + V::LANES <= len {
            let at = ptr.add(off);
            if check_at(t, at, V::load(at), off == 0).any() {
                break;
            }
            off += V::LANES;
        }
    }
    off
}

/// The exact first error, given the offset that [`find_error_block`] returned.
///
/// # Safety
/// The CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn locate_error<V: Utf8Vector>(bytes: &[u8], block: usize) -> super::Utf8Error {
    // What is before `start` is valid, and it is the start of a sequence.
    let start = sequence_start(bytes, block.min(bytes.len()));
    let rest = &bytes[start..];
    let (ptr, len) = (rest.as_ptr(), rest.len());
    // SAFETY: the caller guarantees the CPU supports the backend. Every load is within `len`.
    let off = unsafe {
        let tables = V::tables();
        let off = skip_vectors::<V>(&tables, ptr, len, 0);
        if off + V::LANES <= len {
            let at = ptr.add(off);
            off + check_at(&tables, at, V::load(at), off == 0).first_nonzero()
        } else {
            off
        }
    };
    match decode_until_error(rest, sequence_start(rest, off), len) {
        Err((at, error_len)) => super::Utf8Error::new(start + at, error_len),
        Ok(_) => super::locate_error_scalar(bytes, 0),
    }
}

/// Decode `bytes` from `at`, the start of a sequence, up to the first error, or up to the end of the
/// sequence that `limit` (at most `bytes.len()`) is in. Returns where that is.
///
/// Returns where an error is, and its length: 1 to 3 bytes, the *maximal subpart* of the WHATWG
/// Encoding Standard, or `None` if the input ends in the middle of a sequence.
#[inline(always)]
pub(crate) fn decode_until_error(
    bytes: &[u8],
    mut at: usize,
    limit: usize,
) -> Result<usize, (usize, Option<usize>)> {
    const CONT: RangeInclusive<u8> = 0x80..=0xBF;
    // Checks byte `n` of the sequence at `at`.
    let expect = |at: usize, n: usize, allowed: RangeInclusive<u8>| match bytes.get(at + n) {
        Some(byte) if allowed.contains(byte) => Ok(()),
        Some(_) => Err((at, Some(n))),
        None => Err((at, None)),
    };
    // It is at most that already, but now the compiler knows, and leaves out bounds checks.
    let limit = limit.min(bytes.len());
    while at < limit {
        let lead = bytes[at];
        if lead < 0x80 {
            at += 1;
        } else if lead < 0xE0 {
            if lead < 0xC2 {
                return Err((at, Some(1)));
            }
            expect(at, 1, CONT)?;
            at += 2;
        } else if lead < 0xF0 {
            let second = match lead {
                0xE0 => 0xA0..=0xBF,
                0xED => 0x80..=0x9F,
                _ => CONT,
            };
            expect(at, 1, second)?;
            expect(at, 2, CONT)?;
            at += 3;
        } else {
            let second = match lead {
                0xF0 => 0x90..=0xBF,
                0xF1..=0xF3 => CONT,
                0xF4 => 0x80..=0x8F,
                _ => return Err((at, Some(1))),
            };
            expect(at, 1, second)?;
            expect(at, 2, CONT)?;
            expect(at, 3, CONT)?;
            at += 4;
        }
    }
    Ok(at)
}
