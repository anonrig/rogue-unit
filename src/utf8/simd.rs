//! Backend-independent SIMD UTF-8 validation.
//!
//! Validation dispatches adaptively across four specialized tiers based on the maximum
//! byte value seen in each 64-byte (NEON / SSE4.1 / Wasm SIMD128), 128-byte (AVX2), or
//! 256-byte (AVX-512) block:
//!
//! 1. **ASCII** (`max < 0x80`): 256-byte (16-vector) unrolled OR-reduction loop.
//! 2. **1+2-byte UTF-8** (`max < 0xE0`, e.g. Latin, Cyrillic, Greek, Arabic, Hebrew):
//!    8 instructions per vector (`prev_is_lead == is_cont`, plus `min(v + 0x40) >= 2` to
//!    forbid overlong `0xC0`/`0xC1` and `max(v) < 0xE0`).
//! 3. **1+3-byte UTF-8** (`max < 0xF0`, e.g. CJK): 11 instructions per vector
//!    (`is_cont == (prev1_is_3 | prev2_is_3)` and every byte `>= 0xC0` is in
//!    `0xE1..=0xEC` or `0xEE..=0xEF`).
//! 4. **General UTF-8** (Keiser–Lemire lookup algorithm, 2021): handles every 1- to 4-byte
//!    sequence, with precomputed `b1 = BYTE_1_HIGH[hi] & BYTE_1_LOW[lo]` (computing `shr4`
//!    once per vector instead of twice).
//!
//! Short inputs and tails are validated vector-by-vector with a zero-padded overlapping
//! shuffle load (or branchless stack padding when shorter than one vector), avoiding
//! `_memcpy` calls and stack-frame spills completely.

/// Classification of a 4-vector block's byte range.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlockKind {
    /// Every byte is `< 0x80` (pure ASCII).
    Ascii,
    /// Every byte is `< 0xE0` (at most 1- and 2-byte UTF-8).
    TwoByte,
    /// Every byte is `< 0xF0` (at most 1-, 2- and 3-byte UTF-8).
    ThreeByte,
    /// Contains bytes `>= 0xF0` (4-byte UTF-8 or invalid).
    General,
}

/// A SIMD vector of `LANES` bytes.
///
/// All methods are `unsafe`: implementations use CPU-specific instructions, so
/// the caller must make sure the CPU supports them.
pub(crate) trait Utf8Vector: Copy {
    /// Number of bytes in the vector. A multiple of 16.
    const LANES: usize;

    /// Load `LANES` bytes from `ptr`, which does not need to be aligned.
    ///
    /// # Safety
    /// `ptr` must be valid for reading `LANES` bytes, and the CPU must support the backend.
    unsafe fn load(ptr: *const u8) -> Self;
    /// Load the remaining `len - offset` bytes (`0 < len - offset < LANES`) from
    /// `ptr[offset..len]`, zero-padded to `LANES` bytes.
    ///
    /// # Safety
    /// `ptr` must be valid for reading `len` bytes, `offset < len`, `len - offset < LANES`,
    /// and the CPU must support the backend.
    unsafe fn load_tail(ptr: *const u8, offset: usize, len: usize) -> Self;
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn splat(byte: u8) -> Self;
    /// A lookup table: `table` repeated in each 16-byte lane of the vector.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn table(table: &[u8; 16]) -> Self;
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn or(self, other: Self) -> Self;
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn and(self, other: Self) -> Self;
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn xor(self, other: Self) -> Self;
    /// Wrapping unsigned byte addition.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn add(self, other: Self) -> Self;
    /// Unsigned bytewise maximum.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn max(self, other: Self) -> Self;
    /// Unsigned bytewise minimum.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn min(self, other: Self) -> Self;
    /// Shift each byte right by 4 bits (the high nibble).
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn shr4(self) -> Self;
    /// For each byte `i` of `self` (which must be `< 16`), look up `table[i]`.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn lookup(self, table: Self) -> Self;
    /// The vector of bytes that starts `N` bytes before `self`, where `prev` is the
    /// vector that preceded `self` in memory. `N` is 1, 2 or 3.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn prev<const N: usize>(self, prev: Self) -> Self;
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn saturating_sub(self, other: Self) -> Self;
    /// Unsigned bytewise `>=`: `0xFF` where `self >= other`, `0x00` elsewhere.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn ge(self, other: Self) -> Self;
    /// `0xFF` where `self` is a UTF-8 continuation byte (`0x80..=0xBF`), `0x00` elsewhere.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn is_cont(self) -> Self;
    /// `0xFF` where `self` is an unrestricted 3-byte lead (`0xE1..=0xEC` or `0xEE..=0xEF`),
    /// `0x00` elsewhere.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn is_cjk_lead(self) -> Self;
    /// Return a mask with bit 7 (`0x80`) set wherever `prev2 >= 0xE0 || prev3 >= 0xF0`,
    /// and bits 0..6 clear.
    ///
    /// # Safety
    /// The CPU must support the backend.
    #[inline(always)]
    unsafe fn must_be_cont(prev2: Self, prev3: Self, t3: Self, t4: Self, bit_7: Self) -> Self {
        // Default: `saturating_sub(0xE0 - 0x80)` / `saturating_sub(0xF0 - 0x80)` (1 insn
        // each on AVX2 via `vpsubusb`).
        // SAFETY: forwarded from the caller.
        unsafe { prev2.saturating_sub(t3).or(prev3.saturating_sub(t4)).and(bit_7) }
    }
    /// Classify a 4-vector block by its maximum byte value.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn classify_block(v: [Self; 4]) -> BlockKind;
    /// `true` if every byte is `< 0x80`.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn is_ascii(self) -> bool;
    /// `true` if any byte is non-zero.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn any(self) -> bool;
    /// `true` if any byte is `>= thresh` (unsigned).
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn any_ge(self, thresh: u8) -> bool;
    /// `true` if any byte is `< thresh` (unsigned).
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn any_lt(self, thresh: u8) -> bool;
    /// Index of the first non-zero byte, for a vector which has at least one.
    ///
    /// # Safety
    /// The CPU must support the backend.
    unsafe fn first_nonzero(self) -> usize;

    /// Out-of-line entry for the non-ASCII driver loop so pure-ASCII and short-string paths
    /// pay zero callee-saved SIMD register spills. Backends with `#[target_feature]` override
    /// this with a `#[target_feature]` + `#[inline(never)]` wrapper.
    ///
    /// # Safety
    /// Same as [`find_error_non_ascii`].
    #[inline(always)]
    unsafe fn dispatch_non_ascii(ptr: *const u8, len: usize, offset: usize) -> Option<usize> {
        // SAFETY: forwarded from the caller.
        unsafe { find_error_non_ascii::<Self>(ptr, len, offset) }
    }
    /// Out-of-line entry for [`run_two_byte_inline`].
    ///
    /// # Safety
    /// Same as [`run_two_byte_inline`].
    #[inline(always)]
    unsafe fn dispatch_two_byte(
        ptr: *const u8,
        len: usize,
        offset: &mut usize,
        first: [Self; 4],
        prev_input: &mut Self,
        prev_clean: bool,
    ) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe { run_two_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
    }
    /// Out-of-line entry for [`run_three_byte_inline`].
    ///
    /// # Safety
    /// Same as [`run_three_byte_inline`].
    #[inline(always)]
    unsafe fn dispatch_three_byte(
        ptr: *const u8,
        len: usize,
        offset: &mut usize,
        first: [Self; 4],
        prev_input: &mut Self,
        prev_clean: bool,
    ) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe { run_three_byte_inline(ptr, len, offset, first, prev_input, prev_clean) }
    }
    /// Out-of-line entry for [`run_general_inline`].
    ///
    /// # Safety
    /// Same as [`run_general_inline`].
    #[inline(always)]
    unsafe fn dispatch_general(
        ptr: *const u8,
        len: usize,
        offset: &mut usize,
        first: [Self; 4],
        prev_input: &mut Self,
        prev_clean: bool,
        blocks: usize,
    ) -> Option<usize> {
        // SAFETY: forwarded from the caller.
        unsafe { run_general_inline(ptr, len, offset, first, prev_input, prev_clean, blocks) }
    }
}

/// Branchlessly copy `len` bytes (`0 < len < N`, `N <= 32`) into a zero-padded stack array,
/// avoiding an out-of-line `_memcpy` call and callee-saved SIMD register spills.
///
/// # Safety
/// `ptr` must be valid for reading `len` bytes, and `0 < len < N`.
#[inline(always)]
pub(crate) unsafe fn load_short_padded<const N: usize>(ptr: *const u8, len: usize) -> [u8; N] {
    debug_assert!(len > 0 && len < N);
    let mut buf = [0u8; N];
    let dst = buf.as_mut_ptr();
    // SAFETY: `ptr` is valid for `len` bytes and `buf` has `N > len` bytes.
    unsafe {
        if len >= 16 {
            core::ptr::copy_nonoverlapping(ptr, dst, 16);
            core::ptr::copy_nonoverlapping(ptr.add(len - 16), dst.add(len - 16), 16);
        } else if len >= 8 {
            core::ptr::copy_nonoverlapping(ptr, dst, 8);
            core::ptr::copy_nonoverlapping(ptr.add(len - 8), dst.add(len - 8), 8);
        } else if len >= 4 {
            core::ptr::copy_nonoverlapping(ptr, dst, 4);
            core::ptr::copy_nonoverlapping(ptr.add(len - 4), dst.add(len - 4), 4);
        } else {
            *dst = *ptr;
            *dst.add(len >> 1) = *ptr.add(len >> 1);
            *dst.add(len - 1) = *ptr.add(len - 1);
        }
    }
    buf
}

// Error bits. Each names a pair of (previous byte, current byte) patterns that is invalid.
const TOO_SHORT: u8 = 1 << 0; // 11______ 0_______ | 11______ 11______
const TOO_LONG: u8 = 1 << 1; // 0_______ 10______
const OVERLONG_3: u8 = 1 << 2; // 11100000 100_____
const TOO_LARGE: u8 = 1 << 3; // 11110100 1001____ and larger
const SURROGATE: u8 = 1 << 4; // 11101101 101_____
const OVERLONG_2: u8 = 1 << 5; // 1100000_ 10______
const TOO_LARGE_1000: u8 = 1 << 6; // 11110101 1000____ and larger
const OVERLONG_4: u8 = 1 << 6; // 11110000 1000____
const TWO_CONTS: u8 = 1 << 7; // 10______ 10______
const CARRY: u8 = TOO_SHORT | TOO_LONG | TWO_CONTS;

/// Indexed by the high nibble of the previous byte.
static BYTE_1_HIGH: [u8; 16] = [
    // 0_______ ________ <ASCII in byte 1>
    TOO_LONG,
    TOO_LONG,
    TOO_LONG,
    TOO_LONG,
    TOO_LONG,
    TOO_LONG,
    TOO_LONG,
    TOO_LONG,
    // 10______ ________ <continuation in byte 1>
    TWO_CONTS,
    TWO_CONTS,
    TWO_CONTS,
    TWO_CONTS,
    // 1100____ ________ <two byte lead in byte 1>
    TOO_SHORT | OVERLONG_2,
    // 1101____ ________ <two byte lead in byte 1>
    TOO_SHORT,
    // 1110____ ________ <three byte lead in byte 1>
    TOO_SHORT | OVERLONG_3 | SURROGATE,
    // 1111____ ________ <four+ byte lead in byte 1>
    TOO_SHORT | TOO_LARGE | TOO_LARGE_1000 | OVERLONG_4,
];

/// Indexed by the low nibble of the previous byte.
static BYTE_1_LOW: [u8; 16] = [
    // ____0000 ________
    CARRY | OVERLONG_3 | OVERLONG_2 | OVERLONG_4,
    // ____0001 ________
    CARRY | OVERLONG_2,
    // ____001_ ________
    CARRY,
    CARRY,
    // ____0100 ________
    CARRY | TOO_LARGE,
    // ____0101 ________
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    // ____011_ ________
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    // ____1___ ________
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    // ____1101 ________
    CARRY | TOO_LARGE | TOO_LARGE_1000 | SURROGATE,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
];

/// Indexed by the high nibble of the current byte.
static BYTE_2_HIGH: [u8; 16] = [
    // ________ 0_______ <ASCII in byte 2>
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    // ________ 1000____
    TOO_LONG | OVERLONG_2 | TWO_CONTS | OVERLONG_3 | TOO_LARGE_1000 | OVERLONG_4,
    // ________ 1001____
    TOO_LONG | OVERLONG_2 | TWO_CONTS | OVERLONG_3 | TOO_LARGE,
    // ________ 101_____
    TOO_LONG | OVERLONG_2 | TWO_CONTS | SURROGATE | TOO_LARGE,
    TOO_LONG | OVERLONG_2 | TWO_CONTS | SURROGATE | TOO_LARGE,
    // ________ 11______
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
];

/// Lookup table indexed by `byte - 0xE0` (for `0xE0..=0xEF`): `0xFF` for unrestricted
/// 3-byte leads (`0xE1..=0xEC`, `0xEE..=0xEF`), `0x00` for `0xE0` and `0xED`.
pub(crate) static CJK_LEAD_TABLE: [u8; 16] = [
    0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0xFF, 0xFF,
];

/// The last `LANES` bytes of this array are the largest values the last bytes of
/// a block can have without starting a sequence that continues into the next block:
/// `0xEF` 3 bytes from the end (a 4-byte lead is `0xF0..`), `0xDF` 2 bytes from the
/// end, and `0xBF` at the end.
static MAX_COMPLETE: [u8; 64] = {
    let mut max = [0xFF; 64];
    max[61] = 0xF0 - 1;
    max[62] = 0xE0 - 1;
    max[63] = 0xC0 - 1;
    max
};

/// How many blocks to validate per horizontal error check in the fast/general loops.
const RUN_FAST: usize = 16;
const RUN_GENERAL: usize = 8;

/// Constants used for general UTF-8 validation.
#[derive(Clone, Copy)]
pub(crate) struct Tables<V> {
    byte_1_high: V,
    byte_1_low: V,
    byte_2_high: V,
    low_nibble: V,
    bit_7: V,
    third_byte: V,
    fourth_byte: V,
    max_complete: V,
}

impl<V: Utf8Vector> Tables<V> {
    #[inline(always)]
    pub(crate) unsafe fn new() -> Self {
        // SAFETY: the caller guarantees the CPU supports the backend.
        // `MAX_COMPLETE` is 64 bytes and `LANES <= 64`, so the load is in bounds.
        unsafe {
            Self {
                byte_1_high: V::table(&BYTE_1_HIGH),
                byte_1_low: V::table(&BYTE_1_LOW),
                byte_2_high: V::table(&BYTE_2_HIGH),
                low_nibble: V::splat(0x0F),
                bit_7: V::splat(0x80),
                third_byte: V::splat(0xE0 - 0x80),
                fourth_byte: V::splat(0xF0 - 0x80),
                max_complete: V::load(MAX_COMPLETE.as_ptr().add(64 - V::LANES)),
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn b1_of(&self, v: V) -> V {
        // SAFETY: forwarded from the caller.
        unsafe {
            v.shr4().lookup(self.byte_1_high).and(v.and(self.low_nibble).lookup(self.byte_1_low))
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn is_incomplete(&self, last: V) -> V {
        // SAFETY: forwarded from the caller.
        unsafe { last.saturating_sub(self.max_complete) }
    }
}

/// What kind of bytes could appear at the end of `prev_input`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PrevMode {
    /// `prev_input` has no incomplete multi-byte sequence at its end.
    Clean,
    /// `prev_input` came from the 1+2-byte loop (at most a valid 2-byte lead at the end).
    TwoByte,
    /// `prev_input` came from the 1+3-byte loop (every lead is in `0xE1..=0xEC, 0xEE..=0xEF`).
    ThreeByte,
    /// `prev_input` came from the general loop and ended in an incomplete sequence.
    General,
}

/// Load four consecutive vectors at `ptr`.
#[inline(always)]
unsafe fn load4<V: Utf8Vector>(ptr: *const u8) -> [V; 4] {
    let l = V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe { [V::load(ptr), V::load(ptr.add(l)), V::load(ptr.add(2 * l)), V::load(ptr.add(3 * l))] }
}

/// Non-zero bytes mark errors in `input`, updating `prev_b1` in place.
///
/// Uses 15 1-cycle-friendly instructions per vector (no `usra` and only 3 `tbl`s):
/// `hi = input >> 4` is computed once and reused for both `BYTE_1_HIGH` and `BYTE_2_HIGH`,
/// and `prev2 >= 0xE0 | prev3 >= 0xF0` uses single-cycle `ge` (`cmhs`) on all 4 NEON pipes.
#[inline(always)]
pub(crate) unsafe fn check_vector<V: Utf8Vector>(
    t: &Tables<V>,
    input: V,
    prev: V,
    prev_b1: &mut V,
) -> V {
    // SAFETY: the caller guarantees the CPU supports the backend.
    unsafe {
        let hi = input.shr4();
        let b1 = hi.lookup(t.byte_1_high).and(input.and(t.low_nibble).lookup(t.byte_1_low));
        let special = b1.prev::<1>(*prev_b1).and(hi.lookup(t.byte_2_high));
        *prev_b1 = b1;
        let prev2 = input.prev::<2>(prev);
        let prev3 = input.prev::<3>(prev);
        let must = V::must_be_cont(prev2, prev3, t.third_byte, t.fourth_byte, t.bit_7);
        must.xor(special)
    }
}

/// `true` if the `8 * LANES` bytes at `ptr` are all ASCII: one reduction for 8 vectors.
#[inline(always)]
unsafe fn is_ascii_double_block<V: Utf8Vector>(ptr: *const u8) -> bool {
    // SAFETY: the caller guarantees `ptr` is valid for `8 * LANES` bytes and that the CPU
    // supports the backend.
    unsafe {
        let l = V::LANES;
        let a = V::load(ptr)
            .or(V::load(ptr.add(l)))
            .or(V::load(ptr.add(2 * l)).or(V::load(ptr.add(3 * l))));
        let b = V::load(ptr.add(4 * l))
            .or(V::load(ptr.add(5 * l)))
            .or(V::load(ptr.add(6 * l)).or(V::load(ptr.add(7 * l))));
        a.or(b).is_ascii()
    }
}

/// `true` if the `16 * LANES` bytes at `ptr` are all ASCII: one reduction for 16 vectors.
#[inline(always)]
unsafe fn is_ascii_quad_block<V: Utf8Vector>(ptr: *const u8) -> bool {
    // SAFETY: the caller guarantees `ptr` is valid for `16 * LANES` bytes and that the CPU
    // supports the backend.
    unsafe {
        let lanes = V::LANES;
        let q0 = V::load(ptr)
            .or(V::load(ptr.add(lanes)))
            .or(V::load(ptr.add(2 * lanes)).or(V::load(ptr.add(3 * lanes))));
        let q1 = V::load(ptr.add(4 * lanes))
            .or(V::load(ptr.add(5 * lanes)))
            .or(V::load(ptr.add(6 * lanes)).or(V::load(ptr.add(7 * lanes))));
        let q2 = V::load(ptr.add(8 * lanes))
            .or(V::load(ptr.add(9 * lanes)))
            .or(V::load(ptr.add(10 * lanes)).or(V::load(ptr.add(11 * lanes))));
        let q3 = V::load(ptr.add(12 * lanes))
            .or(V::load(ptr.add(13 * lanes)))
            .or(V::load(ptr.add(14 * lanes)).or(V::load(ptr.add(15 * lanes))));
        q0.or(q1).or(q2.or(q3)).is_ascii()
    }
}

/// Validate one 4-vector block with the general Keiser–Lemire algorithm.
#[inline(always)]
unsafe fn check_general_block<V: Utf8Vector>(
    t: &Tables<V>,
    v: [V; 4],
    prev_input: &mut V,
    prev_b1: &mut V,
    error: &mut V,
) {
    // SAFETY: forwarded from the caller.
    unsafe {
        let e0 = check_vector(t, v[0], *prev_input, prev_b1);
        let e1 = check_vector(t, v[1], v[0], prev_b1);
        let e2 = check_vector(t, v[2], v[1], prev_b1);
        let e3 = check_vector(t, v[3], v[2], prev_b1);
        *error = error.or(e0.or(e1).or(e2.or(e3)));
        *prev_input = v[3];
    }
}

/// Validate one 4-vector block under the 1+2-byte fast path (8 instructions per vector).
#[inline(always)]
unsafe fn check_two_byte_block<V: Utf8Vector>(
    v: [V; 4],
    c2: V,
    x40: V,
    prev_lead: &mut V,
    max_v: &mut V,
    min_y: &mut V,
    err: &mut V,
) {
    // SAFETY: forwarded from the caller.
    unsafe {
        let l0 = v[0].ge(c2);
        let l1 = v[1].ge(c2);
        let l2 = v[2].ge(c2);
        let l3 = v[3].ge(c2);
        let e0 = l0.prev::<1>(*prev_lead).xor(v[0].is_cont());
        let e1 = l1.prev::<1>(l0).xor(v[1].is_cont());
        let e2 = l2.prev::<1>(l1).xor(v[2].is_cont());
        let e3 = l3.prev::<1>(l2).xor(v[3].is_cont());
        *err = err.or(e0.or(e1).or(e2.or(e3)));
        *max_v = max_v.max(v[0].max(v[1]).max(v[2].max(v[3])));
        let y0 = v[0].add(x40);
        let y1 = v[1].add(x40);
        let y2 = v[2].add(x40);
        let y3 = v[3].add(x40);
        *min_y = min_y.min(y0.min(y1).min(y2.min(y3)));
        *prev_lead = l3;
    }
}

/// Validate one 4-vector block under the 1+3-byte CJK fast path (11 instructions per vector).
#[inline(always)]
unsafe fn check_three_byte_block<V: Utf8Vector>(v: [V; 4], c0: V, prev_3: &mut V, err: &mut V) {
    // SAFETY: forwarded from the caller.
    unsafe {
        let t0 = v[0].is_cjk_lead();
        let t1 = v[1].is_cjk_lead();
        let t2 = v[2].is_cjk_lead();
        let t3 = v[3].is_cjk_lead();
        let b0 = v[0].ge(c0).xor(t0);
        let b1 = v[1].ge(c0).xor(t1);
        let b2 = v[2].ge(c0).xor(t2);
        let b3 = v[3].ge(c0).xor(t3);
        let e0 = t0.prev::<1>(*prev_3).or(t0.prev::<2>(*prev_3)).xor(v[0].is_cont());
        let e1 = t1.prev::<1>(t0).or(t1.prev::<2>(t0)).xor(v[1].is_cont());
        let e2 = t2.prev::<1>(t1).or(t2.prev::<2>(t1)).xor(v[2].is_cont());
        let e3 = t3.prev::<1>(t2).or(t3.prev::<2>(t2)).xor(v[3].is_cont());
        let bad_leads = b0.or(b1).or(b2.or(b3));
        let bad_pairs = e0.or(e1).or(e2.or(e3));
        *err = err.or(bad_leads.or(bad_pairs));
        *prev_3 = t3;
    }
}

/// Validate a tail (`offset < len`, `len - offset < 4 * LANES`) vector-by-vector without
/// `_memcpy`.
#[inline(always)]
unsafe fn check_tail<V: Utf8Vector>(
    ptr: *const u8,
    mut offset: usize,
    len: usize,
    mut prev_input: V,
    prev_clean: bool,
    unchecked: usize,
) -> Option<usize> {
    // SAFETY: forwarded from the caller.
    unsafe {
        let tables = Tables::<V>::new();
        let zero = V::splat(0);
        let mut prev_b1 = if prev_clean { V::splat(TOO_LONG) } else { tables.b1_of(prev_input) };
        let mut error = zero;
        while offset + V::LANES <= len {
            let v = V::load(ptr.add(offset));
            error = error.or(check_vector(&tables, v, prev_input, &mut prev_b1));
            prev_input = v;
            offset += V::LANES;
        }
        if offset < len {
            let v = V::load_tail(ptr, offset, len);
            error = error.or(check_vector(&tables, v, prev_input, &mut prev_b1));
        } else {
            error = error.or(tables.is_incomplete(prev_input));
        }
        if error.any() { Some(unchecked) } else { None }
    }
}

/// Run a 1+2-byte fast path starting with already-loaded block `first` at `*offset`.
/// Returns `true` if the run ended cleanly (EOF or pure-ASCII chunk); returns `false` if
/// block 0 or a subsequent chunk failed (leaving `*offset` at the start of the failing
/// chunk and `*prev_input` at the last validated vector before it).
///
/// # Safety
/// `ptr` must be valid for reading `len` bytes, `*offset + 4 * LANES <= len`, and the CPU
/// must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn run_two_byte_inline<V: Utf8Vector>(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [V; 4],
    prev_input: &mut V,
    prev_clean: bool,
) -> bool {
    let block = 4 * V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        let zero = V::splat(0);
        let c2 = V::splat(0xC2);
        let x40 = V::splat(0x40);
        let mut prev_lead = if prev_clean { zero } else { prev_input.ge(c2) };
        let mut max_v = zero;
        let mut min_y = V::splat(0xFF);
        let mut err = zero;

        // Probe block 0 first so mixed text never wastes a full run before falling back.
        check_two_byte_block(first, c2, x40, &mut prev_lead, &mut max_v, &mut min_y, &mut err);
        if err.any() || min_y.any_lt(2) {
            return false;
        }
        let mut last_v3 = first[3];
        *offset += block;
        *prev_input = last_v3;

        // Now run chunks of `RUN_FAST` blocks as long as input stays 1+2-byte UTF-8.
        while *offset + block <= len {
            let chunk_start = *offset;
            let chunk_end = chunk_start + RUN_FAST * block;
            let mut cur_off = chunk_start;
            max_v = zero;
            min_y = V::splat(0xFF);
            err = zero;
            while cur_off < chunk_end && cur_off + block <= len {
                let next = load4::<V>(ptr.add(cur_off));
                last_v3 = next[3];
                check_two_byte_block(
                    next,
                    c2,
                    x40,
                    &mut prev_lead,
                    &mut max_v,
                    &mut min_y,
                    &mut err,
                );
                cur_off += block;
            }
            if err.any() || max_v.any_ge(0xE0) || min_y.any_lt(2) {
                return false;
            }
            *offset = cur_off;
            *prev_input = last_v3;
            // If this entire chunk was pure ASCII, drop back out so the ASCII loop can run.
            if !max_v.any_ge(0x80) {
                return true;
            }
        }
        true
    }
}

/// Run a 1+3-byte CJK fast path starting with already-loaded block `first` at `*offset`.
/// Returns `true` if the run reached EOF cleanly; returns `false` if block 0 or a
/// subsequent chunk failed (leaving `*offset` at the start of the failing chunk).
///
/// # Safety
/// `ptr` must be valid for reading `len` bytes, `*offset + 4 * LANES <= len`, and the CPU
/// must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn run_three_byte_inline<V: Utf8Vector>(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [V; 4],
    prev_input: &mut V,
    prev_clean: bool,
) -> bool {
    let block = 4 * V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        let zero = V::splat(0);
        let c0 = V::splat(0xC0);
        let mut prev_3 = if prev_clean { zero } else { prev_input.is_cjk_lead() };
        let mut err = zero;

        // Probe block 0 first so mixed text falls back immediately without rewinding.
        check_three_byte_block(first, c0, &mut prev_3, &mut err);
        if err.any() {
            return false;
        }
        let mut last_v3 = first[3];
        *offset += block;
        *prev_input = last_v3;

        while *offset + block <= len {
            let chunk_start = *offset;
            let chunk_end = chunk_start + RUN_FAST * block;
            let mut cur_off = chunk_start;
            err = zero;
            while cur_off < chunk_end && cur_off + block <= len {
                let next = load4::<V>(ptr.add(cur_off));
                last_v3 = next[3];
                check_three_byte_block(next, c0, &mut prev_3, &mut err);
                cur_off += block;
            }
            if err.any() {
                return false;
            }
            *offset = cur_off;
            *prev_input = last_v3;
        }
        true
    }
}

/// Run up to `blocks` blocks of general Keiser–Lemire validation with all tables pinned
/// in registers. Returns `Some(start)` on error, or `None` after updating `*offset` and
/// `*prev_input`.
///
/// # Safety
/// `ptr` must be valid for reading `len` bytes, `*offset + 4 * LANES <= len`, and the CPU
/// must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn run_general_inline<V: Utf8Vector>(
    ptr: *const u8,
    len: usize,
    offset: &mut usize,
    first: [V; 4],
    prev_input: &mut V,
    prev_clean: bool,
    blocks: usize,
) -> Option<usize> {
    let block = 4 * V::LANES;
    let start = *offset;
    // SAFETY: forwarded from the caller.
    unsafe {
        let tables = Tables::<V>::new();
        let zero = V::splat(0);
        let mut prev_b1 = if prev_clean { V::splat(TOO_LONG) } else { tables.b1_of(*prev_input) };
        let mut error = zero;
        check_general_block(&tables, first, prev_input, &mut prev_b1, &mut error);
        let mut cur_off = start + block;
        let run_end = start + blocks * block;
        while cur_off < run_end && cur_off + block <= len {
            let next = load4::<V>(ptr.add(cur_off));
            check_general_block(&tables, next, prev_input, &mut prev_b1, &mut error);
            cur_off += block;
        }
        if error.any() {
            return Some(start);
        }
        *offset = cur_off;
        None
    }
}

/// Skip consecutive pure-ASCII quad and double blocks starting at `*offset`.
#[inline(always)]
unsafe fn skip_ascii_blocks<V: Utf8Vector>(ptr: *const u8, len: usize, offset: &mut usize) {
    let block = 4 * V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        while *offset + 4 * block <= len && is_ascii_quad_block::<V>(ptr.add(*offset)) {
            *offset += 4 * block;
        }
        while *offset + 2 * block <= len && is_ascii_double_block::<V>(ptr.add(*offset)) {
            *offset += 2 * block;
        }
    }
}

/// Multi-tier non-ASCII driver loop.
///
/// # Safety
/// `ptr` must be valid for reading `len` bytes, `offset <= len`, and the CPU must support
/// the backend `V`.
#[inline(always)]
pub(crate) unsafe fn find_error_non_ascii<V: Utf8Vector>(
    ptr: *const u8,
    len: usize,
    mut offset: usize,
) -> Option<usize> {
    let block = 4 * V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        let zero = V::splat(0);
        let max_complete = V::load(MAX_COMPLETE.as_ptr().add(64 - V::LANES));
        let mut prev_input = zero;
        let mut prev_incomplete = zero;
        let mut prev_mode = PrevMode::Clean;
        let mut unchecked = offset;
        // After a specialized tier fails (e.g. mixed-script HTML), stay in the general
        // validator for a stretch before probing specialized tiers again.
        let mut general_cooldown = 0usize;

        while offset + block <= len {
            let mut v = load4::<V>(ptr.add(offset));
            let kind = V::classify_block(v);

            if kind == BlockKind::Ascii {
                if prev_incomplete.any() {
                    return Some(unchecked);
                }
                offset += block;
                skip_ascii_blocks::<V>(ptr, len, &mut offset);
                prev_input = zero;
                prev_incomplete = zero;
                prev_mode = PrevMode::Clean;
                unchecked = offset;
                general_cooldown = 0;
                continue;
            }

            let mut general_blocks =
                if general_cooldown > 0 { 4 * RUN_GENERAL } else { RUN_GENERAL };

            if general_cooldown == 0 {
                let tier = match kind {
                    BlockKind::TwoByte
                        if prev_mode == PrevMode::Clean || prev_mode == PrevMode::TwoByte =>
                    {
                        Some((PrevMode::TwoByte, true))
                    }
                    BlockKind::ThreeByte
                        if prev_mode == PrevMode::Clean || prev_mode == PrevMode::ThreeByte =>
                    {
                        Some((PrevMode::ThreeByte, false))
                    }
                    _ => None,
                };
                if let Some((next_mode, is_two)) = tier {
                    let before = offset;
                    let clean = prev_mode == PrevMode::Clean;
                    let finished = if is_two {
                        V::dispatch_two_byte(ptr, len, &mut offset, v, &mut prev_input, clean)
                    } else {
                        V::dispatch_three_byte(ptr, len, &mut offset, v, &mut prev_input, clean)
                    };
                    if finished {
                        prev_incomplete = prev_input.saturating_sub(max_complete);
                        prev_mode = next_mode;
                        unchecked = offset;
                        continue;
                    }
                    if offset > before {
                        prev_mode = next_mode;
                        unchecked = offset;
                        v = load4::<V>(ptr.add(offset));
                        general_blocks = RUN_FAST;
                    }
                }
            }

            if let Some(err_at) = V::dispatch_general(
                ptr,
                len,
                &mut offset,
                v,
                &mut prev_input,
                prev_mode == PrevMode::Clean,
                general_blocks,
            ) {
                return Some(err_at.min(unchecked));
            }
            prev_incomplete = prev_input.saturating_sub(max_complete);
            prev_mode = if prev_incomplete.any() { PrevMode::General } else { PrevMode::Clean };
            unchecked = offset;
            general_cooldown = if general_cooldown > 0 { general_cooldown - 1 } else { 4 };
        }

        if offset < len {
            check_tail(ptr, offset, len, prev_input, prev_mode == PrevMode::Clean, unchecked)
        } else if prev_incomplete.any() {
            Some(unchecked)
        } else {
            None
        }
    }
}

/// Branchless-tail inline copy of `n` bytes from `sp` to `dst` without calling `_memcpy`,
/// keeping SIMD table registers live across errors.
///
/// # Safety
/// `sp` must be valid for reading `n` bytes, `dst` valid for writing `n` bytes, and
/// non-overlapping.
#[inline(always)]
unsafe fn copy_inline(sp: *const u8, dst: *mut u8, n: usize) {
    // SAFETY: forwarded from the caller.
    unsafe {
        if n >= 16 {
            let mut j = 0;
            while j + 16 < n {
                dst.add(j)
                    .cast::<u128>()
                    .write_unaligned(sp.add(j).cast::<u128>().read_unaligned());
                j += 16;
            }
            dst.add(n - 16)
                .cast::<u128>()
                .write_unaligned(sp.add(n - 16).cast::<u128>().read_unaligned());
        } else if n >= 8 {
            dst.cast::<u64>().write_unaligned(sp.cast::<u64>().read_unaligned());
            dst.add(n - 8)
                .cast::<u64>()
                .write_unaligned(sp.add(n - 8).cast::<u64>().read_unaligned());
        } else if n >= 4 {
            dst.cast::<u32>().write_unaligned(sp.cast::<u32>().read_unaligned());
            dst.add(n - 4)
                .cast::<u32>()
                .write_unaligned(sp.add(n - 4).cast::<u32>().read_unaligned());
        } else if n > 0 {
            *dst = *sp;
            *dst.add(n >> 1) = *sp.add(n >> 1);
            *dst.add(n - 1) = *sp.add(n - 1);
        }
    }
}

/// Append `src` (and optionally UTF-8 U+FFFD `EF BF BD`) to `out`.
///
/// For short spans (`<= 64` bytes), copies with inline overlapping integer loads/stores so
/// LLVM does not emit an out-of-line `_memcpy` call that clobbers SIMD table registers.
#[inline(always)]
pub(crate) fn push_valid_and_replacement(
    out: &mut alloc::vec::Vec<u8>,
    src: &[u8],
    replacement: bool,
) {
    let extra = if replacement { 3 } else { 0 };
    let need = src.len() + extra;
    if out.capacity() - out.len() < need {
        out.reserve(need);
    }
    let old_len = out.len();
    let n = src.len();
    // SAFETY: we ensured `out` has room for `n + extra` additional bytes, and `src` cannot
    // overlap `out`.
    unsafe {
        let dst = out.as_mut_ptr().add(old_len);
        let sp = src.as_ptr();
        if n <= 64 {
            copy_inline(sp, dst, n);
        } else {
            core::ptr::copy_nonoverlapping(sp, dst, n);
        }
        if replacement {
            *dst.add(n) = 0xEF;
            *dst.add(n + 1) = 0xBF;
            *dst.add(n + 2) = 0xBD;
        }
        out.set_len(old_len + need);
    }
}

/// Scan `bytes` starting at `start` (a UTF-8 character boundary) using WHATWG maximal
/// subpart rules. Returns `Ok(())` if `bytes[start..]` is all valid UTF-8, or
/// `Err((valid_end, error_len))` where `valid_end >= start` is the start of the first
/// invalid sequence and `error_len` is `Some(1..=3)` or `None` (truncated at EOF).
#[inline(always)]
pub(crate) fn scan_scalar_until_error(
    bytes: &[u8],
    mut i: usize,
) -> Result<(), (usize, Option<usize>)> {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    // SAFETY: every pointer read is guarded by bounds checks against `len`.
    unsafe {
        while i < len {
            let b0 = *ptr.add(i);
            if b0 < 0x80 {
                i += 1;
            } else if b0 < 0xC2 {
                return Err((i, Some(1)));
            } else if b0 < 0xE0 {
                if i + 1 >= len {
                    return Err((i, None));
                }
                if (*ptr.add(i + 1) & 0xC0) != 0x80 {
                    return Err((i, Some(1)));
                }
                i += 2;
            } else if b0 < 0xF0 {
                if i + 1 >= len {
                    return Err((i, None));
                }
                let b1 = *ptr.add(i + 1);
                let ok1 = match b0 {
                    0xE0 => (0xA0..=0xBF).contains(&b1),
                    0xED => (0x80..=0x9F).contains(&b1),
                    _ => (b1 & 0xC0) == 0x80,
                };
                if !ok1 {
                    return Err((i, Some(1)));
                }
                if i + 2 >= len {
                    return Err((i, None));
                }
                if (*ptr.add(i + 2) & 0xC0) != 0x80 {
                    return Err((i, Some(2)));
                }
                i += 3;
            } else if b0 <= 0xF4 {
                if i + 1 >= len {
                    return Err((i, None));
                }
                let b1 = *ptr.add(i + 1);
                let ok1 = match b0 {
                    0xF0 => (0x90..=0xBF).contains(&b1),
                    0xF4 => (0x80..=0x8F).contains(&b1),
                    _ => (b1 & 0xC0) == 0x80,
                };
                if !ok1 {
                    return Err((i, Some(1)));
                }
                if i + 2 >= len {
                    return Err((i, None));
                }
                if (*ptr.add(i + 2) & 0xC0) != 0x80 {
                    return Err((i, Some(2)));
                }
                if i + 3 >= len {
                    return Err((i, None));
                }
                if (*ptr.add(i + 3) & 0xC0) != 0x80 {
                    return Err((i, Some(3)));
                }
                i += 4;
            } else {
                return Err((i, Some(1)));
            }
        }
    }
    Ok(())
}

/// Cold reservation helper so calling `Vec::reserve` never spills SIMD registers in hot loops.
#[cold]
#[inline(never)]
fn reserve_cold(out: &mut alloc::vec::Vec<u8>, cur_len: usize, additional: usize) {
    // SAFETY: `cur_len <= out.capacity()` and `out[..cur_len]` is initialized.
    unsafe { out.set_len(cur_len) };
    out.reserve(additional);
}

/// Pinpoint the exact first error starting from `pos` (a byte offset where every UTF-8
/// sequence *ending* before `pos` is valid), stepping by 4-vector blocks then single
/// vectors and `first_nonzero` so the scalar decoder only inspects at most ~3 bytes.
///
/// # Safety
/// The CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn locate_error_simd<V: Utf8Vector>(
    bytes: &[u8],
    block: usize,
) -> super::Utf8Error {
    // SAFETY: forwarded from the caller.
    unsafe {
        let tables = Tables::<V>::new();
        match pinpoint_error(&tables, bytes, block.min(bytes.len()), 0) {
            Err((valid_up_to, error_len)) => super::Utf8Error::new(valid_up_to, error_len),
            Ok(()) => match core::str::from_utf8(bytes) {
                Err(error) => error.into(),
                Ok(_) => unreachable!("SIMD validation reported an error in valid UTF-8"),
            },
        }
    }
}

/// Pinpoint the exact first error starting from `pos` (a byte offset where every UTF-8
/// sequence *ending* before `pos` is valid), stepping by 4-vector blocks then single
/// vectors and `first_nonzero` so the scalar decoder only inspects at most ~3 bytes.
///
/// # Safety
/// The CPU must support the backend `V`.
#[inline(always)]
unsafe fn pinpoint_error<V: Utf8Vector>(
    tables: &Tables<V>,
    bytes: &[u8],
    mut pos: usize,
    floor: usize,
) -> Result<(), (usize, Option<usize>)> {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let block = 4 * V::LANES;
    // Rewind `pos` to the start of any sequence that crosses `pos`.
    // SAFETY: `pos <= len` and `floor <= pos`.
    unsafe {
        if pos > floor {
            let mut k = pos - 1;
            while k > floor && (*ptr.add(k) & 0xC0) == 0x80 {
                k -= 1;
            }
            pos = k;
        }
        let zero = V::splat(0);
        let mut prev_input = zero;
        let mut prev_b1 = V::splat(TOO_LONG);
        while pos + block <= len {
            let v = load4::<V>(ptr.add(pos));
            let mut next_prev = prev_input;
            let mut next_b1 = prev_b1;
            let mut err = zero;
            check_general_block(tables, v, &mut next_prev, &mut next_b1, &mut err);
            if err.any() {
                break;
            }
            prev_input = next_prev;
            prev_b1 = next_b1;
            pos += block;
        }
        while pos + V::LANES <= len {
            let v = V::load(ptr.add(pos));
            let mut next_b1 = prev_b1;
            let err = check_vector(tables, v, prev_input, &mut next_b1);
            if err.any() {
                pos += err.first_nonzero();
                break;
            }
            prev_input = v;
            prev_b1 = next_b1;
            pos += V::LANES;
        }
        if pos > floor {
            let mut k = pos - 1;
            while k > floor && (*ptr.add(k) & 0xC0) == 0x80 {
                k -= 1;
            }
            pos = k;
        }
        scan_scalar_until_error(bytes, pos)
    }
}

/// Pinpoint the first failing vector inside a single 4-vector block `[pos, pos + 4*LANES)`.
#[inline(always)]
unsafe fn pinpoint_in_block<V: Utf8Vector>(
    tables: &Tables<V>,
    ptr: *const u8,
    mut pos: usize,
    end: usize,
    mut prev_input: V,
    mut prev_b1: V,
) -> usize {
    // SAFETY: forwarded from the caller.
    unsafe {
        while pos + V::LANES <= end {
            let v = V::load(ptr.add(pos));
            let mut next_b1 = prev_b1;
            let err = check_vector(tables, v, prev_input, &mut next_b1);
            if err.any() {
                return pos + err.first_nonzero();
            }
            prev_input = v;
            prev_b1 = next_b1;
            pos += V::LANES;
        }
        pos
    }
}

/// Advance `pos` in sparse-error mode (4 blocks per horizontal error check), stopping at
/// the exact failing byte (within 3 bytes) or the final `< block` tail.
#[inline(always)]
unsafe fn advance_sparse<V: Utf8Vector>(
    tables: &Tables<V>,
    ptr: *const u8,
    len: usize,
    mut pos: usize,
) -> usize {
    let block = 4 * V::LANES;
    // SAFETY: forwarded from the caller.
    unsafe {
        let zero = V::splat(0);
        let mut prev_input = zero;
        let mut prev_b1 = V::splat(TOO_LONG);
        while pos + 4 * block <= len {
            let (mut p0_in, mut p0_b1, mut e0) = (prev_input, prev_b1, zero);
            check_general_block(tables, load4::<V>(ptr.add(pos)), &mut p0_in, &mut p0_b1, &mut e0);
            let (mut p1_in, mut p1_b1, mut e1) = (p0_in, p0_b1, zero);
            check_general_block(
                tables,
                load4::<V>(ptr.add(pos + block)),
                &mut p1_in,
                &mut p1_b1,
                &mut e1,
            );
            let (mut p2_in, mut p2_b1, mut e2) = (p1_in, p1_b1, zero);
            check_general_block(
                tables,
                load4::<V>(ptr.add(pos + 2 * block)),
                &mut p2_in,
                &mut p2_b1,
                &mut e2,
            );
            let (mut p3_in, mut p3_b1, mut e3) = (p2_in, p2_b1, zero);
            check_general_block(
                tables,
                load4::<V>(ptr.add(pos + 3 * block)),
                &mut p3_in,
                &mut p3_b1,
                &mut e3,
            );
            if e0.or(e1).or(e2.or(e3)).any() {
                let (start, p_in, p_b1) = if e0.any() {
                    (pos, prev_input, prev_b1)
                } else if e1.any() {
                    (pos + block, p0_in, p0_b1)
                } else if e2.any() {
                    (pos + 2 * block, p1_in, p1_b1)
                } else {
                    (pos + 3 * block, p2_in, p2_b1)
                };
                return pinpoint_in_block(tables, ptr, start, start + block, p_in, p_b1);
            }
            prev_input = p3_in;
            prev_b1 = p3_b1;
            pos += 4 * block;
        }
        while pos + block <= len {
            let (mut p0_in, mut p0_b1, mut e0) = (prev_input, prev_b1, zero);
            check_general_block(tables, load4::<V>(ptr.add(pos)), &mut p0_in, &mut p0_b1, &mut e0);
            if e0.any() {
                return pinpoint_in_block(tables, ptr, pos, pos + block, prev_input, prev_b1);
            }
            prev_input = p0_in;
            prev_b1 = p0_b1;
            pos += block;
        }
        pos
    }
}

/// Copy `n` bytes using `copy_inline` for short spans (`<= 64` bytes, avoiding `_memcpy`
/// register clobbers) or `copy_nonoverlapping` for larger spans.
#[inline(always)]
unsafe fn copy_span(sp: *const u8, dst: *mut u8, n: usize) {
    // SAFETY: forwarded from the caller.
    unsafe {
        if n <= 64 {
            copy_inline(sp, dst, n);
        } else {
            core::ptr::copy_nonoverlapping(sp, dst, n);
        }
    }
}

/// Streaming SIMD lossy UTF-8 decoder: given `first_block` (an offset before the first
/// error such that every sequence ending before `first_block` is valid), pinpoints the
/// first error with SIMD and builds the replacement string in one streaming pass.
///
/// # Safety
/// The CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn to_well_formed_streaming<V: Utf8Vector>(
    bytes: &[u8],
    first_block: usize,
) -> alloc::string::String {
    let len = bytes.len();
    let ptr = bytes.as_ptr();

    // Reserve +3.125% (+32B min) so sparse and moderate error densities (down to 1 error
    // every 64B) never reallocate when replacing 1-byte errors with 3-byte U+FFFD.
    let mut out = alloc::vec::Vec::with_capacity(len + (len >> 5).max(32) + 3);

    // SAFETY: the caller guarantees the CPU supports the backend; every pointer read is
    // bounded against `len`, and `out` is always reserved before writing past `out_len`.
    unsafe {
        let tables = Tables::<V>::new();
        let zero = V::splat(0);
        let init_b1 = V::splat(TOO_LONG);

        let first_err = pinpoint_error(&tables, bytes, first_block.min(len), 0);
        let Err((first_at, first_len)) = first_err else {
            push_valid_and_replacement(&mut out, bytes, false);
            return alloc::string::String::from_utf8_unchecked(out);
        };
        push_valid_and_replacement(&mut out, &bytes[..first_at], true);
        let Some(first_invalid) = first_len else {
            return alloc::string::String::from_utf8_unchecked(out);
        };
        let mut pos = first_at + first_invalid;
        let mut dense = first_at < 256;

        let mut out_len = out.len();
        let mut out_cap = out.capacity();
        let mut out_ptr = out.as_mut_ptr();

        while pos < len {
            let remaining = len - pos;
            if out_cap - out_len < remaining + 3 {
                reserve_cold(&mut out, out_len, remaining + (remaining >> 4) + 16);
                out_cap = out.capacity();
                out_ptr = out.as_mut_ptr();
            }

            let span_start = pos;
            pos = if dense {
                pinpoint_in_block(&tables, ptr, pos, len, zero, init_b1)
            } else {
                advance_sparse(&tables, ptr, len, pos)
            };

            // Rewind `pos` to the start of the character containing `pos - 1` (at most 3
            // bytes), so any error detected on a trailing byte starts on its lead byte.
            if pos > span_start {
                let mut k = pos - 1;
                while k > span_start && (*ptr.add(k) & 0xC0) == 0x80 {
                    k -= 1;
                }
                pos = k;
            }

            match scan_scalar_until_error(bytes, pos) {
                Ok(()) => {
                    let valid_span = len - span_start;
                    copy_span(ptr.add(span_start), out_ptr.add(out_len), valid_span);
                    out.set_len(out_len + valid_span);
                    return alloc::string::String::from_utf8_unchecked(out);
                }
                Err((err_at, err_len)) => {
                    let valid_span = err_at - span_start;
                    copy_span(ptr.add(span_start), out_ptr.add(out_len), valid_span);
                    out_len += valid_span;
                    *out_ptr.add(out_len) = 0xEF;
                    *out_ptr.add(out_len + 1) = 0xBF;
                    *out_ptr.add(out_len + 2) = 0xBD;
                    out_len += 3;
                    dense = valid_span < 256;
                    let Some(invalid) = err_len else {
                        break;
                    };
                    pos = err_at + invalid;
                }
            }
        }

        out.set_len(out_len);
        // SAFETY: every pushed span was validated as UTF-8 and every replacement is U+FFFD.
        alloc::string::String::from_utf8_unchecked(out)
    }
}

/// Returns `None` if `bytes` is valid UTF-8.
///
/// Otherwise returns the start of the block where the first error was detected.
/// Every UTF-8 sequence that *ends* before that offset is valid, so the exact error
/// can be found by rewinding to the start of the sequence that crosses it.
///
/// # Safety
/// The CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn find_error_block<V: Utf8Vector>(bytes: &[u8]) -> Option<usize> {
    let block = 4 * V::LANES;
    let len = bytes.len();
    let ptr = bytes.as_ptr();

    // SAFETY: the caller guarantees the CPU supports the backend. Every load is bounded
    // against `len`.
    unsafe {
        let mut offset = 0;

        // Fast pure-ASCII entry with zero stack frame and zero callee-saved spills.
        while offset + 4 * block <= len && is_ascii_quad_block::<V>(ptr.add(offset)) {
            offset += 4 * block;
        }
        while offset + 2 * block <= len && is_ascii_double_block::<V>(ptr.add(offset)) {
            offset += 2 * block;
        }
        if offset >= len {
            return None;
        }
        if offset + block > len {
            while offset + V::LANES <= len && V::load(ptr.add(offset)).is_ascii() {
                offset += V::LANES;
            }
            if offset >= len {
                return None;
            }
            if offset + V::LANES > len && V::load_tail(ptr, offset, len).is_ascii() {
                return None;
            }
            return check_tail(ptr, offset, len, V::splat(0), true, offset);
        }
        V::dispatch_non_ascii(ptr, len, offset)
    }
}
