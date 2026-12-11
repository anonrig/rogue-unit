//! Backend-independent SIMD UTF-8 validation.
//!
//! This is the "lookup" algorithm of John Keiser and Daniel Lemire
//! (*Validating UTF-8 In Less Than One Instruction Per Byte*, 2021), as used by
//! simdjson and simdutf. Every byte is classified together with the byte before
//! it using three 16-entry table lookups, and the results are combined with AND:
//! a non-zero bit means that pair of bytes is invalid. A separate check makes
//! sure the second, third and fourth bytes of multi-byte sequences are
//! continuation bytes where (and only where) they need to be.
//!
//! Blocks of `4 * LANES` bytes that are entirely ASCII skip the classification.
//!
//! The algorithm is written once, against [`Utf8Vector`]. Each backend (NEON,
//! AVX2, `core::simd`) implements that trait with its own intrinsics; the
//! functions here are `#[inline(always)]`, so they are compiled into each
//! backend's `#[target_feature]` entry point with that backend's instructions.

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

/// Errors are accumulated over up to this many non-ASCII blocks before being tested, which
/// keeps a horizontal reduction and a branch out of most iterations.
const CHECK_EVERY: usize = 4;

/// Constants used for every block, loaded once before the loop.
#[derive(Clone, Copy)]
struct Tables<V> {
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
    unsafe fn new() -> Self {
        // SAFETY: the caller guarantees the CPU supports the backend.
        // `MAX_COMPLETE` is 64 bytes and `LANES <= 64`, so the load is in bounds.
        unsafe {
            Self {
                byte_1_high: V::table(&BYTE_1_HIGH),
                byte_1_low: V::table(&BYTE_1_LOW),
                byte_2_high: V::table(&BYTE_2_HIGH),
                low_nibble: V::splat(0x0F),
                bit_7: V::splat(0x80),
                // Only bytes `111_____` (3- and 4-byte leads) stay `>= 0x80` after this subtraction.
                third_byte: V::splat(0xE0 - 0x80),
                // Only bytes `1111____` (4-byte leads) stay `>= 0x80` after this subtraction.
                fourth_byte: V::splat(0xF0 - 0x80),
                max_complete: V::load(MAX_COMPLETE.as_ptr().add(64 - V::LANES)),
            }
        }
    }
}

/// Validation state carried from one block to the next.
struct State<V> {
    /// The last vector of the previous block.
    prev_input: V,
    /// Non-zero if the previous block ended in the middle of a multi-byte sequence.
    prev_incomplete: V,
    /// Errors found in blocks not yet reported; non-zero bytes are errors.
    error: V,
}

/// Non-zero bytes mark errors in `input`, given that `prev` is the vector before it.
#[inline(always)]
unsafe fn check_vector<V: Utf8Vector>(t: &Tables<V>, input: V, prev: V) -> V {
    // SAFETY: the caller guarantees the CPU supports the backend.
    unsafe {
        let prev1 = input.prev::<1>(prev);
        let special = prev1
            .shr4()
            .lookup(t.byte_1_high)
            .and(prev1.and(t.low_nibble).lookup(t.byte_1_low))
            .and(input.shr4().lookup(t.byte_2_high));

        // Bytes 2 and 3 after a 3- or 4-byte lead must be continuations. `special` has
        // `TWO_CONTS` (bit 7) set exactly where two continuations are adjacent; that is an
        // error unless one of the two bytes before this one is such a lead, so XOR flips it.
        let prev2 = input.prev::<2>(prev);
        let prev3 = input.prev::<3>(prev);
        let must_be_continuation =
            prev2.saturating_sub(t.third_byte).or(prev3.saturating_sub(t.fourth_byte)).and(t.bit_7);
        must_be_continuation.xor(special)
    }
}

/// `true` if the `4 * LANES` bytes at `ptr` are all ASCII.
#[inline(always)]
unsafe fn is_ascii_block<V: Utf8Vector>(ptr: *const u8) -> bool {
    // SAFETY: the caller guarantees `ptr` is valid for `4 * LANES` bytes and that the CPU
    // supports the backend.
    unsafe {
        let v0 = V::load(ptr);
        let v1 = V::load(ptr.add(V::LANES));
        let v2 = V::load(ptr.add(2 * V::LANES));
        let v3 = V::load(ptr.add(3 * V::LANES));
        v0.or(v1).or(v2.or(v3)).is_ascii()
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

/// Fully validate one block of `4 * LANES` bytes which is not all ASCII, adding any
/// errors to `state.error`.
#[inline(always)]
unsafe fn check_block<V: Utf8Vector>(t: &Tables<V>, state: &mut State<V>, ptr: *const u8) {
    // SAFETY: the caller guarantees `ptr` is valid for `4 * LANES` bytes and that the CPU
    // supports the backend.
    unsafe {
        let v0 = V::load(ptr);
        let v1 = V::load(ptr.add(V::LANES));
        let v2 = V::load(ptr.add(2 * V::LANES));
        let v3 = V::load(ptr.add(3 * V::LANES));
        let error = check_vector(t, v0, state.prev_input)
            .or(check_vector(t, v1, v0))
            .or(check_vector(t, v2, v1).or(check_vector(t, v3, v2)));
        state.error = state.error.or(error);
        state.prev_input = v3;
        state.prev_incomplete = v3.saturating_sub(t.max_complete);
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

    // SAFETY: the caller guarantees the CPU supports the backend. Every block read is
    // either entirely inside `bytes` (`offset + block <= len`, or `2 * block` for the
    // double blocks) or the local padded buffer.
    unsafe {
        let tables = Tables::<V>::new();
        let zero = V::splat(0);
        let mut state = State { prev_input: zero, prev_incomplete: zero, error: zero };
        // `unchecked` is where the blocks whose errors have not been tested yet start:
        // sequences ending before it are known to be valid. (Unless an error is found,
        // `state.error` is always zero at the top of the loop.)
        let mut unchecked = 0;

        let mut offset = 0;
        while offset + block <= len {
            if is_ascii_block::<V>(ptr.add(offset)) {
                // An ASCII byte cannot finish a sequence the previous block started.
                if state.prev_incomplete.any() {
                    return Some(unchecked);
                }
                offset += block;
                // Stay in this tight loop for as long as the input is ASCII.
                while offset + 2 * block <= len && is_ascii_double_block::<V>(ptr.add(offset)) {
                    offset += 2 * block;
                }
                // The bytes before `offset` are ASCII. Every ASCII byte is classified the
                // same way as the "previous byte" of a pair, so zeros can stand in for them.
                state.prev_input = zero;
                state.prev_incomplete = zero;
                unchecked = offset;
                continue;
            }
            // A non-ASCII run: check `CHECK_EVERY` blocks without testing each one for ASCII
            // first (the full check handles ASCII too), then test the accumulated errors.
            let run_end = offset + CHECK_EVERY * block;
            loop {
                check_block(&tables, &mut state, ptr.add(offset));
                offset += block;
                if offset >= run_end || offset + block > len {
                    break;
                }
            }
            if state.error.any() {
                return Some(unchecked);
            }
            unchecked = offset;
        }

        if offset < len {
            // Pad the tail with zeros. Zero is ASCII, so a sequence cut short by the end of
            // the input is reported as one followed by ASCII, which is an error too.
            let mut tail = [0u8; 128];
            debug_assert!(block <= tail.len());
            core::ptr::copy_nonoverlapping(ptr.add(offset), tail.as_mut_ptr(), len - offset);
            if is_ascii_block::<V>(tail.as_ptr()) {
                state.error = state.error.or(state.prev_incomplete);
            } else {
                check_block(&tables, &mut state, tail.as_ptr());
            }
        } else {
            state.error = state.error.or(state.prev_incomplete);
        }
        if state.error.any() { Some(unchecked) } else { None }
    }
}
