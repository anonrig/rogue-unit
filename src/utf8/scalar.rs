//! Portable (non-SIMD) UTF-8 validation: the fallback backend.
//!
//! ASCII is skipped 4 words at a time. All other text goes through a finite automaton which takes
//! a load and a shift for each byte, whatever it is, and no branches. This is the [shift-based
//! DFA] of Per Vognsen: the table has a row for each byte, in which each state has a field with
//! the state that comes after it. States are represented by the positions of their fields, so
//! that `row >> state` has the next state in its lowest 5 bits. Shifts ignore the others.
//!
//! [shift-based DFA]: https://gist.github.com/pervognsen/218ea17743e1442e59bb60d29b1aa725

/// There has been an error. All rows are 0 here, so there is no way out.
const ERROR: u32 = 0;
// The fields of the 8 other states overlap, because side by side they would not fit in 32 bits.
// These positions are the result of a search for ones where all rows agree on the shared bits;
// `ROWS` does not compile if they do not.
/// At the start of a character.
const START: u32 = 6;
/// One, two or three continuation bytes have to follow.
const ONE_MORE: u32 = 16;
const TWO_MORE: u32 = 1;
const THREE_MORE: u32 = 18;
/// The second byte has to be in the range that goes with this lead.
const AFTER_E0: u32 = 25;
const AFTER_ED: u32 = 19;
const AFTER_F0: u32 = 11;
const AFTER_F4: u32 = 24;

/// `state` without what was shifted down with it.
#[inline(always)]
const fn clean(state: u32) -> u32 {
    state % u32::BITS
}

/// The state after `state`, given the byte that follows.
const fn next_state(state: u32, byte: u8) -> u32 {
    match (state, byte) {
        (START, 0x00..=0x7F) | (ONE_MORE, 0x80..=0xBF) => START,
        (START, 0xC2..=0xDF)
        | (TWO_MORE, 0x80..=0xBF)
        | (AFTER_E0, 0xA0..=0xBF)
        | (AFTER_ED, 0x80..=0x9F) => ONE_MORE,
        (START, 0xE0) => AFTER_E0,
        (START, 0xED) => AFTER_ED,
        (START, 0xE1..=0xEF)
        | (THREE_MORE, 0x80..=0xBF)
        | (AFTER_F0, 0x90..=0xBF)
        | (AFTER_F4, 0x80..=0x8F) => TWO_MORE,
        (START, 0xF0) => AFTER_F0,
        (START, 0xF1..=0xF3) => THREE_MORE,
        (START, 0xF4) => AFTER_F4,
        _ => ERROR,
    }
}

static ROWS: [u32; 256] = {
    const STATES: [u32; 9] =
        [ERROR, START, ONE_MORE, TWO_MORE, THREE_MORE, AFTER_E0, AFTER_ED, AFTER_F0, AFTER_F4];
    let mut rows = [0; 256];
    let mut byte = 0;
    while byte < rows.len() {
        let mut i = 0;
        while i < STATES.len() {
            rows[byte] |= next_state(STATES[i], byte as u8) << STATES[i];
            i += 1;
        }
        i = 0;
        while i < STATES.len() {
            let next = clean(rows[byte] >> STATES[i]);
            assert!(next == next_state(STATES[i], byte as u8), "fields that overlap differ");
            i += 1;
        }
        byte += 1;
    }
    rows
};

/// How many bytes to do between two looks at the state. A whole number of words.
const CHUNK: usize = 16;

/// The state after `bytes`, from `state`.
#[inline(always)]
fn run(state: u32, bytes: &[u8]) -> u32 {
    bytes.iter().fold(state, |state, &byte| ROWS[usize::from(byte)].wrapping_shr(state))
}

/// `true` if the `WORDS` words at `ptr` are ASCII.
///
/// # Safety
/// `ptr` must be valid for reading them, and aligned: some CPUs have no unaligned loads, so that
/// it would take 15 instructions to load a word.
#[inline(always)]
unsafe fn is_ascii<const WORDS: usize>(ptr: *const u8) -> bool {
    const HIGH_BITS: usize = usize::from_ne_bytes([0x80; size_of::<usize>()]);
    // SAFETY: forwarded from the caller.
    let words = unsafe { ptr.cast::<[usize; WORDS]>().read() };
    words.into_iter().fold(0, |any, word| any | word) & HIGH_BITS == 0
}

/// See [`super::simd::find_error_block`].
#[inline]
pub(crate) fn find_error_block(bytes: &[u8]) -> Option<usize> {
    const WORDS: usize = CHUNK / size_of::<usize>();
    let (ptr, len) = (bytes.as_ptr(), bytes.len());
    let mut at = ptr.align_offset(align_of::<usize>()).min(len);
    let mut state = run(START, &bytes[..at]);
    if clean(state) == ERROR {
        return Some(0);
    }
    while at + CHUNK <= len {
        // SAFETY: the words are within `len`. If there are any, `ptr.add(at)` is aligned.
        unsafe {
            if clean(state) == START && is_ascii::<WORDS>(ptr.add(at)) {
                at += CHUNK;
                while at + 4 * size_of::<usize>() <= len && is_ascii::<4>(ptr.add(at)) {
                    at += 4 * size_of::<usize>();
                }
                continue;
            }
        }
        state = run(state, &bytes[at..at + CHUNK]);
        if clean(state) == ERROR {
            return Some(at);
        }
        at += CHUNK;
    }
    while at + size_of::<usize>() <= len && clean(state) == START {
        // SAFETY: the word is within `len`, and `ptr.add(at)` is aligned.
        if !unsafe { is_ascii::<1>(ptr.add(at)) } {
            break;
        }
        at += size_of::<usize>();
    }
    state = run(state, &bytes[at..]);
    // Anything else than `START` is an error, or a sequence that is not complete.
    if clean(state) == START { None } else { Some(at) }
}
