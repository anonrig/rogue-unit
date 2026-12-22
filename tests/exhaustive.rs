//! Exhaustive and randomized differential tests against `core::str::from_utf8`,
//! `String::from_utf8_lossy` and a literal transcription of the ECMA-262 algorithm.

mod common;

use common::{Rng, backends, check_utf8, check_utf16};

/// Every 1-, 2- and 3-byte input, placed so it straddles a 16-, 32-, 64-, 128- and 256-byte
/// boundary, and so that it ends the input (where truncation is detected differently).
#[test]
fn utf8_every_sequence_up_to_3_bytes() {
    let backends = backends();
    let mut buf = [b'a'; 260];
    for len in 1..=3 {
        for value in 0..(1u32 << (8 * len)) {
            let seq = &value.to_le_bytes()[..len];
            let expected = std::str::from_utf8(seq).is_ok();
            // Lengths 64 + 1, 128 + 2 and 256 + 1 put the sequence across a block boundary
            // and at the end of the input; 62 puts it across the boundary in the middle.
            for (offset, total) in
                [(0, len), (62, 130), (127 - len + 1, 128), (126, 129), (254, 257)]
            {
                buf[offset..offset + len].copy_from_slice(seq);
                for backend in &backends {
                    assert_eq!(
                        (backend.utf8_is_valid)(&buf[..total]),
                        expected,
                        "{}: {seq:02X?} at {offset} of {total}",
                        backend.name
                    );
                }
                buf[offset..offset + len].fill(b'a');
            }
        }
    }
}

/// Every 4-byte combination of the bytes where UTF-8's rules change, at offsets around
/// every vector and block boundary.
#[test]
fn utf8_interesting_4_byte_sequences() {
    const INTERESTING: [u8; 25] = [
        0x00, 0x41, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC1, 0xC2, 0xDF, 0xE0, 0xE1,
        0xEC, 0xED, 0xEE, 0xEF, 0xF0, 0xF1, 0xF3, 0xF4, 0xF5, 0xFF,
    ];
    let backends = backends();
    let mut buf = [b'a'; 270];
    for &a in &INTERESTING {
        for &b in &INTERESTING {
            for &c in &INTERESTING {
                for &d in &INTERESTING {
                    let seq = [a, b, c, d];
                    let expected = std::str::from_utf8(&seq).is_ok();
                    for offset in [0, 13, 15, 29, 31, 61, 62, 63, 64, 125, 127, 253, 255, 266] {
                        buf[offset..offset + 4].copy_from_slice(&seq);
                        for total in [offset + 4, 270] {
                            for backend in &backends {
                                assert_eq!(
                                    (backend.utf8_is_valid)(&buf[..total]),
                                    expected,
                                    "{}: {seq:02X?} at {offset} of {total}",
                                    backend.name
                                );
                            }
                        }
                        buf[offset..offset + 4].fill(b'a');
                    }
                }
            }
        }
    }
}

/// Random text from a mix of 1- to 4-byte characters, with random corruptions.
/// Checks `is_valid` on every backend, and `validate`'s exact error and `to_well_formed`.
#[test]
fn utf8_random_differential() {
    let chars = ['a', 'Z', ' ', '\n', 'é', 'ß', 'ж', '€', '世', '界', '\u{FFFD}', '😀', '🌍'];
    let corruptions = [0x80, 0xBF, 0xC0, 0xC2, 0xE0, 0xED, 0xF0, 0xF4, 0xF5, 0xFF, 0x00];
    let mut rng = Rng::new(0x5EED);
    for round in 0..20_000 {
        let char_count = if round % 10 == 0 { rng.below(2000) } else { rng.below(200) };
        let mut s = String::new();
        // Many inputs are mostly ASCII, to exercise the ASCII fast path's transitions.
        let ascii_heavy = rng.below(2) == 0;
        for _ in 0..char_count {
            s.push(if ascii_heavy && rng.below(16) != 0 { 'x' } else { rng.pick(&chars) });
        }
        let mut bytes = s.into_bytes();
        let corrupt = rng.below(3);
        for _ in 0..corrupt {
            if !bytes.is_empty() {
                let at = rng.below(bytes.len());
                if rng.below(4) == 0 {
                    bytes.truncate(at);
                } else {
                    bytes[at] = rng.pick(&corruptions);
                }
            }
        }
        check_utf8(&bytes);
    }
}

/// Text that changes from one stretch to the next: which characters are in it, how much of it is
/// ASCII, and how many errors there are (from none to nothing else). Backends adapt to all three.
#[test]
fn utf8_random_differential_stretches() {
    let alphabets: [&[&str]; 6] = [
        &["é", "ж", "ß", "ي"],
        &["世", "界", "€", "ก"],
        // U+D000..=U+D7FF and U+0800..=U+0FFF have leads with other rules.
        &["퟿", "한", "ࠀ", "\u{FFFD}"],
        &["😀", "🌍", "\u{10FFFF}", "\u{10000}"],
        &["a", "é", "世", "😀"],
        &["a"],
    ];
    let garbage = [0x80, 0x8F, 0x90, 0xBF, 0xC0, 0xC2, 0xE0, 0xE2, 0xED, 0xF0, 0xF1, 0xF4, 0xFF];
    let mut rng = Rng::new(0x0057_E7C4);
    for _ in 0..6_000 {
        let mut bytes = vec![];
        for _ in 0..=rng.below(4) {
            let alphabet = rng.pick(&alphabets);
            let (ascii, errors) =
                (rng.pick(&[0, 8, 15, 16]), rng.pick(&[0, 0, 0, 1, 20, 300, 1000]));
            let max = rng.pick(&[100, 100, 100, 1000]);
            for _ in 0..rng.below(max) {
                if rng.below(1000) < errors {
                    bytes.push(rng.pick(&garbage));
                } else if rng.below(16) < ascii {
                    bytes.push(b'x');
                } else {
                    bytes.extend_from_slice(rng.pick(alphabet).as_bytes());
                }
            }
        }
        check_utf8(&bytes);
    }
}

/// Random UTF-16 with surrogates in every arrangement, at random lengths.
#[test]
fn utf16_random_differential() {
    let units = [0x0061, 0x00E9, 0x4E16, 0xD7FF, 0xE000, 0xFFFF, 0xFFFD, 0x0000];
    let surrogates = [0xD800, 0xD83D, 0xDBFF, 0xDC00, 0xDE00, 0xDFFF];
    let mut rng = Rng::new(0x00C0_FFEE);
    for round in 0..20_000 {
        let len = if round % 10 == 0 { rng.below(3000) } else { rng.below(150) };
        // From "no surrogates" to "almost all surrogates".
        let density = rng.below(5);
        let mut s = Vec::with_capacity(len + 1);
        while s.len() < len {
            match rng.below(16) {
                k if k < density => s.push(rng.pick(&surrogates)),
                k if k < 2 * density => s.extend_from_slice(&[0xD83D, 0xDE00]),
                _ => s.push(rng.pick(&units)),
            }
        }
        check_utf16(&s);
    }
}

/// Text that changes from one stretch to the next: how many pairs are in it, and how many lone
/// surrogates (from none to nothing else). Backends adapt to both.
#[test]
fn utf16_random_differential_stretches() {
    let mut rng = Rng::new(0x0057_E7C4);
    for _ in 0..6_000 {
        let mut s = vec![];
        for _ in 0..=rng.below(4) {
            let (pairs, lone) = (rng.pick(&[0, 1, 8, 16]), rng.pick(&[0, 0, 0, 1, 20, 300, 1000]));
            let max = rng.pick(&[200, 200, 200, 2000]);
            for _ in 0..rng.below(max) {
                if rng.below(1000) < lone {
                    s.push(rng.pick(&[0xD800, 0xDBFF, 0xDC00, 0xDFFF]));
                } else if rng.below(16) < pairs {
                    s.extend_from_slice(&[0xD83D, 0xDE00]);
                } else {
                    s.push(0x61);
                }
            }
        }
        check_utf16(&s);
    }
}

/// The same with stretches that are so long that backends settle on a way to process them, and may
/// not look for another one for tens of thousands of code units.
#[test]
fn utf16_random_differential_long_stretches() {
    let mut rng = Rng::new(0x1046_57E7);
    for _ in 0..40 {
        let mut s = vec![];
        for _ in 0..=rng.below(3) {
            // One of this many code units is a pair, or a lone surrogate.
            let pairs = rng.pick(&[2, 50, 1_000, usize::MAX]);
            let lone = rng.pick(&[20, 200, 2_000, 20_000, usize::MAX]);
            for _ in 0..rng.below(100_000) {
                if rng.below(lone) == 0 {
                    s.push(rng.pick(&[0xD800, 0xDBFF, 0xDC00, 0xDFFF]));
                } else if rng.below(pairs) == 0 {
                    s.extend_from_slice(&[0xD83D, 0xDE00]);
                } else {
                    s.push(0x61);
                }
            }
        }
        check_utf16(&s);
    }
}

/// Every sequence of up to 3 units drawn from the values where the rules change, at
/// offsets across every vector boundary, inside ASCII and inside valid pairs.
#[test]
fn utf16_interesting_sequences() {
    const INTERESTING: [u16; 10] =
        [0x0000, 0x0061, 0xD7FF, 0xD800, 0xDBFF, 0xDC00, 0xDFFF, 0xE000, 0xFFFD, 0xFFFF];
    let mut cases = vec![];
    for &a in &INTERESTING {
        cases.push(vec![a]);
        for &b in &INTERESTING {
            cases.push(vec![a, b]);
            for &c in &INTERESTING {
                cases.push(vec![a, b, c]);
            }
        }
    }
    for case in &cases {
        for offset in
            [0, 1, 6, 7, 8, 9, 14, 15, 16, 17, 31, 32, 33, 34, 63, 64, 65, 66, 127, 128, 129]
        {
            for fill in [[0x61, 0x61], [0xD83D, 0xDE00]] {
                let mut s: Vec<u16> = fill.iter().copied().cycle().take(offset).collect();
                s.extend_from_slice(case);
                check_utf16(&s);
                s.extend(fill.iter().copied().cycle().take(130));
                check_utf16(&s);
            }
        }
    }
}

/// Inputs much larger than any block, with an error at the very end, the very start, and
/// in the middle; and valid input, which must not be copied.
#[test]
fn large_inputs() {
    let text = "The quick brown fox — 敏捷的棕色狐狸 — 🦊 jumps. ".repeat(20_000);
    let bytes = text.as_bytes();
    check_utf8(bytes);
    for at in [0, 1, bytes.len() / 2, bytes.len() - 1] {
        let mut corrupted = bytes.to_vec();
        corrupted[at] = 0xFF;
        check_utf8(&corrupted);
    }

    let units: Vec<u16> = text.encode_utf16().collect();
    check_utf16(&units);
    for at in [0, 1, units.len() / 2, units.len() - 1] {
        let mut corrupted = units.clone();
        corrupted[at] = 0xDC00;
        check_utf16(&corrupted);
        corrupted[at] = 0xD800;
        check_utf16(&corrupted);
    }
}
