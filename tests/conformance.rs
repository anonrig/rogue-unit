//! Conformance cases from web-platform-tests (`encoding/`) and test262
//! (`built-ins/String/prototype/{isWellFormed,toWellFormed}`).
//!
//! Every case is checked on every backend, both on its own and embedded at many offsets
//! in longer ASCII and non-ASCII text, so that it also crosses SIMD block boundaries.

mod common;

use common::{check_utf8, check_utf16};
#[cfg(feature = "alloc")]
use std::borrow::Cow;

/// Surround `case` with `pre` and `post` filler units of `fill`.
fn embed<T: Copy>(fill: &[T], pre: usize, case: &[T], post: usize) -> Vec<T> {
    let mut v: Vec<T> = fill.iter().copied().cycle().take(pre).collect();
    v.extend_from_slice(case);
    v.extend(fill.iter().copied().cycle().take(post));
    v
}

/// Run `check` on `case` at offsets that put it across every vector and block boundary
/// of every backend (vectors of 8, 16, 32 and 64 units, blocks of 32 to 256).
fn at_every_offset<T: Copy>(fillers: &[&[T]], case: &[T], check: impl Fn(&[T])) {
    check(case);
    for fill in fillers {
        for pre in (0..=140).chain(250..=262) {
            for post in [0, 1, 2, 3, 70, 260] {
                check(&embed(fill, pre, case, post));
            }
        }
    }
}

fn utf8_at_every_offset(case: &[u8]) {
    // ASCII filler takes the fast path; "é" (2 bytes) filler takes the full check.
    at_every_offset(&[b"a", "é".as_bytes(), "€".as_bytes()], case, check_utf8);
}

fn utf16_at_every_offset(case: &[u16]) {
    let pair: Vec<u16> = "😀".encode_utf16().collect();
    at_every_offset(&[&[0x61], &[0x4E16], &pair], case, check_utf16);
}

/// `encoding/textdecoder-fatal.any.js`: each input must be rejected by a fatal decoder.
#[test]
fn wpt_textdecoder_fatal_utf8() {
    let bad: &[(&[u8], &str)] = &[
        (&[0xFF], "invalid code"),
        (&[0xC0], "ends early"),
        (&[0xE0], "ends early 2"),
        (&[0xC0, 0x00], "invalid trail"),
        (&[0xC0, 0xC0], "invalid trail 2"),
        (&[0xE0, 0x00], "invalid trail 3"),
        (&[0xE0, 0xC0], "invalid trail 4"),
        (&[0xE0, 0x80, 0x00], "invalid trail 5"),
        (&[0xE0, 0x80, 0xC0], "invalid trail 6"),
        (&[0xFC, 0x80, 0x80, 0x80, 0x80, 0x80], "> 0x10FFFF"),
        (&[0xFE, 0x80, 0x80, 0x80, 0x80, 0x80], "obsolete lead byte"),
        // Overlong encodings
        (&[0xC0, 0x80], "overlong U+0000 - 2 bytes"),
        (&[0xE0, 0x80, 0x80], "overlong U+0000 - 3 bytes"),
        (&[0xF0, 0x80, 0x80, 0x80], "overlong U+0000 - 4 bytes"),
        (&[0xF8, 0x80, 0x80, 0x80, 0x80], "overlong U+0000 - 5 bytes"),
        (&[0xFC, 0x80, 0x80, 0x80, 0x80, 0x80], "overlong U+0000 - 6 bytes"),
        (&[0xC1, 0xBF], "overlong U+007F - 2 bytes"),
        (&[0xE0, 0x81, 0xBF], "overlong U+007F - 3 bytes"),
        (&[0xF0, 0x80, 0x81, 0xBF], "overlong U+007F - 4 bytes"),
        (&[0xF8, 0x80, 0x80, 0x81, 0xBF], "overlong U+007F - 5 bytes"),
        (&[0xFC, 0x80, 0x80, 0x80, 0x81, 0xBF], "overlong U+007F - 6 bytes"),
        (&[0xE0, 0x9F, 0xBF], "overlong U+07FF - 3 bytes"),
        (&[0xF0, 0x80, 0x9F, 0xBF], "overlong U+07FF - 4 bytes"),
        (&[0xF8, 0x80, 0x80, 0x9F, 0xBF], "overlong U+07FF - 5 bytes"),
        (&[0xFC, 0x80, 0x80, 0x80, 0x9F, 0xBF], "overlong U+07FF - 6 bytes"),
        (&[0xF0, 0x8F, 0xBF, 0xBF], "overlong U+FFFF - 4 bytes"),
        (&[0xF8, 0x80, 0x8F, 0xBF, 0xBF], "overlong U+FFFF - 5 bytes"),
        (&[0xFC, 0x80, 0x80, 0x8F, 0xBF, 0xBF], "overlong U+FFFF - 6 bytes"),
        (&[0xF8, 0x84, 0x8F, 0xBF, 0xBF], "overlong U+10FFFF - 5 bytes"),
        (&[0xFC, 0x80, 0x84, 0x8F, 0xBF, 0xBF], "overlong U+10FFFF - 6 bytes"),
        // UTF-16 surrogates encoded as code points in UTF-8
        (&[0xED, 0xA0, 0x80], "lead surrogate"),
        (&[0xED, 0xB0, 0x80], "trail surrogate"),
        (&[0xED, 0xA0, 0x80, 0xED, 0xB0, 0x80], "surrogate pair"),
    ];
    for &(input, name) in bad {
        assert!(!rogue_unit::utf8::is_valid(input), "fatal: {name}");
        assert!(rogue_unit::utf8::validate(input).is_err(), "fatal: {name}");
        utf8_at_every_offset(input);
    }
}

/// `encoding/textdecoder-fatal.any.js`: "Error seen with fatal does not prevent future
/// decodes" — `[226, 153, 165]` is "♥", and its first two bytes are an incomplete sequence.
#[test]
fn wpt_textdecoder_fatal_heart() {
    let bytes = [226, 153, 165];
    assert_eq!(rogue_unit::utf8::validate(&bytes), Ok("♥"));
    let error = rogue_unit::utf8::validate(&bytes[..2]).unwrap_err();
    assert_eq!((error.valid_up_to(), error.error_len()), (0, None));
    assert_eq!(rogue_unit::utf8::validate(&bytes), Ok("♥"));
}

/// `encoding/textdecoder-eof.any.js`: "`TextDecoder` end-of-queue handling".
/// These pin down how many U+FFFD each invalid sequence becomes (maximal subparts).
#[test]
fn wpt_textdecoder_eof() {
    let cases: &[(&[u8], &str)] = &[
        // Truncated sequences
        (&[0xF0], "\u{FFFD}"),
        (&[0xF0, 0x9F], "\u{FFFD}"),
        (&[0xF0, 0x9F, 0x92], "\u{FFFD}"),
        // Errors near end-of-queue
        (&[0xF0, 0x9F, 0x41], "\u{FFFD}A"),
        (&[0xF0, 0x41, 0x42], "\u{FFFD}AB"),
        (&[0xF0, 0x41, 0xF0], "\u{FFFD}A\u{FFFD}"),
        (&[0xF0, 0x8F, 0x92], "\u{FFFD}\u{FFFD}\u{FFFD}"),
    ];
    for &(input, expected) in cases {
        #[cfg(feature = "alloc")]
        {
            assert_eq!(rogue_unit::utf8::to_well_formed(input), expected, "{input:02X?}");
            // With a valid prefix and suffix, which must be kept as is.
            let mut long = "x".repeat(100).into_bytes();
            long.extend_from_slice(input);
            assert_eq!(rogue_unit::utf8::to_well_formed(&long), "x".repeat(100) + expected);
        }
        let _ = expected;
        utf8_at_every_offset(input);
    }
}

/// `encoding/textdecoder-utf16-surrogates.any.js`: lone surrogates decode to U+FFFD.
/// The inputs are UTF-16LE bytes; here they are the code units those bytes encode.
#[test]
fn wpt_textdecoder_utf16_surrogates() {
    let cases: &[(&[u16], &[u16], &str)] = &[
        (&[0xD800], &[0xFFFD], "lone surrogate lead"),
        (&[0xDC00], &[0xFFFD], "lone surrogate trail"),
        (&[0xD800, 0x0000], &[0xFFFD, 0x0000], "unmatched surrogate lead"),
        (&[0xDC00, 0x0000], &[0xFFFD, 0x0000], "unmatched surrogate trail"),
        (&[0xDC00, 0xD800], &[0xFFFD, 0xFFFD], "swapped surrogate pair"),
    ];
    for &(input, expected, name) in cases {
        assert!(!rogue_unit::utf16::is_well_formed(input), "fatal: {name}");
        #[cfg(feature = "alloc")]
        assert_eq!(*rogue_unit::utf16::to_well_formed(input), *expected, "{name}");
        let mut out = vec![0; input.len()];
        rogue_unit::utf16::to_well_formed_into(input, &mut out);
        assert_eq!(out, expected, "{name}");
        utf16_at_every_offset(input);
    }
}

/// `encoding/textencoder-utf16-surrogates.any.js` and `encoding/api-surrogates-utf8.any.js`:
/// a string is converted to a `USVString` (lone surrogates become U+FFFD) before encoding
/// as UTF-8, which is `toWellFormed` followed by a UTF-16 to UTF-8 conversion.
#[test]
fn wpt_usvstring_surrogates() {
    let cases: &[(&[u16], &[u8], &str)] = &[
        (&[0x61, 0x62, 0x63, 0x31, 0x32, 0x33], b"abc123", "Sanity check"),
        (&[0xD800], &[0xEF, 0xBF, 0xBD], "Surrogate half (low) / lone surrogate lead"),
        (&[0xDC00], &[0xEF, 0xBF, 0xBD], "Surrogate half (high) / lone surrogate trail"),
        (&[0xD800, 0x0000], &[0xEF, 0xBF, 0xBD, 0x00], "unmatched surrogate lead"),
        (&[0xDC00, 0x0000], &[0xEF, 0xBF, 0xBD, 0x00], "unmatched surrogate trail"),
        (
            &[0x61, 0x62, 0x63, 0xD800, 0x31, 0x32, 0x33],
            &[0x61, 0x62, 0x63, 0xEF, 0xBF, 0xBD, 0x31, 0x32, 0x33],
            "Surrogate half (low), in a string",
        ),
        (
            &[0x61, 0x62, 0x63, 0xDC00, 0x31, 0x32, 0x33],
            &[0x61, 0x62, 0x63, 0xEF, 0xBF, 0xBD, 0x31, 0x32, 0x33],
            "Surrogate half (high), in a string",
        ),
        (&[0xDC00, 0xD800], &[0xEF, 0xBF, 0xBD, 0xEF, 0xBF, 0xBD], "Wrong order / swapped pair"),
        (&[0xD834, 0xDD1E], &[0xF0, 0x9D, 0x84, 0x9E], "properly encoded MUSICAL SYMBOL G CLEF"),
    ];
    for &(input, expected_utf8, name) in cases {
        let mut well_formed = vec![0; input.len()];
        rogue_unit::utf16::to_well_formed_into(input, &mut well_formed);
        #[cfg(feature = "alloc")]
        assert_eq!(*rogue_unit::utf16::to_well_formed(input), well_formed, "{name}");
        let utf8 = String::from_utf16(&well_formed).expect("toWellFormed output must be valid");
        assert_eq!(utf8.as_bytes(), expected_utf8, "{name}");
        assert!(rogue_unit::utf8::is_valid(expected_utf8));
        utf16_at_every_offset(input);
    }
}

/// Valid boundary code points: every one must be accepted, at every offset.
#[test]
fn utf8_valid_boundaries() {
    for c in [
        '\u{0}',
        '\u{7F}',
        '\u{80}',
        '\u{7FF}',
        '\u{800}',
        '\u{FFF}',
        '\u{1000}',
        '\u{D7FF}',
        '\u{E000}',
        '\u{FFFD}',
        '\u{FFFF}',
        '\u{10000}',
        '\u{3FFFF}',
        '\u{40000}',
        '\u{FFFFF}',
        '\u{100000}',
        '\u{10FFFF}',
    ] {
        let mut buf = [0; 4];
        let bytes = c.encode_utf8(&mut buf).as_bytes();
        assert!(rogue_unit::utf8::is_valid(bytes), "U+{:04X}", c as u32);
        #[cfg(feature = "alloc")]
        {
            let s = rogue_unit::utf8::to_well_formed(bytes);
            assert!(matches!(s, Cow::Borrowed(b) if b.as_ptr() == bytes.as_ptr()));
        }
        utf8_at_every_offset(bytes);
    }
}

/// Invalid sequences just past the boundaries (beyond what the WPT list covers).
#[test]
fn utf8_invalid_boundaries() {
    let bad: &[&[u8]] = &[
        &[0x80],                         // lone continuation
        &[0xBF],                         // lone continuation
        &[0xC2],                         // truncated 2-byte
        &[0xE0, 0xA0],                   // truncated 3-byte
        &[0xF0, 0x90, 0x80],             // truncated 4-byte
        &[0xF4, 0x90, 0x80, 0x80],       // U+110000
        &[0xF5, 0x80, 0x80, 0x80],       // lead byte above F4
        &[0xF7, 0xBF, 0xBF, 0xBF],       // 0x1FFFFF
        &[0xED, 0xBF, 0xBF],             // U+DFFF
        &[0xC2, 0xC2],                   // two leads
        &[0xE1, 0x80, 0x80, 0x80],       // extra continuation
        &[0x41, 0x80, 0x41],             // continuation after ASCII
        &[0xF0, 0x90, 0x80, 0x80, 0x80], // extra continuation after a 4-byte sequence
    ];
    for &input in bad {
        assert!(!rogue_unit::utf8::is_valid(input), "{input:02X?}");
        utf8_at_every_offset(input);
    }
}

/// test262 `built-ins/String/prototype/toWellFormed/to-well-formed.js` and
/// `isWellFormed/returns-boolean.js`, plus the cases ECMA-262's `CodePointAt` distinguishes.
#[test]
fn test262_to_well_formed() {
    let s = |s: &str| s.encode_utf16().collect::<Vec<u16>>();
    let cases: Vec<(Vec<u16>, Vec<u16>)> = vec![
        (s("a"), s("a")),
        (s("abc"), s("abc")),
        (s("a\u{1F4A9}c"), s("a\u{1F4A9}c")),
        (vec![0x61, 0xD83D, 0xDCA9, 0x63], vec![0x61, 0xD83D, 0xDCA9, 0x63]),
        (vec![0xD83D], vec![0xFFFD]),
        (vec![0xDCA9], vec![0xFFFD]),
        (vec![0x61, 0xD83D], vec![0x61, 0xFFFD]),
        (vec![0xD83D, 0x61], vec![0xFFFD, 0x61]),
        (vec![0x61, 0xDCA9], vec![0x61, 0xFFFD]),
        (vec![0xDCA9, 0x61], vec![0xFFFD, 0x61]),
        (vec![0x61, 0xD83D, 0x62], vec![0x61, 0xFFFD, 0x62]),
        (vec![0x61, 0xDCA9, 0x62], vec![0x61, 0xFFFD, 0x62]),
        (vec![0xD83D, 0xD83D], vec![0xFFFD, 0xFFFD]),
        (vec![0xDCA9, 0xDCA9], vec![0xFFFD, 0xFFFD]),
        (vec![0xDCA9, 0xD83D], vec![0xFFFD, 0xFFFD]),
        (vec![0xD83D, 0xD83D, 0xDCA9], vec![0xFFFD, 0xD83D, 0xDCA9]),
        (vec![0xD83D, 0xDCA9, 0xDCA9], vec![0xD83D, 0xDCA9, 0xFFFD]),
        (vec![0xDBFF, 0xDFFF], vec![0xDBFF, 0xDFFF]), // U+10FFFF
        (vec![0xD800, 0xDC00], vec![0xD800, 0xDC00]), // U+10000
        (vec![0xD7FF, 0xE000], vec![0xD7FF, 0xE000]), // just outside the surrogate range
        (vec![], vec![]),
    ];
    for (input, expected) in cases {
        assert_eq!(rogue_unit::utf16::is_well_formed(&input), input == expected);
        let mut out = vec![0; input.len()];
        rogue_unit::utf16::to_well_formed_into(&input, &mut out);
        assert_eq!(out, expected, "toWellFormed({input:04X?})");
        #[cfg(feature = "alloc")]
        {
            let well_formed = rogue_unit::utf16::to_well_formed(&input);
            assert_eq!(*well_formed, *expected, "toWellFormed({input:04X?})");
            assert_eq!(matches!(well_formed, Cow::Borrowed(_)), input == expected, "zero-copy");
        }
        utf16_at_every_offset(&input);
    }
}

/// UTF-16LE and UTF-16BE byte-slice edge cases: odd lengths, unaligned addresses, and
/// non-native byte order across SIMD block boundaries.
#[test]
fn utf16_bytes_odd_and_unaligned() {
    // Odd lengths are always ill-formed with the trailing byte reported if the prefix is valid.
    for len in [1usize, 3, 5, 31, 33, 129, 257] {
        let valid_ascii = vec![0x61u8; len];
        assert!(!rogue_unit::utf16::is_well_formed_le_bytes(&valid_ascii));
        assert!(!rogue_unit::utf16::is_well_formed_be_bytes(&valid_ascii));
        assert_eq!(rogue_unit::utf16::first_lone_surrogate_le_bytes(&valid_ascii), Some(len - 1));
        assert_eq!(rogue_unit::utf16::first_lone_surrogate_be_bytes(&valid_ascii), Some(len - 1));
    }

    // A lone surrogate before an odd trailing byte must report the lone surrogate first.
    let le_lone_then_odd = [0x61, 0x00, 0x00, 0xD8, 0x62];
    assert_eq!(rogue_unit::utf16::first_lone_surrogate_le_bytes(&le_lone_then_odd), Some(2));
    let be_lone_then_odd = [0x00, 0x61, 0xD8, 0x00, 0x62];
    assert_eq!(rogue_unit::utf16::first_lone_surrogate_be_bytes(&be_lone_then_odd), Some(2));

    // Aligned and misaligned valid/invalid UTF-16LE & UTF-16BE buffers spanning > 512 bytes.
    let text = "Hello — 世界 — 😀🎉🚀 — Zürich\n".repeat(40);
    let units: Vec<u16> = text.encode_utf16().collect();
    let mut le = Vec::with_capacity(units.len() * 2 + 1);
    let mut be = Vec::with_capacity(units.len() * 2 + 1);
    le.push(0xFF);
    be.push(0xFF);
    for &u in &units {
        le.extend_from_slice(&u.to_le_bytes());
        be.extend_from_slice(&u.to_be_bytes());
    }
    assert!(rogue_unit::utf16::is_well_formed_le_bytes(&le[1..]));
    assert!(rogue_unit::utf16::is_well_formed_be_bytes(&be[1..]));
    // Aligned slices too.
    let le_aligned: Vec<u8> = units.iter().flat_map(|u| u.to_le_bytes()).collect();
    let be_aligned: Vec<u8> = units.iter().flat_map(|u| u.to_be_bytes()).collect();
    assert!(rogue_unit::utf16::is_well_formed_le_bytes(&le_aligned));
    assert!(rogue_unit::utf16::is_well_formed_be_bytes(&be_aligned));
    // Injecting a lone surrogate at every boundary in pure BMP + paired-emoji text reports
    // the exact byte offset (using a BMP filler around `unit_pos` so we don't split a pair).
    let bmp_units: Vec<u16> =
        "Hello — 世界 — Zürich — 0123456789\n".repeat(40).encode_utf16().collect();
    let bmp_le: Vec<u8> = bmp_units.iter().flat_map(|u| u.to_le_bytes()).collect();
    let bmp_be: Vec<u8> = bmp_units.iter().flat_map(|u| u.to_be_bytes()).collect();
    for unit_pos in [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, bmp_units.len() - 1] {
        let mut le_bad = bmp_le.clone();
        le_bad[unit_pos * 2] = 0x00;
        le_bad[unit_pos * 2 + 1] = 0xD8;
        assert_eq!(
            rogue_unit::utf16::first_lone_surrogate_le_bytes(&le_bad),
            Some(unit_pos * 2),
            "LE lone at unit {unit_pos}"
        );
        let mut be_bad = bmp_be.clone();
        be_bad[unit_pos * 2] = 0xD8;
        be_bad[unit_pos * 2 + 1] = 0x00;
        assert_eq!(
            rogue_unit::utf16::first_lone_surrogate_be_bytes(&be_bad),
            Some(unit_pos * 2),
            "BE lone at unit {unit_pos}"
        );
        assert!(rogue_unit::utf16::to_well_formed_be_bytes_in_place(&mut be_bad));
        assert!(rogue_unit::utf16::is_well_formed_be_bytes(&be_bad));
        assert_eq!(&be_bad[unit_pos * 2..unit_pos * 2 + 2], &[0xFF, 0xFD]);
    }
}
