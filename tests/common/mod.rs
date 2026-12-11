//! Reference implementations and helpers shared by the integration tests.
#![allow(dead_code, unreachable_pub)]

use rogue_unit::__private::{self, Backend};

/// ECMA-262 `String.prototype.toWellFormed`, transcribed literally from the spec:
///
/// ```text
/// 1. Let k be 0. Repeat, while k < strLen:
///    a. Let cp be CodePointAt(S, k).
///    b. If cp.[[IsUnpairedSurrogate]] is true, append 0xFFFD.
///    c. Else, append UTF16EncodeCodePoint(cp.[[CodePoint]]).
///    d. Set k to k + cp.[[CodeUnitCount]].
/// ```
pub fn spec_to_well_formed(s: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(s.len());
    let mut k = 0;
    while k < s.len() {
        let (unpaired, count) = code_point_at(s, k);
        if unpaired {
            out.push(0xFFFD);
        } else {
            out.extend_from_slice(&s[k..k + count]);
        }
        k += count;
    }
    out
}

/// ECMA-262 `String.prototype.isWellFormed` via `IsStringWellFormedUnicode`.
pub fn spec_first_lone(s: &[u16]) -> Option<usize> {
    let mut k = 0;
    while k < s.len() {
        let (unpaired, count) = code_point_at(s, k);
        if unpaired {
            return Some(k);
        }
        k += count;
    }
    None
}

/// ECMA-262 `CodePointAt(string, position)`: (`[[IsUnpairedSurrogate]]`, `[[CodeUnitCount]]`).
fn code_point_at(s: &[u16], position: usize) -> (bool, usize) {
    let first = s[position];
    let is_leading = (0xD800..=0xDBFF).contains(&first);
    let is_trailing = (0xDC00..=0xDFFF).contains(&first);
    if !is_leading && !is_trailing {
        return (false, 1);
    }
    if is_trailing || position + 1 == s.len() {
        return (true, 1);
    }
    let second = s[position + 1];
    if !(0xDC00..=0xDFFF).contains(&second) {
        return (true, 1);
    }
    (false, 2)
}

/// Every backend this machine can run, with the public API's dispatcher first.
pub fn backends() -> Vec<&'static Backend> {
    static PUBLIC: Backend = Backend {
        name: "public",
        utf8_is_valid: rogue_unit::utf8::is_valid,
        utf16_find_lone: rogue_unit::utf16::first_lone_surrogate,
        utf16_to_well_formed_into: rogue_unit::utf16::to_well_formed_into,
        utf16_to_well_formed_in_place: |s| {
            rogue_unit::utf16::to_well_formed_in_place(s);
        },
    };
    let mut all = vec![&PUBLIC];
    all.extend(__private::available());
    all
}

/// Check every UTF-8 function of every backend against `core::str` on `bytes`.
pub fn check_utf8(bytes: &[u8]) {
    let expected = std::str::from_utf8(bytes);
    for backend in backends() {
        assert_eq!(
            (backend.utf8_is_valid)(bytes),
            expected.is_ok(),
            "{}: utf8_is_valid({bytes:02X?})",
            backend.name
        );
    }
    let actual = rogue_unit::utf8::validate(bytes);
    match (&expected, &actual) {
        (Ok(e), Ok(a)) => assert_eq!(e.as_ptr(), a.as_ptr(), "validate must not copy"),
        (Err(e), Err(a)) => {
            assert_eq!(a.valid_up_to(), e.valid_up_to(), "valid_up_to for {bytes:02X?}");
            assert_eq!(a.error_len(), e.error_len(), "error_len for {bytes:02X?}");
        }
        _ => panic!("validate({bytes:02X?}) = {actual:?}, std says {expected:?}"),
    }
    assert_eq!(
        rogue_unit::utf8::to_well_formed(bytes),
        String::from_utf8_lossy(bytes),
        "to_well_formed({bytes:02X?})"
    );
}

/// Check every UTF-16 function of every backend against the spec transcription on `s`.
pub fn check_utf16(s: &[u16]) {
    let expected_lone = spec_first_lone(s);
    let expected = spec_to_well_formed(s);
    for backend in backends() {
        assert_eq!(
            (backend.utf16_find_lone)(s),
            expected_lone,
            "{}: find_lone({s:04X?})",
            backend.name
        );
        let mut out = vec![0x1234; s.len()];
        (backend.utf16_to_well_formed_into)(s, &mut out);
        assert_eq!(out, expected, "{}: to_well_formed_into({s:04X?})", backend.name);
        let mut in_place = s.to_vec();
        (backend.utf16_to_well_formed_in_place)(&mut in_place);
        assert_eq!(in_place, expected, "{}: to_well_formed_in_place({s:04X?})", backend.name);
    }
    assert_eq!(rogue_unit::utf16::is_well_formed(s), expected_lone.is_none());
    let cow = rogue_unit::utf16::to_well_formed(s);
    assert_eq!(*cow, *expected, "to_well_formed({s:04X?})");
    if expected_lone.is_none() {
        assert!(matches!(cow, std::borrow::Cow::Borrowed(b) if b.as_ptr() == s.as_ptr()));
    }
}

/// A small, fast, deterministic PRNG (xorshift64*), so failures are reproducible.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    pub fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
}
