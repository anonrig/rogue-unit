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
        utf8_validate: |bytes| rogue_unit::utf8::validate(bytes).map(|_| ()),
        #[cfg(feature = "alloc")]
        utf8_to_well_formed_into: |bytes, out| {
            let mut string = String::from_utf8(std::mem::take(out)).unwrap();
            rogue_unit::utf8::to_well_formed_into(bytes, &mut string);
            *out = string.into_bytes();
        },
        utf16_find_lone: rogue_unit::utf16::first_lone_surrogate,
        utf16_to_well_formed_into: rogue_unit::utf16::to_well_formed_into,
        utf16_to_well_formed_in_place: |s| {
            rogue_unit::utf16::to_well_formed_in_place(s);
        },
        utf16_swapped_find_lone: |bytes| {
            let lone = if cfg!(target_endian = "little") {
                rogue_unit::utf16::first_lone_surrogate_be_bytes(bytes)
            } else {
                rogue_unit::utf16::first_lone_surrogate_le_bytes(bytes)
            };
            lone.map(|offset| offset / 2)
        },
        utf16_swapped_to_well_formed_into: if cfg!(target_endian = "little") {
            rogue_unit::utf16::to_well_formed_be_bytes_into
        } else {
            rogue_unit::utf16::to_well_formed_le_bytes_into
        },
        utf16_swapped_to_well_formed_in_place: |bytes| {
            if cfg!(target_endian = "little") {
                rogue_unit::utf16::to_well_formed_be_bytes_in_place(bytes);
            } else {
                rogue_unit::utf16::to_well_formed_le_bytes_in_place(bytes);
            }
        },
    };
    let mut all = vec![&PUBLIC];
    #[cfg(feature = "alloc")]
    all.extend(__private::available());
    #[cfg(not(feature = "alloc"))]
    all.push(&__private::SCALAR);
    all
}

/// Check every UTF-8 function of every backend against `core::str` on `bytes`.
pub fn check_utf8(bytes: &[u8]) {
    let expected = std::str::from_utf8(bytes);
    #[cfg(feature = "alloc")]
    let expected_lossy = [b"pfx:", String::from_utf8_lossy(bytes).as_bytes()].concat();
    for backend in backends() {
        let name = backend.name;
        assert_eq!(
            (backend.utf8_is_valid)(bytes),
            expected.is_ok(),
            "{name}: utf8_is_valid({bytes:02X?})"
        );
        assert_eq!(
            (backend.utf8_validate)(bytes).map_err(|e| (e.valid_up_to(), e.error_len())),
            expected.map(|_| ()).map_err(|e| (e.valid_up_to(), e.error_len())),
            "{name}: utf8_validate({bytes:02X?})"
        );
        #[cfg(feature = "alloc")]
        {
            let mut out = b"pfx:".to_vec();
            (backend.utf8_to_well_formed_into)(bytes, &mut out);
            assert_eq!(out, expected_lossy, "{name}: utf8_to_well_formed_into({bytes:02X?})");
        }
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
    let mut mut_copy = bytes.to_vec();
    match (&expected, rogue_unit::utf8::validate_mut(&mut mut_copy)) {
        (Ok(e), Ok(a)) => assert_eq!(a, *e, "validate_mut({bytes:02X?})"),
        (Err(e), Err(a)) => {
            assert_eq!(a.valid_up_to(), e.valid_up_to(), "validate_mut valid_up_to({bytes:02X?})");
            assert_eq!(a.error_len(), e.error_len(), "validate_mut error_len({bytes:02X?})");
        }
        _ => panic!("validate_mut disagreed with std on {bytes:02X?}"),
    }
    let std_chunks: Vec<(&str, &[u8])> =
        bytes.utf8_chunks().map(|c| (c.valid(), c.invalid())).collect();
    let our_chunks: Vec<(&str, &[u8])> =
        rogue_unit::utf8::chunks(bytes).map(|c| (c.valid(), c.invalid())).collect();
    assert_eq!(our_chunks, std_chunks, "utf8::chunks({bytes:02X?})");
    #[cfg(feature = "alloc")]
    {
        let lossy = String::from_utf8_lossy(bytes);
        assert_eq!(rogue_unit::utf8::to_well_formed(bytes), lossy, "to_well_formed({bytes:02X?})");
        let mut into = String::from("pfx:");
        rogue_unit::utf8::to_well_formed_into(bytes, &mut into);
        assert_eq!(into, format!("pfx:{lossy}"), "to_well_formed_into({bytes:02X?})");
        match (&expected, rogue_unit::utf8::validate_owned(bytes.to_vec())) {
            (Ok(e), Ok(a)) => assert_eq!(a, *e, "validate_owned({bytes:02X?})"),
            (Err(e), Err(a)) => {
                assert_eq!(a.utf8_error().valid_up_to(), e.valid_up_to());
                assert_eq!(a.utf8_error().error_len(), e.error_len());
                assert_eq!(a.into_bytes(), bytes);
            }
            _ => panic!("validate_owned disagreed with std on {bytes:02X?}"),
        }
    }
}

/// Check every UTF-16 function of every backend against the spec transcription on `s`,
/// including UTF-16LE and UTF-16BE byte-slice APIs (both aligned and 1-byte misaligned).
pub fn check_utf16(s: &[u16]) {
    let expected_lone = spec_first_lone(s);
    let expected = spec_to_well_formed(s);
    check_utf16_swapped(s, expected_lone, &expected);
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
    #[cfg(feature = "alloc")]
    {
        let cow = rogue_unit::utf16::to_well_formed(s);
        assert_eq!(*cow, *expected, "to_well_formed({s:04X?})");
        if expected_lone.is_none() {
            assert!(matches!(cow, std::borrow::Cow::Borrowed(b) if b.as_ptr() == s.as_ptr()));
        }
    }

    // Also test UTF-16LE and UTF-16BE byte-slice APIs at both even (aligned) and odd
    // (1-byte misaligned) addresses.
    let expected_byte_lone = expected_lone.map(|i| i * 2);
    let mut le_buf = Vec::with_capacity(s.len() * 2 + 1);
    le_buf.push(0xAA);
    for &u in s {
        le_buf.extend_from_slice(&u.to_le_bytes());
    }
    let mut exp_le = Vec::with_capacity(expected.len() * 2);
    for &u in &expected {
        exp_le.extend_from_slice(&u.to_le_bytes());
    }
    let le_unaligned = &le_buf[1..];
    assert_eq!(rogue_unit::utf16::is_well_formed_le_bytes(le_unaligned), expected_lone.is_none());
    assert_eq!(rogue_unit::utf16::first_lone_surrogate_le_bytes(le_unaligned), expected_byte_lone);
    let mut le_out = vec![0x55; le_unaligned.len()];
    rogue_unit::utf16::to_well_formed_le_bytes_into(le_unaligned, &mut le_out);
    assert_eq!(le_out, exp_le);
    let mut le_ip = le_buf.clone();
    assert_eq!(
        rogue_unit::utf16::to_well_formed_le_bytes_in_place(&mut le_ip[1..]),
        expected_lone.is_some()
    );
    assert_eq!(&le_ip[1..], exp_le.as_slice());
    #[cfg(feature = "alloc")]
    {
        let le_cow = rogue_unit::utf16::to_well_formed_le_bytes(le_unaligned);
        assert_eq!(*le_cow, *exp_le);
        if expected_lone.is_none() {
            assert!(
                matches!(le_cow, std::borrow::Cow::Borrowed(b) if b.as_ptr() == le_unaligned.as_ptr())
            );
        }
    }

    let mut be_buf = Vec::with_capacity(s.len() * 2 + 1);
    be_buf.push(0xBB);
    for &u in s {
        be_buf.extend_from_slice(&u.to_be_bytes());
    }
    let mut exp_be = Vec::with_capacity(expected.len() * 2);
    for &u in &expected {
        exp_be.extend_from_slice(&u.to_be_bytes());
    }
    let be_unaligned = &be_buf[1..];
    assert_eq!(rogue_unit::utf16::is_well_formed_be_bytes(be_unaligned), expected_lone.is_none());
    assert_eq!(rogue_unit::utf16::first_lone_surrogate_be_bytes(be_unaligned), expected_byte_lone);
    let mut be_out = vec![0x66; be_unaligned.len()];
    rogue_unit::utf16::to_well_formed_be_bytes_into(be_unaligned, &mut be_out);
    assert_eq!(be_out, exp_be);
    let mut be_ip = be_buf.clone();
    assert_eq!(
        rogue_unit::utf16::to_well_formed_be_bytes_in_place(&mut be_ip[1..]),
        expected_lone.is_some()
    );
    assert_eq!(&be_ip[1..], exp_be.as_slice());
    #[cfg(feature = "alloc")]
    {
        let be_cow = rogue_unit::utf16::to_well_formed_be_bytes(be_unaligned);
        assert_eq!(*be_cow, *exp_be);
        if expected_lone.is_none() {
            assert!(
                matches!(be_cow, std::borrow::Cow::Borrowed(b) if b.as_ptr() == be_unaligned.as_ptr())
            );
        }
    }
}

/// Check every backend on `s` in the other byte order, starting at an odd address.
fn check_utf16_swapped(s: &[u16], expected_lone: Option<usize>, expected: &[u16]) {
    let swapped = |s: &[u16]| -> Vec<u8> {
        std::iter::once(0xD8).chain(s.iter().flat_map(|u| u.swap_bytes().to_ne_bytes())).collect()
    };
    let (input, expected) = (swapped(s), swapped(expected));
    for backend in backends() {
        let name = backend.name;
        assert_eq!(
            (backend.utf16_swapped_find_lone)(&input[1..]),
            expected_lone,
            "{name}: swapped find_lone({s:04X?})"
        );
        let mut out = vec![0xD8; input.len()];
        (backend.utf16_swapped_to_well_formed_into)(&input[1..], &mut out[1..]);
        assert_eq!(out, expected, "{name}: swapped to_well_formed_into({s:04X?})");
        let mut in_place = input.clone();
        (backend.utf16_swapped_to_well_formed_in_place)(&mut in_place[1..]);
        assert_eq!(in_place, expected, "{name}: swapped in_place({s:04X?})");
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
