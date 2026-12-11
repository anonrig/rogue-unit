//! Differential fuzzing of `isWellFormed` / `toWellFormed` against `char::decode_utf16`,
//! on every backend this CPU can run, for all three output modes (copy, in place, `Cow`).
#![no_main]

use libfuzzer_sys::fuzz_target;

/// Reference: decode with the standard library and re-encode, replacing errors with U+FFFD.
/// Each unpaired surrogate is exactly one error, so this is `toWellFormed`.
fn reference(s: &[u16]) -> (Option<usize>, Vec<u16>) {
    let mut first_error = None;
    let mut out = Vec::with_capacity(s.len());
    let mut at = 0;
    for decoded in char::decode_utf16(s.iter().copied()) {
        match decoded {
            Ok(c) => {
                let mut buf = [0; 2];
                out.extend_from_slice(c.encode_utf16(&mut buf));
                at += c.len_utf16();
            }
            Err(_) => {
                first_error.get_or_insert(at);
                out.push(0xFFFD);
                at += 1;
            }
        }
    }
    (first_error, out)
}

fuzz_target!(|bytes: &[u8]| {
    // Fuzzer bytes become code units. Bias toward surrogates: if the first byte is odd,
    // map each unit's top bits into 0xD800..=0xDFFF half of the time.
    let bias = bytes.first().is_some_and(|b| b & 1 == 1);
    let s: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|pair| {
            let unit = u16::from_le_bytes([pair[0], pair[1]]);
            if bias && unit & 0x0100 != 0 { 0xD800 | (unit & 0x07FF) } else { unit }
        })
        .collect();

    let (first_lone, expected) = reference(&s);
    for backend in rogue_unit::__private::available() {
        assert_eq!((backend.utf16_find_lone)(&s), first_lone, "backend {}", backend.name);
        let mut out = vec![0; s.len()];
        (backend.utf16_to_well_formed_into)(&s, &mut out);
        assert_eq!(out, expected, "backend {}", backend.name);
        let mut in_place = s.clone();
        (backend.utf16_to_well_formed_in_place)(&mut in_place);
        assert_eq!(in_place, expected, "backend {}", backend.name);
    }
    assert_eq!(rogue_unit::utf16::is_well_formed(&s), first_lone.is_none());
    assert_eq!(*rogue_unit::utf16::to_well_formed(&s), *expected);
});
