//! Differential fuzzing of UTF-8 validation, the exact error and the lossy conversion against the
//! standard library, on every backend this CPU can run.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|bytes: &[u8]| {
    let expected = std::str::from_utf8(bytes);
    let expected_lossy = String::from_utf8_lossy(bytes);
    for backend in rogue_unit::__private::available() {
        assert_eq!((backend.utf8_is_valid)(bytes), expected.is_ok(), "backend {}", backend.name);
        let error = (backend.utf8_validate)(bytes).err();
        let expected_error = expected.err().map(rogue_unit::Utf8Error::from);
        assert_eq!(error, expected_error, "backend {}", backend.name);
        let mut out = vec![];
        (backend.utf8_to_well_formed_into)(bytes, &mut out);
        assert_eq!(out, expected_lossy.as_bytes(), "backend {}", backend.name);
    }
    match (rogue_unit::utf8::validate(bytes), expected) {
        (Ok(actual), Ok(expected)) => assert_eq!(actual.as_ptr(), expected.as_ptr()),
        (Err(actual), Err(expected)) => {
            assert_eq!(actual.valid_up_to(), expected.valid_up_to());
            assert_eq!(actual.error_len(), expected.error_len());
        }
        (actual, expected) => panic!("validate = {actual:?}, std = {expected:?}"),
    }
    assert_eq!(rogue_unit::utf8::to_well_formed(bytes), expected_lossy);
});
