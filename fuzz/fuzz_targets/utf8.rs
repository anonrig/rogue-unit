//! Differential fuzzing of UTF-8 validation against `core::str::from_utf8`, on every
//! backend this CPU can run, plus the exact error and the lossy conversion.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|bytes: &[u8]| {
    let expected = std::str::from_utf8(bytes);
    for backend in rogue_unit::__private::available() {
        assert_eq!((backend.utf8_is_valid)(bytes), expected.is_ok(), "backend {}", backend.name);
    }
    match (rogue_unit::utf8::validate(bytes), expected) {
        (Ok(actual), Ok(expected)) => assert_eq!(actual.as_ptr(), expected.as_ptr()),
        (Err(actual), Err(expected)) => {
            assert_eq!(actual.valid_up_to(), expected.valid_up_to());
            assert_eq!(actual.error_len(), expected.error_len());
        }
        (actual, expected) => panic!("validate = {actual:?}, std = {expected:?}"),
    }
    assert_eq!(rogue_unit::utf8::to_well_formed(bytes), String::from_utf8_lossy(bytes));
});
