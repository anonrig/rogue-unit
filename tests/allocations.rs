//! How often lossy decoding allocates: never if the input is valid or the output fits into the
//! buffer, and else once, plus one reallocation at most.
#![cfg(feature = "alloc")]

mod common;

use common::{Rng, backends};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    hint::black_box,
};

/// The system allocator, counting the calls of each thread.
struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static REALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: everything is forwarded to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.set(ALLOCATIONS.get() + 1);
        // SAFETY: forwarded from the caller.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded from the caller.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        REALLOCATIONS.set(REALLOCATIONS.get() + 1);
        // SAFETY: forwarded from the caller.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// How many allocations and reallocations `f` makes, and what it returns.
fn count<T>(f: impl FnOnce() -> T) -> ((usize, usize), T) {
    let before = (ALLOCATIONS.get(), REALLOCATIONS.get());
    let result = black_box(f());
    ((ALLOCATIONS.get() - before.0, REALLOCATIONS.get() - before.1), result)
}

/// Texts of all lengths, valid or with errors that are spread evenly, in one half only, or so that
/// how many there are in the first few hundred bytes tells nothing about the rest.
fn inputs() -> Vec<Vec<u8>> {
    let mut rng = Rng::new(0xA110C);
    let mut inputs = vec![];
    for len in (0..100).chain([127, 128, 129, 255, 256, 257, 400, 1000, 4096, 10_000, 100_000]) {
        let valid: Vec<u8> = "Grüße, 世界 🌍! ".bytes().cycle().take(len).collect();
        for every in [1, 2, 10, 100, 1000] {
            for range in [0..len, 0..len / 2, len / 2..len, len.min(300)..len] {
                let mut bytes = valid.clone();
                for byte in &mut bytes[range] {
                    if rng.below(every) == 0 {
                        *byte = 0xFF;
                    }
                }
                inputs.push(bytes);
            }
        }
        inputs.push("é".repeat(len / 2).into_bytes());
    }
    inputs
}

#[test]
fn utf8_to_well_formed_allocates_once() {
    for bytes in inputs() {
        let expected = String::from_utf8_lossy(&bytes);
        let valid = std::str::from_utf8(&bytes).is_ok();
        let ((allocations, reallocations), actual) =
            count(|| rogue_unit::utf8::to_well_formed(&bytes));
        assert_eq!(actual, expected);
        assert_eq!(allocations, usize::from(!valid), "{} bytes", bytes.len());
        assert!(reallocations <= allocations, "{} bytes", bytes.len());

        for backend in backends() {
            let mut out = vec![];
            let ((allocations, reallocations), ()) =
                count(|| (backend.utf8_to_well_formed_into)(&bytes, &mut out));
            assert_eq!(out, expected.as_bytes());
            assert_eq!(allocations, usize::from(!bytes.is_empty()), "{}", backend.name);
            assert!(reallocations <= allocations, "{}: {} bytes", backend.name, bytes.len());
        }
    }
}

#[test]
fn utf8_to_well_formed_into_uses_the_capacity() {
    for bytes in inputs() {
        let expected = String::from_utf8_lossy(&bytes);
        for backend in backends() {
            let (name, len) = (backend.name, bytes.len());
            let mut out = Vec::with_capacity(4 + expected.len());
            out.extend_from_slice(b"pfx:");
            let (calls, ()) = count(|| (backend.utf8_to_well_formed_into)(&bytes, &mut out));
            assert_eq!(out[4..], *expected.as_bytes());
            assert_eq!(calls, (0, 0), "{name}: {len} bytes");

            // One byte less, so that it has to grow.
            if let Some(less) = expected.len().checked_sub(1) {
                let mut out = Vec::with_capacity(less);
                let (calls, ()) = count(|| (backend.utf8_to_well_formed_into)(&bytes, &mut out));
                assert_eq!(out, expected.as_bytes());
                assert_eq!(calls.0 + calls.1, 1, "{name}: {len} bytes");
            }
        }
    }
}

/// If all of the input were like its start, the output would not fit into memory here, and its length
/// not even into `usize`. But it is not, so that must not make a difference.
#[cfg(target_arch = "wasm32")]
#[test]
fn utf8_to_well_formed_survives_a_bad_guess() {
    let len = 1_250_000_000;
    let mut bytes = vec![0; len];
    bytes[..256].fill(0x80);
    for backend in backends() {
        let mut out = vec![];
        let (calls, ()) = count(|| (backend.utf8_to_well_formed_into)(&bytes, &mut out));
        assert_eq!(calls, (1, 0), "{}", backend.name);
        assert_eq!(out.len(), len + 2 * 256, "{}", backend.name);
        assert!(out[..3 * 256].chunks(3).all(|c| c == "\u{FFFD}".as_bytes()), "{}", backend.name);
        assert!(out[3 * 256..].iter().all(|&byte| byte == 0), "{}", backend.name);
    }
}

#[test]
fn utf16_to_well_formed_allocates_once() {
    for len in [1, 7, 8, 100, 1000, 100_000] {
        let mut s = vec![0x61; len];
        let (calls, _) = count(|| rogue_unit::utf16::to_well_formed(&s));
        assert_eq!(calls, (0, 0));
        s[len / 2] = 0xD800;
        let (calls, out) = count(|| rogue_unit::utf16::to_well_formed(&s).into_owned());
        assert_eq!(calls, (1, 0));
        assert_eq!(out.capacity(), len);
        let (calls, _) = count(|| rogue_unit::utf16::to_well_formed_in_place(&mut s));
        assert_eq!(calls, (0, 0));
        assert_eq!(s, out);
    }
}
