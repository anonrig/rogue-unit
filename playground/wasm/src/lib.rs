//! Minimal zero-dependency WebAssembly (`wasm32-unknown-unknown`) C-ABI bindings for
//! `rogue-unit`, compiled with SIMD128 for both Cloudflare Workers and browsers.

use std::{borrow::Cow, cell::RefCell};

use rogue_unit::{Backend, utf8, utf16};

/// Maximum accepted input size (1 MiB) to protect Worker isolate memory.
const MAX_INPUT_BYTES: usize = 1024 * 1024;

struct State {
    /// 2-byte aligned input buffer (`u16` backing guarantees alignment for native UTF-16).
    input: Vec<u16>,
    /// Output bytes produced by the last `run` call.
    output: Vec<u8>,
    is_valid: u32,
    was_borrowed: u32,
    error_pos: i32,
    error_len: i32,
    odd_trailing_byte: u32,
    /// Number of replacements performed (differences between input and output).
    replacements: u32,
}

impl State {
    const fn new() -> Self {
        Self {
            input: Vec::new(),
            output: Vec::new(),
            is_valid: 1,
            was_borrowed: 1,
            error_pos: -1,
            error_len: -1,
            odd_trailing_byte: 0,
            replacements: 0,
        }
    }
}

thread_local! {
    static STATE: RefCell<State> = const { RefCell::new(State::new()) };
}

fn backend_name() -> &'static [u8] {
    match rogue_unit::backend() {
        Backend::WasmSimd128 => b"wasm-simd128",
        Backend::Neon => b"neon",
        Backend::Avx512 => b"avx512",
        Backend::Avx2 => b"avx2",
        Backend::Sse41 => b"sse4.1",
        Backend::Sse2 => b"sse2",
        Backend::Portable => b"portable",
        Backend::Scalar => b"scalar",
        _ => b"unknown",
    }
}

/// Pointer to the active `rogue-unit` backend name (UTF-8 bytes).
#[unsafe(no_mangle)]
pub extern "C" fn backend_ptr() -> *const u8 {
    backend_name().as_ptr()
}

/// Byte length of the active `rogue-unit` backend name.
#[unsafe(no_mangle)]
pub extern "C" fn backend_len() -> usize {
    backend_name().len()
}

/// Ensure the reusable 2-byte-aligned input buffer holds at least `byte_len` bytes and
/// return its raw pointer (or null if `byte_len > MAX_INPUT_BYTES`).
#[unsafe(no_mangle)]
pub extern "C" fn prepare_input(byte_len: usize) -> *mut u8 {
    if byte_len > MAX_INPUT_BYTES {
        return core::ptr::null_mut();
    }
    STATE.with(|cell| {
        let s = &mut *cell.borrow_mut();
        let units = byte_len.div_ceil(2);
        s.input.resize(units, 0);
        s.input.as_mut_ptr().cast::<u8>()
    })
}

/// Execute `rogue-unit` validation and `to_well_formed` on the prepared input buffer.
///
/// Modes:
/// - `0`: UTF-8 (`utf8::validate` + `utf8::to_well_formed`)
/// - `1`: UTF-16 native `&[u16]` (`utf16::first_lone_surrogate` + `utf16::to_well_formed`)
/// - `2`: UTF-16LE bytes (`utf16::first_lone_surrogate_le_bytes` + `utf16::to_well_formed_le_bytes`)
/// - `3`: UTF-16BE bytes (`utf16::first_lone_surrogate_be_bytes` + `utf16::to_well_formed_be_bytes`)
///
/// Returns `1` if well-formed, `0` if invalid, or `2` on invalid mode / length.
#[unsafe(no_mangle)]
pub extern "C" fn run(mode: u32, byte_len: usize) -> u32 {
    if byte_len > MAX_INPUT_BYTES {
        return 2;
    }
    STATE.with(|cell| {
        let s = &mut *cell.borrow_mut();
        let needed_units = byte_len.div_ceil(2);
        if s.input.len() < needed_units {
            return 2;
        }
        s.output.clear();
        s.is_valid = 1;
        s.was_borrowed = 1;
        s.error_pos = -1;
        s.error_len = -1;
        s.odd_trailing_byte = 0;
        s.replacements = 0;

        match mode {
            0 => {
                // SAFETY: `s.input` has `>= ceil(byte_len / 2)` `u16`s, so `byte_len` bytes are valid.
                let bytes =
                    unsafe { core::slice::from_raw_parts(s.input.as_ptr().cast::<u8>(), byte_len) };
                match utf8::validate(bytes) {
                    Ok(_) => {
                        s.is_valid = 1;
                    }
                    Err(err) => {
                        s.is_valid = 0;
                        s.error_pos = err.valid_up_to() as i32;
                        s.error_len = err.error_len().map_or(-1, |n| n as i32);
                    }
                }
                let out = utf8::to_well_formed(bytes);
                s.was_borrowed = u32::from(matches!(out, Cow::Borrowed(_)));
                if s.is_valid == 0 {
                    // Count U+FFFD (EF BF BD) introduced vs original valid U+FFFD occurrences.
                    let in_fffd = count_subslice(bytes, "\u{FFFD}".as_bytes());
                    let out_fffd = count_subslice(out.as_bytes(), "\u{FFFD}".as_bytes());
                    s.replacements = out_fffd.saturating_sub(in_fffd) as u32;
                }
                s.output.extend_from_slice(out.as_bytes());
                s.is_valid
            }
            1 => {
                let unit_len = byte_len / 2;
                let odd = (byte_len & 1) != 0;
                let units = &s.input[..unit_len];
                let first_lone = utf16::first_lone_surrogate(units);
                if let Some(idx) = first_lone {
                    s.is_valid = 0;
                    s.error_pos = idx as i32;
                    s.error_len = 1;
                } else if odd {
                    s.is_valid = 0;
                    s.error_pos = unit_len as i32;
                    s.error_len = 1;
                    s.odd_trailing_byte = 1;
                }
                let out = utf16::to_well_formed(units);
                s.was_borrowed = u32::from(!odd && matches!(out, Cow::Borrowed(_)));
                let mut diffs = 0u32;
                for (&a, &b) in units.iter().zip(out.iter()) {
                    if a != b {
                        diffs += 1;
                    }
                }
                s.output.reserve(out.len() * 2 + usize::from(odd) * 2);
                for &u in out.iter() {
                    s.output.extend_from_slice(&u.to_le_bytes());
                }
                if odd {
                    s.output.extend_from_slice(&0xFFFDu16.to_le_bytes());
                    diffs += 1;
                }
                s.replacements = diffs;
                s.is_valid
            }
            2 => run_utf16_bytes::<true>(s, byte_len),
            3 => run_utf16_bytes::<false>(s, byte_len),
            _ => 2,
        }
    })
}

fn run_utf16_bytes<const LE: bool>(s: &mut State, byte_len: usize) -> u32 {
    // SAFETY: `s.input` has `>= ceil(byte_len / 2)` `u16`s, so `byte_len` bytes are valid.
    let bytes = unsafe { core::slice::from_raw_parts(s.input.as_ptr().cast::<u8>(), byte_len) };
    let first_lone = if LE {
        utf16::first_lone_surrogate_le_bytes(bytes)
    } else {
        utf16::first_lone_surrogate_be_bytes(bytes)
    };
    let odd = (byte_len & 1) != 0;
    s.odd_trailing_byte = u32::from(odd);
    if let Some(pos) = first_lone {
        s.is_valid = 0;
        s.error_pos = pos as i32;
        s.error_len = if odd && pos == byte_len - 1 { 1 } else { 2 };
    }
    let even_len = byte_len & !1;
    let even_slice = &bytes[..even_len];
    let out = if LE {
        utf16::to_well_formed_le_bytes(even_slice)
    } else {
        utf16::to_well_formed_be_bytes(even_slice)
    };
    s.was_borrowed = u32::from(!odd && matches!(out, Cow::Borrowed(_)));
    let mut diffs = 0u32;
    for (a, b) in even_slice.as_chunks::<2>().0.iter().zip(out.as_chunks::<2>().0) {
        if a != b {
            diffs += 1;
        }
    }
    s.output.extend_from_slice(&out);
    if odd {
        let repl = if LE { 0xFFFDu16.to_le_bytes() } else { 0xFFFDu16.to_be_bytes() };
        s.output.extend_from_slice(&repl);
        diffs += 1;
    }
    s.replacements = diffs;
    s.is_valid
}

fn count_subslice(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || haystack.len() < needle.len() {
        return 0;
    }
    let mut count = 0;
    let mut i = 0;
    while i + needle.len() <= haystack.len() {
        if &haystack[i..i + needle.len()] == needle {
            count += 1;
            i += needle.len();
        } else {
            i += 1;
        }
    }
    count
}

#[unsafe(no_mangle)]
pub extern "C" fn res_is_valid() -> u32 {
    STATE.with(|c| c.borrow().is_valid)
}

#[unsafe(no_mangle)]
pub extern "C" fn res_was_borrowed() -> u32 {
    STATE.with(|c| c.borrow().was_borrowed)
}

#[unsafe(no_mangle)]
pub extern "C" fn res_error_pos() -> i32 {
    STATE.with(|c| c.borrow().error_pos)
}

#[unsafe(no_mangle)]
pub extern "C" fn res_error_len() -> i32 {
    STATE.with(|c| c.borrow().error_len)
}

#[unsafe(no_mangle)]
pub extern "C" fn res_odd_trailing_byte() -> u32 {
    STATE.with(|c| c.borrow().odd_trailing_byte)
}

#[unsafe(no_mangle)]
pub extern "C" fn res_replacements() -> u32 {
    STATE.with(|c| c.borrow().replacements)
}

#[unsafe(no_mangle)]
pub extern "C" fn res_out_ptr() -> *const u8 {
    STATE.with(|c| c.borrow().output.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn res_out_len() -> usize {
    STATE.with(|c| c.borrow().output.len())
}
