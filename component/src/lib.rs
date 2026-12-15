//! Zero-import WebAssembly Component Model (WIT / WASI Preview 2) guest implementation
//! for `rogue-unit`.
//!
//! Built `#![no_std]` with `alloc`, so the compiled component has **zero** WASI host
//! imports and composes cleanly in any Component Model host (Wasmtime, Spin, `jco` in
//! browsers/Node.js without preview2 shims, Go, Python, Rust).
//!
//! ```sh
//! RUSTFLAGS="-C target-feature=+simd128" \
//!   cargo build --manifest-path component/Cargo.toml --target wasm32-wasip2 --release
//! ```

#![no_std]

extern crate alloc;

use alloc::{borrow::Cow, string::String, vec::Vec};

use dlmalloc::GlobalDlmalloc;
use rogue_unit::Backend;

#[global_allocator]
static ALLOCATOR: GlobalDlmalloc = GlobalDlmalloc;

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}

/// Canonical ABI `cabi_realloc` export required by the Component Model.
#[unsafe(export_name = "cabi_realloc")]
unsafe extern "C" fn cabi_realloc(
    old_ptr: *mut u8,
    old_len: usize,
    align: usize,
    new_len: usize,
) -> *mut u8 {
    use alloc::alloc::{Layout, alloc, handle_alloc_error, realloc};
    if new_len == 0 {
        return align as *mut u8;
    }
    let Ok(layout) = Layout::from_size_align(new_len, align) else {
        core::arch::wasm32::unreachable();
    };
    // SAFETY: `new_len > 0` and `layout` is valid; when `old_len > 0`, `old_ptr` was
    // previously allocated by this allocator with `(old_len, align)`.
    let ptr = unsafe {
        if old_len == 0 {
            alloc(layout)
        } else {
            let Ok(old_layout) = Layout::from_size_align(old_len, align) else {
                core::arch::wasm32::unreachable();
            };
            realloc(old_ptr, old_layout, new_len)
        }
    };
    if ptr.is_null() {
        handle_alloc_error(layout);
    }
    ptr
}

wit_bindgen::generate!({
    path: "../wit",
    world: "rogue-unit",
});

struct RogueUnitComponent;

impl exports::rogue_unit::encoding::utf8::Guest for RogueUnitComponent {
    fn is_valid(bytes: Vec<u8>) -> bool {
        rogue_unit::utf8::is_valid(&bytes)
    }

    fn validate(bytes: Vec<u8>) -> Result<String, exports::rogue_unit::encoding::utf8::Utf8Error> {
        match rogue_unit::utf8::validate(&bytes) {
            Ok(_) => {
                // SAFETY: `rogue_unit::utf8::validate` just verified `bytes` is valid UTF-8.
                Ok(unsafe { String::from_utf8_unchecked(bytes) })
            }
            Err(err) => Err(exports::rogue_unit::encoding::utf8::Utf8Error {
                valid_up_to: err.valid_up_to() as u64,
                error_len: err.error_len().map(|n| n as u8),
            }),
        }
    }

    fn to_well_formed(bytes: Vec<u8>) -> String {
        match rogue_unit::utf8::to_well_formed(&bytes) {
            Cow::Borrowed(_) => {
                // SAFETY: `Cow::Borrowed` guarantees `bytes` is already valid UTF-8.
                unsafe { String::from_utf8_unchecked(bytes) }
            }
            Cow::Owned(s) => s,
        }
    }
}

impl exports::rogue_unit::encoding::utf16::Guest for RogueUnitComponent {
    fn is_well_formed(units: Vec<u16>) -> bool {
        rogue_unit::utf16::is_well_formed(&units)
    }

    fn first_lone_surrogate(units: Vec<u16>) -> Option<u64> {
        rogue_unit::utf16::first_lone_surrogate(&units).map(|i| i as u64)
    }

    fn to_well_formed(mut units: Vec<u16>) -> Vec<u16> {
        rogue_unit::utf16::to_well_formed_in_place(&mut units);
        units
    }

    fn is_well_formed_le_bytes(bytes: Vec<u8>) -> bool {
        rogue_unit::utf16::is_well_formed_le_bytes(&bytes)
    }

    fn is_well_formed_be_bytes(bytes: Vec<u8>) -> bool {
        rogue_unit::utf16::is_well_formed_be_bytes(&bytes)
    }

    fn first_lone_surrogate_le_bytes(bytes: Vec<u8>) -> Option<u64> {
        rogue_unit::utf16::first_lone_surrogate_le_bytes(&bytes).map(|i| i as u64)
    }

    fn first_lone_surrogate_be_bytes(bytes: Vec<u8>) -> Option<u64> {
        rogue_unit::utf16::first_lone_surrogate_be_bytes(&bytes).map(|i| i as u64)
    }

    fn to_well_formed_le_bytes(mut bytes: Vec<u8>) -> Result<Vec<u8>, String> {
        if (bytes.len() & 1) != 0 {
            return Err(String::from("UTF-16LE byte slice must have an even length"));
        }
        rogue_unit::utf16::to_well_formed_le_bytes_in_place(&mut bytes);
        Ok(bytes)
    }

    fn to_well_formed_be_bytes(mut bytes: Vec<u8>) -> Result<Vec<u8>, String> {
        if (bytes.len() & 1) != 0 {
            return Err(String::from("UTF-16BE byte slice must have an even length"));
        }
        rogue_unit::utf16::to_well_formed_be_bytes_in_place(&mut bytes);
        Ok(bytes)
    }
}

impl exports::rogue_unit::encoding::info::Guest for RogueUnitComponent {
    fn backend() -> String {
        let name = match rogue_unit::backend() {
            Backend::WasmSimd128 => "wasm-simd128",
            Backend::Neon => "neon",
            Backend::Avx512 => "avx512",
            Backend::Avx2 => "avx2",
            Backend::Sse41 => "sse4.1",
            Backend::Sse2 => "sse2",
            Backend::Portable => "portable",
            Backend::Scalar => "scalar",
            _ => "unknown",
        };
        String::from(name)
    }
}

export!(RogueUnitComponent);
