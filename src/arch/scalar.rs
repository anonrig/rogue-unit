//! The fallback for CPUs without a SIMD backend, with the same entry points as the others.

use crate::{
    utf8::{self, Utf8Error},
    utf16,
};

/// See [`utf8::scalar::find_error_block`].
#[inline]
pub(crate) unsafe fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    if cfg!(target_family = "wasm") {
        // WebAssembly limits shifts to the number of bits, and V8 has an extra instruction for
        // that even on CPUs which do the same. The automaton is no faster than this then.
        core::str::from_utf8(bytes).err().map(|error| error.valid_up_to())
    } else {
        utf8::scalar::find_error_block(bytes)
    }
}

/// See [`utf8::locate_error_scalar`].
#[inline]
pub(crate) unsafe fn utf8_locate_error(bytes: &[u8], block: usize) -> Utf8Error {
    utf8::locate_error_scalar(bytes, block)
}

/// See [`utf8::lossy::to_well_formed_by_span`].
#[cfg(feature = "alloc")]
#[inline]
pub(crate) unsafe fn utf8_to_well_formed_into(
    bytes: &[u8],
    block: usize,
    out: &mut alloc::vec::Vec<u8>,
) {
    // SAFETY: the scalar code has no CPU requirement.
    let find_error_block = |bytes: &[u8]| unsafe { utf8_find_error_block(bytes) };
    utf8::lossy::to_well_formed_by_span(bytes, block, out, find_error_block);
}

/// See [`utf16::scalar::find_lone`].
#[inline]
pub(crate) unsafe fn utf16_find_lone<const LE: bool>(ptr: *const u16, len: usize) -> Option<usize> {
    // SAFETY: forwarded from the caller.
    unsafe { utf16::scalar::find_lone::<LE>(ptr, len) }
}

/// See [`utf16::scalar::fix`].
#[inline]
pub(crate) unsafe fn utf16_fix<const LE: bool, const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: forwarded from the caller.
    unsafe { utf16::scalar::fix::<LE, IN_PLACE>(src, dst, len, start) }
}
