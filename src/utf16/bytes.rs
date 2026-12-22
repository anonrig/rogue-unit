//! UTF-16LE and UTF-16BE byte slices.
//!
//! These use the same kernels as `&[u16]`, which are generic over the byte order in memory and
//! need no alignment: nothing is copied or swapped first. A byte slice of odd length is never
//! well-formed, because of the incomplete code unit at its end.

#[cfg(feature = "alloc")]
use alloc::{borrow::Cow, vec::Vec};

use crate::arch::{utf16_find_lone, utf16_fix};

/// The byte offset of the first lone surrogate or trailing odd byte in `bytes`.
#[inline]
pub(crate) fn first_lone_byte_offset<const LE: bool>(bytes: &[u8]) -> Option<usize> {
    // SAFETY: `bytes` is valid for reading `bytes.len() / 2` code units.
    let lone = unsafe { utf16_find_lone::<LE>(bytes.as_ptr().cast(), bytes.len() / 2) };
    match lone {
        Some(at) => Some(2 * at),
        None if bytes.len() % 2 == 1 => Some(bytes.len() - 1),
        None => None,
    }
}

#[track_caller]
#[inline(always)]
fn assert_even(len: usize) {
    assert!(len.is_multiple_of(2), "UTF-16 byte slice must have an even length");
}

/// Replace lone surrogates in `bytes`. Returns `true` if there were any.
#[inline]
pub(crate) fn to_well_formed_bytes_in_place<const LE: bool>(bytes: &mut [u8]) -> bool {
    assert_even(bytes.len());
    let Some(first) = first_lone_byte_offset::<LE>(bytes) else {
        return false;
    };
    let (ptr, len) = (bytes.as_mut_ptr().cast::<u16>(), bytes.len() / 2);
    // SAFETY: `ptr` is valid for reading and writing `len` code units, and `IN_PLACE` is set.
    unsafe { utf16_fix::<LE, true>(ptr, ptr, len, first / 2) };
    true
}

/// Copy `src` to `dst`, replacing lone surrogates.
#[inline]
pub(crate) fn to_well_formed_bytes_into<const LE: bool>(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len(), "`src` and `dst` must have the same length");
    assert_even(src.len());
    let (src, dst, len) = (src.as_ptr().cast(), dst.as_mut_ptr().cast(), src.len() / 2);
    // SAFETY: both are valid for `len` code units, and `&mut` guarantees they do not overlap.
    unsafe { utf16_fix::<LE, false>(src, dst, len, 0) };
}

/// `bytes` with lone surrogates replaced, borrowed if there are none.
#[cfg(feature = "alloc")]
#[inline]
pub(crate) fn to_well_formed_bytes<const LE: bool>(bytes: &[u8]) -> Cow<'_, [u8]> {
    assert_even(bytes.len());
    match first_lone_byte_offset::<LE>(bytes) {
        None => Cow::Borrowed(bytes),
        Some(first) => Cow::Owned(to_well_formed_bytes_owned::<LE>(bytes, first)),
    }
}

#[cfg(feature = "alloc")]
#[cold]
fn to_well_formed_bytes_owned<const LE: bool>(bytes: &[u8], first: usize) -> Vec<u8> {
    let len = bytes.len();
    let mut out = Vec::with_capacity(len);
    let (src, dst) = (bytes.as_ptr(), out.as_mut_ptr());
    // SAFETY: `out` has room for `len` bytes and does not overlap `bytes`. The bytes before
    // `first` are copied and `utf16_fix` writes the others, so all are initialized.
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, first);
        utf16_fix::<LE, false>(src.cast(), dst.cast(), len / 2, first / 2);
        out.set_len(len);
    }
    out
}
