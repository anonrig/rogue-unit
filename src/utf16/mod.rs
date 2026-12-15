//! UTF-16 well-formedness: `String.prototype.isWellFormed` and
//! `String.prototype.toWellFormed`.
//!
//! JavaScript strings, like Windows and Java strings, are sequences of 16-bit code units
//! that may contain *lone surrogates*: a high surrogate (`0xD800..=0xDBFF`) not followed by
//! a low surrogate, or a low surrogate (`0xDC00..=0xDFFF`) not preceded by a high one.
//! Such strings cannot be converted to UTF-8 or any other Unicode encoding.
//! `to_well_formed` (and [`to_well_formed_in_place`] / [`to_well_formed_into`]) replaces
//! each lone surrogate with U+FFFD REPLACEMENT CHARACTER, as
//! [specified by ECMA-262](https://tc39.es/ecma262/#sec-string.prototype.towellformed).
//!
//! The main functions take native-endian `&[u16]` (like a JavaScript engine's string heap).
//! For raw wire/file buffers of arbitrary alignment or endianness, use the `*_le_bytes`
//! and `*_be_bytes` functions, which validate and replace directly on `&[u8]` without
//! requiring pre-swapping or `u16` alignment.

#[cfg(feature = "alloc")]
use alloc::{borrow::Cow, vec::Vec};

mod bytes;
pub(crate) mod scalar;
mod stream;

pub use stream::{BytesStreamValidator, StreamValidator};
#[cfg_attr(
    not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(
            target_arch = "x86_64",
            any(all(target_feature = "avx512f", target_feature = "avx512bw"), feature = "std")
        ),
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(
                target_feature = "avx2",
                target_feature = "sse4.1",
                target_feature = "ssse3",
                target_feature = "sse2",
                feature = "std"
            )
        ),
        all(
            target_arch = "loongarch64",
            feature = "loongarch-simd",
            any(
                target_feature = "lsx",
                target_feature = "lasx",
                all(target_os = "linux", feature = "std")
            )
        ),
        all(
            any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
            target_feature = "simd128"
        ),
        feature = "portable-simd"
    )),
    allow(dead_code, reason = "no SIMD backend in this build")
)]
pub(crate) mod simd;

/// `true` if `s` contains no lone surrogates. This is `String.prototype.isWellFormed`.
///
/// ```
/// let pair: Vec<u16> = "🎉".encode_utf16().collect();
/// assert!(rogue_unit::utf16::is_well_formed(&pair));
/// assert!(!rogue_unit::utf16::is_well_formed(&[0x61, 0xD800, 0x62]));
/// ```
#[must_use]
#[inline]
pub fn is_well_formed(s: &[u16]) -> bool {
    crate::arch::utf16_find_lone(s).is_none()
}

/// The index of the first lone surrogate in `s`, or `None` if `s` is well-formed.
///
/// ```
/// assert_eq!(rogue_unit::utf16::first_lone_surrogate(&[0xD83D, 0xDE00, 0xDC00]), Some(2));
/// ```
#[must_use]
#[inline]
pub fn first_lone_surrogate(s: &[u16]) -> Option<usize> {
    crate::arch::utf16_find_lone(s)
}

/// `s` with each lone surrogate replaced by U+FFFD. This is `String.prototype.toWellFormed`.
///
/// Returns `Cow::Borrowed(s)` without copying if `s` is already well-formed. Otherwise the
/// well-formed prefix is copied with `memcpy` and only the rest is processed.
///
/// Requires the `alloc` feature (enabled by default).
///
/// ```
/// use std::borrow::Cow;
/// let s = [0x61, 0xD800, 0x62];
/// assert_eq!(rogue_unit::utf16::to_well_formed(&s), [0x61, 0xFFFD, 0x62].as_slice());
/// assert!(matches!(rogue_unit::utf16::to_well_formed(&[0x61]), Cow::Borrowed(_)));
/// ```
#[cfg(feature = "alloc")]
#[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
#[must_use]
#[inline]
pub fn to_well_formed(s: &[u16]) -> Cow<'_, [u16]> {
    match crate::arch::utf16_find_lone(s) {
        None => Cow::Borrowed(s),
        Some(first) => Cow::Owned(to_well_formed_owned(s, first)),
    }
}

#[cfg(feature = "alloc")]
#[cold]
fn to_well_formed_owned(s: &[u16], first: usize) -> Vec<u16> {
    let len = s.len();
    let mut out = Vec::<u16>::with_capacity(len);
    let src = s.as_ptr();
    let dst = out.as_mut_ptr();
    // SAFETY: `out` has capacity for `len` code units and does not overlap `s`. The prefix
    // `[0, first)` is copied, and `fix` writes every code unit of `[first, len)`, so all
    // `len` are initialized before `set_len`.
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, first);
        crate::arch::utf16_fix::<false>(src, dst, len, first);
        out.set_len(len);
    }
    out
}

/// Replace each lone surrogate in `s` with U+FFFD, in place.
///
/// Returns `true` if anything was replaced. Well-formed input is only read, never written.
///
/// ```
/// let mut s = [0xDC00, 0x61, 0xD800];
/// assert!(rogue_unit::utf16::to_well_formed_in_place(&mut s));
/// assert_eq!(s, [0xFFFD, 0x61, 0xFFFD]);
/// ```
#[inline]
pub fn to_well_formed_in_place(s: &mut [u16]) -> bool {
    let Some(first) = crate::arch::utf16_find_lone(s) else {
        return false;
    };
    let len = s.len();
    let ptr = s.as_mut_ptr();
    // SAFETY: `ptr` is valid for reading and writing `len` code units, `first < len`, and
    // in-place operation is what `IN_PLACE = true` is for.
    unsafe { crate::arch::utf16_fix::<true>(ptr, ptr, len, first) };
    true
}

/// Write `src` to `dst` with each lone surrogate replaced by U+FFFD.
///
/// For callers that manage their own buffers (e.g. a JavaScript engine's string heap).
///
/// # Panics
/// If `dst.len() != src.len()`.
///
/// ```
/// let mut out = [0; 3];
/// rogue_unit::utf16::to_well_formed_into(&[0x61, 0xDBFF, 0x62], &mut out);
/// assert_eq!(out, [0x61, 0xFFFD, 0x62]);
/// ```
#[inline]
pub fn to_well_formed_into(src: &[u16], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len(), "`src` and `dst` must have the same length");
    // SAFETY: both slices are `src.len()` long, and `&mut` guarantees `dst` does not
    // overlap `src`.
    unsafe { crate::arch::utf16_fix::<false>(src.as_ptr(), dst.as_mut_ptr(), src.len(), 0) };
}

/// `true` if `bytes` is well-formed UTF-16LE (even length and no lone surrogates).
///
/// Works on unaligned byte slices without copying or byte-swapping.
///
/// ```
/// assert!(rogue_unit::utf16::is_well_formed_le_bytes(&[0x3D, 0xD8, 0x00, 0xDE])); // 😀
/// assert!(!rogue_unit::utf16::is_well_formed_le_bytes(&[0x00, 0xD8]));             // lone high
/// assert!(!rogue_unit::utf16::is_well_formed_le_bytes(&[0x61]));                   // odd length
/// ```
#[must_use]
#[inline]
pub fn is_well_formed_le_bytes(bytes: &[u8]) -> bool {
    bytes::first_lone_byte_offset::<true>(bytes).is_none()
}

/// `true` if `bytes` is well-formed UTF-16BE (even length and no lone surrogates).
///
/// Works on unaligned byte slices without copying or byte-swapping.
///
/// ```
/// assert!(rogue_unit::utf16::is_well_formed_be_bytes(&[0xD8, 0x3D, 0xDE, 0x00])); // 😀
/// assert!(!rogue_unit::utf16::is_well_formed_be_bytes(&[0xD8, 0x00]));             // lone high
/// assert!(!rogue_unit::utf16::is_well_formed_be_bytes(&[0x61]));                   // odd length
/// ```
#[must_use]
#[inline]
pub fn is_well_formed_be_bytes(bytes: &[u8]) -> bool {
    bytes::first_lone_byte_offset::<false>(bytes).is_none()
}

/// Byte offset of the first lone surrogate (or trailing odd byte) in UTF-16LE `bytes`,
/// or `None` if well-formed.
///
/// ```
/// assert_eq!(rogue_unit::utf16::first_lone_surrogate_le_bytes(&[0x61, 0x00, 0x00, 0xDC]), Some(2));
/// assert_eq!(rogue_unit::utf16::first_lone_surrogate_le_bytes(&[0x61, 0x00, 0x62]), Some(2));
/// ```
#[must_use]
#[inline]
pub fn first_lone_surrogate_le_bytes(bytes: &[u8]) -> Option<usize> {
    bytes::first_lone_byte_offset::<true>(bytes)
}

/// Byte offset of the first lone surrogate (or trailing odd byte) in UTF-16BE `bytes`,
/// or `None` if well-formed.
///
/// ```
/// assert_eq!(rogue_unit::utf16::first_lone_surrogate_be_bytes(&[0x00, 0x61, 0xDC, 0x00]), Some(2));
/// assert_eq!(rogue_unit::utf16::first_lone_surrogate_be_bytes(&[0x00, 0x61, 0x00]), Some(2));
/// ```
#[must_use]
#[inline]
pub fn first_lone_surrogate_be_bytes(bytes: &[u8]) -> Option<usize> {
    bytes::first_lone_byte_offset::<false>(bytes)
}

/// Return UTF-16LE `bytes` with each lone surrogate replaced by U+FFFD (`[0xFD, 0xFF]`),
/// borrowing without copying when already well-formed.
///
/// Requires the `alloc` feature (enabled by default).
///
/// # Panics
/// If `bytes.len()` is odd.
///
/// ```
/// use std::borrow::Cow;
/// assert!(matches!(rogue_unit::utf16::to_well_formed_le_bytes(&[0x61, 0x00]), Cow::Borrowed(_)));
/// assert_eq!(
///     *rogue_unit::utf16::to_well_formed_le_bytes(&[0x61, 0x00, 0x00, 0xD8]),
///     [0x61, 0x00, 0xFD, 0xFF]
/// );
/// ```
#[cfg(feature = "alloc")]
#[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
#[must_use]
#[inline]
pub fn to_well_formed_le_bytes(bytes: &[u8]) -> Cow<'_, [u8]> {
    bytes::to_well_formed_bytes::<true>(bytes)
}

/// Return UTF-16BE `bytes` with each lone surrogate replaced by U+FFFD (`[0xFF, 0xFD]`),
/// borrowing without copying when already well-formed.
///
/// Requires the `alloc` feature (enabled by default).
///
/// # Panics
/// If `bytes.len()` is odd.
///
/// ```
/// use std::borrow::Cow;
/// assert!(matches!(rogue_unit::utf16::to_well_formed_be_bytes(&[0x00, 0x61]), Cow::Borrowed(_)));
/// assert_eq!(
///     *rogue_unit::utf16::to_well_formed_be_bytes(&[0x00, 0x61, 0xD8, 0x00]),
///     [0x00, 0x61, 0xFF, 0xFD]
/// );
/// ```
#[cfg(feature = "alloc")]
#[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
#[must_use]
#[inline]
pub fn to_well_formed_be_bytes(bytes: &[u8]) -> Cow<'_, [u8]> {
    bytes::to_well_formed_bytes::<false>(bytes)
}

/// Replace each lone surrogate in UTF-16LE `bytes` with U+FFFD (`[0xFD, 0xFF]`), in place.
///
/// Returns `true` if anything was replaced.
///
/// # Panics
/// If `bytes.len()` is odd.
#[inline]
pub fn to_well_formed_le_bytes_in_place(bytes: &mut [u8]) -> bool {
    bytes::to_well_formed_bytes_in_place::<true>(bytes)
}

/// Replace each lone surrogate in UTF-16BE `bytes` with U+FFFD (`[0xFF, 0xFD]`), in place.
///
/// Returns `true` if anything was replaced.
///
/// # Panics
/// If `bytes.len()` is odd.
#[inline]
pub fn to_well_formed_be_bytes_in_place(bytes: &mut [u8]) -> bool {
    bytes::to_well_formed_bytes_in_place::<false>(bytes)
}

/// Copy UTF-16LE `src` into `dst`, replacing each lone surrogate with U+FFFD (`[0xFD, 0xFF]`).
///
/// # Panics
/// If `src.len() != dst.len()` or `src.len()` is odd.
#[inline]
pub fn to_well_formed_le_bytes_into(src: &[u8], dst: &mut [u8]) {
    bytes::to_well_formed_bytes_into::<true>(src, dst);
}

/// Copy UTF-16BE `src` into `dst`, replacing each lone surrogate with U+FFFD (`[0xFF, 0xFD]`).
///
/// # Panics
/// If `src.len() != dst.len()` or `src.len()` is odd.
#[inline]
pub fn to_well_formed_be_bytes_into(src: &[u8], dst: &mut [u8]) {
    bytes::to_well_formed_bytes_into::<false>(src, dst);
}
