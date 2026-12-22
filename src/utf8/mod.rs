//! UTF-8 validation and lossy conversion.
//!
//! The rules are those of the [WHATWG Encoding Standard] and [Unicode] (and so of
//! `core::str::from_utf8`): no overlong encodings, no surrogates (`U+D800..=U+DFFF`),
//! nothing above `U+10FFFF`, and no truncated sequences.
//!
//! [WHATWG Encoding Standard]: https://encoding.spec.whatwg.org/#utf-8-decoder
//! [Unicode]: https://www.unicode.org/versions/latest/core-spec/chapter-3/#G7404

#[cfg(feature = "alloc")]
use alloc::{borrow::Cow, string::String};
use core::{fmt, str};

#[cfg_attr(
    not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")),
    allow(dead_code, reason = "not every build has a backend that uses it")
)]
pub(crate) mod simd;

#[cfg(feature = "alloc")]
#[cfg_attr(
    not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")),
    allow(dead_code, reason = "not every build has a backend that uses it")
)]
pub(crate) mod lossy;
pub(crate) mod scalar;
mod stream;

#[cfg(feature = "alloc")]
pub use stream::FromUtf8Error;
pub use stream::{StreamValidator, Utf8Chunk, Utf8Chunks};

/// Why a byte slice is not UTF-8. Has the same meaning as [`core::str::Utf8Error`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Utf8Error {
    valid_up_to: usize,
    error_len: Option<u8>,
}

impl Utf8Error {
    #[inline(always)]
    pub(crate) const fn new(valid_up_to: usize, error_len: Option<usize>) -> Self {
        Self {
            valid_up_to,
            error_len: match error_len {
                Some(len) => Some(len as u8),
                None => None,
            },
        }
    }

    /// The length of the longest prefix of the input that is valid UTF-8.
    #[must_use]
    #[inline]
    pub const fn valid_up_to(&self) -> usize {
        self.valid_up_to
    }

    /// The number of invalid bytes after [`valid_up_to`](Self::valid_up_to) (1 to 3), or
    /// `None` if the input ended in the middle of a sequence that could have been valid.
    ///
    /// This is the *maximal subpart* that the WHATWG decoder replaces with one U+FFFD.
    #[must_use]
    #[inline]
    pub const fn error_len(&self) -> Option<usize> {
        match self.error_len {
            Some(len) => Some(len as usize),
            None => None,
        }
    }
}

impl From<str::Utf8Error> for Utf8Error {
    #[inline]
    fn from(error: str::Utf8Error) -> Self {
        Self { valid_up_to: error.valid_up_to(), error_len: error.error_len().map(|len| len as u8) }
    }
}

impl fmt::Display for Utf8Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.error_len {
            Some(len) => {
                write!(f, "invalid utf-8 sequence of {len} bytes from index {}", self.valid_up_to)
            }
            None => write!(f, "incomplete utf-8 byte sequence from index {}", self.valid_up_to),
        }
    }
}

impl core::error::Error for Utf8Error {}

/// `true` if `bytes` is valid UTF-8.
///
/// ```
/// assert!(rogue_unit::utf8::is_valid("Grüße, 世界 🌍".as_bytes()));
/// assert!(!rogue_unit::utf8::is_valid(b"\xED\xA0\x80")); // an encoded surrogate
/// ```
#[must_use]
#[inline]
pub fn is_valid(bytes: &[u8]) -> bool {
    is_short_ascii(bytes) || is_valid_simd(bytes)
}

// Only the check for short ASCII strings is inlined into callers. Everything that takes longer than
// a function call is in `*_simd`, so that short strings do not pay for its stack frame.

#[inline(never)]
fn is_valid_simd(bytes: &[u8]) -> bool {
    crate::arch::utf8_find_error_block(bytes).is_none()
}

/// Inputs shorter than this are checked for ASCII with plain integer loads first: for them,
/// that costs less than even the setup of a SIMD check.
const SHORT: usize = if crate::arch::UNALIGNED { 64 } else { 16 };

/// `true` if `bytes` is shorter than [`SHORT`] and all ASCII, using unrolled integer loads.
#[inline(always)]
fn is_short_ascii(bytes: &[u8]) -> bool {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    if len >= SHORT {
        // So that the code for shorter ones comes first: one more jump matters to them.
        unlikely();
        return false;
    }
    // SAFETY: every `read_unaligned` is guarded by a length check on `len`.
    let ascii = unsafe {
        if len >= 32 {
            let a = ptr.cast::<u64>().read_unaligned()
                | ptr.add(8).cast::<u64>().read_unaligned()
                | ptr.add(16).cast::<u64>().read_unaligned()
                | ptr.add(24).cast::<u64>().read_unaligned();
            let b = ptr.add(len - 32).cast::<u64>().read_unaligned()
                | ptr.add(len - 24).cast::<u64>().read_unaligned()
                | ptr.add(len - 16).cast::<u64>().read_unaligned()
                | ptr.add(len - 8).cast::<u64>().read_unaligned();
            (a | b) & HIGH_BITS == 0
        } else if len >= 16 {
            let a = ptr.cast::<u64>().read_unaligned() | ptr.add(8).cast::<u64>().read_unaligned();
            let b = ptr.add(len - 16).cast::<u64>().read_unaligned()
                | ptr.add(len - 8).cast::<u64>().read_unaligned();
            (a | b) & HIGH_BITS == 0
        } else if len >= 8 {
            let a = ptr.cast::<u64>().read_unaligned();
            let b = ptr.add(len - 8).cast::<u64>().read_unaligned();
            (a | b) & HIGH_BITS == 0
        } else if len >= 4 {
            let a = ptr.cast::<u32>().read_unaligned();
            let b = ptr.add(len - 4).cast::<u32>().read_unaligned();
            (a | b) & 0x8080_8080 == 0
        } else if len > 0 {
            (*ptr | *ptr.add(len >> 1) | *ptr.add(len - 1)) < 0x80
        } else {
            true
        }
    };
    if !ascii {
        unlikely();
    }
    ascii
}

/// Marks the branch that it is called in as the less likely one.
#[cold]
#[inline(always)]
pub(crate) const fn unlikely() {}

/// `bytes` as a `&str` if it is valid UTF-8. Does not copy.
///
/// # Errors
/// Returns where the first invalid sequence is, exactly as [`core::str::from_utf8`] would.
///
/// ```
/// let err = rogue_unit::utf8::validate(b"ab\xF0\x9F\x98").unwrap_err();
/// assert_eq!(err.valid_up_to(), 2);
/// assert_eq!(err.error_len(), None); // truncated, not invalid
/// ```
#[inline]
pub fn validate(bytes: &[u8]) -> Result<&str, Utf8Error> {
    if is_short_ascii(bytes) {
        // SAFETY: ASCII is valid UTF-8.
        return Ok(unsafe { str::from_utf8_unchecked(bytes) });
    }
    validate_simd(bytes)
}

#[inline(never)]
fn validate_simd(bytes: &[u8]) -> Result<&str, Utf8Error> {
    match crate::arch::utf8_find_error_block(bytes) {
        // SAFETY: the bytes were just validated.
        None => Ok(unsafe { str::from_utf8_unchecked(bytes) }),
        Some(block) => Err(crate::arch::utf8_locate_error(bytes, block)),
    }
}

/// Scalar fallback to find the exact error, given the start of the block where validation
/// found it.
#[allow(dead_code)]
#[cold]
#[inline(never)]
pub(crate) fn locate_error_scalar(bytes: &[u8], block: usize) -> Utf8Error {
    let mut start = block.min(bytes.len());
    for _ in 0..4 {
        if start == 0 {
            break;
        }
        start -= 1;
        if !is_continuation(bytes[start]) {
            break;
        }
    }
    match str::from_utf8(&bytes[start..]) {
        Err(error) => {
            let mut error = Utf8Error::from(error);
            error.valid_up_to += start;
            error
        }
        // Unreachable if the SIMD validator is correct; trust the scalar decoder if not.
        Ok(_) => match str::from_utf8(bytes) {
            Err(error) => error.into(),
            Ok(_) => unreachable!("SIMD validation reported an error in valid UTF-8"),
        },
    }
}

#[inline(always)]
const fn is_continuation(byte: u8) -> bool {
    byte & 0xC0 == 0x80
}

/// Validate `bytes` as UTF-8, returning it as a `&mut str` without copying.
///
/// SIMD drop-in for [`core::str::from_utf8_mut`].
///
/// # Errors
/// Returns [`Utf8Error`] pinpointing the first invalid byte sequence.
///
/// ```
/// let mut buf = *b"hello";
/// let s: &mut str = rogue_unit::utf8::validate_mut(&mut buf).unwrap();
/// s.make_ascii_uppercase();
/// assert_eq!(&buf, b"HELLO");
/// ```
#[inline]
pub fn validate_mut(bytes: &mut [u8]) -> Result<&mut str, Utf8Error> {
    validate(bytes)?;
    // SAFETY: `validate` just confirmed `bytes` is valid UTF-8.
    Ok(unsafe { str::from_utf8_unchecked_mut(bytes) })
}

/// Validate an owned `Vec<u8>` as UTF-8, returning a `String` without copying.
///
/// SIMD drop-in for `String::from_utf8`. On error, the original `Vec<u8>` can be recovered
/// via [`FromUtf8Error::into_bytes`].
///
/// Requires the `alloc` feature (enabled by default).
///
/// # Errors
/// Returns [`FromUtf8Error`] holding the original `Vec<u8>` and exact [`Utf8Error`].
///
/// ```
/// let s = rogue_unit::utf8::validate_owned(b"hello \xF0\x9F\x8C\x8D".to_vec()).unwrap();
/// assert_eq!(s, "hello 🌍");
/// let err = rogue_unit::utf8::validate_owned(b"ab\xFF".to_vec()).unwrap_err();
/// assert_eq!(err.utf8_error().valid_up_to(), 2);
/// assert_eq!(err.into_bytes(), b"ab\xFF");
/// ```
#[cfg(feature = "alloc")]
#[inline]
pub fn validate_owned(bytes: alloc::vec::Vec<u8>) -> Result<String, FromUtf8Error> {
    match validate(&bytes) {
        // SAFETY: `validate` just confirmed `bytes` is valid UTF-8.
        Ok(_) => Ok(unsafe { String::from_utf8_unchecked(bytes) }),
        Err(err) => Err(FromUtf8Error::new(bytes, err)),
    }
}

/// Iterate over valid `&str` and maximal invalid `&[u8]` chunks of `bytes` at SIMD speed
/// with zero heap allocation.
///
/// Drop-in SIMD equivalent of [`core::str::Utf8Chunks`]; works in zero-allocator `no_std`
/// builds (`--no-default-features`).
///
/// ```
/// let chunks: Vec<_> = rogue_unit::utf8::chunks(b"a\xFFb\xF0\x9F")
///     .map(|c| (c.valid(), c.invalid()))
///     .collect();
/// assert_eq!(chunks, [("a", &b"\xFF"[..]), ("b", &b"\xF0\x9F"[..])]);
/// ```
#[must_use]
#[inline]
pub const fn chunks(bytes: &[u8]) -> Utf8Chunks<'_> {
    Utf8Chunks::new(bytes)
}

/// Append `bytes` decoded as well-formed UTF-8 (WHATWG lossy replacement) directly into an
/// existing `String` buffer, avoiding temporary allocations when reusing `out`.
///
/// Requires the `alloc` feature (enabled by default).
///
/// ```
/// let mut out = String::from("prefix:");
/// rogue_unit::utf8::to_well_formed_into(b"ab\xF0\x9F\x41", &mut out);
/// assert_eq!(out, "prefix:ab\u{FFFD}A");
/// ```
#[cfg(feature = "alloc")]
#[inline]
pub fn to_well_formed_into(bytes: &[u8], out: &mut String) {
    if is_short_ascii(bytes) {
        // SAFETY: ASCII is valid UTF-8.
        out.push_str(unsafe { str::from_utf8_unchecked(bytes) });
        return;
    }
    to_well_formed_into_simd(bytes, out);
}

#[cfg(feature = "alloc")]
#[inline(never)]
fn to_well_formed_into_simd(bytes: &[u8], out: &mut String) {
    match crate::arch::utf8_find_error_block(bytes) {
        // SAFETY: the bytes were just validated.
        None => out.push_str(unsafe { str::from_utf8_unchecked(bytes) }),
        Some(block) => {
            // SAFETY: `utf8_to_well_formed_into` only appends valid UTF-8 bytes and U+FFFD.
            let vec = unsafe { out.as_mut_vec() };
            crate::arch::utf8_to_well_formed_into(bytes, block, vec);
        }
    }
}

/// Decode `bytes` as UTF-8, replacing each invalid sequence with U+FFFD REPLACEMENT CHARACTER.
///
/// Valid input is returned as `Cow::Borrowed`, without copying. Invalid sequences are
/// replaced following the WHATWG Encoding Standard ("maximal subparts"), which is also what
/// `TextDecoder` and [`String::from_utf8_lossy`] do.
///
/// Requires the `alloc` feature (enabled by default).
///
/// ```
/// use std::borrow::Cow;
/// assert!(matches!(rogue_unit::utf8::to_well_formed(b"hello"), Cow::Borrowed("hello")));
/// assert_eq!(rogue_unit::utf8::to_well_formed(b"\xF0\x9F\x41"), "\u{FFFD}A");
/// ```
#[cfg(feature = "alloc")]
#[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
#[must_use]
#[inline]
pub fn to_well_formed(bytes: &[u8]) -> Cow<'_, str> {
    if is_short_ascii(bytes) {
        // SAFETY: ASCII is valid UTF-8.
        return Cow::Borrowed(unsafe { str::from_utf8_unchecked(bytes) });
    }
    to_well_formed_simd(bytes)
}

#[cfg(feature = "alloc")]
#[inline(never)]
fn to_well_formed_simd(bytes: &[u8]) -> Cow<'_, str> {
    match crate::arch::utf8_find_error_block(bytes) {
        // SAFETY: the bytes were just validated.
        None => Cow::Borrowed(unsafe { str::from_utf8_unchecked(bytes) }),
        Some(block) => {
            let mut out = alloc::vec::Vec::new();
            crate::arch::utf8_to_well_formed_into(bytes, block, &mut out);
            // SAFETY: `utf8_to_well_formed_into` only appends valid UTF-8 bytes and U+FFFD.
            Cow::Owned(unsafe { String::from_utf8_unchecked(out) })
        }
    }
}
