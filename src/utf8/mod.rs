//! UTF-8 validation and lossy conversion.
//!
//! The rules are those of the [WHATWG Encoding Standard] and [Unicode] (and so of
//! `core::str::from_utf8`): no overlong encodings, no surrogates (`U+D800..=U+DFFF`),
//! nothing above `U+10FFFF`, and no truncated sequences.
//!
//! [WHATWG Encoding Standard]: https://encoding.spec.whatwg.org/#utf-8-decoder
//! [Unicode]: https://www.unicode.org/versions/latest/core-spec/chapter-3/#G7404

use alloc::{borrow::Cow, string::String};
use core::{fmt, str};

#[cfg_attr(
    not(any(
        all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"),
        all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")),
        feature = "portable-simd"
    )),
    allow(dead_code, reason = "no SIMD backend in this build")
)]
pub(crate) mod simd;

/// Why a byte slice is not UTF-8. Has the same meaning as [`core::str::Utf8Error`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Utf8Error {
    valid_up_to: usize,
    error_len: Option<u8>,
}

impl Utf8Error {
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
    if bytes.len() < SHORT && is_ascii_short(bytes) {
        return true;
    }
    crate::arch::utf8_find_error_block(bytes).is_none()
}

/// Inputs shorter than this are checked for ASCII with plain integer loads first: for them,
/// copying into a padded SIMD block costs more than the check itself.
const SHORT: usize = 64;

/// `true` if `bytes` (shorter than [`SHORT`]) is all ASCII, 8 bytes at a time.
#[inline(always)]
fn is_ascii_short(bytes: &[u8]) -> bool {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    let len = bytes.len();
    if len >= 8 {
        // Overlapping 8-byte loads cover every byte, including a tail shorter than 8.
        let mut acc = 0;
        let mut i = 0;
        while i + 8 < len {
            acc |= u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
            i += 8;
        }
        acc |= u64::from_ne_bytes(bytes[len - 8..].try_into().unwrap());
        acc & HIGH_BITS == 0
    } else {
        bytes.iter().fold(0, |acc, &b| acc | b) < 0x80
    }
}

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
    if bytes.len() < SHORT && is_ascii_short(bytes) {
        // SAFETY: ASCII is valid UTF-8.
        return Ok(unsafe { str::from_utf8_unchecked(bytes) });
    }
    match crate::arch::utf8_find_error_block(bytes) {
        // SAFETY: the bytes were just validated.
        None => Ok(unsafe { str::from_utf8_unchecked(bytes) }),
        Some(block) => Err(locate_error(bytes, block)),
    }
}

/// Find the exact error, given the start of the block where SIMD validation found it.
///
/// Every sequence that ends before `block` is valid, so a scalar decoder only has to start
/// at the first byte of the sequence that crosses `block` (at most 3 bytes before it).
#[cold]
#[inline(never)]
fn locate_error(bytes: &[u8], block: usize) -> Utf8Error {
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

/// Decode `bytes` as UTF-8, replacing each invalid sequence with U+FFFD REPLACEMENT CHARACTER.
///
/// Valid input is returned as `Cow::Borrowed`, without copying. Invalid sequences are
/// replaced following the WHATWG Encoding Standard ("maximal subparts"), which is also what
/// `TextDecoder` and [`String::from_utf8_lossy`] do.
///
/// ```
/// use std::borrow::Cow;
/// assert!(matches!(rogue_unit::utf8::to_well_formed(b"hello"), Cow::Borrowed("hello")));
/// assert_eq!(rogue_unit::utf8::to_well_formed(b"\xF0\x9F\x41"), "\u{FFFD}A");
/// ```
#[must_use]
#[inline]
pub fn to_well_formed(bytes: &[u8]) -> Cow<'_, str> {
    match validate(bytes) {
        Ok(s) => Cow::Borrowed(s),
        Err(error) => Cow::Owned(to_well_formed_slow(bytes, error)),
    }
}

#[cold]
fn to_well_formed_slow(mut bytes: &[u8], mut error: Utf8Error) -> String {
    const REPLACEMENT: &str = "\u{FFFD}";
    let mut out = String::with_capacity(bytes.len() + REPLACEMENT.len());
    loop {
        let (valid, rest) = bytes.split_at(error.valid_up_to);
        // SAFETY: `validate` reported that `bytes[..valid_up_to]` is valid.
        out.push_str(unsafe { str::from_utf8_unchecked(valid) });
        out.push_str(REPLACEMENT);
        let Some(invalid) = error.error_len() else {
            return out;
        };
        bytes = &rest[invalid..];
        match validate(bytes) {
            Ok(tail) => {
                out.push_str(tail);
                return out;
            }
            Err(next) => error = next,
        }
    }
}

/// The scalar backend: the standard library's validator.
#[allow(dead_code)]
pub(crate) fn scalar_find_error_block(bytes: &[u8]) -> Option<usize> {
    str::from_utf8(bytes).err().map(|error| error.valid_up_to())
}
