//! Streaming UTF-8 validation, zero-allocation [`Utf8Chunks`] iteration, and owned
//! [`FromUtf8Error`].

#[cfg(feature = "alloc")]
use core::fmt;
use core::{iter::FusedIterator, str};

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use super::{Utf8Error, validate};

/// One valid/invalid pair yielded by [`Utf8Chunks`] (SIMD-accelerated drop-in for
/// `core::str::Utf8Chunk`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Utf8Chunk<'a> {
    valid: &'a str,
    invalid: &'a [u8],
}

impl<'a> Utf8Chunk<'a> {
    /// The valid UTF-8 prefix of this chunk.
    #[must_use]
    #[inline]
    pub const fn valid(&self) -> &'a str {
        self.valid
    }

    /// The maximal invalid byte sequence (1–3 bytes) immediately following [`Self::valid`],
    /// or empty (`&[]`) if the remainder of the input was valid UTF-8.
    #[must_use]
    #[inline]
    pub const fn invalid(&self) -> &'a [u8] {
        self.invalid
    }
}

/// Zero-allocation SIMD iterator over valid `&str` and maximal invalid `&[u8]` spans of a
/// byte slice, created by [`super::chunks`].
///
/// Matches `core::str::Utf8Chunks` item-for-item while scanning valid stretches at full
/// SIMD speed. Works without an allocator (`--no-default-features`).
#[derive(Clone, Debug)]
pub struct Utf8Chunks<'a> {
    source: &'a [u8],
    dense: bool,
}

impl<'a> Utf8Chunks<'a> {
    #[inline]
    pub(crate) const fn new(source: &'a [u8]) -> Self {
        Self { source, dense: false }
    }

    /// The unconsumed remainder of the byte slice.
    #[must_use]
    #[inline]
    pub const fn remainder(&self) -> &'a [u8] {
        self.source
    }
}

impl<'a> Iterator for Utf8Chunks<'a> {
    type Item = Utf8Chunk<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.source.is_empty() {
            return None;
        }
        // When errors are dense (< 256 B apart), probe a 256-byte window with scalar
        // `str::from_utf8` to avoid scanning 8-block (512 B) SIMD runs only to rewind.
        // If 253+ bytes pass cleanly, drop back out to full SIMD validation without
        // re-scanning the already-validated prefix.
        let mut prefix = 0usize;
        if self.dense {
            let probe_len = self.source.len().min(256);
            match str::from_utf8(&self.source[..probe_len]) {
                Ok(_) if probe_len == self.source.len() => {
                    let all = self.source;
                    self.source = &[];
                    // SAFETY: `str::from_utf8` just verified `all`.
                    let valid = unsafe { str::from_utf8_unchecked(all) };
                    return Some(Utf8Chunk { valid, invalid: &[] });
                }
                Ok(_) => {
                    prefix = probe_len;
                    self.dense = false;
                }
                Err(err) if err.error_len().is_none() && probe_len < self.source.len() => {
                    prefix = err.valid_up_to();
                    self.dense = false;
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    let invalid_len = err.error_len().unwrap_or(self.source.len() - valid_len);
                    let (valid_bytes, rest) = self.source.split_at(valid_len);
                    let (invalid, tail) = rest.split_at(invalid_len);
                    self.source = tail;
                    // SAFETY: `str::from_utf8` confirmed `valid_bytes` is valid UTF-8.
                    let valid = unsafe { str::from_utf8_unchecked(valid_bytes) };
                    return Some(Utf8Chunk { valid, invalid });
                }
            }
        }

        match validate(&self.source[prefix..]) {
            Ok(_) => {
                let all = self.source;
                self.source = &[];
                // SAFETY: `all[..prefix]` and `all[prefix..]` were both verified valid UTF-8.
                let valid = unsafe { str::from_utf8_unchecked(all) };
                Some(Utf8Chunk { valid, invalid: &[] })
            }
            Err(err) => {
                let valid_len = prefix + err.valid_up_to();
                let invalid_len = err.error_len().unwrap_or(self.source.len() - valid_len);
                let (valid_bytes, rest) = self.source.split_at(valid_len);
                let (invalid, tail) = rest.split_at(invalid_len);
                self.source = tail;
                self.dense = valid_len < 256;
                // SAFETY: `valid_bytes` is the concatenation of two verified UTF-8 spans.
                let valid = unsafe { str::from_utf8_unchecked(valid_bytes) };
                Some(Utf8Chunk { valid, invalid })
            }
        }
    }
}

impl FusedIterator for Utf8Chunks<'_> {}

/// Error returned by [`super::validate_owned`] when a `Vec<u8>` is not valid UTF-8.
///
/// SIMD drop-in for `alloc::string::FromUtf8Error`.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FromUtf8Error {
    bytes: Vec<u8>,
    error: Utf8Error,
}

#[cfg(feature = "alloc")]
impl FromUtf8Error {
    #[inline]
    pub(crate) const fn new(bytes: Vec<u8>, error: Utf8Error) -> Self {
        Self { bytes, error }
    }

    /// The underlying [`Utf8Error`] pinpointing the first invalid sequence.
    #[must_use]
    #[inline]
    pub const fn utf8_error(&self) -> Utf8Error {
        self.error
    }

    /// Borrow the original bytes that failed UTF-8 validation.
    #[must_use]
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Recover the original `Vec<u8>` without reallocating.
    #[must_use]
    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

#[cfg(feature = "alloc")]
impl fmt::Display for FromUtf8Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.error, f)
    }
}

#[cfg(feature = "alloc")]
impl core::error::Error for FromUtf8Error {}

/// Zero-allocation streaming UTF-8 validator for chunked inputs (e.g. HTTP/WebSocket frames,
/// `io::Read`, or WHATWG `TextDecoder({ stream: true })`).
///
/// Splitting any byte slice into arbitrary chunks and feeding them to
/// [`push`](Self::push) followed by [`finish`](Self::finish) produces the **exact same**
/// `Result<(), Utf8Error>` (cumulative stream `valid_up_to()` and exact `error_len()`) as
/// single-shot [`super::validate`], while validating each chunk at full SIMD speed.
///
/// ```
/// use rogue_unit::utf8::StreamValidator;
///
/// // 4-byte emoji 🌍 (F0 9F 8C 8D) split right across two chunks:
/// let mut v = StreamValidator::new();
/// assert!(v.push(b"hi \xF0\x9F").is_ok());
/// assert!(v.push(b"\x8C\x8D!").is_ok());
/// assert!(v.finish().is_ok());
/// ```
#[derive(Clone, Debug, Default)]
pub struct StreamValidator {
    tail: [u8; 3],
    tail_len: u8,
    total_valid: usize,
}

impl StreamValidator {
    /// Create a fresh streaming UTF-8 validator.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self { tail: [0; 3], tail_len: 0, total_valid: 0 }
    }

    /// Total number of complete, validated bytes accepted so far (excluding any pending
    /// incomplete trailing multi-byte prefix).
    #[must_use]
    #[inline]
    pub const fn valid_bytes(&self) -> usize {
        self.total_valid
    }

    /// Incomplete multi-byte prefix (`0..=3` bytes) currently carried from the previous chunk.
    #[must_use]
    #[inline]
    pub fn pending_bytes(&self) -> &[u8] {
        &self.tail[..usize::from(self.tail_len)]
    }

    /// Feed the next chunk of bytes into the stream.
    ///
    /// Returns `Err(Utf8Error)` immediately when an invalid sequence is detected, with
    /// `valid_up_to()` reporting the cumulative byte offset in the stream. If the chunk
    /// ends in the middle of a potentially valid multi-byte sequence, those 1–3 bytes are
    /// buffered internally and `Ok(())` is returned.
    ///
    /// # Errors
    /// Returns [`Utf8Error`] if the stream contains an invalid UTF-8 byte sequence.
    #[inline]
    pub fn push(&mut self, mut chunk: &[u8]) -> Result<(), Utf8Error> {
        if chunk.is_empty() {
            return Ok(());
        }

        if self.tail_len > 0 {
            let tlen = usize::from(self.tail_len);
            let mut stitched = [0u8; 6];
            stitched[..tlen].copy_from_slice(&self.tail[..tlen]);
            let take = chunk.len().min(4 - tlen);
            stitched[tlen..tlen + take].copy_from_slice(&chunk[..take]);
            let slen = tlen + take;

            // Decode the single character that began in `self.tail[0]`.
            let expected_len = match self.tail[0] {
                0xC2..=0xDF => 2,
                0xE0..=0xEF => 3,
                0xF0..=0xF4 => 4,
                _ => unreachable!("only valid incomplete leads are stored in `tail`"),
            };
            let check_len = slen.min(expected_len);
            match str::from_utf8(&stitched[..check_len]) {
                Ok(_) => {
                    // Completed the carried sequence!
                    let consumed = expected_len - tlen;
                    self.total_valid += expected_len;
                    self.tail_len = 0;
                    chunk = &chunk[consumed..];
                    if chunk.is_empty() {
                        return Ok(());
                    }
                }
                Err(err) if err.valid_up_to() == 0 && err.error_len().is_none() => {
                    // Still a valid incomplete prefix (e.g. 1 byte + 1 byte of a 3/4-byte char).
                    self.tail[tlen..slen].copy_from_slice(&chunk[..take]);
                    self.tail_len = slen as u8;
                    return Ok(());
                }
                Err(err) => {
                    return Err(Utf8Error::new(
                        self.total_valid + err.valid_up_to(),
                        err.error_len(),
                    ));
                }
            }
        }

        match validate(chunk) {
            Ok(_) => {
                self.total_valid += chunk.len();
                Ok(())
            }
            Err(err) if err.error_len().is_none() => {
                // Valid up to `err.valid_up_to()`, followed by 1..=3 incomplete bytes at chunk end.
                let valid = err.valid_up_to();
                let rem = &chunk[valid..];
                debug_assert!((1..=3).contains(&rem.len()));
                self.tail[..rem.len()].copy_from_slice(rem);
                self.tail_len = rem.len() as u8;
                self.total_valid += valid;
                Ok(())
            }
            Err(err) => Err(Utf8Error::new(self.total_valid + err.valid_up_to(), err.error_len())),
        }
    }

    /// Finish the stream, checking that no incomplete multi-byte sequence was left at EOF.
    ///
    /// # Errors
    /// Returns [`Utf8Error`] with `error_len() == None` if the stream ended in an
    /// incomplete multi-byte sequence.
    #[inline]
    pub const fn finish(self) -> Result<(), Utf8Error> {
        if self.tail_len > 0 { Err(Utf8Error::new(self.total_valid, None)) } else { Ok(()) }
    }
}
