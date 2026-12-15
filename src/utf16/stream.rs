//! Zero-allocation streaming UTF-16 well-formedness validators (native `&[u16]` and
//! UTF-16LE / UTF-16BE `&[u8]`).

use super::{bytes::first_lone_byte_offset, first_lone_surrogate, scalar};

/// Zero-allocation streaming validator for native-endian UTF-16 (`&[u16]`).
///
/// Handles surrogate pairs split across chunk boundaries at full SIMD speed. Splitting any
/// `&[u16]` slice at arbitrary boundaries and feeding chunks to [`push`](Self::push)
/// followed by [`finish`](Self::finish) produces the **exact same** first lone surrogate
/// index as single-shot [`super::first_lone_surrogate`].
///
/// ```
/// use rogue_unit::utf16::StreamValidator;
///
/// // Surrogate pair U+1F600 (D83D DE00) split across two chunks:
/// let mut v = StreamValidator::new();
/// assert!(v.push(&[0x0061, 0xD83D]).is_ok());
/// assert!(v.push(&[0xDE00, 0x0062]).is_ok());
/// assert!(v.finish().is_ok());
/// ```
#[derive(Clone, Debug, Default)]
pub struct StreamValidator {
    pending_high: bool,
    total_units: usize,
}

impl StreamValidator {
    /// Create a fresh streaming UTF-16 validator.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self { pending_high: false, total_units: 0 }
    }

    /// Number of code units processed so far.
    #[must_use]
    #[inline]
    pub const fn units_processed(&self) -> usize {
        self.total_units
    }

    /// `true` if the previous chunk ended with an unpaired high surrogate awaiting a low
    /// surrogate in the next chunk.
    #[must_use]
    #[inline]
    pub const fn has_pending_high(&self) -> bool {
        self.pending_high
    }

    /// Feed the next slice of UTF-16 code units.
    ///
    /// # Errors
    /// Returns `Err(index)` with the cumulative code-unit index of the first lone surrogate.
    #[inline]
    pub fn push(&mut self, mut chunk: &[u16]) -> Result<(), usize> {
        if chunk.is_empty() {
            return Ok(());
        }
        if self.pending_high {
            if scalar::is_low(chunk[0]) {
                self.pending_high = false;
                self.total_units += 1;
                chunk = &chunk[1..];
                if chunk.is_empty() {
                    return Ok(());
                }
            } else {
                return Err(self.total_units - 1);
            }
        }

        match first_lone_surrogate(chunk) {
            None => {
                self.total_units += chunk.len();
                Ok(())
            }
            Some(pos) if pos == chunk.len() - 1 && scalar::is_high(chunk[pos]) => {
                self.pending_high = true;
                self.total_units += chunk.len();
                Ok(())
            }
            Some(pos) => Err(self.total_units + pos),
        }
    }

    /// Finish the stream, failing if the final chunk ended in an unpaired high surrogate.
    ///
    /// # Errors
    /// Returns `Err(index)` with the cumulative code-unit index of the trailing lone high
    /// surrogate.
    #[inline]
    pub const fn finish(self) -> Result<(), usize> {
        if self.pending_high { Err(self.total_units - 1) } else { Ok(()) }
    }
}

/// Zero-allocation streaming validator for UTF-16LE or UTF-16BE byte streams (`&[u8]`).
///
/// Handles both odd-byte splits (half a code unit across chunks) and surrogate pairs split
/// across chunks at full zero-swap SIMD speed. Returns the **exact same** cumulative byte
/// offset as single-shot [`super::first_lone_surrogate_le_bytes`] /
/// [`super::first_lone_surrogate_be_bytes`].
///
/// ```
/// use rogue_unit::utf16::BytesStreamValidator;
///
/// // UTF-16BE U+1F600 (D8 3D DE 00) split 1 byte at a time:
/// let mut v = BytesStreamValidator::new_be();
/// for byte in [0xD8u8, 0x3D, 0xDE, 0x00] {
///     assert!(v.push(&[byte]).is_ok());
/// }
/// assert!(v.finish().is_ok());
/// ```
#[derive(Clone, Debug)]
pub struct BytesStreamValidator {
    le: bool,
    carry_byte: Option<u8>,
    pending_high: bool,
    total_bytes: usize,
}

impl BytesStreamValidator {
    /// Create a streaming validator for UTF-16LE byte chunks.
    #[must_use]
    #[inline]
    pub const fn new_le() -> Self {
        Self { le: true, carry_byte: None, pending_high: false, total_bytes: 0 }
    }

    /// Create a streaming validator for UTF-16BE byte chunks.
    #[must_use]
    #[inline]
    pub const fn new_be() -> Self {
        Self { le: false, carry_byte: None, pending_high: false, total_bytes: 0 }
    }

    /// Number of complete 2-byte code-unit bytes processed so far.
    #[must_use]
    #[inline]
    pub const fn bytes_processed(&self) -> usize {
        self.total_bytes
    }

    #[inline(always)]
    const fn decode_pair(&self, b0: u8, b1: u8) -> u16 {
        if self.le { u16::from_le_bytes([b0, b1]) } else { u16::from_be_bytes([b0, b1]) }
    }

    /// Feed the next chunk of UTF-16LE or UTF-16BE bytes.
    ///
    /// # Errors
    /// Returns `Err(byte_offset)` with the cumulative byte offset of the first lone
    /// surrogate.
    #[inline]
    pub fn push(&mut self, mut chunk: &[u8]) -> Result<(), usize> {
        if chunk.is_empty() {
            return Ok(());
        }

        // Complete a split 2-byte code unit carried from the previous chunk.
        if let Some(b0) = self.carry_byte.take() {
            let unit = self.decode_pair(b0, chunk[0]);
            if self.pending_high {
                if scalar::is_low(unit) {
                    self.pending_high = false;
                } else {
                    return Err(self.total_bytes - 2);
                }
            } else if scalar::is_high(unit) {
                self.pending_high = true;
            } else if scalar::is_low(unit) {
                return Err(self.total_bytes);
            }
            self.total_bytes += 2;
            chunk = &chunk[1..];
            if chunk.is_empty() {
                return Ok(());
            }
        }

        // Resolve a pending high surrogate from the previous chunk.
        if self.pending_high {
            if chunk.len() == 1 {
                self.carry_byte = Some(chunk[0]);
                return Ok(());
            }
            let unit = self.decode_pair(chunk[0], chunk[1]);
            if scalar::is_low(unit) {
                self.pending_high = false;
                self.total_bytes += 2;
                chunk = &chunk[2..];
                if chunk.is_empty() {
                    return Ok(());
                }
            } else {
                return Err(self.total_bytes - 2);
            }
        }

        // Validate the even prefix at full SIMD speed and carry any trailing odd byte.
        let even_len = chunk.len() & !1;
        let even = &chunk[..even_len];
        let trailing = chunk.get(even_len).copied();
        let first = if self.le {
            first_lone_byte_offset::<true>(even)
        } else {
            first_lone_byte_offset::<false>(even)
        };
        match first {
            None => {
                self.total_bytes += even_len;
                self.carry_byte = trailing;
                Ok(())
            }
            Some(pos)
                if pos + 2 == even_len
                    && scalar::is_high(self.decode_pair(even[pos], even[pos + 1])) =>
            {
                self.pending_high = true;
                self.total_bytes += even_len;
                self.carry_byte = trailing;
                Ok(())
            }
            Some(pos) => Err(self.total_bytes + pos),
        }
    }

    /// Finish the stream, failing on an unpaired trailing high surrogate or odd trailing byte.
    ///
    /// # Errors
    /// Returns `Err(byte_offset)` with the cumulative byte offset of the first lone
    /// surrogate or trailing odd byte.
    #[inline]
    pub const fn finish(self) -> Result<(), usize> {
        if self.pending_high {
            Err(self.total_bytes - 2)
        } else if self.carry_byte.is_some() {
            Err(self.total_bytes)
        } else {
            Ok(())
        }
    }
}
