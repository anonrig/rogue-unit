//! Lossy UTF-8 decoding: every maximal invalid subpart becomes one U+FFFD, as in the WHATWG
//! Encoding Standard.
//!
//! Valid stretches are validated and copied in one pass by [`scan_blocks`]. Around errors,
//! input is decoded 64 bytes at a time with bit masks ([`Plan`]), which finds every error in
//! those bytes at once, so the cost hardly depends on how many there are. The last few bytes,
//! and all of the input on backends without a vector type ([`to_well_formed_by_span`]), are
//! decoded from one error to the next.
//!
//! # Allocation
//! Decoding makes at most one allocation, and at most one reallocation after it:
//!
//! - The first bytes from the first error on are decoded on the stack. If that is all of the
//!   input, the output is allocated at exactly the right size. If not, how much those bytes
//!   grew tells how much the rest is likely to.
//! - If that guess turns out too low, the rest is counted, and the output grows once, to
//!   the right size. If there is not enough memory for the guess, it is left out.
//! - A buffer from the caller is only ever grown if the output does not fit in it.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use super::simd::{Sink, Utf8Vector, decode_until_error, is_cut, scan_blocks, sequence_start};
use crate::arch::UNALIGNED;

/// U+FFFD REPLACEMENT CHARACTER in UTF-8.
const REPLACEMENT: [u8; 3] = [0xEF, 0xBF, 0xBD];

/// What lossy decoding needs from a [`Utf8Vector`] on top of validation.
///
/// # Safety (of every method)
/// Same as [`Utf8Vector`].
pub(crate) trait Rewrite: Utf8Vector {
    /// Store `LANES` bytes.
    unsafe fn store(self, ptr: *mut u8);
    /// The sign bits of the first 64 bytes of `v`: bit `i` is that of byte `i`.
    unsafe fn sign_mask64(v: [Self; 4]) -> u64;
    /// Where a byte of `v` is a continuation byte, sets the sign bit iff it can follow the byte
    /// before it (`p1`) as the second byte of a sequence. Other lanes can be anything.
    unsafe fn can_follow(t: &Self::Tables, v: Self, p1: Self) -> Self;
}

/// Copies blocks to the same offset from a pointer, which must be valid for writing there.
#[derive(Clone, Copy)]
struct CopyTo(*mut u8);

impl<V: Rewrite> Sink<V> for CopyTo {
    const MAX_RUN: usize = 4;

    #[inline(always)]
    unsafe fn block(self, off: usize, v: &[V; 4]) {
        for (k, v) in v.iter().enumerate() {
            // SAFETY: forwarded from the caller.
            unsafe { v.store(self.0.add(off + k * V::LANES)) };
        }
    }
}

/// How many bytes a [`Plan`] is made from.
const CHUNK: usize = 64;

/// Spans are copied in steps of this many bytes, so copying can read and write up to this
/// many bytes past the end.
const STEP: usize = 16;

/// The longest output of one chunk, with room for [`STEP`].
const CHUNK_OUTPUT: usize = 3 * CHUNK + STEP;

/// What becomes of up to 64 bytes which begin at the start of a sequence.
#[derive(Clone, Copy)]
struct Plan {
    /// Bytes that become U+FFFD: the first of each maximal invalid subpart.
    replace: u64,
    /// Bytes that are left out: the others of those subparts.
    remove: u64,
    /// How many bytes this is about. The last sequence is not, if it is not complete.
    len: usize,
}

impl Plan {
    /// Plan the `len` bytes (at most 64) at `ptr`, after which there must be zeros up to 64.
    ///
    /// # Safety
    /// `ptr` must be valid for reading 64 bytes, and the CPU must support the backend `V`.
    #[inline(always)]
    unsafe fn new<V: Rewrite>(t: &V::Tables, ptr: *const u8, len: usize) -> Self {
        // SAFETY: forwarded from the caller.
        let [high, lead, lead3, lead4, can_follow] = unsafe {
            let mut v = [[V::splat(0); 4]; 5];
            let mut prev = V::splat(0);
            for k in 0..CHUNK / V::LANES {
                v[0][k] = V::load(ptr.add(k * V::LANES));
                // The sign bit is set for leads of at least 2, 3 and 4 bytes.
                v[1][k] = v[0][k].saturating_sub(V::splat(0xC0 - 0x80));
                v[2][k] = v[0][k].saturating_sub(V::splat(0xE0 - 0x80));
                v[3][k] = v[0][k].saturating_sub(V::splat(0xF0 - 0x80));
                v[4][k] = V::can_follow(t, v[0][k], v[0][k].prev::<1>(prev));
                prev = v[0][k];
            }
            [
                V::sign_mask64(v[0]),
                V::sign_mask64(v[1]),
                V::sign_mask64(v[2]),
                V::sign_mask64(v[3]),
                V::sign_mask64(v[4]),
            ]
        };
        let cont = high & !lead;

        // Second, third and fourth bytes of sequences which are valid up to there.
        let second = cont & can_follow;
        let third = (lead3 << 2) & (second << 1) & cont;
        let fourth = (lead4 << 3) & (third << 1) & cont;
        // Those which complete their sequence.
        let end2 = second & !(lead3 << 1);
        let end3 = third & !(lead4 << 2);
        let end4 = fourth;
        let complete =
            (end2 | end3 | end4) | ((end2 | end3 | end4) >> 1) | ((end3 | end4) >> 2) | (end4 >> 3);

        // The sequence that needs bytes after these 64, if there is one, by its lead.
        let open = (lead & (1 << 63))
            | ((second & (lead3 << 1) & (1 << 63)) >> 1)
            | ((third & (lead4 << 2) & (1 << 63)) >> 2);
        let len = if open == 0 { len } else { open.trailing_zeros() as usize };

        let invalid = high & !complete & (u64::MAX >> (64 - len));
        let inside = second | third | fourth;
        Self { replace: invalid & !inside, remove: invalid & inside, len }
    }

    /// The length of the output. This takes a while on x86, where there is not always an
    /// instruction that counts bits.
    #[inline(always)]
    const fn output_len(self) -> usize {
        self.len + 2 * self.replace.count_ones() as usize - self.remove.count_ones() as usize
    }

    /// Write the output for the bytes at `src` to `dst`. Returns its length.
    ///
    /// # Safety
    /// `src` must be valid for reading `self.len + STEP` bytes and `dst` for writing
    /// `self.output_len() + STEP` bytes, and they must not overlap.
    #[inline(always)]
    unsafe fn write(self, src: *const u8, dst: *mut u8) -> usize {
        let (mut from, mut to) = (0, 0);
        let mut replace = self.replace;
        // SAFETY: `from` stays within `self.len` and `to` within `self.output_len()`; copies go
        // at most `STEP` bytes past the end of the span.
        unsafe {
            while replace != 0 {
                let at = replace.trailing_zeros() as usize;
                copy_span(src.add(from), dst.add(to), at - from);
                to += at - from;
                let [a, b, c] = REPLACEMENT;
                dst.add(to).cast::<[u8; 4]>().write_unaligned([a, b, c, 0]);
                to += 3;
                from = at + 1 + (self.remove >> at >> 1).trailing_ones() as usize;
                replace &= replace - 1;
            }
            copy_span(src.add(from), dst.add(to), self.len - from);
        }
        to + self.len - from
    }
}

/// Copy `len` bytes (at most 64), [`STEP`] at a time.
///
/// # Safety
/// `src` must be valid for reading `len + STEP` bytes, and `dst` for writing them.
#[inline(always)]
unsafe fn copy_span(src: *const u8, dst: *mut u8, len: usize) {
    let mut at = 0;
    loop {
        // SAFETY: `at <= len`.
        unsafe { dst.add(at).cast::<[u8; STEP]>().write_unaligned(*src.add(at).cast()) };
        at += STEP;
        if at >= len {
            return;
        }
    }
}

/// Room for a chunk and [`STEP`] bytes after it.
type Padded = MaybeUninit<[u8; CHUNK + STEP]>;

/// The next chunk of the `len` bytes (at least [`SHORT`]) at `ptr`: where to read it from, and
/// what becomes of it. Near the end of the input that is a copy in `padded`, followed by zeros.
///
/// # Safety
/// `ptr` must be valid for reading `len` bytes, and the CPU must support the backend `V`.
#[inline(always)]
unsafe fn next_chunk<V: Rewrite>(
    t: &V::Tables,
    ptr: *const u8,
    len: usize,
    padded: &mut Padded,
) -> (*const u8, Plan) {
    // SAFETY: forwarded from the caller.
    unsafe {
        let src = if len >= CHUNK + STEP { ptr } else { pad(ptr, len.min(CHUNK), padded) };
        (src, Plan::new::<V>(t, src, len.min(CHUNK)))
    }
}

/// Copy `len` bytes (at most [`CHUNK`]) at `ptr` to `padded`, followed by zeros. Returns where.
///
/// # Safety
/// `ptr` must be valid for reading `len` bytes.
#[inline(never)]
unsafe fn pad(ptr: *const u8, len: usize, padded: &mut Padded) -> *const u8 {
    let padded = padded.write([0; CHUNK + STEP]).as_mut_ptr();
    // SAFETY: forwarded from the caller.
    unsafe { copy_exact(ptr, padded, len) };
    padded
}

/// Less than this many bytes are decoded one by one ([`decode_short`]): that takes less time than
/// setting up the masks of a [`Plan`].
const SHORT: usize = 40;

/// Decode `bytes` from `at`, the start of a sequence, up to `limit`, or up to the end of the
/// sequence that `limit` is in. Writes the output to `dst`, and returns where the input ends that has
/// been decoded, and the length of the output.
///
/// # Safety
/// `dst` must be valid for writing 3 bytes for each byte up to that end (at most 3 after `limit`),
/// and must not overlap `bytes`.
#[inline(never)]
unsafe fn decode_short(bytes: &[u8], mut at: usize, limit: usize, dst: *mut u8) -> (usize, usize) {
    let src = bytes.as_ptr();
    let mut to = 0;
    loop {
        let decoded = decode_until_error(bytes, at, limit);
        let (Ok(end) | Err((end, _))) = decoded;
        // SAFETY: every byte of the input becomes at most 3 bytes.
        unsafe {
            copy_exact(src.add(at), dst.add(to), end - at);
            to += end - at;
            let Err((start, error_len)) = decoded else { return (end, to) };
            dst.add(to).cast::<[u8; 3]>().write(REPLACEMENT);
            to += REPLACEMENT.len();
            at = start + error_len.unwrap_or(bytes.len() - start);
        }
    }
}

/// Append `valid` to `out`, and then `bytes`, decoded.
///
/// # Safety
/// `bytes` must be shorter than [`SHORT`].
#[inline(never)]
unsafe fn append_short(out: &mut Vec<u8>, valid: &[u8], bytes: &[u8]) {
    debug_assert!(bytes.len() < SHORT);
    // SAFETY: there is room for the output in both places it can go to first.
    unsafe {
        if out.capacity() - out.len() >= valid.len() + 3 * bytes.len() {
            append(out, valid.as_ptr(), valid.len());
            let end = out.as_mut_ptr().add(out.len());
            let (_, len) = decode_short(bytes, 0, bytes.len(), end);
            out.set_len(out.len() + len);
            return;
        }
        let mut buf = MaybeUninit::<[u8; 3 * SHORT]>::uninit();
        let buf = buf.as_mut_ptr().cast::<u8>();
        let (_, len) = decode_short(bytes, 0, bytes.len(), buf);
        if out.capacity() - out.len() < valid.len() + len {
            reserve(out, valid.len() + len, 0);
        }
        append(out, valid.as_ptr(), valid.len());
        append(out, buf, len);
    }
}

/// How many bytes to decode on the stack before allocating.
const HEAD: usize = 256;

/// Append `valid` and `head` to `out`. `head` is what the `decoded` bytes after `valid` became. If
/// `out` has to grow for those, it grows enough for the `rest` bytes after them too, most likely.
///
/// # Safety
/// `head` must be valid for reading `head_len` bytes.
#[inline(never)]
unsafe fn append_head(
    out: &mut Vec<u8>,
    valid: &[u8],
    (head, head_len): (*const u8, usize),
    decoded: usize,
    rest: usize,
) {
    // The output is never shorter than the input, because U+FFFD is 3 bytes long, and so is the
    // longest subpart it replaces.
    let least = valid.len() + head_len + rest;
    if out.capacity() - out.len() < least {
        let spare = if rest == 0 {
            0
        } else {
            // Expect the rest to grow like the start did, with a margin.
            let growth = head_len - decoded;
            let guess = (rest as u64).saturating_mul(growth as u64) / decoded.max(1) as u64;
            usize::try_from(guess + guess / 4).unwrap_or(usize::MAX).saturating_add(STEP)
        };
        reserve(out, least, spare);
    }
    // SAFETY: there is room for both now.
    unsafe {
        append(out, valid.as_ptr(), valid.len());
        append(out, head, head_len);
    }
}

/// Decode `bytes`, appending to `out`, given the offset that `find_error_block` returned.
///
/// # Safety
/// The CPU must support the backend `V`.
#[inline(always)]
pub(crate) unsafe fn to_well_formed_into<V: Rewrite>(
    bytes: &[u8],
    block: usize,
    out: &mut Vec<u8>,
) {
    let (ptr, len) = (bytes.as_ptr(), bytes.len());
    // What is before this is valid.
    let start = sequence_start(bytes, block.min(len));
    if len - start < SHORT {
        // SAFETY: the length was just checked.
        return unsafe { append_short(out, &bytes[..start], &bytes[start..]) };
    }
    let mut head = MaybeUninit::<[u8; 3 * HEAD + CHUNK_OUTPUT]>::uninit();
    let head_ptr = head.as_mut_ptr().cast::<u8>();
    let mut padded = Padded::uninit();
    let (mut at, mut head_len) = (start, 0);
    let measure = !has_room(out, start, len - start);

    // SAFETY: the CPU requirement is forwarded from the caller. `head` has room for three
    // times the bytes decoded into it, which are less than `HEAD + CHUNK`, and `STEP` more.
    unsafe {
        let tables = V::tables();
        while measure && at < len && at - start < HEAD {
            if len - at < SHORT {
                // The rest, no matter how much of it is valid.
                head_len += decode_short(bytes, at, len, head_ptr.add(head_len)).1;
                at = len;
                break;
            }
            let (src, plan) = next_chunk::<V>(&tables, ptr.add(at), len - at, &mut padded);
            head_len += plan.write(src, head_ptr.add(head_len));
            at += plan.len;
        }

        append_head(out, &bytes[..start], (head_ptr, head_len), at - start, len - at);
        // What comes after `head` is not more likely to have an error than anything else.
        decode_rest::<V>(&tables, &bytes[at..], out, !measure);
    }
}

/// `true` if `out` has room for `valid` bytes and whatever the `rest` bytes after those become.
fn has_room(out: &Vec<u8>, valid: usize, rest: usize) -> bool {
    out.capacity() - out.len()
        >= rest.saturating_mul(REPLACEMENT.len()).saturating_add(valid + STEP)
}

/// Make room for `least` bytes and, if there is enough memory, `spare` more: exactly that if `out`
/// is new. If it is a buffer that the caller appends to, grow it like [`Vec::reserve`], so that
/// appending stays linear.
fn reserve(out: &mut Vec<u8>, least: usize, spare: usize) {
    let most = least.saturating_add(spare);
    if out.capacity() == 0 {
        if out.try_reserve_exact(most).is_err() {
            out.reserve_exact(least);
        }
    } else if out.try_reserve(most).is_err() {
        out.reserve(least);
    }
}

/// Append `len` bytes at `ptr` to `out`.
///
/// # Safety
/// `ptr` must be valid for reading `len` bytes, and `out` must have room for them.
#[inline]
unsafe fn append(out: &mut Vec<u8>, ptr: *const u8, len: usize) {
    debug_assert!(out.capacity() - out.len() >= len);
    // SAFETY: forwarded from the caller.
    unsafe {
        copy_exact(ptr, out.as_mut_ptr().add(out.len()), len);
        out.set_len(out.len() + len);
    }
}

/// [`core::ptr::copy_nonoverlapping`], but without a call to `memcpy` for short lengths.
///
/// # Safety
/// Same as [`core::ptr::copy_nonoverlapping`].
#[inline(always)]
unsafe fn copy_exact(src: *const u8, dst: *mut u8, len: usize) {
    // Copies `N` bytes from the start and `N` from the end, which may overlap.
    macro_rules! ends {
        ($n:literal) => {{
            let (first, last) = (*src.cast::<[u8; $n]>(), *src.add(len - $n).cast::<[u8; $n]>());
            dst.cast::<[u8; $n]>().write(first);
            dst.add(len - $n).cast::<[u8; $n]>().write(last);
        }};
    }
    // SAFETY: forwarded from the caller; every access is within `len` bytes.
    unsafe {
        match len {
            0 => {}
            1..4 => {
                *dst = *src;
                *dst.add(len / 2) = *src.add(len / 2);
                *dst.add(len - 1) = *src.add(len - 1);
            }
            4..8 => ends!(4),
            8..17 => ends!(8),
            // Without unaligned loads, copying an array is a call too, unless it is very small.
            17..33 if UNALIGNED => ends!(16),
            33..65 if UNALIGNED => ends!(32),
            _ => core::ptr::copy_nonoverlapping(src, dst, len),
        }
    }
}

/// How far back the sequence that crosses `end` starts (0 to 3 bytes), if the sequences that
/// end before it are valid.
#[inline(always)]
unsafe fn cut_len(ptr: *const u8, end: usize) -> usize {
    // SAFETY: the caller guarantees that `ptr` is valid for reading `end` bytes.
    unsafe {
        if !is_cut(ptr, end) {
            0
        } else if *ptr.add(end - 1) >= 0xC0 {
            1
        } else if *ptr.add(end - 2) >= 0xE0 {
            2
        } else {
            3
        }
    }
}

/// Decode `bytes`, appending to `out`, which must have room for at least `bytes.len()` bytes.
/// `near_error` if there is an error near the start.
///
/// # Safety
/// The CPU must support the backend `V`.
#[inline(always)]
unsafe fn decode_rest<V: Rewrite>(
    t: &V::Tables,
    bytes: &[u8],
    out: &mut Vec<u8>,
    mut near_error: bool,
) {
    let (ptr, len) = (bytes.as_ptr(), bytes.len());
    let mut padded = Padded::uninit();
    let mut exact = MaybeUninit::<[u8; CHUNK_OUTPUT]>::uninit();
    let mut at = 0;
    // SAFETY: the CPU requirement is forwarded from the caller. `out` always has room for at
    // least the rest of the input, which is all that `scan_blocks` can copy.
    unsafe {
        while at < len {
            debug_assert!(out.capacity() - out.len() >= len - at);
            let (valid, complete) = if near_error {
                near_error = false;
                (0, false)
            } else {
                let dst = out.as_mut_ptr().add(out.len());
                let (end, complete) = scan_blocks::<V, _>(ptr.add(at), len - at, 0, CopyTo(dst));
                (end - cut_len(ptr.add(at), end), complete)
            };
            out.set_len(out.len() + valid);
            at += valid;

            // Decode chunks up to the error, and then, if errors have been close together, up to
            // the first chunk without any.
            let mut error_ahead = !complete;
            let dense = valid < 4 * CHUNK;
            while at < len {
                if len - at < SHORT {
                    return append_short(out, &[], &bytes[at..]);
                }
                let (src, plan) = next_chunk::<V>(t, ptr.add(at), len - at, &mut padded);
                at += plan.len;
                let mut dst = out.as_mut_ptr().add(out.len());
                let spare = out.capacity() - out.len();
                let fits = spare >= CHUNK_OUTPUT + (len - at);
                if !fits {
                    // It may well fit still, but without room for what is written past its end.
                    dst = exact.as_mut_ptr().cast();
                    if spare < plan.output_len() + (len - at) {
                        let rest = count::<V>(t, &bytes[at..]);
                        out.reserve_exact(rest.saturating_add(plan.output_len()));
                    }
                }
                let output_len = plan.write(src, dst);
                if fits {
                    out.set_len(out.len() + output_len);
                } else {
                    append(out, dst, output_len);
                }
                if plan.replace != 0 && dense {
                    error_ahead = false;
                } else if plan.replace != 0 || !error_ahead {
                    break;
                }
            }
        }
    }
}

/// The length of `bytes` after decoding, or `usize::MAX`, for which there is never enough memory, if
/// it is more than that.
///
/// # Safety
/// The CPU must support the backend `V`.
#[inline(always)]
unsafe fn count<V: Rewrite>(t: &V::Tables, bytes: &[u8]) -> usize {
    let mut padded = Padded::uninit();
    let (mut at, mut total) = (0, 0_u64);
    while bytes.len() - at >= SHORT {
        let rest = &bytes[at..];
        // SAFETY: the CPU requirement is forwarded from the caller.
        let (_, plan) = unsafe { next_chunk::<V>(t, rest.as_ptr(), rest.len(), &mut padded) };
        total += plan.output_len() as u64;
        at += plan.len;
    }
    total += (bytes.len() - at) as u64;
    while let Err((start, error_len)) = decode_until_error(bytes, at, bytes.len()) {
        let error_len = error_len.unwrap_or(bytes.len() - start);
        total += (REPLACEMENT.len() - error_len) as u64;
        at = start + error_len;
    }
    usize::try_from(total).unwrap_or(usize::MAX)
}

/// How many bytes after an error [`for_each_error`] decodes itself to find the next one, before it
/// leaves that to the backend.
const NEAR: usize = 128;

/// Call `each` with the start and the length of every error in `bytes` from `at`, the start of a
/// sequence. `find_error_block` is that of the backend.
#[allow(dead_code, reason = "most backends have a vector type")]
#[inline(always)]
fn for_each_error(
    bytes: &[u8],
    mut at: usize,
    find_error_block: impl Fn(&[u8]) -> Option<usize>,
    mut each: impl FnMut(usize, usize),
) {
    let len = bytes.len();
    // Errors are often near each other.
    let mut limit = len.min(at + NEAR);
    loop {
        match decode_until_error(bytes, at, limit) {
            Err((start, error_len)) => {
                let error_len = error_len.unwrap_or(len - start);
                each(start, error_len);
                at = start + error_len;
                limit = len.min(at + NEAR);
            }
            Ok(end) if end == len => return,
            Ok(end) => {
                let Some(block) = find_error_block(&bytes[end..]) else {
                    return;
                };
                at = end.max(sequence_start(bytes, len.min(end + block)));
                limit = len;
            }
        }
    }
}

/// [`to_well_formed_into`] for backends without a [`Rewrite`] vector, given their
/// `find_error_block`.
#[allow(dead_code, reason = "most backends have a vector type")]
#[inline]
pub(crate) fn to_well_formed_by_span(
    bytes: &[u8],
    block: usize,
    out: &mut Vec<u8>,
    find_error_block: impl Fn(&[u8]) -> Option<usize>,
) {
    let len = bytes.len();
    let first = sequence_start(bytes, block.min(len));
    let mut head = MaybeUninit::<[u8; 3 * (HEAD + 3)]>::uninit();
    let head = head.as_mut_ptr().cast::<u8>();
    let measure = !has_room(out, first, len - first);
    let limit = if measure { len.min(first + HEAD) } else { first };
    // SAFETY: `head` has room for 3 bytes for each of those that are decoded into it.
    let mut at = unsafe {
        let (at, head_len) = decode_short(bytes, first, limit, head);
        append_head(out, &bytes[..first], (head, head_len), at - first, len - at);
        at
    };

    // How much room there is if there are no more errors.
    let mut spare = out.capacity() - out.len() - (len - at);
    for_each_error(bytes, at, &find_error_block, |start, error_len| {
        let valid = &bytes[at..start];
        at = start + error_len;
        let grown = REPLACEMENT.len() - error_len;
        if spare < grown {
            // The estimate was too low: count. This is at most twice the length of the input.
            let mut more = grown;
            for_each_error(bytes, at, &find_error_block, |_, error_len| {
                more += REPLACEMENT.len() - error_len;
            });
            out.reserve_exact(more.saturating_add(valid.len() + error_len + (len - at)));
            spare = more;
        }
        spare -= grown;
        // SAFETY: there is room for both.
        unsafe {
            append(out, valid.as_ptr(), valid.len());
            out.as_mut_ptr().add(out.len()).cast::<[u8; 3]>().write(REPLACEMENT);
            out.set_len(out.len() + REPLACEMENT.len());
        }
    });
    out.extend_from_slice(&bytes[at..]);
}
