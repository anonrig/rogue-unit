//! Portable (non-SIMD) UTF-16 code: the fallback backend, and what the SIMD backends use for
//! inputs shorter than a vector.
//!
//! Works on 4 code units at a time in a `u64`, always loaded as little-endian, so that code
//! unit `k` is in bits `16 * k..16 * k + 16` whatever the byte order of the CPU. `LE` is the
//! byte order of the code units in memory: without it, the bytes in each lane are swapped.
//!
//! Some CPUs without SIMD have no unaligned loads either, and need 15 instructions to do the
//! same (see [`UNALIGNED`]). With `ALIGNED`, functions only use aligned words. They go to the
//! first one, and past the last one, one code unit at a time.

use super::simd::REPLACEMENT;
use crate::{arch::UNALIGNED, utf8::unlikely};

#[inline(always)]
pub(crate) const fn is_surrogate(unit: u16) -> bool {
    unit & 0xF800 == 0xD800
}

#[inline(always)]
pub(crate) const fn is_high(unit: u16) -> bool {
    unit & 0xFC00 == 0xD800
}

#[inline(always)]
pub(crate) const fn is_low(unit: u16) -> bool {
    unit & 0xFC00 == 0xDC00
}

/// The code unit at `ptr`.
///
/// # Safety
/// `ptr` must be valid for reading a code unit. It need not be aligned.
#[inline(always)]
pub(crate) unsafe fn read<const LE: bool>(ptr: *const u16) -> u16 {
    // SAFETY: forwarded from the caller.
    unsafe { read_unit::<LE, false>(ptr) }
}

/// Write `unit` to `ptr`.
///
/// # Safety
/// `ptr` must be valid for writing a code unit. It need not be aligned.
#[inline(always)]
pub(crate) unsafe fn write<const LE: bool>(ptr: *mut u16, unit: u16) {
    // SAFETY: forwarded from the caller.
    unsafe { write_unit::<LE, false>(ptr, unit) };
}

/// [`read`], from a multiple of 2 if `ALIGNED`.
#[inline(always)]
unsafe fn read_unit<const LE: bool, const ALIGNED: bool>(ptr: *const u16) -> u16 {
    // SAFETY: forwarded from the caller.
    let unit = unsafe { if ALIGNED { ptr.read() } else { ptr.read_unaligned() } };
    if LE { u16::from_le(unit) } else { u16::from_be(unit) }
}

/// [`write()`], to a multiple of 2 if `ALIGNED`.
#[inline(always)]
unsafe fn write_unit<const LE: bool, const ALIGNED: bool>(ptr: *mut u16, unit: u16) {
    let unit = if LE { unit.to_le() } else { unit.to_be() };
    // SAFETY: forwarded from the caller.
    unsafe { if ALIGNED { ptr.write(unit) } else { ptr.write_unaligned(unit) } };
}

/// The 4 code units at `ptr`, which must be a multiple of 8 if `ALIGNED`.
#[inline(always)]
unsafe fn read_word<const ALIGNED: bool>(ptr: *const u16) -> u64 {
    let ptr = ptr.cast::<u64>();
    // SAFETY: forwarded from the caller.
    u64::from_le(unsafe { if ALIGNED { ptr.read() } else { ptr.read_unaligned() } })
}

/// Write 4 code units to `ptr`, which must be a multiple of 2 if `ALIGNED`.
#[inline(always)]
unsafe fn write_word<const ALIGNED: bool>(ptr: *mut u16, word: u64) {
    let word = word.to_le();
    // SAFETY: forwarded from the caller.
    unsafe {
        if !ALIGNED {
            ptr.cast::<u64>().write_unaligned(word);
        } else if ptr.cast::<u64>().is_aligned() {
            ptr.cast::<u64>().write(word);
        } else {
            ptr.cast::<[u16; 4]>().write(core::mem::transmute::<u64, [u16; 4]>(word));
        }
    }
}

/// How many code units it is from the last multiple of 8 to `ptr`.
#[inline(always)]
fn past_word(ptr: *const u16) -> usize {
    ptr.addr() % 8 / 2
}

/// The lowest bit of each lane.
const LOW_BITS: u64 = 0x0001_0001_0001_0001;
/// The highest bit of each lane.
const HIGH_BITS: u64 = LOW_BITS << 15;

/// `unit` in every lane of a word of code units.
#[inline(always)]
const fn lanes<const LE: bool>(unit: u16) -> u64 {
    LOW_BITS * (if LE { unit } else { unit.swap_bytes() }) as u64
}

/// Lanes that are zero iff the lane of `word` is a surrogate.
#[inline(always)]
const fn non_surrogate<const LE: bool>(word: u64) -> u64 {
    (word & lanes::<LE>(0xF800)) ^ lanes::<LE>(0xD800)
}

/// `true` if any of the 4 code units is a surrogate.
#[inline(always)]
const fn has_surrogate<const LE: bool>(word: u64) -> bool {
    let x = non_surrogate::<LE>(word);
    // The classic "has a zero lane" test. It can misreport a lane only above a lane that
    // really is zero (through the borrow), so the answer for the whole word is exact.
    x.wrapping_sub(LOW_BITS) & !x & HIGH_BITS != 0
}

/// The high and the low surrogates of the 4 code units, as the highest bit of each lane.
#[inline(always)]
const fn classify<const LE: bool>(word: u64) -> (u64, u64) {
    let x = non_surrogate::<LE>(word);
    // Exact for every lane: nothing carries out of one.
    let surrogate = !(((x & !HIGH_BITS) + !HIGH_BITS) | x) & HIGH_BITS;
    // Bit 10 tells the two apart. It is bit 2 of a lane with swapped bytes.
    let low = word << (if LE { 5 } else { 13 });
    (surrogate & !low, surrogate & low)
}

/// What 16 code units are like.
enum Group {
    /// There are no surrogates, and no high surrogate before the first one.
    Clean,
    /// Every code unit matches the one before it. The last one is a high surrogate if `carry`
    /// is not 0.
    Paired { carry: u64 },
    /// There is a lone surrogate, which can be the one before the first of these.
    Broken,
}

/// The `carry` for [`classify_group`], given whether a high surrogate is before the group.
#[inline(always)]
const fn carry(after_high: bool) -> u64 {
    (after_high as u64) << 15
}

/// Classify the 16 code units in `words`. `carry` is 0 unless a high surrogate is before them.
#[inline(always)]
const fn classify_group<const LE: bool>(words: [u64; 4], carry: u64) -> Group {
    let [a, b, c, d] = words;
    let any = {
        let [a, b, c, d] = [
            non_surrogate::<LE>(a),
            non_surrogate::<LE>(b),
            non_surrogate::<LE>(c),
            non_surrogate::<LE>(d),
        ];
        // See `has_surrogate`.
        ((a.wrapping_sub(LOW_BITS) & !a) | (b.wrapping_sub(LOW_BITS) & !b))
            | ((c.wrapping_sub(LOW_BITS) & !c) | (d.wrapping_sub(LOW_BITS) & !d))
    };
    if carry | (any & HIGH_BITS) == 0 {
        return Group::Clean;
    }
    let ((h0, l0), (h1, l1)) = (classify::<LE>(a), classify::<LE>(b));
    let ((h2, l2), (h3, l3)) = (classify::<LE>(c), classify::<LE>(d));
    // The high surrogates, moved to the code unit after them, should be the low ones.
    let mismatch = (((h0 << 16) | carry) ^ l0)
        | (((h1 << 16) | (h0 >> 48)) ^ l1)
        | (((h2 << 16) | (h1 >> 48)) ^ l2)
        | (((h3 << 16) | (h2 >> 48)) ^ l3);
    if mismatch == 0 { Group::Paired { carry: h3 >> 48 } } else { Group::Broken }
}

/// The 4 words at `ptr`, which must be a multiple of 8 if `ALIGNED`.
#[inline(always)]
unsafe fn read_group<const ALIGNED: bool>(ptr: *const u16) -> [u64; 4] {
    // SAFETY: forwarded from the caller.
    unsafe {
        [
            read_word::<ALIGNED>(ptr),
            read_word::<ALIGNED>(ptr.add(4)),
            read_word::<ALIGNED>(ptr.add(8)),
            read_word::<ALIGNED>(ptr.add(12)),
        ]
    }
}

/// Index of the first lone surrogate in the `len` code units at `ptr`, from `at`, which must
/// not be in the middle of a pair.
#[inline(always)]
unsafe fn find_lone_by_unit<const LE: bool, const ALIGNED: bool>(
    ptr: *const u16,
    len: usize,
    mut at: usize,
) -> Option<usize> {
    // SAFETY: forwarded from the caller; only code units before `len` are read.
    unsafe {
        while at < len {
            let unit = read_unit::<LE, ALIGNED>(ptr.add(at));
            if !is_surrogate(unit) {
                at += 1;
            } else if is_high(unit)
                && at + 1 < len
                && is_low(read_unit::<LE, ALIGNED>(ptr.add(at + 1)))
            {
                at += 2;
            } else {
                return Some(at);
            }
        }
    }
    None
}

/// Words that have all of the `len` code units (less than 8) at `ptr`, some of them twice. Lanes
/// that are left over are 0.
#[inline(always)]
unsafe fn read_short(ptr: *const u16, len: usize) -> [u64; 2] {
    debug_assert!(len < 8);
    // SAFETY: forwarded from the caller; every load is within `len` code units.
    unsafe {
        if len >= 4 {
            [read_word::<false>(ptr), read_word::<false>(ptr.add(len - 4))]
        } else if len >= 2 {
            let read = |ptr: *const u16| u32::from_le(ptr.cast::<u32>().read_unaligned());
            [u64::from(read(ptr)), u64::from(read(ptr.add(len - 2)))]
        } else if len == 1 {
            [u64::from(u16::from_le(ptr.read_unaligned())), 0]
        } else {
            [0; 2]
        }
    }
}

/// [`find_lone`] for less than 8 code units: small enough to be inlined.
///
/// # Safety
/// Same as [`find_lone`].
#[inline(always)]
pub(crate) unsafe fn find_lone_short<const LE: bool>(ptr: *const u16, len: usize) -> Option<usize> {
    // SAFETY: forwarded from the caller.
    unsafe {
        let [a, b] = read_short(ptr, len);
        if !has_surrogate::<LE>(a) & !has_surrogate::<LE>(b) {
            return None;
        }
        unlikely();
        find_lone_by_unit::<LE, false>(ptr, len, 0)
    }
}

/// Index of the first lone surrogate in the `len` code units at `ptr`.
///
/// # Safety
/// `ptr` must be valid for reading `len` code units. It need not be aligned.
#[inline]
pub(crate) unsafe fn find_lone<const LE: bool>(ptr: *const u16, len: usize) -> Option<usize> {
    // SAFETY: forwarded from the caller.
    unsafe {
        if UNALIGNED || !ptr.is_aligned() {
            find_lone_in::<LE, false>(ptr, len)
        } else {
            find_lone_in::<LE, true>(ptr, len)
        }
    }
}

/// See [`find_lone`]. `ptr` must be a multiple of 2 if `ALIGNED`.
#[inline(always)]
unsafe fn find_lone_in<const LE: bool, const ALIGNED: bool>(
    ptr: *const u16,
    len: usize,
) -> Option<usize> {
    let mut at = 0;
    // SAFETY: forwarded from the caller; only code units before `len` are read.
    unsafe {
        let mut after_high = false;
        while ALIGNED && at < len && past_word(ptr.add(at)) != 0 {
            let unit = read_unit::<LE, ALIGNED>(ptr.add(at));
            if is_low(unit) != after_high {
                return Some(at - usize::from(after_high));
            }
            after_high = is_high(unit);
            at += 1;
        }
        let mut carry = carry(after_high);
        while at + 16 <= len {
            match classify_group::<LE>(read_group::<ALIGNED>(ptr.add(at)), carry) {
                Group::Clean => {}
                Group::Paired { carry: next } => carry = next,
                Group::Broken => break,
            }
            at += 16;
        }
        if carry != 0 {
            // Go back to the high surrogate.
            return find_lone_by_unit::<LE, ALIGNED>(ptr, len, at - 1);
        }
        while at + 4 <= len && !has_surrogate::<LE>(read_word::<ALIGNED>(ptr.add(at))) {
            at += 4;
        }
        // Less than 4 are left: look at the last 4, some of which have been looked at before.
        if !ALIGNED
            && at + 4 > len
            && len >= 4
            && !has_surrogate::<LE>(read_word::<false>(ptr.add(len - 4)))
        {
            return None;
        }
        find_lone_by_unit::<LE, ALIGNED>(ptr, len, at)
    }
}

/// [`fix`] for a few code units.
///
/// # Safety
/// Same as [`fix`].
#[inline]
pub(crate) unsafe fn fix_short<const LE: bool, const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: forwarded from the caller.
    unsafe {
        let at = finish_pair::<LE, IN_PLACE>(src, dst, len, start);
        fix_by_unit::<LE, IN_PLACE, false>(src, dst, len, at, len);
    }
}

/// Replace lone surrogates in `src[start..len]`, writing the result to `dst[start..len]`.
///
/// # Safety
/// Same as [`super::simd::fix`] without the CPU requirement.
#[inline]
pub(crate) unsafe fn fix<const LE: bool, const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: forwarded from the caller.
    unsafe {
        if UNALIGNED || !src.is_aligned() || !dst.is_aligned() {
            fix_in::<LE, IN_PLACE, false>(src, dst, len, start);
        } else {
            fix_in::<LE, IN_PLACE, true>(src, dst, len, start);
        }
    }
}

/// How many code units [`fix`] does one by one after a lone surrogate.
const CAREFUL: usize = 128;

/// See [`fix`]. `src` and `dst` must be multiples of 2 if `ALIGNED`.
#[inline(always)]
unsafe fn fix_in<const LE: bool, const IN_PLACE: bool, const ALIGNED: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: forwarded from the caller; every access is within `start..len`, except for the
    // code unit before `start`, if there is one.
    unsafe {
        let mut at = finish_pair::<LE, IN_PLACE>(src, dst, len, start);
        let mut careful = 0;
        loop {
            // One by one, up to the first whole word.
            let mut end = at;
            // Where there is more than one lone surrogate, there are likely to be others.
            let mut enough = 2;
            loop {
                end += careful;
                if ALIGNED {
                    end += (4 - past_word(src.wrapping_add(end))) % 4;
                }
                end = end.min(len);
                let lone;
                (at, lone) = fix_by_unit::<LE, IN_PLACE, ALIGNED>(src, dst, len, at, end);
                if lone < enough || end == len {
                    break;
                }
                (careful, enough) = (CAREFUL, 1);
            }

            // Whole groups, up to the next lone surrogate. If the last pair crosses `end`, its
            // second half is part of the first group.
            let mut carry = carry(at > end);
            at = end;
            let mut broken = false;
            while at + 16 <= len {
                let words = read_group::<ALIGNED>(src.add(at));
                match classify_group::<LE>(words, carry) {
                    Group::Clean => carry = 0,
                    Group::Paired { carry: next } => carry = next,
                    Group::Broken => {
                        broken = true;
                        break;
                    }
                }
                if !IN_PLACE {
                    for (k, word) in words.into_iter().enumerate() {
                        write_word::<ALIGNED>(dst.add(at + 4 * k), word);
                    }
                }
                at += 16;
            }
            // Go back to the high surrogate before `at`, if there is one.
            at -= usize::from(carry != 0);
            if !broken {
                fix_by_unit::<LE, IN_PLACE, ALIGNED>(src, dst, len, at, len);
                return;
            }
            careful = CAREFUL;
        }
    }
}

/// Write the code unit at `start` if it is the second half of a pair. Returns the index after that.
#[inline(always)]
unsafe fn finish_pair<const LE: bool, const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) -> usize {
    // SAFETY: forwarded from the caller; if `start` is not 0, there is a code unit before it.
    unsafe {
        if start == 0 || start == len || !is_high(read::<LE>(src.add(start - 1))) {
            return start;
        }
        let unit = read::<LE>(src.add(start));
        if !is_low(unit) {
            return start;
        }
        if !IN_PLACE {
            write::<LE>(dst.add(start), unit);
        }
        start + 1
    }
}

/// [`fix`] from `at`, which must not be in the middle of a pair, to `end`, or the code unit after
/// it if that is the second half of a pair. Returns where it stopped, and how many lone surrogates
/// there were. Both pointers must be multiples of 2 if `ALIGNED`.
#[inline(always)]
unsafe fn fix_by_unit<const LE: bool, const IN_PLACE: bool, const ALIGNED: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    mut at: usize,
    end: usize,
) -> (usize, usize) {
    let mut lone = 0;
    // SAFETY: forwarded from the caller; every access is within `at..len`.
    unsafe {
        while at < end {
            // How far it is into a word.
            let past = if ALIGNED { past_word(src.add(at)) } else { 0 };
            while past == 0 && at + 4 <= end {
                let word = read_word::<ALIGNED>(src.add(at));
                if has_surrogate::<LE>(word) {
                    break;
                }
                if !IN_PLACE {
                    write_word::<ALIGNED>(dst.add(at), word);
                }
                at += 4;
            }
            // The rest of the word which made it stop, before trying whole words again.
            let stop = end.min(at + 4 - past);
            while at < stop {
                let unit = read_unit::<LE, ALIGNED>(src.add(at));
                let mut units = 1;
                if !is_surrogate(unit) {
                    if !IN_PLACE {
                        write_unit::<LE, ALIGNED>(dst.add(at), unit);
                    }
                } else if is_high(unit)
                    && at + 1 < len
                    && is_low(read_unit::<LE, ALIGNED>(src.add(at + 1)))
                {
                    if !IN_PLACE {
                        write_unit::<LE, ALIGNED>(dst.add(at), unit);
                        let low = read_unit::<LE, ALIGNED>(src.add(at + 1));
                        write_unit::<LE, ALIGNED>(dst.add(at + 1), low);
                    }
                    units = 2;
                } else {
                    write_unit::<LE, ALIGNED>(dst.add(at), REPLACEMENT);
                    lone += 1;
                }
                at += units;
            }
        }
    }
    (at, lone)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::vec::Vec;

    /// `ALIGNED` is only used on CPUs without unaligned loads, which not many tests run on.
    #[test]
    fn aligned_matches_unaligned() {
        const UNITS: [u16; 8] = [0x61, 0xD7FF, 0xD800, 0xDBFF, 0xDC00, 0xDFFF, 0xE000, 0xFFFF];
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut random = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as usize % below
        };
        for _ in 0..if cfg!(miri) { 30 } else { 20_000 } {
            // From mostly lone surrogates to none.
            let (len, rarity) = (random(200), [1, 3, 20, 500][random(4)]);
            let mut src = Vec::with_capacity(len + 2);
            while src.len() < len {
                match random(rarity) {
                    0 => src.push(UNITS[random(8)]),
                    1 => src.extend([0xD83D, 0xDE00]),
                    _ => src.push(0x61),
                }
            }
            // Every alignment, for both pointers.
            let (from, to) = (random(4).min(src.len()), random(4));
            let s = &src[from..];
            let (ptr, len) = (s.as_ptr(), s.len());
            let start = random(len + 1);
            let mut expected = s.to_vec();
            let mut in_place = src.clone();
            let mut copied = std::vec![0; to + len];
            copied[to..][..start].copy_from_slice(&s[..start]);
            // SAFETY: the pointers are those of slices with these lengths.
            unsafe {
                let first = find_lone_in::<true, false>(ptr, len);
                assert_eq!(find_lone_in::<true, true>(ptr, len), first, "{s:04X?}");
                let buf = expected.as_mut_ptr();
                fix_in::<true, true, false>(buf, buf, len, start);
                let buf = in_place[from..].as_mut_ptr();
                fix_in::<true, true, true>(buf, buf, len, start);
                fix_in::<true, false, true>(ptr, copied[to..].as_mut_ptr(), len, start);
            }
            assert_eq!(in_place[from..], expected, "{s:04X?} from {start}");
            assert_eq!(copied[to..], expected, "{s:04X?} from {start}");
        }
    }
}
