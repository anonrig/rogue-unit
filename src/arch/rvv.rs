//! RISC-V 64-bit Vector Extension (RVV 1.0) backend.
//!
//! Works on stable Rust (MSRV 1.89+) via vector-length-agnostic inline assembly
//! (`.option arch, +v`), running unchanged across 128-, 256-, 512-, and 1024-bit RVV
//! implementations (`SiFive`, `SpacemiT` K1, T-Head C910/C920, RVA23).
//!
//! Selected at compile time when `-C target-feature=+v` (or RVA23) is enabled, and
//! otherwise detected at run time on Linux (`std` feature) via `getauxval(AT_HWCAP)` bit
//! `'V' - 'A'` (21), cached in an atomic.
//!
//! There are no vector types for this on stable Rust, so this does not use the generic kernels.
//! Instead, each tier is a loop in assembly over *chunks*, which are as long as the registers
//! allow, and the Rust code around those loops picks the tiers in the same way as
//! [`crate::utf8::simd::scan_blocks`] and [`crate::utf16::simd::fix`] do. What those say about
//! the tiers goes for the ones here too. Some things are different:
//!
//! - The general UTF-8 tier uses comparisons, which can be combined as bit masks for next to
//!   nothing, and no lookups. On the CPUs most of these boards have (`SpacemiT` X60, T-Head C908),
//!   one `vrgather.vv` takes as long as three comparisons.
//! - Registers are used in groups of 8 (`m8`), because finding out in a scalar register whether to
//!   leave a loop is expensive, and because a comparison takes less time per byte that way.
//! - Everything is loaded as bytes, which never need to be aligned. Surrogates are told by the high
//!   bytes of code units, in both byte orders.

use core::{arch::asm, ptr::null_mut};

use crate::{
    utf8,
    utf16::{
        scalar::{is_high, is_low, read, write},
        simd::REPLACEMENT,
    },
};

/// `true` if the CPU supports RISC-V Vector Extension 1.0 (`V`).
#[inline(always)]
pub(crate) fn has_rvv() -> bool {
    #[cfg(target_feature = "v")]
    {
        true
    }
    #[cfg(all(not(target_feature = "v"), target_os = "linux", feature = "std"))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        static CACHED: AtomicU8 = AtomicU8::new(0);
        match CACHED.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                unsafe extern "C" {
                    fn getauxval(kind: usize) -> usize;
                }
                const AT_HWCAP: usize = 16;
                const HWCAP_ISA_V: usize = 1 << (b'V' - b'A');
                // SAFETY: `getauxval` is provided by glibc and musl on Linux and never faults.
                let supported = (unsafe { getauxval(AT_HWCAP) } & HWCAP_ISA_V) != 0;
                CACHED.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
                supported
            }
        }
    }
    #[cfg(all(not(target_feature = "v"), not(all(target_os = "linux", feature = "std"))))]
    {
        false
    }
}

// SAFETY (for every `asm!` block in this file): the callers guarantee that the CPU supports RVV
// 1.0, and that the memory described in the documentation of each function is valid. `vl` is never
// more than what is left of that. `clobber_abi("C")` declares all caller-saved registers and all
// vector registers (`v0..v31`, `vl`, `vtype`) as clobbered.

/// Most chunks to do in a tier before trying a cheaper one again.
const MAX_CHUNKS: usize = 16;

/// How many general runs to do, at most, before trying a cheaper tier again.
const MAX_PENALTY: u32 = 8;

/// How many chunks without any lone surrogates there must be before not looking for them anymore.
const CAREFUL_CHUNKS: usize = 4;

/// The number of ASCII bytes at the start of the `len` bytes at `ptr`.
#[inline(always)]
unsafe fn ascii_len(ptr: *const u8, len: usize) -> usize {
    let end: *const u8;
    // SAFETY: see above; `ptr` is valid for reading `len` bytes.
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            "2:",
            "vsetvli t0, a1, e8, m8, ta, ma",
            "vle8.v  v8, (a0)",
            "vmslt.vx v0, v8, zero",
            "vfirst.m t1, v0",
            "bgez    t1, 3f",
            "sub     a1, a1, t0",
            "add     a0, a0, t0",
            "bnez    a1, 2b",
            "li      t1, 0",
            "3:",
            "add     a0, a0, t1",
            ".option pop",
            inout("a0") ptr => end,
            in("a1") len,
            clobber_abi("C"),
            options(readonly, nostack)
        );
        end.offset_from_unsigned(ptr)
    }
}

/// How far a tier got.
#[derive(Clone, Copy)]
struct Run {
    /// The number of bytes it found nothing wrong with. The last sequence in them can be cut.
    done: usize,
    /// If the chunk after those has an error, or something this tier does not cover, where the
    /// first such byte is in it.
    failed: Option<usize>,
}

impl Run {
    #[inline(always)]
    unsafe fn new(start: *const u8, end: *const u8, first: isize) -> Self {
        // SAFETY: the caller guarantees that `end` was derived from `start`.
        let done = unsafe { end.offset_from_unsigned(start) };
        Self { done, failed: usize::try_from(first).ok() }
    }
}

/// The 2-byte tier on at most `chunks` chunks of the `len > 0` bytes at `ptr`, which must be the
/// start of a sequence.
#[inline(never)]
unsafe fn two_byte(ptr: *const u8, len: usize, chunks: usize) -> Run {
    let (end, first): (*const u8, isize);
    // SAFETY: see above; `ptr` is valid for reading `len` bytes.
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            "li      t3, -0x40",           // continuation bytes are less than 0xC0 (signed)
            "li      t4, 0xBF",
            "li      t5, 0xDF",
            "li      t6, 0x40",
            // There is no lead before the first chunk.
            "vsetvli t0, a1, e8, m8, ta, ma",
            "vle8.v  v8, (a0)",
            "vslide1up.vx v16, v8, zero",
            "j       3f",
            "2:",
            "vsetvli t0, a1, e8, m8, ta, ma",
            "addi    t1, a0, -1",
            "vle8.v  v8, (a0)",
            "vle8.v  v16, (t1)",
            "3:",
            "vmslt.vx v0, v8, t3",         // a continuation byte ...
            "vmsgtu.vx v1, v16, t4",       // ... if and only if it comes after a lead
            "vmxor.mm v0, v0, v1",
            "vmsgtu.vx v1, v8, t5",        // 0xE0 and above
            "vadd.vx v16, v8, t6",
            "vmsleu.vi v2, v16, 1",        // 0xC0 and 0xC1
            "vmor.mm v1, v1, v2",
            "vmor.mm v0, v0, v1",
            "vfirst.m t1, v0",
            "bgez    t1, 4f",
            "sub     a1, a1, t0",
            "add     a0, a0, t0",
            "addi    a2, a2, -1",
            "beqz    a1, 4f",
            "bnez    a2, 2b",
            "4:",
            ".option pop",
            inout("a0") ptr => end,
            in("a1") len,
            in("a2") chunks,
            out("t1") first,
            clobber_abi("C"),
            options(readonly, nostack)
        );
        Run::new(ptr, end, first)
    }
}

/// The 1- and 3-byte tier. Same as [`two_byte`] otherwise.
#[inline(never)]
unsafe fn three_byte(ptr: *const u8, len: usize, chunks: usize) -> Run {
    let (end, first): (*const u8, isize);
    // SAFETY: see above; `ptr` is valid for reading `len` bytes.
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            "li      t3, -0x40",           // continuation bytes are less than 0xC0 (signed)
            "li      t4, 0xDF",
            "li      t5, 0xEF",
            "li      t6, 0x40",
            "li      a3, 0x20",
            "li      a4, 0xED",
            // There is no lead before the first chunk.
            "vsetvli t0, a1, e8, m8, ta, ma",
            "vle8.v  v8, (a0)",
            "vslide1up.vx v16, v8, zero",
            "vslide1up.vx v24, v16, zero",
            "j       3f",
            "2:",
            "vsetvli t0, a1, e8, m8, ta, ma",
            "addi    t1, a0, -1",
            "addi    t2, a0, -2",
            "vle8.v  v8, (a0)",
            "vle8.v  v16, (t1)",
            "vle8.v  v24, (t2)",
            "3:",
            "vmaxu.vv v16, v16, v24",
            "vmslt.vx v0, v8, t3",         // a continuation byte ...
            "vmsgtu.vx v1, v16, t4",       // ... if and only if it is one or two after a lead
            "vmxor.mm v0, v0, v1",
            "vmsgtu.vx v1, v8, t5",        // 0xF0 and above
            "vadd.vx v16, v8, t6",
            "vmsleu.vx v2, v16, a3",       // 0xC0..=0xE0
            "vmseq.vx v3, v8, a4",         // 0xED
            "vmor.mm v0, v0, v1",
            "vmor.mm v2, v2, v3",
            "vmor.mm v0, v0, v2",
            "vfirst.m t1, v0",
            "bgez    t1, 4f",
            "sub     a1, a1, t0",
            "add     a0, a0, t0",
            "addi    a2, a2, -1",
            "beqz    a1, 4f",
            "bnez    a2, 2b",
            "4:",
            ".option pop",
            inout("a0") ptr => end,
            in("a1") len,
            in("a2") chunks,
            out("t1") first,
            clobber_abi("C"),
            options(readonly, nostack)
        );
        Run::new(ptr, end, first)
    }
}

/// The general tier. Same as [`two_byte`] otherwise.
#[inline(never)]
unsafe fn general(ptr: *const u8, len: usize, chunks: usize) -> Run {
    let (end, first): (*const u8, isize);
    // SAFETY: see above; `ptr` is valid for reading `len` bytes.
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            "li      t3, -0x40",           // continuation bytes are less than 0xC0 (signed)
            "li      t4, 0xBF",
            "li      t5, 0xDF",
            "li      t6, 0xEF",
            "li      a3, 0xE0",
            "li      a4, 0xED",
            "li      a5, 0xF0",
            "li      a6, 0xF4",
            "li      a7, 0x40",
            "li      t2, -0x60",           // 0xA0 (signed)
            // There is no lead before the first chunk.
            "vsetvli t0, a1, e8, m8, ta, ma",
            "vle8.v  v8, (a0)",
            "vslide1up.vx v16, v8, zero",
            "vslide1up.vx v24, v16, zero",
            "vslide1up.vx v0, v24, zero",
            "vmsgtu.vx v0, v0, t6",
            "vmsgtu.vx v1, v24, t5",
            "vmor.mm v0, v0, v1",
            "j       3f",
            "2:",
            "vsetvli t0, a1, e8, m8, ta, ma",
            "addi    t1, a0, -3",
            "vle8.v  v24, (t1)",
            "addi    t1, a0, -2",
            "vle8.v  v16, (t1)",
            "vmsgtu.vx v0, v24, t6",       // the fourth byte of a sequence
            "vmsgtu.vx v1, v16, t5",       // the third one
            "addi    t1, a0, -1",
            "vle8.v  v16, (t1)",
            "vle8.v  v8, (a0)",
            "vmor.mm v0, v0, v1",
            "3:",
            "vmsgtu.vx v1, v16, t4",       // the second one
            "vmslt.vx v2, v8, t3",
            "vmor.mm v0, v0, v1",
            "vmxor.mm v0, v0, v2",         // continuation bytes are there and nowhere else
            // The second bytes that some leads do not allow.
            "vmslt.vx v1, v8, t2",         // below 0xA0
            "vmseq.vx v2, v16, a3",
            "vmseq.vx v3, v16, a4",
            "vmand.mm v2, v2, v1",
            "vmandn.mm v3, v3, v1",
            "vmor.mm v2, v2, v3",
            "vmor.mm v0, v0, v2",
            "li      t1, -0x70",
            "vmslt.vx v1, v8, t1",         // below 0x90
            "vmseq.vx v2, v16, a5",
            "vmseq.vx v3, v16, a6",
            "vmand.mm v2, v2, v1",
            "vmandn.mm v3, v3, v1",
            "vmor.mm v2, v2, v3",
            "vmor.mm v0, v0, v2",
            // The bytes that are never allowed.
            "vmsgtu.vx v1, v8, a6",        // 0xF5 and above
            "vadd.vx v16, v8, a7",
            "vmsleu.vi v2, v16, 1",        // 0xC0 and 0xC1
            "vmor.mm v1, v1, v2",
            "vmor.mm v0, v0, v1",
            "vfirst.m t1, v0",
            "bgez    t1, 4f",
            "sub     a1, a1, t0",
            "add     a0, a0, t0",
            "addi    a2, a2, -1",
            "beqz    a1, 4f",
            "bnez    a2, 2b",
            "4:",
            ".option pop",
            inout("a0") ptr => end,
            in("a1") len,
            in("a2") chunks,
            out("t1") first,
            clobber_abi("C"),
            options(readonly, nostack)
        );
        Run::new(ptr, end, first)
    }
}

/// See [`utf8::simd::find_error_block`].
///
/// # Safety
/// The CPU must support RVV 1.0 (`V`).
#[inline]
pub(crate) unsafe fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: forwarded from the caller.
    unsafe {
        let ascii = ascii_len(bytes.as_ptr(), bytes.len());
        // This call is not inlined, so ASCII does not need a stack frame.
        if ascii == bytes.len() { None } else { find_error_from(bytes, ascii) }
    }
}

/// [`utf8_find_error_block`] from `at`, the start of a sequence, before which everything is valid.
///
/// # Safety
/// The CPU must support RVV 1.0 (`V`).
#[inline(never)]
unsafe fn find_error_from(bytes: &[u8], mut at: usize) -> Option<usize> {
    let (ptr, len) = (bytes.as_ptr(), bytes.len());
    // Chunks in the next run. It starts small so that early errors are found early.
    let mut chunks = 1;
    // General runs to do before the next attempt at a narrow tier.
    let mut wait = 0u32;
    let mut penalty = 0;
    while at < len {
        // SAFETY: forwarded from the caller; `at <= len`.
        unsafe {
            if bytes[at] < 0x80 {
                let ascii = ascii_len(ptr.add(at), len - at);
                at += ascii;
                if at == len {
                    return None;
                }
                // The next character that is not ASCII may well be on its own, so it is not worth
                // it to stay in the tier for it.
                if ascii >= 128 {
                    (chunks, wait) = (1, 0);
                }
            }
            let narrow = match bytes[at] {
                0xC2..=0xDF if wait == 0 => Some(two_byte(ptr.add(at), len - at, chunks)),
                0xE1..=0xEF if wait == 0 => Some(three_byte(ptr.add(at), len - at, chunks)),
                _ => None,
            };
            wait = wait.saturating_sub(1);
            let run = match narrow {
                Some(run) if run.failed.is_none() => run,
                // Back off from mixed text, where the narrow tiers keep failing early.
                Some(run) if run.done > 0 => {
                    (penalty, wait) = (1, 1);
                    run
                }
                _ => {
                    if narrow.is_some() {
                        penalty = (2 * penalty + 1).min(MAX_PENALTY);
                        wait = penalty;
                    }
                    let run = general(ptr.add(at), len - at, chunks);
                    if let Some(failed) = run.failed {
                        return Some(at + run.done + failed);
                    }
                    run
                }
            };
            chunks = (chunks * 2).min(MAX_CHUNKS);
            at += run.done;
            // Go back to the start of the sequence that is cut, if there is one.
            let cut = match bytes[..at] {
                [.., 0xC0..=0xFF] => 1,
                [.., 0xE0..=0xFF, _] => 2,
                [.., 0xF0..=0xFF, _, _] => 3,
                _ => 0,
            };
            if at == len {
                return if cut > 0 { Some(len) } else { None };
            }
            at -= cut;
        }
    }
    None
}

/// See [`utf8::locate_error_scalar`].
///
/// # Safety
/// The CPU must support RVV 1.0 (`V`).
#[inline]
pub(crate) unsafe fn utf8_locate_error(bytes: &[u8], block: usize) -> utf8::Utf8Error {
    utf8::locate_error_scalar(bytes, block)
}

/// See [`utf8::lossy::to_well_formed_by_span`].
///
/// # Safety
/// The CPU must support RVV 1.0 (`V`).
#[cfg(feature = "alloc")]
#[inline]
pub(crate) unsafe fn utf8_to_well_formed_into(
    bytes: &[u8],
    block: usize,
    out: &mut alloc::vec::Vec<u8>,
) {
    // SAFETY: forwarded from the caller.
    let find_error_block = |bytes: &[u8]| unsafe { utf8_find_error_block(bytes) };
    utf8::lossy::to_well_formed_by_span(bytes, block, out, find_error_block);
}

/// A mask of the high bytes of code units in memory, as the value of each byte of the mask.
const fn high_bytes<const LE: bool>() -> usize {
    if LE { 0b1010_1010 } else { 0b0101_0101 }
}

/// The number of code units before the first surrogate in the `len > 0` ones at `src`, which are
/// copied to `dst` unless that is null. Some of the ones after them can be copied too.
#[inline(always)]
unsafe fn clean_len<const LE: bool>(src: *const u16, dst: *mut u16, len: usize) -> usize {
    let end: *const u16;
    // SAFETY: see above; both pointers are valid for `len` code units, unless `dst` is null.
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli t0, zero, e8, m1, ta, ma",
            "vmv.v.x v1, a3",
            "li      t3, 0x100 - 0xD8",
            "2:",
            "vsetvli t0, a2, e8, m8, ta, ma",
            "vle8.v  v8, (a0)",
            "beqz    a1, 3f",
            "vse8.v  v8, (a1)",
            "3:",
            "vadd.vx v8, v8, t3",
            "vmsleu.vi v0, v8, 7",         // 0xD8..=0xDF
            "vmand.mm v0, v0, v1",
            "vfirst.m t1, v0",
            "bgez    t1, 5f",
            // A CPU may choose an odd number if less than two groups are left.
            "andi    t0, t0, -2",
            "beqz    a1, 4f",
            "add     a1, a1, t0",
            "4:",
            "sub     a2, a2, t0",
            "add     a0, a0, t0",
            "bnez    a2, 2b",
            "li      t1, 0",
            "5:",
            "andi    t1, t1, -2",
            "add     a0, a0, t1",
            ".option pop",
            inout("a0") src => end,
            in("a1") dst,
            in("a2") 2 * len,
            in("a3") high_bytes::<LE>(),
            clobber_abi("C"),
            options(nostack)
        );
        end.byte_offset_from_unsigned(src) / 2
    }
}

/// Compare at most `chunks` chunks of the `len > 0` code units at `src` to the code units before
/// them, the first of which is at `src - 1`. Returns how many code units match the one before
/// them, and `true` if the next one does not.
///
/// The code units are copied to `dst` unless that is null. Some of the ones after those that match
/// can be copied too.
#[inline(always)]
unsafe fn paired_len<const LE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    chunks: usize,
) -> (usize, bool) {
    let (end, first): (*const u16, isize);
    // SAFETY: see above; both pointers are valid for `len` code units, unless `dst` is null, and
    // there is a code unit before `src`.
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli t0, zero, e8, m1, ta, ma",
            "vmv.v.x v2, a4",
            "li      t3, 0x100 - 0xD8",
            "li      t4, 0x100 - 0xDC",
            "2:",
            "vsetvli t0, a2, e8, m8, ta, ma",
            "addi    t1, a0, -2",
            "vle8.v  v8, (a0)",
            "vle8.v  v16, (t1)",
            "beqz    a1, 3f",
            "vse8.v  v8, (a1)",
            "3:",
            "vadd.vx v8, v8, t4",
            "vadd.vx v16, v16, t3",
            "vmsleu.vi v0, v8, 3",         // 0xDC..=0xDF: low
            "vmsleu.vi v1, v16, 3",        // 0xD8..=0xDB: after a high one
            "vmxor.mm v0, v0, v1",
            "vmand.mm v0, v0, v2",
            "vfirst.m t1, v0",
            "bgez    t1, 5f",
            // See `clean_len`.
            "andi    t0, t0, -2",
            "beqz    a1, 4f",
            "add     a1, a1, t0",
            "4:",
            "sub     a2, a2, t0",
            "add     a0, a0, t0",
            "addi    a3, a3, -1",
            "beqz    a2, 6f",
            "bnez    a3, 2b",
            "j       6f",
            "5:",
            "andi    t2, t1, -2",
            "add     a0, a0, t2",
            "6:",
            ".option pop",
            inout("a0") src => end,
            in("a1") dst,
            in("a2") 2 * len,
            in("a3") chunks,
            in("a4") high_bytes::<LE>(),
            out("t1") first,
            clobber_abi("C"),
            options(nostack)
        );
        (end.byte_offset_from_unsigned(src) / 2, first >= 0)
    }
}

/// `unit` as it is when loaded from memory.
const fn in_memory<const LE: bool>(unit: u16) -> usize {
    (if LE { unit } else { unit.swap_bytes() }) as usize
}

/// Copy the `len > 0` code units at `src` to `dst`, which can be the same, with lone surrogates
/// replaced by U+FFFD, up to the first of `chunks` chunks in a row without any. Returns how many it
/// did.
#[inline(always)]
unsafe fn fix_lone<const LE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    chunks: usize,
) -> usize {
    let end: *const u16;
    // SAFETY: see above; both pointers are valid for `len` code units, and there are code units
    // before `src` and after those.
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            "2:",
            "mv      t3, a3",
            "3:",
            "vsetvli t0, a2, e8, m4, ta, ma",
            "addi    t1, a0, -2",
            "addi    t2, a0, 2",
            "vle8.v  v4, (a0)",
            "vle8.v  v8, (t1)",
            "vle8.v  v12, (t2)",
            // See `clean_len`.
            "srli    t2, t0, 1",
            "slli    t0, t2, 1",
            "vsetvli zero, t2, e16, m4, ta, ma",
            "vand.vx v16, v4, a4",
            "vand.vx v8, v8, a4",
            "vand.vx v12, v12, a4",
            "vmseq.vx v0, v16, a6",        // low
            "vmseq.vx v1, v8, a5",         // after a high one
            "vmseq.vx v2, v16, a5",        // high
            "vmseq.vx v3, v12, a6",        // before a low one
            "vmandn.mm v0, v0, v1",
            "vmandn.mm v2, v2, v3",
            "vmor.mm v0, v0, v2",
            "vfirst.m t1, v0",
            "vmerge.vxm v4, v4, a7, v0",
            "vsetvli zero, t0, e8, m4, ta, ma",
            "vse8.v  v4, (a1)",
            "sub     a2, a2, t0",
            "add     a0, a0, t0",
            "add     a1, a1, t0",
            "beqz    a2, 4f",
            "bgez    t1, 2b",
            "addi    t3, t3, -1",
            "bnez    t3, 3b",
            "4:",
            ".option pop",
            inout("a0") src => end,
            in("a1") dst,
            in("a2") 2 * len,
            in("a3") chunks,
            in("a4") in_memory::<LE>(0xFC00),
            in("a5") in_memory::<LE>(0xD800),
            in("a6") in_memory::<LE>(0xDC00),
            in("a7") in_memory::<LE>(REPLACEMENT),
            clobber_abi("C"),
            options(nostack)
        );
        end.byte_offset_from_unsigned(src) / 2
    }
}

/// See [`crate::utf16::scalar::find_lone`].
///
/// # Safety
/// `ptr` must be valid for reading `len` code units. The CPU must support RVV 1.0 (`V`).
#[inline]
pub(crate) unsafe fn utf16_find_lone<const LE: bool>(ptr: *const u16, len: usize) -> Option<usize> {
    // SAFETY: forwarded from the caller.
    unsafe {
        let clean = clean_len::<LE>(ptr, null_mut(), len);
        // This call is not inlined, so text without surrogates does not need a stack frame.
        if clean == len { None } else { find_lone_from::<LE>(ptr, len, clean) }
    }
}

/// [`utf16_find_lone`] from `at`, where there is a surrogate. Everything before that is well-formed.
///
/// # Safety
/// Same as [`utf16_find_lone`].
#[inline(never)]
unsafe fn find_lone_from<const LE: bool>(
    ptr: *const u16,
    len: usize,
    mut at: usize,
) -> Option<usize> {
    let mut chunks = 1;
    while at < len {
        // SAFETY: forwarded from the caller; every access is within `len`.
        unsafe {
            if is_low(read::<LE>(ptr.add(at))) || at + 1 == len {
                return Some(at);
            }
            let (paired, mismatch) =
                paired_len::<LE>(ptr.add(at + 1), null_mut(), len - at - 1, chunks);
            at += 1 + paired;
            let after_high = is_high(read::<LE>(ptr.add(at - 1)));
            if mismatch {
                return Some(at - usize::from(after_high));
            }
            if after_high {
                // The pair may continue after the last chunk.
                if at == len || !is_low(read::<LE>(ptr.add(at))) {
                    return Some(at - 1);
                }
                at += 1;
            }
            let clean = clean_len::<LE>(ptr.add(at), null_mut(), len - at);
            at += clean;
            chunks = if clean > 0 { 1 } else { (chunks * 2).min(MAX_CHUNKS) };
        }
    }
    None
}

/// See [`crate::utf16::simd::fix`].
///
/// # Safety
/// Same as [`crate::utf16::simd::fix`]; the CPU must support RVV 1.0 (`V`).
#[inline(never)]
pub(crate) unsafe fn utf16_fix<const LE: bool, const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    if start >= len {
        return;
    }
    // SAFETY: forwarded from the caller; every access is within `start..len`, except for the code
    // unit before `start`, if there is one.
    unsafe {
        // The first and the last code unit do not have two neighbours, which `fix_lone` needs.
        let fix_one = |at: usize| {
            let unit = read::<LE>(src.add(at));
            let after_high = at > 0 && is_high(read::<LE>(src.add(at - 1)));
            let before_low = at + 1 < len && is_low(read::<LE>(src.add(at + 1)));
            let lone = (is_low(unit) && !after_high) || (is_high(unit) && !before_low);
            write::<LE>(dst.add(at), if lone { REPLACEMENT } else { unit });
        };
        let last = len - 1;
        let first = start.max(1);
        if start == 0 {
            fix_one(0);
        }
        let mut at = first;
        let mut chunks = 1;
        while at < last {
            let copy_to = |at: usize| if IN_PLACE { null_mut() } else { dst.add(at) };
            let clean = clean_len::<LE>(src.add(at), copy_to(at), last - at);
            at += clean;
            if at == last {
                break;
            }
            if clean > 0 {
                chunks = 1;
            }
            let (paired, mismatch) = paired_len::<LE>(src.add(at), copy_to(at), last - at, chunks);
            at += paired;
            chunks = (chunks * 2).min(MAX_CHUNKS);
            // A high surrogate at the end of the last chunk has not been compared to what follows.
            let after_high = is_high(read::<LE>(src.add(at - 1)));
            if mismatch || (after_high && !is_low(read::<LE>(src.add(at)))) {
                at = (at - 1).max(first);
                at += fix_lone::<LE>(src.add(at), dst.add(at), last - at, CAREFUL_CHUNKS);
            }
        }
        if last >= first {
            fix_one(last);
        }
    }
}
