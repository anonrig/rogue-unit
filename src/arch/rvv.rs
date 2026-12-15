//! RISC-V 64-bit Vector Extension (RVV 1.0) backend.
//!
//! Works on stable Rust (MSRV 1.89+) via vector-length-agnostic inline assembly
//! (`.option arch, +v`), running unchanged across 128-, 256-, 512-, and 1024-bit RVV
//! implementations (`SiFive`, `SpacemiT` K1, T-Head C910/C920, RVA23).
//!
//! Selected at compile time when `-C target-feature=+v` (or RVA23) is enabled, and
//! otherwise detected at run time on Linux (`std` feature) via `getauxval(AT_HWCAP)` bit
//! `'V' - 'A'` (21), cached in an atomic.

use core::arch::asm;

use crate::{
    utf8::{
        self,
        simd::{BYTE_1_HIGH, BYTE_1_LOW, BYTE_2_HIGH},
    },
    utf16::{scalar as utf16_scalar, simd::REPLACEMENT},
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

/// Vector-length-agnostic RVV 1.0 UTF-8 validation:
/// - Fast ASCII loop at `4 * VLEN` bytes/iteration (`e8, m4`).
/// - On first non-ASCII byte, switches to Keiser–Lemire lookup (`e8, m1`, `vrgather.vv` +
///   `vslide1up.vx`), handling every tail down to 1 byte without scalar fallback.
///
/// Returns `usize::MAX` if every byte is valid (before the final EOF incomplete check), or
/// the exact byte offset where the first Keiser–Lemire error fired.
///
/// # Safety
/// `ptr` must be valid for reading `len` bytes, and the CPU must support RVV 1.0 (`V`).
#[inline(never)]
unsafe fn rvv_utf8_scan(ptr: *const u8, len: usize) -> usize {
    if len == 0 {
        return usize::MAX;
    }
    let result: usize;
    // SAFETY: caller guarantees `ptr..ptr + len` is readable and RVV 1.0 is supported.
    // `clobber_abi("C")` informs the compiler that all caller-saved GPRs and all RVV
    // vector registers (`v0..v31`, `vl`, `vtype`) are clobbered.
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            // a0 = cur ptr, a1 = remaining len, a2 = start ptr
            // a3 = &BYTE_1_HIGH, a4 = &BYTE_1_LOW, a5 = &BYTE_2_HIGH
            // Phase 1: fast ASCII scan (`e8, m4`: 4 * VLENB bytes/iter).
            "2:",
            "beqz    a1, 9f",
            "vsetvli t0, a1, e8, m4, ta, ma",
            "vle8.v  v8, (a0)",
            "vmslt.vx v0, v8, zero",
            "vfirst.m t1, v0",
            "bgez    t1, 3f",
            "add     a0, a0, t0",
            "sub     a1, a1, t0",
            "j       2b",

            // Phase 2: Keiser–Lemire general UTF-8 (`e8, m1`).
            // Load the three 16-byte lookup tables into v24, v25, v26 (`VLMAX >= 16` by RVV 1.0).
            "3:",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vle8.v  v24, (a3)",          // BYTE_1_HIGH
            "vle8.v  v25, (a4)",          // BYTE_1_LOW
            "vle8.v  v26, (a5)",          // BYTE_2_HIGH
            "li      t3, 0",              // prev[-1] = ASCII 0
            "li      t4, 0",              // prev[-2] = ASCII 0
            "li      t5, 0",              // prev[-3] = ASCII 0
            "li      t6, 2",              // prev_b1[-1] = TOO_LONG (0x02)
            "li      a3, 0x60",           // 0xE0 - 0x80
            "li      a4, 0x70",           // 0xF0 - 0x80
            "li      a5, 0x80",           // bit 7

            "4:",
            "beqz    a1, 9f",
            "vsetvli t0, a1, e8, m1, ta, ma",
            "vle8.v  v8, (a0)",
            "vsrl.vi v9, v8, 4",          // hi = input >> 4
            "vand.vi v10, v8, 15",        // lo = input & 0x0F
            "vrgather.vv v11, v24, v9",   // BYTE_1_HIGH[hi]
            "vrgather.vv v12, v25, v10",  // BYTE_1_LOW[lo]
            "vand.vv v11, v11, v12",      // b1
            "vslide1up.vx v12, v11, t6",  // prev1(b1)
            "vrgather.vv v13, v26, v9",   // BYTE_2_HIGH[hi]
            "vand.vv v12, v12, v13",      // special = prev1(b1) & b2
            // Shift input right by 1, 2, 3 lanes bringing in t3, t4, t5.
            "vslide1up.vx v13, v8, t3",   // prev1(input)
            "vslide1up.vx v14, v13, t4",  // prev2(input)
            "vslide1up.vx v15, v14, t5",  // prev3(input)
            // must_be_cont = ((prev2 -| 0x60) | (prev3 -| 0x70)) & 0x80
            "vssubu.vx v14, v14, a3",
            "vssubu.vx v15, v15, a4",
            "vor.vv  v14, v14, v15",
            "vand.vx v14, v14, a5",
            // err = special ^ must_be_cont
            "vxor.vv v12, v12, v14",
            "vmsne.vi v0, v12, 0",
            "vfirst.m t1, v0",
            "bgez    t1, 8f",

            // Advance ptr & remaining; if remaining > 0, `vl == VLMAX >= 16 >= 3`.
            "add     a0, a0, t0",
            "sub     a1, a1, t0",
            "beqz    a1, 9f",
            "lbu     t3, -1(a0)",
            "lbu     t4, -2(a0)",
            "lbu     t5, -3(a0)",
            "addi    t2, t0, -1",
            "vslidedown.vx v11, v11, t2",
            "vmv.x.s t6, v11",
            "andi    t6, t6, 0xFF",
            "j       4b",

            // Error at `(a0 - start) + t1`.
            "8:",
            "sub     a0, a0, a2",
            "add     a0, a0, t1",
            "j       10f",

            // Valid through EOF (caller checks trailing incomplete 1..=3 bytes).
            "9:",
            "li      a0, -1",
            "10:",
            ".option pop",
            inout("a0") ptr => result,
            in("a1") len,
            in("a2") ptr,
            in("a3") BYTE_1_HIGH.as_ptr(),
            in("a4") BYTE_1_LOW.as_ptr(),
            in("a5") BYTE_2_HIGH.as_ptr(),
            clobber_abi("C"),
            options(readonly, nostack)
        );
    }
    result
}

/// See [`utf8::simd::find_error_block`].
///
/// # Safety
/// The CPU must support RVV 1.0 (`V`).
#[inline]
pub(crate) unsafe fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: forwarded from the caller.
    let err_pos = unsafe { rvv_utf8_scan(bytes.as_ptr(), bytes.len()) };
    if err_pos != usize::MAX {
        return Some(err_pos.saturating_sub(3));
    }
    let len = bytes.len();
    if (len >= 1 && bytes[len - 1] >= 0xC0)
        || (len >= 2 && bytes[len - 2] >= 0xE0)
        || (len >= 3 && bytes[len - 3] >= 0xF0)
    {
        return Some(len.saturating_sub(3));
    }
    None
}

/// See [`utf8::locate_error_scalar`].
///
/// # Safety
/// The CPU must support RVV 1.0 (`V`).
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_locate_error(bytes: &[u8], block: usize) -> utf8::Utf8Error {
    utf8::locate_error_scalar(bytes, block)
}

/// See [`utf8::scalar_to_well_formed_into`].
///
/// # Safety
/// The CPU must support RVV 1.0 (`V`).
#[cfg(feature = "alloc")]
#[cold]
#[inline(never)]
pub(crate) unsafe fn utf8_to_well_formed_into(
    bytes: &[u8],
    first_block: usize,
    out: &mut alloc::vec::Vec<u8>,
) {
    utf8::scalar_to_well_formed_into(bytes, first_block, out);
}

/// Vector-length-agnostic RVV 1.0 UTF-16 `find_lone`.
///
/// # Safety
/// The CPU must support RVV 1.0 (`V`).
#[inline(never)]
pub(crate) unsafe fn utf16_find_lone(s: &[u16]) -> Option<usize> {
    let len = s.len();
    if len == 0 {
        return None;
    }
    let raw_pos: usize;
    // SAFETY: `s` is valid for `len` `u16`s and the caller guarantees RVV 1.0 support.
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            // a0 = cur ptr, a1 = remaining u16s, a2 = start ptr
            // a3 = 0xD800, a4 = 0x0800, a5 = 0xFC00, a6 = 0xDC00
            // Phase 1: fast clean scan (`e16, m4`).
            "2:",
            "beqz    a1, 9f",
            "vsetvli t0, a1, e16, m4, ta, ma",
            "vle16.v v8, (a0)",
            "vsub.vx v8, v8, a3",
            "vmsltu.vx v0, v8, a4",
            "vfirst.m t1, v0",
            "bgez    t1, 3f",
            "slli    t2, t0, 1",
            "add     a0, a0, t2",
            "sub     a1, a1, t0",
            "j       2b",

            // Phase 2: single-load carried-high-surrogate paired loop (`e16, m1`).
            "3:",
            "li      t3, 0",              // carried prev_high = 0
            "4:",
            "beqz    a1, 7f",
            "vsetvli t0, a1, e16, m1, ta, ma",
            "vle16.v v8, (a0)",
            "vand.vx v9, v8, a5",         // unit & 0xFC00
            "vmseq.vx v0, v9, a3",        // is_high
            "vmv.v.i v10, 0",
            "vmerge.vim v10, v10, 1, v0", // v10 = 1 where high, 0 elsewhere
            "vslide1up.vx v11, v10, t3",  // v11 = prev_high
            "vmseq.vx v0, v9, a6",        // is_low
            "vmv.v.i v12, 0",
            "vmerge.vim v12, v12, 1, v0", // v12 = 1 where low, 0 elsewhere
            "vxor.vv v13, v11, v12",      // mismatch = prev_high ^ is_low
            "vmsne.vi v0, v13, 0",
            "vfirst.m t1, v0",
            "bgez    t1, 8f",
            // Update carried `t3 = v10[vl - 1]`.
            "addi    t2, t0, -1",
            "vslidedown.vx v10, v10, t2",
            "vmv.x.s t3, v10",
            "andi    t3, t3, 1",
            "slli    t2, t0, 1",
            "add     a0, a0, t2",
            "sub     a1, a1, t0",
            "j       4b",

            // EOF: if carried `t3 != 0`, last code unit is a lone high surrogate (`len - 1`).
            "7:",
            "beqz    t3, 9f",
            "sub     a0, a0, a2",
            "srli    a0, a0, 1",
            "addi    a0, a0, -1",
            "j       10f",

            // Mismatch at unit index `((a0 - start) >> 1) + t1`.
            "8:",
            "sub     a0, a0, a2",
            "srli    a0, a0, 1",
            "add     a0, a0, t1",
            "j       10f",

            "9:",
            "li      a0, -1",
            "10:",
            ".option pop",
            inout("a0") s.as_ptr() => raw_pos,
            in("a1") len,
            in("a2") s.as_ptr(),
            in("a3") 0xD800usize,
            in("a4") 0x0800usize,
            in("a5") 0xFC00usize,
            in("a6") 0xDC00usize,
            clobber_abi("C"),
            options(readonly, nostack)
        );
    }
    if raw_pos == usize::MAX {
        None
    } else if raw_pos > 0 && utf16_scalar::is_high(s[raw_pos - 1]) {
        Some(raw_pos - 1)
    } else {
        Some(raw_pos)
    }
}

/// Vector-length-agnostic RVV 1.0 UTF-16 `fix` (in-place and out-of-place).
///
/// # Safety
/// Same as [`crate::utf16::simd::fix`]; the CPU must support RVV 1.0 (`V`).
#[inline(never)]
pub(crate) unsafe fn utf16_fix<const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    if start >= len {
        return;
    }
    // SAFETY: caller guarantees `src`/`dst` bounds and RVV 1.0 support.
    let init_carry: usize =
        usize::from(start > 0 && utf16_scalar::is_high(unsafe { *src.add(start - 1) }));
    let in_place_flag: usize = usize::from(IN_PLACE);
    let rem = len - start;
    // SAFETY: `src[start..len]` and `dst[start..len]` are valid for `rem` `u16`s.
    let cur_src = unsafe { src.add(start) };
    // SAFETY: same.
    let cur_dst = unsafe { dst.add(start) };

    // SAFETY: every vector load/store is bounded by `rem` (`vsetvli` clamps `vl <= rem`),
    // and boundary store `-2(a1)` only runs when `a1 > dst_start` (so `idx > start`).
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            // a0 = cur_src, a1 = cur_dst, a2 = remaining, a3 = dst_start
            // a4 = init_carry (0 or 1), a5 = in_place_flag (0 or 1)
            // a6 = 0xD800, a7 = 0xFFFD
            "mv      t3, a4",             // t3 = carried prev_high (0 or 1)
            "li      t4, 0x0800",
            "li      t5, 0xFC00",
            "li      t6, 0xDC00",

            // If no initial carry, try fast clean loop (`e16, m4`).
            "bnez    t3, 4f",
            "2:",
            "beqz    a2, 9f",
            "vsetvli t0, a2, e16, m4, ta, ma",
            "vle16.v v8, (a0)",
            "vsub.vx v16, v8, a6",
            "vmsltu.vx v0, v16, t4",
            "vfirst.m t1, v0",
            "bgez    t1, 4f",
            "bnez    a5, 3f",
            "vse16.v v8, (a1)",
            "3:",
            "slli    t2, t0, 1",
            "add     a0, a0, t2",
            "add     a1, a1, t2",
            "sub     a2, a2, t0",
            "j       2b",

            // Surrogate-present loop (`e16, m1`).
            "4:",
            "beqz    a2, 8f",
            "vsetvli t0, a2, e16, m1, ta, ma",
            "vle16.v v8, (a0)",
            "vand.vx v9, v8, t5",         // unit & 0xFC00
            "vmseq.vx v0, v9, a6",        // is_high
            "vmv.v.i v10, 0",
            "vmerge.vim v10, v10, 1, v0", // v10 = is_high (0/1)
            "vslide1up.vx v11, v10, t3",  // v11 = prev_high (0/1)
            "vmseq.vx v0, v9, t6",        // is_low
            "vmv.v.i v12, 0",
            "vmerge.vim v12, v12, 1, v0", // v12 = is_low (0/1)
            "vxor.vv v13, v11, v12",      // mismatch = prev_high ^ is_low
            "vmsne.vi v0, v13, 0",
            "vfirst.m t1, v0",
            "bgez    t1, 5f",
            // All paired in this vector!
            "bnez    a5, 7f",
            "vse16.v v8, (a1)",
            "j       7f",

            // Mismatch found: patch boundary if needed and replace lone lanes.
            "5:",
            "vssubu.vv v14, v11, v12",    // lph = prev_high & !is_low (0/1)
            "vssubu.vv v15, v12, v11",    // lone_low = is_low & !prev_high (0/1)
            "vmv.x.s t1, v14",
            "andi    t1, t1, 1",
            "beqz    t1, 6f",
            "beq     a1, a3, 6f",         // skip boundary write if `cur_dst == dst_start`
            "sh      a7, -2(a1)",
            "6:",
            "vslide1down.vx v14, v14, zero", // align lone high surrogates to their own lane
            "vor.vv  v15, v15, v14",      // lone = lone_low | next1(lph)
            "vmsne.vi v0, v15, 0",
            "vmerge.vxm v8, v8, a7, v0",  // replace lone lanes with 0xFFFD
            "vse16.v v8, (a1)",

            // Update carry `t3 = v10[vl - 1]` and advance pointers.
            "7:",
            "addi    t2, t0, -1",
            "vslidedown.vx v10, v10, t2",
            "vmv.x.s t3, v10",
            "andi    t3, t3, 1",
            "slli    t2, t0, 1",
            "add     a0, a0, t2",
            "add     a1, a1, t2",
            "sub     a2, a2, t0",
            "j       4b",

            // EOF: if last unit was an unpaired high surrogate, replace `dst[len - 1]`.
            "8:",
            "beqz    t3, 9f",
            "beq     a1, a3, 9f",
            "sh      a7, -2(a1)",
            "9:",
            ".option pop",
            in("a0") cur_src,
            in("a1") cur_dst,
            in("a2") rem,
            in("a3") cur_dst,
            in("a4") init_carry,
            in("a5") in_place_flag,
            in("a6") 0xD800usize,
            in("a7") usize::from(REPLACEMENT),
            clobber_abi("C"),
            options(nostack)
        );
    }
}
