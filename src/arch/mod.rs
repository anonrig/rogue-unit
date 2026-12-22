//! Backends and the dispatcher that picks one.
//!
//! | Backend   | Used on                                                                          |
//! |-----------|----------------------------------------------------------------------------------|
//! | `neon`    | little-endian AArch64 (always: NEON is part of the baseline)                     |
//! | `avx512`  | x86-64 with AVX-512F + AVX-512BW (+ VBMI), compile-time or run-time detected     |
//! | `avx2`    | x86 / x86-64 with AVX2, chosen at compile time or detected at run time           |
//! | `sse41`   | x86 / x86-64 with SSE4.1, chosen at compile time or detected at run time         |
//! | `ssse3`   | x86 / x86-64 with SSSE3, chosen at compile time or detected at run time          |
//! | `sse2`    | x86 / x86-64 baseline SSE2 (always available on x86-64, even in `no_std`)        |
//! | `rvv`     | RISC-V 64-bit (`riscv64`) with RVV 1.0 (`V`), compile-time or Linux `AT_HWCAP`   |
//! | `lasx`    | `loongarch64` with LASX (`loongarch-simd`, Rust 1.101+)                          |
//! | `lsx`     | `loongarch64` with LSX (`loongarch-simd`, Rust 1.101+)                           |
//! | `wasm`    | `wasm32` / `wasm64` compiled with `-C target-feature=+simd128` (+ `relaxed-simd`)|
//! | `portable`| other targets (`powerpc64`, `s390x`, etc.) with `portable-simd`                  |
//! | scalar    | everything else                                                                  |
//!
//! The choice is made at compile time wherever possible, so on AArch64, WebAssembly with
//! SIMD128, and x86/x86-64 built with a target CPU enabled, the public functions call the
//! SIMD code directly, with no indirection. Run-time detection costs one cached atomic load
//! and a predictable branch.

use crate::utf8::Utf8Error;

/// If the CPU has unaligned loads and stores. Others (e.g. many RISC-V ones) need 15 instructions
/// to do the same, so scalar code should prefer aligned words there.
pub(crate) const UNALIGNED: bool = cfg!(any(
    target_arch = "aarch64",
    target_arch = "arm64ec",
    target_arch = "loongarch64",
    target_arch = "powerpc64",
    target_arch = "s390x",
    target_arch = "x86",
    target_arch = "x86_64",
    target_family = "wasm",
));

/// The UTF-8 entry points of a backend: the generic kernels for its vector `$V`.
///
/// `$attr` is `inline(always)` for backends whose CPU features the target always has. Others need
/// `target_feature`, with which a function can only be inlined into one that has it too.
#[allow(unused_macros, reason = "some targets have no backend that uses it")]
macro_rules! utf8_backend {
    // `Utf8Vector::find_error_from`, for the `impl` of that trait.
    (@out_of_line $V:ty $(, $feature:meta)?) => {
        #[inline(always)]
        unsafe fn find_error_from(ptr: *const u8, len: usize, start: usize) -> usize {
            #[inline(never)]
            $(#[$feature])?
            unsafe fn out_of_line(ptr: *const u8, len: usize, start: usize) -> usize {
                // SAFETY: forwarded from the caller.
                unsafe { $crate::utf8::simd::find_error_from_inline::<$V>(ptr, len, start) }
            }
            // SAFETY: forwarded from the caller.
            unsafe { out_of_line(ptr, len, start) }
        }
    };
    ($V:ty, $(#[$attr:meta])+) => {
        /// See [`crate::utf8::simd::find_error_block`].
        ///
        /// # Safety
        /// The CPU must support this backend.
        $(#[$attr])+
        pub(crate) unsafe fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
            // SAFETY: forwarded from the caller.
            unsafe { $crate::utf8::simd::find_error_block::<$V>(bytes) }
        }

        /// See [`crate::utf8::simd::locate_error`].
        ///
        /// # Safety
        /// The CPU must support this backend.
        $(#[$attr])+
        pub(crate) unsafe fn utf8_locate_error(bytes: &[u8], block: usize) -> $crate::Utf8Error {
            // SAFETY: forwarded from the caller.
            unsafe { $crate::utf8::simd::locate_error::<$V>(bytes, block) }
        }

        /// See [`crate::utf8::lossy::to_well_formed_into`].
        ///
        /// # Safety
        /// The CPU must support this backend.
        #[cfg(feature = "alloc")]
        $(#[$attr])+
        pub(crate) unsafe fn utf8_to_well_formed_into(
            bytes: &[u8],
            block: usize,
            out: &mut alloc::vec::Vec<u8>,
        ) {
            // SAFETY: forwarded from the caller.
            unsafe { $crate::utf8::lossy::to_well_formed_into::<$V>(bytes, block, out) }
        }
    };
}

/// The UTF-16 entry points of a backend, like [`utf8_backend`]. The vectors after `$V` are for
/// inputs shorter than it, in order. The last one must have at most 8 lanes.
#[allow(unused_macros, reason = "some targets have no backend that uses it")]
macro_rules! utf16_backend {
    // `Utf16Vector::find_lone_from`, for the `impl` of that trait.
    (@out_of_line $V:ty $(, $feature:meta)?) => {
        #[inline(always)]
        unsafe fn find_lone_from(ptr: *const u16, len: usize, at: usize) -> usize {
            #[inline(never)]
            $(#[$feature])?
            unsafe fn out_of_line<const LE: bool>(ptr: *const u16, len: usize, at: usize) -> usize {
                // SAFETY: forwarded from the caller.
                unsafe { $crate::utf16::simd::find_lone_from_inline::<LE, $V>(ptr, len, at) }
            }
            // SAFETY: forwarded from the caller.
            unsafe { out_of_line::<LE>(ptr, len, at) }
        }
    };
    ($V:ty $(| $short:ty)*, $(#[$attr:meta])+) => {
        /// See [`crate::utf16::scalar::find_lone`].
        ///
        /// # Safety
        /// `ptr` must be valid for reading `len` code units. The CPU must support this backend.
        $(#[$attr])+
        pub(crate) unsafe fn utf16_find_lone<const LE: bool>(
            ptr: *const u16,
            len: usize,
        ) -> Option<usize> {
            use $crate::{utf8::simd::{NONE, found}, utf16::simd::{Utf16Vector, skip_clean}};
            // SAFETY: forwarded from the caller.
            unsafe {
                let at = if len >= <$V as Utf16Vector<LE>>::LANES {
                    skip_clean::<LE, $V>(ptr, len)
                } $(else if len >= <$short as Utf16Vector<LE>>::LANES {
                    skip_clean::<LE, $short>(ptr, len)
                })* else {
                    return $crate::utf16::scalar::find_lone_short::<LE>(ptr, len);
                };
                // This is the only call that is not inlined, so the paths without it do not need
                // a stack frame.
                if at == NONE {
                    None
                } else {
                    found(<$V as Utf16Vector<LE>>::find_lone_from(ptr, len, at))
                }
            }
        }

        /// See [`crate::utf16::simd::fix`].
        ///
        /// # Safety
        /// Same as [`crate::utf16::simd::fix`], for this backend.
        $(#[$attr])+
        pub(crate) unsafe fn utf16_fix<const LE: bool, const IN_PLACE: bool>(
            src: *const u16,
            dst: *mut u16,
            len: usize,
            start: usize,
        ) {
            use $crate::utf16::simd::{Utf16Vector, fix};
            // SAFETY: forwarded from the caller.
            unsafe {
                if len - start >= <$V as Utf16Vector<LE>>::LANES {
                    return fix::<LE, $V, IN_PLACE>(src, dst, len, start);
                }
                $(
                    if len - start >= <$short as Utf16Vector<LE>>::LANES {
                        return fix::<LE, $short, IN_PLACE>(src, dst, len, start);
                    }
                )*
                $crate::utf16::scalar::fix_short::<LE, IN_PLACE>(src, dst, len, start);
            }
        }
    };
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(
        target_feature = "avx2",
        all(target_feature = "avx512f", target_feature = "avx512bw"),
        feature = "std"
    )
))]
pub(crate) mod avx2;
#[cfg(all(
    target_arch = "x86_64",
    any(all(target_feature = "avx512f", target_feature = "avx512bw"), feature = "std")
))]
pub(crate) mod avx512;
#[cfg(all(
    target_arch = "loongarch64",
    feature = "loongarch-simd",
    any(target_feature = "lasx", all(target_os = "linux", feature = "std"))
))]
pub(crate) mod lasx;
#[cfg(all(
    target_arch = "loongarch64",
    feature = "loongarch-simd",
    any(
        target_feature = "lsx",
        target_feature = "lasx",
        all(target_os = "linux", feature = "std")
    )
))]
pub(crate) mod loongarch;
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
pub(crate) mod neon;
#[cfg(feature = "portable-simd")]
pub(crate) mod portable;
#[cfg(all(
    target_arch = "riscv64",
    any(target_feature = "v", all(target_os = "linux", feature = "std"))
))]
pub(crate) mod rvv;
#[allow(dead_code, reason = "the fallback, and always tested")]
pub(crate) mod scalar;
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(target_feature = "sse2", feature = "std")
))]
pub(crate) mod sse2;
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(
        target_feature = "sse4.1",
        target_feature = "avx2",
        all(target_feature = "avx512f", target_feature = "avx512bw"),
        feature = "std"
    )
))]
pub(crate) mod sse41;
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(
        target_feature = "ssse3",
        target_feature = "sse4.1",
        target_feature = "avx2",
        all(target_feature = "avx512f", target_feature = "avx512bw"),
        feature = "std"
    )
))]
pub(crate) mod ssse3;
#[cfg(all(
    any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
    target_feature = "simd128"
))]
pub(crate) mod wasm;

/// The implementation the public functions use on this machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Backend {
    /// Little-endian AArch64 NEON.
    Neon,
    /// x86-64 AVX-512 (AVX-512F + AVX-512BW, with optional AVX-512 VBMI acceleration).
    Avx512,
    /// x86 / x86-64 AVX2.
    Avx2,
    /// x86 / x86-64 SSE4.1 (includes SSSE3).
    Sse41,
    /// x86 / x86-64 SSSE3.
    Ssse3,
    /// x86 / x86-64 baseline SSE2.
    Sse2,
    /// RISC-V 64-bit Vector Extension 1.0 (RVV, vector-length agnostic).
    Rvv,
    /// `loongarch64` LASX (256-bit SIMD).
    Lasx,
    /// `loongarch64` LSX (128-bit SIMD).
    Lsx,
    /// WebAssembly SIMD128 (`wasm32` / `wasm64`, with optional `relaxed-simd`).
    WasmSimd128,
    /// The nightly `core::simd` API.
    Portable,
    /// No SIMD.
    Scalar,
}

/// The implementation the public functions use on this machine.
#[must_use]
pub fn backend() -> Backend {
    #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
    return Backend::Neon;

    #[cfg(all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ))]
    return Backend::WasmSimd128;

    #[allow(unreachable_code)]
    {
        #[cfg(all(
            target_arch = "x86_64",
            any(all(target_feature = "avx512f", target_feature = "avx512bw"), feature = "std")
        ))]
        if has_avx512() {
            return Backend::Avx512;
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(
                target_feature = "avx2",
                all(target_feature = "avx512f", target_feature = "avx512bw"),
                feature = "std"
            )
        ))]
        if has_avx2() {
            return Backend::Avx2;
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(
                target_feature = "sse4.1",
                target_feature = "avx2",
                all(target_feature = "avx512f", target_feature = "avx512bw"),
                feature = "std"
            )
        ))]
        if has_sse41() {
            return Backend::Sse41;
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(
                target_feature = "ssse3",
                target_feature = "sse4.1",
                target_feature = "avx2",
                all(target_feature = "avx512f", target_feature = "avx512bw"),
                feature = "std"
            )
        ))]
        if has_ssse3() {
            return Backend::Ssse3;
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(target_feature = "sse2", feature = "std")
        ))]
        if has_sse2() {
            return Backend::Sse2;
        }
        #[cfg(all(
            target_arch = "riscv64",
            any(target_feature = "v", all(target_os = "linux", feature = "std"))
        ))]
        if rvv::has_rvv() {
            return Backend::Rvv;
        }
        #[cfg(all(
            target_arch = "loongarch64",
            feature = "loongarch-simd",
            any(target_feature = "lasx", all(target_os = "linux", feature = "std"))
        ))]
        if lasx::has_lasx() {
            return Backend::Lasx;
        }
        #[cfg(all(
            target_arch = "loongarch64",
            feature = "loongarch-simd",
            any(
                target_feature = "lsx",
                target_feature = "lasx",
                all(target_os = "linux", feature = "std")
            )
        ))]
        if loongarch::has_lsx() {
            return Backend::Lsx;
        }
        #[cfg(feature = "portable-simd")]
        return Backend::Portable;
        #[allow(unreachable_code)]
        Backend::Scalar
    }
}

/// `true` if AVX-512F and AVX-512BW can be used. Compile-time `true` when both are enabled
/// for the build.
#[cfg(all(
    target_arch = "x86_64",
    any(all(target_feature = "avx512f", target_feature = "avx512bw"), feature = "std")
))]
#[inline(always)]
pub(crate) fn has_avx512() -> bool {
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
    {
        true
    }
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw")))]
    {
        std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
    }
}

/// `true` if AVX2 can be used. Compile-time `true` when AVX2 is enabled for the build.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(
        target_feature = "avx2",
        all(target_feature = "avx512f", target_feature = "avx512bw"),
        feature = "std"
    )
))]
#[inline(always)]
pub(crate) fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(not(target_feature = "avx2"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
}

/// `true` if SSE4.1 can be used. Compile-time `true` when SSE4.1 is enabled for the build.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(
        target_feature = "sse4.1",
        target_feature = "avx2",
        all(target_feature = "avx512f", target_feature = "avx512bw"),
        feature = "std"
    )
))]
#[inline(always)]
pub(crate) fn has_sse41() -> bool {
    #[cfg(target_feature = "sse4.1")]
    {
        true
    }
    #[cfg(not(target_feature = "sse4.1"))]
    {
        std::is_x86_feature_detected!("sse4.1")
    }
}

/// `true` if SSSE3 can be used. Compile-time `true` when SSSE3 is enabled for the build.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(
        target_feature = "ssse3",
        target_feature = "sse4.1",
        target_feature = "avx2",
        all(target_feature = "avx512f", target_feature = "avx512bw"),
        feature = "std"
    )
))]
#[inline(always)]
pub(crate) fn has_ssse3() -> bool {
    #[cfg(target_feature = "ssse3")]
    {
        true
    }
    #[cfg(not(target_feature = "ssse3"))]
    {
        std::is_x86_feature_detected!("ssse3")
    }
}

/// `true` if SSE2 can be used. Compile-time `true` on every x86-64 target.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(target_feature = "sse2", feature = "std")
))]
#[inline(always)]
pub(crate) fn has_sse2() -> bool {
    #[cfg(target_feature = "sse2")]
    {
        true
    }
    #[cfg(not(target_feature = "sse2"))]
    {
        std::is_x86_feature_detected!("sse2")
    }
}

/// Calls `$name` on the best available backend.
macro_rules! call_best {
    ($name:ident $(::<$($c:ident),*>)? ($($arg:ident),*)) => {{
        #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
        return neon::$name $(::<$($c),*>)? ($($arg),*);

        #[cfg(all(
            any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
            target_feature = "simd128"
        ))]
        return wasm::$name $(::<$($c),*>)? ($($arg),*);

        #[allow(unreachable_code)]
        {
            #[cfg(all(
                target_arch = "x86_64",
                any(all(target_feature = "avx512f", target_feature = "avx512bw"), feature = "std")
            ))]
            if has_avx512() {
                return avx512::$name $(::<$($c),*>)? ($($arg),*);
            }
            #[cfg(all(
                any(target_arch = "x86", target_arch = "x86_64"),
                any(
                    target_feature = "avx2",
                    all(target_feature = "avx512f", target_feature = "avx512bw"),
                    feature = "std"
                )
            ))]
            if has_avx2() {
                return avx2::$name $(::<$($c),*>)? ($($arg),*);
            }
            #[cfg(all(
                any(target_arch = "x86", target_arch = "x86_64"),
                any(
                    target_feature = "sse4.1",
                    target_feature = "avx2",
                    all(target_feature = "avx512f", target_feature = "avx512bw"),
                    feature = "std"
                )
            ))]
            if has_sse41() {
                return sse41::$name $(::<$($c),*>)? ($($arg),*);
            }
            #[cfg(all(
                any(target_arch = "x86", target_arch = "x86_64"),
                any(
                    target_feature = "ssse3",
                    target_feature = "sse4.1",
                    target_feature = "avx2",
                    all(target_feature = "avx512f", target_feature = "avx512bw"),
                    feature = "std"
                )
            ))]
            if has_ssse3() {
                return ssse3::$name $(::<$($c),*>)? ($($arg),*);
            }
            #[cfg(all(
                any(target_arch = "x86", target_arch = "x86_64"),
                any(target_feature = "sse2", feature = "std")
            ))]
            if has_sse2() {
                return sse2::$name $(::<$($c),*>)? ($($arg),*);
            }
            #[cfg(all(
                target_arch = "riscv64",
                any(target_feature = "v", all(target_os = "linux", feature = "std"))
            ))]
            if rvv::has_rvv() {
                return rvv::$name $(::<$($c),*>)? ($($arg),*);
            }
            #[cfg(all(
                target_arch = "loongarch64",
                feature = "loongarch-simd",
                any(target_feature = "lasx", all(target_os = "linux", feature = "std"))
            ))]
            if lasx::has_lasx() {
                return lasx::$name $(::<$($c),*>)? ($($arg),*);
            }
            #[cfg(all(
                target_arch = "loongarch64",
                feature = "loongarch-simd",
                any(
                    target_feature = "lsx",
                    target_feature = "lasx",
                    all(target_os = "linux", feature = "std")
                )
            ))]
            if loongarch::has_lsx() {
                return loongarch::$name $(::<$($c),*>)? ($($arg),*);
            }
            #[cfg(feature = "portable-simd")]
            return portable::$name $(::<$($c),*>)? ($($arg),*);
            #[allow(unreachable_code)]
            scalar::$name $(::<$($c),*>)? ($($arg),*)
        }
    }};
}

/// See [`crate::utf8::simd::find_error_block`].
#[inline(always)]
pub(crate) fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: each backend is only called where the CPU supports it.
    unsafe { call_best!(utf8_find_error_block(bytes)) }
}

/// See [`crate::utf8::simd::locate_error`].
#[cold]
#[inline(never)]
pub(crate) fn utf8_locate_error(bytes: &[u8], block: usize) -> Utf8Error {
    // SAFETY: each backend is only called where the CPU supports it.
    unsafe { call_best!(utf8_locate_error(bytes, block)) }
}

/// See [`crate::utf8::lossy::to_well_formed_into`].
#[cfg(feature = "alloc")]
#[cold]
#[inline(never)]
pub(crate) fn utf8_to_well_formed_into(bytes: &[u8], block: usize, out: &mut alloc::vec::Vec<u8>) {
    // SAFETY: each backend is only called where the CPU supports it.
    unsafe { call_best!(utf8_to_well_formed_into(bytes, block, out)) }
}

/// See [`crate::utf16::scalar::find_lone`].
///
/// # Safety
/// `ptr` must be valid for reading `len` code units.
#[inline(always)]
pub(crate) unsafe fn utf16_find_lone<const LE: bool>(ptr: *const u16, len: usize) -> Option<usize> {
    // SAFETY: each backend is only called where the CPU supports it; the pointer requirement
    // is forwarded from the caller.
    unsafe { call_best!(utf16_find_lone::<LE>(ptr, len)) }
}

/// See [`crate::utf16::simd::fix`].
///
/// # Safety
/// Same as [`crate::utf16::simd::fix`], minus the CPU requirement.
#[inline(always)]
pub(crate) unsafe fn utf16_fix<const LE: bool, const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: each backend is only called where the CPU supports it; the pointer
    // requirements are forwarded from the caller.
    unsafe { call_best!(utf16_fix::<LE, IN_PLACE>(src, dst, len, start)) }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    #[test]
    fn backend_matches_target_and_available() {
        let active = backend();
        let avail = crate::__private::available();
        assert!(avail.iter().any(|x| x.name == "scalar"));

        let active_name = match active {
            Backend::Neon => "neon",
            Backend::Avx512 => "avx512",
            Backend::Avx2 => "avx2",
            Backend::Sse41 => "sse4.1",
            Backend::Ssse3 => "ssse3",
            Backend::Sse2 => "sse2",
            Backend::Rvv => "rvv",
            Backend::Lasx => "lasx",
            Backend::Lsx => "lsx",
            Backend::WasmSimd128 => "wasm-simd128",
            Backend::Portable => "portable",
            Backend::Scalar => "scalar",
        };
        assert!(
            avail.iter().any(|x| x.name == active_name),
            "backend() = {active:?} ({active_name}) not in __private::available()"
        );

        #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
        assert_eq!(active, Backend::Neon);

        #[cfg(all(
            any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
            target_feature = "simd128"
        ))]
        assert_eq!(active, Backend::WasmSimd128);

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw"
        ))]
        assert_eq!(active, Backend::Avx512);

        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "avx2",
            not(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw"
            )),
            not(feature = "std")
        ))]
        assert_eq!(active, Backend::Avx2);

        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse4.1",
            not(target_feature = "avx2"),
            not(feature = "std")
        ))]
        assert_eq!(active, Backend::Sse41);

        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "ssse3",
            not(target_feature = "sse4.1"),
            not(feature = "std")
        ))]
        assert_eq!(active, Backend::Ssse3);

        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2",
            not(target_feature = "ssse3"),
            not(feature = "std")
        ))]
        assert_eq!(active, Backend::Sse2);
    }
}
