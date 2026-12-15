//! Fast UTF-8 and UTF-16 validation, and JavaScript's `String.prototype.toWellFormed`.
//!
//! - [`utf8::is_valid`] / [`utf8::validate`]: is this byte slice UTF-8? `validate` returns the
//!   input as a `&str` (no copy), or exactly where the first error is.
//! - `utf8::to_well_formed` (requires `alloc`): lossy decoding with WHATWG replacement
//!   semantics, borrowing valid input instead of copying it.
//! - [`utf16::is_well_formed`] / [`utf16::first_lone_surrogate`]: `String.prototype.isWellFormed`,
//!   plus unaligned UTF-16LE/BE byte-slice variants ([`utf16::is_well_formed_le_bytes`],
//!   [`utf16::is_well_formed_be_bytes`], etc.).
//! - `utf16::to_well_formed` (requires `alloc`): `String.prototype.toWellFormed`, borrowing
//!   well-formed input; also zero-allocation [in place](utf16::to_well_formed_in_place) and
//!   [into a buffer](utf16::to_well_formed_into), plus UTF-16LE/BE byte variants.
//!
//! Every function uses SIMD: NEON on AArch64 (little- and big-endian: AWS Graviton, Ampere,
//! Nvidia Grace, Apple Silicon), AVX-512 (+ VBMI) / AVX2 / SSE4.1 / SSSE3 / baseline SSE2 on
//! x86 and x86-64 (detected at run time with the default `std` feature, or chosen at compile
//! time), RISC-V 64-bit Vector Extension 1.0 (RVV, vector-length agnostic), `loongarch64` LSX
//! (`loongarch-simd`, Rust 1.101+), WebAssembly SIMD128 (+ optional `relaxed-simd`) on
//! `wasm32`/`wasm64`, and the nightly `core::simd` API elsewhere (`powerpc64`, `s390x`, etc.)
//! with the `portable-simd` feature. There is an endian-independent scalar/SWAR fallback.
//!
//! The crate is `no_std`; disable default features (without `alloc`) for a zero-allocator
//! build exposing all validation, in-place, and buffer-target APIs.

#![no_std]
#![cfg_attr(feature = "portable-simd", feature(portable_simd))]
#![cfg_attr(all(target_arch = "wasm64", feature = "wasm64-simd"), feature(simd_wasm64))]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod arch;
pub mod utf16;
pub mod utf8;

pub use arch::{Backend, backend};
pub use utf8::Utf8Error;

/// Each backend on its own, for differential testing and benchmarks. Not a stable API.
#[doc(hidden)]
pub mod __private {
    /// Functions available in every backend.
    pub struct Backend {
        /// Name used in test failures and benchmark reports.
        pub name: &'static str,
        /// `true` if `bytes` is valid UTF-8.
        pub utf8_is_valid: fn(&[u8]) -> bool,
        /// Index of the first lone surrogate.
        pub utf16_find_lone: fn(&[u16]) -> Option<usize>,
        /// `toWellFormed` into a buffer of the same length.
        pub utf16_to_well_formed_into: fn(&[u16], &mut [u16]),
        /// `toWellFormed` in place.
        pub utf16_to_well_formed_in_place: fn(&mut [u16]),
    }

    fn fix_into(fix: unsafe fn(*const u16, *mut u16, usize, usize)) -> impl Fn(&[u16], &mut [u16]) {
        move |src, dst| {
            assert_eq!(src.len(), dst.len());
            // SAFETY: equal lengths; `&mut` guarantees no overlap.
            unsafe { fix(src.as_ptr(), dst.as_mut_ptr(), src.len(), 0) }
        }
    }

    macro_rules! backend {
        ($name:literal, $find_error_block:expr, $find_lone:expr, $fix_copy:expr, $fix_in_place:expr) => {
            Backend {
                name: $name,
                utf8_is_valid: |bytes| $find_error_block(bytes).is_none(),
                utf16_find_lone: |s| $find_lone(s),
                utf16_to_well_formed_into: |src, dst| fix_into($fix_copy)(src, dst),
                utf16_to_well_formed_in_place: |s| {
                    let (ptr, len) = (s.as_mut_ptr(), s.len());
                    // SAFETY: `ptr` is valid for `len` code units; in place is allowed.
                    unsafe { $fix_in_place(ptr, ptr, len, 0) }
                },
            }
        };
    }

    /// The scalar fallback.
    pub const SCALAR: Backend = backend!(
        "scalar",
        crate::utf8::scalar_find_error_block,
        crate::utf16::scalar::find_lone,
        crate::utf16::scalar::fix,
        crate::utf16::scalar::fix
    );

    /// The NEON backend.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub const NEON: Backend = backend!(
        "neon",
        crate::arch::neon::utf8_find_error_block,
        crate::arch::neon::utf16_find_lone,
        crate::arch::neon::utf16_fix::<false>,
        crate::arch::neon::utf16_fix::<true>
    );

    /// The AVX-512 backend. Only call its functions on CPUs with AVX-512F + AVX-512BW;
    /// `available` checks.
    #[cfg(all(
        target_arch = "x86_64",
        any(all(target_feature = "avx512f", target_feature = "avx512bw"), feature = "std")
    ))]
    pub const AVX512: Backend = backend!(
        "avx512",
        // SAFETY: only used when `has_avx512()`; see `available`.
        |b| unsafe { crate::arch::avx512::utf8_find_error_block(b) },
        // SAFETY: as above.
        |s| unsafe { crate::arch::avx512::utf16_find_lone(s) },
        crate::arch::avx512::utf16_fix::<false>,
        crate::arch::avx512::utf16_fix::<true>
    );

    /// The AVX2 backend. Only call its functions on CPUs with AVX2; `available` checks.
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(
            target_feature = "avx2",
            all(target_feature = "avx512f", target_feature = "avx512bw"),
            feature = "std"
        )
    ))]
    pub const AVX2: Backend = backend!(
        "avx2",
        // SAFETY: only used when `has_avx2()`; see `available`.
        |b| unsafe { crate::arch::avx2::utf8_find_error_block(b) },
        // SAFETY: as above.
        |s| unsafe { crate::arch::avx2::utf16_find_lone(s) },
        crate::arch::avx2::utf16_fix::<false>,
        crate::arch::avx2::utf16_fix::<true>
    );

    /// The SSE4.1 backend. Only call its functions on CPUs with SSE4.1; `available` checks.
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(
            target_feature = "sse4.1",
            target_feature = "avx2",
            all(target_feature = "avx512f", target_feature = "avx512bw"),
            feature = "std"
        )
    ))]
    pub const SSE41: Backend = backend!(
        "sse4.1",
        // SAFETY: only used when `has_sse41()`; see `available`.
        |b| unsafe { crate::arch::sse41::utf8_find_error_block(b) },
        // SAFETY: as above.
        |s| unsafe { crate::arch::sse41::utf16_find_lone(s) },
        crate::arch::sse41::utf16_fix::<false>,
        crate::arch::sse41::utf16_fix::<true>
    );

    /// The SSSE3 backend. Only call its functions on CPUs with SSSE3; `available` checks.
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
    pub const SSSE3: Backend = backend!(
        "ssse3",
        // SAFETY: only used when `has_ssse3()`; see `available`.
        |b| unsafe { crate::arch::ssse3::utf8_find_error_block(b) },
        // SAFETY: as above.
        |s| unsafe { crate::arch::ssse3::utf16_find_lone(s) },
        crate::arch::ssse3::utf16_fix::<false>,
        crate::arch::ssse3::utf16_fix::<true>
    );

    /// The SSE2 backend. Only call its functions on CPUs with SSE2; `available` checks.
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(target_feature = "sse2", feature = "std")
    ))]
    pub const SSE2: Backend = backend!(
        "sse2",
        // SAFETY: only used when `has_sse2()`; see `available`.
        |b| unsafe { crate::arch::sse2::utf8_find_error_block(b) },
        // SAFETY: as above.
        |s| unsafe { crate::arch::sse2::utf16_find_lone(s) },
        crate::arch::sse2::utf16_fix::<false>,
        crate::arch::sse2::utf16_fix::<true>
    );

    /// The RISC-V 64-bit Vector Extension 1.0 (RVV) backend. Only call on CPUs with `V`;
    /// `available` checks.
    #[cfg(all(
        target_arch = "riscv64",
        any(target_feature = "v", all(target_os = "linux", feature = "std"))
    ))]
    pub const RVV: Backend = backend!(
        "rvv",
        // SAFETY: only used when `has_rvv()`; see `available`.
        |b| unsafe { crate::arch::rvv::utf8_find_error_block(b) },
        // SAFETY: as above.
        |s| unsafe { crate::arch::rvv::utf16_find_lone(s) },
        crate::arch::rvv::utf16_fix::<false>,
        crate::arch::rvv::utf16_fix::<true>
    );

    /// The `loongarch64` LASX (256-bit SIMD) backend. Only call on CPUs with LASX;
    /// `available` checks.
    #[cfg(all(
        target_arch = "loongarch64",
        feature = "loongarch-simd",
        any(target_feature = "lasx", all(target_os = "linux", feature = "std"))
    ))]
    pub const LASX: Backend = backend!(
        "lasx",
        // SAFETY: only used when `has_lasx()`; see `available`.
        |b| unsafe { crate::arch::lasx::utf8_find_error_block(b) },
        // SAFETY: as above.
        |s| unsafe { crate::arch::lasx::utf16_find_lone(s) },
        crate::arch::lasx::utf16_fix::<false>,
        crate::arch::lasx::utf16_fix::<true>
    );

    /// The `loongarch64` LSX (128-bit SIMD) backend. Only call on CPUs with LSX; `available`
    /// checks.
    #[cfg(all(
        target_arch = "loongarch64",
        feature = "loongarch-simd",
        any(
            target_feature = "lsx",
            target_feature = "lasx",
            all(target_os = "linux", feature = "std")
        )
    ))]
    pub const LSX: Backend = backend!(
        "lsx",
        // SAFETY: only used when `has_lsx()`; see `available`.
        |b| unsafe { crate::arch::loongarch::utf8_find_error_block(b) },
        // SAFETY: as above.
        |s| unsafe { crate::arch::loongarch::utf16_find_lone(s) },
        crate::arch::loongarch::utf16_fix::<false>,
        crate::arch::loongarch::utf16_fix::<true>
    );

    /// The WebAssembly SIMD128 backend.
    #[cfg(all(
        any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
        target_feature = "simd128"
    ))]
    pub const WASM_SIMD128: Backend = backend!(
        "wasm-simd128",
        crate::arch::wasm::utf8_find_error_block,
        crate::arch::wasm::utf16_find_lone,
        crate::arch::wasm::utf16_fix::<false>,
        crate::arch::wasm::utf16_fix::<true>
    );

    /// The `core::simd` backend.
    #[cfg(feature = "portable-simd")]
    pub const PORTABLE: Backend = backend!(
        "portable",
        crate::arch::portable::utf8_find_error_block,
        crate::arch::portable::utf16_find_lone,
        crate::arch::portable::utf16_fix::<false>,
        crate::arch::portable::utf16_fix::<true>
    );

    /// Every backend this CPU can run.
    #[cfg(feature = "alloc")]
    #[must_use]
    pub fn available() -> alloc::vec::Vec<&'static Backend> {
        #[allow(unused_mut)]
        let mut backends = alloc::vec![&SCALAR];
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        backends.push(&NEON);
        #[cfg(all(
            target_arch = "x86_64",
            any(all(target_feature = "avx512f", target_feature = "avx512bw"), feature = "std")
        ))]
        if crate::arch::has_avx512() {
            backends.push(&AVX512);
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(
                target_feature = "avx2",
                all(target_feature = "avx512f", target_feature = "avx512bw"),
                feature = "std"
            )
        ))]
        if crate::arch::has_avx2() {
            backends.push(&AVX2);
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
        if crate::arch::has_sse41() {
            backends.push(&SSE41);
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
        if crate::arch::has_ssse3() {
            backends.push(&SSSE3);
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(target_feature = "sse2", feature = "std")
        ))]
        if crate::arch::has_sse2() {
            backends.push(&SSE2);
        }
        #[cfg(all(
            target_arch = "riscv64",
            any(target_feature = "v", all(target_os = "linux", feature = "std"))
        ))]
        if crate::arch::rvv::has_rvv() {
            backends.push(&RVV);
        }
        #[cfg(all(
            target_arch = "loongarch64",
            feature = "loongarch-simd",
            any(target_feature = "lasx", all(target_os = "linux", feature = "std"))
        ))]
        if crate::arch::lasx::has_lasx() {
            backends.push(&LASX);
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
        if crate::arch::loongarch::has_lsx() {
            backends.push(&LSX);
        }
        #[cfg(all(
            any(target_arch = "wasm32", all(target_arch = "wasm64", feature = "wasm64-simd")),
            target_feature = "simd128"
        ))]
        backends.push(&WASM_SIMD128);
        #[cfg(feature = "portable-simd")]
        backends.push(&PORTABLE);
        backends
    }
}
