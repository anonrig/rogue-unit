//! Backends and the dispatcher that picks one.
//!
//! | Backend    | Used on                                                            |
//! |------------|--------------------------------------------------------------------|
//! | `neon`     | AArch64 (always: NEON is part of the baseline)                     |
//! | `avx2`     | x86-64 with AVX2, chosen at compile time or detected at run time   |
//! | `portable` | other targets, with the nightly `portable-simd` feature            |
//! | scalar     | everything else                                                    |
//!
//! The choice is made at compile time wherever possible, so on AArch64 (and x86-64 built
//! with AVX2 enabled) the public functions call the SIMD code directly, with no
//! indirection. Run-time detection costs one cached atomic load and a predictable branch.

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")))]
pub(crate) mod avx2;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
pub(crate) mod neon;
#[cfg(feature = "portable-simd")]
pub(crate) mod portable;

use crate::{utf8, utf16};

/// The implementation the public functions use on this machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Backend {
    /// AArch64 NEON.
    Neon,
    /// x86-64 AVX2.
    Avx2,
    /// The nightly `core::simd` API.
    Portable,
    /// No SIMD.
    Scalar,
}

/// The implementation the public functions use on this machine.
#[must_use]
pub fn backend() -> Backend {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return Backend::Neon;

    #[allow(unreachable_code)]
    {
        #[cfg(all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")))]
        if has_avx2() {
            return Backend::Avx2;
        }
        #[cfg(feature = "portable-simd")]
        return Backend::Portable;
        #[allow(unreachable_code)]
        Backend::Scalar
    }
}

/// `true` if AVX2 can be used. Compile-time `true` when AVX2 is enabled for the build.
#[cfg(all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")))]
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

/// Calls `$name` on the best available backend.
macro_rules! call_best {
    ($name:ident $(::<$($c:ident),*>)? ($($arg:ident),*), scalar = $scalar:path) => {{
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
        return neon::$name $(::<$($c),*>)? ($($arg),*);

        #[allow(unreachable_code)]
        {
            #[cfg(all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")))]
            if has_avx2() {
                return avx2::$name $(::<$($c),*>)? ($($arg),*);
            }
            #[cfg(feature = "portable-simd")]
            return portable::$name $(::<$($c),*>)? ($($arg),*);
            #[allow(unreachable_code)]
            $scalar($($arg),*)
        }
    }};
}

/// See [`utf8::simd::find_error_block`].
#[inline(always)]
pub(crate) fn utf8_find_error_block(bytes: &[u8]) -> Option<usize> {
    // SAFETY: each backend is only called where the CPU supports it.
    #[allow(unused_unsafe)]
    unsafe {
        call_best!(utf8_find_error_block(bytes), scalar = utf8::scalar_find_error_block)
    }
}

/// See [`utf8::simd::locate_error_simd`].
#[cold]
#[inline(never)]
pub(crate) fn utf8_locate_error(bytes: &[u8], block: usize) -> utf8::Utf8Error {
    // SAFETY: each backend is only called where the CPU supports it.
    #[allow(unused_unsafe)]
    unsafe {
        call_best!(utf8_locate_error(bytes, block), scalar = utf8::locate_error_scalar)
    }
}

/// See [`utf8::simd::to_well_formed_streaming`].
#[cold]
#[inline(never)]
pub(crate) fn utf8_to_well_formed_slow(bytes: &[u8], first_block: usize) -> alloc::string::String {
    // SAFETY: each backend is only called where the CPU supports it.
    #[allow(unused_unsafe)]
    unsafe {
        call_best!(
            utf8_to_well_formed_slow(bytes, first_block),
            scalar = utf8::scalar_to_well_formed_slow
        )
    }
}

/// See [`utf16::simd::find_lone`].
#[inline(always)]
pub(crate) fn utf16_find_lone(s: &[u16]) -> Option<usize> {
    // SAFETY: each backend is only called where the CPU supports it.
    #[allow(unused_unsafe)]
    unsafe {
        call_best!(utf16_find_lone(s), scalar = utf16::scalar::find_lone)
    }
}

/// See [`utf16::simd::fix`].
///
/// # Safety
/// Same as [`utf16::simd::fix`], minus the CPU requirement.
#[inline(always)]
pub(crate) unsafe fn utf16_fix<const IN_PLACE: bool>(
    src: *const u16,
    dst: *mut u16,
    len: usize,
    start: usize,
) {
    // SAFETY: each backend is only called where the CPU supports it; the pointer
    // requirements are forwarded from the caller.
    unsafe { call_best!(utf16_fix::<IN_PLACE>(src, dst, len, start), scalar = utf16::scalar::fix) }
}
