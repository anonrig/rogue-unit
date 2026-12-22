//! x86 / x86-64 SSE4.1 backend (includes SSSE3 and SSE2; `x86-64-v2` baseline).
//!
//! Selected at compile time when SSE4.1 is enabled (e.g. `-C target-cpu=x86-64-v2`), and
//! otherwise at run time when the `std` feature can detect it on CPUs without AVX2 or
//! AVX-512.
//!
//! None of the kernels' inner loops have a use for what SSE4.1 adds, so this is the SSSE3
//! backend, compiled with SSE4.1 enabled.

use crate::arch::{sse2, ssse3};

utf8_backend!(ssse3::U8x16, #[inline] #[target_feature(enable = "sse4.1")]);
utf16_backend!(sse2::U16x8, #[inline] #[target_feature(enable = "sse4.1")]);
