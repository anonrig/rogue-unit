# rogue-unit

*Hunting down rogue code units at SIMD speed.*

A lone surrogate is a rogue (code) unit: half of a UTF-16 surrogate pair, with no partner,
that cannot be represented in any Unicode encoding. This crate finds and replaces them.

Fast UTF-8 and UTF-16 validation, and JavaScript's
[`String.prototype.toWellFormed`](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/String/toWellFormed),
in Rust. SIMD on every function, zero-copy whenever the input is already well-formed,
`no_std` (with optional `alloc` — disable default features for a zero-allocator build).

Try it live in the [WebAssembly SIMD128 playground](https://rogue-unit.yagiz.co)
(`playground/`, deployed on Cloudflare Workers via `node --run deploy`).

```rust
use std::borrow::Cow;

// UTF-8
assert!(rogue_unit::utf8::is_valid("Grüße, 世界 🌍".as_bytes()));
let s: &str = rogue_unit::utf8::validate(b"hello")?;            // borrows, no copy
let err = rogue_unit::utf8::validate(b"ab\xF0\x9F\x98").unwrap_err();
assert_eq!((err.valid_up_to(), err.error_len()), (2, None));     // same as core::str
assert_eq!(rogue_unit::utf8::to_well_formed(b"\xF0\x9F\x41"), "\u{FFFD}A"); // WHATWG lossy

// UTF-16 (native-endian code units, like a JS engine's strings)
let lone = [0x61, 0xD800, 0x62];
assert!(!rogue_unit::utf16::is_well_formed(&lone));                // isWellFormed()
assert_eq!(rogue_unit::utf16::first_lone_surrogate(&lone), Some(1));
assert_eq!(*rogue_unit::utf16::to_well_formed(&lone), [0x61, 0xFFFD, 0x62]); // toWellFormed()
assert!(matches!(rogue_unit::utf16::to_well_formed(&[0x61]), Cow::Borrowed(_)));
let mut buf = lone;
rogue_unit::utf16::to_well_formed_in_place(&mut buf);              // no allocation

// UTF-16LE / UTF-16BE byte slices (zero pre-swap, unaligned-safe)
assert!(rogue_unit::utf16::is_well_formed_be_bytes(&[0xD8, 0x3D, 0xDE, 0x00]));
let mut be = [0x00, 0x61, 0xD8, 0x00];
rogue_unit::utf16::to_well_formed_be_bytes_in_place(&mut be);
assert_eq!(be, [0x00, 0x61, 0xFF, 0xFD]);
```

<!-- RESULTS:BEGIN -->
## Benchmarks

Median throughput in **GiB/s** (higher is better), measured with
[criterion](https://github.com/bheisler/criterion.rs) on an **Apple M5 Max** (macOS,
Rust 1.100, `lto = "fat"`, `codegen-units = 1`). In each row, the fastest result
(within 0.5%) is **bold**. To reproduce, run `cargo bench -p rogue-unit-bench`, then
`python3 scripts/readme_results.py`.

### At a glance

| task (64 KiB / 32 Ki units) | rogue-unit | best competitor | vs. `std` |
|---|---:|---:|---:|
| UTF-8 validation, Latin text | **29.2** | 13.3 (simdutf8::basic) | 8.1× |
| UTF-8 validation, CJK text | **20.7** | 12.6 (simdutf8::basic) | 9.7× |
| UTF-8 validation, ASCII | **188** | 181 (simdutf8::compat) | 3.0× |
| `isWellFormed`, no surrogates | **150** | 62.6 (simdutf) | 18.9× |
| `isWellFormed`, emoji | **60.1** | 29.4 (simdutf) | 9.7× |
| `toWellFormed`, well-formed input | **54.7** | 25.7 (simdutf) | 51× |
| `toWellFormed`, a lone surrogate every 256 units | **41.1** | 17.3 (simdutf) | 37× |

### Competitors

- [`std`](https://doc.rust-lang.org/std/str/fn.from_utf8.html): the Rust standard library
  (`str::from_utf8`, `char::decode_utf16`, `String::from_utf8_lossy`).
- [simdutf](https://github.com/simdutf/simdutf) 7.7.1: the C++ library used by Node.js,
  Bun and WebKit. It is compiled with `-O3` and called through a thin `extern "C"` shim
  (`bench/cpp/shim.cpp`), and selects its NEON kernels at run time, as in production.
- [simdutf8](https://github.com/rusticstuff/simdutf8) 0.1.5: a Rust port of the same UTF-8
  algorithm, used by oxc. `basic` reports no error position. `compat` reports the same
  error as `std`, as `rogue_unit::utf8::validate` does.
- [encoding_rs](https://github.com/hsivonen/encoding_rs) 0.8: Firefox's encoding library.
  On AArch64, its UTF-8 validation calls simdutf8.
- `naive`: the loop a JavaScript engine would write by hand.

Inputs are generated deterministically from text samples (`bench/src/lib.rs`):

- `ascii`: English prose.
- `latin`: French and German, about 5% two-byte characters.
- `cyrillic`: Russian, mostly two-byte characters.
- `cjk`: Chinese and Japanese, three-byte characters.
- `emoji`: four-byte characters, which are surrogate pairs in UTF-16.
- `mixed`: HTML markup with text in five scripts.

`lone-every-N` puts a lone surrogate every *N* code units into the `mixed` text. A test
in `bench/` checks that every competitor gives the same answer on every input, so no
competitor can look fast by being wrong.

### UTF-8 validation

#### `ascii`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **32.05** | 11.68 | 7.60 | 11.71 | 11.39 | 12.31 |
| 1 KiB | **182** | 138 | 88.55 | 151 | 151 | 53.70 |
| 64 KiB | **188** | 171 | 106 | 177 | 181 | 61.75 |
| 1 MiB | 94.92 | 98.94 | **100** | 98.31 | 99.40 | 46.99 |

#### `latin`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **9.30** | 3.28 | 4.98 | 2.56 | 2.60 | 2.64 |
| 1 KiB | **22.21** | 12.85 | 12.79 | 11.90 | 12.47 | 3.21 |
| 64 KiB | **29.23** | 12.91 | 13.08 | 13.33 | 12.56 | 3.61 |
| 1 MiB | **28.06** | 10.91 | 11.58 | 12.50 | 10.68 | 3.48 |

#### `cyrillic`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **7.24** | 2.36 | 4.73 | 2.64 | 2.73 | 2.09 |
| 1 KiB | **24.45** | 12.24 | 12.11 | 12.61 | 11.61 | 2.58 |
| 64 KiB | **28.44** | 12.49 | 12.03 | 12.78 | 12.54 | 2.74 |
| 1 MiB | **25.46** | 12.31 | 12.62 | 12.20 | 11.57 | 2.77 |

#### `cjk`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **7.92** | 3.26 | 3.77 | 2.00 | 1.95 | 2.05 |
| 1 KiB | **20.01** | 10.64 | 11.85 | 12.45 | 10.56 | 2.12 |
| 64 KiB | **20.74** | 11.32 | 10.97 | 12.56 | 11.76 | 2.13 |
| 1 MiB | **19.44** | 11.82 | 12.61 | 11.71 | 12.18 | 2.15 |

#### `emoji`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **9.10** | 3.03 | 4.66 | 3.05 | 3.11 | 3.14 |
| 1 KiB | **12.81** | 12.53 | 12.64 | 12.37 | 12.38 | 2.84 |
| 64 KiB | **14.27** | 10.10 | 11.86 | 12.25 | 11.37 | 2.80 |
| 1 MiB | **13.22** | 12.48 | 12.70 | 12.35 | 11.96 | 3.28 |

#### `mixed`

The 32-byte `mixed` input happens to be ASCII (an HTML tag), so it takes the
short-ASCII path.

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **29.13** | 10.99 | 7.11 | 10.63 | 11.91 | 11.46 |
| 1 KiB | **12.96** | 12.15 | 12.47 | 12.51 | 12.09 | 2.66 |
| 64 KiB | **14.42** | 11.89 | 12.23 | 12.09 | 11.82 | 2.61 |
| 1 MiB | **13.70** | 11.59 | 11.73 | 12.33 | 12.30 | 2.67 |

### UTF-8 lossy decoding: `utf8::to_well_formed`, like `TextDecoder` (64 KiB `mixed`)

Valid input is returned without copying. Invalid input is decoded in a single streaming
SIMD pass (`to_well_formed_streaming`), adapting between 4-block sparse stepping and
single-vector dense stepping with inline short-span copies.

| input | **rogue-unit** | encoding_rs | std |
|---|---:|---:|---:|
| error-every-4KiB | **12.76** | 10.36 | 2.71 |
| error-every-64B | **3.83** | 1.49 | 2.02 |
| valid | **15.18** | 12.88 | 2.88 |

### UTF-16 `isWellFormed`

#### `ascii`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **25.03** | 9.84 | 4.95 | 12.76 | 5.65 |
| 512 units | **125** | 16.20 | 4.93 | 41.50 | 7.00 |
| 32 Kiunits | **150** | 17.09 | 5.91 | 62.59 | 7.93 |
| 512 Kiunits | **112** | 18.24 | 5.95 | 64.01 | 7.76 |

#### `cjk`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **28.41** | 10.60 | 5.28 | 12.89 | 5.82 |
| 512 units | **149** | 16.34 | 5.10 | 43.79 | 7.06 |
| 32 Kiunits | **131** | 17.86 | 5.90 | 55.76 | 7.78 |
| 512 Kiunits | **111** | 18.03 | 5.41 | 55.86 | 7.63 |

#### `emoji`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **20.73** | 4.24 | 5.78 | 10.72 | 6.08 |
| 512 units | **50.36** | 6.03 | 6.23 | 22.16 | 5.70 |
| 32 Kiunits | **60.11** | 6.86 | 7.07 | 29.44 | 6.22 |
| 512 Kiunits | **61.01** | 6.25 | 5.77 | 24.29 | 5.83 |

#### `mixed`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **23.46** | 7.82 | 5.04 | 14.14 | 4.94 |
| 512 units | **50.30** | 14.96 | 5.01 | 28.08 | 6.50 |
| 32 Kiunits | **63.70** | 12.72 | 4.89 | 24.32 | 6.54 |
| 512 Kiunits | **62.63** | 14.84 | 5.35 | 28.19 | 6.13 |

### UTF-16 `toWellFormed` (32 Ki code units)

#### Returning a new string only if needed: the `String.prototype.toWellFormed` API

`rogue-unit` returns `Cow::Borrowed` for well-formed input. With simdutf, the
equivalent is to validate first, then allocate and convert only if the input is invalid.

| input | **rogue-unit (Cow)** | simdutf (C++) validate+convert | std (collect) |
|---|---:|---:|---:|
| lone-every-16 | **23.69** | 13.13 | 1.00 |
| lone-every-256 | **41.13** | 17.28 | 1.11 |
| lone-every-4096 | **48.19** | 17.97 | 1.15 |
| valid-ascii | **140** | 54.02 | 1.11 |
| valid-cjk | **130** | 54.25 | 1.19 |
| valid-emoji | **57.73** | 25.57 | 1.23 |
| valid-mixed | **54.66** | 25.69 | 1.07 |

#### Into a caller-provided buffer (every code unit is written)

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| lone-every-16 | **30.98** | 5.29 | 2.61 | 20.15 | 2.19 |
| lone-every-256 | **57.54** | 10.14 | 3.12 | 30.59 | 2.28 |
| lone-every-4096 | **62.08** | 12.49 | 3.49 | 31.67 | 2.42 |
| valid-ascii | **103** | 13.02 | 6.78 | 31.97 | 3.06 |
| valid-cjk | **106** | 14.75 | 3.65 | 31.50 | 3.01 |
| valid-emoji | **61.53** | 6.31 | 6.20 | 31.19 | 2.76 |
| valid-mixed | **60.93** | 12.88 | 3.51 | 31.37 | 2.49 |

#### In place

Only `encoding_rs` offers this. The copy each iteration needs is made outside the
timed region.

| input | **rogue-unit** | encoding_rs |
|---|---:|---:|
| lone-every-16 | **14.75** | 3.34 |
| lone-every-256 | **40.19** | 8.02 |
| lone-every-4096 | **50.41** | 13.15 |
| valid-ascii | **97.33** | 15.21 |
| valid-cjk | **107** | 15.02 |
| valid-emoji | **62.67** | 6.46 |
| valid-mixed | **52.50** | 10.06 |

### Backends compared

These are the same inputs on every backend this machine can run. They show what SIMD
buys over the scalar code, and what hand-written NEON buys over the nightly `core::simd`
API. To run them: `cargo +nightly bench -p rogue-unit-bench --features portable-simd
--bench backends`.

#### UTF-8 validation (64 KiB)

| input | neon | portable | scalar |
|---|---:|---:|---:|
| ascii | **184** | 178 | 62.38 |
| cjk | **22.65** | 22.50 | 2.18 |
| mixed | **15.38** | 15.02 | 2.74 |

#### UTF-16 `isWellFormed` (32 Ki units)

| input | neon | portable | scalar |
|---|---:|---:|---:|
| ascii | **149** | 109 | 24.46 |
| emoji | **70.40** | 40.19 | 4.61 |
| mixed | **70.37** | 39.05 | 18.94 |

#### UTF-16 `toWellFormed` into a buffer (32 Ki units)

| input | neon | portable | scalar |
|---|---:|---:|---:|
| lone-every-256 | **63.06** | 35.52 | 14.85 |
| valid-emoji | **69.59** | 38.96 | 4.10 |

<!-- RESULTS:END -->

## How it works

### UTF-8: adaptive 5-tier validation and fused streaming lossy decoding

Validation dispatches adaptively across five specialized SIMD tiers based on the maximum
byte value in each 4-vector block (`src/utf8/simd.rs`):

1. **ASCII (`max < 0x80`):** a 16-vector unrolled OR-reduction fast entry (256 B on
   NEON/SSE4.1/Wasm, 512 B on AVX2, 1,024 B on AVX-512) with zero stack frame or
   callee-saved SIMD spills, plus a pure-ASCII tail shortcut before loading any lookup
   tables.
2. **1+2-byte UTF-8 (`max < 0xE0`, Latin / Cyrillic / Greek / Arabic / Hebrew):** 8 ALU
   instructions per vector (`prev_lead == is_cont`, `max < 0xE0`, and `min(v + 0x40) >= 2`
   to reject overlong `0xC0`/`0xC1`). On AVX-512 this runs directly on 64-bit opmasks
   (`__mmask64`) with scalar `shld` shifts.
3. **1+3-byte UTF-8 (`max < 0xF0`, CJK):** 11 instructions per vector using a single table
   lookup (`CJK_LEAD_TABLE`) to isolate unrestricted 3-byte leads (`0xE1..=0xEC`,
   `0xEE..=0xEF`) and verify `is_cont == (prev1_is_3 | prev2_is_3)`, or pure opmask
   comparisons with zero table lookups on AVX-512.
4. **1+4-byte UTF-8 (`U+10000..=U+3FFFF`, emoji / Planes 1–3):** 11 instructions per
   vector with zero table lookups (`lead == 0xF0`, `is_cont == prev1 | prev2 | prev3`, and
   `prev1(lead) => v >= 0x90`), or pure opmask arithmetic on AVX-512.
5. **General UTF-8 (Keiser–Lemire lookup):** handles every 1- to 4-byte sequence with
   precomputed `b1 = BYTE_1_HIGH[hi] & BYTE_1_LOW[lo]` (computing `shr4` once per vector
   instead of twice). On x86-64 CPUs with AVX-512 VBMI (Intel Ice Lake / Sapphire Rapids /
   Granite Rapids, AMD EPYC Zen 4 / Zen 5), `avx512_run_general_vbmi` computes `b1` and
   `b2` via 64-entry `vpermb` tables with zero nibble shifts or masks.

- **Exact errors at no cost to the fast path.** On error, `locate_error_simd` pinpoints
  the exact failing byte with SIMD (`first_nonzero`) so the scalar decoder inspects only
  the single failing sequence (`core::str` / WHATWG maximal subpart semantics).
- **Zero-`_memcpy` short strings and tails.** Pure-ASCII inputs under 64 bytes use
  branchless overlapping `u64`/`u32` loads. Non-ASCII tails use an overlapping zero-padded
  shuffle (`vqtbl1q_u8` on NEON, `pshufb` on SSE4.1/AVX2, `i8x16.swizzle` on Wasm), a
  single page-fault-safe masked load (`vmovdqu8 zmm{k}{z}`) on AVX-512, or branchless
  stack padding.
- **Fused single-read streaming lossy decoding (`utf8::to_well_formed`).** Valid input is
  borrowed without copying; invalid input is speculatively copied to the output buffer as
  each block or vector is validated (`to_well_formed_streaming`), reading every valid byte
  once and rewinding only on the failing block (with a fast path for single-byte errors on
  ASCII boundaries).

### UTF-16: single-load carried-high-surrogate validation and hybrid patching

A code unit is a lone surrogate iff it is a high surrogate (`0xD800..=0xDBFF`) not
followed by a low surrogate (`0xDC00..=0xDFFF`), or a low surrogate not preceded by a
high one. Instead of issuing overlapping unaligned loads, both `find_lone` and `fix` start
at index `0` and carry each vector's `is_high` mask across vector boundaries (`prev1` /
`next1`), loading every code unit from memory **once**:

```text
mismatch = prev_high ^ is_low
lone     = (is_low & !prev_high) | next1(prev_high & !is_low)
```

Short strings (`LANES <= len < 4 * LANES`) take a 1-/2-vector `any_surrogate` fast exit;
longer inputs escalate adaptively through three levels:

1. **Clean**: 8-vector horizontal minimum (`(x - 0xD800) < 0x0800`; 256 B on NEON/AVX2,
   512 B on AVX-512). Most text stops here.
2. **Paired**: `prev_high == is_low`, batched across 8 vectors (2 blocks) per horizontal
   reduction for up to 32 blocks before re-testing for clean stretches. Emoji-heavy and
   mixed HTML text stops here.
3. **Broken**: sparse errors (`<= 8` mismatches per block) are patched via a packed
   bitmask (`bitmask4`), while dense broken runs escalate to a branchless SIMD replacement
   loop (using masked `vmovdqu16` stores in place on AVX-512).

On NEON, both validation and replacement use plain `ldp` / `stp` (`vld1q_u16` /
`vst1q_u16`) to load and store 16 code units at a time, extracting all 16 high bytes with
a single `uzp2.16b` (`uzp1.16b` on big-endian) so every surrogate test runs at 16 code
units per 16-byte instruction without `vld2`/`vst2` overhead. `to_well_formed` returns
`Cow::Borrowed` for well-formed input, or `memcpy`s the clean prefix and runs the kernel
only from the first lone surrogate onward.

Raw UTF-16LE and UTF-16BE byte slices (`is_well_formed_{le,be}_bytes`,
`first_lone_surrogate_{le,be}_bytes`, `to_well_formed_{le,be}_bytes{,_in_place,_into}`)
delegate straight to the native `&[u16]` kernels when endianness and 2-byte alignment
match, and otherwise run zero-swap unaligned SIMD kernels on NEON (`vuzp2q_u8`/`vuzp1q_u8`),
AVX-512, AVX2, SSE2, and WebAssembly SIMD128 (or endian-parametric zero-swap `u64` SWAR on
other targets), testing `(lane & 0x00F8) == 0x00D8` directly on non-native byte order.

### Dispatch and backends

| Backend | Target | Selected |
|---|---|---|
| NEON | AArch64, little- and big-endian (AWS Graviton, Ampere, Nvidia Grace, Apple Silicon, Linux/Windows on ARM) | at compile time (NEON is baseline) |
| AVX-512 | x86-64 with AVX-512F + AVX-512BW (plus automatic AVX-512 VBMI `vpermb` UTF-8 and 64-lane `vpermt2b` UTF-16 on Ice Lake / Sapphire Rapids / Granite Rapids and AMD EPYC Zen 4 / Zen 5) | at compile time with `-C target-cpu=…`, else at run time (`std` feature) |
| AVX2 | x86 / x86-64 (`x86-64-v3`: Intel Haswell+, AMD EPYC Zen 1–3) | at compile time with `-C target-cpu=…`, else at run time (`std` feature) |
| SSE4.1 | x86 / x86-64 (`x86-64-v2`: older Xeons, Intel Atoms, AVX-masked VMs) | at compile time with `-C target-cpu=…`, else at run time (`std` feature) |
| SSSE3 | x86 / x86-64 (post-2006 CPUs with `pshufb`/`palignr` lacking SSE4.1) | at compile time with `-C target-feature=+ssse3`, else at run time (`std` feature); full 5-tier UTF-8 + 128-bit UTF-16 |
| SSE2 | x86 / x86-64 baseline (every x86-64 CPU, even in `no_std` without `-C target-cpu=…`) | fallback when AVX-512/AVX2/SSE4.1/SSSE3 aren't available; full SIMD UTF-16 + ASCII-accelerated UTF-8 |
| RVV 1.0 | RISC-V 64-bit (`riscv64`: SiFive, SpacemiT K1, T-Head C910/C920, RVA23) | vector-length-agnostic (128/256/512-bit) via stable inline `asm!`; compile-time `+v` or Linux `AT_HWCAP` run-time detection |
| LASX / LSX | LoongArch64 (`loongarch64`: Loongson 3A5000/3A6000/3C5000) | opt-in `loongarch-simd` feature (Rust 1.101+); 256-bit LASX (`xvpickod.b`, 32-lane UTF-16) and 128-bit LSX (`vpickod.b`, 16-lane UTF-16 + zero-swap UTF-16LE/BE bytes), compile-time or Linux `AT_HWCAP` |
| SIMD128 | WebAssembly (`wasm32`, plus nightly `wasm64` via `wasm64-simd`: Wasmtime/WASI, Cloudflare Workers, Fastly Compute, Deno, Node.js, browsers) | at compile time with `-C target-feature=+simd128` (16-lane high-byte UTF-16 packing via `i8x16.shuffle`, plus optional `+relaxed-simd` for `i8x16_relaxed_swizzle` / `i16x8_relaxed_laneselect`) |
| `core::simd` | any target (`powerpc64`/`powerpc64le`, `s390x`, etc.), nightly only | `portable-simd` feature, on targets without the above |
| scalar | everything else | fallback; UTF-16 uses endian-independent SWAR (4 units per `u64`) |

The algorithms are written once, generic over small traits (`Utf8Vector`, and
`Utf16Vector` with its `Utf16Mask`). Each backend implements them with its intrinsics.
The UTF-16 trait has semantic operations (`any_surrogate4`, `any_surrogate8`, `classify`,
`replace`) rather than raw arithmetic, which lets NEON (`vuzp2q_u8`) and WebAssembly
SIMD128 (`i8x16.shuffle`) extract 16 high bytes per vector, AVX-512 operate on native
32-bit opmasks (`__mmask32`), and SSE4.1 / AVX2 / SSE2 / `core::simd` use 16-bit vector
lanes. The generic functions are `#[inline(always)]`,
so they are compiled into each backend's `#[target_feature]` entry point with that
backend's instructions (the pattern oxc's `oxc_simd` uses). On AArch64 and WebAssembly
SIMD128 the public functions call SIMD code directly, with no dispatch at all.

**Why Rust intrinsics and not C++?** SIMD kernels are often written in C++ and called
through FFI, but that is unnecessary here: `core::arch` exposes the
same NEON/AVX2 intrinsics, and the benchmarks above compare directly against simdutf,
the state-of-the-art C++ library, compiled with `-O3` from the same build. Rust also
inlines the kernels into callers, which matters for short strings, where an FFI call
cannot be inlined.

## Correctness

- **Conformance** (`tests/conformance.rs`): every UTF-8 and UTF-16 case from the
  web-platform-tests `encoding/` suite that applies (`textdecoder-fatal`,
  `textdecoder-eof`, `textdecoder-utf16-surrogates`, `textencoder-utf16-surrogates`,
  `api-surrogates-utf8`), and test262's `toWellFormed`/`isWellFormed` cases. Each runs
  on every backend, embedded across 16-, 32-, 64-, 128- and 256-unit boundaries in ASCII,
  2-byte, 3-byte and surrogate-pair text.
- **Exhaustive** (`tests/exhaustive.rs`): all 16.8 million 1-, 2- and 3-byte inputs at
  five positions (including across 64-, 128- and 256-byte boundaries and at end of
  input); every 4-byte combination of the 25 bytes where UTF-8's rules change, at 14
  offsets; every UTF-16 sequence of up to 3 interesting code units at 21 offsets in two
  kinds of text.
- **Differential**: 40,000 random inputs checked against `core::str::from_utf8` (exact
  error position), `String::from_utf8_lossy`, and a line-by-line transcription of the
  ECMA-262 `toWellFormed` algorithm; on every backend, through all three output modes
  (`Cow`, into a buffer, in place).
- **Fuzzing** (`fuzz/`, cargo-fuzz + libFuzzer + AddressSanitizer): differential targets
  for UTF-8 (vs. std) and UTF-16 (vs. `char::decode_utf16`) over every backend. CI fuzzes
  each for 2 minutes per run.
- **The tests can fail**: injecting a one-bit bug into the UTF-8 tables, or dropping the
  "preceded by a high surrogate" condition from the UTF-16 mask, is caught immediately.
- **Benchmarks check themselves**: `bench/` has a test that every competitor agrees on
  every benchmark input, so no implementation is "fast" by being wrong.
- **Miri (`cargo +nightly miri test -Zmiri-tree-borrows`)**: CI formally checks `unsafe`
  pointer arithmetic, unaligned `utf16::bytes` access, `portable-simd`, and streaming
  validators under Tree Borrows on both little-endian `x86-64` and big-endian `powerpc64`.
- Every `unsafe` block has a `// SAFETY:` comment (enforced by clippy).

## Limitations

- **SIMD backends:** NEON on AArch64 (little- and big-endian), AVX-512 (`avx512f` +
  `avx512bw`, plus VBMI), AVX2, SSE4.1, SSSE3 and baseline SSE2 on x86/x86-64, RVV 1.0 on
  `riscv64` (stable MSRV 1.89+), LSX on `loongarch64` (`loongarch-simd`, Rust 1.101+), and
  SIMD128 (with optional `relaxed-simd`) on `wasm32` (and nightly `wasm64`).
  - **x86-64 baseline SSE2** (pre-2006 CPUs without SSSE3, or `no_std` builds without
    `-C target-cpu=…` / `-C target-feature=+ssse3`) runs full 128-bit SIMD for UTF-16 and
    ASCII-skipping SIMD for UTF-8, delegating non-ASCII UTF-8 tails to
    `core::str::from_utf8`. Only pre-SSE2 32-bit x86 falls back to scalar.
  - **AArch64:** SVE/SVE2 isn't used (Rust `core::arch` SVE intrinsics are still unstable).
  - **PowerPC (`powerpc64`/`powerpc64le`), IBM Z (`s390x`), and 32-bit ARM (`armv7`):**
    their `core::arch` SIMD intrinsics are still unstable in Rust. On stable they use the
    endian-independent scalar/SWAR fallback; on nightly, enabling `--features portable-simd`
    vectorizes them through LLVM (`core::simd`).
- **Performance is tuned and measured on Apple Silicon only.** Every number in this README
  is from an Apple M5 Max.
  - The x86-64 (AVX-512, AVX2, SSE4.1, SSE2) and WebAssembly SIMD128 / `relaxed-simd`
    backends are *correct*: the full conformance, exhaustive and differential test suite
    runs on every one of them in CI (real x86-64 Linux hardware for SSE2/SSE4.1/AVX2,
    native or Intel SDE `-icx` for AVX-512 + VBMI, and Node.js WASI for `wasm32` SIMD128
    and `relaxed-simd`).
  - They have not yet been benchmarked or micro-tuned on native Xeon/EPYC/Graviton server
    silicon; Rosetta timings say nothing about native x86 performance, so none are reported.
- **The `core::simd` backend needs nightly Rust.** `std::simd` is unstable, and its API
  has changed between nightlies.
  - The dispatcher uses it only on targets without a hand-written backend (e.g.
    PowerPC AltiVec/VSX, IBM Z z/Vector, LoongArch LSX, RISC-V RVV via LLVM).
  - It uses 16-bit lanes rather than NEON's high-byte `uzp2` packing.
    See [the backend comparison](#backends-compared) for what that costs.
- **Non-AArch64 big-endian targets use the scalar/SWAR code on stable** (or `portable-simd`
  on nightly). Big-endian AArch64 (`aarch64_be`) uses NEON. CI runs the full test suite on
  big-endian PowerPC under QEMU (plus Miri Tree Borrows).
- **No transcoding.** UTF-8 ↔ UTF-16 conversion is out of scope. Allocating APIs
  (`utf8::to_well_formed`, `utf8::to_well_formed_into`, `utf8::validate_owned`,
  `utf16::to_well_formed{,_le_bytes,_be_bytes}`) are gated behind the `alloc` feature and
  only allocate for invalid input (or append directly into a reused buffer). Streaming
  validators (`utf8::StreamValidator`, `utf16::StreamValidator`,
  `utf16::BytesStreamValidator`) and `utf8::chunks` work with zero allocation in `no_std`.
- **Very short inputs:** UTF-16 strings shorter than 8 code units use the scalar SWAR code.
  Short non-ASCII UTF-8 (under one SIMD vector) uses branchless stack padding (or a single
  masked load on AVX-512) rather than a heap or `memcpy` call.
- **No C++ in the library.** C++ kernels behind FFI turned out to be unnecessary (see
  "Why Rust intrinsics and not C++?"), so the library is pure Rust. The only C++ is the
  simdutf competitor in `bench/`, which builds with Clang or GCC on macOS and Linux.
- **Conformance tests are ported, not run in place.** The WPT and test262 cases were
  transcribed into Rust tests. They don't run under the WPT or test262 harnesses. The
  inputs and expected outputs are the same, but the WPT tests' stream and BOM options
  have no counterpart here.
- **MSRV is Rust 1.89** (edition 2024).

## Development

```sh
cargo test                                   # all backends this CPU can run
cargo +nightly test --features portable-simd # plus the core::simd backend
cargo clippy --workspace --all-targets       # pedantic, see [workspace.lints]
cargo fmt --all
cargo bench -p rogue-unit-bench              # criterion; see bench/
python3 scripts/bench_report.py              # Markdown tables from target/criterion
cd fuzz && cargo +nightly fuzz run utf8      # or utf16
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --manifest-path component/Cargo.toml --target wasm32-wasip2 --release
```

`wit/world.wit` defines the `rogue-unit:encoding@0.2.0` WebAssembly Component Model
interface (`utf8`, `utf16`, and `info`). The `#![no_std]` crate in `component/` compiles
directly with stable `rustc --target wasm32-wasip2` into a zero-WASI-import component
ready for Wasmtime, Spin, `jco`, Go, Python, or Rust hosts.

### Supported platforms

| platform | backend | tested in CI |
|---|---|---|
| macOS on Apple Silicon | NEON | tests (`std`, zero-alloc, `alloc`), clippy, nightly, benchmark build |
| Linux on AArch64 (AWS Graviton, Ampere, Nvidia Grace, `aarch64_be`, etc.) | NEON | tests, clippy, benchmark build |
| Linux on x86-64 with AVX-512 (`x86-64-v4` + VBMI: Xeon Skylake-X / Ice Lake+, EPYC Zen 4+) | AVX-512F + AVX-512BW (+ VBMI), detected at run time or enabled at compile time | tests (native or Intel SDE `-icx`), clippy |
| Linux on x86-64 with AVX2 (`x86-64-v3`: Haswell+, Zen 1–3) | AVX2, detected at run time or enabled at compile time | tests, clippy, nightly, benchmark build, fuzzing |
| Linux on x86-64 with SSE4.1 (`x86-64-v2`) | SSE4.1, detected at run time or enabled at compile time | tests, clippy, fuzzing |
| Linux on x86-64 with SSSE3 | SSSE3 (`pshufb`/`palignr`, full 5-tier UTF-8 + 128-bit UTF-16) | tests, clippy |
| Linux on x86-64 baseline / `no_std` (no `-C target-cpu`) | SSE2 (full SIMD UTF-16 + ASCII-accelerated UTF-8) | tests (zero-alloc + `alloc`), clippy |
| Windows on x86-64 (MSVC) | AVX-512 / AVX2 / SSE4.1 / SSSE3 / SSE2 | tests (`std`, zero-alloc, `alloc`), clippy |
| Linux on x86 32-bit (`i686`) | AVX2 / SSE4.1 / SSSE3 / SSE2, detected at run time or enabled at compile time | clippy |
| Linux on RISC-V 64-bit (`riscv64`) | RVV 1.0 (vector-length agnostic, Linux `AT_HWCAP` or `+v`), or scalar fallback | tests under QEMU (`vlen=128`, `vlen=256`, and `v=false`), clippy |
| Linux on LoongArch64 (`loongarch64`) | LSX 128-bit (`loongarch-simd`, Rust 1.101+, `AT_HWCAP` or `+lsx`), or scalar | tests under QEMU (nightly), clippy |
| WebAssembly (`wasm32` / WASI P1 & P2 Component, nightly `wasm64`) | SIMD128 16-lane UTF-16 (`+simd128`, optional `+relaxed-simd`, nightly `wasm64-simd`) or scalar | WASI P1 tests + WASI P2 WIT Component (`wit/world.wit`, zero WASI imports) via `jco` under Node.js, `wasm64` nightly check, clippy |
| PowerPC (`powerpc64`/`powerpc64le`), IBM Z (`s390x`), 32-bit ARM (`armv7`) | scalar/SWAR on stable, `core::simd` on nightly (`portable-simd`) | big-endian PowerPC tests under QEMU |

The library has no OS-specific code: disabling default features requires only `core` (no
allocator needed for validation, in-place, and buffer-target APIs). Enable `alloc` for
`Cow`/`String`/`Vec` APIs, or `std` (default) for run-time CPU detection on x86 / x86-64,
Linux `riscv64`, and Linux `loongarch64`.

To test the Linux builds from a Mac, run the same commands in a container (Docker or
OrbStack; `--platform linux/amd64` for x86-64), with a separate target directory:

```sh
docker run --rm -v "$PWD":/src -w /src -e CARGO_TARGET_DIR=target/linux rust cargo test --workspace
```

On an Apple Silicon Mac, the AVX2 backend can be tested under Rosetta 2, which runs
AVX2 code but does not advertise it, so enable it at compile time:

```sh
RUSTFLAGS="-C target-feature=+avx2" cargo test --target x86_64-apple-darwin
```

CI (`.github/workflows/ci.yml`) runs rustfmt; clippy with `-D warnings` on macOS
AArch64 (`std` and zero-alloc `no_std`), Linux AArch64, Linux x86-64 (runtime detection,
zero-alloc SSE2 `no_std`, `alloc` SSE2 `no_std`, `x86-64-v2` and `x86-64-v4`), Linux x86
(`i686`), and WebAssembly (`wasm32-wasip1` with `+simd128`, `+simd128,+relaxed-simd`,
zero-alloc, and scalar); tests (`std`, zero-alloc `no_std`, and `alloc` `no_std`) on macOS
AArch64, Linux AArch64, Linux x86-64 (run-time detection / SSE2, `x86-64-v2`, `haswell`,
and `x86-64-v4` / `icelake-server` natively or under Intel SDE), and WebAssembly SIMD128 +
`relaxed-simd` under Node.js WASI; the portable backend on nightly; the scalar path on
big-endian PowerPC under QEMU; MSRV (1.89); docs (`std` and zero-alloc); and both fuzz
targets.

## License

[MIT](LICENSE). The vendored simdutf sources in `bench/cpp/simdutf/` (benchmark-only,
not part of the library) keep their own Apache-2.0 / MIT license.
