# rogue-unit

*Hunting down rogue code units at SIMD speed.*

A lone surrogate is a rogue (code) unit: half of a UTF-16 surrogate pair, with no partner,
that cannot be represented in any Unicode encoding. This crate finds and replaces them.

Fast UTF-8 and UTF-16 validation, and JavaScript's
[`String.prototype.toWellFormed`](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/String/toWellFormed),
in Rust. SIMD on every function, zero-copy whenever the input is already well-formed,
`no_std`.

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
| UTF-8 validation, Latin text | **30.2** | 13.9 (simdutf8::basic) | 8.1× |
| UTF-8 validation, CJK text | **23.2** | 13.9 (simdutf8::basic) | 10.5× |
| UTF-8 validation, ASCII | 184 | 186 (simdutf8::compat) | 3.1× |
| `isWellFormed`, no surrogates | **162** | 62.7 (simdutf) | 19.8× |
| `isWellFormed`, emoji | **65.5** | 31.5 (simdutf) | 8.0× |
| `toWellFormed`, well-formed input | **62.4** | 29.7 (simdutf) | 54× |
| `toWellFormed`, a lone surrogate every 256 units | **53.9** | 19.5 (simdutf) | 47× |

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
| 32 B | **31.62** | 10.47 | 7.42 | 12.83 | 13.03 | 12.30 |
| 1 KiB | **169** | 139 | 89.51 | 152 | 151 | 53.60 |
| 64 KiB | 184 | 184 | 124 | 175 | **186** | 60.04 |
| 1 MiB | 124 | 125 | 124 | **125** | **126** | 57.55 |

#### `latin`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **9.09** | 3.29 | 5.17 | 2.63 | 2.66 | 2.61 |
| 1 KiB | **29.00** | 13.26 | 13.71 | 13.70 | 13.13 | 3.60 |
| 64 KiB | **30.23** | 13.48 | 13.87 | 13.90 | 13.46 | 3.71 |
| 1 MiB | **31.48** | 13.42 | 13.78 | 13.83 | 13.26 | 3.64 |

#### `cyrillic`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **9.81** | 2.46 | 5.10 | 2.91 | 3.00 | 2.76 |
| 1 KiB | **28.87** | 13.39 | 13.60 | 13.52 | 13.30 | 2.87 |
| 64 KiB | **31.24** | 13.46 | 13.81 | 13.70 | 13.38 | 2.89 |
| 1 MiB | **31.47** | 13.53 | 13.89 | 13.81 | 13.48 | 2.96 |

#### `cjk`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **7.98** | 3.60 | 4.27 | 2.16 | 2.14 | 2.33 |
| 1 KiB | **21.21** | 13.39 | 13.35 | 13.65 | 13.33 | 2.37 |
| 64 KiB | **23.24** | 13.48 | 13.86 | 13.87 | 13.47 | 2.22 |
| 1 MiB | **23.18** | 13.23 | 13.66 | 13.89 | 13.50 | 2.24 |

#### `emoji`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **9.57** | 3.06 | 5.09 | 2.87 | 2.62 | 2.73 |
| 1 KiB | **14.84** | 13.34 | 13.36 | 13.83 | 13.37 | 2.72 |
| 64 KiB | **15.35** | 13.50 | 13.86 | 13.88 | 13.54 | 3.00 |
| 1 MiB | **15.88** | 13.33 | 13.87 | 13.69 | 13.53 | 2.87 |

#### `mixed`

The 32-byte `mixed` input happens to be ASCII (an HTML tag), so it takes the
short-ASCII path.

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **32.07** | 10.74 | 7.58 | 12.24 | 12.41 | 11.77 |
| 1 KiB | **14.25** | 13.31 | 13.70 | 13.30 | 13.34 | 2.75 |
| 64 KiB | **15.71** | 13.38 | 13.75 | 13.43 | 13.29 | 2.80 |
| 1 MiB | **15.32** | 13.43 | 13.72 | 13.65 | 13.43 | 2.80 |

### UTF-8 lossy decoding: `utf8::to_well_formed`, like `TextDecoder` (64 KiB `mixed`)

Valid input is returned without copying. Invalid input is decoded in a single streaming
SIMD pass (`to_well_formed_streaming`), adapting between 4-block sparse stepping and
single-vector dense stepping with inline short-span copies.

| input | **rogue-unit** | encoding_rs | std |
|---|---:|---:|---:|
| error-every-4KiB | **11.21** | 10.42 | 2.76 |
| error-every-64B | **3.81** | 1.48 | 2.05 |
| valid | **15.69** | 13.40 | 2.85 |

### UTF-16 `isWellFormed`

#### `ascii`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **14.66** | 10.45 | 5.41 | 12.69 | 6.05 |
| 512 units | **156** | 17.84 | 5.26 | 44.24 | 7.69 |
| 32 Kiunits | **162** | 18.26 | 6.07 | 62.67 | 8.16 |
| 512 Kiunits | **124** | 18.28 | 5.95 | 49.07 | 7.99 |

#### `cjk`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **15.24** | 10.05 | 5.38 | 11.72 | 5.69 |
| 512 units | **154** | 17.86 | 5.24 | 44.03 | 7.46 |
| 32 Kiunits | **162** | 18.22 | 5.97 | 63.36 | 8.01 |
| 512 Kiunits | **123** | 18.34 | 6.06 | 63.45 | 8.08 |

#### `emoji`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **15.25** | 5.58 | 6.21 | 11.16 | 7.59 |
| 512 units | **58.11** | 7.14 | 7.28 | 27.95 | 7.70 |
| 32 Kiunits | **65.52** | 7.47 | 7.53 | 31.45 | 8.17 |
| 512 Kiunits | **65.35** | 7.62 | 7.56 | 31.57 | 8.78 |

#### `mixed`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **15.31** | 10.41 | 5.32 | 13.52 | 5.55 |
| 512 units | **55.96** | 14.60 | 5.49 | 27.51 | 6.77 |
| 32 Kiunits | **53.31** | 15.33 | 5.67 | 29.22 | 6.28 |
| 512 Kiunits | **60.83** | 15.33 | 6.06 | 29.73 | 6.67 |

### UTF-16 `toWellFormed` (32 Ki code units)

#### Returning a new string only if needed: the `String.prototype.toWellFormed` API

`rogue-unit` returns `Cow::Borrowed` for well-formed input. With simdutf, the
equivalent is to validate first, then allocate and convert only if the input is invalid.

| input | **rogue-unit (Cow)** | simdutf (C++) validate+convert | std (collect) |
|---|---:|---:|---:|
| lone-every-16 | **28.74** | 15.27 | 1.08 |
| lone-every-256 | **53.90** | 19.48 | 1.14 |
| lone-every-4096 | **56.28** | 20.09 | 1.18 |
| valid-ascii | **163** | 63.00 | 1.30 |
| valid-cjk | **163** | 62.75 | 1.31 |
| valid-emoji | **64.84** | 31.84 | 1.40 |
| valid-mixed | **62.36** | 29.71 | 1.16 |

#### Into a caller-provided buffer (every code unit is written)

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| lone-every-16 | **32.33** | 6.86 | 3.16 | 23.20 | 2.29 |
| lone-every-256 | **59.17** | 11.05 | 3.27 | 31.87 | 2.44 |
| lone-every-4096 | **68.29** | 12.69 | 3.54 | 32.16 | 2.54 |
| valid-ascii | **102** | 15.47 | 4.01 | 34.01 | 2.97 |
| valid-cjk | **114** | 15.58 | 3.80 | 33.85 | 2.70 |
| valid-emoji | **65.66** | 7.02 | 6.44 | 33.28 | 2.82 |
| valid-mixed | **67.07** | 13.29 | 3.64 | 33.89 | 2.56 |

#### In place

Only `encoding_rs` offers this. The copy each iteration needs is made outside the
timed region.

| input | **rogue-unit** | encoding_rs |
|---|---:|---:|
| lone-every-16 | **31.34** | 6.86 |
| lone-every-256 | **59.12** | 12.41 |
| lone-every-4096 | **61.46** | 14.43 |
| valid-ascii | **108** | 18.06 |
| valid-cjk | **112** | 18.14 |
| valid-emoji | **65.53** | 7.39 |
| valid-mixed | **62.94** | 15.10 |

### Backends compared

These are the same inputs on every backend this machine can run. They show what SIMD
buys over the scalar code, and what hand-written NEON buys over the nightly `core::simd`
API. To run them: `cargo +nightly bench -p rogue-unit-bench --features portable-simd
--bench backends`.

#### UTF-8 validation (64 KiB)

| input | neon | portable | scalar |
|---|---:|---:|---:|
| ascii | **187** | **187** | 61.32 |
| cjk | **22.81** | **22.70** | 2.21 |
| mixed | 15.62 | **15.73** | 2.81 |

#### UTF-16 `isWellFormed` (32 Ki units)

| input | neon | portable | scalar |
|---|---:|---:|---:|
| ascii | **163** | 113 | 25.10 |
| emoji | **65.30** | 37.24 | 4.16 |
| mixed | **62.26** | 39.49 | 19.30 |

#### UTF-16 `toWellFormed` into a buffer (32 Ki units)

| input | neon | portable | scalar |
|---|---:|---:|---:|
| lone-every-256 | **56.53** | 34.11 | 14.85 |
| valid-emoji | **62.46** | 36.37 | 4.03 |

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
a single `uzp2.16b` so every surrogate test runs at 16 code units per 16-byte instruction
without `vld2`/`vst2` overhead. `to_well_formed` returns `Cow::Borrowed` for well-formed
input, or `memcpy`s the clean prefix and runs the kernel only from the first lone
surrogate onward.

### Dispatch and backends

| Backend | Target | Selected |
|---|---|---|
| NEON | AArch64 (AWS Graviton, Ampere, Nvidia Grace, Apple Silicon, Linux/Windows on ARM) | at compile time (NEON is baseline) |
| AVX-512 | x86-64 with AVX-512F + AVX-512BW (plus automatic AVX-512 VBMI acceleration on Ice Lake / Sapphire Rapids / Granite Rapids and AMD EPYC Zen 4 / Zen 5) | at compile time with `-C target-cpu=…`, else at run time (`std` feature) |
| AVX2 | x86 / x86-64 (`x86-64-v3`: Intel Haswell+, AMD EPYC Zen 1–3) | at compile time with `-C target-cpu=…`, else at run time (`std` feature) |
| SSE4.1 | x86 / x86-64 (`x86-64-v2`: older Xeons, Intel Atoms, AVX-masked VMs) | at compile time with `-C target-cpu=…`, else at run time (`std` feature) |
| SIMD128 | WebAssembly (`wasm32`: Wasmtime/WASI, Cloudflare Workers, Fastly Compute, Deno, Node.js, browsers) | at compile time with `-C target-feature=+simd128` |
| `core::simd` | any target (`powerpc64`/`powerpc64le`, `s390x`, `loongarch64`, `riscv64`, etc.), nightly only | `portable-simd` feature, on targets without the above |
| scalar | everything else | fallback; UTF-16 uses endian-independent SWAR (4 units per `u64`) |

The algorithms are written once, generic over small traits (`Utf8Vector`, and
`Utf16Vector` with its `Utf16Mask`). Each backend implements them with its intrinsics.
The UTF-16 trait has semantic operations (`any_surrogate4`, `any_surrogate8`, `classify`,
`replace`) rather than raw arithmetic, which lets NEON extract 16 high bytes with
`vuzp2q_u8`, AVX-512 operate on native 32-bit opmasks (`__mmask32`), and SSE4.1 / AVX2 /
Wasm / `core::simd` use 16-bit vector lanes. The generic functions are `#[inline(always)]`,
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
- Every `unsafe` block has a `// SAFETY:` comment (enforced by clippy).

## Limitations

- **SIMD backends:** NEON on little-endian AArch64, AVX-512 (`avx512f` + `avx512bw`),
  AVX2 and SSE4.1 on x86/x86-64, and SIMD128 on `wasm32`.
  - **x86/x86-64 without SSE4.1** (pre-2008 CPUs, or `no_std` builds without
    `-C target-cpu=…`) uses the scalar fallback.
  - **AArch64:** SVE/SVE2 isn't used (Rust `core::arch` has no stable SVE intrinsics yet).
  - **PowerPC (`powerpc64`/`powerpc64le`), IBM Z (`s390x`), LoongArch (`loongarch64`) and
    RISC-V (`riscv64`):** their `core::arch` SIMD intrinsics are still unstable in Rust.
    On stable they use the endian-independent scalar/SWAR fallback; on nightly, enabling
    `--features portable-simd` vectorizes them through LLVM (`core::simd`).
- **Performance is tuned and measured on Apple Silicon only.** Every number in this README
  is from an Apple M5 Max.
  - The x86-64 (AVX-512, AVX2, SSE4.1) and WebAssembly SIMD128 backends are *correct*: the
    full conformance, exhaustive and differential test suite runs on every one of them in
    CI (real x86-64 Linux hardware for SSE4.1/AVX2, native or Intel SDE `-icx` for AVX-512
    + VBMI, and Node.js WASI for `wasm32` SIMD128).
  - They have not yet been benchmarked or micro-tuned on native Xeon/EPYC/Graviton server
    silicon; Rosetta timings say nothing about native x86 performance, so none are reported.
- **The `core::simd` backend needs nightly Rust.** `std::simd` is unstable, and its API
  has changed between nightlies.
  - The dispatcher uses it only on targets without a hand-written backend (e.g.
    PowerPC AltiVec/VSX, IBM Z z/Vector, LoongArch LSX, RISC-V RVV via LLVM).
  - It uses 16-bit lanes rather than NEON's high-byte `uzp2` packing.
    See [the backend comparison](#backends-compared) for what that costs.
- **Big-endian targets use the scalar code on stable** (or `portable-simd` on nightly). It
  is correct there (CI runs the tests on big-endian PowerPC under QEMU).
- **UTF-16 means native-endian `&[u16]`.** That is what JavaScript engines, Java, Windows
  and `str::encode_utf16` use. There is no UTF-16LE/BE *byte* API: byte-swap first if your
  data is in the non-native order. (simdutf has both.)
- **No streaming UTF-8 validation.** Each call validates one complete slice. A sequence
  split across two buffers (`TextDecoder`'s `stream: true`) needs the caller to carry the
  incomplete tail over. `Utf8Error::error_len() == None` tells you exactly when that
  happens.
- **No transcoding.** UTF-8 ↔ UTF-16 conversion is out of scope. `utf8::to_well_formed`
  (lossy decoding) is the only UTF-8 function that allocates, and only for invalid input.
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
```

### Supported platforms

| platform | backend | tested in CI |
|---|---|---|
| macOS on Apple Silicon | NEON | tests, clippy, nightly, benchmark build |
| Linux on AArch64 (AWS Graviton, Ampere, Nvidia Grace, etc.) | NEON | tests, clippy, benchmark build |
| Linux on x86-64 with AVX-512 (`x86-64-v4` + VBMI: Xeon Skylake-X / Ice Lake+, EPYC Zen 4+) | AVX-512F + AVX-512BW (+ VBMI), detected at run time or enabled at compile time | tests (native or Intel SDE `-icx`), clippy |
| Linux on x86-64 with AVX2 (`x86-64-v3`: Haswell+, Zen 1–3) | AVX2, detected at run time or enabled at compile time | tests, clippy, nightly, benchmark build, fuzzing |
| Linux on x86-64 with SSE4.1 (`x86-64-v2`) | SSE4.1, detected at run time or enabled at compile time | tests, clippy, fuzzing |
| Linux on x86 32-bit (`i686`) | AVX2 / SSE4.1, detected at run time or enabled at compile time | clippy |
| WebAssembly (`wasm32` / WASI) | SIMD128 (`-C target-feature=+simd128`) or scalar | tests under Node.js WASI, clippy |
| PowerPC (`powerpc64`/`powerpc64le`), IBM Z (`s390x`), LoongArch (`loongarch64`), RISC-V (`riscv64`) | scalar/SWAR on stable, `core::simd` on nightly (`portable-simd`) | big-endian PowerPC tests under QEMU |

The library has no OS-specific code: it needs only `core` and `alloc`, plus `std` for
run-time CPU detection on x86 / x86-64. Windows and other operating systems use the same
backends but are not tested in CI.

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
AArch64, Linux AArch64, Linux x86-64 (runtime detection, `no_std`, `x86-64-v2` and
`x86-64-v4`), Linux x86 (`i686`), and WebAssembly (`wasm32-wasip1`); tests on macOS
AArch64, Linux AArch64, Linux x86-64 (run-time detection, `x86-64-v2`, `haswell`, and
`x86-64-v4` natively or under Intel SDE), and WebAssembly SIMD128 under Node.js WASI; the portable backend
on nightly; the scalar path on big-endian PowerPC under QEMU; MSRV (1.89); docs; and both
fuzz targets.

## License

[MIT](LICENSE). The vendored simdutf sources in `bench/cpp/simdutf/` (benchmark-only,
not part of the library) keep their own Apache-2.0 / MIT license.
