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
[criterion](https://github.com/bheisler/criterion.rs) on an **Apple M4 Pro** (macOS,
Rust 1.100, `lto = "fat"`, `codegen-units = 1`). In each row, the fastest result
(within 0.5%) is **bold**. To reproduce, run `cargo bench -p rogue-unit-bench`, then
`python3 scripts/readme_results.py`.

### At a glance

| task (64 KiB / 32 Ki units) | rogue-unit | best competitor | vs. `std` |
|---|---:|---:|---:|
| UTF-8 validation, CJK text | **13.4** | 13.0 (simdutf8::basic) | 6.5× |
| UTF-8 validation, ASCII | **177** | 174 (simdutf8::compat) | 3.2× |
| `isWellFormed`, no surrogates | **78.9** | 39.6 (simdutf) | 10.5× |
| `isWellFormed`, emoji | **35.9** | 24.0 (simdutf) | 4.6× |
| `toWellFormed`, well-formed input | **36.7** | 22.2 (simdutf) | 36× |
| `toWellFormed`, a lone surrogate every 256 units | **27.6** | 19.2 (simdutf) | 27× |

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
| 32 B | **16.90** | 9.85 | 7.38 | 10.77 | 10.84 | 10.24 |
| 1 KiB | 134 | 80.20 | 84.53 | **137** | **138** | 49.72 |
| 64 KiB | **177** | 170 | 112 | 171 | 174 | 54.82 |
| 1 MiB | 102 | **105** | 105 | **105** | 102 | 52.39 |

#### `latin`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | 4.73 | 3.26 | **4.95** | 2.50 | 2.48 | 2.55 |
| 1 KiB | **13.23** | 12.43 | 12.53 | 12.71 | 12.54 | 3.33 |
| 64 KiB | **13.47** | 12.65 | 13.01 | 12.61 | 12.66 | 3.40 |
| 1 MiB | **13.25** | 12.54 | 12.99 | 12.96 | 12.63 | 3.64 |

#### `cyrillic`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | 4.78 | 2.02 | **4.95** | 2.72 | 2.54 | 2.74 |
| 1 KiB | **13.42** | 12.56 | 12.51 | 12.92 | 12.56 | 2.08 |
| 64 KiB | **13.40** | 12.43 | 12.75 | 12.98 | 12.47 | 2.74 |
| 1 MiB | **13.07** | 12.45 | 12.58 | 12.49 | 12.33 | 2.64 |

#### `cjk`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | 3.85 | 3.40 | **4.11** | 1.85 | 1.88 | 1.88 |
| 1 KiB | **13.38** | 12.45 | 12.75 | 12.43 | 12.43 | 1.96 |
| 64 KiB | **13.42** | 12.57 | 12.87 | 12.96 | 12.18 | 2.05 |
| 1 MiB | **13.34** | 12.37 | 12.99 | 12.97 | 12.61 | 2.07 |

#### `emoji`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | 4.74 | 2.38 | **4.88** | 2.34 | 2.45 | 2.41 |
| 1 KiB | **13.44** | 12.54 | 12.56 | 12.80 | 12.50 | 2.51 |
| 64 KiB | **13.57** | 12.33 | 12.76 | 12.67 | 12.63 | 2.53 |
| 1 MiB | **13.56** | 12.68 | 12.91 | 12.84 | 12.50 | 2.49 |

#### `mixed`

The 32-byte `mixed` input happens to be ASCII (an HTML tag), so it takes the
short-ASCII path.

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **16.95** | 9.90 | 7.50 | 10.28 | 10.42 | 10.04 |
| 1 KiB | **13.30** | 12.48 | 12.84 | 12.87 | 12.48 | 2.56 |
| 64 KiB | **13.14** | 12.65 | 12.96 | 13.01 | 12.66 | 2.63 |
| 1 MiB | **13.48** | 12.63 | 13.00 | 13.00 | 12.64 | 2.70 |

### UTF-8 lossy decoding: `utf8::to_well_formed`, like `TextDecoder` (64 KiB `mixed`)

Valid input is returned without copying. With errors, this crate re-validates from
each error, which loses to the streaming decoders when errors are dense (see
[Limitations](#limitations)).

| input | **rogue-unit** | encoding_rs | std |
|---|---:|---:|---:|
| error-every-4KiB | 8.64 | **9.76** | 2.64 |
| error-every-64B | 1.10 | 1.38 | **1.87** |
| valid | **13.69** | 12.62 | 2.55 |

### UTF-16 `isWellFormed`

#### `ascii`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **11.99** | 8.96 | 4.92 | 9.97 | 5.33 |
| 512 units | **56.43** | 16.57 | 4.94 | 34.03 | 6.75 |
| 32 Kiunits | **78.92** | 16.67 | 5.55 | 39.60 | 7.49 |
| 512 Kiunits | **78.99** | 17.08 | 5.60 | 39.22 | 7.24 |

#### `cjk`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **12.07** | 9.21 | 4.98 | 9.97 | 5.46 |
| 512 units | **56.59** | 15.99 | 4.86 | 32.46 | 6.73 |
| 32 Kiunits | **77.51** | 17.15 | 5.49 | 39.71 | 7.51 |
| 512 Kiunits | **79.20** | 17.07 | 5.55 | 39.93 | 7.22 |

#### `emoji`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **12.00** | 4.78 | 5.71 | 8.59 | 7.83 |
| 512 units | **31.79** | 6.65 | 6.79 | 20.04 | 7.09 |
| 32 Kiunits | **35.87** | 6.06 | 6.98 | 23.98 | 7.87 |
| 512 Kiunits | **35.90** | 6.77 | 7.06 | 22.49 | 7.51 |

#### `mixed`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **12.20** | 9.19 | 4.98 | 9.99 | 5.39 |
| 512 units | **34.31** | 14.75 | 5.64 | 22.63 | 6.38 |
| 32 Kiunits | **37.05** | 15.19 | 5.58 | 22.47 | 6.34 |
| 512 Kiunits | **37.05** | 15.04 | 5.67 | 22.56 | 6.29 |

### UTF-16 `toWellFormed` (32 Ki code units)

#### Returning a new string only if needed: the `String.prototype.toWellFormed` API

`rogue-unit` returns `Cow::Borrowed` for well-formed input. With simdutf, the
equivalent is to validate first, then allocate and convert only if the input is invalid.

| input | **rogue-unit (Cow)** | simdutf (C++) validate+convert | std (collect) |
|---|---:|---:|---:|
| lone-every-16 | 14.25 | **15.23** | 0.97 |
| lone-every-256 | **27.60** | 19.19 | 1.02 |
| lone-every-4096 | **30.29** | 19.39 | 1.04 |
| valid-ascii | **79.26** | 36.82 | 1.07 |
| valid-cjk | **79.34** | 31.15 | 1.07 |
| valid-emoji | **35.66** | 23.00 | 1.18 |
| valid-mixed | **36.67** | 22.25 | 1.03 |

#### Into a caller-provided buffer (every code unit is written)

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| lone-every-16 | 14.99 | 5.93 | 3.12 | **21.81** | 2.06 |
| lone-every-256 | 28.01 | 10.51 | 3.10 | **30.08** | 2.24 |
| lone-every-4096 | **32.43** | 11.71 | 3.36 | 29.88 | 2.33 |
| valid-ascii | **46.13** | 14.67 | 3.73 | 31.14 | 2.50 |
| valid-cjk | **44.57** | 14.65 | 3.45 | 30.54 | 2.51 |
| valid-emoji | **30.80** | 6.30 | 6.22 | 30.49 | 2.24 |
| valid-mixed | **33.10** | 13.34 | 3.36 | 30.77 | 2.33 |

#### In place

Only `encoding_rs` offers this. The copy each iteration needs is made outside the
timed region.

| input | **rogue-unit** | encoding_rs |
|---|---:|---:|
| lone-every-16 | **14.91** | 6.06 |
| lone-every-256 | **27.52** | 11.04 |
| lone-every-4096 | **32.18** | 13.22 |
| valid-ascii | **77.96** | 17.02 |
| valid-cjk | **76.90** | 16.72 |
| valid-emoji | **35.62** | 6.94 |
| valid-mixed | **36.50** | 14.56 |

### Backends compared

These are the same inputs on every backend this machine can run. They show what SIMD
buys over the scalar code, and what hand-written NEON buys over the nightly `core::simd`
API. To run them: `cargo +nightly bench -p rogue-unit-bench --features portable-simd
--bench backends`.

#### UTF-8 validation (64 KiB)

| input | neon | portable | scalar |
|---|---:|---:|---:|
| ascii | **177** | **176** | 55.49 |
| cjk | **13.66** | 13.44 | 2.07 |
| mixed | **13.62** | 13.17 | 2.65 |

#### UTF-16 `isWellFormed` (32 Ki units)

| input | neon | portable | scalar |
|---|---:|---:|---:|
| ascii | **76.67** | 72.77 | 13.18 |
| emoji | **35.83** | 34.00 | 3.46 |
| mixed | **36.20** | 35.87 | 10.77 |

#### UTF-16 `toWellFormed` into a buffer (32 Ki units)

| input | neon | portable | scalar |
|---|---:|---:|---:|
| lone-every-256 | 28.21 | **29.27** | 6.10 |
| valid-emoji | **31.72** | 31.13 | 4.36 |

<!-- RESULTS:END -->

## How it works

### UTF-8: the lookup algorithm, with run-length specialization

Validation uses the Keiser–Lemire "lookup" algorithm (the one in simdjson and simdutf):
each byte and the byte before it are classified by three 16-entry table lookups
(`tbl` on NEON, `vpshufb` on AVX2) whose AND is non-zero exactly for invalid pairs, plus
a saturating-subtract check that the 2nd–4th bytes of 3- and 4-byte sequences are
continuations. That part is standard; what this crate adds is in the driver loop
(`src/utf8/simd.rs`):

- **ASCII runs get their own loop.** Once a 64-byte block is ASCII, the loop checks
  128 bytes per horizontal reduction and touches no validation state; the state is reset
  once, on exit, to zeros (any ASCII byte classifies identically as the "previous byte",
  so zeros are an exact stand-in). This took pure-ASCII throughput from 112 to 176 GiB/s.
- **Non-ASCII runs skip the ASCII test.** In a non-ASCII run, 4 blocks are validated
  back to back without testing each for ASCII first (the full check is correct for
  ASCII too), and the error accumulator is tested once per run. This is what puts
  non-ASCII throughput *above* simdutf and simdutf8, which test every 64-byte block.
- **Exact errors at no cost to the fast path.** The loop only reports the first
  unchecked run that contains an error; since every sequence *ending* before that run is
  valid, a scalar decoder restarts at most 3 bytes earlier to find the exact
  `valid_up_to` / `error_len` (`core::str` semantics, which are also WHATWG's "maximal
  subparts"). `simdutf8::basic` is fast because it gives up error positions; this keeps
  them.
- **Short strings skip SIMD.** Inputs under 64 bytes are first checked for ASCII with
  overlapping 8-byte integer loads, which beats copying into a padded SIMD block.

### UTF-16: a stateless lone-surrogate mask

A code unit is a lone surrogate iff it is a high surrogate not followed by a low one, or
a low surrogate not preceded by a high one. That depends only on the unit and its two
neighbours, so a whole vector is classified from three *overlapping unaligned loads*,
with no carried state:

```text
lone = (is_high(cur) & !is_low(next)) | (is_low(cur) & !is_high(prev))
```

The same mask drives `toWellFormed`: `select(lone, 0xFFFD, cur)`. It is even correct in
place, because replacing a lone surrogate with U+FFFD never changes whether a neighbour
is lone (a lone high is never followed by a low, a lone low never preceded by a high).

Computing that mask everywhere is wasteful, so each block of 64 code units (NEON)
escalates through three levels only as far as it needs to:

1. **Clean**: are there any surrogates? `(x & 0xF800) == 0xD800`. Most text stops here.
2. **Paired**: are all surrogates paired? A string has no lone surrogates iff
   `is_high(s[j-1]) == is_low(s[j])` for every adjacent pair, which costs half as much as
   the full mask. Emoji-heavy text stops here.
3. **Broken**: compute the per-lane mask and replace.

The level a block *starts* at is adaptive. After a block needs the pair check, the next
4 blocks start there, skipping a test that would fail anyway. After *two* consecutive
blocks need replacements, blocks start at level 3. A single lone surrogate is usually an
isolated error, so it doesn't trigger that. Text is locally uniform, so this lets
surrogate-dense input run at full speed without slowing the common case.

On NEON, *finding* lone surrogates uses a `vld2q_u8` load, which de-interleaves 16 code
units into a vector of low bytes and a vector of high bytes. Every question above can be
answered from the high byte alone, so one 16-byte comparison classifies 16 code units
instead of 8. (simdutf uses the same trick.) *Replacing* them uses plain 16-bit lanes
instead. When every block has to be written back, the re-interleaving store (`vst2q_u8`)
costs more than the narrower comparisons save. That was measured, not guessed: with
`vld2`/`vst2`, `toWellFormed` into a buffer ran at 26 GiB/s on the emoji and mixed
inputs; with 16-bit lanes it runs at 31 and 33 GiB/s. Inputs shorter than a block finish with one
overlapping vector instead of a scalar loop.

`to_well_formed` returns `Cow::Borrowed` for well-formed input. Otherwise it `memcpy`s
the prefix before the first lone surrogate (found by the validator) and runs the kernel
only from there.

### Dispatch and backends

| Backend | Target | Selected |
|---|---|---|
| NEON | AArch64 (AWS Graviton, Ampere, Nvidia Grace, Apple Silicon, Linux/Windows on ARM) | at compile time (NEON is baseline) |
| AVX-512 | x86-64 with AVX-512F + AVX-512BW (`x86-64-v4`: Intel Xeon Skylake-X / Ice Lake / Sapphire Rapids / Granite Rapids, AMD EPYC Zen 4 / Zen 5) | at compile time with `-C target-cpu=…`, else at run time (`std` feature) |
| AVX2 | x86 / x86-64 (`x86-64-v3`: Intel Haswell+, AMD EPYC Zen 1–3) | at compile time with `-C target-cpu=…`, else at run time (`std` feature) |
| SSE4.1 | x86 / x86-64 (`x86-64-v2`: older Xeons, Intel Atoms, AVX-masked VMs) | at compile time with `-C target-cpu=…`, else at run time (`std` feature) |
| SIMD128 | WebAssembly (`wasm32`: Wasmtime/WASI, Cloudflare Workers, Fastly Compute, Deno, Node.js, browsers) | at compile time with `-C target-feature=+simd128` |
| `core::simd` | any target (`powerpc64`/`powerpc64le`, `s390x`, `loongarch64`, `riscv64`, etc.), nightly only | `portable-simd` feature, on targets without the above |
| scalar | everything else | fallback; UTF-16 uses endian-independent SWAR (4 units per `u64`) |

The algorithms are written once, generic over small traits (`Utf8Vector`, and
`Utf16Vector` with its `Utf16Mask`). Each backend implements them with its intrinsics in
about 100 lines. The UTF-16 trait has semantic operations (`highs`, `lows`,
`surrogates`, `replace`) rather than raw arithmetic. That lets NEON's validator use the
de-interleaved representation, while its replacer, AVX2 and `core::simd` use 16-bit
lanes. The
generic functions are `#[inline(always)]`, so they are compiled into each backend's
`#[target_feature]` entry point with that backend's instructions (the pattern oxc's
`oxc_simd` uses). On AArch64 the public functions call NEON code directly, with no
dispatch at all.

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
  on every backend, embedded at 141 offsets in ASCII, 2-byte, 3-byte and surrogate-pair
  text, so it lands on every vector and block boundary.
- **Exhaustive** (`tests/exhaustive.rs`): all 16.8 million 1-, 2- and 3-byte inputs at
  four positions (including across a block boundary and at end of input); every 4-byte
  combination of the 25 bytes where UTF-8's rules change, at 12 offsets; every UTF-16
  sequence of up to 3 interesting code units at 18 offsets in two kinds of text.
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
  is from an M4 Pro.
  - The x86-64 (AVX-512, AVX2, SSE4.1) and WebAssembly SIMD128 backends are *correct*: the
    full conformance, exhaustive and differential test suite runs on every one of them in
    CI (real x86-64 Linux hardware for SSE4.1/AVX2, native or Intel SDE `-skx` for AVX-512,
    and Node.js WASI for `wasm32` SIMD128).
  - They have not yet been benchmarked or micro-tuned on native Xeon/EPYC/Graviton server
    silicon; Rosetta timings say nothing about native x86 performance, so none are reported.
- **The `core::simd` backend needs nightly Rust.** `std::simd` is unstable, and its API
  has changed between nightlies.
  - The dispatcher uses it only on targets without a hand-written backend (e.g.
    PowerPC AltiVec/VSX, IBM Z z/Vector, LoongArch LSX, RISC-V RVV via LLVM).
  - It can't use NEON's de-interleaving trick (`core::simd` has no portable `vld2`).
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
- **Where competitors are faster** (all visible in the tables above):
  - *Lossy UTF-8 decoding with dense errors.* `to_well_formed` restarts validation after
    every error. With an error every 64 bytes, `std` is about 1.7× faster.
    `encoding_rs`'s streaming decoder is also ahead when errors are frequent. Valid input,
    the common case, is the fastest of the three.
  - *`toWellFormed` with a lone surrogate every ~16 code units*, an adversarial density:
    simdutf, which fixes errors with a scalar loop over a bitmask, is about 1.5× faster
    writing into a buffer.
  - *Very short non-ASCII UTF-8* (32 bytes): simdutf is slightly ahead (about 4.9 vs
    4.7 GiB/s), because the padded-block copy is a fixed cost at that size.
- **Very short inputs:** UTF-16 strings shorter than 10 code units use the scalar code.
  Short non-ASCII UTF-8 is copied into a zero-padded 64-byte block for the SIMD check,
  which is a fixed cost of a few nanoseconds.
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
| Linux on x86-64 with AVX-512 (`x86-64-v4`: Xeon Skylake-X+, EPYC Zen 4+) | AVX-512F + AVX-512BW, detected at run time or enabled at compile time | tests (native or Intel SDE `-skx`), clippy |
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
