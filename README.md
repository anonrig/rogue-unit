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
| UTF-8 validation, Latin text | **41.5** | 13.7 (simdutf) | 11.1× |
| UTF-8 validation, CJK text | **27.5** | 13.5 (simdutf8::compat) | 11.2× |
| UTF-8 validation, ASCII | **189** | 189 (simdutf8::compat) | 3.1× |
| `isWellFormed`, no surrogates | **164** | 63.2 (simdutf) | 20.6× |
| `isWellFormed`, emoji | **82.8** | 45.1 (simdutf) | 10.2× |
| `toWellFormed`, well-formed input | **82.1** | 45.2 (simdutf) | 66× |
| `toWellFormed` into a buffer, a chat with emoji | **59.1** | 51.2 (simdutf) | 23× |
| `toWellFormed`, a lone surrogate every 256 units | **60.9** | 28.1 (simdutf) | 51× |

### Competitors

- [`std`](https://doc.rust-lang.org/std/str/fn.from_utf8.html): the Rust standard library
  (`str::from_utf8`, `char::decode_utf16`, `String::from_utf8_lossy`).
- [simdutf](https://github.com/simdutf/simdutf) 9.6.0: the C++ library used by Node.js,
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
| 32 B | **31.90** | 11.57 | 6.83 | 12.70 | 11.70 | 12.07 |
| 1 KiB | **182** | 138 | 146 | 151 | 146 | 54.56 |
| 64 KiB | **189** | 180 | **188** | 182 | **189** | 61.22 |
| 1 MiB | 125 | **126** | **126** | 123 | 118 | 56.33 |

#### `latin`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **11.64** | 3.49 | 5.02 | 2.66 | 2.66 | 2.71 |
| 1 KiB | **30.93** | 13.35 | 13.52 | 13.79 | 13.40 | 3.61 |
| 64 KiB | **41.46** | 13.22 | 13.74 | 13.66 | 13.50 | 3.72 |
| 1 MiB | **40.30** | 13.46 | 13.80 | 13.85 | 13.47 | 3.62 |

#### `cyrillic`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **11.55** | 2.48 | 4.59 | 2.79 | 2.92 | 2.84 |
| 1 KiB | **30.90** | 13.38 | 13.59 | 13.76 | 13.37 | 2.93 |
| 64 KiB | **41.65** | 13.43 | 13.75 | 13.84 | 13.47 | 2.96 |
| 1 MiB | **40.02** | 13.04 | 13.81 | 13.71 | 13.37 | 2.74 |

#### `cjk`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **10.88** | 3.87 | 4.05 | 2.38 | 2.17 | 2.32 |
| 1 KiB | **22.74** | 13.35 | 13.46 | 13.78 | 13.29 | 2.48 |
| 64 KiB | **27.52** | 13.46 | 13.47 | 13.26 | 13.48 | 2.46 |
| 1 MiB | **27.36** | 13.51 | 13.81 | 13.78 | 13.48 | 2.21 |

#### `emoji`

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **11.67** | 2.79 | 5.09 | 3.46 | 3.13 | 3.17 |
| 1 KiB | **16.97** | 12.18 | 13.17 | 13.70 | 13.35 | 3.27 |
| 64 KiB | **19.45** | 13.38 | 13.79 | 13.71 | 13.39 | 3.23 |
| 1 MiB | **19.47** | 13.45 | 13.77 | 13.86 | 13.47 | 3.30 |

#### `mixed`

The 32-byte `mixed` input happens to be ASCII (an HTML tag), so it takes the
short-ASCII path.

| input | **rogue-unit** | encoding_rs | simdutf (C++) | simdutf8::basic | simdutf8::compat | std |
|---|---:|---:|---:|---:|---:|---:|
| 32 B | **31.94** | 11.63 | 7.56 | 12.47 | 12.79 | 12.75 |
| 1 KiB | **16.16** | 13.28 | 13.50 | 13.60 | 13.31 | 2.87 |
| 64 KiB | **19.12** | 13.38 | 13.81 | 13.79 | 13.42 | 2.76 |
| 1 MiB | **18.77** | 13.40 | 13.79 | 13.76 | 13.43 | 2.90 |

### UTF-8 lossy decoding: `utf8::to_well_formed`, like `TextDecoder` (64 KiB `mixed`)

Valid input is returned without copying. For invalid input, the time includes allocating
the output.

| input | **rogue-unit** | encoding_rs | std |
|---|---:|---:|---:|
| error-every-4KiB | **15.28** | 10.36 | 2.74 |
| error-every-64B | **4.67** | 1.50 | 2.01 |
| valid | **19.25** | 13.46 | 2.83 |

### UTF-16 `isWellFormed`

#### `ascii`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **32.95** | 10.07 | 5.63 | 10.87 | 6.16 |
| 512 units | **162** | 17.99 | 5.52 | 53.19 | 7.83 |
| 32 Kiunits | **164** | 18.44 | 6.23 | 63.16 | 8.00 |
| 512 Kiunits | **123** | 18.44 | 6.20 | 60.29 | 8.36 |

#### `cjk`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **32.24** | 9.86 | 5.43 | 10.54 | 6.10 |
| 512 units | **160** | 17.79 | 5.37 | 52.08 | 7.59 |
| 32 Kiunits | **164** | 18.28 | 6.12 | 61.41 | 8.25 |
| 512 Kiunits | **124** | 18.27 | 6.08 | 60.70 | 8.21 |

#### `emoji`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **25.62** | 5.14 | 6.33 | 10.10 | 7.62 |
| 512 units | **59.90** | 7.16 | 7.33 | 40.17 | 8.01 |
| 32 Kiunits | **82.85** | 7.42 | 7.27 | 45.11 | 8.10 |
| 512 Kiunits | **80.99** | 7.50 | 7.59 | 45.51 | 8.87 |

#### `mixed`

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| 16 units | **32.17** | 9.83 | 5.28 | 10.65 | 5.98 |
| 512 units | **55.88** | 15.33 | 6.13 | 40.34 | 6.94 |
| 32 Kiunits | **83.14** | 15.74 | 6.16 | 45.64 | 7.00 |
| 512 Kiunits | **83.21** | 15.67 | 6.07 | 45.35 | 6.76 |

### UTF-16 `toWellFormed` (32 Ki code units)

#### Returning a new string only if needed: the `String.prototype.toWellFormed` API

`rogue-unit` returns `Cow::Borrowed` for well-formed input. With simdutf, the
equivalent is to validate first, then allocate and convert only if the input is invalid.

| input | **rogue-unit (Cow)** | simdutf (C++) validate+convert | std (collect) |
|---|---:|---:|---:|
| lone-every-16 | **37.42** | 20.82 | 1.10 |
| lone-every-256 | **60.87** | 28.11 | 1.19 |
| lone-every-4096 | **55.58** | 28.92 | 1.18 |
| valid-ascii | **158** | 59.79 | 1.24 |
| valid-cjk | **163** | 57.77 | 1.25 |
| valid-emoji | **83.18** | 45.30 | 1.34 |
| valid-mixed | **82.06** | 45.19 | 1.24 |

#### Into a caller-provided buffer (every code unit is written)

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| lone-every-16 | **39.66** | 6.59 | 3.14 | 36.20 | 2.24 |
| lone-every-256 | **67.27** | 11.08 | 3.24 | 60.56 | 2.42 |
| lone-every-4096 | **65.32** | 12.48 | 3.51 | 60.03 | 2.47 |
| valid-ascii | **110** | 15.60 | 4.04 | 102 | 2.83 |
| valid-cjk | **111** | 15.64 | 3.83 | 102 | 2.98 |
| valid-emoji | **79.88** | 6.96 | 6.45 | 65.03 | 2.77 |
| valid-mixed | **78.62** | 13.43 | 3.59 | 65.70 | 2.51 |

#### In place

Only `encoding_rs` offers this. The copy each iteration needs is made outside the
timed region.

| input | **rogue-unit** | encoding_rs |
|---|---:|---:|
| lone-every-16 | **40.15** | 7.25 |
| lone-every-256 | **68.03** | 12.13 |
| lone-every-4096 | **66.56** | 14.44 |
| valid-ascii | **115** | 18.20 |
| valid-cjk | **115** | 18.17 |
| valid-emoji | **82.34** | 7.37 |
| valid-mixed | **81.57** | 15.35 |

### UTF-16 text that the CPU has not seen before (32 Ki code units)

The inputs above are so short that the CPU learns by heart which branches they take, and
that hides what it costs to predict one wrong. Here, the text is different each time:

- `chat`: messages of about 120 code units in four scripts. A third of them end with emoji.
- `lone-random-N`: a chat with lone surrogates at random places, *N* code units apart on
  average.

`toWellFormed` writes to a caller-provided buffer.

| input | **rogue-unit** | encoding_rs | naive | simdutf (C++) | std |
|---|---:|---:|---:|---:|---:|
| isWellFormed, chat | **77.59** | 11.54 | 5.16 | 46.10 | 6.75 |
| toWellFormed, chat | **59.14** | 9.79 | 3.52 | 51.17 | 2.61 |
| toWellFormed, lone-random-16 | **38.84** | 1.92 | 1.83 | 10.60 | 1.58 |
| toWellFormed, lone-random-256 | **29.18** | 7.43 | 3.18 | 24.94 | 2.43 |
| toWellFormed, lone-random-4096 | **51.93** | 9.33 | 3.51 | 47.32 | 2.59 |

### Backends compared

These are the same inputs on every backend this machine can run. They show what SIMD
buys over the scalar code, and what hand-written NEON buys over the nightly `core::simd`
API. To run them: `cargo +nightly bench -p rogue-unit-bench --features portable-simd
--bench backends`.

#### UTF-8 validation (64 KiB)

| input | neon | portable | scalar |
|---|---:|---:|---:|
| ascii | **190** | **190** | 103 |
| cjk | **27.79** | 27.62 | 3.66 |
| mixed | **19.25** | 11.97 | 4.53 |

#### UTF-16 `isWellFormed` (32 Ki units)

| input | neon | portable | scalar |
|---|---:|---:|---:|
| ascii | **163** | 157 | 36.76 |
| emoji | **82.79** | 71.42 | 12.95 |
| mixed | **82.92** | 72.03 | 28.54 |

#### UTF-16 `toWellFormed` into a buffer (32 Ki units)

| input | neon | portable | scalar |
|---|---:|---:|---:|
| lone-every-256 | **69.08** | 54.57 | 16.81 |
| valid-emoji | **76.18** | 70.33 | 12.27 |

<!-- RESULTS:END -->

## How it works

### UTF-8: the cheapest check that the text allows

Whether a byte is valid depends on that byte and the one to three bytes before it. Those
earlier bytes are read with overlapping unaligned loads, not shuffled out of registers: a
shuffle competes with the checks for the vector ALUs (on most Intel cores, for a single
port), while load ports would otherwise sit idle. It also means that no block needs anything
from the one before it, so every block can get a different check. The largest byte in a block
of 4 vectors picks one of four (`src/utf8/simd.rs`):

1. **ASCII** (`< 0x80`): skipped 16 vectors at a time.
2. **1- and 2-byte** (`< 0xE0`: Latin, Cyrillic, Greek, Arabic, Hebrew): 6 instructions per
   vector.
3. **1- and 3-byte** (`< 0xF0`, e.g. Chinese and Japanese): 9 instructions per vector. The
   leads `0xE0` and `0xED`, whose second byte is restricted, are left to the general check.
4. **General**: the Keiser–Lemire lookup algorithm, or the same rules without lookups on SSE2
   and `core::simd`. 13 to 16 instructions per vector with lookups.

The second and the third check only ever reject too much: the general one has the last word.
Checks run over more and more blocks (up to 16) before they look for errors, but start again
with a single block after a stretch of ASCII, because one emoji in English text needs no more.

- **Long text of one kind, on NEON.** Once the second or third check has held for 15 blocks and at
  least 2 KiB are left, 16 bytes from each of 8 places in the text are checked at once. The top
  two bits of those 128 bytes fit in two vectors, so where continuation bytes belong is asked once
  for all of them. This check, too, only ever rejects too much: it then hands back to the narrow
  check at a block that is known to be good.
- **Exact errors at no cost to the fast path.** On error, the general check is done again, one
  vector at a time, to find the byte. Scalar code only decodes the sequence that it is in.
- **Short strings.** ASCII under 64 bytes takes a few overlapping integer loads, which are all
  that is inlined into callers. The tail of other inputs is loaded without reading past its end
  and without a call to `memcpy`.
- **Lossy decoding (`utf8::to_well_formed`).** Valid input is borrowed. Otherwise, valid
  stretches are validated and copied in one pass. Around errors, input is decoded 64 bytes at
  a time with bit masks, which finds all errors in those bytes at once, so it hardly matters
  how many there are.

### UTF-16: pairs that match

A code unit is a lone surrogate iff it is a high surrogate (`0xD800..=0xDBFF`) not
followed by a low surrogate (`0xDC00..=0xDFFF`), or a low surrogate not preceded by a
high one. So text is well-formed iff every two neighbours match: `is_high(s[j - 1]) ==
is_low(s[j])`. Like in UTF-8, what the text is like picks the check (`src/utf16/simd.rs`):

1. **Clean**: are there any surrogates at all? Most text stops here.
2. **Paired**: does everything match? Up to 16 blocks of 4 vectors at a time. Emoji-heavy and
   mixed HTML text stops here.
3. **Broken**: near a lone surrogate, blocks are looked at one by one, and patched with a bit
   mask. If one has several of them, the next blocks are written without looking where they are:
   every vector is computed as if it had some, without any branch.

Which check comes next is a guess from what the text was like so far, and the CPU has to guess
the same to keep going. In text that it has not seen before, it often cannot. On an Apple M5, a
wrong guess then takes as long as checking about 500 code units for pairs. So once there are
emoji, it takes a while until the next look for text without any, and four times longer whenever
that look was not worth it.

On AArch64 and in WebAssembly, all of this is one loop, in which the same instructions load the
text for each kind of check. Apple's CPUs learn what to load ahead by the address of the
instruction that loads, and start over when another loop does, which costs up to 30% on long
text with a few emoji. Other CPUs would have more to do for each block in such a loop, so they
get one for each kind of text.

Surrogates can be told by their high bytes. NEON, LSX, LASX, WebAssembly, `core::simd` and
AVX-512 VBMI pack those of two vectors into one (`uzp2`, `vpermt2b`, ...), so that one
instruction compares twice as many code units. Inputs shorter than 4 vectors are covered with
vectors that overlap, and those shorter than 8 code units with integer loads that do.

The kernels are generic over the byte order of the code units in memory, and need no alignment.
So UTF-16LE and UTF-16BE byte slices (`is_well_formed_{le,be}_bytes`,
`first_lone_surrogate_{le,be}_bytes`, `to_well_formed_{le,be}_bytes{,_in_place,_into}`) take as
long as a `&[u16]`, without swapping anything.

### Allocations

Validation, in-place and into-a-buffer functions never allocate, and neither does anything else
if the input is valid. For invalid input:

- `utf16::to_well_formed` and its variants for bytes make one allocation of exactly the right
  size.
- `utf8::to_well_formed` makes one allocation. It decodes the first 256 bytes after the first
  error on the stack before that. If that is all of the input, the size is exact; if not, how
  much those bytes grew tells how much room the rest needs. If that turns out to be too little,
  the rest is counted, and the buffer grows once, to the exact size.
- `utf8::to_well_formed_into` only grows the `String` if the output does not fit.

### Dispatch and backends

| Backend | Target | Selected |
|---|---|---|
| NEON | AArch64, little-endian (AWS Graviton, Ampere, Nvidia Grace, Apple Silicon, Linux/Windows on ARM) | at compile time (NEON is baseline) |
| AVX-512 | x86-64 with AVX-512F + AVX-512BW (plus automatic AVX-512 VBMI `vpermb` UTF-8 and 64-lane `vpermt2b` UTF-16 on Ice Lake / Sapphire Rapids / Granite Rapids and AMD EPYC Zen 4 / Zen 5) | at compile time with `-C target-cpu=…`, else at run time (`std` feature) |
| AVX2 | x86 / x86-64 (`x86-64-v3`: Intel Haswell+, AMD EPYC Zen 1–3) | at compile time with `-C target-cpu=…`, else at run time (`std` feature) |
| SSE4.1 | x86 / x86-64 (`x86-64-v2`: older Xeons, Intel Atoms, AVX-masked VMs) | at compile time with `-C target-cpu=…`, else at run time (`std` feature) |
| SSSE3 | x86 / x86-64 (post-2006 CPUs with `pshufb`/`palignr` lacking SSE4.1) | at compile time with `-C target-feature=+ssse3`, else at run time (`std` feature) |
| SSE2 | x86 / x86-64 baseline (every x86-64 CPU, even in `no_std` without `-C target-cpu=…`) | fallback when AVX-512/AVX2/SSE4.1/SSSE3 aren't available; the general UTF-8 check uses comparisons instead of lookups |
| RVV 1.0 | RISC-V 64-bit (`riscv64`: SiFive, SpacemiT K1, T-Head C910/C920, RVA23) | vector-length-agnostic (128/256/512-bit) via stable inline `asm!`; compile-time `+v` or Linux `AT_HWCAP` run-time detection |
| LASX / LSX | LoongArch64 (`loongarch64`: Loongson 3A5000/3A6000/3C5000) | opt-in `loongarch-simd` feature (Rust 1.101+); 256-bit LASX (`xvpickod.b`, 32-lane UTF-16) and 128-bit LSX (`vpickod.b`, 16-lane UTF-16 + zero-swap UTF-16LE/BE bytes), compile-time or Linux `AT_HWCAP` |
| SIMD128 | WebAssembly (`wasm32`, plus nightly `wasm64` via `wasm64-simd`: Wasmtime/WASI, Cloudflare Workers, Fastly Compute, Deno, Node.js, browsers) | at compile time with `-C target-feature=+simd128` (16-lane high-byte UTF-16 packing via `i8x16.shuffle`, plus optional `+relaxed-simd` for `i8x16_relaxed_swizzle` / `i16x8_relaxed_laneselect`) |
| `core::simd` | any target (`powerpc64`/`powerpc64le`, `s390x`, etc.), nightly only | `portable-simd` feature, on targets without the above |
| scalar | everything else | fallback; UTF-8 uses a [shift-based automaton](https://gist.github.com/pervognsen/218ea17743e1442e59bb60d29b1aa725), UTF-16 checks 4 units per `u64` |

The algorithms are written once, generic over small traits (`Utf8Vector`, and
`Utf16Vector` with its `Utf16Mask`). Each backend implements them with its intrinsics.
The UTF-16 trait has semantic operations (`any_surrogate`, `classify`, `all_paired`,
`replace`) rather than raw arithmetic, so that each backend can answer them its own way: with
packed high bytes, 16-bit lanes, or native opmasks on AVX-512. RVV has no vector types on
stable Rust, so its loops are written in assembly, with the same structure.

The generic functions are `#[inline(always)]`, so they are compiled into each backend's
`#[target_feature]` entry point with that backend's instructions (the pattern oxc's `oxc_simd`
uses). On AArch64 and WebAssembly SIMD128 the public functions call SIMD code directly, with
no dispatch at all.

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
- **Differential**: 52,000 random inputs checked against `core::str::from_utf8` (exact
  error position), `String::from_utf8_lossy`, and a line-by-line transcription of the
  ECMA-262 `toWellFormed` algorithm; on every backend, through all three output modes
  (`Cow`, into a buffer, in place).
- **Allocations** (`tests/allocations.rs`): a counting allocator checks that lossy decoding makes
  as few allocations as [described above](#allocations), on every backend.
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

- **SIMD backends:** NEON on little-endian AArch64, AVX-512 (`avx512f` +
  `avx512bw`, plus VBMI), AVX2, SSE4.1, SSSE3 and baseline SSE2 on x86/x86-64, RVV 1.0 on
  `riscv64` (stable MSRV 1.89+), LSX on `loongarch64` (`loongarch-simd`, Rust 1.101+), and
  SIMD128 (with optional `relaxed-simd`) on `wasm32` (and nightly `wasm64`).
  - **x86-64 baseline SSE2** (pre-2006 CPUs without SSSE3, or `no_std` builds without
    `-C target-cpu=…` / `-C target-feature=+ssse3`) has no byte lookups, so that the general
    UTF-8 check takes about 1.5 times as many instructions as with SSSE3. Only pre-SSE2 32-bit
    x86 falls back to scalar.
  - **AArch64:** SVE/SVE2 isn't used (Rust `core::arch` SVE intrinsics are still unstable).
  - **PowerPC (`powerpc64`/`powerpc64le`), IBM Z (`s390x`), and 32-bit ARM (`armv7`):**
    their `core::arch` SIMD intrinsics are still unstable in Rust. On stable they use the
    scalar fallback; on nightly, enabling `--features portable-simd` vectorizes them through
    LLVM (`core::simd`).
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
  - See [the backend comparison](#backends-compared) for how it compares to NEON.
- **Big-endian targets use the scalar code on stable** (or `portable-simd` on nightly). That
  includes big-endian AArch64 (`aarch64_be`), where the NEON intrinsics of `core::arch` do not
  agree with each other on the order of lanes. CI runs the full test suite on big-endian PowerPC
  under QEMU (plus Miri Tree Borrows).
- **No transcoding.** UTF-8 ↔ UTF-16 conversion is out of scope. Allocating APIs
  (`utf8::to_well_formed`, `utf8::to_well_formed_into`, `utf8::validate_owned`,
  `utf16::to_well_formed{,_le_bytes,_be_bytes}`) are gated behind the `alloc` feature and
  only allocate for invalid input (or append directly into a reused buffer). Streaming
  validators (`utf8::StreamValidator`, `utf16::StreamValidator`,
  `utf16::BytesStreamValidator`) and `utf8::chunks` work with zero allocation in `no_std`.
- **Very short inputs:** UTF-16 strings shorter than 8 code units use scalar code.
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
| Linux on AArch64 (AWS Graviton, Ampere, Nvidia Grace, etc.) | NEON | tests, clippy, benchmark build |
| Linux on x86-64 with AVX-512 (`x86-64-v4` + VBMI: Xeon Skylake-X / Ice Lake+, EPYC Zen 4+) | AVX-512F + AVX-512BW (+ VBMI), detected at run time or enabled at compile time | tests (native or Intel SDE `-icx`), clippy |
| Linux on x86-64 with AVX2 (`x86-64-v3`: Haswell+, Zen 1–3) | AVX2, detected at run time or enabled at compile time | tests, clippy, nightly, benchmark build, fuzzing |
| Linux on x86-64 with SSE4.1 (`x86-64-v2`) | SSE4.1, detected at run time or enabled at compile time | tests, clippy, fuzzing |
| Linux on x86-64 with SSSE3 | SSSE3 | tests, clippy |
| Linux on x86-64 baseline / `no_std` (no `-C target-cpu`) | SSE2 | tests (zero-alloc + `alloc`), clippy |
| Windows on x86-64 (MSVC) | AVX-512 / AVX2 / SSE4.1 / SSSE3 / SSE2 | tests (`std`, zero-alloc, `alloc`), clippy |
| Linux on x86 32-bit (`i686`) | AVX2 / SSE4.1 / SSSE3 / SSE2, detected at run time or enabled at compile time | clippy |
| Linux on RISC-V 64-bit (`riscv64`) | RVV 1.0 (vector-length agnostic, Linux `AT_HWCAP` or `+v`), or scalar fallback | tests under QEMU (`vlen=128`, `vlen=256`, and `v=false`), clippy |
| Linux on LoongArch64 (`loongarch64`) | LSX 128-bit (`loongarch-simd`, Rust 1.101+, `AT_HWCAP` or `+lsx`), or scalar | tests under QEMU (nightly), clippy |
| WebAssembly (`wasm32` / WASI P1 & P2 Component, nightly `wasm64`) | SIMD128 16-lane UTF-16 (`+simd128`, optional `+relaxed-simd`, nightly `wasm64-simd`) or scalar | WASI P1 tests + WASI P2 WIT Component (`wit/world.wit`, zero WASI imports) via `jco` under Node.js, `wasm64` nightly check, clippy |
| PowerPC (`powerpc64`/`powerpc64le`), IBM Z (`s390x`), 32-bit ARM (`armv7`), big-endian AArch64 (`aarch64_be`) | scalar on stable, `core::simd` on nightly (`portable-simd`) | big-endian PowerPC tests under QEMU |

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
