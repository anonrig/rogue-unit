#!/usr/bin/env python3
"""Regenerate the README's benchmark section from criterion results.

Replaces everything between `<!-- RESULTS:BEGIN -->` and `<!-- RESULTS:END -->` (or a
bare `<!-- RESULTS -->` marker) in README.md with tables built by bench_report.py.

Usage: python3 scripts/readme_results.py [target/criterion]
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bench_report  # noqa: E402

OURS = "rogue-unit"


def table(results, columns, rows, group):
    """A bench_report table with this crate's column first and its header bold."""
    text = bench_report.table(group, results[group], columns[group], rows[group])
    lines = text.splitlines()
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    order = [0] + [i for i, c in enumerate(header) if c.startswith(OURS)]
    order += [i for i, c in enumerate(header) if i and not c.startswith(OURS)]
    out = []
    for k, line in enumerate(lines):
        cells = [c.strip() for c in line.strip("|").split("|")]
        if k == 1:
            out.append("|---|" + "---:|" * (len(cells) - 1))
            continue
        cells = [cells[i] for i in order]
        if k == 0:
            cells = [f"**{c}**" if c.startswith(OURS) else c for c in cells]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def value(results, group, row, column):
    return results[group][row][column]


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "target/criterion")
    results, columns, rows = bench_report.load(root)
    t = lambda group: table(results, columns, rows, group)  # noqa: E731
    v = lambda group, row, column: value(results, group, row, column)  # noqa: E731

    def best(group, row, exclude=(OURS,)):
        name = max((c for c in columns[group] if not c.startswith(exclude) and c != "std"),
                   key=lambda c: v(group, row, c))
        short = name.split(" ")[0]
        return f"{v(group, row, name):.1f} ({short})" if v(group, row, name) < 100 \
            else f"{v(group, row, name):.0f} ({short})"

    def ratio(group, row, other):
        return v(group, row, OURS) / v(group, row, other)

    def fmt_ours(group, row, col=OURS):
        val = v(group, row, col)
        top = max(v(group, row, c) for c in columns[group])
        s = f"{val:.1f}" if val < 100 else f"{val:.0f}"
        return f"**{s}**" if val >= top * 0.995 else s

    cjk = "utf8/validate/cjk"
    latin = "utf8/validate/latin"
    emoji16 = "utf16/is_well_formed/emoji"
    ascii16 = "utf16/is_well_formed/ascii"
    cow = "utf16/to_well_formed"
    unseen = "utf16/unseen"

    md = [
        "## Benchmarks",
        "",
        "Median throughput in **GiB/s** (higher is better), measured with",
        "[criterion](https://github.com/bheisler/criterion.rs) on an **Apple M5 Max** (macOS,",
        'Rust 1.100, `lto = "fat"`, `codegen-units = 1`). In each row, the fastest result',
        "(within 0.5%) is **bold**. To reproduce, run `cargo bench -p rogue-unit-bench`, then",
        "`python3 scripts/readme_results.py`.",
        "",
        "### At a glance",
        "",
        "| task (64 KiB / 32 Ki units) | rogue-unit | best competitor | vs. `std` |",
        "|---|---:|---:|---:|",
        f"| UTF-8 validation, Latin text | {fmt_ours(latin, '65536')} | "
        f"{best(latin, '65536')} | "
        f"{ratio(latin, '65536', 'std'):.1f}× |",
        f"| UTF-8 validation, CJK text | {fmt_ours(cjk, '65536')} | "
        f"{best(cjk, '65536')} | "
        f"{ratio(cjk, '65536', 'std'):.1f}× |",
        f"| UTF-8 validation, ASCII | {fmt_ours('utf8/validate/ascii', '65536')} | "
        f"{best('utf8/validate/ascii', '65536')} | {ratio('utf8/validate/ascii', '65536', 'std'):.1f}× |",
        f"| `isWellFormed`, no surrogates | {fmt_ours(ascii16, '32768')} | "
        f"{best(ascii16, '32768')} | {ratio(ascii16, '32768', 'std'):.1f}× |",
        f"| `isWellFormed`, emoji | {fmt_ours(emoji16, '32768')} | "
        f"{best(emoji16, '32768')} | {ratio(emoji16, '32768', 'std'):.1f}× |",
        f"| `toWellFormed`, well-formed input | {fmt_ours(cow, 'valid-mixed', 'rogue-unit (Cow)')} | "
        f"{best(cow, 'valid-mixed')} | "
        f"{v(cow, 'valid-mixed', 'rogue-unit (Cow)') / v(cow, 'valid-mixed', 'std (collect)'):.0f}× |",
        f"| `toWellFormed` into a buffer, a chat with emoji | {fmt_ours(unseen, 'toWellFormed, chat')} | "
        f"{best(unseen, 'toWellFormed, chat')} | {ratio(unseen, 'toWellFormed, chat', 'std'):.0f}× |",
        f"| `toWellFormed`, a lone surrogate every 256 units | {fmt_ours(cow, 'lone-every-256', 'rogue-unit (Cow)')} | "
        f"{best(cow, 'lone-every-256')} | "
        f"{v(cow, 'lone-every-256', 'rogue-unit (Cow)') / v(cow, 'lone-every-256', 'std (collect)'):.0f}× |",
        "",
        "### Competitors",
        "",
        "- [`std`](https://doc.rust-lang.org/std/str/fn.from_utf8.html): the Rust standard library",
        "  (`str::from_utf8`, `char::decode_utf16`, `String::from_utf8_lossy`).",
        "- [simdutf](https://github.com/simdutf/simdutf) 9.6.0: the C++ library used by Node.js,",
        "  Bun and WebKit. It is compiled with `-O3` and called through a thin `extern \"C\"` shim",
        "  (`bench/cpp/shim.cpp`), and selects its NEON kernels at run time, as in production.",
        "- [simdutf8](https://github.com/rusticstuff/simdutf8) 0.1.5: a Rust port of the same UTF-8",
        "  algorithm, used by oxc. `basic` reports no error position. `compat` reports the same",
        "  error as `std`, as `rogue_unit::utf8::validate` does.",
        "- [encoding_rs](https://github.com/hsivonen/encoding_rs) 0.8: Firefox's encoding library.",
        "  On AArch64, its UTF-8 validation calls simdutf8.",
        "- `naive`: the loop a JavaScript engine would write by hand.",
        "",
        "Inputs are generated deterministically from text samples (`bench/src/lib.rs`):",
        "",
        "- `ascii`: English prose.",
        "- `latin`: French and German, about 5% two-byte characters.",
        "- `cyrillic`: Russian, mostly two-byte characters.",
        "- `cjk`: Chinese and Japanese, three-byte characters.",
        "- `emoji`: four-byte characters, which are surrogate pairs in UTF-16.",
        "- `mixed`: HTML markup with text in five scripts.",
        "",
        "`lone-every-N` puts a lone surrogate every *N* code units into the `mixed` text. A test",
        "in `bench/` checks that every competitor gives the same answer on every input, so no",
        "competitor can look fast by being wrong.",
        "",
        "### UTF-8 validation",
        "",
    ]
    for kind in ["ascii", "latin", "cyrillic", "cjk", "emoji", "mixed"]:
        md += [f"#### `{kind}`", ""]
        if kind == "mixed":
            md += [
                "The 32-byte `mixed` input happens to be ASCII (an HTML tag), so it takes the",
                "short-ASCII path.",
                "",
            ]
        md += [t(f"utf8/validate/{kind}"), ""]
    md += [
        "### UTF-8 lossy decoding: `utf8::to_well_formed`, like `TextDecoder` (64 KiB `mixed`)",
        "",
        "Valid input is returned without copying. For invalid input, the time includes allocating",
        "the output.",
        "",
        t("utf8/to_well_formed"),
        "",
        "### UTF-16 `isWellFormed`",
        "",
    ]
    for kind in ["ascii", "cjk", "emoji", "mixed"]:
        md += [f"#### `{kind}`", "", t(f"utf16/is_well_formed/{kind}"), ""]
    md += [
        "### UTF-16 `toWellFormed` (32 Ki code units)",
        "",
        "#### Returning a new string only if needed: the `String.prototype.toWellFormed` API",
        "",
        "`rogue-unit` returns `Cow::Borrowed` for well-formed input. With simdutf, the",
        "equivalent is to validate first, then allocate and convert only if the input is invalid.",
        "",
        t("utf16/to_well_formed"),
        "",
        "#### Into a caller-provided buffer (every code unit is written)",
        "",
        t("utf16/to_well_formed_into"),
        "",
        "#### In place",
        "",
        "Only `encoding_rs` offers this. The copy each iteration needs is made outside the",
        "timed region.",
        "",
        t("utf16/to_well_formed_in_place"),
        "",
        "### UTF-16 text that the CPU has not seen before (32 Ki code units)",
        "",
        "The inputs above are so short that the CPU learns by heart which branches they take, and",
        "that hides what it costs to predict one wrong. Here, the text is different each time:",
        "",
        "- `chat`: messages of about 120 code units in four scripts. A third of them end with emoji.",
        "- `lone-random-N`: a chat with lone surrogates at random places, *N* code units apart on",
        "  average.",
        "",
        "`toWellFormed` writes to a caller-provided buffer.",
        "",
        t(unseen),
        "",
        "### Backends compared",
        "",
        "These are the same inputs on every backend this machine can run. They show what SIMD",
        "buys over the scalar code, and what hand-written NEON buys over the nightly `core::simd`",
        "API. To run them: `cargo +nightly bench -p rogue-unit-bench --features portable-simd",
        "--bench backends`.",
        "",
        "#### UTF-8 validation (64 KiB)",
        "",
        t("backends/utf8_validate"),
        "",
        "#### UTF-16 `isWellFormed` (32 Ki units)",
        "",
        t("backends/utf16_is_well_formed"),
        "",
        "#### UTF-16 `toWellFormed` into a buffer (32 Ki units)",
        "",
        t("backends/utf16_to_well_formed_into"),
        "",
    ]
    text = "\n".join(md)

    readme = Path("README.md")
    s = readme.read_text()
    begin, end = "<!-- RESULTS:BEGIN -->", "<!-- RESULTS:END -->"
    block = f"{begin}\n{text}\n{end}\n"
    if begin in s:
        s = re.sub(re.escape(begin) + ".*?" + re.escape(end) + "\n", lambda _: block, s, flags=re.S)
    else:
        s = s.replace("<!-- RESULTS -->\n", block)
    readme.write_text(s)


if __name__ == "__main__":
    main()
