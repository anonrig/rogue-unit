//! Inputs and competitor implementations for the `rogue-unit` benchmarks.
//!
//! Every competitor is wrapped in a function with the same signature, so the benchmarks
//! (and the sanity test at the bottom) treat them uniformly.

#![allow(
    clippy::type_complexity,
    clippy::missing_panics_doc,
    reason = "benchmark-only code: tables of plain `fn` pointers, and asserts are the point"
)]

/// Deterministic input text.
pub mod corpus {
    /// A UTF-8 input class.
    #[derive(Clone, Copy, Debug)]
    pub struct Kind {
        /// Name in benchmark reports.
        pub name: &'static str,
        /// Text repeated (with variations) to build the input.
        pub sample: &'static str,
    }

    /// English prose: pure ASCII.
    pub const ASCII: Kind = Kind {
        name: "ascii",
        sample: "The quick brown fox jumps over the lazy dog. Pack my box with five dozen \
                 liquor jugs! How vexingly quick daft zebras jump; 0123456789 (){}[]<>.\n",
    };
    /// French and German: ASCII with ~5% two-byte characters.
    pub const LATIN: Kind = Kind {
        name: "latin",
        sample: "Voix ambiguë d'un cœur qui, au zéphyr, préfère les jattes de kiwis. \
                 Zwölf Boxkämpfer jagen Viktor quer über den großen Sylter Deich.\n",
    };
    /// Russian: mostly two-byte characters.
    pub const CYRILLIC: Kind = Kind {
        name: "cyrillic",
        sample: "Съешь же ещё этих мягких французских булок, да выпей чаю. \
                 Широкая электрификация южных губерний даст мощный толчок подъёму.\n",
    };
    /// Chinese and Japanese: mostly three-byte characters.
    pub const CJK: Kind = Kind {
        name: "cjk",
        sample: "敏捷的棕色狐狸跳过了懒狗。天地玄黄，宇宙洪荒。日月盈昃，辰宿列张。\
                 いろはにほへと ちりぬるを わかよたれそ つねならむ。\n",
    };
    /// Emoji: four-byte characters (surrogate pairs in UTF-16).
    pub const EMOJI: Kind = Kind {
        name: "emoji",
        sample: "😀😃😄😁😆😅🤣😂🙂🙃🫠😉😊😇🥰😍🤩😘🦊🐶🐱🐭🐹🐰🌍🌎🌏🚀🛸🎉🎊✨\n",
    };
    /// A web page: mostly ASCII markup with text in several scripts.
    pub const MIXED: Kind = Kind {
        name: "mixed",
        sample: "<li class=\"item\"><a href=\"/wiki/Zürich\">Zürich</a> — 苏黎世 — Цюрих \
                 — ज़्यूरिख़ — 🇨🇭 <span lang=\"ja\">チューリッヒ</span></li>\n",
    };

    /// Every input class, in report order.
    pub const ALL: [Kind; 6] = [ASCII, LATIN, CYRILLIC, CJK, EMOJI, MIXED];

    /// Valid UTF-8 of at most `len` bytes, built from whole characters of `kind`.
    #[must_use]
    pub fn utf8(kind: Kind, len: usize) -> String {
        let mut out = String::with_capacity(len + 4);
        'fill: loop {
            for c in kind.sample.chars() {
                if out.len() + c.len_utf8() > len {
                    break 'fill;
                }
                out.push(c);
            }
        }
        out
    }

    /// Valid UTF-16 of at most `len` code units, built from whole characters of `kind`.
    #[must_use]
    pub fn utf16(kind: Kind, len: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(len + 2);
        'fill: loop {
            for c in kind.sample.chars() {
                if out.len() + c.len_utf16() > len {
                    break 'fill;
                }
                let mut buf = [0; 2];
                out.extend_from_slice(c.encode_utf16(&mut buf));
            }
        }
        out
    }

    /// `s` with a lone surrogate written every `every` code units, alternating high and low.
    #[must_use]
    pub fn with_lone_surrogates(mut s: Vec<u16>, every: usize) -> Vec<u16> {
        let mut high = true;
        let mut at = every / 2;
        while at < s.len() {
            // Never land inside an existing pair: move to the next non-surrogate.
            while at < s.len() && (s[at] & 0xF800) == 0xD800 {
                at += 1;
            }
            // A lone high surrogate must not be followed by a low one, and vice versa.
            let next_is_low = s.get(at + 1).is_some_and(|&u| (u & 0xFC00) == 0xDC00);
            let prev_is_high = at > 0 && (s[at - 1] & 0xFC00) == 0xD800;
            if at < s.len() && !next_is_low && !prev_is_high {
                s[at] = if high { 0xD800 } else { 0xDC00 };
                high = !high;
            }
            at += every;
        }
        s
    }

    /// A chat that never ends, for text that a CPU has not seen before: messages of about 120 code
    /// units in several scripts. A third of them end with some emoji.
    #[derive(Debug)]
    pub struct Chat {
        /// What the messages are parts of.
        texts: [Vec<u16>; 4],
        /// The state of the random number generator (xorshift64).
        random: u64,
    }

    impl Chat {
        /// The same seed gives the same chat. It must not be 0.
        #[must_use]
        pub fn new(seed: u64) -> Self {
            assert_ne!(seed, 0);
            let texts = [ASCII, LATIN, CYRILLIC, CJK].map(|kind| utf16(kind, 4096));
            Self { texts, random: seed }
        }

        /// A random number below `n`.
        fn below(&mut self, n: usize) -> usize {
            self.random ^= self.random << 13;
            self.random ^= self.random >> 7;
            self.random ^= self.random << 17;
            (self.random >> 33) as usize % n
        }

        /// A random distance that is `mean` on average.
        fn distance(&mut self, mean: usize) -> usize {
            1 + self.below(2 * mean - 1)
        }

        /// Fill `out` with the next messages. With `lone`, there are lone surrogates at random
        /// places, that many code units apart on average.
        pub fn fill(&mut self, out: &mut [u16], lone: Option<usize>) {
            let mut message = Vec::new();
            let mut at = 0;
            while at < out.len() {
                let (text, len) = (self.below(self.texts.len()), self.distance(120));
                let from = self.below(self.texts[text].len() - len);
                message.clear();
                message.extend_from_slice(&self.texts[text][from..from + len]);
                if self.below(3) == 0 {
                    for _ in 0..=self.below(3) {
                        message.extend_from_slice(&[0xD83D, 0xDE00]);
                    }
                }
                message.push(0x000A);
                let len = message.len().min(out.len() - at);
                out[at..at + len].copy_from_slice(&message[..len]);
                at += len;
            }
            // The last message may have been cut off within a pair.
            if let Some(last) = out.last_mut().filter(|last| (**last & 0xFC00) == 0xD800) {
                *last = 0x000A;
            }

            if let Some(every) = lone {
                let mut at = self.distance(every) - 1;
                while at < out.len() {
                    out[at] = if self.below(2) == 0 { 0xD800 } else { 0xDC00 };
                    at += self.distance(every);
                }
            }
        }
    }

    /// `bytes` with an invalid byte (`0xFF`) written every `every` bytes.
    #[must_use]
    pub fn with_utf8_errors(mut bytes: Vec<u8>, every: usize) -> Vec<u8> {
        let mut at = every / 2;
        while at < bytes.len() {
            bytes[at] = 0xFF;
            at += every;
        }
        bytes
    }
}

/// UTF-8 validators: `true` if the input is valid.
pub mod utf8 {
    /// This crate.
    #[must_use]
    pub fn rogue_unit(bytes: &[u8]) -> bool {
        rogue_unit::utf8::is_valid(bytes)
    }

    /// The standard library.
    #[must_use]
    pub fn std(bytes: &[u8]) -> bool {
        core::str::from_utf8(bytes).is_ok()
    }

    /// `simdutf8::basic`: fastest simdutf8 API, no error position.
    #[must_use]
    pub fn simdutf8_basic(bytes: &[u8]) -> bool {
        simdutf8::basic::from_utf8(bytes).is_ok()
    }

    /// `simdutf8::compat`: same error information as std (and as `rogue_unit::utf8::validate`).
    #[must_use]
    pub fn simdutf8_compat(bytes: &[u8]) -> bool {
        simdutf8::compat::from_utf8(bytes).is_ok()
    }

    /// `encoding_rs`, used by Firefox.
    #[must_use]
    pub fn encoding_rs(bytes: &[u8]) -> bool {
        encoding_rs::Encoding::utf8_valid_up_to(bytes) == bytes.len()
    }

    /// simdutf (C++), used by `Node.js`, `Bun` and `WebKit`.
    #[must_use]
    pub fn simdutf(bytes: &[u8]) -> bool {
        // SAFETY: `bytes` is valid for `bytes.len()` bytes.
        unsafe { super::ffi::bench_simdutf_validate_utf8(bytes.as_ptr(), bytes.len()) }
    }

    /// Every validator, for benchmarks and the sanity test.
    pub const ALL: [(&str, fn(&[u8]) -> bool); 6] = [
        ("rogue-unit", rogue_unit),
        ("std", std),
        ("simdutf8::basic", simdutf8_basic),
        ("simdutf8::compat", simdutf8_compat),
        ("encoding_rs", encoding_rs),
        ("simdutf (C++)", simdutf),
    ];
}

/// UTF-16 validators (`isWellFormed`): `true` if there are no lone surrogates.
pub mod utf16 {
    /// This crate.
    #[must_use]
    pub fn rogue_unit(s: &[u16]) -> bool {
        rogue_unit::utf16::is_well_formed(s)
    }

    /// The standard library's UTF-16 decoder.
    #[must_use]
    pub fn std(s: &[u16]) -> bool {
        char::decode_utf16(s.iter().copied()).all(|c| c.is_ok())
    }

    /// `encoding_rs::mem`.
    #[must_use]
    pub fn encoding_rs(s: &[u16]) -> bool {
        encoding_rs::mem::utf16_valid_up_to(s) == s.len()
    }

    /// simdutf (C++).
    #[must_use]
    pub fn simdutf(s: &[u16]) -> bool {
        // SAFETY: `s` is valid for `s.len()` code units.
        unsafe { super::ffi::bench_simdutf_validate_utf16le(s.as_ptr(), s.len()) }
    }

    /// A straightforward loop, as a JavaScript engine might write it.
    #[must_use]
    pub fn naive(s: &[u16]) -> bool {
        let mut i = 0;
        while i < s.len() {
            let unit = s[i];
            if (0xD800..=0xDBFF).contains(&unit) {
                if i + 1 < s.len() && (0xDC00..=0xDFFF).contains(&s[i + 1]) {
                    i += 2;
                    continue;
                }
                return false;
            }
            if (0xDC00..=0xDFFF).contains(&unit) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Every validator.
    pub const ALL: [(&str, fn(&[u16]) -> bool); 5] = [
        ("rogue-unit", rogue_unit),
        ("std", std),
        ("encoding_rs", encoding_rs),
        ("simdutf (C++)", simdutf),
        ("naive", naive),
    ];
}

/// `toWellFormed` into a caller-provided buffer of the same length.
pub mod to_well_formed {
    /// This crate.
    pub fn rogue_unit(src: &[u16], dst: &mut [u16]) {
        rogue_unit::utf16::to_well_formed_into(src, dst);
    }

    /// simdutf (C++) `to_well_formed_utf16le`.
    pub fn simdutf(src: &[u16], dst: &mut [u16]) {
        assert_eq!(src.len(), dst.len());
        // SAFETY: both buffers hold `src.len()` code units.
        unsafe {
            super::ffi::bench_simdutf_to_well_formed_utf16le(
                src.as_ptr(),
                src.len(),
                dst.as_mut_ptr(),
            );
        }
    }

    /// The standard library: decode, replace errors, re-encode.
    pub fn std(src: &[u16], dst: &mut [u16]) {
        let mut at = 0;
        for c in char::decode_utf16(src.iter().copied()) {
            let c = c.unwrap_or(char::REPLACEMENT_CHARACTER);
            at += c.encode_utf16(&mut dst[at..]).len();
        }
    }

    /// `encoding_rs::mem::ensure_utf16_validity` after a copy (it only works in place).
    pub fn encoding_rs(src: &[u16], dst: &mut [u16]) {
        dst.copy_from_slice(src);
        encoding_rs::mem::ensure_utf16_validity(dst);
    }

    /// A straightforward loop, as a JavaScript engine might write it.
    pub fn naive(src: &[u16], dst: &mut [u16]) {
        let len = src.len();
        let mut i = 0;
        while i < len {
            let unit = src[i];
            if (0xD800..=0xDBFF).contains(&unit)
                && i + 1 < len
                && (0xDC00..=0xDFFF).contains(&src[i + 1])
            {
                dst[i] = unit;
                dst[i + 1] = src[i + 1];
                i += 2;
                continue;
            }
            dst[i] = if (0xD800..=0xDFFF).contains(&unit) { 0xFFFD } else { unit };
            i += 1;
        }
    }

    /// Every implementation.
    pub const ALL: [(&str, fn(&[u16], &mut [u16])); 5] = [
        ("rogue-unit", rogue_unit),
        ("std", std),
        ("encoding_rs", encoding_rs),
        ("simdutf (C++)", simdutf),
        ("naive", naive),
    ];
}

/// The simdutf C++ shim (`cpp/shim.cpp`).
#[allow(missing_docs)]
pub mod ffi {
    unsafe extern "C" {
        pub fn bench_simdutf_validate_utf8(buf: *const u8, len: usize) -> bool;
        pub fn bench_simdutf_validate_utf8_with_errors(buf: *const u8, len: usize) -> usize;
        pub fn bench_simdutf_validate_utf16le(buf: *const u16, len: usize) -> bool;
        pub fn bench_simdutf_validate_utf16le_with_errors(buf: *const u16, len: usize) -> usize;
        pub fn bench_simdutf_to_well_formed_utf16le(input: *const u16, len: usize, out: *mut u16);
    }
}

#[cfg(test)]
mod tests {
    use super::corpus;

    /// Every competitor must agree on every benchmark input, or the comparison is meaningless.
    #[test]
    fn competitors_agree() {
        for kind in corpus::ALL {
            for len in [0, 1, 100, 4096] {
                let valid = corpus::utf8(kind, len).into_bytes();
                let invalid = corpus::with_utf8_errors(valid.clone(), 50);
                for input in [&valid, &invalid] {
                    let expected = core::str::from_utf8(input).is_ok();
                    for (name, f) in super::utf8::ALL {
                        assert_eq!(f(input), expected, "{name} on {}", kind.name);
                    }
                }

                let valid = corpus::utf16(kind, len);
                let invalid = corpus::with_lone_surrogates(valid.clone(), 37);
                for input in [&valid, &invalid] {
                    let expected = super::utf16::naive(input);
                    for (name, f) in super::utf16::ALL {
                        assert_eq!(f(input), expected, "{name} on {}", kind.name);
                    }
                    let mut reference = vec![0; input.len()];
                    super::to_well_formed::naive(input, &mut reference);
                    for (name, f) in super::to_well_formed::ALL {
                        let mut out = vec![0; input.len()];
                        f(input, &mut out);
                        assert_eq!(out, reference, "{name} on {}", kind.name);
                    }
                }
            }
        }

        let mut chat = corpus::Chat::new(1);
        let (mut input, mut reference, mut out) = (vec![0; 4096], vec![0; 4096], vec![0; 4096]);
        for lone in [None, Some(4096), Some(256), Some(16)].repeat(20) {
            chat.fill(&mut input, lone);
            assert!(lone.is_some() || super::utf16::naive(&input));
            super::to_well_formed::naive(&input, &mut reference);
            for (name, f) in super::utf16::ALL {
                assert_eq!(f(&input), input == reference, "{name} on a chat with {lone:?}");
            }
            for (name, f) in super::to_well_formed::ALL {
                f(&input, &mut out);
                assert_eq!(out, reference, "{name} on a chat with {lone:?}");
            }
        }
    }
}
