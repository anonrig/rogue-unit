//! UTF-16 benchmarks: `isWellFormed` and `toWellFormed`, against every competitor.

use std::{
    hint::black_box,
    time::{Duration, Instant},
};

use criterion::{
    BatchSize, BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
    measurement::WallTime,
};
use rogue_unit_bench::{corpus, to_well_formed, utf16};

/// Input sizes in code units.
const SIZES: [usize; 4] = [16, 512, 32 * 1024, 512 * 1024];

fn bytes(units: &[u16]) -> Throughput {
    Throughput::Bytes((units.len() * 2) as u64)
}

fn is_well_formed(c: &mut Criterion) {
    for kind in [corpus::ASCII, corpus::CJK, corpus::EMOJI, corpus::MIXED] {
        let mut group = c.benchmark_group(format!("utf16/is_well_formed/{}", kind.name));
        for size in SIZES {
            let input = corpus::utf16(kind, size);
            group.throughput(bytes(&input));
            for (name, f) in utf16::ALL {
                group.bench_with_input(BenchmarkId::new(name, size), &input, |b, input| {
                    b.iter(|| f(black_box(input)));
                });
            }
        }
        group.finish();
    }
}

/// The inputs for `toWellFormed`: well-formed text of each kind, then text with lone
/// surrogates, from rare to dense.
fn to_well_formed_cases() -> Vec<(String, Vec<u16>)> {
    let len = 32 * 1024;
    let mut cases: Vec<(String, Vec<u16>)> =
        [corpus::ASCII, corpus::CJK, corpus::EMOJI, corpus::MIXED]
            .into_iter()
            .map(|kind| (format!("valid-{}", kind.name), corpus::utf16(kind, len)))
            .collect();
    for every in [4096, 256, 16] {
        let s = corpus::with_lone_surrogates(corpus::utf16(corpus::MIXED, len), every);
        cases.push((format!("lone-every-{every}"), s));
    }
    cases
}

fn to_well_formed_into(c: &mut Criterion) {
    let mut group = c.benchmark_group("utf16/to_well_formed_into");
    for (case, input) in to_well_formed_cases() {
        group.throughput(bytes(&input));
        let mut out = vec![0u16; input.len()];
        for (name, f) in to_well_formed::ALL {
            group.bench_function(BenchmarkId::new(name, &case), |b| {
                b.iter(|| f(black_box(&input), black_box(&mut out)));
            });
        }
    }
    group.finish();
}

/// The `String.prototype.toWellFormed` API shape: return a new string only if needed.
fn to_well_formed_cow(c: &mut Criterion) {
    let mut group = c.benchmark_group("utf16/to_well_formed");
    for (case, input) in to_well_formed_cases() {
        group.throughput(bytes(&input));
        group.bench_function(BenchmarkId::new("rogue-unit (Cow)", &case), |b| {
            b.iter(|| rogue_unit::utf16::to_well_formed(black_box(&input)));
        });
        // The usual way to get this API from a validator and a converter: check, then
        // allocate and convert only if needed.
        group.bench_function(BenchmarkId::new("simdutf (C++) validate+convert", &case), |b| {
            b.iter(|| {
                let input = black_box(&input);
                if utf16::simdutf(input) {
                    std::borrow::Cow::Borrowed(input.as_slice())
                } else {
                    let mut out = vec![0; input.len()];
                    to_well_formed::simdutf(input, &mut out);
                    std::borrow::Cow::Owned(out)
                }
            });
        });
        group.bench_function(BenchmarkId::new("std (collect)", &case), |b| {
            b.iter(|| {
                let mut out = Vec::with_capacity(input.len());
                for c in char::decode_utf16(black_box(&input).iter().copied()) {
                    let mut buf = [0; 2];
                    out.extend_from_slice(
                        c.unwrap_or(char::REPLACEMENT_CHARACTER).encode_utf16(&mut buf),
                    );
                }
                out
            });
        });
    }
    group.finish();
}

fn to_well_formed_in_place(c: &mut Criterion) {
    let mut group = c.benchmark_group("utf16/to_well_formed_in_place");
    for (case, input) in to_well_formed_cases() {
        group.throughput(bytes(&input));
        // The copy each iteration needs is made in the untimed setup.
        group.bench_function(BenchmarkId::new("rogue-unit", &case), |b| {
            b.iter_batched_ref(
                || input.clone(),
                |s| rogue_unit::utf16::to_well_formed_in_place(black_box(s)),
                BatchSize::LargeInput,
            );
        });
        group.bench_function(BenchmarkId::new("encoding_rs", &case), |b| {
            b.iter_batched_ref(
                || input.clone(),
                |s| encoding_rs::mem::ensure_utf16_validity(black_box(s)),
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

/// `isWellFormed` and `toWellFormed` on text that is different in each iteration.
///
/// The inputs of the other benchmarks are so short that a CPU learns by heart which branches they
/// take. That hides what it costs to predict them wrong.
fn unseen(c: &mut Criterion) {
    const LEN: usize = 32 * 1024;
    const TEXTS: usize = 8;

    fn bench(
        group: &mut BenchmarkGroup<'_, WallTime>,
        id: BenchmarkId,
        lone: Option<usize>,
        f: impl Fn(&[u16], &mut [u16]),
    ) {
        group.bench_function(id, |b| {
            let mut chat = corpus::Chat::new(1);
            let mut texts = vec![vec![0; LEN]; TEXTS];
            let mut out = vec![0; LEN];
            b.iter_custom(|iterations| {
                let mut elapsed = Duration::ZERO;
                for _ in 0..iterations {
                    for text in &mut texts {
                        chat.fill(text, lone);
                    }
                    let start = Instant::now();
                    for text in &texts {
                        f(black_box(text), black_box(&mut out));
                    }
                    elapsed += start.elapsed();
                }
                elapsed
            });
        });
    }

    let mut group = c.benchmark_group("utf16/unseen");
    group.throughput(Throughput::Bytes((TEXTS * LEN * 2) as u64));
    for (name, f) in utf16::ALL {
        let f = |s: &[u16], _: &mut [u16]| {
            black_box(f(s));
        };
        bench(&mut group, BenchmarkId::new(name, "isWellFormed, chat"), None, f);
    }
    for (case, lone) in [
        ("toWellFormed, chat", None),
        ("toWellFormed, lone-random-4096", Some(4096)),
        ("toWellFormed, lone-random-256", Some(256)),
        ("toWellFormed, lone-random-16", Some(16)),
    ] {
        for (name, f) in to_well_formed::ALL {
            bench(&mut group, BenchmarkId::new(name, case), lone, f);
        }
    }
    group.finish();
}

fn config() -> Criterion {
    Criterion::default()
        .warm_up_time(Duration::from_millis(300))
        .measurement_time(Duration::from_secs(1))
        .sample_size(50)
}

criterion_group! {
    name = benches;
    config = config();
    targets = is_well_formed, to_well_formed_into, to_well_formed_cow, to_well_formed_in_place, unseen
}
criterion_main!(benches);
