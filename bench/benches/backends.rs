//! Every backend this CPU can run, on the same inputs: what SIMD buys over scalar code,
//! and what hand-written intrinsics buy over the nightly `core::simd` API.
//! Run with `cargo +nightly bench -p rogue-unit-bench --features portable-simd --bench backends`.

use std::{hint::black_box, time::Duration};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rogue_unit::__private::available;
use rogue_unit_bench::corpus;

fn backends(c: &mut Criterion) {
    let mut group = c.benchmark_group("backends/utf8_validate");
    for kind in [corpus::ASCII, corpus::CJK, corpus::MIXED] {
        let input = corpus::utf8(kind, 64 * 1024).into_bytes();
        group.throughput(Throughput::Bytes(input.len() as u64));
        for backend in available() {
            group.bench_with_input(BenchmarkId::new(backend.name, kind.name), &input, |b, i| {
                b.iter(|| (backend.utf8_is_valid)(black_box(i)));
            });
        }
    }
    group.finish();

    let mut group = c.benchmark_group("backends/utf16_is_well_formed");
    for kind in [corpus::ASCII, corpus::EMOJI, corpus::MIXED] {
        let input = corpus::utf16(kind, 32 * 1024);
        group.throughput(Throughput::Bytes(input.len() as u64 * 2));
        for backend in available() {
            group.bench_with_input(BenchmarkId::new(backend.name, kind.name), &input, |b, i| {
                b.iter(|| (backend.utf16_find_lone)(black_box(i)));
            });
        }
    }
    group.finish();

    let mut group = c.benchmark_group("backends/utf16_to_well_formed_into");
    let cases = [
        ("valid-emoji", corpus::utf16(corpus::EMOJI, 32 * 1024)),
        (
            "lone-every-256",
            corpus::with_lone_surrogates(corpus::utf16(corpus::MIXED, 32 * 1024), 256),
        ),
    ];
    for (case, input) in &cases {
        group.throughput(Throughput::Bytes(input.len() as u64 * 2));
        let mut out = vec![0u16; input.len()];
        for backend in available() {
            group.bench_function(BenchmarkId::new(backend.name, case), |b| {
                b.iter(|| (backend.utf16_to_well_formed_into)(black_box(input), &mut out));
            });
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

criterion_group! { name = benches; config = config(); targets = backends }
criterion_main!(benches);
