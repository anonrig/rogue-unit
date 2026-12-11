//! UTF-8 benchmarks: validation and lossy conversion, against every competitor.

use std::{hint::black_box, time::Duration};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rogue_unit_bench::{corpus, utf8};

/// Input sizes in bytes: a short string, a small document, a large file.
const SIZES: [usize; 4] = [32, 1024, 64 * 1024, 1024 * 1024];

fn validate(c: &mut Criterion) {
    for kind in corpus::ALL {
        let mut group = c.benchmark_group(format!("utf8/validate/{}", kind.name));
        for size in SIZES {
            let input = corpus::utf8(kind, size).into_bytes();
            group.throughput(Throughput::Bytes(input.len() as u64));
            for (name, f) in utf8::ALL {
                group.bench_with_input(BenchmarkId::new(name, size), &input, |b, input| {
                    b.iter(|| f(black_box(input)));
                });
            }
        }
        group.finish();
    }
}

fn lossy(c: &mut Criterion) {
    let valid = corpus::utf8(corpus::MIXED, 64 * 1024).into_bytes();
    let cases = [
        ("valid", valid.clone()),
        ("error-every-4KiB", corpus::with_utf8_errors(valid.clone(), 4096)),
        ("error-every-64B", corpus::with_utf8_errors(valid, 64)),
    ];
    let mut group = c.benchmark_group("utf8/to_well_formed");
    for (case, input) in &cases {
        group.throughput(Throughput::Bytes(input.len() as u64));
        group.bench_with_input(BenchmarkId::new("rogue-unit", case), input, |b, input| {
            b.iter(|| rogue_unit::utf8::to_well_formed(black_box(input)));
        });
        group.bench_with_input(BenchmarkId::new("std", case), input, |b, input| {
            b.iter(|| String::from_utf8_lossy(black_box(input)));
        });
        group.bench_with_input(BenchmarkId::new("encoding_rs", case), input, |b, input| {
            b.iter(|| encoding_rs::UTF_8.decode_without_bom_handling(black_box(input)));
        });
    }
    group.finish();
}

fn config() -> Criterion {
    Criterion::default()
        .warm_up_time(Duration::from_millis(300))
        .measurement_time(Duration::from_secs(1))
        .sample_size(50)
}

criterion_group! { name = benches; config = config(); targets = validate, lossy }
criterion_main!(benches);
