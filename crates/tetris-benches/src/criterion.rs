#![feature(generic_const_exprs)]
#![allow(
    long_running_const_eval,
    reason = "The fixed codec benchmark grid constructs decision graphs during const evaluation."
)]
//! Criterion configuration and profiling entry point.

use criterion::{Criterion, criterion_group, criterion_main};
use pprof::criterion::{Output, PProfProfiler};

// Instantiate the codec grid for the benchmark executable, rather than library checks and tests.
#[path = "benches/board_codec/mod.rs"]
mod board_codec;

mod fixtures {
    pub(crate) mod codec;
}

/// Runs every registered benchmark collection.
fn run(c: &mut Criterion) {
    for benchmark in tetris_benches::registry::registered() {
        (benchmark.run)(c);
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .with_profiler(PProfProfiler::new(1_000, Output::Flamegraph(None)));
    targets = run
}

criterion_main!(benches);
