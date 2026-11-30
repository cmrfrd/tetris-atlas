# Tetris benchmarks

Run these commands from the workspace root using the pinned Rust toolchain.

```sh
# List the benchmark IDs available in this checkout.
cargo bench --locked -p tetris-benches --bench benches -- --list

# Run benchmarks matching a filter. Replace FILTER with an ID or pattern from the listing.
cargo bench --locked -p tetris-benches --bench benches -- 'FILTER'

# Run the full suite.
cargo bench --locked -p tetris-benches --bench benches
```

Check that a focused run selects the intended cases before comparing results.

## Reports and profiling

Normal runs print timing statistics and write an HTML report to
`target/criterion/report/index.html` by default.

To generate a flamegraph, replace `BENCHMARK_ID` with an exact ID from the listing:

```sh
cargo bench --locked -p tetris-benches --bench benches -- --exact 'BENCHMARK_ID' --profile-time 10
```

Open `flamegraph.svg` in the benchmark's `profile/` directory under `target/criterion/`.
Profiling skips timing analysis. Use a normal run for timing comparisons.
