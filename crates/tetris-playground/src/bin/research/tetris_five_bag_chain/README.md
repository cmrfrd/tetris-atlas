# tetris_five_bag_chain

Search for a return to an empty board after five **known** bags. Each attempt starts
a fresh tree and reuses the allocated storage. All five bag indices are drawn again.
The generator consumes one initial tuple before reporting the first attempt to keep
existing seeded workloads reproducible.

## Running

```sh
cargo run --release -p tetris-playground --features tui --bin tetris_five_bag_chain -- \
  run --timeout 60 --global-timeout 360
```

Use `spotcheck` followed by five comma-separated permutation indices to search one
sequence and inspect its replay. This mode has no practical time limit. The search
filters boards by a necessary line bound and a heuristic hole threshold. It can
miss a valid path.

## Output

The run command reports the sequence, time, iterations, tree sizes and replay
result for each attempt on stderr. The final stdout line is the number solved.
A successful replay checks the piece order, checks for loss after every placement
and confirms an empty board with fourteen cleared lines. These finite paths use
future draws and establish no online survival guarantee.
