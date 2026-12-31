# `tetris_success_set_solver`

Searches for a closed winning set in the canonical no-preview, no-hold 7-bag game, subject to
configured board-admissibility bounds. The current CLI runs the proof-graph implementation in
`proof.rs`; the older recovery-to-empty retrograde implementation is retained under `cfg(test)`.

## State and obligations

A bag node is an exact `(board, remaining_bag)` state. It must satisfy every remaining-piece
obligation; a piece node needs at least one non-losing placement whose successor stays in the
winning set. Removing the last bag piece refills the membership mask with all seven pieces.

The solver uses `TetrisBoard<10, 20>`, `TetrisPieceBagState`, and
`TetrisPiecePlacement<10>` directly. Actions come from `all_from_piece(piece)` and transitions
use `apply_piece_placement`. It does not sample or shuffle a `TetrisGame` stream during graph
construction.

The default root is the empty board with a full bag. `--root-board-rows` and `--root-bag-mask`
can select another root; a result for that root requires a separate reachability argument before
it establishes survival from a new canonical game.

## Solve modes

`--solve-mode` accepts `full`, `core-first` (the CLI default), `template-kernel`, and `optimistic`.
The latter modes change how candidate cores, templates, or repairs are explored. A partial
candidate or a budget-limited probe is not certified merely because its unresolved frontier
has no observed death.

Core-first and template-kernel searches start from a closed family and work backward.
Each layer adds expanded positions that can reach an earlier layer on every available draw.
`--template-max-bridge-depth` counts moves to enter the family. Zero requires the root to
belong to the family. Core-first continues until the set stops growing. The extracted graph
keeps moves that reduce the remaining distance outside the family and stay inside once there.

In optimistic mode the per-piece and global repair limits are thresholds for switching
to a full search. The default starts a fresh full search when either threshold is
exceeded. The report keeps the requested mode and records `used_full_fallback`.
With `--optimistic-fallback-on-thrash false`, repairs continue without either limit
until no work remains. These thresholds do not bound total runtime or memory.

Optimistic expansion keeps preferred placements first and orders the remainder by
successor status and popularity. It picks the first live active successor, falling
back to the first viable alternative. Older commands with `--optimistic-probe-width`
still work. That option never restricted the candidate list and has no effect.

Repairs inspect active links first, then consider live or unseen fallbacks in cursor
order. The scan count includes each inspected slot on both passes and any retry.
Only stale choices require a repeat scan. A failed search already ruled out all slots.

The root conclusion is `yes`, `no`, or `unresolved`. A completed negative result applies to the
configured admissible carrier, not automatically to the unrestricted canonical game.
`unresolved` must remain distinct from either conclusion.

## Verification and export

For resolved conclusions, the CLI runs both `verify_proof` and `verify_replay` and rejects
verification failures. The graph checker validates witnesses and resolutions. Replay checks
the requested starting board and bag, checks that represented states are admissible with
nonempty bags, and recomputes concrete placements and bag transitions with the engine.
Unknown results carry no completed-certificate claim.

Expansion may stop at the first losing draw. The graph checker requires an explicit lost
piece for every lost bag. For a losing root, `root_failing_pieces` lists
both explicitly lost and unexpanded draws. A recorded winning branch must be absent from that
list. The list alone cannot establish that each of those draws forces a loss.

`--export-path` selects a summary JSON path; a proof-graph artifact is written beside it. Preserve
the configuration, root, source revision, verification output, and artifacts together. A positive
result at the empty/full-bag seed must include verified closure over every legal next piece.

Node, edge and dependency counts describe the exported graph. Cache, expansion and timing
statistics cover all search work, including states outside an extracted winning set. Template
statistics describe the sampled family even when its closure remains unresolved.
Template signatures group boards by column heights and total holes. Search priority compares
height, holes, occupied cells, surface roughness and height spread in that order.
The largest strongly connected component (SCC) counts are separate maxima for bag nodes
and for all their possible draws, even when a component fails the closure check.

## Modules

| File | Responsibility |
|---|---|
| `main.rs` | CLI, result reporting, verification orchestration, exports |
| `config.rs` | Board admissibility and root-state configuration |
| `admissibility.rs` | Concrete admissibility checks |
| [`components.rs`](../../../components.rs) | Iterative traversal of strongly connected components |
| [`bags.rs`](../../../bags.rs), [`bag_graph.rs`](../../../bag_graph.rs) | Draw order, refill rules and shared flat graph records |
| `proof.rs` | Current proof-graph search, solve modes, witness and resolution checks |
| `verifier.rs` | Concrete engine replay verification |
| `universe.rs`, `retrograde.rs`, `policy.rs` | Test-only recovery solver and reference infrastructure |

## Usage

```sh
cargo run -p tetris-playground --bin tetris_success_set_solver -- --help

mkdir -p artifacts/output/success-set
cargo run --release -p tetris-playground --bin tetris_success_set_solver -- \
  --max-height 2 --max-holes 0 --solve-mode full \
  --export-path artifacts/output/success-set/summary.json

cargo test -p tetris-playground --bin tetris_success_set_solver
```

These commands illustrate the interface; they are not recorded proof results.
