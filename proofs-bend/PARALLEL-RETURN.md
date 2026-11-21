# Parallel online return search

The active objective remains: from the actual empty 20x10 game, handle **every
ordering of every bag** online and return to a set with a certified survival
strategy, using bounded retained memory and parallel computation. This objective
is **not yet achieved**. The finite entry results below are progress toward it.

## Required quantifiers and certificate

At each step the environment chooses an available current piece; the player
then chooses a rotation/column; only afterward is the next piece chosen:

```
for every current piece:
  choose one successful placement:
    for every next piece:
      choose one successful placement:
        ... reach the target
```

Checking 5,040 unrelated full-order plans would permit lookahead. The producer
instead solves this AND/OR recurrence and emits one tree of prefix decisions.
Each current piece has one selected move before its future branches are explored.
The strategy may remember its position in the finite tree. No future draw or
hold enters `Game.draw` / `Game.play`.

`Rules/Return.bend` defines a finite tree and pure checker. Every reached state
must be admitted; every available edge must actually return `Played` with exactly
the stored complete successor, and every reached leaf must satisfy its target.
Unavailable choices impose no obligation. `return_tree_sound` proves acceptance
implies this recursive online-strategy meaning. A blind statement review checked
the premises, target meanings and intentional unavailable-edge cases.

Targets are either an exact supplied node list (`Atlas`) or an exhausted bag
with a height bound (`Boundary`). The name `Atlas` does not certify closure.
Neither target constructor asserts that play can continue after arrival.
`Finish` permits zero steps when the start already satisfies its target; a
repeatable macro strategy additionally needs positive progress. New-game init
has mask 127, so it cannot immediately finish a `Boundary` return.

## Concrete results

The actual compiled Bend game supplies every transition. The ordinary proof
checker establishes generic return-checker soundness and four small examples.
Larger generated certificates have computational acceptance evidence from both
the streamed host verifier and compiled pure Bend `Return.check`; they are **not
literal certificate theorems in the root proof closure or BendTT kernel results**.
The JSON decoder/stream traversal and compiler-backend correspondence are not
formally proved. Independent host replay and Bend evaluation cross-check them.

| New-game objective | Outcome | Recorded configuration/evidence |
|---|---|---|
| All first-bag orders, end at height <=3 with exhausted bag | Accepted bounded online return | Depth 7, four workers, 8,192 memo entries/worker, 10,000,000 work units/worker; all 5,040 leaves replay, 8,659 interior decision rows |
| Same, with height <=4 and no memo | Accepted bounded online return | Four workers, zero memo entries, 5,000,000 work units/worker; all 5,040 leaves replay |
| All first-bag orders, end at height <=2 | UNKNOWN | Four workers, 8,192 entries/worker, 10,000,000 work units/worker exhausted for every opening piece |
| All five-bag orders, return to empty/exhausted | UNKNOWN | Depth 35, four workers, 8,192 entries/worker, 2,000,000 work units/worker exhausted for every opening piece |

The three-row certificate occupies 193,679 bytes across seven shards. Replay
needs at most 16 pending states on this run. Its 5,040 leaves contain 1,638
distinct boundary boards: 322 with eight cells and 1,316 with eighteen. These
boards are **candidate entry endpoints**, not a proved safe set. All 1,638 endpoints now have one-bag continuations to a larger height-six
family; see `NATIVE-RETURN.md`. Closing a family under continued play remains
open, so the root goal is unchanged. UNKNOWN is not a counterexample or impossibility result.

Raw reports, JSONL decisions, source/engine/controller hashes, toolchain pins,
logs and compiled Bend acceptance reports are retained under ignored
`artifacts/parallel-return/`. `height3/` records the initial three-row run;
`final-height3/` reproduces it with the final controller. `no-memo-height4/`,
`height2/` and `five-bag-empty/` retain the other outcomes. Counts describe these
workloads; timings are not isolated kernel throughput benchmarks.

## Memory and parallelism

The search uses depth-first recursion, at most forty action candidates per
active frame and a FIFO memo capped by entry count. Keys contain exact board,
bag and remaining horizon; no probabilistic hash membership or abstraction is
used. Duplicate successors are merged only by their exact complete state.
Memo eviction causes recomputation, never a loss verdict. WIN and complete LOSE
results may be cached; UNKNOWN is never cached. Retained game-state storage is
`O(workers * (40*depth + memo_entries))`, plus fixed engine/runtime overhead.
This is a bound on retained search objects, not a claimed hard RSS limit.
A measured four-worker, zero-memo four-row run peaked at 293,060,608 bytes RSS
(about 279.5 MiB), including Bun, compiled engine, transient allocations and GC.
A single `--smol` trial peaked at 290,979,840 bytes; this does not establish a
clear reduction, and the default mode is retained. Raw resource logs and exact
configurations are in `resource-comparison.json`. The native lane now has a
measured no-memo producer at about 1.7 MiB RSS for a complete first bag; this
is only that producer process, not the whole pipeline. See `NATIVE-RETURN.md`.

The producer recomputes evicted winning choices when emitting a certificate.
Emission and discovery share the worker's work budget. Output is capped at
64 MiB per shard by default. Work or output exhaustion gives UNKNOWN and no
accepted certificate; partial evidence remains on disk. Fresh output directories
preserve earlier evidence.

The default verifier streams bounded ASCII JSON lines and hashes file chunks.
It recomputes all successors and uses an explicit DFS stack, at most
`1 + 6*(depth-1)` pending states for one opening shard. It retains neither a
memo nor the leaf set. Missing/extra rows, invalid moves, wrong headers/digests,
duplicate/missing opening pieces and target failures are rejected. The optional
compiled Bend cross-check materializes **one shard** at a time and therefore
uses more memory than this streamed verifier.

Workers partition the seven initial environment choices, with at most seven CPU
workers and four by default. Future AND/OR obligations stay within each worker.
There is no GPU implementation or demonstrated scaling beyond seven workers.
More parallelism can split deeper AND obligations, but each selected move must
wait for all of its legal next-piece branches before it is accepted.

Bounded memory trades storage for recomputation. It does not remove exponential
work or guarantee a compact witness: an unfolded five-bag tree can have
`5040^5` leaves. A small global closed-policy graph or a ranked/shared return DAG
would avoid repeating equivalent subproblems across those leaves. The live
20x10 board and bag alone have at most `2^207` encodings, so finiteness by itself
is far from a practical memory guarantee. No small safe family is assumed.

## Reproduce and recheck

From the worktree root, using a fresh output path:

```sh
make -C proofs-bend research-return RETURN_OUT=../artifacts/parallel-return/my-run
bun --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/parallel-return.mjs \
  --engine artifacts/parallel-return/game.mjs \
  --verify artifacts/parallel-return/my-run/report.json
```

For different work/memo/horizon bounds, invoke `parallel-return.mjs` directly
with `--engine`, `--out`, `--depth`, `--height`, `--workers`, `--cache`, `--work`
and optionally `--bytes`. New-game depths are positive multiples of seven up to
70. `--height 0 --depth 35` requests the stronger all-order five-bag empty return.
Depth, target and budgets are always recorded in the report.

The optional pure Bend runtime cross-check is:

```sh
./proofs-bend/scripts/bend proofs-bend/Rules/Return.bend \
  -o artifacts/parallel-return/return-checker.mjs
bun --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/check-return-bend.mjs \
  artifacts/parallel-return/game.mjs artifacts/parallel-return/return-checker.mjs \
  artifacts/parallel-return/my-run/report.json \
  artifacts/parallel-return/my-run/bend-acceptance.json
```

`make test` includes a complete first-bag replay with zero memo, an online-choice
trap that offline full-order plans could pass, exact bounded LOSE and resource
UNKNOWN cases, malformed/truncated/extra certificate controls, two-worker
integration, compiled Bend acceptance and duplicate-opening rejection. Five
well-typed mutations protect return-checker top-out rejection, exact successors,
required continuations, all seven current pieces and target membership.

## Next obligations toward the unchanged goal

1. Refine the 801,149-state two-bag candidate frontier, and find a family
   containing actual entry endpoints for which every
   permitted bag order has an online return into that same family. Refining the
   entry policy and family together may be necessary; the current endpoints
   have no safe-continuation theorem.
2. Share repeated state/horizon obligations in a ranked DAG or closed-policy
   graph, with streamed/partitioned checking and a proved rank/closure argument.
   A tree-only certificate is unsuitable for materializing all five-bag paths.
3. Establish acceptance of a concrete all-order witness in the formal proof
   workflow and compose initial entry, positive progress and repeated closure.
   Generic soundness, a finite height bound and successful sampled games cannot
   replace these obligations. Formal Rust correspondence and optional BendTT/
   external-skill/native-exhaustive gates also remain open.

`NATIVE-RETURN.md` records the accepted two-bag composition (25,401,600 order
pairs), all continuation retry budgets, the exact on-disk endpoint census and
native producer memory. Neither the first-bag nor the two-bag result supplies
an all-order closed family. `make test-native-return` is the separate native
integration gate; `make test` also checks the legacy header-origin restriction.


The later [uniform-family entry](STRICT-TWO-BAG-ENTRY.md) rechecks exact legacy
origins and supplies fresh replacements for 131 continuations, establishing a
complete two-bag entry into height8/half-deficit20 endpoints. All 1,638 selected
roots have current-contract continuations and an explicit canonical Bend Atlas
entry check; the independent frontier has 879,134 states. This adapts finite
entry to the current closure candidate, without changing earlier entries or
certifying any subsequent frontier/closed family.
