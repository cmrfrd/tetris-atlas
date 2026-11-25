# Current status

Research is **paused**. This page is the sole current-status summary. Receipt
IDs below resolve in [EVIDENCE.json](EVIDENCE.json); exact obligations live in
[OBLIGATIONS.md](OBLIGATIONS.md). Counts describe frozen scopes, not global Tetris.

## Goal and result

| Milestone | State |
| --- | --- |
| Game and history foundations | Ordinary Bend proofs for geometry, clearing, bag rules, conservation and reachable-state properties |
| Certificate soundness | Conditional ordinary Bend proofs for online closure, safe prefixes, finite entry and return-graph composition |
| Concrete recurring policy (M2) | **Open**: no accepted nonempty closed survival family |
| Guaranteed entry from empty (M3) | **Open**: requires a safe family plus compatible online entry for every draw |
| Independent kernel verification / Rust correspondence | **Open**; ordinary checking and compiled replay do not settle these |

The latest catalog audit has **65,035 physical starts**, 10,378 initially
eligible physical options, and reflection-class pruning rounds
`4,944 → 4,876 → 4,741 → 251 → 51 → 0` (`closure-latest`).
It rejects closure of the stored policy menu, not all strategies over those boards.
The 102 new phase-two starts form the last nonempty physical round.

## Current frontier

Phase means occupied cells modulo ten at an exhausted bag boundary. A full bag
advances phase by eight modulo ten. Each row below has its own frozen target.

| Claim ID | Checked result | Remaining question |
| --- | --- | --- |
| `phase-two-390` | 102 online one-bag policies into the 390-board phase-zero target; every policy replayed over all 5,040 orders | Can these starts participate in a closed family with safe entry? |
| `phase-four-102` | 354,781 candidates in the checked I-then-L inverse carrier for those 102 targets | Classify complete online full-bag responses; prefix membership alone is insufficient |
| `phase-two-400` | Expanded target has 400 boards; inverse carrier has 940,486 candidates, including 163,258 added rows | Classify against the enlarged target; old target-specific exclusions do not transfer automatically |
| `phase-zero-130` | Fixed-prefix carrier of 1,303,445 starts classified: 155 accepted handoffs, 1,303,290 exclusions, zero unresolved | These handoffs still need incoming policies and closure |
| `phase-eight-168` | All 3,683 candidates in the new 168-cell shell excluded for the fixed 126-state target | Different targets or higher tiers are separate questions |
| `phase-zero-120` | Scoped batch: 106,245 exclusions, 28,641 UNKNOWN, no new accepted policies | Choose a changed method or stop; do not silently repeat the same capped work |
| `phase-zero-140` | 982 inverse partitions checked across 17 layers; two dependent layers unavailable | Root and full-bag classification remain open |
| `phase-zero-140-plan` | Split-tier inputs prepared for the oversized children | Dispatcher exited before inverse workers started at the pause checkpoint |

The next research decision is to select **one** of the phase-four-to-102 or
phase-two-to-400 classification questions, with a stated budget and stopping
criterion. The 140-cell preparation is a parked alternative. None is resumed by
this documentation change. A result should change the closure/entry dependency
graph or exclude a precisely stated route, not merely increase a database count.

## Latest validation

- Full **`make test` passed**: 203 unchanged public laws, all four entries covering
  153 pure sources, 58 negative controls, **237 rejected mutations** with
  111 fresh positive baselines, 12 harness controls, 8 entry controls,
  compact-index/inverse controls and all six default finite integrations.
  The three previously unresolved T24 mutations now reject correctly.
- This pass removes **31,303 bytes of Bend source**. Intermediate witnesses stop
  carrying unused nonempty proofs, and 127 one-piece tail nodes share the absent
  draw cases. The audit preserves all witness states, moves, successful outcomes,
  depths, leaf families and final laws. `Game.bend` and public LAWS are unchanged.
- Paired final-command measurements: `make check` took **12.55 s** with two workers
  versus **21.88 s** serially (42.6% less wall time). Total CPU was
  26.86 s versus 25.79 s; the latency gain primarily comes from scheduling.
  Each check retains its 10 CPU / 60 wall-second cap. Serial mode is available
  through `CHECK_JOBS=1`. Timings are host-specific; peak memory was not measured.
- Earlier resource-limit failures and rejected experiments remain in the receipt.
  Optional native/SQLite gates were not rerun; their runtime source identities
  match the previous passing run. BendTT/kernel, external lawcheck/statechart and
  root Rust merge gates remain unrun. Research remains **paused**; no closure or
  entry milestone changed.

`proof-suite` binds final sources, checks, witness audit and paired timings through
`artifacts/check-tight-pass/delivery.json`. Historical research computations were
not replayed. Generated logs and rejected experiments remain in ignored artifacts;
the six maintained Markdown guides remain the documentation surface.

## Reporting progress

Report: obligation changed, exact scope, new proof/certificate/exclusion,
remaining UNKNOWNs, validation, and next decision. Track maintenance separately.
Finite-order counts, phase coverage, runtime and source reduction are useful
measurements; none alone is progress to a closed survival witness.
