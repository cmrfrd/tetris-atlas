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

- All **203 public laws** check in the root entry. The 202 earlier statements
  retain their domains and conclusions; `Game.bend` is byte-identical. The pure
  entry inventory has 153 files. Two small modules were consolidated into Cursor
  and Potential; the added completeness proof and benchmark increase total Bend
  source by 3,493 bytes. No source directories or Markdown guides were added.
- Native producers use 9/17/34 in-bounds representative actions instead of forty
  codes. Completeness is proved in Bend. A finite paired tree-search benchmark
  measured 3.09× throughput (A/A 1.004×), with identical per-query verdicts and move
  lists. This is not a general engine or deep-search claim. Rejected cache/lookup
  experiments are recorded in HISTORY; the game kernel and DAG lookup are preserved.
- Passed individually: all four proof entries (including the final sweep's fresh
  T24 positive), 58 negative controls, tooling, index and inverse controls, all six default finite integrations, native return/DAG/
  frontier, and all three SQLite suites. The final mutation sweep rejected
  **233/236** cases with 111 fresh positive baselines. Public cases check exact
  selected law/proof blocks; the full entry gate remains required.
- The full gate remains incomplete: the initial T24 check exhausted its CPU
  budget. Its fresh positive later passed, but 3 T24 mutation controls remain
  unresolved: one missing rejection diagnostic and two failed fresh positives.
  The entire 14-file T24 closure matches the previously validated source. Limits
  remain 10 CPU / 60 wall seconds; missing verdicts do not count as rejections.
- Benchmark modes agree between native and JavaScript and refuse existing output
  directories. Graph workers now report rejected-certificate errors before exit;
  the original Bun worker crash and stale-selector failure remain in the receipts.
- Optional BendTT/kernel, external lawcheck/statechart and root Rust merge gates
  remain unrun. Research remains **paused**; no closure or entry milestone changed.

`proof-suite` binds current sources, checks and experiments through
`artifacts/check-runtime-slim/delivery.json`. Historical research computations
were not replayed. The six maintained Markdown guides remain the documentation
surface; generated logs and rejected experiments stay in ignored artifacts.

## Reporting progress

Report: obligation changed, exact scope, new proof/certificate/exclusion,
remaining UNKNOWNs, validation, and next decision. Track maintenance separately.
Finite-order counts, phase coverage, runtime and source reduction are useful
measurements; none alone is progress to a closed survival witness.
