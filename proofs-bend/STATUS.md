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

Maintenance in progress: two small modules were consolidated into ReturnCursor
and Potential; their focused proofs and seven relocated mutation controls passed,
along with 112,183 finite budget controls. The same-board expansion benchmark
passed native/JS agreement over 2,000 boards and now uses immutable output runs.
Reduced action enumeration now drives both native
producers. The new public completeness law, supporting proofs, five focused
mutation controls, and exact 64-board/seven-piece successor comparisons passed.
An initial malformed-bag negative case exposed a Bun worker teardown crash.
Workers now report verification errors explicitly, and the full native return,
exact/bounded DAG and frontier integration gate passed after that fix.

Public-law mutation checks now retain exact selected
statements/bodies and only their required imports. Ten harness controls passed;
the first mutation run rejected 122 cases before the unchanged T24 positive
baseline reached the 10 CPU-second limit. The unchanged aggregate PROOF entry
also reached that limit on this busy host. These attempts are retained under
`artifacts/check-runtime-slim/`; they are not a new full-suite pass. The receipt
below remains the previous validated source snapshot until final validation.

- The layout review makes LAWS declaration-only and aligns all 202 laws with
  their proofs in thirteen subject sections. Shape observations live in Geometry;
  four catalog case splits share one proof. Sprite and paired-column observations
  live in Placement and Cells. Two modules and 68 non-comment Bend lines were
  removed; no directories were added. Public contracts and `Game.bend` are preserved.
- `proof-suite`: final full `make test` passed over four entries and 155 pure
  Bend files, with 58 negative controls, 234 mutations, 70 fresh positive baselines,
  tooling/index/inverse controls and all six finite integrations. The four added
  mutations independently corrupt the shared catalog's facts. Limits remain
  10 CPU / 60 wall seconds. No throughput improvement is claimed.
- Native return and all three SQLite suites passed. Documentation checks cover
  50 local links/anchors and all eleven registry receipt identities; the six
  maintained Markdown files remain the complete documentation surface.
- Optional BendTT/kernel and external lawcheck/statechart gates remain unrun.
  Root Rust merge gates were not run for this isolated Bend maintenance.

The registry binds the final source, layout audits and log identities in
`artifacts/proof-layout-review/final/validation.json`. Historical research receipt
bytes were checked, but their searches were not replayed. Research remains paused.

## Reporting progress

Report: obligation changed, exact scope, new proof/certificate/exclusion,
remaining UNKNOWNs, validation, and next decision. Track maintenance separately.
Finite-order counts, phase coverage, runtime and source reduction are useful
measurements; none alone is progress to a closed survival witness.
