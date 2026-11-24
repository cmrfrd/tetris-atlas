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

- The layout review moves shape helpers out of LAWS, consolidates four catalog
  case splits and absorbs the sprite/paired-column modules into their owners.
  All four entries pass over 155 pure files, as do eleven focused mutations.
  All 202 public statements retain their contracts. Full validation follows the
  matching law/proof index reorganization.
- `Rules/` is removed: 36 domain modules moved into `Tetris/`, seven definition
  modules merged into existing proof subjects, and duplicate imports removed.
  Eight membership recursions now share one exact predicate; three append helpers
  use Base. Public law statements retain their domains; `Game.bend` is unchanged.
- `proof-suite`: final full `make test` passed over four entries and 157 pure
  Bend files, with 58 negative controls, 230 mutations, 70 fresh positive baselines,
  tooling/index/inverse controls and all six finite integrations. Limits remain
  10 CPU / 60 wall seconds. No throughput improvement is claimed.
- Native return and all three SQLite suites passed. Documentation checks cover
  50 local links/anchors and all eleven registry receipt identities; the six
  maintained Markdown files remain the complete documentation surface.
- The initial clear-selection control reached an earlier lemma after colocation.
  Moving the unchanged postcondition beside its `FullClear` proof restored the
  original expected diagnostic; the full final suite passed after that correction.
- Optional BendTT/kernel and external lawcheck/statechart gates remain unrun.
  Root Rust merge gates were not run for this isolated Bend maintenance.

The registry binds the final source and log identities in
`artifacts/rules-removal/final/validation.json`. Historical research receipt bytes
were checked, but their searches were not replayed. Research remains paused.

## Reporting progress

Report: obligation changed, exact scope, new proof/certificate/exclusion,
remaining UNKNOWNs, validation, and next decision. Track maintenance separately.
Finite-order counts, phase coverage, runtime and source reduction are useful
measurements; none alone is progress to a closed survival witness.
