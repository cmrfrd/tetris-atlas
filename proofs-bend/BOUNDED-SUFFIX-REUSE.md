# Reusing suffix policies within a larger return budget

The one-bag I3 obstruction in [OBSTRUCTION-FOREST.md](OBSTRUCTION-FOREST.md)
leaves later entry open. This follow-up tests two-bag entry into the same exact
730-state C target. All eight actual opening queries remain **UNKNOWN**. A new
bounded disk store passes storage controls and a concrete existing C2 policy
passes fresh actual-prefix/SQL/canonical checks with a larger budget. Neither
result supplies a new initial entry policy or certifies C safe.

## Bounded storage and policy imports

`research/bounded-suffix-plans.mjs` provides the untrusted `BoundedPlans` store.
The old exact `DiskPlans` interface and accepted backends remain unchanged.
Its operations are `import(source,row,extraDepth)`, `append(words,rank,moves,refs)`,
`project(root,folder)` and `close()`. Imports copy only reachable source rows,
increase each rank by the same nonnegative extra budget, preserve moves and
terminal references, and relocate positive references in postorder. Imports
with different extra budgets have different identities. Ranks remain in 1..70;
source programs retain their original 1..7 ranks.

A copied policy still finishes at its original target. Extra budget does not
authorize a different leaf, changed bag, or a zero-move root. This transformation
is outside the proof closure: every proposed graph still requires full actual
and canonical bounded-checker acceptance plus exact target inclusion. No general
rank-lifting theorem is claimed from the storage tests or one finite example.

One spool counts **all** generated/copied rows together, including unused rows
and partial imports, against 65,536 rows. No tagged external IDs enter that
spool. Projection uses bounded byte marks and U32 relocation arrays, copies
only root-reachable rows, and does not refund earlier provisional rows. Source
catalogs retain the 4,096-table, 65,536-row/eight-MiB-per-source limits. Each table
is hash-checked before use and again on close. An LRU keeps at most eight source
FDs open. Import-cache entries are bounded by copied rows. These are retained
data bounds, not a hard process/aggregate RSS or GC theorem.

Run the self-contained abstract storage controls with a fresh path:

```sh
make -C proofs-bend test-bounded-suffix-plans \
  BOUNDED_PLANS_OUT=../artifacts/bounded-suffix-plan-check-new
```

They cover offset-specific identities, shared references, rank adjustment and
projection, partial/unused rows counting toward the cap, append/index/rank bounds,
forward references, wrong child ranks, source digest/change detection, the
eight-FD limit and completed-output preservation. The abstract rows do not claim
legal Tetris transitions. The unchanged exact-store gate also passes.

## Actual C2 budget control

The existing three-row C2 witness from actual prefix I3/O8/S1/Z10/T24 is imported
with zero extra budget and again with seven. Its spool has six rows; projection
retains the three rows of the lifted root. Complete fresh Game replay, actual
five-drop origin binding, independent SQL inclusion and canonical compiled
`BoundedReturnDag` acceptance all pass. Both removed-leaf and wrong-bag controls
reject. The declared budget is nine; actual termination remains **two moves**,
covering both remaining orders and two distinct C leaves. Weighting those two
prefixes by all legal next-bag extensions accounts for 10,080 horizon orders;
this control does **not actually play a second bag**.

The discovery prototype independently reuses that same root at budget nine
with three copied rows and no search placements. Its four actual replay edges
and complete independent acceptance pass. Budget one is too short and imports
nothing: it finishes 40 search placements with no accepted policy. One-call and
one-row controls stay UNKNOWN, with the partial copied row charged to the cap.
Rebinding a forged legal first action fails actual-prefix checking. Substituting
the exact-duration canonical checker rejects without overwriting prior receipts.

The original failed prototype acceptance omitted the `externalTarget` metadata
needed by the SQL harness. Its source, reports and logs remain retained. A fresh
second control run adds that truthful binding and passes; no checker is bypassed.

## Frozen two-bag opening experiments

`artifacts/c-two-bag-entry/roots.json` freezes actual one-drop prefixes I3, I6,
S7 and L7. Each has six current-bag pieces left and a budget of thirteen, allowing
exact C return after six or thirteen additional placements. The target is still
bag-zero membership in C. Game remains 20x10, hard drop only, no hold/lookahead,
with actual bag refill. These conditional queries are not all-seven initial
coverage. No current-bag negative certificate is reused across the longer horizon.

The unchanged native bounded SQL runner uses fresh machines, raw exact SQL,
cache power fifteen (32,768 entries), sixteen million **native work units**, and
fifty wall seconds per query, with four workers total. The retained binary and
all 22 source identities match the earlier accepted native delivery controls.

| Native query | Official result | Complete footer | Observed seconds |
|---|---|---|---:|
| I3 | UNKNOWN, wall cap | None | 50.01 |
| I6 | UNKNOWN, work exhausted | 16m work / 4,184,200 placements / zero rows | 30.62 |
| S7 | UNKNOWN, wall cap | None | 50.01 |
| L7 | UNKNOWN, wall cap | None | 50.01 |

Missing footer counters remain unavailable; those runs are not counted as
completed work budgets or losing states. The cohort takes 50.07 seconds.
Timed driver-command RSS is 41.72–42.20 MiB, a component observation only.

The separately identified host prototype is retained as `search.mjs`, inputs
and controller under the same artifact directory. It imports eligible exact
suffixes from the checked 962-table / 9,259-fact bank with nonnegative rank slack.
Its memo key includes complete board, actual bag and remaining horizon. It
checks early C membership only below the root, before subsequent draws. Each
selected move still precedes all future environment choices.

Each query uses fifteen million search placements, 32,768 memo entries, 65,536
combined positive rows and fifty wall seconds. The one-million-call reserve
covers potential projected-row replay below the sixteen-million-call command
ceiling. Two workers overlap the default suite's at-most-two workers, retaining
four actual Game workers total. All four complete their 15m search budgets and
remain UNKNOWN; the batch uses **60 million placements** in 45.74 seconds.
I3/I6/S7 have no bank hits or emitted rows. L7 has three bank hits and 52 rows,
**all copied from existing sources**: there is no newly discovered component
or accepted root. No bank or checkpoint is changed.

Per-query observed RSS is 124.45/126.20/124.84/**224.44 MiB** for I3/I6/S7/L7.
The adverse L7 observation is retained without attributing its cause. Native
ticks and host placements are different work units, parameters and concurrency
differ, and no equal-certificate speed or memory improvement is established.
The native runner is not replaced by this prototype.

## Audit, gates and next obligation

An exact inventory of the fixed positive bank finds counts by remaining rank
one through six of 4,132 / 3,932 / 1,017 / 163 / 14 / 1, and **zero rank-seven
facts**. The legacy index explicitly excludes rank seven, so that index count
alone cannot decide eligibility of full-bag source roots. The subsequent
[source audit](PREDECESSOR-BANK.md) checks all 730 rank-seven source roots and
finds none eligible for C. This is a guidance gap at the next bag boundary,
not a proof that no full-bag return exists. A target-directed predecessor
expansion or a different candidate is a better next experiment than repeatedly raising these depth-first
budgets. Any newly generated predecessor policy needs full actual successor,
admission, exact-target and canonical checks before bank inclusion.

The new abstract store gate, old exact-store gate, concrete budget controls,
origin/checker rejection controls and complete default `make test` suite pass.
Default coverage retains ordinary 114-law checking, negative/mutation controls,
Game, solid/potential, complete-bag/parallel, bounded-return and budget checks.
No new public Bend law, literal proof term or kernel verdict is introduced.
Native integration, kernel, external/GPU and root Cargo/merge gates are not rerun:
native/adapter/Game/proof sources and pins are unchanged. `RULES.md` and
`PERFORMANCE.md` need no edit because no rule or validated optimization changes.
Formal host/codec/backend correspondence, hard memory bounds, complete initial
entry, certified safe-family closure and infinite play remain open.

The target remains `c4261122…`, positive bank `f53a5954…`, and selected boundary
checkpoint `7d79aba4…`; their complete identities are checked in the final audit.
`artifacts/c-two-bag-entry/audit.json` SHA-256:
`bb2f52f247a9b9353b1e9aa04ff130670aaa993f434ff922c18fd00fc05d6b07`.
Its `files-manifest.json` covers 140 files / 207,750 bytes, SHA-256
`fd1bee38660548f764f1e6d711e0df377255c8f5686e4a40faa3f3e2d81f3594`.
Store source SHA-256:
`f7ee0e086ccad1212cc7702dc28ad8156e9463811a46abd12774f0deccac8c1b`.
Raw reports, controls, failed drafts and generated tables stay ignored; only
the reusable store, its abstract gate and maintained documentation are committed.
