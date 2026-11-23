# Temporary merge-height comparison

Allowing temporary merged height twelve instead of eight adds **no retained
positive state or offer** for the frozen inputs of
[FIRST-BAG-FRONTIER.md](FIRST-BAG-FRONTIER.md). Parent height stays eight and
first-bag cell bounds stay unchanged. This is an experiment on that restricted
frontier, not a completeness result or a reason to restrict canonical Tetris.

The offline inverse producer's 128-KiB spreading table inserts full rows from
the low eight rows into twelve destination rows. Piece translations can extend
through row eleven; subtraction must leave every parent column at most 255.
Actual forward Game draw/play still decides offer admission. Full rows above
row seven are omitted because a parent of height eight has no cells there and
one tetromino spans fewer than ten columns. The game core itself is unchanged.

## Controlled results

The mode-eight rank-one control reproduces the original table and all work
counters. Mode twelve reproduces all 89,319 raw rank-one offer tuples in both
SQL directions, using the same 535,285 actual Game calls. Both materializations
hit the same positive-row cap; no cap is raised. A separate mode-eight mask-three
control reproduces its original full table and work counters too.

The higher-rank cohort holds every original lower-rank catalog fixed. Four
actual Game workers run at most, including any checks. All 120 mask tasks are
accounted for: 119 producer commands complete, with 114 byte-identical positive
tables and five byte-identical empty outputs; the same rank-seven mask remains
UNKNOWN because four required child masks are absent. Complete SQL comparisons
find zero added/missing offer keys and zero changed moves, source references,
child references or line counts across all 119 commands. Identical table bytes
reuse only their old independently checked data acceptance; no fresh all-row
replay is claimed for a renamed report or unchanged table.

The cohort uses 60,452,705 actual Game calls, equal to the old producer total,
and 122.82 observed wall seconds. Cap reasons also agree: 105 none, six positive
row caps, four combined offer/row caps and four offer caps. The unchanged limits
are sixteen million calls, fifty wall seconds, 65,536 generated/imported positive
rows including partial/unused data, 262,144 offers, 64 million geometric proposals,
eight source FDs and an eight-MiB SQL cache with no mmap and file temp storage.
Observed producer RSS spans 79,691,776–113,278,976 bytes. These measurements do
not establish a speedup or hard aggregate memory bound.

A separate finite control checks all 65,536 spreading-table entries against an
independent destination-index specification. It also replays one S placement on
a raw height-eight board: columns `[0,0,128,128,128,128,128,128,128,128]`, mask four,
R0 at column zero. The temporary merge reaches height nine, clears row seven
and leaves `[0,128,128,0,0,0,0,0,0,0]`, bag zero. This proves the broader branch
is exercised by a real Game transition. The floating parent has no claimed
initial reachability and is outside the chosen phase-eight terminal family.

## Better next use of retained data

The capped rank-two/three runs retain **179,734 complete offer groups** that
were never materialized into their original tables. This count describes raw
groups, not accepted new facts; exactly 100 already occur in the old census.
The independent inventory binds their source databases/reports and counts the
exact SQL difference from emitted roots. Recover these completed groups in
separate bounded shards before increasing inverse height or work limits. Each
shard must bind every source edge, charge all dependencies to the positive-row
cap and pass the full independent all-row actual/SQL/exact/leaf controls.

[TAIL-PREDECESSORS.md](TAIL-PREDECESSORS.md) subsequently completes that bounded
recovery with fresh all-row checks and exact union accounting. The inventory
above describes the unaccepted candidates at the end of this height experiment.

## Evidence and unchanged obligations

Ignored `artifacts/c-merged-height/` retains both producer variants, wrappers,
control and cohort reports, all output bytes and logs, `geometry-control.json`,
`paired-report.json`, complete SQL `audit.py`/`audit.json`, and the capped-group
inventory. The cohort audit SHA-256 is recorded in that report's source binding;
its paired report digest is
`ef4047c326b25ea21daac3ace0edb149356f62c582ad6ff88ee5e60373b6ffa4`.
The final 506-file manifest covers 1,302,902,963 bytes, SHA-256
`0c9ef943185d1c998be6378f5d47c91d97acf47f175777f4c8abf8eaeeb9d0a5`.
No candidate producer is promoted and no new source is admitted to either bank.

Game, proofs, target C, selected checkpoint, native/vendor/adapter files and pins
remain fixed. The final default gate on `f090f59a` remains applicable to unchanged
code: 115 general/29 example laws, 34 core/78 specification mutations and 26
negative controls. It is not repeated for this documentation-only experiment.
Kernel/native/external/GPU/root Cargo and merge gates are not run. RULES,
PERFORMANCE and the root guide need no edit because no rule/runtime/public
workflow changes. All-seven initial entry, safe closure and infinite play remain
open; the T24/T27 finite returns are preserved.
