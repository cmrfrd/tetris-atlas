# Checked repair of the complete two-bag entry

A new online two-response repair detaches the specific queried UNKNOWN board
from the complete initial two-bag strategy. All **25,401,600 ordered bag pairs**
remain covered, with exactly four initial pair histories changed. The resulting
frontier has 879,133 boards, one fewer than the preserved original entry.
Its separate continuation worklist has **111 checked finite programs** and
956,633 unexpanded states. There is still no certified closed safe set or
infinite-play witness.

[BANK-CLOSURE.md](BANK-CLOSURE.md) records the next reuse checkpoint: 699 checked
programs across all five phases, preserving this entry and all earlier programs.
Its selected cyclic region still has uncovered exits and supplies no closed set.

## Keep the target and actual game fixed

The starting evidence is [STRICT-TWO-BAG-ENTRY.md](STRICT-TWO-BAG-ENTRY.md) and
the latest 110-program checkpoint in [COMPACT-CLOSURE.md](COMPACT-CLOSURE.md).
The endpoint family remains exhausted bag, height at most eight, and each fixed
five-column half with at most forty cells and deficit at most twenty. All
intermediate moves use the unchanged twenty-row hard-drop Game, no hold or
lookahead and actual bag consumption/refill. No state is declared losing or
excluded from admission.

The old UNKNOWN key `037ffc3d0c7f7f1f0f01` has one selected incoming second-bag
parent, whose start has first-bag weight two. Actual all-order replay finds it
after exactly `IJTLSOZ` and `JITLSOZ` from that parent. These two component orders
therefore account for four initial ordered bag pairs under the original policy.
Most other frontier states remain unqueried; this is not a bound on all missing
continuations.

Eight distinct target-valid alternatives to the final Z placement all exhaust
fresh seven-placement / 16m-tick continuation searches. Those results remain
UNKNOWN. A second experiment enumerates actual O-then-Z tails from the preceding
two-piece state. After deduplication and omitting those already queried endpoints,
it has 84 distinct target endpoints from 1,440 placement-pair trials. The 32
lowest host-score endpoints receive fresh queries; six accept and 26 exhaust.
The remaining 52 are unqueried, never classified losing.

Both batches use four workers, fresh power-sixteen caches, eight-MiB emitted
caps, depth seven, height eight, bounded termination and 16m ticks per query.
Component commands have sixty-wall-second caps, one native thread and GPU off.
Each positive passes canonical compiled Bend, strict actual all-row replay,
complete endpoint census and independent enumeration of all 5,040 next-bag
orders. All six positives are retained; only one is selected here.

Selection prefers an endpoint already in the original parent set, then in the
initial frontier, then fewer new successor states, more already-READY children,
fewer endpoints, lower host score and lower move codes. The selected endpoint is
`031f3c3d3c7f7f7f0f01`, already in both the original parent set and initial frontier.
Its checked continuation has 1,305 distinct endpoints, 1,296 new to the worklist.
This fixed offline choice does not select a response using a future draw order.

## Append a small online repair, then independently compare it

The original parent table has 4,624 rows. All original bytes remain unchanged;
the repair appends eight rows. At the relevant two-piece state, the O move
changes from code 5 to 6. Its new child responds to the remaining Z with code 14
instead of the old path's code 11. The alternative branch where Z is drawn first
is retained. Updated references propagate to a new root; unused original rows
remain present and must still pass replay.

All new rows/root pass unchanged canonical compiled Bend, strict endpoint replay
and complete root-reachable census. Independent paired actual Game replay uses
a separate frame decoder and checks all 5,040 orders. Exactly the two stated
histories change, every unrelated move sequence is identical, and all three
already-READY children of this parent remain represented. The parent endpoint
set shrinks from 1,954 to 1,953: its only removed endpoint is the old UNKNOWN,
and no new endpoint is added to that parent set. The replacement endpoint's
continuation is independently checked too.

The state before the repaired O has remaining bag O/Z. The O response is chosen
when O is current; the following response is made when Z is current. The other
available current-piece branch is retained. Knowledge of the remaining bag is
allowed; no future preview or complete permutation chooses an earlier move.

## Complete entry and worklist reconstruction

`artifacts/compact-entry-repair/entry/frontier.sqlite`, SHA-256
`f7e4bcec366a34182262c1c1a6e1448bc1434b5fba560a0eef77f4a3388b00f3`,
is a separate compact copy. It has the same 1,638 continuation starts and weights,
879,133 complete second-boundary states and 1,653,600 exact edges. Only the one
parent's selected program changes. The first-bag program, actual init bag127 and
every starting state stay unchanged. The old source database and policy remain
available.

Fresh canonical pure Bend accepts the actual first-bag entry against the explicit
Atlas of all 1,638 starts. Removing a reached target or replacing target bags
with 127 rejects. Three separate runtime checks execute concurrently, each with
a sixty-wall-second cap; all pass in 53.75 observed seconds. These runtime checks
are distinct from the unchanged ten-CPU/sixty-wall ordinary proof gate.

The independent delivery audit rebinds every source report/table/acceptance/census
and all-order receipt for all 1,638 components. The 1,637 unchanged components
reuse their byte-identical replay evidence; this turn does not claim to replay
their eight million component order cases again. The changed parent has fresh
all-order replay. Complete SQL reconstruction of every component endpoint set,
state, edge and program field matches the entire new entry in both directions.
All first-boundary roots/weights match the unchanged initial entry exactly.

`artifacts/compact-entry-repair/checkpoint/work.sqlite`, SHA-256
`de0b4079d6f22f2ae996a3a3402120b8e020e8eb20c10c56911bbfb3920d899d`,
is the separate 62,242,816-byte continuation worklist. All 110 earlier programs
remain; the selected continuation is added. Within that continuation worklist,
the detached state had no macro-edge into/out of it and was pending solely as
an original entry endpoint. Its incoming second-bag edge belonged to the separate
entry graph and is removed by the checked parent repair.
All historical attempts, including its UNKNOWN results, remain in the ledger.
The four conditional child programs from the earlier experiment stay preserved
outside the boundary worklist.

| Cell phase | READY | NEEDS |
|---|---:|---:|
| 6 | 80 | 879,053 |
| 4 | 31 | 64,478 |
| 2 | 0 | 13,102 |

Total: **956,744 states, 111 READY / 956,633 NEEDS, 102,473 edges**. The worklist
has zero current UNKNOWN labels because the policy no longer reaches that
particular queried board. This does not settle the old root, erase exhausted
queries, establish closure or resolve any unexpanded state. Admission has no
exclusions; if a later selected program reaches it again, it is an open obligation.

Independent reconstruction preserves every old state except the explicitly
detached board, makes exactly the new READY promotion, and adds the complete
1,305-edge / 1,296-new-state union. Both SQL set directions and all old query rows
match. Disk-backed reachability from the entire new initial frontier covers every
represented state in three rounds. Compiled codec pack/decode/wire reconstruction
checks every new endpoint record against the exact complete-state census bytes.
The final audit also rebinds every source/table/receipt and independently matches
all 111 currently selected programs' endpoint sets, the complete macro-edge set
and the whole state union from their censuses. This adds current witness-file
checks to preservation of the earlier database snapshot.

## Controls, diagnostics, resources and remaining obligations

A fresh check of the old parent still passes canonical Bend and the unchanged
strict target. The stronger repair comparison rejects it for still reaching the
queried board. This shows why filtering the queue alone would not implement the
claimed repair. Semantic SQL controls reject an omitted pending state, omitted
new edge and unsupported closed-set claim. The Atlas target/bag controls reject
as above; no timeout is counted as rejection.

The first Atlas launch stops before any check because a helper named `select.py`
shadows Python's standard module. Its source/log are retained, the helper becomes
`choose-candidate.py`, and its rerun leaves the selection bytes exactly unchanged.
The subsequent three Atlas cases pass. No failed attempt is promoted or omitted.

Last-Z-only probes take 4.32 observed seconds; selected O/Z probes take 17.19.
Construction takes 5.30 seconds / 58.81 MiB process peak RSS. Full independent
entry/worklist reconstruction takes 65.96 seconds / 107.44 MiB process peak RSS.
SQL uses eight-MiB connection caches and file-backed temporary storage; large
database hashes stream in one-MiB chunks. There is no new aggregate/hard pipeline
memory measurement, controlled speedup or Game throughput claim.

Sources, exact choices, exhausted probes, accepted/unselected programs, paired
histories, databases, receipts, controls and diagnostics are retained under
`artifacts/compact-entry-repair/`; `manifest.json` binds their identities.
`make test-native-return` passes again. Game/public proof/native sources and the
toolchain remain unchanged; the full ordinary suite at `191f148a` still applies
(114 public laws, 25 examples, 34 core / 72 spec mutants and 26 negatives).
Optional BendTT kernel, external lawcheck/statechart, GPU and root Cargo/merge
gates remain unrun. Root/scoped guides, RULES and BoundaryKey interfaces need no
workflow change. No dependencies were added.

This is compiled-Bend/host computational evidence; universal file-decoder/backend
and formal Rust correspondence remain open. Later phases and non-losing closure
remain unestablished. The complete finite entry is retained and improved, but
the infinite-play goal still needs a certified closed set with guaranteed entry.
