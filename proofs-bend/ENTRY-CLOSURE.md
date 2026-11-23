# Complete alternative coverage after the new entry return

The enlarged **1,662,252-state** corpus contains no nonempty closed subset,
after fresh complete actual-Game replay and an independent ranked-exclusion
audit. This covers alternate move choices and history-dependent strategies
confined to this exact finite family. It does not establish loss in unrestricted
Tetris. The independently checked union with the frozen boundary pool B also
has no nonempty closed subset, across **2,648,106 states**. The separate worklist
remains **726 READY / 984,698 NEEDS**; no worklist record or attempt is changed
by this experiment. Infinite play remains open.

This follows [ENTRY-RESPONSES.md](ENTRY-RESPONSES.md). Its accepted full return
remains valid, but finite return to the uncertified boundary family B does not
supply a closed safe set. New state coverage is checked here rather than
inheriting the former U3 exclusion.

## Exact corpus extension

All old 1,659,944 states and their IDs are retained. Fifteen freshly accepted
tables are added: the six earlier prefix/recovered components, six current-piece
responses, both T alternatives and the complete seven-choice program. Duplicate
states are shared using all ten full U32 columns and the actual bag word.
The corpus gains **2,308 states**, including one new bag-zero root already in B
and 2,307 new intermediate states. Actual empty init with bag 127 stays at ID 719.

The enlarged corpus has 740 source tables, including 726 complete boundary-root
sources. The independent extension check reconstructs every new source-table
state, checks the exact forward/reverse set difference, preserves old IDs and
source records, and verifies the full mask/arity census. It agrees with all
2,308 additions and all 10,088 physical new source rows. Old removal decisions
are reinstated before closure runs.

| Available-piece arity | Added states |
|---|---:|
| 1 | 828 |
| 2 | 852 |
| 3 | 431 |
| 4 | 150 |
| 5 | 40 |
| 6 | 6 |
| 7 | 1 |

The counts include exhausted bags through their effective mask 127. There is
no change to 20x10 hard drop, hold/lookahead restrictions, seven-bag semantics,
intermediate height or Game's transition relation.

## Complete all-move replay and ranked exclusion

The unchanged maintained expander evaluates every enabled piece and all forty
move codes for every state. Across 812 chunks, four workers make **146,128,560
Game calls** and retain **3,094,595 distinct within-corpus alternatives**, storing
the smallest move code for each parent/piece/child. Complete source ranges and
identities are checked; one chunk or a complete count alone is insufficient.

Three independent workers use direct constructors and separate rotation/column
loops. They regenerate all 146,128,560 calls and require exact equality of each
shard's retained alternatives, including minimum codes. All 812 shards pass.
The source/toolchain/adapter identities remain bound to the unchanged compiled
Game and existing actual-Game controls.

Disk closure imports every retained edge. Its first forty-second slice ends
PARTIAL_UNKNOWN with 40,849 active states and actual init still present. These
are provisional queue contents, not a winning candidate. A capped continuation
finishes propagation and removes all 1,662,252 states, including actual init.
The earlier partial report and logs are preserved.

Only after complete independent replay does the separate exclusion checker
accept the result. It compares every imported edge with its replayed raw record,
checks every chosen adversarial piece is available in the actual bag, and checks
that every retained response for that piece has strictly earlier removal rank.
The complete rank permutation and empty policy are checked too. This proves
forced exit from this exact corpus, not top-out after exit or unrestricted loss.

## Boundary interface

The exact six-piece projection has 115,967 full states. It is independently
checked in both directions against the entire corpus, with original IDs and
source/database identities. One scanner worker evaluates all 986,580 frozen B
roots in 241 shards / 39,443,295 Game calls. Exactly 726 roots support every
current piece; first unsupported-piece counts are O 985,179, I 669 and S 6.
A positive interface provides first moves only, not a complete return or safety.

One independent replay worker checks every shard in 39,439,923 actual Game
calls. All 726 positive boundaries are exactly the corpus's bag-zero states;
there are no additional eligible B roots. Full source SQL export, membership,
partition and descriptor checks pass.

The maintained union checker independently rechecks the six-piece projection
against full U4 and composes its prior exclusion ranks with the complete first-
response result. Each new B member receives rank 1 and its failed current piece;
its successful fresh-bag successors have six pieces remaining, so cannot be
new bag-zero B members. Old states receive their former rank plus one. The
result excludes every nonempty closed subset of **U4 union B**, comprising
1,662,252 + 986,580 - 726 = **2,648,106 exact states**. This is a fresh check;
no previous union exclusion is transferred to the extension.

The complete first-S subset contains six still-NEEDS roots. Their checked
corpus-relative failure and O/I first-response hints are retained in
`boundary-entry/s-priorities.json`. None belongs to the initial-entry frontier;
two have cell phase 4 and four phase 8. Their selected-parent incoming counts
are 3, 3, 2, 1, 1 and 1. They are constructive search priorities, not complete
suffix certificates or unrestricted losing facts. Their receipt SHA is
`aaaedc301016b210d051965e41fdfa3c55ac3c67e1fdd2eb6f039b62bb74675f`.

## Source identities, resources and remaining obligations

The universe descriptor SHA is
`1b942bf334ce0dfb85879a25a23ecca96e8d05a67a3633a99424b481fa92c442`;
the exact extension receipt is
`88105ea09604847364c17d63104bed9e948c5d5047d1f88405d70cd7202b0168`.
Complete independent alternative coverage has SHA
`cdab068068b8d48dc305217f57fce56e512c3f31b58cb61871d0e079e1c348a2`;
the separately checked corpus exclusion has SHA
`733d6d3a01491e72398fd9b4a2abc97c3cd55f122826ff130ec21aca57a9c05d`.
The source database SHA is
`f536f718f8c91dcfe771e6cb91f163cba2258ea38822eaa01263f1a636aeaaa0`.
Complete independent boundary coverage has SHA
`549c4f3943413203861b558ac291148e15562a2aab7a6a0da5dd7c52de2066db`;
the composed union exclusion is
`0d266188079f560543f410001bb8eaa72779a4351d01678d4d1db0394b8b308a`.
The final source/receipt/coverage/union/checkpoint audit passes with SHA
`bbc57403114e2d9197af3a5098ade9b5cb536157268e4782cb6f8108fd19de43`.
The 726-program checkpoint retains database SHA
`e3e479d8f47b5fec161faaa9c38d9985c397d381ab597c618aef1fd270450133`;
target B and the complete initial entry also retain their original identities.

From the worktree root, recheck the retained complete union with a fresh output:

```sh
python3 proofs-bend/research/check-boundary-union.py \
  artifacts/boundary-entry/inputs.json \
  artifacts/boundary-entry/scan/summary.json \
  artifacts/boundary-entry/checked/report.json \
  artifacts/pooled-closure-entry/exclusion.json artifacts/fresh-entry-union.json
```

Measured completed command RSS ranges are:

| Component | MiB |
|---|---:|
| Full-corpus expansion | 76.28–82.02 |
| Independent alternative replay | 65.27–173.94 |
| Boundary scan | 60.94–102.19 |
| Independent boundary replay | 55.09–61.36 |

Three full-corpus replay workers overlap one boundary scanner/replayer; the
combined actual Game-worker count never exceeds four. Expansion runs separately
with four Game workers. Concurrent SQL preparation/closure uses host resources
as well. These observations are not aggregate/hard-memory or throughput claims.

The corpus state cap is unchanged at two million and retained edges at twenty
million. Full-corpus chunks contain at most 2,048 source states; boundary chunks
contain at most 4,096 roots. Binary shards stay within eight MiB and producer
waves within sixteen chunks.
Runtime workers keep fifty-wall-second caps, SQLite eight-MiB caches, disk
temporaries and zero mmap. Closure resumes in bounded forty-second slices;
ordinary proof checks remain ten CPU / sixty wall seconds. These bound stated
data and jobs, not total process or aggregate memory.

Game, public laws/proofs, maintained producers/checkers, native adapters and pins
are unchanged from `2612841e`. Existing ordinary 114-law/default, native and
actual-Game fixture/corruption checks apply without rerun; this increment adds
fresh complete production-data replay. No new literal proof term, kernel
verdict, formal Rust/host/file/codec/backend theorem or hard-memory bound follows.
Kernel/external/GPU/root workspace/merge gates are unrun. Root guidance, RULES,
SQLite and Game performance docs need no behavioral edit.

Further work needs states and online choices outside the excluded family, or a
different invariant family. Finite return counts alone cannot establish closure.
A certified nonempty closed policy and guaranteed entry from actual empty init
remain the full objective.

Both retained stage manifests are checked file-by-file with streaming hashes:

| Stage | Files / bytes | Manifest SHA-256 |
|---|---:|---|
| `pooled-closure-entry` | 2,518 / 484,986,442 | `b19a2103a949db9ccd056971785142df21ced3a73986bdca30a47edd4cd33807` |
| `boundary-entry` | 762 / 118,855,618 | `c6ec1d0f228dd6aee2900be8a8b79581cc418a88fdb2eeaf3c3b6620c4ef4cfa` |


The subsequent [S-response experiment](S-RESPONSES.md) preserves this corpus,
its exclusion and its source checkpoint, while checking two new complete returns
in a separate 728-program copy. Its new intermediate states are outside this
checked family; the exclusion above is not applied to that extension.
