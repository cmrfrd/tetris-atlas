# Bounded suffix-plan storage and a fresh corpus exclusion

The new disk plan store enforces a combined generated/imported row cap, and
compared searches reproduce their earlier certificates and Game-call counts.
Explicit runtime collection reduces the observed allocation peaks on the tested
requests. These are separate results: disk storage alone does not establish a
process-memory bound.

The expanded 1,659,944-state corpus also has **no nonempty closed subset** after
complete independent all-move replay and rank-witness checking. Seven refined
search retries remain UNKNOWN. The separate checkpoint remains **725 READY /
984,699 NEEDS**, with empty selected closure and no infinite-play witness.

## Plan records, references and resource exhaustion

`research/disk-suffix-plans.mjs` replaces nested producer plans with numeric
references and fixed 104-byte disk records. It is runtime IO outside every Bend
proof closure. Game remains the unchanged 20x10 hard-drop core; no hold, preview,
future-piece knowledge or alternate transition model is introduced.

One query has at most 65,536 generated plus imported positive rows. Every
provisional generated row counts, including successful subgames explored on an
ultimately failed branch. Imported rows are charged during root projection.
Exhaustion throws `PlanLimit` / `POSITIVE_ROW_CAP_UNKNOWN`; it never establishes
loss or a completed root. The memo retains numbers, rather than nested child
plans. Projection keeps at most 65,536 full-state/rank keys and eight cached
source file descriptors; source tables are hashed in streaming blocks.

The tagged spool has eleven full U32 state words, a rank, seven moves and seven
references. Zero denotes a terminal edge. Generated IDs are at most 65,536;
a high-bit tag instead encodes a source-table ordinal and row. These are
**not certificate IDs**. The public store accepts at most 4,096 sources of at
most 65,536 physical rows each. Projection checks source identity, postorder
references and decreasing ranks, deduplicates complete state/rank pairs, and
streams an ordinary root-reachable DAG with relocated references.

Both generated and projected files are individually at most 6.5 MiB. Their
existence does not establish a certificate: a capped projection can leave an
unaccepted partial file. Require the positive report, its digests and complete
actual/SQL/canonical checks. Existing output files are never overwritten. This
bounds this stored data; it does not bound the JS VM, SQLite or total process RSS.

From the worktree root, run the abstract storage/reference controls with:

```sh
make -C proofs-bend test-disk-suffix-plans \
  DISK_PLANS_OUT=../artifacts/fresh-disk-plan-controls
```

The gate tests shared suffix projection, source digests, invalid references,
decreasing ranks, append and combined caps, charging unused provisional rows,
and preservation of completed output. Its dummy rows are not claimed Tetris
transitions. Separate actual-Game controls recheck the known exhausted empty
root: 76 Game calls, 4,535 rows and byte-identical certificate, complete replay/
SQL/canonical acceptance and both full rejection controls. One-row and one-call
requests return UNKNOWN. The final guarded store also reproduces the accepted
3,049-row comparison certificate in exactly 4,420,764 calls.

## Memory observations and the rejected explanation

Replacing nested plans with disk records alone is insufficient. One disk-only
comparison still reaches 1,675.41 MiB RSS. An explicit `Bun.gc(true)` call every
65,536 Game calls substantially changes observed peaks. A control using the
older nested-plan producer with the same collection schedule is also small.
Thus the earlier peak cannot be attributed solely to retained nested plans.
The new store's useful additional property is its explicit positive-data cap.

All rows below use the same request, 4,420,764 calls and identical certificate:

| Producer variant | Measured command RSS, MiB |
|---|---:|
| Earlier nested plans, original cohort | 454.33 |
| Disk plans, no collection checkpoints | 1,675.41 |
| Earlier nested plans, collection checkpoints | 168.59 |
| Disk plans, collection checkpoints | 173.67 |
| Final rank-guarded disk store, collection checkpoints | 170.50 |

The other retained comparison request also reproduces its certificate and
4,453,945 calls, measuring 181.66 MiB with disk plans and collection. Runs are
unpaired and have differing concurrent activity. These measurements establish
neither a universal throughput improvement nor a hard/aggregate memory bound.
The original high peaks and disk-only regression remain recorded. Collection
changes runtime allocation behavior, not Game decisions or certificate rules.

## Root-reachable hint index and seven unresolved retries

The next index includes all 725 accepted source roots and only rows structurally
reachable from them. It indexes 1,489,877 exact rank-one-through-six states from
2,113,200 reachable nonroot rows; the original physical tables contain 2,198,903
rows. The previously offending unused source 132 / row 1071 is absent.
A separate decoder checks every indexed row's source identity/reachability and
complete union coverage. This is still an **untrusted hint index**, not a new
universal source/backend proof or permission to skip full candidate checks.

Its four-MiB prefilter passes independent coverage of every indexed member and
10,000 finite differential cases, with 22 false positives. Every possible hit
still executes exact SQL. The exact boundary target and its existing filter are
unchanged. The known-empty-root control passes full checks against this index
with the same 76 calls / 4,535-row certificate.

Three workers retry the seven remaining roots with sixteen-million-call,
fifty-wall-second, 32,768-memo-entry and 65,536-positive-row limits. Five finish
at the work cap; two hit the wall limit. All seven remain UNKNOWN. Completed
reports account for 80,000,000 calls; the two partial snapshots retain at least
30,474,240 more. No candidate or checkpoint is promoted. The five completed
search commands measure 164.72–172.45 MiB RSS; the two killed workers have no
completed time-tool RSS footer. Do not treat the completed range as a whole-
cohort peak. All retained spools stay within their explicit size cap.

The first index audit was stopped after detecting repeated unindexed full scans;
a single sorted-pass audit subsequently passes. A final-control log-name
collision refuses reuse before changing old output; validation resumes with
fresh names. Failed/interrupted attempts and earlier source versions are kept.

## Fresh all-move check of the expanded family

`artifacts/pooled-closure-suffix/universe.json` freezes old U and all seven newly
accepted program tables. It retains every old ID and adds exactly 8,439 complete
states, for **1,659,944** total. Initial bag 127 remains explicit at ID 719;
exhausted-bag roots remain distinct. The node cap stays two million.

Four workers enumerate **145,941,840 actual Game moves**, retaining **3,090,175**
within-corpus alternatives across 811 chunks. Three independent replay workers
regenerate every move and match every complete successor set. A fresh disk
closure and separate raw-import/available-piece/earlier-rank audit exclude every
nonempty closed subset of this particular corpus. Old exclusions are not reused
as new negative facts. The result also covers different move selections and
history-dependent strategies confined to this exact family.

This forces leaving this candidate family; it is not loss in unrestricted
Tetris. A subsequent fresh interface check in
[BOUNDARY-INTERFACE.md](BOUNDARY-INTERFACE.md) also excludes every nonempty
closed subset of the 2,645,799-state union with all 986,580 external boundary
candidates. That result uses new complete replay and an independently complete
six-piece projection; it does not transfer the older exclusion unchecked. Neither
result supplies a new literal Bend proof term or kernel verdict.

Expansion command RSS is 76.45–118.13 MiB; independent replay is 64.25–175.02 MiB.
SQLite uses eight-MiB caches, no mmap and disk temporary storage. Chunks remain
at most 2,048 source states / eight MiB, with sixteen chunks per worker wave and
fifty-wall-second worker limits. These are component measurements and configured
resources, not a hard process or pipeline bound.

The current 725-program checkpoint retains SHA
`31032cf0595fef3b603fcd0be423c13c9c9c7c226b551b0ce69aa71900cbd894`.
The frozen boundary target and complete initial two-bag entry remain unchanged.
Game SHA remains `ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`;
the compiled Game remains `b1c0fbcfeea9985b67091efa47296fe76f98022d72742b74521595ac3a702d07`.

## Evidence and remaining proof obligations

The final disk-store source is SHA
`043e4b8348e7cc95da450aa5bbfc75f7e29eebbe5319206b4819c73600f22833`.
Artifacts under `disk-suffix`, `rooted-suffix-bank`, `rooted-suffix-search` and
`pooled-closure-suffix` retain controls, source versions, requests, outputs,
completed/partial reports and audits. The root-reachable index has SQL SHA
`c23b193a20e46a4303e4cf7731056f29f3f3d1fd99d60f92a145990ea0b4ac4b`;
the expanded corpus SQL has SHA
`08181b35b65665017122997bde3655b79bbef364f559f9da3d66b762d60c6ffe`.

The storage gate, final actual known-root controls, equal-certificate comparisons,
complete index/member-filter checks, full expanded-corpus replay/exclusion and
final audits pass. The seven new search attempts remain unresolved. No Game,
public law/proof, native producer or toolchain pin changes are made. Prior
ordinary 114-law/default and native regression evidence applies without rerun;
ordinary limits remain ten CPU / sixty wall seconds. No dependency is installed.
Optional kernel/external/GPU/root workspace/merge gates remain unrun.

Next work needs further intermediate responses or a different candidate family;
changing moves inside the checked corpus cannot suffice. A certified nonempty
closed policy plus guaranteed entry from actual init, formal file/codec/backend
bridges and a hard memory guarantee remain open. The full survival goal is active.

Retained coverage report SHA is
`fb22dbc2d87323047a5bcb4cf75ebd82afec845b96af164b7d95ecc7db1c71d5`;
the expanded-corpus exclusion report is
`3293b6e2c05a593a29a18f7de2e60b0a45d3dcd9ab86f8debeec78969c2a914a`.
Final disk controls have SHA
`3bb9b4fff5ace171c9aa5e58ad160ce3f59e91541abe0b13b113ccac8be87356`.

| Artifact stage | Files / bytes | Manifest SHA-256 |
|---|---:|---|
| `disk-suffix` | 171 / 4,025,258 | `245d2c69d07b401b62e4056f2939f7b308c76db554a628622b78043821e2706e` |
| `rooted-suffix-bank` | 23 / 97,862,623 | `65bb35435a93e4519f5731f399c1aef5069a7da93c47afd1adb51b63fe0f9723` |
| `rooted-suffix-search` | 61 / 1,358,857 | `41e04d11cfef61698b6a26682bbf673b9950647e66a004178f6d5d9dae4e90d5` |
| `pooled-closure-suffix` | 2,511 / 484,316,923 | `896fc90a667000725976c8d81c283ca1b796f8498a0e558ecb2579e44e2548e2` |
