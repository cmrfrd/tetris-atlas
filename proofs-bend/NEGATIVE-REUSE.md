# Reuse checked obstructions before scheduling search

The retained change is **whole-root batch planning**. A prechecked exact-C,
current-bag obstruction with the identical actual origin can be omitted before
workers start. In the fixed L7 workload this skips L7/J0 and avoids exactly
**1,879,208 Game calls**. The other 62 requests use the byte-identical baseline
producer and reproduce its outputs. The public planner emits that same dispatch
list and its semantic controls pass.

Adding raw or filtered negative lookups inside the transition search is rejected
for this workload. Filtered ABBA cohorts average 75.08 seconds versus 74.13 for
baseline, with higher observed peak RSS. No runtime speedup is promoted. The
positive bank remains 941 sources / 9,085 facts; no new complete initial-piece
response, certified safe family or infinite-play result is established.

## Frozen contract and negative lookup controls

The inputs are the same 63 actually attempted L7 C5 requests from
[C-L-RESPONSES.md](C-L-RESPONSES.md). Each has four million Game calls and fifty
wall seconds, with four total Game workers including acceptance within their
slots. The baseline producer SHA is `d8e421c1…`; Game, engine, C, positive sources,
request order, 32,768-entry memo and 65,536 combined-positive-row cap are fixed.
All positives receive fresh actual-prefix, full row/order, exact SQL and compiled
Bend acceptance plus both full leaf-removal/wrong-bag controls.

The prototype binds the 49,744-state negative index from
[RETURN-OBSTRUCTION.md](RETURN-OBSTRUCTION.md), its complete index/disjointness
receipt and both independently checked source certificates. Reuse requires the
same engine, exact target descriptor/database, positive index and current-bag
horizon. Eleven complete U32 words are hashed into a fixed two-MiB/four-position
prefilter; every possible hit still executes exact 44-byte SQL lookup. A successful
positive hint is checked first. Negative hits remain search hints; producer
failures are not new negative certificates.

The loader/filter controls cover every one of the 49,744 negative members,
49,744 full-word high-bit mutations, 10,000 deterministic nonmembers and 64
nonmembers forced through an all-ones filter. Malformed key sizes/ranks/masks
reject before SQL. Wrong target/horizon/positive-index/engine contexts and corrupt
filter payloads reject. The observed filter has no member misses. These are
finite data/loader controls, not a general Bloom-filter or backend theorem.

A four-request pilot preserves raw/filter status, work, certificate and
provisional-spool bytes. Its unpaired baseline/raw/filtered elapsed observations
are 6.06/7.35/5.81 seconds. Raw SQL is not advanced from that pilot; filtered lookup
receives the larger fixed-cohort comparison below.

## Fixed 63-query ABBA comparison

Each cohort processes the same 63 requests rather than skipping alternatives
when another request succeeds. Each has three accepted policies, 60 UNKNOWNs
and nine work caps. Winning tables are byte-identical across modes. Repeated
cohorts within each mode also reproduce work, statuses and provisional spools.

| Cohort | Mode | Seconds | Game calls | Negative hits | Query peak RSS range, MiB |
|---|---|---:|---:|---:|---:|
| A1 | Baseline | 75.57 | 162,149,893 | 0 | 58.61–124.64 |
| B1 | Filtered lookup | 76.10 | 160,258,685 | 344 | 53.86–140.92 |
| B2 | Filtered lookup | 74.06 | 160,258,685 | 344 | 53.05–137.17 |
| A2 | Baseline | 72.70 | 162,149,893 | 0 | 58.91–123.39 |

The filtered mean is 1.27% slower, and ranges overlap. Its reduction of 1,891,208
Game calls does not establish greater throughput. The extra per-probe work and
observed higher RSS are retained as rejected evidence; no cause or universal
regression is inferred from this one workload. The retained baseline producer is
unchanged.

## Keep scheduling separate from the transition loop

Most saved calls belong to the already checked L7/J0 root, request 17. A separate
plan removes that root only after matching the original complete state, actual
prefix, target, horizon and source replay receipt. It leaves the other 62 requests
queued. Those run through the unchanged baseline producer, without a negative
reader or filter in each search worker.

This one unpaired C1 cohort uses **160,270,685 calls** in 71.51 seconds. Every
remaining request reproduces its baseline status, work, winning table and
provisional spool; three policies pass full 120-order acceptance again. The nine
work caps remain. Peak query RSS ranges from 58.77 to 127.47 MiB. The deterministic
work saving is established; this single cohort is not a runtime-speedup result.
Its original controller summary retained an inherited ABBA/fixed-63 description;
`offline-cohort/plan-binding.json` binds the actual 62-job coverage and corrects
that scope. Raw evidence and the executed controller version are preserved.

An offline scan also finds 14 matching queued request occurrences and two global
parent occurrences. Fresh actual Game replay binds all of their prefixes to the
previously checked negative rows in 45 calls, and a forged legal prefix rejects
in three more calls. These occurrences represent 11 full states and 15 distinct
prefixes, not sixteen new negative states. Different-history/internal-row matches
are retained research evidence, not silently discarded by the public planner.

## Reusable whole-root planner

From the repository root:

```sh
python3 proofs-bend/research/plan-return-obstruction.py \
  JOBS.json SOURCES.json NEW_PLAN.json
```

Use a separate fifty-wall-second limit. No Game transitions are executed by this
planner. It is an untrusted search scheduler which reuses prior replay receipts,
**not a replacement for the independent obstruction verifier**.

`JOBS.json` has format `current-bag-obstruction-batch-v1`, horizon
`current-bag-exact`, engine/target identities and `roots` containing unique integer
`id`, eleven-word `start` and actual `prefix` piece/move pairs. `SOURCES.json` has
format `checked-whole-root-obstruction-sources-v1` and `sources` containing paths
for `request`, `report` and `receipt` from prior independent whole-root checks.
The optional gate below generates small complete `plan-jobs.json` and
`plan-sources.json` examples.

The planner binds current Game/verifier revisions, target bytes, source
request/report/receipt/certificate identities and the exact whole root. Its
origin key includes both full state and complete prefix. Another prefix stays
queued, even if it claims the same board; internal-row reuse needs a fresh origin
and appropriate certificate acceptance. Changed targets or longer horizons reject.
Inputs are capped at one MiB, lists at 4,096 entries and total source certificate
bytes at 64 MiB; files are hashed in 64-KiB chunks. These data caps do not prove
hard process memory bounds. The real public-plan command observes 20.56 MiB RSS.

The public planner reproduces the tested 62-run/one-skip split. The extended gate
passes known-root reuse, changed-prefix queuing, changed-target and later-horizon
rejection, and completed-output preservation:

```sh
make -C proofs-bend test-return-obstruction \
  OBSTRUCTION_OUT=../artifacts/obstruction-plan-check-new
```

## Evidence and remaining work

All inputs, loader/filter source versions, raw/pilot/ABBA/C1 reports, full
acceptance receipts and rejected prototypes remain under
`artifacts/c-negative-search/`. The final `audit.json` binds the exact comparisons,
all positive controls, repeated outputs, origin bindings, public/private plan
equality and final semantic gate. Both banks, C and the selected 730-program
boundary checkpoint remain unchanged. Earlier UNKNOWNs are preserved.

Game, public Bend laws/proofs, native SQLite/vendor, pins and the default test
suite are unchanged. The focused extended obstruction gate passes; the full
default suite was last passed for the previous obstruction change and is not
repeated for this planner-only addition. Native, kernel, external/GPU, root Cargo
and merge gates are not repeated. `RULES.md` needs no edit. Formal Bend/kernel
negative-checker soundness, host/backend correspondence, hard total-memory
bounds, certified safe closure and full initial entry remain open.

Next use checked whole-root skips to spend work on unresolved openings and
continuations. The rejected hot-path lookup is not a default optimization.
Neither a current-bag exclusion nor a scheduling improvement establishes
infinite play.

The 1,778-file local manifest records 7,775,757 bytes at
`artifacts/c-negative-search/manifest.json`, SHA-256
`4acc1e22f76d04557ed8aa54fd0e6dfaaba77d1b7b88235248fbea0a47e19a4a`.
The final audit SHA-256 is
`0f54f412cbecfcf0d38627dd06f8f2598d1d9fbedb154b813eb6f620c4ca2b12`.
