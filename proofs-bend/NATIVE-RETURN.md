# Native return search and two-bag entry

The active goal is still an all-order online return to a **certified safe
family**, starting from the empty 20x10 game. It is not achieved. This increment
establishes a larger finite entry result and reduces the producer's working
memory; it does not certify infinite play.

The newer solid-target result in `SOLID-ENTRY.md` strengthens finite entry:
a revised initial policy reaches 1,133 checked starts and covers every ordered
two-bag pair, ending exhausted, hole-free and height at most six. Its initial
Atlas and every required continuation pass compiled pure Bend checking. The
earlier general-height result below retains its original source identities.

## Accepted finite entry

The existing first-bag strategy covers all 5,040 orders and reaches 1,638 distinct
exhausted-board states at height <=3. Every one of those states now has an
independently replayed seven-piece online continuation ending exhausted at
height <=6. The composed strategy therefore covers **25,401,600 ordered pairs
of bags** from the actual empty game.

At the boundary, choose the continuation using only the actual board and mask.
Its moves branch on each current piece before the next draw is known. No future
permutation is supplied. The height bound is an **endpoint condition**;
intermediate play uses the unchanged canonical 20-row game.

`compose-return-entry.mjs` replays the complete first-bag strategy, collects its
exact complete-state endpoints, rechecks all supplied continuation certificates
and their exported leaves, and verifies that none of those endpoints is missing
a continuation. It prefers a smaller endpoint height when several accepted
programs cover the same start. Its manifest is
`artifacts/native-return/two-bag-entry.json`, with status `ACCEPTED_FINITE_ENTRY`,
zero missing states and coverage `25401600`. This status is a finite entry
status, never an Atlas/closure verdict.

The searches retained these outcomes:

| Target / starts | Machine-tick budget per start | Accepted | UNKNOWN |
|---|---:|---:|---:|
| Height <=4, all 1,638 starts | 2,000,000 | 0 | 1,638 |
| Height <=4, first 64 starts | 8,000,000 | 6 | 58 |
| Height <=5, first 64 starts | 8,000,000 | 47 | 17 |
| Height <=6, all 1,638 starts | 8,000,000 | 1,475 | 163 |
| Height <=6, retry those 163 | 32,000,000 | 147 | 16 |
| Height <=6, retry those 16 | 128,000,000 | 14 | 2 |
| Height <=6, retry those 2 | 512,000,000 | 2 | 0 |

All accepted programs were checked by streamed replay and the compiled pure
Bend `Return.check`. Generic return-checker soundness and the nonempty refill
bridge are ordinary Bend theorems. The generated large programs, JSON decoders,
composition manifest and compiler backends are not a literal two-bag theorem
in `PROOF.bend` or a BendTT kernel result. This remains computational certificate
acceptance under the documented toolchain/decoder boundary.

## The next frontier is large

The selected continuations yield 8,255,520 physical endpoint records, with
**801,149 distinct complete states**. All have exhausted masks. Their cell counts
are 6 modulo 10, as required after fourteen placements:

| Cells | Unique boards |
|---|---:|
| 6 | 4,286 |
| 16 | 126,633 |
| 26 | 323,000 |
| 36 | 267,948 |
| 46 | 79,282 |

The candidate census is an exact on-disk SQLite table keyed by all eleven words
(44 bytes), without hash-only identity or an unproved packed-board quotient.
The database occupies 44,314,624 bytes. `return-frontier.py` streams 4,096 leaf
records at a time, uses an 8 MiB SQLite page cache, checks source digests,
normalization, height, bag exhaustion and the cell residue, and leaves incomplete
construction under a `.partial` name. Its input manifest is bounded and held in
memory; it does not retain the full leaf set or full unique-board set there.
One measured construction used 38,191,104 bytes RSS (about 36.4 MiB).

The database is a **candidate endpoint census**, not a safe-set certificate.
Safety after arrival remains unproved. Expanding every next bag as another tree
would require billions of decision rows. This measured growth makes shared
state/rank obligations and joint policy/family refinement the next useful work.

At bag boundaries, occupied cells shift by eight modulo ten per bag. A same-board
return therefore needs a number of bags divisible by five. A one-bag closed
construction must use five cell-count phases; it cannot silently identify the
first-bag and second-bag endpoint families.

## Native producer and memory

`research/NativeSearch.bend` is a safe pure Bend **untrusted producer**. A fuelled
machine implements depth-first AND/OR search with explicit continuation frames.
It enumerates all forty rotation/column candidates through actual `Game.play`,
discards invalid/top-out outcomes, merges only identical complete successors,
and orders candidates by the existing height/holes/roughness score. It has no
memo table. A completed producer decision is not a new formal correctness theorem
about the search algorithm; accepted positive output must still pass replay.

`NativeEmit.bend` emits one decision row at a time and recomputes successful
subproblems. This retains `O(40*depth)` candidate/frame storage instead of an
entire strategy tree. Work includes machine ticks and leaf checks; these units
are not the JS controller's work units. Work exhaustion is UNKNOWN. Recomputing
successful subproblems explains many of the larger retry budgets and motivates
a shared, ranked DAG producer.

One complete first-bag height-four native run, with no memo and one CPU worker,
emitted 8,660 decision rows and checked 5,040 leaves. It used 5,079,589 ticks and
3,580,040 search placement calls. The observed macOS run took 1.46 seconds wall /
1.21 seconds CPU and peaked at **1,753,088 bytes RSS** (about 1.7 MiB). This is
the producer process only: the controller, replay, input manifests and optional
materialized Bend cross-check have their own runtime costs. No hard whole-pipeline
RSS cap or universal throughput claim is asserted.

An initial producer used the proof-facing structural equality in its hot
candidate loop. It emitted the same certificate in 184.24 seconds. Replacing
that call, only inside the untrusted producer, with equality of all eleven native
words removed this cost. The canonical game and proof-facing equality are
unchanged. Baseline source/binary, identical outputs, raw resource logs and the
rejected implementation remain under `artifacts/native-return/`.

`native-return.mjs` runs independent starting-state jobs in CPU processes with
`+RTS --threads 1 --gpu off`; up to four run by default. The shared JS verifier
recomputes every actual successor, checks all seven current-piece slots, exact
root words, target leaves, footer counts and bag-order coverage. The whole-root
first-bag replay uses at most 22 pending states. It streams bounded JSON lines
and optional 44-byte leaf records, and never needs a whole tree or leaf set.
The optional compiled Bend cross-check materializes one finite tree at a time.

The runtime wrapper rejects unadmitted/overflowing raw input, non-boundary masks,
bad indices, altered/truncated programs, missing pieces and forged leaf exports.
Certificate and leaf output are bounded separately by the supplied per-job byte
cap; overflow kills that owned producer, yields UNKNOWN, and retains partial
files. Input families are bounded to 65,536 unique states / 8 MiB, with offset/count
selection. Reports retain exact input/source/binary/engine hashes and unresolved
cases. These are bounds on this lane, not a complete disk-backed global solver.

A compatibility bug found while extending replay was fixed before delivery:
legacy first-piece certificates explicitly start at init and reject an injected
`start` field. Native whole-root certificates use their separate checked format.
A regression control updates the digest and confirms legacy origin substitution
is rejected. Both Bend cross-check adapters validate natural-number bounds before
calling the typed core; fractional moves/heights are rejected. A leaf-export
finalization bug was also corrected: pending final
leaves are checked and written before their file is closed. The failure and
corrected evidence are retained; partial/error outputs were never accepted.

## Build, test and reproduce

The existing native compiler prerequisites apply (clang 14+ for ordinary CPU
builds). No new package or prover is installed. From the worktree root:

```sh
make -C proofs-bend test-native-return
mkdir -p artifacts/native-return
./proofs-bend/scripts/bend proofs-bend/research/NativeMain.bend \
  -o artifacts/native-return/native
./proofs-bend/scripts/bend proofs-bend/Tetris/Game.bend \
  -o artifacts/native-return/game.mjs
bun --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/native-return.mjs --native artifacts/native-return/native \
  --engine artifacts/native-return/game.mjs --out artifacts/native-return/my-run \
  --depth 7 --height 4 --work 8000000 --workers 4 --leaves 1
```

The default input is one new game, so only one producer is needed. For actual
parallel continuation work add `--starts FILE`: a JSON array of eleven-word
states (ten columns followed by mask zero or 127). Use a fresh output directory.
`--offset` / `--count` select a recorded range. Runtime budgets fit 1..4,294,967,295
ticks; wrapper horizons are whole bags from 7 to 70 pieces and heights 0..20.

Recheck a batch with `native-return.mjs --engine GAME --verify REPORT`. This binds
roots to the original input file and verifies exported leaf words against actual
replay, not just their digest. To re-evaluate in pure Bend, compile
`Rules/Return.bend` to JS and invoke `check-native-bend.mjs GAME CHECKER REPORT OUT`.
To compose stages invoke `compose-return-entry.mjs GAME FIRST_REPORT OUT NATIVE_REPORT...`.
Then `python3 proofs-bend/research/return-frontier.py MANIFEST NEW.sqlite` rebuilds
the candidate census. All generated files stay under ignored `artifacts/`.

For the complete two-bag experiment, first reproduce `make research-return` and
its `check-return-bend.mjs` acceptance report, following `PARALLEL-RETURN.md`.
Derive the boundary input file with standard Python, preserving its order:

```python
import json
from pathlib import Path
accepted = json.loads(Path("FIRST_RUN/bend-acceptance.json").read_text())
Path("starts.json").write_text(json.dumps([board + [0] for board in accepted["boundaryBoards"]]))
```

Use the **same compiled game** as that first run for every continuation/audit.
Run all starts at height six / 8m ticks. Write a new starts file from
`[row["start"] for row in report["results"] if row["status"] == "UNKNOWN"]`,
then retry just that file at 32m, 128m and 512m as needed, using fresh output
directories. The recorded tighter probes additionally use the original starts
with `--count 64 --height 4` and `--height 5`, both at 8m. Supply all resulting
reports to the composition auditor; it binds each exact start, rechecks all
accepted evidence and refuses to call incomplete coverage accepted. The measured
census includes those tighter selected programs. Failed/UNKNOWN cases are never
deleted or relabeled as losses.

`make test-native-return` covers safe-source checking, model/native small-game
agreement, full-word comparison defects, two real CPU producers and all 5,040
orders per start, compiled Bend replay, input bounds, work/certificate/leaf-byte
exhaustion, altered J moves, truncation, duplicate roots and forged frontiers.
The ordinary proof/JS gate remains `make test`. Game.bend is byte-identical to
`167ef832`; Rust/performance merging gates were not rerun. BendTT, external skill
audits, remote CI, GPU and native exhaustive game coverage remain unrun.


## Bounded memo and ranked graph lane

`research/NativeDag.bend` adds a separate safe pure Bend producer with a fixed
capacity affine array. `--cache 0` disables memoization; powers 1..16 retain
2^power direct-mapped entries. Each hit compares the complete eleven-word state
and remaining depth. Target kind and height are constant during a fresh query. Collisions evict
entries, completed wins/losses may be reused, and fuel exhaustion never stores
UNKNOWN as a loss. This producer remains unproved and outside the proof closure.

The emitted `tetris-return-dag-v1` rows contain a state, positive remaining depth,
seven current-piece moves and seven earlier node references. A successful state
is emitted once per cache miss; later exact hits reuse its reference. The graph
may also retain completed successful fragments from discarded alternatives.
Search need not retain the graph in memory, only bounded candidates/frames,
cache entries and increasing identifiers. It still explores AND/OR choices
sequentially within one query; independent starting-state queries may run on
separate CPU workers as in the existing native lane.

`return-graph.mjs` independently checks every actual draw and placement. An
unavailable piece requires the absent marker and zero reference. At depth one,
every available edge must reach the exhausted height target; at greater depths,
it must reference an earlier row with the exact complete successor and depth
one smaller. The root must match the requested input and depth. Postorder plus
strict rank decrease supports a finite-return induction without expanding a
tree or permitting a response to inspect future draws. The host checker remains unproved. The corresponding typed reference checker
now has an ordinary Bend soundness theorem; `GRAPH-RETURN.md` states its exact
scope and the remaining file/host/backend correspondence gap.

Each validated row occupies 104 bytes on disk; references use bounded positional
reads. Hashing/reverification stream bounded chunks. The default per-query cap
is 64 MiB each for the JSON trace and binary table, configurable to at most
256 MiB; hitting fuel/output bounds leaves UNKNOWN and retains partial files.
It is not a global resident-memory cap. Reports bind full transitive Bend source,
compiled engine/binary, adapter/checker/driver, toolchain and runtime identities.
Source hashes are captured before producer execution. Production replay is CPU-only and serial within one file; subsequent
reverification can use parallel row ranges as described below. GPU behavior is
not established.

The recorded comparisons use 512m ticks, height six and cache power 16:

| Exact exhausted start (ten columns) | Prior no-memo ticks | Graph ticks | Cache hits | Stored rows |
|---|---:|---:|---:|---:|
| 3,1,5,7,1,3,1,2,7,3 | 220,954,680 | 80,002,857 | 36,378 | 3,326 |
| 7,5,1,3,1,3,1,2,7,3 | 261,159,758 | 112,286,539 | 49,268 | 3,535 |

Both graphs pass independent replay for all 5,040 next-bag orders. Their binary
tables occupy 345,904 and 367,640 bytes. Measured solve-only producer runs took
9.63 / 13.70 seconds wall, 9.57 / 13.60 seconds CPU, each peaking at 10,108,928
bytes RSS (about 9.6 MiB). The independent workers overlap, so these are component
observations rather than controlled paired timing comparisons or pipeline bounds.
The lower-cache probe on the first hard start (power 13 / 8m ticks) was UNKNOWN.

From init, a seven-piece height-four graph at power 13 / 2m ticks uses 642,947
ticks, 436,800 search placements, 2,837 hits and 5,561 rows. Replay checks 9,707
available edges / 2,743 terminal edges and covers all 5,040 orders. The solve-and-
emit producer measured 0.56 seconds wall / 0.18 CPU and 2,834,432 bytes RSS.
The JSON is 422,071 bytes and binary table 578,344 bytes: **larger** than the
prior approximately 193 KiB decision tree. Shared state reuse improves these
search counts; compression is not established by those counts. A direct
14-piece height-six query at power 16 / 512m ticks remains UNKNOWN after
168,482,880 search placements and 1,040,604 hits (72.25 seconds wall,
10,141,696-byte producer RSS). It supplies no fourteen-piece witness or loss.
Raw logs, checked reports/tables and failed probes remain in
`artifacts/dag-return/`; the separately composed two-bag result is unchanged.

Build and inspect a fresh single query from the worktree root:

```sh
./proofs-bend/scripts/bend proofs-bend/research/NativeDagMain.bend \
  -o artifacts/dag-return/native-dag
bun --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/dag-return.mjs --native artifacts/dag-return/native-dag \
  --engine artifacts/parallel-return/game.mjs --out artifacts/dag-return/my-run \
  --depth 7 --height 4 --work 2000000 --cache 13
bun --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/dag-return.mjs --engine artifacts/parallel-return/game.mjs \
  --verify artifacts/dag-return/my-run/report.json
```

`--start` accepts a JSON eleven-word admitted state, defaulting to init. Depths
are 1..70, heights 0..20, and budgets 1..4,294,967,295. Compile the game first
using the existing build command above if absent. This query wrapper is
single-worker; explicit independent process jobs provide parallelism.

`make test-native-return` now also typechecks/builds this producer, compares
21 small decisions across disabled/tiny/normal caches against exact host search,
checks a full-bag positive graph and two-piece graph, expands the one-bag fixture
for compiled pure Bend `Return.check`, and rejects fourteen graph/ABI defects
including self/forward references, premature terminals, wrong rank/successor,
bad bag, omitted J, wrong root/target, truncation and fractional values. Work and
byte exhaustion remain UNKNOWN. During test development an unchanged zero word
was initially used as the wrong-successor mutation; it correctly remained
accepted. The test now actually changes that word, and is rejected. Typed graph soundness is now established as described in `GRAPH-RETURN.md`;
file/host/backend correspondence, tighter families and safe closure remain open.


## Parallel rechecking with bounded row buffers

`dag-return.mjs --verify REPORT --engine GAME --workers N` now supports 1..16
CPU workers, default one, capped by the table's row count. Independent workers
check disjoint contiguous row ranges against the same read-only disk table.
Each recomputes every available draw/move and exact successor/rank obligation,
using a 512-record buffer (53,248 bytes) plus bounded positional child reads.
A worker may reference an earlier row checked by a different worker. Its result
is only a range result; the coordinator accepts after every assigned row passes,
the ordered ranges cover the full table, range/full digests match, and the actual
root matches the request. Backward references and decreasing ranks then support
the same finite-return induction as serial replay. No dependency wait is needed
between ranges, and no graph or expanded tree is retained in JS collections.

The pinned runtime's worker heaps, module objects and garbage collector still
cost memory beyond those buffers; there is no hard RSS cap. Parallel workers use
Bun's small-heap setting, supported by the [worker documentation](https://bun.sh/docs/runtime/workers)
and forwarded by the [pinned 1.3.9 adapter](https://github.com/oven-sh/bun/blob/bun-v1.3.9/src/js/node/worker_threads.ts).
Use `bun --smol` for the coordinator/serial process too; setting that flag alone
did not reduce worker heap costs in the retained probe. Certificates must remain
unchanged during verification. Digest rereads detect ordinary file changes but
do not make concurrent writers supported. Worker failure, missing response or
incomplete coverage rejects; a partial positive range cannot count as WIN.

Recheck an existing report with four workers:

```sh
bun --smol --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/dag-return.mjs --engine artifacts/parallel-return/game.mjs \
  --verify artifacts/dag-return/my-run/report.json --workers 4
```

A throughput experiment repeats the same accepted one-bag graph 100 times as
disconnected components, shifting references exactly. It has 556,100 rows,
970,700 available edges and 57,834,400 binary bytes; its root still covers only
5,040 one-bag paths. This is **synthetic verifier work**, not a new search,
fourteen-piece proof, or longer survival result. On Apple M1 Pro / macOS, one
post-gate run per worker count with small heaps gave:

| Workers | Wall seconds | Whole verifier-process peak RSS (MiB) |
|---:|---:|---:|
| 1 | 2.10 | 84.1 |
| 2 | 1.40 | 115.0 |
| 4 | 1.11 | 146.5 |
| 8 | 1.40 | 212.1 |

The corresponding four-worker normal-heap probe measured 0.80 seconds / 271.8
MiB. This shows a measured time/memory tradeoff on this workload, with no claim
that more workers always help. Early loaded probes, the main-flag-only failed
memory optimization, normal/small-heap sources, exact commands, input hashes,
resource logs and host/toolchain identities remain under
`artifacts/dag-return/replay-benchmark*` and the neighboring retained scripts.
An initial shutdown attempt stalled when terminating already exited workers;
tracking only live workers fixed it under the pin. The failed smoke/debug/sample
logs and source are retained; they never produced an accepted parallel result.

The native integration gate now compares full-graph serial/four-worker results,
checks worker-count capping, reruns all eleven binary certificate rejection cases
through the parallel path, rejects invalid worker counts, and rejects deliberately
incomplete range coverage even when all included rows are individually valid.
The three direct raw-ABI rejection cases remain in the serial API tests, for
fourteen graph/ABI controls overall. Both ordinary and extended native gates pass.
`GRAPH-RETURN.md` now supplies an ordinary Bend theorem for the typed graph
core and compiled Bend checks of three large graphs. That theorem does not prove
the file decoder, fast parallel orchestration/backend correspondence or safe-
family closure; those gaps remain open.


The native integration target additionally compiles `Rules/ReturnDag.bend` and
checks a complete graph directly in that core, without unfolding it into a tree.
Nine direct typed-graph semantic defects, three raw-value defects and structural
bound controls pass. `research/check-dag-bend.mjs` is the optional materializing
adapter; use its command and limits in `GRAPH-RETURN.md`. Default streamed host
replay and bounded native producer interfaces are unchanged.


`SOLID-BOUNDARY.md` records the next isolated stronger-target experiment. A
forked producer and independent leaf audit accept first-bag entry into 1,416
hole-free height-four endpoints. At that checkpoint only four sampled actual
endpoints had audited hole-free height-six continuations; later typed integration and the expanded corpus are
recorded below. This is not full continuation coverage or a closed family.
Game.bend remained unchanged. Fork sources, parameters, hashes and UNKNOWN
evidence are retained.


The DAG lane now supports `--target solid` as well as default `boundary`.
`SOLID-BOUNDARY.md` gives the proved predicate, commands and acceptance boundary.
Target kind is bound in live headers/reports; absent legacy kinds mean boundary,
while unknown/null kinds fail. Native mode names `emit-solid`/`solve-solid` select
the new target; legacy whole-tree native modes retain their original scope.
Every query uses a fresh cache fixed to one kind/height. The tracked solid search
reproduces the exact checked prototype graph, and native integration adds explicit
kind binding, small solid decisions and full-bag solid acceptance. Native search
correctness and file/host/backend correspondence remain unproved.


At `d4b587b5`, all 590 winning roots in the completed 1,416-state solid screen
have emitted programs accepted by actual replay and compiled Bend SolidBoundary
checking. The remaining 826 are UNKNOWN. A disk-backed exact state/depth merger
roughly halves their stored graph corpus to 929,853 rows / 96,704,712 bytes; the combined
multi-root graph passes streamed host replay. This prototype does not persist
memo entries across native queries, and the merged instance has no compiled-Bend
check or file/merger theorem. `SOLID-BOUNDARY.md` records exact root/order coverage,
digests, component resources and the still-open all-order safe-family obligations.


Subsequent source-frozen probes add seventeen checked continuations, bringing the
first-frontier total to 607 / 1,416; 809 remain unresolved. Candidate-order variants,
a higher finite work budget and independently replayed reflected programs supply
the additions. An isolated power-18 cache supplies no extra winning root on the
fixed sixteen-state comparison; the tracked CLI remains capped at 16 and no
production heuristic changed. Exact 603-root restricted entry exhausts 64m ticks.
`SOLID-BOUNDARY.md` records the complete evidence and still-open closure problem.
Local branch-budget exploration is a proposed next experiment, not an implemented
search guarantee; interrupted branches must remain UNKNOWN rather than LOSE.


`FAIR-RETURN.md` records the subsequent ignored current-piece sharding experiment.
A coordinator caps alternative child queries, keeps UNKNOWN eligible and reuses
exact positive tasks. Ten more complete/reflected roots and 61 child programs
pass actual replay and compiled Bend checks; five broken-root controls reject.
Current first-frontier coverage is 617 / 1,416, with 799 unresolved. The complete
rank-six hint bank has 4,183 tasks. Component native probes use about 10.24 MB RSS;
no aggregate/hard pipeline memory bound is claimed. The tracked native scheduler,
CLI cap and Game.bend remain unchanged. Recursive fairness and a candidate
solid-target cost bound remain open, alongside safe-family closure.


## Proved solid-target cutoff

After `28b3c9f9`, NativeDag checks `Rules/Potential.prunable` at positive-depth
cache misses for SolidBoundary only. The ordinary theorem establishes that an
actual successful history from a valid board to solid columns in at most d
placements cannot have potential greater than 4*d. Equality remains eligible;
the actual depth-zero target is retained. The filter uses structural physical
counts, not an assumed Base SWAR bridge. It does not change Game.bend, input
admission, cache size/key/lifetime, output bounds or UNKNOWN on budget exhaustion.
A completed false leaf is a bounded producer result, not a negative certificate
or a claim that general Tetris survival is impossible.

`make test-native-return` passes with twelve new controls across powers 0/1/16:
cut without successor enumeration, one-tick UNKNOWN, unchanged ordinary target,
and an actual one-I equality witness. Positive programs still pass independent
actual-transition and compiled Bend graph checks. `POTENTIAL.md` records exact
parameters, identities, first-bag acceptance, paired completion/CPU/RSS evidence
and the frozen frontier screen under `artifacts/potential-native/`. These search
results do not discharge safe-family closure or the optional kernel/backend gates.


## Explicit bounded-duration lane

`BOUNDED-RETURN.md` documents `NativeBoundedDagMain.bend` and the opt-in
`dag-return.mjs --termination bounded` mode. It may end below the root at an
actual admitted target before the maximum depth, without caching zero-step
winning roots. Exact mode remains the default and legacy missing mode metadata
retains exact interpretation. Headers/reports bind duration, serial/parallel
replay enforces it, and compiled replay requires the matching pure graph checker.
The native integration suite includes partial bags, a full-bag early return and
a checked mixed seven/fourteen-placement graph, plus mode/root/target/rank and
resource controls. This does not certify a continuing family.

Bounded reports have `logicalPaths: null`: the old exact-duration formula counts
future draws after early returns and is inappropriate here.
`VARIABLE-FRONTIER.md` supplies a separate duration-aware disk-backed extractor;
the older fixed-bag collector remains unchanged. A direct depth-fourteen/height-
six 32m-tick probe exhausted honestly. A depth-seven query with the same other
parameters produces a checked return; this supports trying shorter returns first
without excluding the initial state or weakening the target.
The native source/cache lifetime fixes target kind, height and duration together.


The native integration gate also checks variable-duration frontier extraction
against an independent small DFS oracle: seven programs / 31 commands / nine
rejections, including unreachable-row and updated-digest field defects. Actual
complete endpoints and durations are retained on disk; physical terminal edges
are not expanded bag-order counts. Candidate-worklist integration and closure
remain open.


`SURFACE-CLOSURE.md` records the retained shorter-first H=18/D=2 pilot and a fresh
positive-reuse worklist. All 215 reachable old bank matches are independently
replayed before reuse; together with its initial program the phase-fair continuation now has 251 finite
READY roots and 85,357 open states, across all five phases. No negative exclusion
is inherited from H=6 and UNKNOWN stays unresolved. This is still an open
candidate, not an infinite-play certificate.


The later [uniform-family entry](STRICT-TWO-BAG-ENTRY.md) rechecks exact legacy
origins and supplies fresh replacements for 131 continuations, establishing a
complete two-bag entry into height8/half-deficit20 endpoints. All 1,638 selected
roots have current-contract continuations and an explicit canonical Bend Atlas
entry check; the independent frontier has 879,134 states. This adapts finite
entry to the current closure candidate, without changing earlier entries or
certifying any subsequent frontier/closed family.

[COMPACT-CLOSURE.md](COMPACT-CLOSURE.md) records subsequent continuation work on
that exact frontier: forty old programs rechecked against the current target,
thirty-nine new positives and one preserved queried UNKNOWN. A separately audited
compact disk worklist retains every original state plus all 63,213 new endpoints.
Production native/file formats stay unchanged. Observed four-worker process RSS,
complete all-order component replays and exact reconstruction are reported
separately from hard memory bounds and the still-open policy-closure obligation.

Its later follow-up rechecks 31 next-phase programs (110 READY total) and emits
four conditional six-piece children from a selected hard root. The other three
current-piece obligations stay UNKNOWN after separate shorter/longer probes;
partial-bag tasks retain all eleven words and are not boundary READY nodes.
Exact incremental reconstruction preserves every earlier state/attempt and the
unresolved root. `COMPACT-CLOSURE.md` records parameters, diagnostics and the
specific incoming Z-response opportunity for a future checked policy repair.

[ENTRY-REPAIR.md](ENTRY-REPAIR.md) implements that opportunity with a checked
O-then-Z tail change and a fresh continuation from an already represented endpoint.
Only two component histories/four initial ordered pairs change. Complete entry
and disk reachability audits preserve all 110 old programs and historical queries;
the new worklist has 111 READY / 956,633 NEEDS. The former UNKNOWN is detached
through policy reachability, with no admission exclusion or losing-state claim.
This still supplies no safe-family closure or infinite-play witness.

[BANK-CLOSURE.md](BANK-CLOSURE.md) reuses 588 more exact reachable roots with
fresh canonical/strict/all-order checks, for 699 programs over all five phases.
No native search or source change is needed for that propagation. The frozen
catalog is exhausted on the current frontier, but the 627-program cyclic
component has exits: all 699 selected programs have an uncovered endpoint.
This exact fixed-choice closure result does not classify game states losing.

[EXACT-TARGET.md](EXACT-TARGET.md) adds a private pure Bend target containing
exactly those 699 complete states. Sixteen four-worker probes use 256 million
ticks and remain UNKNOWN. Actual one-piece/canonical-Atlas controls pass. A
separate exact suffix search and independent counter-DAG replay yield two
checked conditional returns and fourteen fixed-prefix refutations. Both positive
suffixes are stitched into fully rechecked one-bag alternatives. Paired replay
improves six supported order cases, but removes no unsupported endpoint board.
The selected worklist and two-bag entry stay unchanged. Native integration
passes again; no tracked Game/native source, toolchain or ordinary proof limit
changes, and no aggregate memory or closure guarantee follows.

[EARLIER-RETURN.md](EARLIER-RETURN.md) records a checked 24-order conditional
return and sixteen streamed counterstrategies after selected original prefixes.
The empty-board O/I prefix is refuted for return to the fixed exact target in
the remaining five placements. Every counter row and all forty responses pass
independent four-worker replay. Full-bag searches using those partial-state
hints remain UNKNOWN. A terminal-memo implementation's 2.29 GiB peak is retained
as rejected evidence; interior-only memoization reaches 179.05 MiB on the same
four starts/budgets. These are command observations, not aggregate/hard bounds
or a throughput comparison. Native integration passes again; public sources,
production entry/worklist and ordinary proof limits remain unchanged.

[COUNTER-BANK.md](COUNTER-BANK.md) independently checks completed rows from an
unfinished stream without accepting its root. Four workers then resolve all
seventeen I-placement successors after O at R0/column 8. Identical accepted
prefix rows are reused and every appended row is freshly replayed; a final
actual I-draw check composes the seventeen counters. The result rules out that
opening only for one-bag return to the fixed target. Both unrestricted retries
remain UNKNOWN. Production entry/worklist and public sources stay unchanged;
native integration passes again. The new doc records finite bounds, individual
RSS observations and the substantial raw proof-file size.

[SHARED-COUNTER.md](SHARED-COUNTER.md) stores new branch records separately from
one accepted prefix, preserving logical IDs and complete states. Seventeen
left-edge O/I component counters and the parent check pass independently.
Both tested edge O responses are now refuted for the fixed one-bag target;
middle placements remain open at that checkpoint. Equivalent storage
with one shared prefix saves 1,356,501,504 bytes versus seventeen copies. This
batch does not hit imported facts; an explicit valid control exercises prefix
references. Full-bag retries remain UNKNOWN. Native integration passes again;
public sources, selected worklist, entry and ordinary limits remain unchanged.

[FIRST-BAG-OBSTRUCTION.md](FIRST-BAG-OBSTRUCTION.md) completes all middle O
responses with 119 independently replayed counters and actual I/O parent
composition. Guaranteed first-bag entry to the exact 699-state target is
refuted; other targets/horizons and infinite play remain open. All 41,010,958
new rows / 1,640,438,320 move cases pass complete range replay. Two source
timeouts remain UNKNOWN in their original records; separately recovered
complete emissions pass full checking. A preparation timeout is retained and
the corrected checksum/controller path passes without changing semantic replay
or proof limits. Exact raw certificates are retained losslessly in gzip with
verified restoration and final byte/range audit. Native integration passes
again; public Game/proof/native sources and production entry/worklist stay
unchanged. A changed target must start a fresh negative-fact namespace.

[ENTRY-ROOT-UNION.md](ENTRY-ROOT-UNION.md) rebinds both selected program banks
and their exact endpoints, then freshly accepts actual first-bag entry into
their 1,855-root union using the canonical compiled Bend checker. Removing a
reached target and forging bag values reject. The 2,337 bank records describe
1,855 distinct table/root policies; every one has an endpoint outside the union,
so its largest closed subset under these choices is empty. This read-only
analysis changes no native/public source, production database or ordinary proof
limit; initial membership in this larger family does not establish safety.

[UNION-RETURNS.md](UNION-RETURNS.md) uses a fresh private 1,855-state target
module/binary/cache namespace, full-state hash buckets and 59,360 differential
membership cases. Sixteen four-worker native queries exhaust 256m work ticks /
66,972,061 actual transitions at UNKNOWN. A one-piece positive and one-tick
UNKNOWN control pass. Independently, an append-only refill-root conversion
supplies a complete seven-piece empty/exhausted program into the union, checked
by canonical compiled Bend graph/Atlas acceptance, actual replay and disk census.
The full positive Atlas receipt passes before later rejection calls time out;
both failed coordination attempts are retained. Final rejection controls use
unchanged canonical local checking at an actually reached terminal node, with
its original full older context. The large full-policy negative calls remain
unclaimed. Source limits are unchanged, fresh native integration passes, and
the recorded closed subset is still empty after adding the new return option.

[POSITIVE-BANK.md](POSITIVE-BANK.md) recovers two completed partial components
from native `nodes.partial` files while their official whole reports stay
UNKNOWN with no winning table. Full canonical Atlas/rejection checks accept
all 367 stored rows. A bounded host bank combines these with the checked empty
program, then captures completed positive records from four terminal queries.
All 1,517 captured rows receive complete coverage by 52 independently checked
partial projections. The bank has 7,194 physical rows / 5,617 distinct exact
state/rank facts; both mask-zero and mask-127 empty facts remain represented.
Actual all-bank replay and semantic mutations pass. Two phase-zero waves find
no new full-root program; second-wave emitted rows remain unaccepted. Fresh
native integration passes again; public sources and proof limits are unchanged.

[EXTERNAL-TARGET.md](EXTERNAL-TARGET.md) uses Bun's built-in read-only SQLite
for a frozen exact 986,580-state family, with eight-MiB page caches and no mmap.
It verifies old-target inclusion before positive reuse. One pending phase-eight
root passes independent actual all-order replay, Python SQL leaf membership,
complete canonical compiled Bend acceptance into its exact 1,427-leaf Atlas
and both full rejection controls. Standard Boundary acceptance, strict-target
enumeration and matching disk census also pass. A separate checkpoint has
700 READY / 984,724 NEEDS with no state growth; nine other pending queries stay
UNKNOWN at their wall caps. This host-derived report separates producer and
validation dependencies; use its explicit strict-target/membership/leaf-Atlas
receipts when continuing the new checkpoint. Fresh native integration passes;
the selected closed subset is still empty and infinite play remains open.

[PHASE-REUSE.md](PHASE-REUSE.md) continues the host external-target experiment
with exact phase-eight subgame reuse. Nine further full programs pass canonical
compiled Bend Atlas acceptance, independent replay/inclusion and standard
Boundary/strict/census checks. An isolated worklist advances to 709 READY /
984,715 NEEDS without state growth; selected closure remains empty. No native
source changes or new native gate run are involved. The optional membership
cache is rejected on timing, with one cached run also reporting 2.27 GiB RSS;
selected regional searches keep it disabled. Entry caps are not hard RAM bounds.

[BANK-FOLD.md](BANK-FOLD.md) keeps all native sources unchanged while checking
21 selected partial components and a further whole-root return through the
canonical compiled Bend checker. The separate worklist reaches 710 READY /
984,714 NEEDS; twenty revisited searches remain UNKNOWN, and exact selected
closure is still empty. Full host/decoder/backend and hard-memory bridges
remain open; no new native or kernel gate is claimed.

[CURRENT-PIECE.md](CURRENT-PIECE.md) captures eighteen responses from immutable
host timeout suffixes. All pass full actual/SQL/canonical checks and controls;
fresh search supplies the missing J cases for three boards. All three complete
root programs also pass fresh canonical/Boundary/strict/census checks. A
separate checkpoint has 713 programs, zero new states and empty selected closure.
No native source or proof limit changes; original UNKNOWN attempts remain intact.

[PHASE-SIX.md](PHASE-SIX.md) rechecks selected subgames from eighty old native
phase-six source tables against the frozen exact SQL target. Its new producer
is a host search with a measured static membership prefilter. Fresh compiled
Bend/actual/SQL checks accept three captured responses and one full root. The
separate worklist reaches 714 programs; no new native execution or kernel gate
is claimed, and exact selected closure remains empty.
