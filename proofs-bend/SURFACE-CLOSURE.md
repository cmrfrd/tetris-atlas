# Surface-family closure synthesis

The active goal remains a certified non-losing family containing the actual
initial state, or with guaranteed online entry, for every legal seven-bag order.
The complete two-bag solid entry in SOLID-ENTRY.md is finite evidence. Its
226,027 later endpoints are not yet a closed safe family.

This follow-up tests candidate macro families and a bounded feedback producer.
A macro consists of seven actual successful placements, with every current-piece
choice checked before future draws. Only bag-boundary endpoints are constrained
by the candidate predicate. The actual game remains 20x10, hard-drop-only,
without hold/lookahead; intermediate play retains the canonical 20-row limit.

## Sampled continuation evidence

Eight smallest SHA-256-ranked complete keys were selected from each of seventeen
occupied-cell/height strata of the exact second-boundary census: 136 starts.
Four CPU workers used depth seven, solid H=6, cache power sixteen, one native
thread/GPU off and 32m ticks per start. The producer reports 112 WIN and 24 LOSE.
All 112 positives were separately emitted, replayed with actual Game and accepted
by compiled pure Bend ReturnDag, each for all 5,040 next-bag orders.

These are checked continuations for selected states only. The 24 negatives have
no independent negative certificate. Nothing here establishes continuation for
the full 226,027-state frontier or a closed set. Sample selection, source/database
hashes, raw searches and all accepted programs remain under
`artifacts/solid-closure-probe/frontier-sample/`. Acceptance-summary SHA-256 is
`5286dd26484a459443fdbf9e5e3b497072ef7f5bbfa3c736d9f18a2a46102112`.

## Candidate surface predicates

A candidate boundary board has contiguous occupied floor prefixes, minimum
column height zero, even occupied-cell count, height at most six and exhausted
bag. Additionally constrain neighboring column heights to differ by at most D.
Even parity and all five cell-count phases are retained. Admitted intermediate
states may have holes and larger heights; these are endpoint hypotheses, not
changes to Tetris rules.

For D=1, exact enumeration gives 9,731 profiles. There are 1,685 of them in the
checked second frontier, accounting for 3,426,896 incoming order pairs. The
initial one-bag/H=6 query gives producer LOSE, as do 58 stratified nonempty
phase/height samples. No positive certificate or mathematical impossibility
result follows. This tight predicate supplied no positive basis for closure in
these probes.

For D=2, enumeration gives 730,423 profiles across phases 0/2/4/6/8. A separate
59-state phase/height probe reports 28 WIN and 31 producer LOSE. Those sample
positives remain solve-only. Initial entry queries give WIN at H=4 and H=6.
The H=4 program is separately emitted, actual-replayed and compiled-Bend-accepted
for all first-bag orders. Its actual stronger-target audit verifies all 1,094
reachable endpoints, including D=2, normalization, parity, exhaustion and height.
A control excluding one reached endpoint rejects. The H=6 probe remains solve-only.

The initial H=4 program uses 5,045,175 ticks / 1,704,560 placement calls and stores
5,182 rows; 4,716 are reachable. Its table SHA-256 is
`8e3eccb9464eb561ae3d6efa12966339b6585053967d59c9fcd543c8b05420c3`;
stronger finite audit SHA-256 is
`56915364860431357f69779fcb559c79c5d701bd3610b366112ced5da74b6df0`.
This is an alternative finite entry, not a replacement for the already complete
two-bag result or a survival certificate.

Isolated source snapshots strengthen only the copied producer's terminal
predicate. Their ordinary source checks pass at the existing limit. Compiled
predicate controls agree with independent height/prefix tests on 876,252 cases,
including every field's bit defects and raw overflow. Target predicates alone
do not admit raw states: a raw full-row board can satisfy a surface target while
failing game-state admission. Actual replay separately checks admission.

## Bounded feedback trial

The producer is an untrusted SQLite-backed worklist, with exact eleven-word keys,
four independent native jobs, an 8 MiB page cache and a 65-query cap. It starts
from the actual empty/full-bag state using the checked D=2/H=4 entry. Subsequent
queries seek one full bag into D=2/H=6. Every accepted program passes actual
replay, compiled pure Bend checking and an additional exact endpoint/exclusion
audit. READY means a checked finite program, never infinite safety.

Endpoint states become new obligations. A completed producer-negative may be
excluded conservatively from this specified candidate; it is not classified as
losing Tetris or proved impossible. The trial began with 31 such sample exclusions.
Each changed exclusion set gets a fresh copied producer and cache lifetime.
The generated predicate first selects a hash bucket, then compares all eleven
words. Existing positive programs may be reused only while their actual leaf
sets avoid current exclusions. Parents that reach a newly excluded state are
invalidated and must be repaired. Old finite certificates and failed attempts
remain retained. UNKNOWN stays open and is never excluded/cached negative.

The 65-query pilot finishes OPEN: 56 finite positives and nine producer negatives,
40 trial exclusions, six actual initial-program repairs and seven target epochs.
There are 50 READY and 18,671 NEEDS states reachable under its current programs.
An independent audit checks every current accepted edge against its actual audit,
all source/report/Bend/table digests, exact roots, exclusion disjointness and
absence of duplicate unchanged queries. The 11,046,912-byte work database has
SHA-256 `28ee1c2feadf389022f51e195ff66efc49ac5562f68acb565655e6d7c8aac0d4`.
Independent-audit SHA-256 is
`adf6bafa3333bb7abe856dc3c8df963d647dfbabfe5e86b581e84e48e16cd198`.
All stored READY programs are still in the initial/eight-cell phases; the
oldest-first queue has not yet covered the other phases. This motivates a
phase-fair continuation of the trial, not a closure claim.

An actual one-tick control of the same coordinator logic returns UNKNOWN,
preserves that status in SQLite, adds no exclusion for it and leaves the pilot
OPEN. Its control digest is
`385fb69bd860f77f781cba1f4c96dd26be71a13339a08a9f842daffbf7a90234`.
The prototype, exact target snapshots, query ledger, all finite certificates,
work database and controls remain under `artifacts/solid-closure-probe/`.
The independent trial audit currently materializes this bounded trial's work
relations; it is not a demonstrated fixed-RSS checker for an arbitrarily large
closed certificate. No whole-pipeline memory cap or scaling speedup is claimed.

## Completion boundary

A closed result requires an independently rechecked program for every reachable
macro state, with every actual endpoint in that same admitted state set and
positive progress. Initial membership/entry and correct bag refill must also
hold. Cycles or many READY programs do not establish those missing obligations.
A generated CLOSED label would remain a candidate pending independent closure
checking and the formal proof workflow. This pilot produced no closed candidate.

Game.bend, tracked producers/proof statements, Rust sources, dependencies and
pins are unchanged from c21f949f. The previously passed 96-law/twenty-example
ordinary closure and default/native suites remain unchanged; new copied-source,
concrete Bend/replay/predicate/exclusion/UNKNOWN checks pass. Optional BendTT,
external skill tools, GPU/remote and unrelated Cargo/performance merge gates
remain unrun. Source/backend/decoder and synthesis-correctness theorems are not
supplied by these experiments. The all-order infinite-play goal remains open.


## Phase-fair continuation of the feedback trial

The completed pilot was preserved byte-for-byte. A separate run copies its work
database, binds the prior summary/audit/ledger digests, adds an exact cell-count
phase column and resumes with 256 additional queries. The scheduler interleaves
phases 8/6/4/2/0 among reachable NEEDS states and prioritizes actual-init repair.
Every accepted macro edge is checked to advance occupied cells by eight modulo
ten, preserving the phase information rather than identifying boundary families.
The native worker/cap configuration remains four workers / 32m ticks / power
sixteen / one native thread / GPU off. Every changed target gets a fresh producer
and cache lifetime; all prior finite evidence remains available.

The resumed run completes OPEN at 321 cumulative queries: **281 checked finite
programs and forty producer negatives**, including the original 65-query run.
It has 71 conservative trial exclusions and 66 parent-program repairs. The
current reachable graph contains **215 READY and 76,098 NEEDS states**:

| Cell phase | READY finite programs | Outstanding states |
|---:|---:|---:|
| 0 | 27 | 13,438 |
| 2 | 35 | 13,069 |
| 4 | 31 | 15,400 |
| 6 | 44 | 23,306 |
| 8 | 78 | 10,885 |

An independent audit rebinds both query ledgers and all old/new program reports,
Bend acceptances, tables, target epochs and exact edges. It confirms phase
progression, READY states in all five phases, no reachable exclusion, no duplicate
unchanged query and the outstanding frontier. There were no observed UNKNOWNs
in these main runs; the separate actual one-tick control above establishes that
case. READY remains a finite-program status, not a winning-region membership.

The new 46,792,704-byte work database has SHA-256
`fb5f12ea52ba49e414dc053c214a95409ce3875da8a335410d1679d111177263`.
The resumed summary digest is
`11f04e585d48743080c6d91f80dc24a741caddb9eaddec15104840fc5ff214b7`;
independent-audit digest is
`4c5886cc93ba1bf5a3ff61cda9dc388b1ec81924eed9ed6d5cdd8207cfc1d5f1`.
Snapshots, code, query records and the separate database are retained under
`artifacts/solid-closure-probe/feedback-phase-fair/`. The 430.77-second elapsed
observation includes compilation, native search and replay; it is not an isolated
performance comparison. The original pilot's database and identities are intact.

## Broader height probe and next obligation

For the candidate's ten columns, minimum height zero and neighboring difference
at most two imply a maximum height of eighteen: at most nine adjacent steps lie
between an empty column and any other column. This is a geometric bound, not a
safe-move or closure theorem. A new H=18 probe keeps the actual 20-row mid-bag
rules and uses fresh searches with no H=6 exclusions.

All 31 producer-negative cases from the earlier D=2/H=6 sample were retested.
The broader target gives four WIN and 27 producer LOSE. All four positives are
separately emitted, actual-replayed, accepted by compiled Bend and checked
against the stronger D=2/H=18 endpoint predicate. The selected programs' maximum
reached endpoint heights are 9, 8, 8 and 9; these are attained bounds of these
programs, not proved minimal requirements. The other 27 remain uncertified.
Accepted-summary SHA-256 is
`9ab4b9dbcec20257524c6318d3b6aec10ffcc7b852f0a2cac4037d2d11fd9745`;
all cases remain under `artifacts/solid-closure-probe/height18/`.
This does not establish a full H=18 family or resolve the closed-set goal.

The exact native lane tests targets at remaining depth zero and permits terminal
references only at rank one. `BOUNDED-RETURN.md` adds a separate checked bounded
lane with positive root progress; exact duration remains the default.
`VARIABLE-FRONTIER.md` adds duration-aware actual endpoint collection using disk
marks and SQLite. The following prototypes use that lane without changing Game.

## Shorter-return probes

A direct actual-empty-board bounded query at depth fourteen / height six used
32m ticks and returned UNKNOWN. With the same native binary, engine, start,
target, cache power sixteen and 32m allowance, depth seven returns WIN in
483,637 ticks / 385,680 placement calls. Canonical compiled Bend acceptance,
actual streamed endpoint extraction and SQLite census pass: 2,712 reachable
physical terminal edges, 1,943 complete states. These are not draw-order counts.
The shorter successful program is already within a fourteen-placement maximum;
no rank relabeling or weaker target is needed. This is one search-ordering
observation, not a universal throughput or completeness claim.

An ignored shorter-first coordinator then tries depths seven/fourteen, with
32m ticks per attempt (at most 64m per root), cache sixteen, four CPU workers,
one native thread/GPU off. It tests actual init plus one prior producer-negative
H=18/D=2 sample in each of the five cell phases. The candidate family remains
exhausted, normalized, even, solid profiles of height at most eighteen and
neighboring difference at most two. Intermediate play uses the unchanged 20-row
game. A private untrusted producer enforces the stronger endpoint predicate;
canonical compiled Bend checks SolidBoundary and a separate actual-endpoint
audit checks the full candidate predicate. No new formal family theorem follows.

Actual init accepts at depth seven, yielding 2,171 physical terminal edges and
1,160 complete endpoints, all phase eight. Its attained maximum endpoint height
is eight, not a proved minimum. The other five starts give producer LOSE at
seven and UNKNOWN at fourteen. They remain unresolved and create no exclusions.
An independent source/ledger/endpoint audit passes all six roots / eleven
attempts / 179,288,485 producer ticks. All data and source identities remain under
`artifacts/bounded-frontier/short-first/`. The old H=6 checkpoint is unchanged;
its exclusions are not facts for this broader candidate.

## Fresh H=18 positive-reuse worklist

The new initial program seeds a fresh SQLite worklist, with exact 44-byte complete
state keys and `(parent, child, placements)` edges. Each endpoint is installed
from its duration-aware database; cell phase follows actual placement count.
There are no inherited exclusions. A deterministic bank chooses a small existing
positive program for each of 221 distinct starts, drawing from the retained H=6
feedback positives and four separately checked H=18 programs. A bank entry is
only a hint until replayed against the actual current family.

The coordinator selects only bank roots currently reachable from actual init.
Four workers freshly recheck each selected original graph in canonical compiled
Bend, replay every row, extract reachable endpoints, deduplicate on disk and audit
all leaves against H=18/D=2. Previously used H=6 denial predicates are not imported
as negative facts. Only revalidated positives are installed. All 215 reachable
bank matches are processed; with the new initial program this gives 216 READY
states. READY means an accepted finite return, not an established winning state.

The preserved positive-reuse checkpoint is **OPEN**, with 76,378 outstanding states:

| Occupied-cell phase | READY | NEEDS |
|---|---:|---:|
| 0 | 28 | 13,438 |
| 2 | 35 | 13,067 |
| 4 | 31 | 15,400 |
| 6 | 44 | 23,307 |
| 8 | 78 | 11,166 |

An independent audit passes all 76,594 states / 129,430 exact policy edges,
checks installed endpoint databases in both directions with sorted streaming
comparison, source/receipt/table digests, admission/phase and root reachability.
No reachable bank match remains unprocessed. None of the five earlier UNKNOWN
probe starts is reachable under this selected initial/worklist policy, so they
are diagnostics rather than the next mandatory roots. The first audit attempt
hit a read-only SQLite ATTACH/DETACH lock; the corrected audit uses independent
read-only cursors and retains that failed harness evidence. The work database
is unchanged by the audit.

The 37,167,104-byte database is
`artifacts/bounded-frontier/reuse-worklist/work.sqlite`, SHA-256
`0ee5778c57c860b838f4699a3cb0e84d4ce7c6df9e5ed4bad52c0cd002c5a39a`.
Independent-audit SHA-256 is
`755f3068b8654607171a927f38fbf9983a6273312913c2800666cc8d42c5156a`.
The research manifest is `artifacts/bounded-frontier/research-manifest.json`,
SHA-256 `6364c38bd8b70bf30ecbb88d8ed42def9cfd7b1cd23e5265dc17412a63665c2d`.
The worklist and each census use an 8 MiB SQLite page cache; production endpoint
collection uses disk marks. Concurrent processes and imported runtimes have
separate memory costs; no measured whole-pipeline cap is asserted.

## Phase-fair continuation on reachable states

A new checkpoint copies and preserves the audited reuse worklist. Sixty-four
snapshot-root-reachable NEEDS states are selected by exact-key SHA-256 rank,
round-robin across phases 8/6/4/2/0 (13/13/13/13/12 roots). Four workers try
seven first, then fourteen only when no checked shorter return was found, using
32m ticks per attempt / 64m maximum per root, cache sixteen and one native
thread/GPU off. The height-eighteen/difference-two candidate and Game are unchanged;
all queries start fresh native caches and no denial set is introduced.

Thirty-five roots give a checked seven-placement return. Twenty-nine give
producer-only LOSE at seven and UNKNOWN at fourteen; they remain in the open
frontier, never exclusions or game-loss facts. All 35 positives pass canonical
compiled Bend, full actual replay, disk-backed endpoint collection/census and
strong candidate-family auditing before installation. The continuation has
251 finite READY roots and 85,357 outstanding states:

| Cell phase | READY | NEEDS | UNKNOWN |
|---|---:|---:|---:|
| 0 | 36 | 14,846 | 4 |
| 2 | 41 | 14,761 | 7 |
| 4 | 37 | 17,190 | 7 |
| 6 | 52 | 24,748 | 5 |
| 8 | 85 | 13,783 | 6 |

Independent audit passes the 64 selected roots / 93 native attempts, all 85,608
current states / 148,172 exact policy edges, installed endpoint databases,
source/receipt hashes and the phase/duration conditions. It verifies every
selected root was an outstanding state of the preserved checkpoint, all UNKNOWN
states have no installed program, and both checkpoints remain unchanged by audit.
READY still means finite return evidence, not winning or safe-family closure.

The first launch failed before search because the reused worker expected a
binary in the new output directory. Its failed source/logs are retained; the
corrected launch copies and verifies that binary before dispatch. No missing-file
error is counted as UNKNOWN or as a query result. Sources, ledgers, reports and
the corrected audit remain under `artifacts/bounded-frontier/fair-search/`.
The continuation database is 42,536,960 bytes, SHA-256
`afc0f4208d5068a33cc65e94e4bcc24520c12ebdc568a1fe4e4c4767f3b6bc91`;
independent-audit SHA-256 is
`54037745cebcbff04cdf6b863849e8347de00efdec9ea623999eaae6b51a3eee`.
`artifacts/bounded-frontier/fair-search-manifest.json` binds the exact inputs and
failed/corrected sources, SHA-256
`0fbdd06f97d01d4fc0c1d98e3f10122d32cd37a43960187bfe0b2806edc94925`.

## Bag-boundary bridge component experiment

The earliest unresolved selected root is `q0001-phase-8`, with exact board/bag
words `[3,3,3,0,1,1,1,7,7,7,0]`. It remains UNKNOWN at fourteen. A separate
canonical seven-placement SolidBoundary18 program from that root is accepted
by compiled Bend and actual endpoint extraction. It reaches 1,353 complete
intermediate states: 705 already satisfy the stronger candidate F, while 648
are solid but exceed neighboring height difference two. This first leg alone
does not establish a return to F.

Four CPU workers query every one of those 648 non-F endpoints once for a
seven-placement return to F, at 32m ticks/cache sixteen/one native thread/GPU off.
The initial 64-root sample gives 22 positives; the remaining 584 give 206 more.
All **228 positive components** pass canonical compiled Bend, full actual replay,
duration-aware extraction/census and independent strong-family auditing. The
other 420 give producer-only LOSE; none has an independent negative certificate
or is promoted to a game-loss fact. The independent bank audit checks exact
intermediate membership, complete query coverage, source/receipt/table hashes
and every positive's endpoint family/phase, across 2,290,849,305 producer ticks.

Two fresh private producer epochs search the first bag to either F or an exact
checked bridge root: first 22 roots, then all 228. Full-word equality follows
128-way hash bucketing; a hash hit alone is insufficient. Each new target gets
a fresh native binary/cache lifetime, preserving the unchanged Game. Both
queries return only producer LOSE (4,830,940 and 4,818,295 ticks); there is no
accepting first leg to compose. These outcomes do not prove absence of other
two-bag strategies or justify excluding the original UNKNOWN state.

The private membership/target libraries pass 8,412 finite assertions across the
1,353 original intermediate states and high-bit changes to every complete-state
field. Those changes preserve the bucket bits and test exact comparison beyond
the hash. Native typechecks and these controls are not universal search or
membership theorems. All private target sources and reports are retained.

A broader, separately replayed Boundary18 first-bag program permits holes at the
intermediate boundary. It reaches 1,550 complete states: 1,144 solid and 406
non-solid. Of these, 654 already satisfy F and 179 match the solid bridge bank.
All 406 hole-containing endpoints pass the existing potential's necessary
seven-placement bound: their physical potential is 1..23, below 4*7. This is
computational evaluation of the proved predicate, not sufficient evidence that
any endpoint can return to F. The program is an intermediate diagnostic only;
no composed return or additional READY root is installed from it.

The exact data and sources are bound by
`artifacts/bounded-frontier/bridge-manifest.json`, SHA-256
`b0e93adf40726d3b140b0396bfda726777102d1cb83d647f83bb3bf3147325f2`.
The independent 648-root bank audit has SHA-256
`38ef2e7e7a158136f88cf69dc579960bcac66c26e47bec6e5a1c0c810b9a5c46`;
finite union-target audit SHA-256 is
`a804e823e64fa6fe60aac34e09363bbd87d908db736dd4e0dab2871ef478bdfe`.
The main continued worklist remains byte-identical, at 251 READY / 85,357 open
states. These experiments add checked intermediate components, not closure.

## Next closure obligation

Query the actual reachable unchecked frontier fairly across all five phases,
trying shorter complete returns before longer bounds. Do not exclude UNKNOWN
states or inherit negative cache facts when target/height/duration changes.
The solid-only bridge bank did not yield an accepting first leg in the two
retained attempts. The subsequent 406-root hole bank yields three independently
checked seven-placement components to F, with 403 uncertified producer negatives.
The union now has 231 exact bridge roots (228 solid and three with holes).
Its Boundary target admits those holes and passes 5,872 compiled-JS and 592 native
finite predicate controls. Searches from the actual unresolved root remain
UNKNOWN at 32m and 128m ticks without the new cutoff. With the target-specific
cap-three cutoff, the producer completes LOSE at 18,175,470 ticks; this is still
not a certified negative or a composed return. See [RETURN-BUDGET.md](RETURN-BUDGET.md)
for the new conditional pruning theorem, checked nonzero-cap example, exact
parameters and validation limits. The authoritative worklist is unchanged.
Next seek a checked first leg covering every draw and compose complete programs,
retaining exhausted and negative producer evidence.
A first-leg target that admits hole bridges must use the Boundary lane rather
than retaining an unconditional solid-endpoint guard. Only final return
endpoints must meet F. Compose and independently recheck complete programs,
including actual root matches, all draws and positive rank descent, before
counting a two-bag return. No such composed return is established for the
actual unresolved root. A separate partial-bag fixture now passes composition:
forced O followed by all 5,040 full-bag orders reaches F in eight placements.
Actual replay, canonical compiled Bend acceptance, 268-endpoint census and four
malformed-graph controls pass. Its start has no established new-game reachability;
see `RETURN-BUDGET.md` for exact data and retained metadata failure evidence.

The new worklist has no safe-set closure certificate. Literal/kernel witness,
decoder/backend and formal stronger-family bridges remain open. The current
105-law/24-example ordinary/default gates pass, with 89 mutation and
twenty negative controls; the unchanged native source retains its passing gates.
The public arithmetic-budget modules are separate
from the unchanged game and canonical native producer. Private experimental
producer changes remain under ignored artifacts. Optional BendTT, extra skill tools, GPU and root merge gates
remain unrun. The all-order infinite-play goal remains active.


## Subsequent actual-root recovery experiments

`ROOT-RECOVERY.md` adds six checked components from twenty-nine previously
unqueried solid inputs, then ten from 128 newly observed endpoint hints. The
bank has 247 exact roots, with maximum potential three. Both enlarged first-leg
targets (237 and 247 roots) complete producer-negative queries, with no actual-root
return certificate. Direct current-piece sharding produces 545 UNKNOWNs at
896m total ticks and leaves all seven obligations open. The isolated terminal
observer matches baseline footers; hints are not certified negatives or an
exhaustive reachable set. Independent bank, selection, transcript and target
controls pass, as does the canonical native suite. Two component RSS probes are
about 10.3 MB; aggregate pipeline memory is not thereby bounded. The main
251-READY / 85,357-open checkpoint remains unchanged, with zero exclusions.
All current bridge inputs have phase six; modular recovery must account for the
next phase four rather than recursively reusing the same exact-state bank.


The later [regional exploration](REGIONAL-RECOVERY.md) retains unsuccessful
fourteen-placement bridge reuse and rejected producer tuning. It also tests a
two-region policy restriction against actual global play. Finite controls pass,
but both bounded local synthesis passes remain UNKNOWN and no regional closure
or general embedding proof is established. The main checkpoint is unchanged.


A separate full-game [pressure probe](FULL-PRESSURE.md) now accepts finite
returns from init and q1 to a broader endpoint predicate, with actual non-prefix
clears. This changes neither the solid/smooth target nor its unresolved queries.
The private pressure reports are independently audited and are not entered into
this original worklist. Their broader family also lacks a closure certificate.


The init-rooted [pressure worklist](PRESSURE-WORKLIST.md) now contains twenty-two
independently replayed finite programs after bounded phase-fair search and
preserved retries. Its broader family has 14,541 open obligations and no closure
certificate. It remains separate from the unchanged original solid/smooth
checkpoint; UNKNOWNs supply no exclusions or game-loss claims.


[Checked parent repairs](PARENT-REPAIR.md) now lower the endpoints of four exact
initial-frontier programs while preserving the pressure admission family. A
separate audited checkpoint has 5,411 open obligations. The old nineteen UNKNOWN
roots are detached only from the changed partial policy, with no losing-state
exclusions. All prior solid/pressure checkpoints are preserved; complete entry
and safe closure are still missing.


A separate [uniform eight-row family](UNIFORM-PRESSURE.md) now has a checked
entry and thirty-one independently replayed finite programs, with 25,981 open
obligations. A score-only alternate producer solves two exact UNKNOWN roots
without changing the target or their original budget. This supplies neither
closure nor game-loss exclusions; all prior worklists remain preserved.


Later [local online repairs](LOCAL-POLICY-REPAIR.md) retain the separately evolved
uniform-family candidate's 37 checked roots and add seven continuations. Its
current checkpoint has 44 READY / 43,794 NEEDS, with exact all-order component
replays and no exclusions. Changed parent responses detach seven queried UNKNOWN
boards while preserving all established continuation roots. The unexpanded
frontier, complete initial continuation coverage and closure remain open; the
original solid/smooth worklist and all prior snapshots remain unchanged.
