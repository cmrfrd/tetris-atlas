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

The current native DAG producer tests targets only at remaining depth zero,
and the exact graph checker permits terminal references only at rank one.
Thus a depth-fourteen query must continue past a valid seven-placement return.
The existing tree semantics already allow Finish at an admitted target and the
graph soundness guarantee is an upper depth bound with a nonempty root. A next
formal increment should support explicit bounded-duration graph returns while
preserving positive progress, actual successors, all legal draw choices and
strict default behavior. This could check one- or two-bag return strategies
without expanding successful first-bag returns through an unnecessary next bag.
`BOUNDED-RETURN.md` now supplies that separate pure checker, four ordinary Bend
laws and two literal early-return examples. A separate native binary and explicit bounded file/replay mode are now
integrated and tested with actual mixed seven/fourteen-placement programs. Exact
duration remains the default. The naive depth-fourteen height-six probe exhausts
32m ticks, so `VARIABLE-FRONTIER.md` now supplies actual disk-backed duration-aware endpoint
collection with independent finite controls. Shorter-return search ordering and
feeding these endpoints into the worklist remain the next implementation
obligations.
Later-family closure and infinite play remain open.
