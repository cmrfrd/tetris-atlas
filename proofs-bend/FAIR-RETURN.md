# Bounded current-piece sharding and positive-task reuse

The active goal is a closed non-losing family with actual empty-board membership
or guaranteed entry, for every legal seven-bag order without hold or lookahead.
This experiment supplies ten more checked finite continuations. It does not
establish whole-frontier continuation, safe-family closure or infinite play.

## Exact online decomposition

From an exhausted frontier state, consider each current piece independently.
For that piece, enumerate actual successful Game.play outcomes, deduplicate exact
complete successor states and order them by the existing native score. A positive
six-step program from any one successor supplies a response before any future
draw is known. All seven current-piece obligations must succeed to make a
seven-step root. Unavailable choices remain explicit when handling partial bags.
The present experiment starts only from exhausted masks with all seven choices.

The coordinator caps each candidate query, tries other placements after UNKNOWN,
and retries incomplete candidates at larger budgets. UNKNOWN never becomes
LOSE or a completed negative memo entry. The native depth-first core is unchanged;
fairness here applies to the outer current-piece placement alternatives, not
recursively to every internal search node. This is an untrusted producer. A
positive plan counts only after emission, actual-transition replay and compiled
Bend checking of the complete assembled program.

## Frozen sources and bounded configuration

All experiment code and outputs are retained under ignored
`artifacts/solid-proof/fair-return-probe/`, based on `9b8a6604`. Its copied
NativeDagMain/NativeDag/NativeSearch/NativeIO, Rules and Game sources are unchanged
from the passing source gate. Native binary SHA-256 is
`115e8db47ee33b3dbd161cc8b97671d785b173038e1bb34eeda115abae748d14`.
Bend/Bun remain pinned in `toolchain.env`; no tool or dependency was installed.
The tracked CLI, native scheduler and Game.bend are unchanged.

A bank extracted 4,000 exact rank-six tasks from the previously replayed shared
590-program graph. Keys include every board word and the remaining bag; rank
and fixed SolidBoundary(height=6) are bound separately. Each bank address was
checked against the actual row bytes. The initial scan of 809 unresolved roots
examined 131,056 distinct successful first moves, finding 169 current-piece
obligations with a known positive child. No entire root was settled by lookup.

Sixteen roots with the most known children, ties by frontier index, were selected.
They had 33 known branches and 79 missing current-piece obligations. Four CPU
workers used the frozen Bend native producer, one thread each / GPU off, cache
power 16 and six-piece child horizons. Each missing current-piece obligation
received at most 32m total native ticks. Successive per-candidate caps were
100k, 500k, 2m and 8m. All queries use fresh fixed-target caches. A different
candidate or budget can be tried after UNKNOWN; no full future order selects a
current response.

## Accepted finite programs

The first pass completed 2,428 queries: 59 WIN and 2,369 UNKNOWN, with no reported
LOSE/error. The 79 obligations ended with 59 positive children and twenty UNKNOWN;
**six of the sixteen complete roots** had all seven responses. Total native work
was 1,057,377,777 ticks. Coordinator wall time was 38.62 seconds with four workers;
this selected sample and aggregate work are not a controlled speedup comparison.

All 59 positive child programs were emitted and accepted by actual replay and
the compiled pure Bend checker, each for all 720 remaining-piece orders. All six
complete roots were assembled from reachable child rows, with every reference
rewritten, exact task sharing and a new seven-choice root. Their complete
19,095 rows pass actual replay and compiled Bend checking for all 5,040 next-bag
orders from each exact requested start. `children/`, `roots/`, `search-run.json`,
`search.jsonl`, `queries.jsonl` and `summary.json` retain identities and evidence.
Search-run SHA-256 is
`f04700d9d6cee1ff8e90e7406180f59e9a71597c463abaf586511a0e183c7b41`.

The accepted child programs extended the lookup bank to 4,059 exact tasks. A
rescan yielded no further complete root, but three selected starts had six known
responses. Only their missing responses were retried, with three workers,
per-candidate caps 8m/32m and at most 128m per missing piece. Prior UNKNOWNs stayed
eligible; a previously attempted cap was not repeated. Roots 314 and 490 found
positive missing children after 2,413,112 and 4,370,000 ticks; root 986 exhausted
128m and remains UNKNOWN. The eighteen focused queries used 134,783,112 ticks.
The two new children and both assembled roots pass actual replay and compiled
Bend checks. The latter store 5,844 rows. `focused/` retains all attempts.

Reflecting two newly accepted programs gives two further original-frontier roots,
503 and 548. Their 4,832 transformed rows pass both actual replay and compiled
Bend checking. No reflection theorem is assumed. An initial relocated transformer
had incorrect relative imports and failed before creating output; its source and
diagnostic were retained, imports corrected, and no failed run counted as accepted.

At this checkpoint, the ten additions are indices 314, 386, 411, 490, 503, 548,
557, 967, 1075 and 1084. Exact index/start/report/table/Bend-acceptance coverage
totals **617 of
1,416 first-frontier roots; 799 remain unresolved**. `corpus-v7.json` has SHA-256
`fb5d3b6d415cb0fa4eb09bc3fa9c8f073b82639c0cafbfff8e3647ed3a3cf270`.
Under the original first-bag policy, these roots cover 2,376 of 5,040 first-bag
orders and 11,975,040 ordered two-bag pairs with their next-bag responses.
The remaining 2,664 first-bag orders still reach uncertified continuations.
`entry-coverage-v7.json` recomputes exact path weights through shared nodes.

## Lookup index and memory boundary

A final streaming index covers all 617 complete programs plus the 61 accepted
child programs: 678 source programs / 1,953,079 stored rows. It finds **4,183
unique exact rank-six tasks**. Each token binds its source report, table row and
acceptance identity; it is a lookup hint, not a trusted replacement for replay.
`known-v3.json` and `known-rank-six-v3.jsonl` retain the complete index. Bank digest:
`a07bbda5ff5a68a4cd97194ef4232b36dafcdc0670d917b638d9ffbbcb748f0d`.
The remaining 799-root scan has 177 known current-piece responses but no newly
complete root. One root has six known responses; higher coverage is still open.

The index uses 4,096-record chunks and measured 0.64 seconds / 23,904,256 bytes
process RSS. Separate resource probes of one winning and one exhausted child
query each measured 10,240,000 bytes native RSS at cache power 16. Their work was
2,413,112 and 8m ticks; wall times were 0.33 and 1.04 seconds respectively. Exact
inputs, commands, hashes and raw resource logs are retained. These are component
observations, not a hard memory cap or measured aggregate pipeline peak. Four
workers bound concurrent native queries; the optional compiled Bend adapter
still materializes one bounded shard. The old shared-corpus size measurements
remain specific to the original 590-program corpus.

## Validation and remaining work

All 61 new child programs and ten complete root programs pass actual replay and
compiled Bend checking. A valid composed root is accepted by both checkers; five
isolated defects are rejected by both: missing J response, another piece's child,
early finish, wrong rank and an incorrect requested bag mask. `controls.json`
binds the tested report, scripts and checker. No timeout counts as rejection.
`final-audit.json` checks unique root/child coverage, all query budgets and every
rank-six bank token against its exact source-row bytes.

The generic typed graph soundness theorem already covers these graph shapes.
Large-instance file decoding, assembler/host/backend correspondence and native
search correctness remain unproved; these are computational acceptances, not
imported literal witnesses or an additional kernel verdict. Ordinary/native
source suites retain the passing `d4b587b5` gates and were not rerun because
tracked proof/runtime sources did not change. Optional BendTT/external skill,
GPU/remote and unrelated Cargo/performance merge gates remain unrun. Agent guides
and RULES were reviewed; their existing workflow and law coverage still apply.
A limited follow-up literature query supplied no new matching primary witness
used here; the earlier scope audit in SOLID-BOUNDARY.md remains unchanged.

A useful next refinement is to avoid spending search on impossible solid targets.
One candidate potential is `m = OR(column & inc(column))` across ten columns and
`p = sum(popcount(m & ~column))`. `POTENTIAL.md` now proves in ordinary Bend
that an actual successful hard drop
reduces the physical count by at most four, and an actual successful history
reaching solid columns in at most d placements is never excluded by the strict
cutoff `4*d < p`. Exact interpretation and full-row/clear invariance are proved
as well. NativeDag now applies this physical-count predicate only to solid
targets. Its native integration, paired A-B-B-A comparison and all fourteen
positive sample replays pass; see `POTENTIAL.md`. Resource exhaustion remains
UNKNOWN and negative producer decisions are not certified impossibility results.


A finite probe checks 983,040 successful placements from 4,096 seeded normalized
eight-row bitboards and 4,096 forced-full-row collapse operations on raw 32-bit
boards, with no counterexample in that domain. It uses seed 1371599230 and retains
source/input identities in `potential-probe.json`. The boards are not asserted reachable from
init, and sampling does not establish either lemma. A separate negative control
inserts a four-cell horizontal I beneath an overhang after an actual opening S
drop, decreasing the potential from eight to zero. The cells do not overlap, but
this is not a legal hard drop; nonoverlap/four-cell-count facts alone do not imply
the proposed step bound. Any heuristic experiment must keep skipped cases
distinct from certified losses. Recursive fair sharding and reuse at smaller
ranks are also open. None substitutes for the required all-order closed family and actual init entry across all five
bag-boundary cell phases.


The subsequent proved-cutoff experiment is recorded in `POTENTIAL.md`: 727 further
programs pass actual replay and compiled Bend graph checking, bringing accepted
coverage to 1,344 / 1,416 roots with 72 unresolved. The original first-bag policy
covers 4,738 first-bag orders / 23,879,520 conditional two-bag pairs. Corpus-v8
preserves the earlier programs and binds every new start/report/table/acceptance
identity. This refinement changes NativeDag's solid-target cache-miss behavior;
the frozen sharding experiments above retain their original source identities.
The 4,183-task bank and shared-590 size measurements above remain checkpoint-
specific. Whole-frontier continuation and closed-family survival remain unproved.


## Thirteen-placement recovery sharding

The later `ROOT-RECOVERY.md` experiment applies outer placement fairness to the
actual H18/D2 unresolved root. All 545 capped thirteen-placement child queries
remain UNKNOWN despite 896m total ticks. No positive child or complete parent
results, and the old six-placement bank does not certify those tasks. Exact
candidate/budget audits and component RSS measurements are retained; recursive
fairness, phase-aware modular continuation and safe-family closure remain open.
