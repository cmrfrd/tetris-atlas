# Checked two-bag solid entry

There is now a computationally checked online strategy from the actual empty
20x10 game for **every ordered pair of seven-bags**, ending with an exhausted
bag, contiguous occupied prefixes in every column and height at most six.
It covers **25,401,600 ordered pairs**. This is a finite entry result. The
endpoint family is not yet certified closed, so infinite play remains open.

The target game and Game.bend are unchanged: hard drop only, no hold, no future
preview, and actual bag consumption/refill. All first-bag decisions branch on
the current piece before the next draw. At the exhausted boundary, select a
second-bag program by the actual complete board/bag state. Each selected program
likewise fixes its response before future draws. No full permutation selects
moves or a continuation program.

## Concrete program and exact family

The previous original-entry corpus had 1,344 checked continuations but missed
72 of its 1,416 endpoints. Restricting initial entry to those 1,344 boards gave
only an untrusted negative search result. The new experiment enlarged its target
with reflected root hints: 2,533 distinct complete states, comprising the 1,344
originals and 1,189 new mirrors. Membership selects a hash bucket, then compares
all eleven words. A hash hit alone is not membership.

The new initial program reaches **1,133 distinct height-four solid boards** for
all 5,040 first-bag orders. Of these, 955 have original checked continuations;
178 need reflected programs. Every required reflected program was constructed
from its source certificate, then independently replayed with actual Game and
accepted by compiled pure Bend ReturnDag. Piece identities, remaining masks,
orientation aliases, columns and references are transformed. Catalog matching
uses actual packed shapes, including J's naming convention. No reflection theorem
or approximate state quotient is assumed.

The initial program also passes compiled pure Bend checking against **Atlas
containing exactly these 1,133 exhausted continuation starts**, as well as the
ordinary solid-height-four target. Before that stronger check, unreachable stored
positive subgraphs were removed and references renumbered. The result is checked
after rewriting: 4,851 reachable rows / 504,504 bytes, down from 6,341 stored rows /
659,464 bytes. The complete online first-bag coverage remains 5,040.

A separate composition audit replays every selected graph, checks exact root
membership at every reachable first-bag endpoint, binds every report/table/Bend
acceptance digest, and recomputes path weights. Each continuation covers all
5,040 next-bag orders to solid height six. There are no missing first-bag endpoints
in this new policy. The old 1,344/1,416 corpus coverage remains a historical result
for its original policy; the new policy avoids requiring its 72 missing programs.

## Configuration and identities

The isolated producer and all generated artifacts remain under ignored
`artifacts/solid-macro-refinement/`, based on `afe29f1f`. No tracked producer,
proof statement, game, Rust source, toolchain pin or dependency changed.
Bend 2.0.40 / revision `0e2f38f759cc830849e489307f3d256a7d148288` and Bun 1.3.9
remain pinned. Game.bend SHA-256 remains
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`.

The initial search uses depth seven, endpoint H=4, cache power sixteen, a
32m-tick cap, one native CPU thread and GPU off. It completes in 11,495,948 ticks /
3,488,600 placement calls. One observation is 5.04 seconds wall / 4.61 CPU /
10,780,672 bytes producer RSS. These are component observations, not an isolated
throughput comparison or whole-pipeline memory bound. Four workers checked the
178 required reflections; source graphs are reused for the other 955 programs.
The initial source passes the unchanged ordinary checking limit. Pure Bend
concrete graph evaluation is separate from that source/typechecking gate.

Key SHA-256 identities:

| Artifact | SHA-256 |
|---|---|
| Composition manifest `mirror-entry/composition.json` | `be01f8d4e2f213e8b82a410982983042697e3265f5db943b0eccfdf4efcb73cc` |
| Reachable-only first-bag table | `cf48714b926db9d582a3316e170d2989e6b595a641f8679aec541ce24410c41e` |
| Explicit-family Bend acceptance | `56b9303c96b7b18e2a190a64d397a3c4529d5ea6fb6b7d197ba51411f5998f9a` |
| Producer binary | `eac727d38aeccc00af549f10a0b49b5032eee506b5506d7a45b3050f884df89f` |
| Compiled pure Bend graph checker | `a94f81c1a4bc8cd246ab4edbffdd66cd370696e879c5ca696ca011df607169ad` |

`compose-entry.mjs`, `check-entry-family.mjs`, `reflect-needed.mjs`, the source
snapshot, target/provenance list, all raw searches and all per-program acceptance
reports are retained there. The manifest names every selected continuation.
Host replay streams fixed-width rows and uses disk references. The optional pure
Bend lane materializes one bounded graph at a time; it does not expand the whole
two-bag tree. Concrete files, decoders, transforms and compiler-backend
correspondence are not new formal theorems.

## Controls and unresolved gates

Four composition controls reject a missing continuation, substitution by another
valid program, a stale Bend acceptance binding and a wrong initial mask. A
required reflected positive passes both replay paths; omission of the current J
and substitution of the original unreflected valid root reject in both host and
compiled pure Bend. The explicit Atlas check rejects removing a reachable target
or replacing target exhausted masks with 127. No timeout/import failure is counted
as a rejection.

The unchanged root proof closure has 96 public laws / twenty examples and the
previously passed default/native suites. This increment adds computational
witness evidence, not a literal all-two-bag law in PROOF.bend or a BendTT kernel
verdict. Optional BendTT, external skill tools, GPU/remote and unrelated Cargo/
performance merge gates remain unrun. Root/scoped guides, GRAPH-RETURN.md and
PERFORMANCE.md were reviewed; their existing evidence and measurement boundaries
still apply.

A separate scope probe of the old 72 missing roots at H=20/depth seven reports
21 producer WIN and 51 producer LOSE; seventeen of the 21 also report WIN at H=7.
Those extra programs have not been emitted/accepted and are not added to a corpus.
Four evenly spaced samples of the 51 negatives remain UNKNOWN at depth fourteen,
H=6 and 32m ticks each. All negatives are uncertified; none refutes general
survival. `height20/`, `bounds/` and their hashed run manifests retain these probes.
The alternative unrestricted first-bag program has the same exact 1,416 endpoints
and 4,738 already-covered incoming orders as the earlier policy, so it supplied
no new continuation starts; the mirrored target is the effective refinement.

The next required result is closure of the later endpoint family, or a checked
online return from it to a suitable previously certified family with positive
progress. Keep all five bag cell-count phases. Fourteen placements leave occupied
cells six modulo ten; this phase cannot be identified with the first-bag phase
eight. A finite entry into an unclosed height-six family does not prove the goal.


## Exact second-boundary census

The checked composition now has an exact disk census of its later endpoints:
**226,027 distinct complete states** after fourteen placements. All are normalized,
exhausted, solid and height at most six. Their occupied-cell counts are six
modulo ten, as required for this bag phase.

| Occupied cells | Distinct states |
|---:|---:|
| 6 | 4,032 |
| 16 | 74,451 |
| 26 | 95,983 |
| 36 | 47,272 |
| 46 | 4,289 |

The census accounts for all 25,401,600 ordered pairs by propagating exact path
weights through each selected ranked graph. Four workers stream 1,363,335
physical terminal records / 65,440,080 bytes, rather than retaining an expanded
path list. Each 48-byte record contains all eleven actual state words plus its
path weight. The collector replays the actual draw/play and referenced successor,
checks exhaustion, full-row normalization, prefix columns, height and phase,
and checks each program's 5,040 paths and incoming first-bag weight.

The independent merger validates every record and input digest, then aggregates
on an exact 44-byte state key in SQLite, retaining the bag word. It reads at most
4,096 records / 196,608 bytes per input chunk with an 8 MiB SQLite page cache.
Construction stays under a partial database name until counts and integrity
checks pass. Truncation, wrong phase, wrong bag mask, nonprefix columns, height
seven, uncleared full rows and zero weights reject. No approximate hash membership,
height-only key or unproved quotient merges states.

The final database is **12,992,512 bytes**, SHA-256
`42e5c90d53ffc5702351e1b03c29f4e0be7c34393d9ab3b34f5661136325099e`.
`second-frontier/census.json` has SHA-256
`c499cb0a5f2189f968cd167e2902c1343c236202bf264ff5df25ec450841e73b`.
The selected individual continuation graphs contain 3,328,025 stored rows /
346,114,600 binary bytes in total; these reuse existing source files and have
not been globally hash-consed. This is certificate storage, not working memory.

The four-worker collection observed 23.59 seconds elapsed and a maximum of
73,416,704 bytes RSS per shard process across 1,133 measurements. The separate
SQLite merge observed 7.39 seconds wall / 6.51 CPU and 54,673,408 bytes RSS;
SQLite version is 3.54.1. These are component observations, not a hard whole-
pipeline RSS cap, an isolated speedup comparison or a formal memory theorem.
Raw resource logs, sources, record hashes, streams, database and control results
remain under `artifacts/solid-macro-refinement/second-frontier/`.

This gives concrete starts for subsequent continuation/closure work. None of the
226,027 later states has acquired a new survival guarantee merely by inclusion
in the census. The family cannot be equated with the first boundary: it has a
different cell-count phase. The all-order infinite-play goal remains open.
