# Reachable frozen-bank reuse across every bag phase

Fresh exact-root reuse adds **588 checked finite programs**, bringing the
selected continuation worklist to **699 programs across all five cell phases**.
The complete repaired initial entry is unchanged. Independent full reconstruction
passes. The selected graph has a 627-program cyclic component, but every program
also has an uncovered endpoint: its largest closed subset is empty.
This is not a safe-family or infinite-play certificate.

## Freeze the inputs and reuse only actual reachable roots

The source is [ENTRY-REPAIR.md](ENTRY-REPAIR.md)'s 111-program worklist, SHA-256
`de0b4079d6f22f2ae996a3a3402120b8e020e8eb20c10c56911bbfb3920d899d`.
Its actual empty/full-bag init entry still covers all 25,401,600 ordered bag pairs
and reaches 879,133 exact second-boundary boards. No entry program, source state,
historical query or selected earlier program changes in this experiment.

An immutable catalog collects exact exhausted-bag, height-eight, depth-seven
root hints from 1,831 small program metadata files and eleven named earlier
production checkpoints. It contains 1,910 distinct roots / 1,975 distinct
table-and-root hints. The selected repaired two-bag entry choices have priority,
then other accepted metadata and checkpoint hints. A metadata label is not
treated as current acceptance. This is the enumerated frozen catalog, not an
exhaustive index of every older corpus or internal proof subgame.

Only a root already present as NEEDS/UNKNOWN in the current reachable worklist
can be installed. Each hint is converted without changing its original table,
root, moves or start, then receives fresh canonical compiled Bend, strict actual
all-row endpoint replay, complete disk census and independent enumeration of
all 5,040 next-bag orders. Every installed program passes all those checks.
No hint fallback, failed reuse or native search is needed in this run.

Four validators operate independently, with sixty-wall-second caps per component
subprocess. The target stays exhausted bag, actual height at most eight, and
each fixed five-column half with at most forty cells and deficit at most twenty.
All intermediate moves use the unchanged twenty-row hard-drop Game, no hold or
lookahead and actual bag consumption/refill. A boundary program is selected by
the exact current complete state before the next draw; its responses remain
fixed before later draws. No full future permutation chooses an earlier move.

Reuse rotates through phases 2/0/8/6/4. The source already has phase-six and
phase-four programs; three nonempty waves suffice:

| New-program phase | Newly checked programs |
|---|---:|
| 2 | 35 |
| 0 | 27 |
| 8 | 526 |

The new endpoints make additional exact catalog matches reachable. Iteration
stops only when no current pending state matches an unprocessed frozen root.
Independent audit confirms that no NEEDS/UNKNOWN state matches this catalog at
termination. This finite reuse fixed point is not Tetris policy closure.

## Exact checkpoint and proof-data coverage

`artifacts/compact-bank-closure/checkpoint/work.sqlite`, SHA-256
`7bdbbc5a8357deaa60ded504ce3b570da70b25ca9294998fe484b89905f0bf85`,
is a separate 98,869,248-byte checkpoint with 985,424 distinct complete states
and 614,635 exact seven-placement edges. It retains all 111 earlier programs,
all old states/edges and every historical attempt, with no admission exclusions.
The 588 additions contribute 512,162 edges and 28,680 new states.

| Cell phase | READY | NEEDS |
|---|---:|---:|
| 0 | 27 | 13,438 |
| 2 | 35 | 13,067 |
| 4 | 31 | 64,478 |
| 6 | 80 | 883,047 |
| 8 | 526 | 10,695 |

Total: **699 READY / 984,725 NEEDS**. READY means a checked finite return from
that exact root, not a guarantee of surviving later bags. Historical UNKNOWN
attempts remain preserved, and the source repair's detached board is never
filtered at admission; if reached again, its unresolved history remains visible.

The new programs have **2,963,520 fresh component order cases**. These are
conditional next-bag replays, not an expansion of every multi-bag history from
init or complete coverage through additional bags. The original two-bag entry
and its earlier acceptance receipts remain unchanged.

Independent reconstruction rebinds all 699 current program/table/receipt/census
identities and every all-order endpoint set. It reconstructs each installation
in wave order, requiring the root to be already reachable/pending before its
promotion. The complete state and edge unions, old query rows and initial
frontier match in both SQL set directions. Recomputed geometry, bag phases,
statistics and database integrity pass. Disk reachability from the fixed initial
frontier covers every represented state in six rounds.

Four compiled codec workers check all 588 new root frames and 512,162 endpoint
frames, with both round trips and physical column order: 512,750 records total.
The independent audit matches those exact wire bytes back to every source
root/census frame in installation order. No board or bag bits are discarded
outside the proved exhausted/height-eight domain. Native/file formats and
`Tetris/Game.bend` remain unchanged.

## Cycles are present; universal closure is absent

Read-only SQL greatest-fixed-point elimination starts with the 699 selected
program roots and removes any root with an endpoint outside the current set.
All 699 have an immediate endpoint marked NEEDS, so all are removed in the first
round. Each removal records a concrete exact parent/child edge witness, bound
to the complete actually replayed endpoint census. Independent audit verifies
every witness. This establishes no nonempty closed subset **for these fixed
selected program choices**; it says nothing negative about other placements,
programs or Tetris survival from those boards.

An independent Python reverse-dependency computation agrees with SQL. Both
implementations pass abstract positive closed-region/two-cycle controls and a
cycle-with-an-exit control. SCC analysis of the 4,027 arcs between selected roots
finds 73 components, one cyclic component of 627 roots. That large cycle still
has exits to uncovered states; existential cycling does not cover every legal
draw. Elimination changes only temporary analysis tables, not worklist labels
or game admission. No state becomes LOSE or excluded.

Semantic full-audit controls reject an omitted old state, omitted current edge
and unsupported closed-set claim. The frozen-bank stop condition and all
historical query preservation are checked separately from closure. The smallest
selected uncovered endpoint count is 261, so a single isolated leaf fix would
not close any current program. `repair-priorities.json` retains exact roots and
counts to guide new policy/continuation work.

## Resources, gates and next obligation

Fresh reuse/validation takes 99.18 observed seconds with four pipelines. The
codec workers take 3.44 seconds; selected-graph analysis takes 1.22 seconds.
The final independent audit takes 46.81 seconds / 116.70 MiB process peak RSS.
There is no new aggregate RSS measurement or controlled speedup claim. All
search-independent source copies and database hashes remain bound. Propagation
runs no new native candidate search; the integration gate runs its usual controls.
The controller caps the catalog/program count at 4,096,
states at 1,500,000, and checks output/free-space admission before each wave
against two-GiB output and two-GiB free-space thresholds. No configured stop is
hit. These are component/installation controls, not a hard aggregate storage
or RSS bound. SQL connection caches are eight MiB and temporary SQL
storage is file-backed; large hashes stream in one-MiB chunks.

The stronger final audit binds the compiled wire run as well as complete program
and union reconstruction. Its earlier successful pre-wire audit and the graph
analysis before SQL fixture checks were added are retained alongside the final
checks. These are coverage refinements, not failed proofs or relaxed contracts.
Exact source versions, inputs, settings, receipts, witnesses, controls, raw logs
and resources are under `artifacts/compact-bank-closure/`; `manifest.json` binds
the delivered identities.

Native integration passes again. Public proof/Game/native sources and toolchain
are unchanged from `1f1a7e87`; the passing ordinary suite at `191f148a` still
applies: 114 public laws / 25 examples / 34 core and 72 spec mutants / 26 negatives.
Ordinary proof limits stay ten CPU / sixty wall seconds. Pinned Bend and
proof-building workflows are retained; no new public law or dependency is added.
Optional BendTT kernel, external lawcheck/statechart, GPU and root Cargo/merge
gates remain unrun. Root/scoped guides, RULES and BoundaryKey interfaces need no
workflow change. This remains compiled-Bend/host computational evidence, with
decoder/backend and formal Rust correspondence obligations open.

All matching roots in this frozen catalog are now used. Further progress needs
additional actual continuations, alternative response choices or reuse beyond
this root-only catalog; the existing cycle cannot establish infinite play.
New choices must still pass exact replay and complete closure/entry audits.
The 984,725 pending states, a certified non-losing closed set and infinite play
remain open.

[EXACT-TARGET.md](EXACT-TARGET.md) records the next fixed-target experiment.
Two complete checked alternatives redirect some order cases into these roots,
but do not remove an uncovered endpoint. Fourteen fixed-prefix counterstrategies
show where final-three-placement repair cannot suffice. The checkpoint and its
fixed-choice closure result above remain unchanged.

[EXTERNAL-TARGET.md](EXTERNAL-TARGET.md) later adds a fresh checked continuation
in a separate copy: 700 READY / 984,724 NEEDS, 1,427 new edges and no new states.
Its exact file-backed target and leaf-inclusion checks preserve this frozen
checkpoint and initial entry. The selected closed subset remains empty.

[PHASE-REUSE.md](PHASE-REUSE.md) subsequently adds nine fully checked programs
in another monotone copy: 709 READY / 984,715 NEEDS, 13,537 new edges and zero
new states. All 709 selected programs still have unresolved exits; the original
checkpoint and the selected-closure results above remain intact.

[BANK-FOLD.md](BANK-FOLD.md) subsequently selects checked partial components
without raising the import cap and adds one more full continuation in a separate
copy: 710 READY / 984,714 NEEDS, with zero new states. Exact selected closure
remains empty; this frozen checkpoint and its witnesses remain unchanged.

[CURRENT-PIECE.md](CURRENT-PIECE.md) later accepts eighteen captured first-piece
responses and three full seven-piece returns. Its separate checkpoint reaches
713 READY / 984,711 NEEDS with 4,420 new edges and no new states. The selected
closed subset remains empty; all earlier checkpoints stay immutable.

[PHASE-SIX.md](PHASE-SIX.md) subsequently checks one high-incoming phase-six
return used by 132 older programs. A separate checkpoint reaches 714 READY /
984,710 NEEDS, with 1,120 new edges and no new states. Exact selected closure
remains empty; different responses and full safe-family closure remain open.
