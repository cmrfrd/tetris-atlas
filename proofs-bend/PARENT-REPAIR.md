# Checked parent-policy repairs

Four checked replacement programs now keep their bag-end successors below height
nine with half-board deficit at most twenty. Recomputing reachability from the
unchanged empty-board program yields a new open checkpoint. This is a finite
policy repair, not a closed safe set or an infinite-play proof.

## What changed

The admission family remains the one in `FULL-PRESSURE.md`: exhausted bag,
height <=17, and cells <=40 / deficit <=48 in each fixed five-column half.
Deficit is five times maximum column height minus physical occupied cells.
Game, bag rules, legal placements and all canonical row clears are unchanged.

The private producer uses a stricter endpoint target for discovery: height <=8
and half-deficit <=20, retaining the half-cell cap forty. This changes only
private `Rules/Return.bend` and the query's height argument. It supplies no
mid-bag restriction or blacklist. Each query uses a fresh native cache. The new
family is a proposed search target, not a newly established safe invariant.

The four parent roots are precisely the already expanded first-bag endpoints
in `PRESSURE-WORKLIST.md`. Their exact eleven-word states and prior program
digests are in `artifacts/pressure-repair-20/starts.json`. The first three names
map to prior q0002/q0003/q0004; p3 maps to q0001. They are not arbitrary raw-board
test positions: all four occur in the unchanged initial program's checked
root-reachable census.

| Parent | Old endpoint count | New endpoint count | Old maximum height | New maximum height | Old maximum half-deficit | New maximum half-deficit |
|---|---:|---:|---:|---:|---:|---:|
| p0 | 521 | 562 | 14 | 8 | 44 | 20 |
| p1 | 1,046 | 1,093 | 11 | 8 | 36 | 20 |
| p2 | 807 | 812 | 13 | 8 | 38 | 19 |
| p3 | 955 | 1,013 | 13 | 8 | 35 | 20 |

All four programs respond online to every next-bag ordering. Three finish within
eight million ticks; p3 exhausts that budget and succeeds on a separate fresh-cache
sixty-four-million-tick retry. Four-worker discovery uses seven placements,
power-sixteen caches, eight MiB emitted-byte caps and sixty wall seconds per
command, with GPU off. The source and live headers bind each actual budget and
height. A separate tighter empty-board entry program also checks, but it is not
used in the splice: retaining the original seed keeps the exact four parent
obligations fixed for comparison.

## Acceptance and unchanged admission

Each new program has actual Game row replay, unchanged canonical compiled pure
Bend graph acceptance at Boundary(8), a complete all-row deficit-twenty audit,
and disk-backed reachable endpoint extraction/census. The stricter audit counts
cells independently and checks the compiled private Bend target. These are
computationally accepted finite programs with the existing decoder/backend
limits, not literal BendTT kernel verdicts.

The splice retains each program's actual report and target metadata. It does
not relabel Boundary(8) reports as Boundary(17) producer outputs. A separate
admission audit replays every stored row again and checks each terminal against
the independent old deficit-forty-eight predicate and its unchanged compiled
Bend target at height seventeen. Consequently every installed endpoint still
satisfies the original candidate's admission contract. No inferred or sampled
target-refinement bridge substitutes for these complete terminal checks.

The optional bank retains twenty-two prior program roots, replacing the four
selected parents. Only roots actually reached by the replacement choices are
reused. The original seed and four replacement programs are selected; the other
old programs are no longer reached in this partial macro-policy graph. Original
checkpoints and all UNKNOWN search results remain byte-identical and available.

## Recomputed checkpoint

The new checkpoint is `artifacts/pressure-repair-20/checkpoint/work.sqlite`,
SHA-256 `9115548e6ce12a185c7d619057559c796462091e5cc3e5131c1e4c9928e8dda1`.
It has five READY programs, 5,411 NEEDS states and 5,423 exact endpoint/duration
edges. Its 5,416 complete states occupy 1,900,544 bytes in SQLite. The seed is
at phase zero; phase eight has four READY and 1,939 NEEDS; phase six has 3,472
NEEDS. Later phases remain obligations beyond these open states.

All nineteen prior UNKNOWN roots are absent from this recomputed partial graph
because selected parent responses changed. This is neither an exclusion nor a
claim that those boards are losing or unreachable in Tetris. If later policies
reach them again, they remain open obligations. The old 22-READY / 14,541-open
checkpoint is preserved at SHA-256
`d1a1c51c2c5cf1924f4989e1e7af256d5ab08eced2f9f8b0b46a253168edb2db`.

The smaller represented frontier is not evidence of lower total proof/search
cost: this repair detaches deeper old branches and leaves replacement branches
unexpanded. In fact, the four immediate endpoint counts increase by 151 in total.
Only four of the 1,943 original initial endpoints have continuations here, as
before. The meaningful established change is a lower-height/deficit response
for those four exact roots, with every required current-piece choice checked.

## Independent audit and controls

`artifacts/pressure-repair-20/audit-splice.py` independently reconstructs exact
state and edge sets from every selected program's complete census, compares both
set differences, checks program/root identity, phase equations, READY pointers,
the unchanged admission contract, all four replacements and initial reachability.
It freshly replays all five selected programs and reruns the stricter audit for
each repair. It confirms nineteen detached historical UNKNOWN roots and zero
exclusions. Detachment is checked against actual replacement edges, not a list
of rejected states. The audit passes.

Private native typechecking/build and 16,407 independent predicate controls pass.
A synthetic canonical Boundary(8) program whose actual terminal has deficit
twenty-one is accepted by canonical checking but rejected by the stricter audit.
It has no new-game reachability claim. Removing an endpoint edge or pending state,
with updated database hashes, counts and phase summaries, is rejected specifically
as missing edge/state by the final splice auditor. These controls pass too.

Public Game/proof/native/checker sources are unchanged. The ordinary root gate
at `363d45d6` (107 public laws / 24 examples / 34 core and 59 spec mutations /
22 negatives) and the fresh native gate recorded in `PRESSURE-WORKLIST.md` remain
applicable. No repeated full suite is claimed after this docs/private-artifact
follow-up. Optional BendTT, external lawcheck/statechart, GPU and unrelated root
Cargo/merge gates remain unrun. Root/scoped guides and RULES.md, FULL-PRESSURE.md,
PRESSURE-WORKLIST.md and NATIVE-RETURN.md were reviewed; public interfaces and
required workflows do not change. No dependency was added.

`artifacts/pressure-repair-20/manifest.json` binds the private sources, parameters,
all successful/unresolved cases, controls, censuses, original identities and the
recomputed checkpoint. The original global worklist is also unchanged.
Next, establish continuations for the actual replacement frontier while keeping
all initial branches and all bag phases in scope. Safe-family closure, full safe
entry and infinite play remain open; lower endpoint pressure alone proves none.


The subsequent [uniform-family search](UNIFORM-PRESSURE.md) selects the tighter
entry and rechecks admitted repairs before reuse. It preserves this entire
checkpoint and all prior open results. Its bounded continuation and alternative
ordering probes add finite programs, without a closed safe set.
