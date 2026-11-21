# Full-game pressure return probes

After the local floor-barrier laws in `FLOOR-BARRIER.md`, discovery returns to
the actual full game with every canonical row clear allowed. Two finite online
programs are computationally accepted. The proposed pressure family is not a
certified safe set, and the infinite-play objective remains open.

## Exact private target

At an exhausted bag, require actual board height at most seventeen. Split the
actual ten columns into two fixed halves only to compute an endpoint predicate.
For each half, let `c` be physical occupied cells and `h` its maximum column
height; require `c <= 40` and `5*h - c <= 48`. There is no mid-bag pressure guard,
piece-to-half assignment, I alternation, regional transition engine or forbidden
row mask. Every draw and play uses the unchanged canonical Bend Game.

This is a different family from the original solid/smooth frontier. A private
source copy under `artifacts/full-pressure/project/` differs from the current
game/producer sources only in `Rules/Return.bend`: its Boundary branch adds the
pressure predicate. Each native machine has a fresh cache for this fixed target.
Boundary still receives no solid-only potential pruning. The legacy header says
`boundary`; that weaker header alone must never be read as pressure acceptance.
The private source digest, exact additional target and stronger audit are bound
separately in `artifacts/full-pressure/manifest.json` and `audit.json`. These
reports are not inserted into the old solid-family worklist or positive index.

## Checked finite results

Two independent tasks run concurrently, each with one native CPU thread, cache
power sixteen, at most eight million machine ticks, eight MiB emitted-byte cap,
seven-placement bounded duration and sixty wall seconds. GPU is off. These are
finite cache/work/output limits, not a measured whole-pipeline RSS bound. Search
and replay took about 0.71 and 0.69 seconds in this run; no speedup claim follows.

| Start | Stored rows | Actual edges | Physical terminal edges | Distinct endpoints | Non-prefix clear edges |
|---|---:|---:|---:|---:|---:|
| Empty, bag 127 | 5,514 | 9,641 | 2,712 | 1,943 | 632 |
| q1, bag exhausted | 4,386 | 7,741 | 2,133 | 1,550 | 637 |

Here q1 is exactly `[3,3,3,0,1,1,1,7,7,7,0]`; the eleventh word is its bag.
Its earlier solid/smooth continuation remained unresolved. The pressure result
does not solve that stronger query. q1 is absent from this new initial program's
endpoint census, so these two programs cannot simply be concatenated as a
complete initial two-bag witness.

Actual-game replay checks every stored row, including draw availability, selected
move, complete successor and decreasing reference. The unchanged canonical
compiled pure Bend bounded graph checker accepts both programs at Boundary(17).
A separate all-row audit replays every edge again and requires every terminal to
satisfy pressure, calculated by individual cell observations and checked against
the compiled private target. Thus pressure acceptance does not rely on the
weaker canonical Boundary verdict alone. This remains compiled computational
acceptance, with the project's existing decoder/backend trust limits.

Disk-backed root reachability extraction finds every stored row reachable, with
all terminals exactly seven placements away. A separate SQLite rank recurrence
counts 5,040 root paths for each program without expanding their trees. These
are online responses for every next-bag permutation; a move is fixed at its
current node before any later draw. The physical edge counts are not order counts.

The new initial endpoints have cell counts 8/18/28; q1 endpoints have 6/16/26/36.
Their maximum heights are both seven, maximum half-cell counts 23/24, and maximum
half-deficits 21/20. Neither corpus approaches the proposed family caps. SQLite
endpoint deduplication uses an eight MiB page cache; its databases are 114,688
and 98,304 bytes. The two graph tables total 1,029,600 bytes. This small probe
does not establish similar storage cost for a closed certificate.

## Controls, provenance and open obligations

Private native typechecking/build pass. Finite controls contain 16,399 assertions
against independently counted host predicates, including a live height-nine
board admitted by canonical Boundary(17) but rejected by pressure, and a legal
non-prefix O repair. Every positive also has the canonical compiled-Bend receipt,
full pressure audit, disk frontier receipt and exact-state census. Initial
preparation/receipt-path errors and a positional-checker usage error are retained;
no failed invocation is a game result. The old worklist hash remains
`afc0f4208d5068a33cc65e94e4bcc24520c12ebdc568a1fe4e4c4767f3b6bc91`,
with 251 READY / 85,357 open states and zero exclusions.

The ordinary root suite passes at proof commit `363d45d6` (107 public laws,
24 examples, 34 core / 59 spec mutations and 22 negatives). This follow-up changes
only maintained docs and ignored experimental artifacts. Canonical native sources
and checker bytes are unchanged; their earlier native gate remains applicable.
At that initial increment no fresh full native suite, BendTT verdict, external
lawcheck/statechart, GPU or root Cargo/merge gate was run. The follow-up in
`PRESSURE-WORKLIST.md` reruns the native gate. No dependency or toolchain was added.
Root/scoped agent guides, RULES.md and NATIVE-RETURN.md were reviewed; their workflows, public claims and interfaces
need no change.

Next, construct checked continuations for the actual initial endpoint obligations,
repair policies when necessary, and retain all unresolved states as OPEN/UNKNOWN.
The follow-up in `PRESSURE-WORKLIST.md` checks continuations for four of these
1,943 initial endpoints and follows deeper reachable obligations through every
cell phase. Complete initial-endpoint continuation coverage is still missing.
A certificate must close every reachable successor and all five bag-boundary
cell phases, with nonempty progress. It must then bind
that closed family to the actual initial online entry. Two bounded returns,
conditional scalar bounds and membership in this family do not discharge those
obligations or establish infinite play.
