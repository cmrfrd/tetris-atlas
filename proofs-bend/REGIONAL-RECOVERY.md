# Regional recovery exploration

The objective remains an all-order survival certificate from a new game. These
finite probes found no complete recovery or closed regional controller. They
retain rejected producer changes and introduce a possible compositional route
through two five-column regions. Game.bend and the authoritative worklist remain
unchanged; the later numeric proof increment is recorded below.

## Longer searches using the checked bridges

A fourteen-placement search can use the fixed F/247-root target inside the first
bag. A bridge reached after seven placements has a checked seven-placement F
continuation: its rank fits the seven remaining placements. An accepting parent
would still need actual exact-state joins and a complete final replay to F.
The attempted parent remains UNKNOWN at 32m ticks. A 128m retry hits the
controller's 60-second wall limit before a terminal verdict; no matching producer
remains running. Its partial files and timeout are retained. Search limits here
do not alter the ordinary 10-CPU/60-wall-second proof gate.

Three isolated producer experiments follow:

- Explicit bag/height matches agree with the earlier target on 114,968 JS and
  407 native finite controls; 21 paired small cases give 42 identical decisions
  and footers. One ABBA block gives after/before median ratios 0.9995 on an
  eight-million-tick rank-fourteen query and 0.9884 on the completed first-bag
  query. There is no material demonstrated benefit, so the candidate is retained
  without promotion. An initial computed-scrutinee syntax error and correction
  are preserved.
- A private CLI/driver permits cache powers through twenty. Thirty-five small
  cases pass, and seven power-sixteen cases match baseline footers exactly.
  At 32m ticks, powers 16/18/20 measure 10,420,224 / 35,569,664 / 136,249,344
  bytes native peak RSS; all remain UNKNOWN with nearly identical work outcomes.
  Power twenty also completes a 128m-tick UNKNOWN in 65.13 seconds. The increased
  memory does not provide a useful observed recovery advantage; the canonical
  power-sixteen limit stays unchanged.
- A second private candidate tests the existing fixed-target cutoff at rank
  zero and avoids negative terminal memo entries. All thirty-five small cases
  pass; an emitted power-twenty O/I program passes actual replay, canonical
  compiled Bend checking and endpoint extraction. On the actual root, one
  before/after pair takes 7.18/12.68 seconds for the completed first-bag search
  and 14.80/23.25 seconds at 32m rank-fourteen ticks. The combined candidate is
  rejected; these measurements do not isolate which part caused the regression.
  Its 128m attempts at powers sixteen and twenty both remain UNKNOWN, taking
  about 93 seconds each. No public producer change follows.

Every cache belongs to one fixed target/height/duration query. Longer attempts
use recorded finite work limits and explicit process-group cleanup on timeout.
The original sixty-second timeout predates that controller improvement and has
its own no-live-process audit. No exhaustion or producer negative is a game-loss
certificate. Component RSS observations do not bound whole-pipeline memory.

## Two five-column policy regions

A possible restricted strategy assigns S/T/Z to the left five columns and
O/J/L to the right five, alternating I between the regions by bag. Assignment
uses the known current piece and bag parity; it needs no future-piece preview.
Each region receives seven tetrominoes over two complete bags, so the long-run
cell supply is balanced. Either initial parity may be chosen, then remains
consistent with the alternating schedule.

The private pure Bend module `regions/project/Rules/Region.bend` calls the actual
canonical draw/play functions on a hybrid board: five active columns followed
by five solid twenty-row guard columns. It restricts placement wholly to the
active region, retains only bottom-prefix line completions, bounds active
height and returns the five successor columns plus actual line count. Its
caller restores guard columns before the next local step. Consequently a local
sequence is not itself a standard full-game history. The general embedding into
actual ten-column play is an explicit unresolved proof obligation.

The prefix restriction matters: local completed rows must form a solid bottom
prefix, so clearing them can be represented by advancing a region's filled
base. A full row above a local gap cannot be silently treated that way. The
module is an exploratory strategy restriction, not a replacement game engine.
It typechecks and compiles against the unchanged Game source. An initial name
collision with Base.Result and its correction are retained.

Finite controls compare 84,000 transition cases on 100 raw input boards with
direct canonical operations, including invalid/full/overflow inputs. A fixed
current-piece greedy regional policy then survives all 5,040 first-bag orders
with exact actual global-board replay at every step. In 128 sampled ten-bag
runs it becomes stuck every time; the longest prefix is 42 placements. This
rejects that greedy controller as a survival witness, without ruling out other
controllers in the regional strategy class.

## Candidate pressure bound

Let `cL,cR` be active regional cell counts, `hL,hR` their heights, and
`DL=5*hL-cL`, `DR=5*hR-cR` their height deficits. These deficits count all empty
cells below the region's maximum height, including uneven surface space; they
are not the earlier marked-row Potential.value.

A proposed local admission rule is `c <= 40` and `D <= 48`. Each local height
is then at most seventeen. For the higher filled-base region, say left, cell
conservation and bottom-prefix removal would give the integer identity

`5*(hL + offsetL) = DL + cR + 4*(nL-nR)`.

Here `nL,nR` count assigned pieces and `offsetL` is the nonnegative difference
of the regions' completed base heights. The alternating assignment keeps
`abs(nL-nR) <= 4`. Thus the right side is at most `48+40+16=104`, giving an
integer global height at most twenty. The other region has offset zero and
height at most seventeen; the case with the right base higher is symmetric.
The arithmetic part is now established by the two ordinary laws in
[REGIONAL-BUDGET.md](REGIONAL-BUDGET.md). Deriving the density/conservation,
imbalance and offset hypotheses from actual regional/global executions, the
Game embedding and finite-memory controller closure remain open.

The finite assignment audit covers 20,160 bag/parity/start-balance contexts and
161,280 prefixes. The scalar audit checks 16,226 admissible cases within height
0..64. Additional controls use 256 seeded local boards and 87 admissible combined
frames: 21,420 raw move codes supply 57 admitted pressure-preserving transitions,
all matching actual global Game.play, line counts and bag consumption. Coverage
is limited to those successful transitions. The observed input peak is twenty;
the output peak is eighteen. A separate frame attains height twenty at deficit
48, while relaxing that deficit to 49 allows height twenty-one. These raw frames
have no claimed new-game reachability. None of these finite checks substitutes
for the universal embedding argument.

## Bounded local controller synthesis

An exploratory AND/OR producer handles each region's alternating three-/four-
piece masks. It fixes the move after the current piece, then universally handles
remaining choices. Local mask exhaustion advances the regional mode; actual
foreign-piece waiting and global bag refill still need the embedding proof.
Coinductive backedges are optimistic producer hints only. Provisional selected
policies with missing/failed dependencies are removed before a candidate can be
exported; any exported candidate would still require independent complete
edge/closure verification.

At cell/deficit caps 40/44, both regions and both initial modes exhaust a
50,000-node bound with UNKNOWN, no exported candidate and no observed backedge.
A second pass uses caps 40/48, depth 2,048, cycle-first move ordering and bounded
memo eviction/recomputation. Each of the four tasks reaches 500,000 expansions,
with 450,036 evictions and at most 50,000 stored nodes, and remains UNKNOWN.
There are no exported closed controllers or new local survival certificates.
UNKNOWN is never converted into a negative result. Producer-local failed tasks
are not imported as losing states of standard Tetris.

The next obligations are a closed controller for each region at a common initial
parity, independent pure Bend certificate checking, and a universal embedding
including row clearing, offset arithmetic, bag assignment and progress. An
alternative strategy family may be needed if this restriction proves inadequate.
The original full-game infinite-play objective remains intact.

## Validation and evidence

The canonical `make test-native-return` suite passed for the unchanged native
and game sources. The subsequent scalar proof increment passes `make test`
with 105 public laws / 24 examples / 89 mutations / twenty negative controls.
Optional BendTT, external skill tools, GPU and unrelated root Cargo/performance
merge gates remain unrun. Guides and the native/frontier/return-budget docs were
reviewed; their interfaces and workflows need no edits. A limited repeated
literature search supplied no matching primary witness used in this increment;
the existing SOLID-BOUNDARY scope audit is unchanged.

Exact sources, inputs, configurations, outputs, rejected candidates and failures
remain under ignored `artifacts/bounded-frontier/`: `recovery-with-bridges/`,
`guarded-union/`, `cache-capacity/`, `terminal-pruning/` and `regions/`.
`regional-recovery-manifest.json` binds the evidence and documentation. The main
worklist remains byte-identical: 251 READY finite returns, 85,357 open states,
zero exclusions. No safe-set closure or infinite-play theorem is established.


The later numeric proof increment raises the ordinary root to 105 public laws /
24 examples, 34 core and 55 certificate/spec mutations, and twenty negative
controls. `make test` passes; this does not certify the exploratory local model
or close its controller search. The separate policy-repair experiment is not a
premise of the arithmetic laws.


## Policy repair and a model obstruction

The subsequent `REGIONAL-POLICY-SEARCH.md` replaces deep first-branch exploration
with disk-backed policy repair and preserved checkpoints. All runs remain
UNKNOWN. More importantly, the prefix-only clear rule appears to preserve the
covered bottom hole forced by opening S. Finite merge controls and a real
reachable non-prefix-clear history check against the canonical engine. The two
local barrier implications are now proved in `FLOOR-BARRIER.md`; the complete restricted-
history impossibility theorem is still pending. Further prefix-only searches
are rejected as a direction. The scalar height budget theorems remain valid, independently of whether the strategy class works.


## Canonical row clears retained

The local floor-barrier implications are now ordinary Bend laws in
`FLOOR-BARRIER.md`; further prefix-only controller search is rejected as a
direction. `FULL-PRESSURE.md` records a replacement full-game endpoint experiment
with two checked finite returns. It retains all canonical row clears and no
regional piece assignment. The pressure family is a target only: its initial
endpoint continuations and closed policy are still missing.
