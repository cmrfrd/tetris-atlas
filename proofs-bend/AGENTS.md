# Bend2 Tetris proofs

This worktree is the Bend2 proof project. Its target is infinite safe play from
an empty 20×10 board, with hard drop only, no hold or lookahead, and every legal
ordering of every seven-piece bag. The environment reveals the current piece;
the player then chooses a move. The player may know which pieces remain in the
current bag. Distinguish the [exhaustive native certificate](STATUS.md#seven-piece-family-certificate)
from the [open kernel obligations](OBLIGATIONS.md).

## Read first

Read [STATUS.md](STATUS.md), [OBLIGATIONS.md](OBLIGATIONS.md), and
[REFERENCE.md](REFERENCE.md). For Bend work, use `make guide` and `./scripts/bend
base`, the pinned [Bend skill](https://github.com/nohzafk/bend-ldd/blob/ebff5fa1f732ef82cb453335de40d3837f4c57d1/SKILL.md),
and the repository [proof-building skill](../.agents/skills/proof-building/SKILL.md).
The exact Bend statements and current source prevail over historical Git records.

## Source and research rules

Before adding a theorem, run `make proof-index QUERY="topic"` and follow the
matching proof bodies. Keep public laws under the numbered subject headings
in the appropriate law file and put each new guarantee beside its declaration.
The index uses those headings and declarations directly.

For foundational work, start with the [mathematical process](REFERENCE.md#the-mathematical-process).
Keep exact transition, path, and reachability laws explicit so they can be
reused across candidate strategies.

Keep the game in `Tetris/`, reusable proof arguments in `Proofs/`, finite literal
witnesses in `Examples/`, and paired statements and proof bodies in the check
entries listed in [REFERENCE.md](REFERENCE.md). Preserve the fixed rules, complete state, exact bag
consumption/refill, clear-before-loss, and the direct `init`, `draw`, `play`
interface. Keep statements and proof bodies free of holes, unsafe definitions,
foreign effects and unproved assumptions. The single exception is the
frontier file described below. A claimed engine correspondence needs
an actual bridge to canonical Rust.

New substantial search, pruning, policy selection and certificate checking
should be written in Bend and compiled natively. Partition independent work
with Bend parallel calls only after checking that each result and complete
certificate agrees with the serial version. Measure CPU, wall time, peak memory
and output size separately. Use the uninstrumented entry for throughput and
the separate diagnostic entry for recursive counters. Use host scripts only
for bounded tool invocation and file effects, including receipt export.
Python is used for offline plotting. The native Bend verifier owns the
mathematical verdict. Both producer and checker must stay independently
checkable.

Before restarting research, name one exact question, its state/target domain,
expected effect on closure or entry, compute budget and stopping rule. UNKNOWN,
resource exhaustion and finite survival are never infinite-play proofs. The
closed-policy milestone requires a nonempty set with a response for every legal
next piece and every complete successor inside the set. Entry from actual
`Game.init()` is a separate milestone.

The target theorem is about the standard game. No statement on the path to
`infinite_play_from_empty` may assume a height or hole cap. Caps are search
knobs for finding witnesses, and a result found under a cap is reported
with that cap. The earlier six-row, height-one renewal experiment is retired;
its results stay in STATUS as history. When searching, keep every legal
environment draw, deduplicate placements only by exact successor state and
line count for the same visible turn, and replay any positive candidate
independently. A beam miss or cap hit is UNKNOWN.

### The open theorem and its holes

[Proofs/InfinitePlay.bend](Proofs/InfinitePlay.bend) is the frontier file. It
is the only Bend file that may contain `?TODO`, each hole is one open leaf of
the [obligation tree](OBLIGATIONS.md), and no file may import it. Reductions
are ordinary hole-free laws in `Proofs/` that the frontier file wires
together. [frontier.lock](frontier.lock) pins the root claim and the game
files that `Bank.run` evaluates; do not edit them. Run `make frontier-only`
after any change near the frontier and `make frontier` for the full gate.
The [research-director skill](../.agents/skills/research-director/SKILL.md)
gives the rules for moving a hole and for worker agents.

## Validation and documentation

For the [seven-piece family](REFERENCE.md#verifying-the-seven-piece-family),
run `make verify-family-certificate` for the kernel implications and native
move catalog. For a concrete certificate, run the full replay and controls
in the reference. Report the kernel verdict, native coverage and canonical
Rust replay separately. Per-chunk success does not establish global closure.

For symbolic viability, run the [focused kernel and native checks](REFERENCE.md#running-the-viability-controls).
Keep the seven-row observations separate from proof dependencies so
literal witnesses can be checked independently. The general geometry
entry uses the existing physical proof budget. The reduced controls
exercise discovery, replay and rejection of corrupted certificates.

Run `make verify-first-loss-excursion` for the native first-return count and
safety proofs. Run `make verify-first-loss-second-bag` for the concrete table
window and its continuation. Run `make verify-first-return-five-bags` for the
stored two-trace policy and its exact loss recurrence. Run
`make verify-first-return-pair` for the two-state identity and its five-bag
example. Run `make verify-first-return-geometry` for the obstruction to empty refills
ending in S or Z.

Run `make test` after code changes. Each routine Bend check must exit successfully with
`ALL PROOFS CHECK` under 20 CPU / 60 wall seconds. Keep all pure source files
reachable from the check entries; inspect imports when files change. The
small Bend negative controls are a smoke check, not the removed mutation suite.
Optional kernel verification is `make verdict`; the Rust bridge is still open.
Report passed, failed and skipped gates accurately. Keep the checked-in limits fixed for routine validation.
For the live row-sweep reference proofs, run `make verify-row-sweep-reference-count`.
It checks the composed admission, occurrence, support and count laws under 60 CPU / 120 wall seconds.
Run `make verify-row-sweep-native-tracked` for the production tracked branch,
including allocation and the scalar count. Run
`make verify-row-sweep-native-untracked` for the production hole cutoffs.
Both checks use the same extended budget.
Run `make verify-free-convolution` for the untracked physical row update and
its residue arithmetic. Run `make verify-free-history` for its complete
physical-history scan proof and `make verify-row-sweep-native-free` for the
live dispatch composition under the same budget.
Run `make verify-free-history-copies` for the unrestricted history
occurrence recurrence and `make verify-free-replay` for the full
single-path induction under the same budget.
Run `make verify-free-geometry` under that budget for the one-row
comparison with tracked geometry and `make verify-free-board` for the
whole-board geometry and residue comparison. Run `make verify-free-catalog`
for exact catalog occurrences at the actual live untracked branch. Run
`make verify-free-support` for the full-height and fixed-cell support
of the unrestricted output. Run `make verify-free-encoded` for encoding
multiplicities and the length of the stripped population. Run
`make verify-free-count` for the aggregate catalog count and its
composition with the actual untracked counter. Run
`make verify-free-native-digits` to check digit normalization through
the actual wide untracked dispatch. Run `make verify-free-native-value`
for exact catalog values on that dispatch. Run `make verify-free-native-weight`
for canonical digit bounds on both scalar routes and the public short
and untracked wide branches.
Run `make verify-public-prefix-count` for exact scalar-dispatch weights
at arbitrary fitting chronological prefixes, including terminal and rejected prefixes.
Run `make verify-public-prefix-ready` for native rank, select, and both round
trips on every fitting catalog suffix. Run this proof with the long budget.
Run `make verify-catalog-digit-budget` for the eleven-digit bound across all
catalog keys. Run this standalone extended check separately from routine
check batches because checking the radix bound uses several GiB of memory.
Run `make verify-public-untracked` for exact native prefix weights across all
catalog widths when dispatch skips hole tracking. This composition includes
the radix bound and uses the standalone long check budget.
Run `make verify-tracked-native-digits` for normalization through the actual
tracked wide count, using the extended budget. Run
`make verify-tracked-native-value` for exact numerical correspondence
against the original catalog at valid typed live tracked prefixes. Run
`make verify-tracked-native-weight` to check the eleven-digit bound for
those exact normalized weights. Run `make verify-public-weights` for
exact canonical count weights at all fitting chronological prefixes. Both
compositions use the long budget. Run `make verify-cap-compile` for the
compiled structural root, both counted two-cap capacities and their ID
bounds check. This composition also uses the long budget.
Run `make verify-cap-decode` under the same budget for the public decoder
of both counted formats, including malformed and out-of-range IDs.
Run `make verify-cap-encode` for exact public encoding and both native
round trips of the counted formats under the long budget.
For the composed roof laws, run
`make verify-roof-canonical verify-roof-receipt verify-roof-direct verify-roof-bins verify-roof-relaxed-join verify-roof-relaxed-leaf verify-roof-prepared-masks verify-roof-correction-population verify-roof-structural-capacity verify-roof-subtree verify-roof-charged-join verify-roof-charged-digits verify-roof-charged-correction`.
The canonical, merge receipt, relaxed-bin, prepared-mask, and charged-digit checks use 60 CPU / 120 wall seconds.
The direct receipt, relaxed join, and correction root checks use 90 CPU / 180
wall seconds.
The relaxed join check replays the masked scheduler and lower assembly
proofs in the same entry. The relaxed leaf check uses 330 CPU / 420 wall
seconds and adds both branches of the masked option guard. The correction population
check also uses 330 CPU / 420 wall seconds and includes the correction root
check in its import closure. The structural capacity, ordinary subtree, and charged join
checks use the same 330 CPU / 420 wall allowance. These limits give the larger compositions
time to check on a shared host.
The standalone charged correction check uses 600 CPU / 750 wall seconds.
It checks native value, digit normalization, and the complete seven-row
correction in one entry. Keep the ordinary check budget at 20 CPU /
60 wall seconds.
For changes to the reusable roof prefix cache, run `make codec-roof-memo`.
Its native comparison exercises overlapping hints, a cold branch, and the
ID guards. The routine memo proof checks preservation and both queries
against the same ordinary dense plan.
For changes to the grouped coefficient update, check
`Proofs/CodecRoofFusedShift.bend` and run the standalone
`make verify-roof-charged-correction` gate. The fused law covers the
intermediate layer and terminal histogram separately.
For sparse roof encoding, run `make codec-roof-rank`. The native
comparison checks exact IDs, empty encoding, excluded leaf membership,
unsupported prefix length, and deferral. The regular rank proofs cover
the numeric result and its canonical digit budget. The comparison also
checks the cached sparse encoder against the ordinary sparse encoder.
Check `Proofs/CodecRoofSpectrumCache.bend` and
`Proofs/CodecRoofSpectrumRank.bend` when changing the adaptive cache or its
use in the sparse walk.
For sparse roof decoding or round trips, run `make codec-roof-select`.
It replays the same sparse IDs through the dense, sparse and cached
decoders and checks the capacity endpoint, malformed IDs, bad prefix length
and deferral. Check `Proofs/CodecRoofSpectrumSelect.bend` when changing
selection with the shared adaptive cache.
For ranking in whole column blocks, run the ordinary
`Proofs/CodecRoofColumnRank.bend` check. The upper-range experiment is
separate from the checked sparse query paths.
For prepared upper-band spectra, run `make codec-roof-spectrum`. It
compares three compatible prefixes with their independent corrected
counts and checks mismatched masks and fuel deferral. It also checks
the strict upper-range count at 85 and 90 holes and its empty, cutoff,
column and prefix guards. Check `Proofs/CodecRoofUpperRange.bend` when
changing the scheduled range restriction. The range additivity, mask
and correction checks are routine proof entries. Run
`make verify-roof-physical-correction` for the composed native
correction and physical population proof. It shares the 1,200 CPU second
and 1,500 wall second standalone budget with the viability roof theorem. Run
`make verify-roof-range-empty` under the extended check allowance for
the empty-option leaf and its reference count. Run
`make verify-roof-range-digits` for native digit normalization through
the narrowed scheduler and band join. Run
`make verify-roof-range-measure` for the weighted value of a completed
range scan and `make verify-roof-range-ceiling` for its independent
count bound. These use the standalone composed and heavy budgets.
Run `make verify-roof-range-leaf` under the standalone physical
allowance for the composed canonical row-correction leaf.
Run `make verify-roof-range-configured` with the same allowance
for the guarded core's canonical seven-mixed-row receipts.
Run `make verify-roof-range-pairs` under the composed allowance to
connect the restricted histogram with explicit upper and lower board pairs.
Run `make verify-roof-range-physical` under the physical allowance for the
correspondence between the corrected range model and actual full boards.
Run `make verify-roof-range-physical-receipt` under the same allowance
to check the exact physical count returned by the guarded native kernel.
Run `make verify-roof-range-word-mass` under the composed allowance
to match the physical range count to the reference rank intervals.
Run `make verify-roof-range-rank` for the composition with the guarded
native range counter. Only this standalone gate uses the roof-rank
allowance of 1,800 CPU and 2,250 wall seconds.
The native cutoff's correspondence with the chronological board word is in
`Proofs/CodecRoofRangeWordOrder.bend` and uses the routine allowance.

Run `make verify-roof-fit-end-class` under the extended allowance to
verify guarded representatives at the right-edge fit gate.

Periodically revisit native runtime and proof-check performance during proof
research. Compare representative workloads with the previous build, check
that outputs agree, and record timing and peak memory in STATUS.

Keep documentation limited to README, AGENTS, STATUS, OBLIGATIONS and REFERENCE.
Update the relevant file in the same commit as the change. Generated outputs go
under ignored `../artifacts/`. The pinned compiler lives there; old research
artifacts and host-language research sources have been removed. Git history
preserves tracked historical source and documents.
