# Exact suffix reuse for a five-phase renewal candidate

The expanded candidate K has 1,922 exact exhausted-bag boards with checked
finite continuations into the broader pressure family. It unions the prior
[1,855-board target](ENTRY-ROOT-UNION.md) with 67 newly checked continuation
starts from the [hybrid](HYBRID-TWO-BAG-ENTRY.md) and
[folded](TERMINAL-FRONTIER-FOLD.md) entry work. The phase 0, 2, 4, 6 and 8
counts are 27, 35, 31, 119 and 1,710. All 930 endpoints of the checked hybrid
first-bag policy belong to K. K is a candidate for renewal.

[PHASE-EIGHT-RANK-TWO.md](PHASE-EIGHT-RANK-TWO.md) extends the exact bank by
one rank and independently checks where final-two repair cannot suffice.

## Exact last-placement bank

The accelerated inverse producer runs 13,454 queries, every K board paired
with every last piece. The scan visits 217 jobs of up to 64 queries. It uses
compiled Game shape data, memoizes row insertion per clear mask, and checks
actual draw, placement and complete successor. Candidate parents are live,
normalized and collectively packed with even cell counts. The collective
row and cell invariants justify those restrictions for successful histories
from empty. The implemented host traversal remains separate from the
universal Bend carrier theorem.

All 217 jobs complete and emit 830,288 occurrences. A differential using
the slower proved carrier matches 4,613 retained occurrences byte for byte
across 70 queries representing every piece and phase. Both work and output
cap controls stay UNKNOWN. The grouping code retains 532,501 distinct
parent and target pairs with a deterministic move choice. The first bank
assembly stopped on an incorrect report-field lookup before grouping any
edges. The corrected assembly uses the recorded digest and the frozen
per-job path.

Each of the 531,370 exact singleton states gets one rank-one program in
a 32-source bank. Full admission replays every chosen move in compiled Bend,
checks exact K membership, and rejects the removed-leaf and wrong-bag
controls. The independently audited index binds every 44-byte state to
its physical source row. The four MiB lookup filter has an all-member
audit and every possible hit still requires exact comparison. The full
option relation stays on disk for future target changes.

## Repair the latest suffix before changing earlier moves

The profile examines all 1,922 selected historical exact programs.
Before any earlier decision changes, none can cover all 5,040 orders by
last-move changes alone using the new bank. Those figures are a diagnosis
for this frozen portfolio and index.

The three-placement pass selects the six highest-coverage unresolved starts
in each phase. At each reached suffix it tries a complete online response
using the singleton bank. If it finds one, it installs that response.
Otherwise it keeps the original choice at that node and tries its children.
The four-placement pass repeats the method on two nonempty roots per phase,
using the accepted three-placement replacements as its baseline. An
exhausted budget preserves earlier choices and the already accepted
fallback. Memo and generated plus retained row limits remain bounded.

All 30 three-placement replacements and all ten four-placement replacements
pass compiled Bend, strict broad-family replay and independent paired
enumeration of all 5,040 next-bag orders. Paired replay checks that decisions
before the selected suffix are equal, that each already supported order
still lands in K, and that no new endpoint outside K is introduced.

| Pass | Checked programs | Newly supported orders summed over components | Fully in K |
|---|---:|---:|---:|
| Last three placements | 30 | 10,106 | 0 |
| Last four placements | 10 | 1,354 | 0 |

The strongest tested phase-eight root improves from 486 to 837 and then
1,017 supported orders. Eight four-placement searches hit the work bound
and retain valid fallback responses. The improvements above are bounds on
the selected checked programs, with no claim that the resulting order
coverage is optimal. Fresh root searches try all seven initial draws at
three phase-eight states actually reached from the empty board. All 21
queries reach their four-million-transition budget and remain UNKNOWN.

## A complete empty-board return and an exact portfolio limit

A separate program uses the checked hybrid opening from an exhausted empty
board. Only the initial bag field changes from 127 to zero, so the actual
refill occurs on the next draw. Ordinary engine behavior, independent
all-order replay and compiled exact Bend checking verify all 5,040 orders
into 930 K boards, with checks that reject a removed endpoint or wrong bag.

Every one of the 1,922 frozen original choices has an exact outside-K
endpoint. The forty checked replacements also have outside endpoints.
The exhausted-empty alternative is the only complete K return among
these choices. All its endpoints lie in phase eight. Eliminating roots
without an in-set option leaves the empty root in the first round and
removes it in the second. This finite portfolio has no nonempty closed
subset. Earlier moves, other candidate families and longer return programs
remain possible. No board is classified as losing. A certified safe family
and universal entry into it remain open.

## Evidence and bounds

Artifacts and immutable target, bank, exact replay, option and cap receipts
are under `artifacts/renewal-suffix/`. The new target descriptor digest is
`4647e11f179e8dc801a035d7541723da5744169a723fbf6a61341cd55238b864`.
The accelerated scan took 23.88 observed seconds and the full rank-one
admission took 55.37, with at most four Game workers. SQLite uses eight MiB
page caches, disabled mmap and file temporary storage. Each checked program
has a bounded table. These do not constitute a hard aggregate memory bound.

The maintained Game, pure proof and native sources and build targets match
the preceding revision. The previous full Bend gate covers those same
sources. This turn runs finite carrier differentials, cap controls, full
admission and paired actual replay. Optional BendTT, native/SQLite and
root Rust gates were skipped for the isolated documentation and
computation change.
