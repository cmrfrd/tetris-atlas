# Occupancy capacity after full rows are removed

`normalized_occupancy_capacity` establishes a universal ordinary Bend law:
every ten-column board with no full represented row and actual maximum column
height at most `h` contains at most `9*h` physical occupied cells. In particular,
normalized endpoints of height at most eight have at most 72 cells, rather than
the eighty cells in their enclosing rectangle. At height twenty the bound is 180.
This is a necessary capacity bound, not a characterization of playable/safe boards.

## Exact scope and dependencies

The public law uses actual `Game.full_rows`, `Return.board_height` and the
structural `Cells.total` observation. It quantifies over every raw U32 board and
every natural height. It assumes neither reachability, bag state, liveness nor
`h <= 20`; overflow rows through bit 31 remain included. Without normalization,
ten solid eight-cell columns have eighty cells. Without the actual-height bound,
nine nine-cell columns already exceed the height-eight capacity.

`Proofs/Capacity.bend` gives a proof-only word/list view of the fixed board. It
connects its ten-column width, total cell count and full-row mask back to the
actual constructor and executable functions. The right-fold word intersection
agrees with the game's left fold by the existing AND associativity lemma. The
existing `Height.exact` proof transports the optimized column heights to the
structural height observation; maximum projections establish all ten bounds.

The main induction removes one represented row at a time. A zero full-row mask
forces at least one false head bit, so the ten head bits contain at most nine
cells. Tails retain ten columns and no full rows, and their height bounds decrease
by one. Exact row/tail count splitting and natural-number arithmetic add the
inductive bounds. Zero-height columns have zero count; the bit-width-zero case
also has zero count. The induction decreases the represented word width and
uses no unchecked recursion, foreign code or floating point.

All list views remain outside the runtime game. `Tetris/Game.bend` and its direct
interface are unchanged at `167ef832`, SHA-256
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`.

One example law supplies six checked equalities: nine solid height-eight columns
and an empty tenth have `(cells,full-mask,height)=(72,0,8)`, and the analogous
height-twenty board has `(180,0,20)`. These inhabit the premises and show that the
coefficient nine cannot be lowered over the raw-board domain. They do not assert
new-game reachability or attainment at every natural height.

## Statement review, falsification and gates

The pinned skill's fresh blind reviewer saw only stripped statements, relevant
frozen imported definitions and pinned Base. The back-translation confirms the
raw 32-bit scope, exact hypotheses, inhabited/sharp examples and absence of any
survival or policy-closure guarantee. It did not inspect or check proof terms.

Pre-proof controls inspect 5,632 raw boards, including 5,565 normalized cases,
and 704 constructed patterns with one gap per represented row. Heights include
zero, eight, twenty, thirty-two and larger limits; storage remains thirty-two
rows when the supplied bound is larger. Three controls falsify dropping either
premise and lowering the coefficient to eight. These finite checks do not
replace the universal proof.

Root and standalone proof checks pass with the unchanged ten CPU / sixty wall
second limits. The full `make test` passes: 108 public laws, 25 example laws,
34 core / 62 spec mutations and 24 negative controls. New mutations lower the
coefficient, allow full rows or reverse the height premise; new negatives reject
omitting normalization and omitting the height bound. `make test-native-return`
also passes again on the unchanged canonical native lane.

Development diagnostics are retained: a duplicated proof needed its Data reuse
mark, Base's `max_ge` facts use a different comparison orientation, the board's
ten-column word-view length needed an explicit constructor lemma, and a shared
mutation anchor was narrowed before running the gate. None changed either claim
or resource limit. An initial command/log path mistake is recorded too. Evidence,
frozen review inputs, exact attempts and final gate logs live under
`artifacts/normalized-capacity/`, with source identities in its manifest.

Optional BendTT kernel rechecking, external lawcheck/statechart, GPU and unrelated
root Cargo/merge gates remain unrun. No dependency or toolchain was added. Root/
scoped agent guides and existing runtime/native guides were reviewed; public
interfaces and workflows do not change. This is ordinary Bend checking, not a
new kernel verdict or formal Rust correspondence result.

## Consequence for return research

The existing exact successful-history conservation theorem accounts for four
added cells per tetromino and ten removed per cleared row. Combining it with
the new bound, a seven-placement return from a normalized state with more than
44 cells to height at most eight must clear at least one line. The current ten
queried UNKNOWN roots have 46..54 cells, so this necessary condition applies to
all of them. This is an arithmetic consequence of the checked laws, not a new
standalone history law or an all-order return witness.

It motivates the separately recorded clear-first search-order experiment, but
neither the bound nor the heuristic constructs a strategy. Candidate-family
closure, complete continuation coverage and infinite play remain open.
