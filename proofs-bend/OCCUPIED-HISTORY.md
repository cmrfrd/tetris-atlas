# Occupied rows along actual play

Three general ordinary Bend laws complete the collective row-coverage invariant
started in [OCCUPIED-ROWS.md](OCCUPIED-ROWS.md). Every finite actual successful
history from `Game.init()` ends with no globally empty row below its highest
cell. Individual columns may contain holes. This is a necessary property of
reachable boards, not a strategy guaranteeing that such a history can continue.

| Law | Exact guarantee and premises |
|---|---|
| `packed_rows_merge` | Canonical hard drop preserves collective prefix-one coverage before clearing, given a live collectively packed input and horizontal fit. Temporary overflow is allowed. |
| `packed_rows_play` | Given a live collectively packed board and an exact `Played{next,lines}` result, the successor board has collective prefix-one coverage. Remaining bag is arbitrary U32; normalization and draw provenance are not assumed. |
| `packed_rows_history` | Every finite actual successful draw/play history beginning at actual `init` ends with collective prefix-one coverage, including across bag exhaustion/refill. |

The history premise uses `Rules/History.GameHistory`: each record must be an
actual accepted draw followed by successful play with the exact recorded next
state and line count; the next record begins at that state. The empty trace
requires its endpoint to equal init. There is no future-piece input. No theorem
here asserts existence of a move, a history of a requested length, or a response
for every current piece. Safe policy closure and universal initial entry remain
open.

`Proofs/OccupancyDrop.bend` supplies the proof, outside the runtime path:

1. Adding a contiguous row interval to a prefix-one occupied-row mask preserves
   the prefix when the interval begins at or below the mask's height.
2. Each column's height is bounded by the height of their complete OR. This
   includes every column read by the placement window and its zero padding.
3. The actual four-column minimum distance therefore bounds the landing shift
   below by `empty_shift - occupied_row_height`. A proved subtraction duality
   converts this into the overlap condition in step one.
4. Each canonical piece/rotation has contiguous row support, of height one,
   two, three or four. Structural interval/native-shift equalities are proved
   for every admitted shift; out-of-range cases contradict the shift bound.
5. Exact window support is preserved by legal horizontal placement, including
   right-edge clipping of inactive fields. Word-OR distribution connects the
   actual `Merge.actual` old-board/sprite union to the scalar interval theorem.
6. The earlier actual-clear preservation theorem and success projection give
   whole-play preservation. Actual draw-board correspondence and induction on
   records give the history law from the empty-board base case.

The merge/play helpers in fact accept raw collectively packed boards without a
liveness premise; the public merge/play laws retain the reviewed live-input
contract of the game interface. The history helper preserves coverage from any
packed start, while the public law fixes actual init. Neither helper assumes
future survival. The fixed ten-word Game board, all runtime sources and all
existing search/certificate/checkpoint data are unchanged.

The native OR identities used for sparse windows are elementary proof terms
generated from zero-neutrality and congruence, then checked by Bend. The host
generator is not a trusted decision procedure. The scalar/canonical proof
contains no unsafe recursion, foreign effects, holes or added axioms.

Before proving, a fresh blind reviewer received only stripped statements and
their imported definitions. Its back-translation matches all premises and
guarantees, explicitly including raw full-row inputs to the play law and
temporary overflow in merge. It excludes move availability, indefinite play,
per-column solidity and Rust correspondence. Exact final statement binding is
retained under `artifacts/row-coverage-drop/review/`.

Finite falsification covers 1,024 raw collectively packed live boards, including
293 boards with full rows, and all seven pieces / four rotations / ten columns:
286,720 actual plays, with 229,530 successes, 16,230 top-outs and 40,960 invalid
columns. Valid temporary merged boards are also tested. The command charges
787,456 Game entry calls, below one million calls / forty internal wall seconds
/ fifty external wall seconds, and finds no counterexample. The initial draft
used the search helper that admits only normalized boards; it rejected the wider
test input before testing the property. That diagnostic is retained separately;
the corrected raw-constructor harness checks the intended domain. These are
finite compiled-backend observations, separate from the universal Bend proof.

A typed one-S actual-history canary exercises the new induction helper and
confirms a packed endpoint with individual column holes. A separate empty
self-history on a globally gapped board shows why actual init matters. A
right-clipped Z at column nine gives a concrete counterexample if horizontal fit
is omitted; its false packed claim is rejected in the default negative gate.
Default mutations also change T's row-span height, remove horizontal fit, and
replace the history's init origin with its arbitrary endpoint. Each mutation
first requires the unchanged entry to pass.

Final `make test` passes in 381.793 seconds: 122 general laws, 31 example laws,
34 core / 88 specification-certificate mutation rejections, 27 negative controls,
and all existing finite game/return/budget integration checks. Individual proof
entries retain ten CPU / sixty wall seconds; the suite has multiple entries.
Maximum observed child RSS is 837,287,936 bytes, not an aggregate or hard memory
bound. The typed history canary and final source/claim/evidence audit also pass.

Final identities:

- `Proofs/OccupancyDrop.bend`: `01b03749e921a513ae5e75adddd317392909b34b5fa92bd190762ecf12d08f93`.
- `LAWS.bend`: `23a3646dfbf68ee5a6ca47279f165e824886437be032a9919d39530c74eafca6`.
- `PROOF.bend`: `6c73f4ddf383a96cebd77e149c592d82087d041fc14cebbcdc2ee071c159c493`.
- Final audit: `067c3714d1336792813a9539870ea89befeb526f7791f4d6c6682221831218c2`.

Evidence is retained under `artifacts/row-coverage-drop/`, with the final exact
source map in `audit.json`. Game remains
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`;
the C target, selected checkpoint and both literal T24/J witnesses still match
the earlier frozen digests.

The result justifies excluding globally gapped boards from a carrier claimed
reachable from init. It does not invalidate their conditional suffix programs
as raw-state facts. Preserve the old bank and provenance; any filtered index,
source selection or producer change needs separate exact audits and candidate
acceptance. The earlier host census classified 325,418 of 2,072,086 conditional
states as globally gapped; this increment does not change that index or supply
a new all-row host-codec correspondence theorem.

A concrete full-catalog control also shows the whole packed carrier is not
closed: nine columns equal to `1048575` (twenty low ones) and a tenth empty column
form a live normalized collectively packed board. After an actual O draw, all
36 fitting catalog actions top out and all four remaining catalog actions are
invalid. The compiled-Game finite control is retained in `not-safe.json`.
A separate ordinary Bend entry checks literal carrier membership and all forty
actual draw/play results (`not-safe.bend`); these 41 unit assertions are not new
general laws or default example declarations. Reachability of that raw board
from init is not asserted. It refutes closure of
the whole packed carrier, not survival from init or a suitable smaller family.

[HEIGHT-TRANSITIONS.md](HEIGHT-TRANSITIONS.md) subsequently establishes exact
height change under clearing and canonical merge/successful-play height bounds.
[HEIGHT-ENVELOPES.md](HEIGHT-ENVELOPES.md) establishes their history accumulation
and finite-horizon formulas. Applying them in a separately audited complete
inverse/move search remains open. No narrower height
cap is established by this history increment. No new all-seven response,
nonempty closed safe family, initial-entry certificate or infinite-play result
is supplied.

The optional BendTT verdict, external lawcheck/bend-falsify/statechart,
native/SQLite/GPU lanes, Rust correspondence, and root Cargo/merge gates are
unrun/open for this pure proof change. No tool was installed. The pinned Bend
skill and repository proof-building workflow were used. Root guide and runtime
performance/SQLite documents were reviewed; their runtime contracts and prior
measurements need no change.
