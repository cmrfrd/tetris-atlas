# Height envelopes along successful histories

Four general ordinary Bend laws and one literal arithmetic example establish
the previously conjectured parent and temporary-height envelopes. The bounds
apply to supplied actual successful histories with the stated endpoint caps.
They supply no history, strategy, safe family or guaranteed initial entry.

Let `H` be the search's maximum column height. A valid state has a normalized,
live board and a seven-bit bag subset; zero refills on the next draw. Packed
means collective row coverage from the floor, allowing individual column holes.
`GameHistory` binds every actual draw, move, complete successor and reported
line count. Its records count placements across bag boundaries.

| Law | Exact guarantee |
|---|---|
| `successful_merge_height` | A matching `Played` result from a live packed board satisfies `H(actual merge) = H(next.board) + actual lines`. The turn's remaining word is arbitrary; normalization and draw provenance are not required here. |
| `history_height_bounds` | From a valid packed start and an actual successful history of length `n`, either endpoint height is at most the other's height plus `4*n`. |
| `history_parent_envelope` | For actual histories `start -> middle -> end` of lengths `p,q`, from a valid packed start with endpoint caps `A,B`, `H(middle) <= min(20,A+4*p,B+4*q)`. Both segments may be empty. |
| `history_temporary_envelope` | For a prefix of length `p`, a specified actual successful current drop, and a suffix after it, let `q = 1 + suffix length`. Then `H(actual current merge) <= min(24,A+4*(p+1),B+4*q)`. |

The current placement is excluded from `p` and included in `q`. The temporary
board is measured before clearing; its 24 ceiling includes overflow. Endpoint
caps are arbitrary natural upper bounds, not necessarily exact heights or bag
boundaries. No assertion of feasibility or tightness is attached to the formulas
when evaluated without the actual-history premises.

`Rules/HeightEnvelope.bend` defines the two small pure arithmetic functions.
They use comparison and selection rather than recursive runtime `Nat.min`;
`minimum_exact` proves equality to that simple reference on all naturals. They
are outside `Game.bend` and are not used by a producer in this increment. No
throughput speedup is claimed for this arithmetic refinement.
`Proofs/HeightEnvelope.bend` connects them to actual play:

1. Retain exact clear-height balance through width validation and successful
   result projection, rather than discarding it after obtaining inequalities.
2. Combine local height bounds with the established actual line-count bound
   `lines <= 4`. Preserve the requested piece as well as the board through draw,
   so the temporary merge names the actual current shape.
3. Induct over connected successful records, accumulating four per placement
   in both directions. Thread state validity once and preserve packedness;
   duplicate only Data-valued equality proofs, never an affine history proof.
4. Combine the forward prefix bound, reverse suffix bound and middle-state
   liveness ceiling. For the temporary bound, use the actual current merge
   equality and count that current placement in the backward horizon.

The reusable helpers cover broader raw-state cases where proved. Public history
claims use the reviewed valid packed-start contract. No runtime core, toolchain,
target, source program, bank, search parameter or checkpoint changes.

`Examples/HeightEnvelope.bend` checks the fourteen arithmetic values for start
cap four, endpoint cap eight, and seven total placements:

| Remaining placements `q` | Already used `p=7-q` | Parent bound | Temporary bound |
|---:|---:|---:|---:|
| 1 | 6 | 12 | 12 |
| 2 | 5 | 16 | 16 |
| 3 | 4 | 20 | 20 |
| 4 | 3 | 16 | 20 |
| 5 | 2 | 12 | 16 |
| 6 | 1 | 8 | 12 |
| 7 | 0 | 4 | 8 |

The table is a literal arithmetic example. The general history laws establish
when these values bound actual boards. To apply it at a one-bag rank, separately
bind actual used/remaining placement counts and the endpoint caps; a bag mask,
physical certificate row count or sampled seed is not that binding. `q=0` has
no current placement for the temporary theorem.

Fresh blind reviewers saw only stripped general statements, or the literal
table statement, and their imported pure definitions. Their back-translations
match all premises, counts and guarantees. They explicitly exclude history
existence, a single online policy, safe responses, inverse completeness and
survival. Exact normalized statement/helper binding and a coordinator summary
of the completed reviews are retained in `artifacts/height-envelope/review/`. The final
comparison-helper review inputs are in `artifacts/height-envelope/fast-review/`.

Finite controls use unchanged compiled Game, compiled envelope definitions and
seed 235711. They check 256 sampled successful-prefix histories with 6,517 steps,
6,773 nodes and 8,192 sampled subhistories, including 823 refill draw attempts
(terminal attempts need not be recorded successes). Another 4,274 cases check
comparison-based minimum, including large bounds. All 290,990 Game entry calls finish below one million calls / forty internal wall
seconds / fifty external wall seconds. Tight forward and backward examples
check a vertical I from empty and a four-line clear to empty. These tests are
finite evidence, not all-order survival or a backend-correctness theorem.

Typed Bend canaries exercise the generic proofs on empty histories, one actual
vertical-I history, and a valid packed height-four state clearing four lines to
empty. They test both empty segments and the current-placement count. A raw
globally gapped board with four columns `32` and six columns `96` admits a
horizontal I clearing two floating rows to empty: merged height seven differs
from zero plus two. This checks why the exact merge-height law retains packedness.
Reachability of these arbitrary raw starts from init is not asserted.

Default mutations reverse the minimum comparison, remove the merge's packed
premise, reduce history growth to three, use the prefix count for the backward
parent bound, omit the current drop from the temporary forward count, and omit it from the backward count. All
selectors are preflighted uniquely; each mutation has a positive baseline.
Default negative controls add the floating-row merge-height counterexample and
the false three-per-placement history bound, first checking actual outcomes.

Final `make test` passes in 511.026 seconds: 132 general laws, 32 example
laws, 34 core / 99 specification-certificate mutation rejections, 32 negative
controls and all existing finite game/return/budget integrations. Every ordinary
proof entry retains ten CPU / sixty wall seconds. Maximum observed child RSS
is 721,846,272 bytes, not a hard or aggregate memory bound.
Typed canaries and the final source/statement/evidence audit pass.

The earlier recursive-minimum version also passed its full suite; its exact
source snapshots and 132-mutation result are retained in `initial-source/` and
`default-check/`. That result supports only those earlier bytes. Final evidence
uses the comparison-based helper and 133 mutations in `final-default-check/`;
compiled finite controls are in `final/`. No theorem or resource limit was
weakened. The additional helper mutation rejects selecting the maximum.

Final identities:

- `Rules/HeightEnvelope.bend`: `19059ec73796bdf41b7a1e9d7551e15d2b0894917558be3222678085543cebe3`.
- `Proofs/HeightEnvelope.bend`: `ecf1358e56cf6da6fcb7a6d4bef9010ff8c8d9ed42d5b4f0ab3f8c9cf5bc4543`.
- `LAWS.bend`: `de7a00614a33237f7d59ff21da508940e4ba491ca96ba6dae8402eb31bc1a55e`.
- `PROOF.bend`: `78b79af1164c8cba5cfd9c10b9192876d3398ad052530877136950e0910f818b`.
- Evidence audit: `6dfd8e9f31471d0ccec7d372d59c4a72c820c233d37a1d561cdf4f1b25607f80`.

The complete source map and retained receipts are in
`artifacts/height-envelope/audit.json`. Game remains
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`;
the C target, selected checkpoint and T24/J literal witnesses are unchanged.
All eighteen vendored SQLite file identities also pass, including recorded
compatibility patches; unchanged runtime receipts in `SQLITE.md` are reused.

[REFLECTION-TARGET.md](REFLECTION-TARGET.md) subsequently tests a separately
identified height-eight endpoint family from the actual height-four T24 starts.
Its retained one/two-piece source limits match the necessary twelve/sixteen-row
bounds. This does not establish inverse completeness or apply a new runtime
pruner. Prior banks and UNKNOWNs remain preserved. Require complete inverse
proposal/window/action coverage,
complete current-piece joins and fresh independent certificate acceptance before
any completeness or negative claim. The existing retained input coverage is not
made inverse-complete by these theorems. All-seven responses, continuing safe
closure and universal initial entry remain the active goal.

The optional BendTT kernel verdict, external lawcheck/bend-falsify/statechart,
native/SQLite/GPU lanes, Rust correspondence and root Cargo/merge gates remain
unrun/open. No dependency was installed. The pinned Bend2 and repository
proof-building workflows were used. Root guide and runtime performance/SQLite
documents were reviewed; their runtime contracts and measurements are unchanged.
