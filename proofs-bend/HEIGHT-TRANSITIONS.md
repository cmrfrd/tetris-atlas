# Height through placement and clearing

Six ordinary Bend laws connect the existing search height to collective row
coverage and actual game transitions. They establish the local height facts
needed for finite-horizon search envelopes. They do not establish a complete
inverse search, safe policy closure, or guaranteed initial entry.

Write `H(b)` for `Return.board_height(b)`, the maximum height of the ten physical
columns. Zero is empty; all 32 stored rows count, including overflow rows 20–31.
Packed means that every row below the highest cell has some occupied cell,
allowing individual column holes. The actual-init successful-history invariant
is established in [OCCUPIED-HISTORY.md](OCCUPIED-HISTORY.md).

| Law | Exact scope |
|---|---|
| `occupied_height_exact` | On every raw board, `Game.height(Occupancy.rows(board)) = H(board)`. No packed, live or normalization premise. |
| `packed_height_count` | A raw prefix-one U32 word has height equal to its structural set-bit count. Includes empty/all-one words. |
| `packed_full_row_height` | Deleting an actual full row from a packed raw board lowers `H` by exactly one. Includes overflow; `full_at` excludes rows >=32. |
| `packed_clear_height` | For every packed raw board and every fuel value, actual clear initialized with the correct full-row mask, zero count and matching done flag satisfies `H(after) + reported_lines = H(before)`. Insufficient fuel is included. |
| `hard_drop_height_bounds` | A fitting canonical merge on a live board satisfies `H(before) <= H(merged) <= H(before)+4`. No packed premise; temporary overflow is included. |
| `successful_height_bounds` | From a live packed board and an exact actual `Played{next,lines}` result, `H(before) <= H(next.board)+lines <= H(before)+4`. Remaining mask is arbitrary U32; draw provenance and normalization are not assumed. |

The clearing theorem does not assert that fuel is sufficient, every full row is
removed, or the output is normalized. Those are separate exact-clearing laws.
The successful-play theorem is conditional on success; it does not supply a
response for any piece or any requested duration. Its successor height can
decrease because completed rows are removed. The existing `play_line_bound`
separately gives at most four reported lines for actual successful play.

`Proofs/BoardHeight.bend` contains the proof, outside the runtime path:

- Structural word induction shows that OR height is maximum height. Maximum
  associativity connects the occupied-row fold to the search's balanced maximum.
- A prefix-one word has height equal to its physical set-bit count. Actual full
  rows contribute an occupied bit to the collective OR; exact collapse and
  prefix preservation turn the existing bit-count deletion theorem into a
  one-row height equation.
- Induction on actual clear fuel retains synchronization of cached mask and
  board and the correct done flag. Height and reported count balance at each
  deletion, including partial clearing. The helper also tracks a count offset.
- The earlier exact canonical sprite interval has height at most start plus
  size. Its start is at or below the old global height and size is at most four.
  OR preserves old height and obeys the common upper bound. This gives the
  fitting-merge bounds without assuming collective coverage.
- Actual clearing, width validation and successful outcome projection compose
  the merge inequalities into the successor-height-plus-lines inequalities.

The reusable merge/play helpers prove broader raw-state cases where no liveness
premise is needed; public placement contracts retain the reviewed live-input
domain. No runtime core, toolchain, backend, source certificate, target or bank
changes. The fixed ten-word board remains unchanged.

Before proof construction, a fresh blind reviewer saw only stripped statements
and imported definitions. Its back-translation matches all six contracts and
their explicit premises, including insufficient fuel, overflow, non-normalized
inputs and arbitrary remaining masks. Exact statement/source binding is retained
under `artifacts/height-transition/review/`.

Finite falsification uses the unchanged compiled Game and seed 891123. It checks
4,096 clear cases on 512 packed boards at heights zero through 32 with fuel
0/1/2/3/4/8/32/36, and 143,360 plays / 122,880 fitting merges on 512 live boards.
The placement cohort includes 193 globally gapped and 319 packed boards;
76,303 successful packed-input outcomes satisfy the adjusted-height bounds.
All 291,334 Game entry calls finish below the one-million-call / forty-internal-
second / fifty-external-second limits. No counterexample appears in the admitted
domain. This is finite compiled evidence, separate from the universal proofs.

Counterexamples pin the premises and bounds:

- Ten columns equal to `32` form a floating full row at row five. Clearing it
  changes height six to zero while reporting one line, refuting omission of
  collective packedness.
- A wrong mask, or zero mask paired with false done, can report a deletion on
  an empty packed board. The correct clear initialization cannot be omitted.
- A vertical I from empty reaches height four, so replacing four with three
  in the growth bound is false.
- Nine columns equal to `15` and an empty tenth column give a live normalized
  packed height-four board. A vertical I in column nine clears four lines to
  empty. Omitting reported lines from the lower successor bound is false.

Default mutations remove prefix/full-row/packed premises, replace the growth
bound with three and omit cleared lines from the success bound. Each requires
a positive unchanged-entry baseline. The negative gate adds literal floating-
row, four-row growth and ignored-lines controls, checking the intended failure
location; the ignored-lines fixture first verifies the exact actual four-clear
outcome.

An additional typed Bend canary entry passes for all 33 literal prefix words,
a full overflow row at index 31, partial fuel-four clearing of 32 full rows,
complete fuel-32 clearing, and the exact actual four-clear successor through the
new successful-play helper. These canaries were added after the general proofs;
the preceding compiled falsification and blind review remain separate evidence.

The first two default suites stopped at ambiguous mutation selectors. Full-row
premise text matched an existing law and the new height law; an older drop-fit
selector also matched the new height bound. Both now include their original
law's distinguishing context. The harness checks all 127 selectors for exactly
one site before running any proof, and retains all positive baselines and
semantic rejection requirements. Failed logs remain under `default-check/` and
`final-default-check/`; the final suite is `checked-default/`. This is a harness
correction: no theorem, proof term or checker limit changes.

Final `make test` passes in 458.533 seconds: 128 general laws, 31 example laws,
34 core / 93 specification-certificate mutation rejections, 30 negative controls,
and all existing finite game/return/budget integrations. Every ordinary proof
entry retains ten CPU / sixty wall seconds. Maximum observed child RSS is
818,987,008 bytes, not a hard or aggregate pipeline memory bound. The final
statement/source/evidence audit and typed canary entry also pass.

Final identities:

- `Proofs/BoardHeight.bend`: `3325c42924708adca89b48d4a97d7cbb323aee524b24f7f38b32f29f28807c0f`.
- `LAWS.bend`: `9a932108474be0ea4cd6f49f6df54ff095de6f2da93321438c2df15c1209f41f`.
- `PROOF.bend`: `52b7c3b99c1caef4ef5d6dec77421df6af4d485b6095cbdb0c9d1bc9989bcbd4`.
- `scripts/check-mutations.py`: `9da3b6d37c15f0529b9465a30b2cbe7f160fa4bc56b7dcd2cb7ed81383455792`.
- Evidence audit: `1bb9f96769ceaced7e997a7a262075b7cd4e0ae8cb9fcb9803734218f3c466d5`.

The source map and retained checks are in `artifacts/height-transition/audit.json`.
Game remains
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`;
the frozen C target, selected checkpoint and T24/J literal witness identities
also remain unchanged.

[HEIGHT-ENVELOPES.md](HEIGHT-ENVELOPES.md) subsequently establishes accumulated
actual-history bounds, exact successful merge height and the two-sided finite-
horizon envelopes, including the seven-drop arithmetic table. The next work is
an origin/count-bound search experiment and complete inverse/move coverage under
those necessary bounds. No producer or bank is changed by this local increment.
No existing bank is filtered,
no producer-negative fact is promoted, and no safe family or infinite-play
certificate is supplied.

The optional BendTT kernel verdict, external lawcheck/bend-falsify/statechart,
native/SQLite/GPU lanes, Rust correspondence and root Cargo/merge gates remain
unrun/open. No dependency was installed. The pinned Bend2 skill and repository
proof-building workflow were used. Root guide and runtime performance/SQLite
documentation were reviewed; their behavior and prior measurements are unchanged.
