# Collective row coverage

Four ordinary Bend laws establish the clearing half of a proposed reachable-board
invariant. The subsequent [OCCUPIED-HISTORY.md](OCCUPIED-HISTORY.md) increment
establishes canonical placement preservation and coverage along every actual
successful history from init. This clearing increment is intended to support
justified height bounds for complete, finite-memory searches; no search restriction or certificate has been changed here.

`Rules/Occupancy.bend` defines `rows(board)` as the OR of all ten full U32 columns.
Bit zero is the floor; overflow rows 20–31 are retained. `at(board,row)` independently
reads each physical column and asks whether any contains a cell in that row.
`packed(board)` says that the collective mask is a prefix of ones followed by
zeros. The empty mask and all-one raw word qualify. Individual columns can have
holes: columns `[5,2,0,0,0,0,0,0,0,0]` collectively cover rows zero through two,
whereas `[5,0,0,0,0,0,0,0,0,0]` has a globally empty row one.

| Law | Exact guarantee |
|---|---|
| `occupied_rows_exact` | For every raw board and Nat row, a mask bit equals the independent any-column cell observation. Rows >=32 read false. |
| `occupied_rows_collapse` | Deleting the same row from all ten columns commutes with computing their OR. No full-row premise; indices >=32 are identity. |
| `packed_rows_collapse` | Given collective prefix-one coverage, deleting any row preserves it. No live-board or reachability premise. |
| `packed_rows_clear` | Given collective prefix-one coverage, the board returned by the actual clear loop retains it for arbitrary fuel, mask, initial count and done flag. |

The last law deliberately imposes no mask-synchronization or sufficient-fuel
premise: every individual deletion preserves the property. It does not assert
correct full-row selection, completion or line count. For example, an arbitrary
raw call with zero mask, false done and positive fuel performs an identity
row-32 deletion and increments the counter once. The game's normal caller sets
done from the mask. Existing exact-clearing laws remain the count/selection
contract.

`Proofs/Occupancy.bend` proves structural bit-read distribution through
OR, reuses the existing `Potential.collapse_or` deletion-distribution lemma and
`Mask.collapse_columns`, lifts them over the ten columns, and proves that structural deletion
preserves prefix-one words. The existing exact collapse bridge connects this to
`Game.collapse`; induction on actual clear fuel gives the loop theorem. Lists
are local induction scaffolding; the game board remains ten fixed native words.
No runtime source, search backend, toolchain or trusted axiom changes.

Before proof construction, 696 literal instances passed in 22 bounded checker
entries. They cover single cells in each column at rows 0/1/19/20/30/31, reads
beyond row 31, arbitrary raw boards, distributed row coverage with individual
holes, deletion boundaries, and varied clear parameters. Five further boundary
assertions distinguish collective coverage from column solidity and cover empty,
gapped and all-one cases. An independently observed tenth-column cell rejects
a summary that omits that column. These tests are finite evidence; the four
general laws supply the ordinary-checker result.

A fresh blind reviewer saw only the stripped statements and their imported
definitions, with no decisions or coordinator summary. Its back-translation
matches every guarantee and premise, including raw overflow, out-of-range rows,
and arbitrary clear parameters. It explicitly excludes placement preservation,
reachability, liveness and survival. Exact normalized statement binding is
retained in `artifacts/row-coverage/review/binding.json`.

Default mutation controls add an omitted tenth summary column, a shifted tenth
cell observation, deletion at the wrong row in the public law, and a returned-board
projection inventing a globally gapped board. Each has a positive baseline first.
The final `make test` passes in 346.515 seconds: 119 general laws, 31 example
laws, 34 core / 85 specification-certificate mutation rejections, 26 negative
controls, and all existing finite game/return/budget integration checks. Each
proof entry retains ten CPU / sixty wall seconds. The aggregate suite is not one
proof entry. Maximum observed child RSS is 734,789,632 bytes; this is neither an
aggregate pipeline measurement nor a hard process bound.

The first complete gate also passed before proof reuse (347.776 seconds). The
final proof removes 54 duplicated lines by importing the already established
OR/deletion lemma and shared column mapper. The final maintained gap mutant
corrupts the returned-board observation rather than the Game clear branch,
so its failure is in `packed_clear` despite the additional imported proof closure.
Both initial and final logs are retained; no performance comparison is claimed.

Final source identities:

- `Rules/Occupancy.bend`: `b2b2b86dd0d5b41e12fddf2715fd5b7747d8dc89d7822b85f173e953a8025dec`.
- `Proofs/Occupancy.bend`: `93da907fbe6c9cc9f49d62dbcac258fc8dc9d086878ce1749bf304aa82c27420`.
- `LAWS.bend`: `0bd17bdc45ae4353ef7c099506e63047a0565d7166bae13a18cb0019180bf26a`.
- Final evidence audit: `9a9476f9d50d9a0bf363822f98064fd16ee18ff77b47ebc1f5a70df910354914`.

The final manifest is `artifacts/row-coverage/audit.json`; logs and source-bound
controls are under that directory. The Game digest remains
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`.

A read-only census of the current 2,072,086-state conditional suffix bank finds
1,746,668 states with collective prefix coverage and 325,418 without it. The exact
database digest remains
`7ccdfacd8ad3279263bc00155d299ec508382164bcfc51f5718dcb2c731102f0`
before and after the census. This shows the potential relevance of the proposed
invariant to search; it does not justify pruning those states yet. None is removed
and all old positives remain available. SQL uses an eight-MiB cache, no mmap and
file-backed temporaries; this read-only pass performs no Game calls. Results are
in `artifacts/row-coverage/bank-census.json`.

A separate finite falsification of the next placement claim checks 1,024 raw
normalized, live boards with collective prefix coverage at heights zero through
twenty. All seven pieces, four rotations and ten columns give 286,720 actual
`Game.play` calls: 227,694 successful placements, 18,066 top-outs and 40,960 invalid
columns. Each valid placement's temporary merged board is also checked, for
787,456 total Game entry calls (including shape lookups, input guards and draws), below the
one-million-call / forty-internal-second / fifty-external-second limits. No
counterexample appears. This is empirical evidence for the next claim, not a
universal proof, a replay of reachable histories, or a survival strategy. The
unchanged compiled engine digest and seed 719231 are in
`artifacts/row-coverage/drop-falsification.json`.

[OCCUPIED-HISTORY.md](OCCUPIED-HISTORY.md) subsequently discharges canonical
hard-drop/play preservation and actual-init history induction.
[HEIGHT-TRANSITIONS.md](HEIGHT-TRANSITIONS.md) adds exact clearing-height changes
and local canonical placement bounds. [HEIGHT-ENVELOPES.md](HEIGHT-ENVELOPES.md)
adds actual-history accumulation and necessary parent/temporary envelopes.
Complete inverse/action coverage and application in a fresh search remain
**open**. This clearing increment alone did not justify pruning; the history
extension supplies the necessary reachable-board invariant. No narrower height
cap, safe family or infinite-play result follows from collective coverage.

The optional BendTT kernel verdict, external lawcheck/bend-falsify/statechart,
native/SQLite/GPU lanes, Rust correspondence and root workspace/merge gates are
not run for this pure proof increment. The external tools are not installed;
the bounded literal/mutation checks do not replace those gates. Root/scoped
guides and kernel performance/SQLite documentation were reviewed; runtime
behavior, performance evidence and their workflow remain unchanged.
