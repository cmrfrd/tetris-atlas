# Complete-state inverse carrier and exact replay

Five universal ordinary Bend laws extend the geometric inverse carrier to full
states, including the previous bag and actual draw. `Rules/InverseState.bend`
has a direct proof-facing interface:

- `bags(after,piece)` returns `[0, after OR piece_mask(piece)]`.
- `bucket(child,before,piece,move,shift)` attaches `before` to each geometric parent.
- `replay(parent,piece,move)` executes actual `Game.draw` followed by `Game.play`.
- `accept(child,parent,piece,move)` first checks parent admission, then requires
  successful replay and exact whole-state equality with `child`.

Generation requires no unknown parent. Traverse the established forty actions,
twenty-four shifts, two previous masks and at most sixteen states in each
bucket. Their arithmetic ceiling is 30,720 candidate occurrences per fixed
child/piece. This is a factored carrier; no flat list of that size is constructed.
One bucket can be retained at a time and independent buckets can be scheduled
separately. No host traversal, parallel scheduler or hard/aggregate memory bound
is proved by this extension.

| Law | Exact guarantee |
|---|---|
| `inverse_draw_bag_covered` | Any successful actual draw has its exact previous mask in the two candidates. Arbitrary U32 masks; no bag-validity premise. |
| `inverse_replay_sound` | Acceptance implies parent validity and an actual replay equal to `Played{child,lines}` for some line count. |
| `inverse_replay_complete` | Every specified successful replay from a valid parent is accepted. |
| `inverse_state_bucket_bound` | Every raw child/prior-mask/piece/rotation/Nat-column/Nat-shift bucket contains at most sixteen entries. No admission or grid premise. |
| `inverse_state_predecessor_covered` | Every specified successful replay from a valid parent has actual action/shift coverage, prior-mask membership, exact state-bucket membership and acceptance at the computed actual shift. |

`StateValid` requires no full rows, no occupied bits above row 19, and no bag bits
above bit 6. Full successful-history preservation was established earlier, so
actual reachable successful predecessors satisfy that admission contract.
Coverage also includes valid unreachable parents; it does not prove prior
reachability. Candidate buckets are unfiltered and can include invalid, lost,
unnormalized, unreachable, incorrectly landed or duplicate states. Apply `accept`
before treating a candidate as an admitted edge.

The zero-mask case matters: draw refills it to 127. For example, both prior masks
0 and 127 can draw O to leave 126. A zero candidate for another requested child bag
may fail replay. Nonzero masks recover by restoring the consumed single bit.
The proof uses **raw membership** in that nonempty mask; `Game.available` alone
includes refill and is unsuitable for that intermediate argument. A separate
nonempty-mask equality bridges the existing API without changing Game.

The replay gate compares every bit of all ten columns and the entire U32 bag.
It rejects failed draws, invalid placements, topouts and the wrong successor.
It does not compare a supplied line count: no such count is an input. Soundness
retains the actual returned count existentially. The supplied bucket prior mask
is not internally checked against `bags`; coverage supplies that membership,
and a host traversal must actually use the two-mask list.

`Proofs/InverseState.bend` shares a structural selected-bit restoration lemma
across the seven piece bits, bridges existing admission/equality/history proofs,
and lifts geometric membership without changing bucket length. The full-state
coverage proof composes the previous geometric coverage theorem with actual
bag-history projection and replay completeness. Game and all old proof bodies
remain byte-for-byte unchanged; no duplicate game model, axiom or hole is added.

The five stripped statements and closed literal were falsified and independently
back-translated before proofs. The review agrees on exact validity, all-bit
matching, unfiltered generation, one-way completeness and remaining gaps.
Public integration only renames the reviewed module alias `Inverse` to
`InverseState` to avoid the existing geometric alias. Retained source hashes,
source-access disclosure and alias-normalized binding are under
`artifacts/inverse-state/review/`.

The finite compiled probe checks 10,896 draws (including seeded arbitrary raw
masks), 45,840 replays, 15,600 accepted edges and 2,000 exact predecessor recoveries.
It tests all 128 valid bag masks, all seven pieces, four rotations and ten columns
on empty parents, plus raw seeded states. Wrong child-bag bits, unavailable draws,
lost/nonnormalized parents, and both refill predecessors have explicit controls.
Seed `0x28ab71ce`; 129,693 probe entry calls in 0.514272 seconds, under sixteen
million calls and forty internal/fifty external wall seconds. These are finite
backend controls, not universal backend correspondence or throughput evidence.
No Atlas facts are retained from these arrays.

`Examples/InverseState.bend` pins the reviewed refill/exhaustion/wrong-bag tuple.
Twelve separate typed canaries exercise zero/full/singleton/high-bit bag recovery,
replay soundness/completeness, init/refill/four-clear coverage, a raw out-of-grid
bucket, lost-parent rejection and the two-entry bag count. Eleven mutants omit
essential premises, tighten sixteen to fifteen, lose either bag restoration,
bypass admission, ignore the child bag, skip draw, or corrupt the lifted bag.
Five closed negative controls pin wrong-bag, unavailable-piece, lost-parent,
sixteenth-entry and refill failures.

Retained draft diagnostics include the initial confusion between availability
and raw presence, opaque-state admission projection, explicit types needed to
copy affine tuple evidence, and two control-selector corrections. The first
skip-draw mutant was rejected for consuming a parent twice; it was repaired to
be well typed before counting its semantic rejection. A canary initially used
zero rather than the actual one cleared overflow row for a raw lost parent;
that expected result was corrected. Expanding a separate 30,720-Nat arithmetic
canary overflowed the compiler stack; it is retained as failed evidence and is
not counted as checked. The arithmetic ceiling above is the product of the
separately established bounds. The twelve final canaries pass without that
large literal. Public claims and checker/resource caps were not weakened.

The final `make -C proofs-bend test` passes in 598.056005 seconds: 158 public,
38 example and two helper law declarations across 132 pure files; 55 fresh
positive baselines; all 192 mutants (34 Game / 158 specification); all 58
negatives; sixteen tooling-control groups; and all existing finite integrations.
Twelve separate typed canaries also pass with exit zero and the exact ordinary
verdict. Observed maximum child RSS is 689,045,504 bytes, a component
observation rather than a hard or aggregate memory bound.

The independent audit preserves all 153 prior public statements, old pure
implementations/examples and all 181 prior mutation rows. It checks the reviewed
alias-normalized general/literal bindings, every selector, full source coverage,
changed guides, and all fresh proof-control logs and mutated target hashes. It
also binds both tooling-control reports and all 58 negative input/log pairs.
Exact reports and identities are retained under `artifacts/inverse-state/`;
`audit.json` binds the final source and companion evidence manifest.

Optional BendTT kernel checking and uninstalled upstream lawcheck/statechart
tooling remain unrun; no new state-machine core is introduced. Native/SQLite/root
Rust gates are skipped because their sources and dependency closures are
unchanged. Root guide, kernel PERFORMANCE and SQLite docs need no edit. No
installation, root-main merge or push is performed.

[INVERSE-TRAVERSAL.md](INVERSE-TRAVERSAL.md) subsequently supplies bounded
streamed host iteration with finite scalar/export/actual-replay controls.
Universal host iteration, exact key import and source admission/replay
correspondence remain unproved. Existing restricted inverse producers and
retained banks are unchanged, so previous UNKNOWNs do not become LOSS. Canonical Rust correspondence,
a nonempty certified safe closed family and guaranteed entry from the actual
empty-board state remain open. This supplies a complete pure reference carrier
and exact edge gate for the next bounded producer work; it does not establish
infinite play.
