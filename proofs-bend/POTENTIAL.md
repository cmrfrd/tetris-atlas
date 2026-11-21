# Missing-cell potential for solid returns

The eventual goal is an all-order closed non-losing family with actual new-game
membership or entry. This module develops a necessary-work bound intended to
reduce finite search. The ordinary Bend checker now accepts the per-placement, finite-history and
strict depth cutoff laws. A concrete closed survival family remains unresolved.

## Definition and scope

For a column c, `overhang(c) = c & inc(c)` removes its initial floor prefix of
ones and retains occupied cells above its first zero bit. Let m be the union of
these masks across all ten columns. The potential is the physical number of
empty cells in rows marked by m:

`value(board) = sum(column_count(m & ~column))`.

It is not ordinary hole count. The actual opening S at column zero has column
words `[1,3,2,0,0,0,0,0,0,0]`: one buried hole but potential eight, because its
marked row has eight empty cells. All 32 bits participate, including overflow.
Zero and all-one columns have no overhang; increment wrap is included.

`Rules/Potential.bend` supplies the bitwise mask, cost and an independent fixed-
column interpretation. Counting uses the existing structural `Cells.column_count`
and `Cells.total`, rather than assuming the optimized Base SWAR popcount correct.
`Proofs/Potential.bend` supplies structural bit-vector proofs. The order, landing,
count, step, history and pruning modules extend these to actual execution.
Game.bend is unchanged.
No optimized-popcount correspondence or throughput claim is made here.

## Established ordinary Bend laws

- `potential_overhang_exact`: the arithmetic mask equals the structural operation
  that discards initial low ones and retains occupied bits above the first zero.
- `potential_overhang_full_row`: removing an occupied bit commutes with extracting
  overhang; the occupied-bit premise excludes indices beyond the raw word.
- `potential_exact`: the complete value equals the structural physical cell count
  of explicitly constructed deficit masks in all ten columns. This pins aggregate
  enumeration/counting; both sides share bitwise primitives and physical count.
- `potential_full_row`: deleting a row occupied in every column preserves value.
  Raw boards may have other full rows, arbitrary gaps or overflow.
- `potential_clear`: the actual Game.clear loop preserves value when started with
  its actual full-row mask, for any fuel and initial line count. Zero/insufficient
  fuel is allowed, so this does not promise that all full rows were removed.
- `potential_solid_zero`: every contiguous-prefix board has zero value. No raw
  converse is asserted: ten identical columns equal to two have value zero but
  contain bottom gaps and a full row. Valid-state admission remains separate.

- `potential_play_bound`: from a valid board, every actual successful hard drop
  satisfies `value(before) <= value(after) + 4`. Invalid/TopOut outcomes impose
  no bound and this theorem does not guarantee a successful move exists.
- `potential_history_bound`: an actual successful GameHistory from a valid start
  ending with solid columns satisfies `value(start) <= 4 * plays(records)`.
  The start may be nonempty; no initial bag validity or exhausted endpoint is
  required. Placements, rather than lines, bags or search ticks, are counted.
- `potential_pruning_exact`: for every raw board and Nat depth, the executable
  predicate equals the strict comparison `4 * depth < value_spec(board)`.
- `potential_pruning_sound`: every actual successful history from a valid start
  to solid columns in at most depth placements has `prunable(start,depth)==False`.
  Equality is retained. This excludes a bounded solid return, not survival itself.

`Examples/Potential.bend` checks a valid nonempty board with value four, an actual
one-I hard drop clearing one line, a solid endpoint of value zero, and admission
at depth one. Thus both the coefficient four and strict cutoff are attained.
Reachability of this start from init and guaranteed availability of I are not
claimed.

The proof uses the actual landing geometry: each old column lies below a cut and
its added sprite lies above that cut. Consequently old overhang marks persist
through OR insertion; at most four marked deficits can disappear. Actual clear
invariance then transfers this bound through finishing. History induction reuses
proved successful-step validity. Nonoverlap/four-cell addition alone cannot
supply this argument: inserting an I beneath the opening S reduces eight to zero.

The original seven draft claims and exact interpretation received blind
back-translations before proof writing. Additional strict-cutoff/exact-cutoff and
literal-example statements received separate blind review. Comment-stripped
snapshots, exact Base, hashes and reviewer reports remain under
`artifacts/potential-proof/review*/` and
`artifacts/potential-step-proof/review-prune/`. Public statements preserve those
domains; no assumption was added to make them pass.

## Validation

At the `7bf080da` baseline plus this increment, the ordinary root check passes
96 public laws and twenty example laws within the unchanged 10-CPU/60-wall gate.
The final default suite additionally checks 34 core and 41 spec mutations and
fifteen negative controls. New mutations replace four by three in the step or
cutoff, prune equality, or disable the predicate. They must produce actual proof
rejections, with passing originals; timeout/import failure is not a rejection.
The new negative claim falsely applies the bound to an underhang insertion.

`check-potential.sh` is included in make test. Its compiled checks cover 66,593 raw
column cases, 8,192 occupied-row commutations, 2,048 actual clear/fuel cases, all ten
physical fields and 256 raw prefix profiles. It also checks 61,440 successful
placements from 256 seeded normalized boards, strict depth comparisons and the
actual tight one-move example. These finite checks supplement the universal proof
terms. Earlier probes checked 4,183 accepted rank-six states without finding a
counterexample. Raw outputs, sources and development failures remain under
`artifacts/potential-proof/` and `artifacts/potential-step-proof/`.

Development rejections concerned match binder order, Bool normalization, a
colliding definition name and reusable pair kinds; corrected sources pass the
ordinary checker. No production law, domain or checker limit was weakened.

No native producer, toolchain pin or Rust source changed in the proof commit
`28b3c9f9`. The subsequent native adoption is recorded below. Optional BendTT kernel,
external skill tools, GPU/remote and unrelated root Cargo/performance merge gates
remain unrun. These are ordinary-checker results, not a BendTT kernel verdict.
Root and scoped agent guides were reviewed; their existing gates still apply.

## Native search adoption

After the proof commit, NativeDag applies the physical-count predicate on positive-
depth cache misses for SolidBoundary only. A true cut produces a completed false
leaf for this finite target; the actual depth-zero target and other target kinds
retain their behavior. Remaining placements supply depth, never machine ticks.
UNKNOWN handling, cache size/key/target lifetime and admission checks are retained.
The producer itself remains untrusted; every accepted positive graph needs actual
replay and compiled Bend checking. No general losing-state theorem is exported.

`make test-native-return` passes with twelve additional controls at cache powers
0, 1 and 16: an opening-S cutoff without placement enumeration, one-tick UNKNOWN,
ordinary-boundary acceptance on the same board, and the tight I equality case.
The full solid first-bag graph covers all 5,040 orders and passes streamed,
parallel and compiled pure Bend replay: 1,316,556 ticks / 633,280 placements /
5,136 rows / 534,144 bytes. Its table SHA-256 is
`4a5ff28a73c0f8b310f126d6fbf9e866f75f0ed4c4b3cf2cd419b1b67aa25042`.
This is a different policy from the frozen 1,416-endpoint policy used below.

A four-worker paired A-B-B-A comparison on sixteen previously difficult starts
uses depth seven, SolidBoundary height six, cache power sixteen and a 32m-tick
cap per query. Both repeats of the baseline leave all sixteen UNKNOWN; both
repeats of the candidate find fourteen WIN and two producer LOSE. Summed process
wall time is 124.52 versus 25.43 seconds; summed CPU is 123.27 versus 24.08 seconds.
Maximum component RSS is 10,256,384 versus 10,272,768 bytes. Candidate work is
59,857,000 ticks / 22,413,440 placements versus the capped baseline's
1,024,000,000 ticks / 271,861,208 placements. These compare completion under caps,
not equal-work kernel throughput or a whole-pipeline memory bound. All fourteen
positive sample programs pass actual replay and compiled Bend graph checking.
Two producer negatives have no independently checked negative certificate.

Frozen sources, binary hashes, raw resource logs, exact inputs, positive graphs
and reports are retained under `artifacts/potential-native/`. Baseline SHA-256:
`115e8db47ee33b3dbd161cc8b97671d785b173038e1bb34eeda115abae748d14`;
candidate: `10d4f822681b38a5ac22a9df190d471745f103695bb1a07f009f0ad3d6a290f7`.
The Base optimized-popcount bridge remains open; this filter uses proved
structural physical counting. All-order safe-family closure remains unresolved.



## Expanded accepted frontier

The same frozen 1,416 first-bag endpoints were screened with four CPU workers,
one native thread each / GPU off, depth seven, solid height six, cache power
sixteen and 32m ticks per start. The completed 130.38-second producer screen has
1,344 WIN and 72 LOSE, with no UNKNOWN/error and no negative contradiction of
any of the 617 previously accepted roots. This is an untrusted solve-only screen.

All **727 newly positive programs** were then emitted and independently accepted
by actual successor replay and compiled pure Bend SolidBoundary graph checking,
each covering all 5,040 next-bag orders. The separate four-worker acceptance run
took 142.63 seconds. Source/report/table/acceptance hashes and exact starts are
rechecked in `extend-corpus.py`. The resulting `artifacts/solid-proof/corpus-v8.json`
has **1,344 accepted roots / 72 unresolved** and SHA-256
`c471093aef1d982e6ca1c9d9974372d694018ef17fd38e5d5131aa1741f60ae9`.
The combined individual programs store 3,938,340 rows / 409,587,360 binary bytes;
this is certificate storage, not retained producer memory or a shared-DAG size.

Exact path weights through the unchanged original entry program give **4,738 of
5,040 first-bag orders**, followed by every second-bag ordering, or **23,879,520
conditional ordered two-bag pairs**. The other 302 first-bag orders reach the
72 uncertified continuations. `entry-coverage-v8.json` binds these counts to the
original entry table and new corpus digest. The new native first-bag policy above
is not substituted into this coverage calculation.

A producer LOSE is not an independently checked negative certificate, so those
72 states remain unresolved in accepted evidence. Even accepting every first-
frontier continuation would still leave closure of the later endpoint family
and all five cell-count phases open. No complete all-order two-bag solid entry,
closed safe set or infinite-play result is claimed.


## Entry restricted to checked continuation roots

An isolated follow-up strengthened the native depth-zero solid target with
membership in exactly the 1,344 accepted corpus-v8 starts. The copied producer
kept actual init, the 20-row game, online branching, depth seven, H=4, power
sixteen and a 32m-tick budget. Membership dispatches through 128 hash buckets
(maximum 21 entries), then compares all eleven actual state words; a hash hit
alone is not membership. The target/cache remain fixed for the query lifetime.
No tracked producer, game or proof law changed in this follow-up.

The producer returned LOSE after 29,452,238 ticks / 8,225,360 placement calls,
with 4,284 emitted-row counters and 70,433 cache hits. The one-process observation
was 13.13 seconds wall / 12.75 CPU. No positive program was emitted or accepted,
so this experiment does not establish complete entry into checked continuations.
This is not an independently checked negative certificate or an impossibility
claim about other targets, depths, strategies or infinite play.

Compiled membership controls agree with an independent exact-string set on
63,720 cases: every original frontier state plus bit defects in every board/bag
field. Source checking passed under the existing ordinary gate after replacing
a rejected computed match scrutinee with a separate bucket function. Original
failed source/logs, corrected sources, binary hashes and result/control manifests
remain under `artifacts/potential-native/subset-entry/`. The copied producer's
solid header would only certify the weaker ordinary solid target through existing
replay; any future positive additionally needs an independent exact leaf/corpus
membership and composition audit before claiming this stronger entry result.

The next unresolved requirement is an online entry whose every endpoint has a
checked continuation, followed by closure of its later endpoint family across
all five bag cell-count phases. The accepted corpus remains 1,344 / 1,416 roots;
no failed producer result was promoted to accepted evidence or a survival theorem.


## Complete finite entry after enlarging the target

`SOLID-ENTRY.md` records the subsequent effective refinement. Adding reflected
root hints permits a new initial online policy whose 1,133 exact endpoints all
have checked continuations: 955 originals and 178 independently replayed and
compiled-Bend-accepted reflections. The initial program additionally passes
compiled pure Bend Atlas checking against exactly those 1,133 exhausted starts,
after removing unreachable stored subgraphs and rechecking rewritten references.
All 25,401,600 ordered two-bag pairs now end solid at height at most six.
The source Game and proof statements remain unchanged. This closes the finite
entry gap for the new policy; the old corpus-v8/72-root result above is retained
for its original policy. Later-family closure and infinite play remain open.


## Endpoint caps and hole-containing targets

`RETURN-BUDGET.md` exposes the general history inequality as an endpoint-cap
pruner: reject only when `cap + 4*depth < value(start)`. Three ordinary Bend laws
establish conditional no-false-rejection, physical specification equality and
zero-cap compatibility. An actual one-move example decreases potential six to
two and pins the strict nonzero endpoint budget. A cap must bound every terminal
board in the actual target; it is not an automatic property of Boundary goals.
The private F/bridge union has cap three, checked for its explicit hole roots;
its optimized search completes a producer-negative query that previously
exhausted larger budgets. That result is not a new game-loss or closure theorem.
