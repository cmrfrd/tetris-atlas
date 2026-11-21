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

No native producer, toolchain pin or Rust source changed in this proof increment.
Native integration is unaffected and was not rerun. Optional BendTT kernel,
external skill tools, GPU/remote and unrelated root Cargo/performance merge gates
remain unrun. These are ordinary-checker results, not a BendTT kernel verdict.
Root and scoped agent guides were reviewed; their existing gates still apply.

## Next search integration

Use the proved physical-count predicate only for solid-return targets and with
remaining placement depth, preserving UNKNOWN on resource exhaustion. Do not
replace the actual solid target by value zero or claim a pruned state loses
Tetris. Native cache lifetimes must still bind target kind and height. The Base
optimized-popcount bridge remains open; the proved predicate does not use it.
Measure pruning overhead against frozen native baselines and independently replay
all new positive programs. The 617 checked frontier continuations, 799 unresolved
roots and safe-family closure obligation remain unchanged by this proof increment.
