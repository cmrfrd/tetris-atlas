# Missing-cell potential for solid returns

The eventual goal is an all-order closed non-losing family with actual new-game
membership or entry. This module develops a necessary-work bound intended to
reduce finite search. No pruning cutoff, per-placement bound, finite-history
bound or new survival certificate is established by this first increment.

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
`Proofs/Potential.bend` supplies structural bit-vector proofs. Game.bend is unchanged.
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

The original seven draft claims and the additional exact-interpretation claim
received separate blind back-translations of comment-stripped definitions before
proof writing. Snapshots, exact Base, hashes and reviewer reports are retained in
`artifacts/potential-proof/review/` and `review-exact/`. The play/history statements
remain draft research obligations outside LAWS.bend until their proofs exist.

## Validation

At the `b54d6785` baseline plus this increment, `make test` passes **92 public laws,
nineteen example laws, 34 core and 37 spec mutations, fourteen negative controls**,
the unchanged game oracle and finite return checks. New mutations break the
increment, omit column ten, count occupied cells or return zero cost. Each has a
passing original control and actual proof rejection; some failures occur in a
shared helper rather than the final public law's section.

`check-potential.sh` is included in make test. Its compiled checks cover 66,593 raw
column cases, 8,192 occupied-row commutations, 2,048 actual clear/fuel cases, all ten
physical fields and 256 raw prefix profiles. Separate controls demonstrate that
clearing a nonfull row or using a false mask changes the value, and that raw zero
value does not imply solidity. The two deliberately false Bend claims are rejected
at their intended claim bodies. No timeout counts as a rejection.

An earlier finite falsification pass checked 61,440 successful placements, 4,183
already accepted rank-six states and the interpretation/row claims without finding
a counterexample. This is evidence only; it does not discharge the pending step
or history theorems. Logs, compiled files, input seeds, hashes and development
failures are retained under `artifacts/potential-proof/`. Initial proof errors
concerned reusable pair kinds and one missing reuse mark; both were corrected.

No runtime, native producer, toolchain pin or Rust source changed. Native integration
is unaffected and was not rerun. Optional BendTT kernel, external skill tools,
GPU/remote and unrelated root Cargo/performance merge gates remain unrun. Root and
scoped agent guides were reviewed; their existing proof/doc/worktree gates apply.

## Remaining proof chain

Prove that an actual successful placement from a live normalized board decreases
value by at most four. Nonoverlap and four-cell addition alone are insufficient:
a hypothetical horizontal I inserted beneath the overhang of the actual opening
S reduces eight to zero. The proof must use the real hard-drop geometry.

Then induct over actual successful GameHistory records, preserving board validity,
to show that reaching a solid board in d placements requires initial value at most
4*d. Placements, not lines or bags, supply d. A cutoff must preserve UNKNOWN on
resource exhaustion and must not promote an unproved filter to a losing-state
certificate. The Base optimized-popcount bridge also remains open. The 617 checked
frontier continuations, 799 unresolved roots and the separate safe-family closure
obligation are unchanged by these arithmetic/clearing laws.
