# Endpoint-potential budgets

`Rules/ReturnBudget.bend` supplies a necessary bound for actual finite histories
whose terminal boards need not be solid:

`prunable(board, depth, cap) = (cap + 4*depth < Potential.value(board))`.

Potential is the previously proved physical deficit count in marked rows, not
ordinary hole count. Its source interpretation includes all 32 bits in each of
the ten columns. The game itself remains 20 playable rows, hard drop only,
no hold/lookahead and every legal seven-bag order; Game.bend is unchanged.

## Ordinary Bend guarantees

Three public laws are discharged through `Proofs/ReturnBudget.bend`:

- `return_budget_sound`: a successful actual GameHistory from a normalized/live
  starting board, with at most `depth` plays and endpoint potential at most
  `cap`, is never pruned.
- `return_budget_exact`: for every raw board and natural depth/cap, the filter
  equals the strict arithmetic comparison against `Potential.value_spec`.
- `return_budget_zero`: cap zero equals the existing solid-return pruning rule.

The proof reuses `PotentialHistory.bounded`, which gives start potential at most
end potential plus four times the actual placements. Natural-number order
monotonicity then applies the endpoint cap and the maximum depth. It does not
change any Game transition or assume a second engine model.

The history may be empty: this is a suffix-work bound, not a return certificate
or progress theorem. Initial board validity is required, but bag validity,
reachability from init and a fresh bag are not additional premises. The exact
and zero equations cover arbitrary raw boards without admission assumptions.
A false filter is only a necessary condition: it supplies no successful history,
online strategy, target membership, policy closure or infinite survival.

`Examples/ReturnBudget.bend` checks a real I placement from the valid board
`[2,7,3,3,1,1,1,1,0,0]`, with only I remaining, at R0/column four. It ends at
`[2,7,3,3,3,3,3,3,0,0]` with exhausted bag and zero lines. Potential falls from
six to two. Depth one / cap two is exactly tight and remains unpruned; cap one
prunes. The endpoint retains a hole. No cycle, all-order strategy or new-game
reachability is asserted for this partial-bag example.

Following the pinned Bend skill, a fresh blind statement reviewer read stripped
claims and frozen definitions before proofs were written. The review confirmed
the necessary-condition scope, raw-board domains and missing bag/reachability
premises, and identified the example as a placement rather than a return cycle.
The final example name reflects that observation without changing its statement.
Snapshot, report and logs remain under `artifacts/return-budget/`.

## Validation

The ordinary root now has 103 public laws and 23 example laws. `make test` passes
34 core / 50 spec mutations and eighteen deliberate false/unsafe/open controls,
plus the existing compiled game/return checks. Four new mutations ignore cap,
use coefficient three, prune equality, or always return false; each has a passing
control and is rejected by the actual nonzero-endpoint example. The new negative
control omits the endpoint-cap requirement and is rejected at its false claim.

The compiled finite suite passes 112,183 assertions on 349 raw boards and 8,974
actual successful placements, including 8,292 nonzero terminal-potential cases.
It compares against an independent bit-by-bit physical count and exercises
zero, overflow/all-ones words, all ten fields, cap variation and tight equality.
This is falsification evidence in addition to ordinary proofs, not a backend or
kernel verdict. `make test-native-return` also passes unchanged canonical native
and frontier controls. Optional BendTT, extra skill tools, GPU/backend proofs
and root Cargo merge gates remain unrun; no dependency or Rust source changed.

## Target-specific private application

The current bridge experiment's union consists of F (solid D=2 profiles) and
231 exact checked bridge roots. All solid roots have potential zero; the three
hole roots have potentials 3, 2 and 3. Thus the required terminal cap is three.
The union membership/Boundary predicate passes 5,872 compiled-JS and 592 native
finite checks, including the three hole roots and same-bucket high-bit changes
in each complete-state field.

A private producer copy applies the new rule with cap three only to that fixed
Boundary union. This is not a cap for arbitrary Boundary targets. The caller
must establish the cap for every permitted terminal state; the filter does not
infer it from height, a target name or a supplied number. Source/metadata bind
the target, cap and cache lifetime. Producer correctness and the universal
fast-membership/target-cap bridge are not new proved claims; independently
replayed positive certificates remain required.

Twenty-one paired small native cases across cache powers 0/1/16 give matching
before/after decisions (42 decisions). A known O placement ending at an admitted
hole bridge remains accepted. A necessary-cut case avoids all placement calls.
For the actual unresolved root `q0001-phase-8`, the unpruned union search remains
UNKNOWN at 32m and 128m ticks. With the cap-three rule it completes a producer
LOSE at 18,175,470 ticks / 4,877,280 placement calls under the 32m allowance.
This changes the amount of completed search on that instance, not its proof
status: no composed return, negative certificate or safe-family closure follows.
The main worklist is unchanged. Exact sources/binaries/controls and rejected or
exhausted evidence remain under `artifacts/return-budget/` and the prior bridge
folders. Source-level Nat statements do not themselves prove unbounded backend
arithmetic correspondence; the bounded experimental parameters fit the runtime.

The active goal remains a closed safe set with actual new-game membership or
all-order online entry. This bound assists discovery without establishing that
such a set has been found.


## Checked hole-bridge composition fixture

A subsequent finite fixture composes the forced O placement at R0/column five
from `[2,7,7,7,0,0,0,3,0,0,1]` into the checked hole root
`[2,7,7,7,0,3,3,3,0,0,0]`, then uses its existing seven-placement component
`h0035`. The joined disk graph has 2,832 rows / 294,528 bytes. Every current-piece
response is stored before the subsequent draw; the certificate covers the
forced O and all 5,040 permutations of the next full bag. Actual complete-state
replay and the canonical compiled pure Bend bounded graph checker accept it.

Disk-mark endpoint extraction and the bounded-cache SQLite census give 268 exact
state/duration pairs, all at eight placements and occupied-cell phase four.
Every endpoint is exhausted, normalized, solid, height at most eighteen, and
has adjacent heights differing by at most two (F). A separate exhaustive
order replay checks all 40,320 placements and the same 268 endpoints. Four
malformed compositions (zero bridge reference, wrong root state, omitted O
response, wrong rank) reject both in actual replay and when passed directly
to the compiled Bend predicate. No generic composition theorem or decoder/backend
proof is added by these finite checks.

The first collector invocation rejected incomplete composed-report metadata:
the report supplied only a root ID, while the collector also requires replay
counts to match its acceptance receipt. That failed attempt is retained under
`artifacts/return-budget/composed-hole/attempt-01/`. The corrected report records
full counts; all replay, compiled acceptance, extraction and independent controls
pass without changing the canonical checker. The fixture does not establish
new-game reachability of its partial-bag start, solve `q0001-phase-8`, change the
main worklist, or prove F closed. Public source/default/native gate results from
`dbbc46f7` still apply; this follow-up changes documentation only.

Exact scripts, commands, tables, receipts and failure evidence remain in
`artifacts/return-budget/composed-hole/`. The joined table SHA-256 is
`1edac07cd5991f63884623f8ed9ab36a9ae8441cba74ead0fd1831cd732fb02c`,
report SHA-256 is
`50b48353a5e584e85d39a8391bd220fffb3032c0702634cd4abe64f9157944c8`,
and compiled acceptance receipt SHA-256 is
`983e5c1006b02621cb4087675740b06741bf9c37cb02e8853603eb2aa3cd7b43`.
