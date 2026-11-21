# Regional arithmetic budgets

Two new universal laws establish the arithmetic height bounds proposed in
[REGIONAL-RECOVERY.md](REGIONAL-RECOVERY.md). This closes the numeric obligation;
regional policy closure and the actual Game embedding remain open.

`Rules/RegionalBudget.bend` defines proof-only natural-number contracts:

- `LocalBudget(h,c,d)` requires `c+d=5*h`, `c<=40`, and `d<=48`.
- `RaisedBudget(h,o,c,b,d,p,q)` requires that local budget, `b<=40`,
  `p<=q+4`, and `5*o+c+4*q=4*p+b`.

`regional_local_height` proves `h<=17` for every local tuple satisfying its
contract. `regional_raised_height` proves `h+o<=20` for every raised tuple.
All parameters range over arbitrary natural numbers, including zero; neither
played count has an absolute cap. Offset is nonnegative because it is a Nat.
The imbalance premise is one-sided, exactly as displayed. For the proposed
embedding, the symmetric case uses the same law with the regions exchanged.

The local proof adds the cell and deficit caps to obtain `5*h<=88`, then rejects
all heights at least eighteen. The raised proof multiplies the imbalance bound
by four, adds the other-cell cap, and cancels the common `4*q` term to obtain
`5*o+c<=56`. Adding the deficit bound and substituting density gives
`5*(o+h)<=104`; an integer combined height of twenty-one would require 105.
The proof uses existing Nat addition/multiplication/order lemmas and explicit
finite ceiling cases followed by a general larger-height contradiction. It
changes no transition, target, game representation, native cache, or producer.

These are conditional arithmetic implications. They supply no actual board,
regional controller, realizability/reachability, correct bag projection, Game
refinement, invariant preservation, selected legal response, or infinite-play
witness. In particular the names `height` and `played` do not prove any link to
actual heights or traces. Establishing those links is still necessary before
these laws can certify the full-game strategy. The shared local cell cap is
carried in RaisedBudget even though its higher-base calculation needs only the
density equation, deficit cap, other-cell cap and conservation/balance premises.

## Non-vacuity and boundary evidence

`Examples/RegionalBudget.bend` provides one checked literal example law with
three contract witnesses. `(h,c,d)=(17,40,45)` attains the local bound.
The raised tuples `(17,3,40,39,45,4,0)` and `(16,4,32,40,48,38,35)` both attain
combined height twenty. They exercise a saturated imbalance bound and saturated
other-cell/deficit bounds. They do not claim board or execution witnesses.

A fresh blind reviewer read only stripped claims and definitions, then the
stripped literal claim. It confirmed the exact scopes, satisfiability and sharp
height conclusions, and identified the absence of all geometric and execution
bridges. Snapshot and reports are retained under `artifacts/regional-budget/review/`.

Before the proofs, a separate finite falsifier checks 402 local and 60,444
raised instances within local heights 0..64, including equal played-count shifts
up to 100,000. A later expansion to negative played-count differences down to
minus twelve checks 64,434 raised cases, exercising the one-sided rather than
absolute imbalance premise. The original pre-proof run is retained. Fourteen
local and eighteen raised literal instances also pass the actual Bend checker
against the defined contracts. Planted false conclusions
or omitted/weakened premises have concrete counterexamples. This evidence
supports statement review and is separate from the universal ordinary proofs.

## Gates and remaining work

`make test` passes with **105 public laws / 24 example laws**, 34 core and
55 certificate/spec mutations, and twenty negative controls. The five new
mutations change the region width, cell cap, deficit cap, imbalance cap or
conservation area coefficient. Their pre-mutation controls pass and the mutated
proof contracts reject at the intended `local` or `raised` definition. Two new
negative controls omit balance or conservation; each retains the other premises
but falsely concludes that a combined height of twenty-one is at most twenty.

The ordinary proof gate stays at ten CPU / sixty wall seconds. Optional BendTT
kernel rechecking, external skill tools, GPU and root Cargo/performance merge
gates remain unrun. No dependency was installed. The prior canonical native
suite remains applicable because none of its sources/imported dependencies
changed. Root/scoped guides and native/frontier docs were reviewed; their
workflow and interfaces remain applicable without filler edits.

Exact source and evidence identities are in `artifacts/regional-budget/manifest.json`.
This increment establishes the scalar budget component only. A closed regional
policy, its independent certificate check and a universal embedding into actual
20x10 play are still required. The original all-order infinite-play goal remains
active, and the main 251-READY / 85,357-open worklist is unchanged.
