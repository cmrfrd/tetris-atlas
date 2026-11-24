# Verify a fifth-bag handoff on the wider I-first route

The [wider I-first policy](WIDER-I-RESPONSE.md) reaches 58
phase-four boards after a third bag beginning with I.
Every board has a checked fourth bag. Complete the
fourth-to-fifth handoff at one frequently reached
destination and check whether that new destination
removes the earlier I-first obstruction.

## Complete the fourth-to-fifth handoff

Count the 720 I-first orders across the 58 destinations.
Rank the destinations by incoming orders per unchecked
fourth-bag endpoint and try folding the last two moves
at the top three starts. All three height-four trials
have an obligation with no offer under the fixed
five-move prefix. At height six, two folds pass and one
reaches the offer cap.

Select `00030001030303030103`, which receives 60 of the
720 orders. Its chosen fold reduces 1,422 destinations to
750, of which 715 need a fifth-bag certificate. The first
continuation invocation uses the wrong manifest field.
The corrected invocation binds the exact anchor digest
and completes all jobs.

The eight-worker pressure search accepts 712 starts and
reaches the search cap on three. Two more pass after
reflection. Those checked endpoints cover 5,038 of the
5,040 fourth-bag orders. Fold again toward the enlarged
catalog while deferring the unresolved board. The new
policy has 741 endpoints and requires one additional
fifth-bag start. Both reflected pressure search and
canonical boundary search find checked replies at that
start. The admitted policy uses the reflected pressure
reply.

Both folds preserve the first five moves in paired replay
of every order. Compiled Bend accepts the final fourth
bag against its exact 741-board catalog and rejects a
removed leaf and a wrong terminal bag.

The audited opening reaches the phase-six start after
5,173 two-bag prefixes. The complete third-bag
replacement preserves the I-first branch. The selected
phase-four board therefore occurs after **310,380
three-bag prefixes** under that policy. Every fourth-
and fifth-bag order survives from those prefixes, giving
**7,884,148,608,000 five-bag orders**. The count uses the
revised opening and its own frontier weights.

## Check the 18-board target at full capacity

Add just the new checked two-bag start to the earlier
17-board target. At phase-six budget 204, two independent
enumerators check 51 exact masks. Two masks reach work
or audit caps and ten dependent masks are omitted. A
second pass drops missing draw constraints and verifies
nine additional upper layers. The six-piece upper layer
after I is empty.

That obstruction rules out guaranteed entry into this
18-board target at any bag horizon from empty. Every
entry into the phase-four target must follow a phase-six
bag, where the adversary can choose I first and avoid the
target or force a loss. The conditional route above
reaches one target board on 60 of the 720 local I-first
orders.

## Recheck the recorded options

Admit the 715 new fifth-bag programs and the folded
fourth-bag handoff. The menu has **11,421 options at
10,430 starts**. Pruning retains 35 starts after one round,
one after two and none after three. The new phase-four
board accounts for the one added first-round survivor.

The artifacts are under `artifacts/i-fourth-continuations/`
and `artifacts/i-eighteen-target/` at revision `a352c1db`.
The initial eight-worker batch took 193.6 seconds and
peaked at 82 MiB per observed command. The folds and
closure audit peaked at 412 and 52 MiB, respectively.
The four-worker inverse passes took 165.8 and 15.6
seconds, with a peak of 200 MiB per observed command.
The delivery digest is
`ed72bfd976090ba7503e8fde9ce6e75092959f7d4870524625333782c9364d04`.
Focused checks passed. Full Bend, optional and Rust
suites were skipped for this documentation-only change.
Guaranteed safe entry and infinite play remain open.


[BAG-CLOSURE-RANKS.md](BAG-CLOSURE-RANKS.md) independently
checks the same catalog and its proposed removal ranks.
