# Complete an alternate O-first opening

The [five-phase search](FIVE-PHASE-AVOIDANCE.md) found three fixed
first-bag histories that support a second-bag handoff. Integrate
one into a policy that handles all first- and second-bag draws
from the actual empty game. Preserve the original policy as an
alternative in the catalog.

## Build and compare complete first bags

Keep the six original non-O branches. For each of the three
candidate O responses, require its specified action on the
matching draw prefix. On other branches, prefer lower and
less obstructed intermediate boards. For the final two moves,
prefer destinations with checked second-bag policies. Compact
the reachable graph and check it in compiled Bend.

The initial checker invocation paired an exact report with the
bounded-duration checker and was rejected. The corrected invocation
uses the exact checker. Separate paired Game replay then checks
all 5,040 first-bag orders for each candidate, verifies the
designated order and preserves every placement on the six
non-O branches.

The candidates have 761, 784 and 770 distinct destinations.
Relative to the retained opening's continuation registry, they
need 318, 339 and 326 new second-bag policies. Use the first
candidate. Its designated order is the only first-bag order
under that policy reaching `0f07070f01030f070207`.

## Check all second bags and the designated fourth-bag route

All 318 new second-bag policies pass compiled Bend, strict
pressure checking and direct replay of all 5,040 local orders.
The four-worker search takes 59.5 seconds and peaks at 81.8 MiB
per observed command. Combine the new policies with the old
registry and run compiled Bend against the exact 761-board
Atlas. The checker accepts the whole opening and rejects a
removed leaf and an incorrect terminal bag. Every one of the
**25,401,600 two-bag order pairs** now has checked play.

At the designated first-bag endpoint, use the checked Z-first
suffix in place of that branch of its second-bag policy. Paired
replay verifies all second-bag orders and matches every move
on the other six first-draw branches. The selected Z branch
reaches `00010301000101000000` on all 720 remaining orders.

Reflect the [checked phase-six handoff](WIDER-I-RESPONSE.md) and
the fourth-bag programs at all 292 of its destinations. Check
each with compiled Bend and direct Game replay. The four-worker
reflection pass takes 19.5 seconds and saves only the endpoint
and digest receipts for the fourth-bag tables. These receipts
occupy 9.8 MiB, compared with 108.4 MiB for the transformed
tables, with the original tables already available. The
reflected third bag passes compiled Bend against the exact
292-board Atlas and fails both target controls. The selected
first-bag order and Z-first second-bag branch now cover
**18,289,152,000 four-bag sequences** under the alternate opening.

Using the same frozen third-bag continuation set, the alternate
opening reaches checked third-bag starts on 5,703,249 two-bag
prefixes, compared with 6,026,812 for the retained baseline.
The new route gives specific supported orders while the overall
coverage measure falls by 323,563 prefixes. Both policies stay
available.

## Verify closure on the extended menu

Set the initial row's bag to exhausted and recheck the resulting
empty-board refill policy against the same exact Atlas. Both
negative controls reject. Include it, the 318 second-bag programs,
the reflected third bag and its 292 fourth-bag programs in the
pruning calculation.

The menu grows to 14,730 options at 13,687 starts. The mirrored
phase-six board is the only new first-round survivor. The
rounds retain 54, seven and zero, with the same seven
second-round boards. The rank checker streams 21,744,106
edges in 23.5 seconds at 25.4 MiB peak RSS. All 54 survivors
are inside the previous 81-board avoidance target.

At source revision `0c6d49e4`, the delivery and closure receipts
under `artifacts/alternate-o-opening/` have SHA-256 digests
`dd12a808c01dc05cd3cd167caa7e4624381d179e7c4c158b279cf0c6ead32c60`
and `d167f52c3749ce6f0e06fda1e11bc73fbeff463b83ad5ef371fe7c9c461bfc50`.
Focused compiled checks, replay and rank verification passed.
The full Bend test suite, optional kernel verdict and Rust
suites were skipped for the documentation-only change. Safe
closure and guaranteed entry from empty remain open.
