# Recombine checked bag policies and complete a seventh-bag handoff

Use the [mixed-width catalog](WIDE-BOUNDARY.md) as the frozen
starting point. Match reachable policy nodes by all ten column
words, the actual remaining mask and the number of draws left.
Solve layers from one to seven draws. For each current draw, try
all forty rotation and column codes in the compiled Bend Game.
Within a bag, admit a successor only if its exact state exists in
the next layer. At the exhausted boundary, score the destination
by its prior catalog rank. The state receives the worst of the
best scores for its legal draws, so a selected move depends only
on the observed state and current piece.

The first run locates 118 of 123 selected tables and checks
122,861 unique layered states at 65 starts. The widened run
locates 205 of 213 selected tables and checks 257,209 states at
142 starts. The two runs try 8,643,160 and 19,261,200 action
codes, respectively. Neither improves any tested catalog rank
using the frozen destinations. The result is limited to the
imported state layers and that catalog. The initial launcher
failed because a local filename shadowed Python's `select`
module. Renaming the selector resolved the import before any
Game job ran.

## Recover the phase-eight continuations

At phase-zero start `010f070f0f0f030b0e06`, maximize the number
of bag orders ending in the old catalog subject to a legal
placement for every draw. In this pass, legal exhausted
destinations outside the catalog can score zero. Independent
Game replay reproduced both 5,040-order histograms.

| Policy | Distinct destinations | Distinct outside old catalog | Orders outside old catalog |
|---|---:|---:|---:|
| Original height-eight fold | 284 | 40 | 225 |
| Recombined policy | 245 | 44 | 184 |

The missing sets share one board. Search for a checked next
bag from each of the 83 distinct starts. With sixteen million
work units, a power-16 cache, an eight MiB table cap and a
fifty-second wall limit per job, 37 starts pass at height eight.
Of the remaining 46, 37 pass at height nine and nine pass at
height ten. No start needs height twelve. Each admitted program
passes the compiled Bend checker and independent actual-Game
replay of all 5,040 bag orders, including exact exhausted mask
and maximum terminal height.

Both sixth-bag policies pass compiled Bend's exact Atlas gate
against their own complete destination sets. The gate rejects
the old catalog slice, removal of one required destination and
replacement of exhausted masks with full bags.

## Check the route from empty and the expanded ranks

The [earlier route](PHASE-ZERO-EXITS.md) reaches this exact
phase-zero start after **276,101,280 five-bag prefixes** from
empty. Either policy now supports every pair of sixth- and
seventh-bag orders on that route, for **7,013,414,274,048,000
seven-bag prefixes**, an increase of 313,098,851,520,000 for
this branch. The two policies are alternatives for the same
prefixes.

The disk-backed verifier streams 29,416,684 edges across
19,757 options and 18,671 starts in 30.8 seconds and 25.1 MiB
peak command RSS. The live counts are **67, thirteen and zero**.
The repaired start is the only first-round survivor outside the
[105-board avoidance target](PHASE-SIX-ESCAPE.md). The prior
avoidance argument still covers its original target. An ingress
audit for a target that also contains the new survivor remains
open, as do a closed policy and universal entry from empty.

At most four Game workers ran concurrently. The broadest observed
union worker peaked at 238.4 MiB. The recovery cohorts took
33.9, 15.4 and 2.0 seconds and peaked at 79.4 MiB per observed
command. These samples describe individual commands. They leave
aggregate peak memory unmeasured.

The source revision is `88ff8199`. Plans, raw searches, replay
receipts and the rank shard are under `artifacts/policy-union/`.
The SHA-256 of `delivery.json` is
`44a23063c3a3c9b838d060207be7d8a26fd292e1f0bbc7025658b82589bf707d`.
`make check` passed all four ordinary entries covering 132 Bend
files. The full Bend and Rust suites, optional kernel verdict and
additional skill tools were skipped for this research record.
