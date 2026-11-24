# Check two bag handoffs outside the 106-board avoidance target

Stream the [previous catalog](POLICY-UNION.md) and bind it to
its checked rank digest. For each start outside the 106-board
avoidance target, count distinct exhausted destinations that
lack any checked next bag. Select the two options with the
fewest missing destinations. Both start at phase eight.

| Start | Exact destinations | Missing next-bag policies | Tall missing keys |
|---|---:|---:|---:|
| `015f7f3fff3f7ffbbe36` | 116 | 116 | 80 |
| `00070303030303010701` | 177 | 160 | 0 |

The missing sets are disjoint. Independently replay every bag order
for both source options and compare their complete destination sets
with the frozen catalog. The first start is itself a destination
of the original sixth-bag fold from the reached phase-zero board
`010f070f0f0f030b0e06`.

## Verify all 276 continuations

Search for a full bag from each missing exact phase-six start.
Use sixteen million work units, a power-16 cache, an eight MiB
table cap and a fifty-second external wall limit per search.
All 160 missing continuations of the second option and nine of
the first pass with a height-eight terminal bound. The other
107 pass with a height-twelve bound. The height-sixteen and
height-twenty queues are empty. The playable height stays at
twenty throughout.

Every admitted program passes compiled Bend and separate
actual-Game replay of all 5,040 orders. Replay checks the
exhausted mask, exact board words and the permitted terminal
height. Both source programs pass the compiled Bend exact Atlas
gate against their complete checked continuation sets. It
rejects the old catalog slice, removal of one required
destination and substitution of full bags at the boundary.

## Compose the reached branch and verify the ranks

The earlier route reaches the phase-zero parent after
276,101,280 five-bag prefixes from empty. Exactly eight
sixth-bag orders per such prefix reach `015f7f3fff3f7ffbbe36`
under the selected fold. Now every seventh- and eighth-bag
order on that branch has a checked online response. This gives
**56,107,314,192,384,000 eight-bag prefixes** for that
conditional route.

The expanded catalog has 20,033 options at 18,947 starts.
The independent disk-backed rank verifier streams 29,626,619
edges in 31.0 seconds with 26.1 MiB peak command RSS. The live
counts are **69, thirteen and zero**. The two selected starts
are the only new first-round survivors and both are outside
the 106-board target. The earlier avoidance claim still applies
to its 106 boards. The enlarged menu has empty closure, and
guaranteed entry and infinite play remain open.

The two recovery cohorts ran with up to four Game workers and
took 86.3 and 16.4 seconds, with 77.3 MiB peak RSS per observed
command. Aggregate memory was not measured. Source revision
`1d2a3d59` and the frozen catalog, inputs and receipts are
bound by `artifacts/avoidance-escape/delivery.json`, SHA-256
`9275ee46c7c2f89c52d0b463be8934f97034ae37c60854a22437087dba9423ac`.

Focused compiled Bend, independent replay and closure checks
passed. `make check` passed all four ordinary entries covering
132 Bend files. The full Bend and Rust suites, additional skill
tools and optional kernel verdict were skipped.
