# Check a two-bag continuation outside the phase-six slice

On the reached phase-eight branch `015f7f3fff3f7ffbbe36`, all
116 phase-six destinations had one checked bag. The closest
recorded option to a second bag still needed 260 continuations.
Its start is `00007000f7000ff0007f000ff000ff0003f000fd001ee0007a`,
which lies outside the 12-board phase-six avoidance slice.
[Prior branch and obstruction](AVOIDANCE-ESCAPE.md)

## Reduce the missing destinations

Keep the first five actions on every draw history. Enumerate
the last two legal placements using actual Bend Game. Use exact
twenty-bit columns for terminal keys, retaining the compact
encoding when every column fits in one byte. Retain at most
64 offers per response and 262,144 offers per fold. The selection
greedily covers the most remaining response obligations with one
destination at a time. Two responses at the same prefix still
choose their actions by current draw.

The fixed prefix has an obligation with no offer at height eight
and at height ten. The height-twelve fold needs 197 distinct
destinations, down from 260. All 197 lack a checked next bag in
the prior catalog. Compiled Bend accepts the fold. Independent
paired replay covers all 5,040 orders, checks the exact
terminal histograms and verifies that the first five placements
are identical. At least one of the final two moves changes on
3,013 orders.

## Check the ninth bag

Freeze the 197 phase-four destinations. With sixteen million
work units, a power-16 cache, an eight MiB output table cap and
a fifty-second wall limit per query, 136 pass under the
height-twelve terminal bound. The remaining 61 pass at sixteen.
All 197 pass compiled Bend and independent Game replay of all
5,040 bag orders. The playable field remains twenty rows.

The folded eighth-bag policy passes the exact compiled Bend
handoff against the 197 checked starts. The gate rejects the
previous slice, omitting a required destination and substituting
full masks for the exhausted bags.

At this phase-six start, the route from empty comprises
**77,308,358,400 seven-bag prefixes**. These follow the
checked phase-zero fold for eight sixth-bag orders and the
phase-eight policy for 35 seventh-bag orders on each
contributing prefix. Every eighth- and ninth-bag order can
now follow on that route, for **1,963,755,996,733,440,000**
nine-bag prefixes.

## Recheck catalog ranks

The new phase-six board survives the first pruning round.
The counts are **70, thirteen and zero**. This adds a
two-bag phase-six target outside the earlier slice. The ingress audit below checks whether the new target can
support a three-bag phase-eight policy.
Safe closure and universal entry from empty remain open.

The disk-backed verifier streams 29,762,262 edges across
20,231 options at 19,144 starts. It takes 32.0 seconds with
25.3 MiB peak RSS for that command. The fold peaks at 213.4
MiB. The recovery passes take 57.7 and 8.8 seconds, with up
to four workers and 76.8 MiB peak observed command RSS.
Aggregate memory remains unmeasured.

At source revision `4797ebf8`, plans, reports and rank receipts
are under `artifacts/phase-six-bottleneck/`. The SHA-256 of
`delivery.json` is
`3eeb6773d04a348a8da58a899b30190413b0acafce9f49062314c9f65b24a753`.
Focused compiled Bend, independent Game replay and rank checks
passed. `make check` passed all four ordinary entries covering
132 Bend files. The full Bend and Rust suites, additional skill
tools and optional kernel verdict were skipped.

## Test the expanded target after I-first

Add the new board to the prior 12-board phase-six avoidance
slice. Load it as ten exact twenty-bit columns. All seven
phase-six boards with two checked bags are in the resulting
13-board slice. Test from phase eight at the 206-cell budget
for the normalized starting board and the seven incoming
tetrominoes. The environment draws I first.

The packed-column producer and independent row-grid verifier
agree on every one of the 63 nonempty suffix masks. The
six-piece layer after I is exactly empty. The upper audit
reuses all 63 complete layers without launching more Game
workers. Every legal I placement from phase eight leaves
these same six pieces, so no phase-eight board can force
a handoff into the present seven two-bag phase-six starts.

The four other phase slices and their obstructions carry
forward. An adversary can avoid the resulting **109 boards**
at every positive-time bag boundary from empty or force a
loss. The enlarged target contains all 70 first-round
survivors. [Five-phase avoidance argument](FIVE-PHASE-AVOIDANCE.md)

The exact pass took 89.2 seconds using up to four workers
and 221.4 MiB peak observed RSS per command. The receipt
combiner initially expected worker RSS logs for the upper
pass. The corrected receipt leaves that metric unset when
the upper pass reuses the exact layers and runs no Game jobs.
Aggregate peak memory was unmeasured.

At source revision `de4216be`, inputs and receipts are under
`artifacts/phase-six-bottleneck-ingress/`. The SHA-256 of
`manifest.json` is
`cd75a661f628ef9110bfaccb16bf483134bf47489df5ebd351b20206b65a106a`.
The focused checks and `make check` passed. Full suites,
additional skill tools and the optional kernel verdict were skipped.

[SHARED-PHASE-SIX.md](SHARED-PHASE-SIX.md) verifies two more two-bag
continuations from the same reached phase-eight branch.
