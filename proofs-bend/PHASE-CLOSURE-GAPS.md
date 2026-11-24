# Checked phase-four and phase-six handoffs

The [recorded candidate](SHARED-THIRD.md) previously had no
phase-four or phase-six program whose every destination had
a checked next-bag program in the menu. Two replacement tails
and 469 new continuations establish one such handoff at each
phase. A round of closure pruning now retains at least one
start in every phase. The following round eliminates all starts.

## Check the missing exact destinations

Bag phase is the occupied-cell count modulo ten. Seven pieces
add 28 cells and each cleared row removes ten, so a complete
bag advances phase by eight modulo ten. Its phase-four and
phase-six transitions go to phase two and phase four,
respectively.

Freeze the previous 5,242 starts and select the phase-four and
phase-six programs with the fewest distinct destinations outside
that candidate. Hold their first five moves fixed. Enumerate
legal final-two-move options and prefer destinations with a
checked continuation, using a 128-entry singleton cache and
up to 128 retained offers per draw obligation. Try terminal
heights three, four, five, six and eight. Each fixed prefix has
an obligation without an offer at each of heights three, four
and five. Both height-six and height-eight alternatives pass
compiled Bend, pressure checking and independent replay. The
selected alternatives use height six and minimize new
continuation requirements among the checked choices.

| Start phase | Original endpoints | Folded endpoints | Originally unchecked | Newly required |
|---:|---:|---:|---:|---:|
| 6 | 264 | 187 | 241 | 164 |
| 4 | 448 | 324 | 429 | 305 |

Paired replay verifies all 5,040 orders for each replacement,
matches the first five moves and checks the exact endpoint
multiplicities. The 164 new phase-four and 305 new phase-two
programs pass compiled Bend, the height-eight pressure check
and independent replay of every next-bag order. The remaining
23 and 19 destinations already have checked programs. Compiled
Bend accepts each replacement against its exact exhausted-board
catalog and rejects a missing reached leaf or a wrong terminal
bag. Both starts therefore have a checked two-bag continuation
for all 25,401,600 local order pairs.

## Compose the covered entry prefixes

The revised compact opening reaches the phase-six start on 172
two-bag orders. Its new handoff covers 4,369,075,200 corresponding
four-bag orders from empty. The earlier weighted third-bag
frontier reaches the phase-four start on 18,616 three-bag orders.
That handoff covers 472,876,185,600 corresponding five-bag
orders from empty. Each composition uses the prefix weights and
policy of its own audited frontier.

## Check the expanded candidate for closure

The expanded menu has 6,683 checked options at 5,711 starts.
Ten options finish entirely within that candidate and retain nine
starts after one round. All five phases are represented among
the nine. The sole retained phase-four start is absent from
the phase-six replacement's 187 destinations. The phase-four
replacement likewise has none of its 324 destinations among
the retained phase-two starts. Exact pruning removes all nine
starts in the second round. This establishes the fixed point
of the recorded choices. Guaranteed safe entry and infinite
play remain open.

## Evidence and bounds

The artifacts are under `artifacts/phase-closure-gaps/`.
`freeze.py` reconstructs the initial exact candidate.
`fold.py`, `run.py` and `seal.py` bind the replacements
and new programs. `check-handoffs.py` runs the two exact
compiled checks and their controls. `check-prefixes.py`
binds the counts to the two input frontier digests.
`check-closure.py` audits the expanded menu and both rounds.
The initial paired-replay invocation used the wrong anchor
path and stopped. The corrected path passes both paired checks.

The four-worker continuation run took 110.9 seconds and
peaked at 81 MiB per observed command. The fold jobs peaked at
423 MiB per observed command. Closure pruning peaked at 36 MiB.
The focused checks passed. The maintained Bend sources and
build gates are unchanged. The full Bend suite, optional
BendTT and native/SQLite gates, and root Rust gates were skipped.


[NINE-BOARD-RETURN.md](NINE-BOARD-RETURN.md) checks alternative
moves into those same nine boards and rules out a guaranteed
one-bag return to the set.

## Recheck closure after the opening expansions

The two later [opening batches](SHARED-THIRD.md) add 1,388
distinct starts and five second-bag alternatives. The revised
opening also gives a new exhausted-empty option. Compiled Bend
accepts its refill and all 637 reached boundaries with their
checked second-bag programs. The missing-leaf and wrong-bag
controls are rejected.

Rebuild the menu from the checked endpoint receipts. Keep a
start in each round if it has an option whose every endpoint is
still present. An option with an endpoint outside the initial
menu cannot survive any subsequent round, so the streaming
audit discards its endpoint list after checking it. The
streaming audit reproduces both the original nine-board round
and the 14-board round from the expanded menu. Its peak RSS
falls from 1,484 MiB to 38 MiB when scanning the same receipts.

The final menu has **8,077 options at 7,099 starts**. Sixteen
options stay inside the full menu, retaining **14 starts**
after the first round. The second round removes all 14.

### Exhaust all one-bag returns into the 14 starts

Use these 14 boards as exact targets and test arbitrary legal
moves, including choices absent from the menu. For each source
phase, seed the successor phase and bound the occupied-cell
count plus four per remaining piece by the maximum source
cell count plus 28. This potential drops by ten per cleared
line, so the budget covers every path from the stated sources.

The [inverse recurrence](NINE-BOARD-RETURN.md) computes all
127 nonzero mask layers for each source phase. Two independent
enumerators agree on the exact state sets for 505 layers.
Empty-child induction discharges the other 130. Every full-bag
return layer is empty.

| Source phase | Source boards | Cell budget | Winning states with six pieces | Winning states with seven pieces |
|---:|---:|---:|---:|---:|
| 0 | 2 | 38 | 51 | 0 |
| 2 | 1 | 30 | 0 | 0 |
| 4 | 1 | 42 | 0 | 0 |
| 6 | 1 | 34 | 0 | 0 |
| 8 | 9 | 46 | 7 | 0 |

A separate replay takes every one of the 98 board and first-draw
pairs and checks all 40 placement codes in compiled Bend Game.
Even given the first draw, no placement has a guaranteed
six-piece continuation into the target. Any nonempty subset of
these 14 boards is therefore excluded as a closed family at
every bag boundary. A larger safe family or a policy that
returns after several bags remains open.

The four-worker reverse run took 39.8 seconds and peaked at
108 MiB per observed command. Focused checks passed at source
revision `60b33a10`. The full Bend suite, optional BendTT and
native/SQLite gates, and root Rust gates were skipped for
this documentation-only change. The reverse recurrence is
checked by finite computation over compiled Bend Game. Its
soundness argument is outside the ordinary Bend proof corpus.

The scripts and receipts are in `artifacts/expanded-opening-closure/`.
`menu-streamed.json` has SHA-256
`8c0bfbe00a340703b8d7101b42f3988ae57f9e2e6745979c63e92c0cc9cfb07a`.
The inverse audit has SHA-256
`e02e0ef42241144f4f1b39f285d17ce9805e3ce1ff7a507757cad680bc4ac2a1`.
`delivery.json` binds both to the first-draw replay and Game
artifact, and confirms the same exact 14-board target throughout.

## Test returns over several bags

Use the same 14-board target and allow arbitrary intermediate
boards. An adversary can start every bag with I. For each start
phase, compute the exact six-piece winning layer at mask 125,
with terminal boards from the phase that follows a complete
bag. A successful I placement would have to enter that layer
to guarantee a target finish. Only nonempty submasks of 125
are needed for this check.

For the first pass, bound play from any of the 14 boards
through five bags. For target phase `q` at bag `k`, the initial
phase is `(q - 8*k) mod 10`. The last bag's cell budget is at
most the largest initial board of that phase plus `28*k`, before
subtracting any clears. Taking the maximum over `k = 1..5` gives
budgets 158, 150, 142, 154 and 146 for last-bag start phases
zero, two, four, six and eight, respectively. All five
six-piece winning layers are empty. The 315 positive-rank
layers complete, with 269 dual enumerations and 46 empty-child
steps.

The second pass removes the horizon bound. The Bend
[capacity law](NORMALIZED-CAPACITY.md) gives at most 180
occupied cells on a live normalized board. Round 180 down to
the largest count in each start phase and add 28. After the
I placement, `cells + 4 * remaining` is at most that same
budget, and every subsequent clear decreases it.

| Last-bag start phase | Target phase | Full-height budget | Winning states after I |
|---:|---:|---:|---:|
| 0 | 8 | 208 | 0 |
| 2 | 0 | 200 | 0 |
| 4 | 2 | 202 | 0 |
| 6 | 4 | 204 | 0 |
| 8 | 6 | 206 | 0 |

The full-height audit again verifies 269 layers by dual
enumeration and 46 by empty-child induction. Restricting each
layer to the earlier five-bag budget reproduces its exact set. The row-grid checker rejects a control
with one winning state removed from an otherwise valid
rank-one layer and the digest updated to match.

This rules out guaranteed entry to the 14 boards at any
**positive** bag boundary from empty. It also rules out
guaranteed return to them from any reachable bag boundary,
regardless of the return horizon. To see this, choose I at
the start of each bag. If the player survives that placement,
its successor lies outside the exact winning layer, so the
remaining draws can be chosen to make the player lose or
finish outside the target. Repeat at each subsequent
boundary. For any fixed online player policy the resulting
draws form a legal 7-bag sequence. This argument permits the
player to change its placements, intermediate targets and
intended return time. Larger safe sets remain open.

Both runs used four workers. The five-bag pass took 72.0
seconds and peaked at 142 MiB per observed command. The
full-height pass took 76.4 seconds and peaked at 140 MiB.
These are command peaks. The focused checks ran at revision
`928b4069` and passed. This is an exact finite computation
over compiled Bend Game followed by a recurrence argument
outside the ordinary Bend proof corpus. The full Bend,
optional and Rust suites were skipped for this
documentation-only change.

The two runs are under `artifacts/five-bag-closure-core/`
and `artifacts/full-height-closure-core/`. The full-height
`delivery.json` binds the layers to the same target and
compiled game and has SHA-256
`bad1c118271d261b2c53d636c7873d1dce273d5451b3cd02c238d1203b7a4267`.
