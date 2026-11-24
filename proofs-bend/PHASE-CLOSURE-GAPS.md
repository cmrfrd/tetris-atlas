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
