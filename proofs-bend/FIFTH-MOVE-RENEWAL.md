# Revising the fifth move

[REFLECTED-RENEWAL.md](REFLECTED-RENEWAL.md) gives the exact 2,026-board
target K′ and a counterstrategy against preserving the first five
moves of each recorded phase-eight opening. This experiment asks
whether the player can keep the first four moves and reach K′ by
varying the last three.

## Check the state before the fifth draw

Keep one verified adversarial prefix for each of the seven current
draws at all 1,710 recorded phase-eight roots. Retain the first four
placements of each prefix. The 11,970 cases reach 9,848 distinct
states before the fifth draw. A key includes all ten columns and
the exact remaining bag. These states are conditional on actual
prefixes of the recorded policies. All 930 endpoints of the checked
hybrid first-bag policy occur among the roots.

For every remaining draw, try each of the forty rotation and
column codes and look up the full successor in the original or
virtual reflected two-piece bank. The player picks a fifth move
after seeing the fifth draw. Each selected two-piece continuation
already has a response for both orders. All three remaining draws
must have a selected reply to build a three-piece program.

This pass produces **218 complete programs**. Each independently
replays the four-placement origin, checks all six remaining bag
orders, matches every leaf against K′ and passes compiled exact
Bend acceptance. For each sampled counter prefix the verified fifth
move differs from the blocked one. Removing a reached leaf or
changing its bag makes the Bend checker reject.

The remaining 9,630 states receive direct exact search without
the hint index. The 443 states with one or two hints are checked
alongside five known positive controls and one no-hint state per
represented mask. The rest run in 32-request shards. Both passes
finish and every unresolved state yields an adversarial fifth
draw. The result classifies these 9,848 specific states. The first
fallback launch stopped during planning because it expected all
35 three-piece masks in the sample. The corrected launch uses the
eight masks actually present among no-hint states.

## Repair the selected whole-bag policies

Install the 218 admitted suffixes wherever their exact state
matches within the 219 affected historical policies. The
replacements preserve the first four decisions and keep the
historical moves on unmatched paths. The alternate-prefix
search below finds seven more three-piece programs. It installs
them with the first set in all nine recorded programs where one
of the seven can be reached under the original first four moves.

Each revised policy receives fresh compiled Bend acceptance,
independent pressure-family replay and paired actual replay of
all 5,040 orders. Paired replay checks decisions before the suffix,
preservation of every order already in K′ and the absence of any new
destination outside K′. Using the final version per root, **221**
policies gain **6,104** returns into K′, summed across policies.
Of these policies, 119 are actual first-bag endpoints and gain
3,276 returns. The highest whole-bag coverage in the cohort is
765 of 5,040 orders, and the strongest first draw is 288 of 720.
Every revised policy still has an outside-K′ endpoint.

## Exact counterstrategies with the first four moves fixed

For a negative three-piece state, the witness names the fifth
draw. For each legal fifth move it gives a sixth draw such that
every legal sixth move leaves the final piece without a legal
placement into K′. The final draw is already determined by the exact
bag. The independent checker tries all forty codes at each step
and uses exact leaf membership. It rejects a witness that omits a
fifth move or names a sixth draw absent from the bag.

The original prefixes already give a three-piece obstruction for
11,674 cases. The 218 repairs reach 296 other cases. In 139 of them,
a different legal four-placement prefix reaches a previously
checked negative state. The other 157 cases receive up to three
alternative prefixes each. Direct search of the 462 distinct new
states gives 455 obstructions and seven verified positive programs.
Every one of the 157 cases has a checked obstruction among its
alternatives.

The independent checker covers **10,085 distinct negative states**
and replays all **11,970 four-placement origins**. It includes the
fresh prefix for every repaired case. Thus keeping the first four
moves of these recorded programs cannot guarantee return to K′
within the bag, even if the player can choose any legal last three
moves online. These cases give exact prefixes for changes at the
fourth placement or earlier. Return under a different prefix or
horizon, certified safe closure, and guaranteed safe entry remain
open.

## Execution bounds and evidence

`artifacts/fifth-move/` holds the plans, compiled Bend receipts,
independent replays, controls and delivery audit. Search and counter
jobs cap work at four million Game operations, forty internal seconds
and fifty external seconds. The controller runs at most four Game
processes at once. Retained graph tables have at most 65,536 rows and use at
most eight MiB, and the exact search memo holds at most 32,768
states. The index uses an eight-MiB SQLite page cache, mmap off,
and file-backed temporary storage. These limits bound the retained
algorithmic state and per-job work. The independent counter pass
replayed 481,213,920 placements in 106.58 observed seconds.
The largest observed command RSS was 86,523,904 bytes.

The maintained Game, proof sources and build gates match the
revision that passed the full Bend suite. The new finite acceptance,
paired replays and counter checks ran on those sources. The full
default suite, optional BendTT and native/SQLite gates, and root
Rust gates were skipped for this research computation.


[FOURTH-MOVE-RENEWAL.md](FOURTH-MOVE-RENEWAL.md) reuses the checked
prefixes to search for changes at the fourth placement.
