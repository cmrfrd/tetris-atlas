# Earlier placements on the verified first-bag frontier

[FOURTH-MOVE-RENEWAL.md](FOURTH-MOVE-RENEWAL.md) gives 49 complete
four-piece continuations into the exact 2,026-board target K′.
This follow-up tests them both in fresh first-draw searches
and as conditional replacements at the third move.

## First-draw search

The two cohorts use the same ten exact first-bag endpoints and all
seven possible next pieces at each. The first search builds only
the moves required to join a known four-piece continuation.
The second also searches down to the pair bank, reuses all 225
admitted three-piece programs and the 49 four-piece programs, and
prunes exact three-piece states with independently checked
obstructions into K′. The target and the full bag word stay
bound to each lookup. The phase-six part of K′ contains 223
boards and is closed under column reversal. Discovery can use
reflected program hints through the existing lazy table reader.

The four-piece cutoff completes all 70 queries in 3.92 seconds
with 679,626 placement calls and three upper-bank hits. The deeper
cutoff completes all 70 in 109.38 seconds with 187,972,608 calls,
15 upper-bank hits and 129 exact obstruction prunes. Both cohorts
finish below their work caps. Neither yields a complete
first-draw response within its searched program space.
The queries remain UNKNOWN for unrestricted strategies.

## Conditional third-move replacements

For each of the 930 actual endpoints of the checked hybrid first
bag, take its latest checked whole-bag policy. Freeze every one
of its 42 ordered two-draw prefixes. The 39,060 prefixes reach
31,090 distinct states with five pieces remaining.

At each such state, test the forty placement codes for every
available third draw against the exact rank-four catalog and
its virtual reflection. The scan finds 92 supported state and
draw pairs, including 13 reflected hits. Each of those states
has one supported draw under this catalog. The full-state match
uses the ten columns and the remaining bag.

Install each reply only at its matching draw slot. All other
choices use the previous program. Fresh compiled Bend and
independent pressure replay accept the 45 resulting whole-bag
policies. A separate paired replay checks all 5,040 orders per
policy, checks unchanged moves for the first two draws, and
ensures that every order using a replacement returns to K′.
The 3,600 replayed orders using replacements include **572
additional exact returns** across 12 improved policies.
Previously covered orders remain covered, and no new endpoint
outside K′ is introduced. The latest whole-bag programs at
these roots still have outside-K′ endpoints.

## Work and evidence

The third-move scan uses 6,215,277 compiled Game placement calls
in 6.37 observed seconds. All passes use up to four concurrent
Game processes. The first-draw searches retain at most 32,768
memo entries and 65,536 generated plus imported graph rows.
SQLite uses eight MiB page caches, mmap disabled and file-backed
temporary storage. The largest observed command RSS is
157,696,000 bytes. These are per-command observations and
structural bounds.

The delivery audit in `artifacts/early-renewal/` checks all 39,060
prefix identities, both first-draw cohorts, and every new
comparison and acceptance receipt. Game, pure proof sources and
build gates match the prior checked revision. Fresh finite checks
passed. The full Bend suite, optional native/SQLite and BendTT
gates, and root Rust gates were skipped. Safe closure and universal
entry from empty remain open.
