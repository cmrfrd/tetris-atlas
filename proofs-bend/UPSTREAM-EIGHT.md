# Entry into the eight checked fourth-bag starts

The [eight-board target](REACHED-I-FIRST.md) has a checked
two-bag continuation from each member. No board in the
audited two-bag frontier can force entry into that target in
one bag. A verified change to one second-bag decision also
finds a new conditional route from empty that reaches the
target when the third bag starts with S.

## Check the predecessor layers

A third-bag start has phase six and a target board has phase
four, where phase is occupied cells modulo ten. Check the
inverse recurrence with budget 44 for `cells + 4 * remaining`.
This covers all phase-six starts with at most 16 occupied
cells and allows any intermediate height up to 20. Two
independent enumerators and empty-child induction check all
127 nonzero mask layers. The full-bag winning layer is empty.
Only the six-piece layer after S is nonempty, with two states.
The exact first-move preimage of those states contains one
board. It is absent from the recorded two-bag frontier.

The largest board in the audited two-bag frontier has 46
cells. At budget 74 the two enumerators verify 111 layers.
A capped rank-three calculation leaves 14 dependent masks
unresolved. Increasing the work cap leaves that calculation
at the candidate limit. The six-piece layer after I excludes
every state in the larger budget and has independently
checked dependencies. The I draw alone makes the full-bag
winning layer empty. This excludes guaranteed one-bag
entry from **all 365,195 boards** reached after the
**25,401,600 two-bag prefixes** in the audited policy.

## Bind the S-first reply to actual play from empty

Compute all seven singleton preimages of the one phase-six
board found in the smaller run, allowing the maximum cell
budget of the second bag. The two enumerators agree on
270 state-and-mask keys. Join them to the 903,918 rank-one
rows across the 637 checked second-bag programs. There is
one match. The verified final J placement changes from
R180 at column five to R90 at column five. Exact replay
of the source program shows that this row is used by four
second-bag orders after each of four first-bag prefixes.

Compiled Bend accepts the edited second-bag program. It
also accepts the original opening against the revised
637-board continuation catalog and rejects removal of a
reached leaf and the wrong-bag control. A byte comparison
confirms that the edit changes one move word.

From the newly reached board, compiled Bend accepts a
63-row S-first suffix into one of the eight target boards.
The suffix passes the same two controls and replays all
720 remaining orders. The full third-bag policy uses this
suffix when S is first and a checked pressure policy
otherwise. Paired replay verifies all 5,040 third-bag orders
and preserves every move on the other six first draws.

The new policy verifies **80,640 third-bag orders** after
the 16 redirected two-bag prefixes. The **11,520 S-first
third-bag orders** all enter `00000001070707010103`,
whose checked continuation covers every fourth- and
fifth-bag order. This gives **292,626,432,000 five-bag
orders** under the S-first condition. Guaranteed entry to
a recurring family for every legal draw remains open.

## Evidence and bounds

The artifacts are under `artifacts/upstream-eight/` and
`artifacts/upstream-eight-wide/` at revision `93a3343d`.
The inverse runs took 39.9 and 107.4 seconds with four
workers each. They peaked at 138 and 195 MiB per observed
command. The larger run does not resolve every first draw.
Its exact I-first layer is sufficient for the stated
exclusion.

The delivery digest is
`35b193aa96f846269be0a3db1d62b1a40c1337ef05bab2bba26a6944dcf8c5ff`.
It binds both audits, the checked first-through-fourth
handoffs and the preexisting fourth-to-fifth catalog.
The inverse recurrence uses finite independent checks over
compiled Bend Game with a separate soundness argument.
Focused checks passed. Full Bend, optional and Rust
suites were skipped for this documentation-only change.

## Widen to 17 checked fourth-bag starts

Add the previously verified phase-four handoff from
[PHASE-CLOSURE-GAPS.md](PHASE-CLOSURE-GAPS.md) to the eight
compact starts. Also reflect those eight compact fourth-bag
policies and the 22 fifth-bag programs they reach. Reflect
both the columns and the draw labels, exchanging S with Z
and L with J. Each transformed row round-trips. Compiled
Bend and independent Game replay check all 5,040 orders per
reflected program. The eight reflected fourth-bag programs
also reject a removed leaf and a wrong terminal bag.

The union has 17 distinct phase-four starts with complete
fourth- and fifth-bag policies. Five of them occur in the
audited third-bag frontier. The two newly checked reflected
starts account for an additional **32,421 three-bag
prefixes** and **823,545,273,600 five-bag orders** within that
frontier. Combining all five disjoint starts gives **166,050
three-bag prefixes** with every continuation through bag five,
or **4,217,935,680,000 five-bag orders**. These counts use the
same earlier opening policy.

### Recheck one-bag entry

At budget 44, independently check all 127 layers for the
nine-board union and the full 17-board target. Both
full-bag layers are empty. The nine-board target still
has only the earlier S-first predecessor. The 17-board
target has two conditional predecessors, one after S and
one after Z, related by reflection. Neither is reached
on the audited second-bag frontier. The Z-first board
has 270 exact last-move preimages across the seven
singleton masks, with zero matches in the 903,918 rank-one
rows of the checked second-bag programs.

At budget 74 for the 17-board target, compute the submasks
needed after I. The exact run checks 55 layers before one
work-capped layer prevents seven dependent calculations.
All 55 exact sets restrict to the corresponding budget-44
sets. Propagate verified upper bounds by dropping missing
draw constraints and retaining the others. Any true winner
must still meet those retained conditions. Two enumerators
check seven new upper layers. The resulting six-piece
upper layer is empty. Thus I still excludes a guaranteed
third-bag entry to the expanded target from all 365,195
boards of the audited two-bag frontier.

The budget-44 runs took 45.0 and 72.7 seconds for the nine-
and 17-board targets. The wide exact pass and upper pass
took 53.4 and 22.6 seconds, respectively. Each run used
four workers. Peak RSS was 194 MiB per observed command.
The artifacts are in `artifacts/upstream-nine/`,
`artifacts/upstream-reflected/` and
`artifacts/upstream-reflected-wide-i/` at revision `7f88cd5c`.
The delivery digest is
`3d0cafd50c89713418bb456a99e516eda27783f4a839a26606ee9cfd674138a7`.
Focused compiled and finite checks passed. Full suites
were skipped for this documentation-only change.
A larger target, a longer entry horizon and closed
renewal remain open.
