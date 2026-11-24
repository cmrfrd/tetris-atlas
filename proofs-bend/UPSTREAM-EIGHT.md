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

## Check entry at any later bag boundary

All 17 targets have phase four. A visit to any of them at
a bag boundary must therefore follow a bag started in
phase six. The Bend [occupancy capacity law](NORMALIZED-CAPACITY.md)
bounds live normalized boards by 180 cells. The largest
count in phase six is 176. Adding 28 for a full bag gives
budget 204, which covers every possible state after the
first I placement and the rest of that bag.

At budget 204 the exact scan checks 55 layers. One
work-capped mask blocks seven dependent calculations.
The independently checked upper-bound pass resolves
those seven dependencies. The resulting six-piece upper
layer is empty. Restricting all 62 checked exact or upper
sets to budget 74 reproduces the earlier sets.

An adversary can start every phase-six bag with I. After
a legal I placement, the remaining draws can be chosen
so that play either loses or finishes outside the target.
The other phases cannot reach these targets at all.
Repeating this choice rules out **guaranteed entry to any
of the 17 boards from empty at any bag horizon**, even
when the policy can change its intended entry time.
It also excludes guaranteed return to that target from a
reachable bag boundary. The argument concerns this target.

The four-worker exact and upper passes took 55.6 and
23.5 seconds, peaking at 174 and 181 MiB per observed
command, respectively. They use finite independent checks
over compiled Bend Game and a separate recurrence argument.
The evidence is in `artifacts/upstream-full-height-i/`. Its
delivery digest is
`ccf08fd781fdc72c1a7cc4f28aa7aa3bf8561e8532f373393d25215aa313e617`.

## Verify the Z-first route from the same opening policy

The unchanged last-move scan found no match for the reflected
Z-first board. Work backward two moves instead, over all 21
two-piece masks at second-bag budget 56. Two enumerators agree
on 3,369 state-and-mask keys. Joining against 609,212 rank-two
rows finds one reached row, with I and J remaining. Compiled
Game verifies an online reply for either order. Both replies
lead to the reflected third-bag start.

The new row occurs after one first-bag order, and paired
replay checks the redirect on two second-bag orders. The
two displaced endpoints had no selected third-bag program in
the audited continuation catalog. A fresh compiled Bend
check accepts the same opening with both tail redirects in
its 637-board catalog, with the usual removed-leaf and
wrong-bag controls. The redirects affect different first-bag
boundaries.

Reflect the full S-first third-bag program and replay all
5,040 orders. Compiled Bend and pressure checks pass. Every
Z-first order reaches `03010107070701000000`, with checked
fourth and fifth bags for every order. The new Z route covers
**36,578,304,000 five-bag orders**. Together the S and Z
routes under the same opening policy cover **329,204,736,000
five-bag orders** conditional on their respective first
draws. All third-bag orders survive after the 18 redirected
two-bag prefixes.

The evidence is in `artifacts/upstream-z-second-two/` with
delivery digest
`7d93937b9068fb58287906132379e46e4d47a653890f8b01171983a8ab5781fb`.
Both experiments were checked at revision `499d648b`.
Focused checks passed. Full suites were skipped for this
documentation-only change. Larger safe targets and
guaranteed entry into them remain open.


[WIDER-I-RESPONSE.md](WIDER-I-RESPONSE.md) verifies I-first
replies into a wider target and completes both bags at a
second reached phase-six board.
