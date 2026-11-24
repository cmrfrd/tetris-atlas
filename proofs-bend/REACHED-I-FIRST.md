# Exact I-first continuations from the third-bag frontier

Two reached phase-four boards have checked fourth-bag
policies for every order. When the fourth bag starts with I,
each policy guides all 720 remaining orders into a common
19-board phase-two set. Every destination has a checked
full fifth-bag continuation. This gives conditional coverage
of **417,359,174,400 five-bag orders from empty**.

## Choose a larger exact target

The [twelve-board target](MIRRORED-PHASE-TWO.md) has no
forced I-first return from any board in the audited
third frontier. Replay the I branch of 284 checked fourth-bag
programs on that frontier. The program with the fewest
distinct I-first destinations gives a new 36-board target.
It begins at a 14-cell phase-four board. Compiled Bend checks
the 307-row I suffix against all 36 exhausted destinations
and rejects a removed leaf or a wrong terminal bag.

Four destination boards already have checked fifth-bag
programs. Generate the remaining 32 with the bounded Bend
producer. All pass compiled Bend, the strict pressure audit
and a separate replay of all 5,040 orders. These certify
finite fifth-bag survival from the full 36-board target.

## Find every in-budget I-first predecessor

For phase-four starts with at most 14 occupied cells, use
budget 42 for `cells + 4 * remaining`. Two independent
inverse enumerators agree on every one of the 63 nonempty
submasks of 125. There are 14 winning states after I.
Taking the complete inverse image of one I placement gives
13 in-budget predecessors. The row-grid checker agrees on
the exact 13-board set, and joining it against the audited
third frontier finds two reached starts.

Build an online suffix from each reached start using the
exact inverse layers. Compiled Bend accepts both suffixes
and rejects missing-leaf and wrong-bag controls. The first
suffix has 196 rows and reaches 19 boards. The second has
82 rows and reaches two of those same 19. Graft the replies
onto full fourth-bag programs. Paired replay verifies
all 5,040 orders at each start and preserves every move
on the other six first-draw branches.

| Reached phase-four board | Three-bag prefixes | I-first fourth-bag orders | Checked five-bag orders after I |
|---|---:|---:|---:|
| `00000001070707010103` | 60,231 | 43,366,320 | 218,566,252,800 |
| `00000300030307010303` | 54,782 | 39,443,040 | 198,792,921,600 |

The two policies cover **579,665,520 fourth-bag orders**
across all first draws. The fifth-bag composition in the
table is conditional on I and uses disjoint prefix counts
within the same frozen third-bag frontier. The phase-two
target supports one more bag into a broader phase-zero
frontier. Guaranteed entry and closed renewal remain open.

## Evidence and bounds

The local checks at source revision `5098abbf` are in
`artifacts/reached-i-first/`. The two-worker reverse scan
took 64.1 seconds and peaked at 122 MiB per observed command.
The fifth-bag cohort took 11.9 seconds with two workers and
peaked at 81 MiB per command. The first predecessor audit
initially retained the older budget-52 guard. The corrected
budget-42 guard and exact comparison pass.

The verified `delivery.json` has SHA-256
`20353b903bdf9f1f5a7f80d27f2540eaf53268ce7fd17cef572cbd915d7a366f`.
The full Bend, optional and Rust suites were skipped for
this documentation-only change. The inverse recurrence uses
finite verified computation over compiled Bend Game, with
its soundness argument outside the ordinary Bend proof corpus.

## Verify all fourth-bag orders into the same target

Keep the 36-board target and budget 42. Reuse the 63 exact
I-free mask layers, then enumerate the other 64 masks with
both the column and row-grid implementations. All 127
nonempty layers pass the dependency audit. The full-bag
layer consists of **eight exact winners** among normalized,
collectively packed phase-four boards with at most 14
occupied cells. The same third frontier reaches two of
them, the earlier I-first starts.

From each winner, build an online policy by taking a legal
move into the exact child layer for each available draw.
Compiled Bend accepts all eight ranked graphs against their
reached terminal sets and rejects the removed-leaf and
wrong-bag controls. A separate replay checks every one of
the 5,040 orders per start. Together the eight policies use
22 of the 36 possible destinations. The two reached policies
share 19 destinations in total, and the second policy uses
only two boards in its 162-row graph. All destinations
match the existing checked fifth-bag catalog.

| Reached phase-four board | Three-bag prefixes | Fourth-policy rows | Reached destinations | Checked five-bag orders |
|---|---:|---:|---:|---:|
| `00000001070707010103` | 60,231 | 399 | 19 | 1,529,963,769,600 |
| `00000300030307010303` | 54,782 | 162 | 2 | 1,391,550,451,200 |

Every fourth- and fifth-bag order now survives after all
115,013 of those three-bag prefixes. The combined
**2,921,514,220,800 five-bag orders** are seven times the
previous I-first coverage for these same prefixes. The
phase-zero destinations still need checked continuation
into a recurring family, and other opening prefixes still
need a guaranteed entry policy.

The 64 newly enumerated layers took 76.2 seconds with four
workers, peaking at 207 MiB per observed command. The
compiled policy and replay checks peaked at 118 MiB per
command. The artifacts are under `artifacts/reached-all-first/`
at source revision `0d2f4d9b`. The delivery digest is
`797d263d404f8efa8df30ce843a03a3b6394a9ca4de241d0161a2f26696a0e5b`.
Focused checks pass. The full Bend, optional and Rust
suites were skipped for this documentation-only change.

### Check a parallel fallback with the I branch fixed

While the exact scan ran, try a forward alternative for
the first reached board. Keep all moves after I and the
first five moves on the other six branches. Folding the
last two moves reduces the fourth-bag frontier from 600
to 401 boards. The height-six and height-eight candidates
both need 311 new fifth-bag programs, so select height six.
Paired replay verifies all 5,040 orders, including every
move on the protected I branch.

All 311 new programs pass compiled Bend, pressure checks
and independent replay. Compiled Bend also accepts the
folded fourth bag against the complete 401-board catalog
and rejects the two target controls. This is a second
verified policy for the first reached board and adds no
opening prefixes to the compact result above.

The fold peaked at 354 MiB per command. The four-worker
continuation batch took 73.0 seconds and peaked at 83 MiB
per command. Its exact composition receipt is
`fold-composition/exact.json` under the same artifact
directory, with SHA-256
`ad5635209dc22ee0499e9c4b7cda498080e320269cc19f4535f29f726d7237f9`.


[UPSTREAM-EIGHT.md](UPSTREAM-EIGHT.md) checks entry into the
eight winners from the previous bag boundary and verifies
a new conditional route from empty.


[SIXTH-BAG-HANDOFF.md](SIXTH-BAG-HANDOFF.md) extends the
162-row policy's two destinations through every fifth-
and sixth-bag order.

## Widen the source budget to 24 occupied cells

Keep the same 36-board phase-two target and increase the
phase-four budget from 42 to 52. This includes all
normalized, collectively packed live phase-four boards
with at most 24 occupied cells. The exact scan completes
95 layers, with three work-capped layers and 29 omitted
dependencies. Every exact layer restricts to the earlier
budget-42 layer.

Use the verified exact layers as inputs for an upper-bound
pass. At a mask with missing dependencies, retaining only
the available draw constraints can enlarge the winning set.
Both enumerators independently verify 27 additional upper
layers. Five masks remain unresolved, while the full-bag
upper layer is exactly the eight previously certified
winners. Those eight programs establish the matching lower
bound, so **the winning start set is unchanged through 24
occupied cells**. In particular the wider budget introduces
no new reached starts on the audited third-bag frontier.

The four-worker exact and upper runs took 183.0 and 55.7
seconds, peaking at 237 and 243 MiB per observed command.
Artifacts are under `artifacts/reached-four-wide/`. The
comparison digest is
`d111a26f122681f9e4089ddcd06bb1b89ec548f46d0edcbc40cf9af5fe56894a`.
The focused checks used the Game at source revision
`7723c0c4` and passed. Full Bend, optional and Rust suites
were skipped for this documentation-only change. Larger
boards, wider targets and guaranteed entry remain open.
