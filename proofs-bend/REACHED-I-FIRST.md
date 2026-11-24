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
