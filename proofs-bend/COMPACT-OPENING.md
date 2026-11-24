# Compact all-order opening from empty

The revised online opening covers all 25,401,600 ordered pairs
from actual init. It reaches **644 first-bag boards** and
**366,916 second-bag boards**. The exact third-bag census covers
**3,253,310 ordered pairs** and all 16,396,682,400 corresponding
ordered triples. One first-bag board has every second- and third-bag
order covered. The revised opening reaches it on 129 of 5,040
first-bag orders. Guaranteed safe entry and closure remain open.

## Share exact first-bag destinations

Start with the [930-board hybrid opening](HYBRID-TWO-BAG-ENTRY.md)
and the 2,046 exact exhausted phase-eight starts with checked
second-bag programs in the recorded menu. For each decision
with two pieces remaining, enumerate final-two-move options
using compiled Game. Each option chooses a move for the current
draw. The last draw is determined by the remaining bag mask.
Keep up to 128 offers per obligation. Prefer offers with checked
continuations and select common destinations greedily across
the obligations. Preserve the destination that already had
[complete third-bag coverage](COMPLETE-THIRD.md) for each order
that reached it.

With the first five moves fixed, terminal height two and three
each have an obligation without an offer. At heights four and
six, the checked alternatives each reach 644 catalog boards.
Select height four. Independent replay compares the first five
decisions on all 5,040 orders and checks the exact histograms.
The selected policy preserves the destination on all 128
previously guaranteed first-bag orders and adds one more.
Compiled Bend accepts the actual-empty opening against its
exact 644-board catalog. Bend rejects a removed leaf and a
wrong terminal bag.

## Compose the reduced two-bag frontier

Use the checked histogram and program for each of the 644
handoff boards. The selection uses 628 unchanged programs
from the weighted third-bag frontier, the one complete
third-bag handoff, and 15 previously checked bank programs.
Two independent counts agree for the bank programs, including
all 75,600 second-bag orders at those 15 starts. Recompute exact
weighted counts with disk-backed joins and check equality between
the frontier and the weighted edge relation in both directions.

| Checked quantity | Previous opening | Compact opening |
|---|---:|---:|
| First-bag endpoints | 930 | 644 |
| Second-bag endpoints | 487,983 | 366,916 |
| All ordered pairs | 25,401,600 | 25,401,600 |
| First-bag orders with complete third-bag coverage | 128 | 129 |
| Second-bag prefixes with third-bag coverage under the old bank | 2,916,995 | 2,882,359 |
| Second-bag prefixes after the new checks | 2,916,995 | 3,253,310 |

Freezing the 64 highest-weight uncovered second-bag endpoints
supplies 64 new programs into the exhausted height-eight
pressure target. Each passes compiled Bend, pressure checks
and independent replay of all 5,040 third-bag orders. These
add 370,951 covered pairs to the compact opening. The counts
refer to their respective online policies. Some first-bag
destinations changed, so the two policies can cover different
individual prefixes.

The same moves also pass a fresh exact Bend check from the
exhausted empty board, with independent replay reaching the
same 644 endpoints. Add this refill version and the 64 new
continuations to the recorded closure menu. Its 5,199 options
over 4,233 starts eliminate to 4 starts and then to 0.

## Evidence and bounds

The artifacts are under `artifacts/compact-opening/`.
`compare-first.mjs` verifies the unchanged prefix and both
histograms. `freeze.py` and `check-first-entry.mjs` bind the
644-board catalog to the actual-init proof. `tally-second.py`
and `compose-second.py` reconstruct all two-bag counts.
`run-third.py` and `audit-third.py` check the third-bag additions.
`check-exhausted.py` checks refill from empty and
`check-closure-with-refill.py` audits the expanded menu.
The rebuilt frontier SHA-256 is
`02fcc3d9041270dd991e22de945497f7692b87f3f129e8671b2df37510c6557a`.

The fold took 3.3 seconds with peak observed command RSS of
173 MiB. The 64 new third-bag checks took 16.7 seconds with
four workers and peak observed command RSS of 79 MiB. The
frontier join took 6.0 seconds with peak RSS of 97 MiB. SQLite
uses an 8 MiB page cache per connection, file-backed temporary
storage and disabled memory mapping.

Focused checks passed. The maintained Bend sources and build
gates are unchanged. The full Bend suite, optional BendTT and
native/SQLite gates, and root Rust gates were skipped.


[SHARED-THIRD.md](SHARED-THIRD.md) reuses this opening and checks
three further complete third-bag handoffs.
