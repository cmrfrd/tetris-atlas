# Verify the two phase-zero continuation frontiers

The [closure gap audit](PHASE-TWO-ESCAPE.md#locate-exact-obligations-for-a-further-pruning-round)
identifies two phase-zero boards whose policies can advance six
phase-two starts to the next pruning round. Use their checked
height-six folds. Their complete phase-eight frontiers are 602
and 846 boards, including 529 and 718 without a verified next bag.
Three missing boards occur in both frontiers, giving 1,244 distinct
phase-eight starts to check.

## Bound the continuation batch

Freeze the exact board keys, exhausted bag, Game and checker
digests, and the predecessor fold receipts. Each bounded native
search uses sixteen million work units, a power-16 cache, an
eight MiB output limit and a fifty-second external wall cap.
Schedule at most four Game workers. A completed search requires
independent compiled Bend acceptance, strict pressure checking
and full Game replay before admission to the catalog.

All 1,244 searches met the three acceptance gates. The batch
took 311.6 seconds with four workers at 84.6 MiB peak RSS per
observed command. The catalog adds 1,244 verified continuations
and the two phase-zero folds as separate options.

## Compose the reflected opening through bag seven

Use the checked reflected fourth-bag policy from the Z-first branch
of the [mirrored phase-two opening](MIRRORED-PHASE-TWO.md). The independently
audited third-bag frontier reaches its start on 62,491 prefixes.
A fresh fourth-bag replay checks all 5,040 orders and confirms that
the 720 Z-first orders split evenly between two phase-two boards.

Recheck both exact fifth-bag programs in compiled Bend and Game.
Every one of their 5,040 orders ends at one of the two phase-zero
starts. The two folded sixth-bag programs take those starts to
the phase-eight frontier. Their exact Atlas rechecks reject a missing
endpoint and a wrong terminal bag, as do the fifth-bag checks.

This route covers **44,993,520 four-bag prefixes from empty**.
For each prefix it handles every fifth-, sixth- and seventh-bag
order, accounting for 5,760,253,284,065,280,000 seven-bag sequences.
The fourth-bag condition requires Z first at the selected reached
start.

## Verify the new pruning ranks

The sharded rank checker streams 27,161,920 edges across
18,121 options and 17,043 starts. The 27.4-second check peaks
at 26.0 MiB RSS. It verifies 62, 13 and zero survivors in
successive rounds. Both phase-zero starts survive the first
round and all six predicted phase-two starts survive the
second round. The 13 second-round survivors have phases two
and four, and the third round removes them all.

All 62 first-round survivors belong to the existing 97-board
avoidance target. Safe closure and guaranteed entry from empty
remain open.

## Locate reached phase-eight exits for further closure work

Join the exact endpoint histograms of both sixth-bag folds to the
replayed fifth-bag weights. The combined phase-eight frontier has
1,438 physical boards, all outside the 18-board phase-eight slice
of the existing avoidance target. The smallest number of unchecked
phase-six destinations among the 1,244 fresh options is 385, from
`00070107030303070101`. Its next-bag policy has 395 destinations
and its start occurs after 566,918,352,000 six-bag prefixes on
the composed route. This identifies an exact onward obligation
for closure work.

At source revision `7c015786`, the SHA-256 digests are

- Composition and closure `artifacts/phase-zero-promotion/delivery.json` `115dd0b35febc47d8131273400f872902cea27bd0c650044797c38654682cb02`.
- Pruning gaps `artifacts/phase-zero-promotion/gaps.json` `7b5346635d5883f2752624a02dde685bbb35041af07d20712f6c636bd6fcb95a`.
- Weighted selection `artifacts/phase-zero-promotion/phase-eight-candidates.json` `9269752c12efc32bd65d78ddf274cc0eea2cfa35d901afc5e2c5ba5196111490`.

Focused compiled Bend acceptance, negative controls, independent replay
and closure checking passed. `make check` passed all four ordinary
entries covering 132 Bend files. The full Bend suite, optional kernel
verdict and root Rust gates were skipped for this documentation-only
change.

[PHASE-EIGHT-ESCAPE.md](PHASE-EIGHT-ESCAPE.md) folds two
seventh-bag policies and verifies all their eighth-bag continuations.
