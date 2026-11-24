# Extend the reached phase-two routes through bag six

The [five checked fourth-bag replies](REACHED-PHASE-TWO-EXPANSION.md)
lead to a pair of phase-two boards on selected first draws. Both
now have a checked sixth bag after every possible fifth-bag order.

## Check every fifth-bag endpoint

Each phase-two policy has 303 distinct phase-zero destinations.
Freeze the exact union and remove destinations that already have
a checked next-bag policy in the prior catalog. The remaining
585 boards form 294 search jobs after pairing horizontal reflections
when both orientations need a continuation.

The four-worker search accepts all 294 jobs at height eight with
a work cap of 16 million per job and an 8 MiB table cap. Of those
jobs, 291 also produce a reflected policy. Each reflection is
separately replayed in compiled Game. All 585 new policies pass
compiled Bend checking, strict pressure checking and independent
replay of all 5,040 orders per start. The cohort took 137.6 seconds
and peaked at 81.1 MiB per observed command.

Check both fifth-bag policies in compiled Bend against their exact leaf Atlases
as supplied by the checked continuation catalog. Both accept all
303 destinations, and both reject a removed reached leaf and a wrong
terminal bag. A second Game replay checks that all 5,040 orders of
each fifth-bag policy land at one of the accepted sixth-bag starts.

Bind the exact third-bag frontier weights again. The selected
fourth-bag replies lead to the first phase-two start on 26,929,440
four-bag sequences and its mirror on 3,783,600 sequences. Every fifth-
and sixth-bag order is covered after those 30,713,040 prefixes.
This gives **780,160,356,864,000 checked six-bag sequences** on the
designated S-, Z- and T-first branches of the audited opening.

## Verify the expanded closure ranks

Add the 585 continuations, the two previously absent reflected
fifth-bag options and the five checked fourth-bag grafts. The
expanded menu has 13,331 options at 12,338 starts.

The first pruning round retains 51 starts, up from 49. The two
new starts are exactly the phase-two pair. The same seven boards
survive round two, and round three removes all seven. Each new
phase-zero program still has a destination without a checked
seventh-bag continuation in the expanded menu. The smallest gap
among the 585 new programs is 773 distinct uncovered destinations
out of 804.

The independent rank checker streams 19,459,024 edges through
the original catalog plus an append file over a named pipe,
without materializing a second full catalog. It takes 19.9
seconds at 25.3 MiB peak RSS. The named pipe is used by the
host runner. Bend executes the game transitions and exact
leaf checks.

At revision `03cf2200`, the delivery receipt under
`artifacts/reached-phase-two-sixth/` has SHA-256
`388c0c378954a59a6f19081ffc9692f75f38d4859649506fae600e997c9c1160`.
`make check` passed for all four Bend proof entries. Focused
replay, composition and rank checks passed. The full Bend test
suite, optional kernel verdict and Rust suites were skipped.
Safe closure and guaranteed entry from empty remain open.

[REACHED-PHASE-ZERO-SEVENTH.md](REACHED-PHASE-ZERO-SEVENTH.md)
folds one of these sixth-bag programs and checks its entire next handoff.
