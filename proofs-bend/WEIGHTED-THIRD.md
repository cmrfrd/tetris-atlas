# Weighted third-bag coverage

The verified policy still covers all **25,401,600 ordered bag pairs**.
It now has checked third-bag continuations at **424 second-bag
boards**, covering **2,323,376 ordered pairs** and all
**11,709,815,040** corresponding ordered triples. Certified safe
closure and guaranteed entry into it remain open.

## Prioritize exact boards by incoming order count

The baseline is [BRIDGED-RENEWAL.md](BRIDGED-RENEWAL.md)'s two-bag
frontier with exact ordered-pair multiplicities. Group pending
boards by horizontal reflection. Score each group by the sum of
its pending boards' incoming order counts. Select the top 128
groups and run the pressure-target producer on each higher-weight
representative. A self-reflection or a reflected board already
covered or absent from the frontier contributes no extra job.

All 128 representatives and 124 distinct reflected counterparts
pass fresh compiled Bend acceptance and independent strict
pressure replay, including all 5,040 next-bag orders for each
board. The reflected programs are checked on their actual
states and moves. They reach exhausted phase-four states.
The direct and reflected verifications finish in 58.05 observed
seconds with four workers.

The new continuations cover 1,514,208 additional ordered pairs
under the existing two-bag policy. All 252 exact starts are
new to the renewal candidate. The enlarged target has 2,282
boards, 479 in phase six. Each newly added board has a checked
finite continuation into the broader pressure family.

## Direct existing final placements to checked continuations

Reuse the original [terminal offer scan](TERMINAL-FRONTIER-FOLD.md).
Consider only offers to exact boards that have a checked third-bag
program. Redirect a final move only when its full state and selected
move match that scan, and the previous destination lacks a checked
continuation. This changes 1,331 reachable final move words across
588 second-bag programs.

A byte comparison checks that these are the only changes. Replaying
both final moves in compiled Game verifies each old and new board
and checks the coverage gain for the changed orders. Each altered
whole-bag program passes fresh compiled Bend, independent pressure
checking and all 5,040 next-bag orders. The separate DAG path
tally agrees with the weighted gains from the edited rows.

Reconstruction of the full frontier sums each second-bag program's
exit counts against its incoming first-bag multiplicity. The
unmodified programs and edges compare equal. The distinct
second-bag frontier remains 487,861, with no new destination
introduced. The final-move changes add 57,140 covered ordered
pairs beyond those gained by admitting the new programs. Every
previously covered pair retains a checked third-bag continuation.

## Bounds and evidence

Discovery and acceptance use at most four Game processes at once.
The native search caps work at sixteen million transitions per
command, with a power-16 cache and an eight MiB output limit.
The controllers use fifty-second external command caps. SQLite
uses eight MiB page caches, mmap disabled and file-backed temporary
storage. The edited-program verification takes 108.81 observed
seconds. The largest measured command RSS was 86,065,152 bytes.

The final audit independently reconstructs the weighted selection,
binds every new program and endpoint receipt, checks the exact
target union and compares unchanged frontier edges. The new
frontier SHA-256 is
`d2f5a013eb20d80b1ee7257375455fb55ae08cc45eca775453b14bc05dd8ed8f`.
The plans and receipts live under `artifacts/weighted-third/`.
The maintained Game, proof sources and build gates match the prior
fully checked revision. Fresh finite checks passed. The full Bend
suite, optional BendTT and native/SQLite gates, and root Rust
gates were skipped for this research change.


[WEIGHTED-FOURTH.md](WEIGHTED-FOURTH.md) composes these checked
third-bag programs and extends finite fourth-bag coverage.


[COMPLETE-THIRD.md](COMPLETE-THIRD.md) uses this exact frontier to
check every second- and third-bag order at one reached boundary.
