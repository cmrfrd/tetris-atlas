# Verify the mirrored seventh-bag handoff

The [checked phase-zero fold](REACHED-PHASE-ZERO-SEVENTH.md) has
431 exact phase-eight destinations. Reflect the fold and check all
its destinations. The original fifth-bag policy reaches the mirrored
fold start on nine orders, so this reflection extends the same
audited opening.

## Reuse reflected tables while checking actual play

Seventeen of the 431 reflected destinations already have checked
continuations in the catalog. Of the 414 remaining starts, 368
are mirrors of programs in the freshly checked seventh-bag cohort.
Transform each existing table in memory. Reflect its state columns,
piece identities and action codes, and check that a second reflection
recovers each original row.

For every transformed program, the compiled Bend boundary checker
accepts the table. A separate Game traversal checks all 5,040 orders
and compares the exact exhausted endpoints with the reflection of
the original replay receipt. The runner retains the source and
transformed table digests and the checked endpoint list. It discards
the transformed bytes after checking. The original table plus the
frozen reflection mapping reproduces those bytes.

The four-worker reflection batch took 26.9 seconds, including the
fold replay, with 161.2 MiB peak RSS per observed worker. The 368
transformed tables total 146.8 MiB. Their persisted receipts total
13.7 MiB, excluding the source tables already required by the
original route. These are measurements for this cohort.

A fresh four-worker search checks all 46 remaining starts. Every
new policy passes compiled Bend, strict pressure checking and
independent replay. Compiled Bend also accepts the reflected
sixth-bag fold against the exact Atlas of all 431 destinations.
It rejects removing a reached leaf and substituting full terminal
bags for the exhausted ones.

## Compose both routes and recheck closure

The original phase-two board occurs on 26,929,440 audited four-bag
prefixes on the selected branches. Nine fifth-bag orders reach
`01000000030101070300`. This adds **242,364,960** reached
five-bag prefixes with every sixth- and seventh-bag order checked.
Together with the first orientation, the disjoint branches cover
**7,021,443,211,776,000 seven-bag sequences**.

The expanded catalog has 14,118 options at 13,123 starts. The
mirrored phase-zero board alone joins the first-round survivors.
The pruning rounds retain 53, seven and zero, with the same seven
second-round boards. The independent rank checker streams
20,769,848 endpoint edges in 20.2 seconds at 24.9 MiB peak RSS.
The 53 survivors have the same 18 phase-four destinations within
the [earlier I-first obstruction](SYMMETRIC-CATALOG.md). That
obstruction excludes any closed subset even with arbitrary
legal placements.

At source revision `24cef26d`, the delivery receipt under
`artifacts/reflected-phase-zero-seventh/` has SHA-256
`28aac28a940b5fc1367bf4e223dbcfb9f12a2c46aa9366ae1f3b820eb56fa635`.
Focused composition, replay and closure checks passed. Full Bend,
optional kernel and Rust suites were skipped for the documentation
change. Guaranteed entry and infinite play remain open.
