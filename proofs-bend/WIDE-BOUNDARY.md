# Check the complete ninth bag with taller boundaries

The [phase-six repair](PHASE-SIX-ESCAPE.md) leaves 170 exact
phase-four starts without a checked ninth bag. Both repaired
eighth-bag policies still end at height eight. Search from their
missing starts using the canonical exhausted boundary at heights
nine, ten and twelve. Only the permitted endpoint height changes.
The playable board, hard drop, line clearing and bag refill use
the same compiled Bend Game.

## Verify the added continuations

Use sixteen million work units, a power-16 cache, an eight MiB
output cap and a fifty-second external limit per search. At most
four Game workers run. The pilot tests eight starts with the
largest incoming weights and four with the fewest occupied cells
among the remainder. All twelve pass both height nine and height
ten. Retain their height-nine policies.

Of the other 158 starts, 99 pass at height nine. Retry the 59
unresolved starts at height ten. Fifty-three pass, and the final
six pass at height twelve. Every admitted policy passes compiled
Bend and independent Game replay of every one of its 5,040 orders.
The retry verifier checks exact exhausted bags and actual column
heights. It preserves the earlier height-eight UNKNOWN receipts.

## Represent all playable rows in the rank checker

The [rank checker](BAG-CLOSURE-RANKS.md) keeps the ten-byte encoding
for height-eight boards. For a taller exhausted board, concatenate
ten fixed-width five-digit hex words in a-through-j order. The
result occupies 25 bytes in SQLite and retains all twenty column
bits. The checker rejects an extended encoding when every column
fits in one byte. Occupied-cell phase uses the bit count of the
entire payload, including each bit above height eight.

The larger row limit holds one option with the existing maximum
of 5,040 destinations. Closure verification still uses one bounded
input row at a time and an eight MiB SQLite page cache. The
mixed-width fixtures check a synthetic closed cycle, a maximum
destination row, a compact-key alias and an incorrect wide phase.

## Replay from taller starts

Select twelve actual ninth-bag destinations. Six height-nine
boards have high incident policy counts, four other boards use
the smallest occupied-cell counts, and two more are above
height ten. Reuse their exact Game state words as starts for a
height-eight return. Four starts pass compiled Bend and separate
all-order replay. Their four tall keys enter the catalog as
policy starts, and the other eight searches stay unresolved.

## Recheck both complete handoffs and prune the mixed catalog

The exact Atlas gate now accepts all 236 and 766 destinations of
the two repaired eighth-bag policies. Both checks reject a missing
destination and a wrong terminal bag. The verified route from
empty now handles every ninth-bag order after all
**5,916,831,597,540,864,000 eighth-bag prefixes** on those two branches.

The catalog adds 170 compact starts and four tall starts.
The new ninth-bag policies reach 88,602 distinct extended keys.
The independent rank checker streams 29,343,616 edges across
19,673 options at 18,588 starts in 30.4 seconds at 26.0 MiB peak
RSS. The two phase-six starts advance to the first pruning round.
The live counts are 66, thirteen and zero. All first-round
survivors remain in the existing 105-board avoidance target.
Safe closure and guaranteed entry from empty remain open.

The height-nine, height-ten and height-twelve cohorts took 63.0,
17.3 and 1.2 seconds in addition to the 5.7-second paired pilot.
The largest observed command used 77.1 MiB RSS. At source
revision `d31389c1`, the composed receipts are under
`artifacts/wide-boundary/`. The SHA-256 of `delivery.json` is
`b1eca1a78f8ecf0cbd4e8da4cec9a2c02a960789251eec6dbcefaae2e455673f`.

The mixed-width fixtures, retained catalog, focused compiled Bend
and Game replay passed. `make check` passed all four ordinary
entries covering 132 Bend files. The full Bend and Rust suites
and optional kernel verdict were skipped.
