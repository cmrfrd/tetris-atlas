# Exclude the wider cataloged phase-four handoff

The [renewal bound](PHASE-ZERO-RENEWAL.md) leaves **183 of
2,776 cataloged phase-four boards** that could lead back to
the 321 phase-eight boards in three more bags. Test whether
any of the 44 verified phase-six boards can force a one-bag
handoff into those 183. All placements are permitted.

## Check the wider target

The 44 starts have at most 146 occupied cells. By
conservation, occupied cells plus four for each remaining
piece are at most 174 throughout the bag. At that bound,
the column and row-grid inverse enumerators agree on 19
exact remaining-piece layers. Six hit the work cap and 38
depend on missing layers. The conservative pass verifies
20 upper layers. The six-piece layer after I remains
unresolved. Two direct full-bag searches also leave all
44 starts unresolved, at 400,000 and 4,000,000 placement
attempts per start.

The conservative layer with O, S, Z and T remaining
contains **2,063 boards**. Any policy that guarantees the
handoff must enter this layer after the fixed initial draws
**I, J, L**. For each start, enumerate every legal move
under these three draws with the compiled Bend game.
None reaches the layer, even allowing placement choices
to depend on the entire three-piece prefix.

## Check the refutation certificates

For each of the 44 starts, the producer writes a finite
graph of failed continuations. A nonterminal row names the
challenging draw and gives an exact child for every
successful rotation and column. A terminal row records a
board outside the required upper layer. An independent
verifier checks every move code with compiled Game,
compares all successor words, checks that references
decrease, and verifies exact upper-layer nonmembership.
Every row belongs to its rooted graph.

The certificates contain **481,994 rows**, including
463,369 terminal rows, and replay **745,000 placement
attempts**. Three controls reject a missing legal move,
a terminal board inside the upper layer and a challenge
outside the prescribed prefix. All controls pass in each
of the four shards.

## Bound the cataloged renewal route

The earlier conservation and column-inclusion checks rule
out all other cataloged phase-four boards as intermediate
starts on a guaranteed return route to the 321 phase-eight boards. The fixed
I, J, L prefix now rules out the handoff into the remaining
183 from each of the 44 phase-six starts. Hence a closed
family cannot keep phase eight within the 321, phase six
within the 44, and phase four within the 2,776 cataloged
boards. The phase-two and phase-zero boards are unrestricted
in this argument.

The stored options independently show why promoting the
183 would require further work. Their 184 stored policies
reach 80,635 distinct phase-two boards. Only 372 have a
stored one-bag continuation. None of the 233,877 examined
terminal edges reaches a phase-zero upper start or a board
above the 130-cell bound. The catalog also has no stored
option from the 44 into the 183.

## Stream each certificate separately

The first producer and replay wrappers hold an entire
shard in memory. The revised producer emits one certificate
per root and the independent replay retains one record at
a time. A separate comparison finds all 44 certificates
byte-identical. The largest streamed record is 1.88 MiB.
Measured peak RSS per observed command falls from 232.6
to 129.4 MiB for production and from 268.0 to 136.3 MiB
for verification. Aggregate RSS was unmeasured. At most
four Game workers run at once.

The exact and upper inverse passes take 100.81 and 30.14
seconds, respectively. Streaming generation and replay
take 0.35 and 0.41 seconds in the observed run. Inputs,
sources, caps and receipts are under
`artifacts/phase-four-wide-renewal/` at revision `2fdaac50`.
The SHA-256 of `delivery.json` is
`3b424a5200da6decfbaf62f0cb13bd81fd8fb80f8f42c9d6001f5c11c1abdb97`.

`make check` passed all four ordinary entries covering
132 Bend files. The full Bend and Rust suites, external
skill tools and optional kernel verdict were skipped.
Unrestricted closure and guaranteed safe entry from
empty remain open.
