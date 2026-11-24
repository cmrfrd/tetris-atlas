# Check pruning ranks for a whole-bag policy catalog

`research/check-bag-closure.py` verifies the greatest closed
subset of a supplied finite catalog of whole-bag policy
options. Each option is a complete online policy from one
exhausted board. An option supports closure when every
destination stays in the set. A board can choose any one
of its options. The quantifier order inside each option is
checked by the Bend replay lane before assembling the
endpoint catalog.

## Check the rank equations

Assign each board outside the catalog rank zero. For
catalog starts, rank one means removal in the first
simultaneous pruning round. Rank two means survival of the
first round and removal in the second, and so on. A
retained start has infinite rank. For each option, take the
minimum rank of its destinations. A finite rank `r` is
correct exactly when the largest option minimum is
`r - 1`. An infinite rank requires at least one option
with all destinations retained.

The checker verifies an upper bound for every option and
requires a matching witness at every start. These equations
determine the rounds by induction. If the claimed survivors
before round `k` are the starts with rank at least `k`,
an option survives the round precisely when its minimum is
at least `k`. The witnesses guarantee the claimed next set.
Every finite rank is eventually removed. The infinite ranks
form a closed policy family, and any closed subset of the
catalog survives each round, so it is contained in the
infinite ranks.

## Run the checker

Supply a JSONL catalog and a JSONL rank file. Each catalog row contains a `root`
and a nonempty list `ends` of distinct exhausted board keys,
plus `option` with the checked policy's SHA-256 digest.
A compact board key has ten column bytes encoded as 20 lowercase
hex characters in a-through-j order. Above height eight, concatenate
ten five-digit lowercase hex columns in the same order for a 50-character
key. Each column keeps all twenty playable bits. The checker rejects
extended encodings of boards that fit the compact format, so each board
has one key across all shards. Both formats imply an exhausted bag.
Duplicate options do not affect the equations. Each rank row contains `root` and
`rank`, with `null` for a retained board. The rank
certificate must cover the same roots as the catalog.
Edges may lead outside this universe.

```sh
python3 proofs-bend/research/check-bag-closure.py \
  artifacts/check-bag-closure/catalog.jsonl \
  artifacts/check-bag-closure/ranks.jsonl \
  "$catalog_sha256" \
  artifacts/check-bag-closure/accepted.json
```

Set `catalog_sha256` to the digest of the endpoint catalog
assembled from independently checked replay receipts. The
checker binds the supplied bytes, validates the bag phase of
each edge and reports the rank digest and retained counts.
It streams one bounded row at a time and indexes roots
and ranks in temporary SQLite with an 8 MiB page cache.
The row bound accommodates 5,040 extended endpoints, and the
endpoint-count limit is still 5,040 per option.
Use `--temp-dir` to place the scratch database on a
specific volume.

Use repeatable `--append PATH` flags for a catalog kept in shards.
Pass the base catalog as the first positional argument. The
digest must cover its bytes followed by the appended shards in
flag order. Every record before the final shard must end with a
newline. The checker opens one shard at a time, with the same
SQLite index and bounded row reader across the complete input.
For example, the command above can end with
`--append first-wave.jsonl --append second-wave.jsonl`.

The accepted claim concerns the supplied endpoint catalog.
The checker relies on its builder to bind option digests
and endpoints to compiled Bend certificates. It verifies
the fixed point on those receipts. Game transitions and
canonical Rust correspondence have their own checks.

## Verification on the current catalog

A separate host export reconstructed the latest
[11,421-option audit](I-FIRST-FIFTH.md) from its endpoint
receipts and wrote the proposed ranks. The new checker
streamed 16,329,238 endpoint edges across 10,430 starts.
It accepted 10,395 removals in round one, 34 in round two
and one in round three, with zero retained starts.
The 376,908,731-byte catalog took 16.35 seconds to check
with peak RSS of 25.4 MiB. The export was measured
separately at 46 seconds and 48.1 MiB peak RSS.

The synthetic fixture accepts a closed five-phase cycle
and a separate three-round removal chain. It rejects early
and late ranks, false retention, omission of a required
start, a wrong catalog digest and a wrong successor phase. It also
checks multiple shards, a missing newline at a shard
boundary and out-of-order shard digests.
Mixed-width fixtures exercise a cycle, a row with 5,040 extended
destinations, canonical encoding and phase validation at full width.

```sh
python3 proofs-bend/research/check-bag-closure-fixtures.py
```

The receipts and exporter are under
`artifacts/check-bag-closure/`. The first export reused a
file handle name and stopped before publishing ranks.
The corrected export reproduced the previous audit and
passed the new checker. The catalog digest is
`97bbd4c764aa54f2e7aa44acdd4c892fcc7867b404eff35bb926839425841fb7`.
The checked receipt digest is
`1d651fad43d72fcab76e9a33465998d9a8ae80cb6db09acf7ed8234edad77fea`.
The focused Python checks passed. Full Bend, optional and
Rust suites were skipped for this offline tooling change.
Guaranteed safe entry and infinite play remain open.

## Verify the catalog directly from eight shards

The catalog through the one-clear fifth-bag run has 15,373
options and 22,734,454 edges. The direct shard invocation
accepts the same rank digest, catalog digest and counts as
the earlier named-pipe invocation. It takes 27.7 seconds
at 25.7 MiB peak RSS with the phase-four inverse search
also active. The receipt is
`artifacts/one-clear-fifth/closure/accepted-shards.json`,
SHA-256 `1a76f8c547baa8a931aea1644242f522ec6b5ed722ae4b5c13f7f5a923ca7dcd`.

[WIDE-BOUNDARY.md](WIDE-BOUNDARY.md) checks a mixed-width catalog
with tall starts and destinations against independent Bend replay
receipts. The host wire schema extends the catalog, while the existing
[height-eight Bend codec](BOUNDARY-KEY.md) keeps its original domain.
