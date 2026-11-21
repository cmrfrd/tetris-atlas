# Exact height-eight boundary keys

Six ordinary Bend laws establish a reversible auxiliary encoding for complete
states with exhausted bag and actual maximum height at most eight. The logical
key is ten `Word(8n)` fields, in the game's a-through-j column order. A host wire
adapter stores that payload as ten bytes. This is not a measurement of a Bend
object's heap size. `Tetris/Game.bend` and its direct interface remain unchanged.

## Domain and interface

`Rules/BoundaryKey.bend` provides `pack(state) -> Maybe<BoardKey>` and
`decode(key) -> Game.State`. Packing uses the existing `Return.boundary(8,state)`
predicate, rejects exactly states outside that domain, and preserves the complete
state on acceptance. Decoding restores zero high column bits and bag zero.
The internal total `encode` is a truncating projection; use `pack` at an input
boundary rather than treating unrestricted encode/decode as lossless.

All 2^80 raw key patterns are included. The domain does not require normalized
rows, admission, reachability, the half-deficit target or policy safety. Ten
columns of 255 are representable but contain full rows. Actual `Game.init()` has
bag 127 and is rejected; an empty exhausted board has bag zero and is accepted.
A column containing bit eight (256) is rejected rather than truncated.

| Public law | Exact guarantee |
|---|---|
| `boundary_key_byte_exact` | Widening a narrowed raw U32 equals its bitwise mask with 255 |
| `boundary_key_column_order` | Each encoded a-through-j field holds the corresponding column's low byte |
| `boundary_key_reencode` | Encode after decode is identity on every raw key |
| `boundary_key_range` | Every decoded key has bag zero and actual maximum height at most eight |
| `boundary_key_round_trip` | Decode after encode preserves the whole state under those two premises |
| `boundary_key_pack_exact` | Every raw input is rejected exactly outside the domain, or accepted with exact decode equality |

`Proofs/BoundaryKey.bend` proves structural take/pad/mask and height lemmas, then
bridges to actual Game height using `Height.exact` and to all ten columns using
the existing Capacity bounds. No second game model or byte-array axiom is used.
The range and round-trip laws together establish a bijection between raw keys
and the stated boundary domain, without identifying distinct complete states.

## Review and validation

The frozen statements and import closure received a fresh blind reading before
proof construction. The reviewer saw no proof terms or intended interpretation;
its domain, quantifiers, inhabited premises and scope matched the claims above.
The reading and frozen source identities are retained under
`artifacts/boundary-key/review/`.

Pre-proof compiled finite falsification checks 65,696 scalar cases, 9,545 raw
states (4,178 inside and 5,367 outside the domain), and 4,096 raw keys. Every
column bit, high bag bits, init rejection and the full-row caveat are exercised.
Three well-typed implementation mutants (shift the byte, swap columns, restore
bag 127) have counterexamples. These finite checks do not prove the laws.

`make test` passes with 114 public laws / 25 examples, 34 core and 72 spec
mutations, and 26 negative controls. Ten new mutations pin the codec contracts;
the three implementation mutants fail in shared proof helpers, as recorded in
the diagnostics. Two negative controls reject dropping the bag or height premise.
`make test-native-return` also passes. Ordinary proof checks retain the fixed
10-CPU/60-wall-second limits. This is ordinary Bend checking, not a BendTT verdict.

Development diagnostics are retained: the initial `Key` constructor collided
with Base and became `BoardKey` before statement review; helper drafts corrected
match binder order, a Boolean reduction, destructuring a computed tuple, and a
missing type annotation. A root edit used the wrong working directory and the
following check reported the six unfilled laws; the corrected root check and
final default suite pass. None of those failures was a Tetris counterexample.

## Compiled wire evidence

Four independent Bun workers check every one of the 879,134 states and 1,638
program roots in the unchanged complete two-bag frontier. They invoke compiled
Bend pack/decode, emit ten bytes in a-through-j order, reconstruct a key from
those bytes and compare every decoded board word and bag to the original frame.
All 880,772 records pass in 5.18 observed seconds, with a sixty-wall-second cap
per worker. Init rejection is checked separately. Source/output shard hashes and
receipts are retained in `artifacts/boundary-key/wire/`.

The source database is the 44-byte-key artifact documented in
[STRICT-TWO-BAG-ENTRY.md](STRICT-TWO-BAG-ENTRY.md), SHA-256
`9f3c204f5f62f8109cec673e99e4f64bec1d2f64ad07623b2c20c7052f1f46e8`.
Compiled codec SHA-256 is
`2f51aa855c777add1261c63df142c0873e40daf4fbeb9b43a1e18b54727071dd`.
An unselected exporter prototype hashed the whole source via `read_bytes()`;
it and its outputs are preserved as `export-01.py` / `wire-01/`. The selected
exporter hashes in one-MiB chunks and streams the SQL rows into four raw shards.
The wire checks are computational evidence for these exact records and this ABI,
not a universal host decoder or backend correctness theorem.

## Compact copy of the complete frontier

After the formal codec commit `191f148a`, a separate SQLite copy replaces each
44-byte key with ten column bytes. Tables retain the original rowid/index
structure and all other fields. Construction checks the source and output of
the compiled wire runs against every actual SQL state/program row, in the same
four-way streaming order. Edge endpoints are narrowed only after checking bag
zero and every high column byte. No state, program or edge is filtered.

The copy retains all 879,134 states, 1,638 programs, 1,653,601 edges, program
paths/digests, first-bag weights, placement durations and state statistics.
The first-bag weights still sum to 5,040. Init's bag127 remains explicit in the
original entry evidence; it is never replaced by an exhausted compact node.

An independent inverse decoder expands each byte to a little-endian U32 and
restores bag zero. SQL `EXCEPT` comparisons in both directions find no difference
in any table, including every scalar field. Integrity, widths, positive weights,
seven-placement durations and both edge endpoint joins also pass. Four SQL
overlay controls reject a missing edge, missing state, wrong program weight and
swapped unequal columns. They reach exact semantic comparison rather than
failing an outer checksum; no large corrupt database copies are needed.

| Observation | Original | Compact copy |
|---|---:|---:|
| Key payload bytes | 44 | 10 |
| SQLite file bytes | 463,589,376 | 152,580,096 |
| SQLite file MiB | 442.11 | 145.51 |

This copy is **67.09% smaller**. Construction takes 21.79 observed seconds with
45.70 MiB process peak RSS; the independent audit takes 29.19 seconds with
66.56 MiB process peak RSS. Both commands have a separate 180-wall-second cap,
eight-MiB SQLite caches per connection, streaming one-MiB hashes and file-backed
SQL temporary storage. RSS is the macOS process observation, not a hard bound
on the entire pipeline or the filesystem cache. The ordinary proof limits are
unchanged. No baseline conversion timing or game transition speedup is claimed.

The copy is `artifacts/boundary-key/compact-frontier.sqlite`, SHA-256
`d979ca25e814b3faf76073fef3225d0a1f5b5d95275df20e90d307c2e7fd6691`.
`compact.py`, `audit-compact.py`, both logs and build/audit receipts are retained
beside it; `compact-delivery.json` binds their exact identities. The source
database hash is unchanged after both commands. Existing 44-byte production
censuses/checkpoints and their provenance remain authoritative and untouched.
This is an audited alternative storage representation, not another survival
witness or a production format migration.

No production certificate, 44-byte census/checkpoint or native producer format is
changed. Formal Rust correspondence, optional BendTT/external lawcheck/statechart
gates and root Cargo/benchmark merge gates remain unrun. No game throughput
improvement, hard whole-pipeline memory bound, new continuation, closed safe set
or infinite-play consequence is claimed. Closure of the two-bag frontier and
subsequent cell phases remains the active research obligation.

[COMPACT-CLOSURE.md](COMPACT-CLOSURE.md) applies this auxiliary encoding to a
separate open continuation worklist. It preserves the complete source frontier,
rechecks compiled codec bytes against all newly replayed endpoint records, and
retains every unresolved state. The production certificate/census formats remain
unchanged; this use establishes neither closure nor a hard pipeline memory bound.
