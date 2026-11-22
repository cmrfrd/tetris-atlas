# Native prefilter and a further checked return

A fixed native bitset makes the measured exact-SQL workload **20.33x faster**
while preserving its work, Game calls and emitted rows. A larger five-phase
batch then finds one more complete checked seven-piece return. The separate
checkpoint reaches **718 READY / 984,706 NEEDS**, with no new states and empty
selected closure. Infinite play remains open. This continues
[SQLITE-DAG.md](SQLITE-DAG.md).

## Fixed filter, complete keys, exact SQL

`research/MembershipBits.bend` implements the existing four-position hash and
little-endian word decoding in pure safe Bend. `MembershipBitsIO.bend` loads
exactly 2,097,152 bytes in 256 eight-KiB chunks into a fixed `Array<U32>` of
depth nineteen: 524,288 words. Short/malformed data rejects. No whole SQL database
or unbounded membership map is loaded.

`SqliteFilteredTarget.bend` retains the complete bag/column guards before hashing.
Bag zero and all ten full U32 columns <=255 are required. Missing any filter bit
returns false; **every possible hit still queries exact SQL**. Errors remain
errors. The original Game representation, geometric helpers and existing raw
SQL runner stay unchanged. The bitset is target metadata, not a packed game state.

`SqliteFilteredDagMain.bend` reuses the same exact-duration machine/IO loop with
the new target handle. `sqlite-filtered-dag.mjs` checks descriptor format, size,
hash count, database identity and actual data hash before opening an output
directory. Data/descriptor identities are checked again afterward. A bad filter
does not silently fall back to raw SQL. `--filter none` selects raw mode explicitly.
Counters distinguish total membership calls, domain rejections, filter rejections
and physical SQL lookups, without changing the machine's work accounting.

The data remains byte-identical to the earlier validated two-MiB filter:
`8c0b2117c8131487bbb2af3f869c1bb7c9e6e971c9534f0cb6e02090fc621edc`.
The exact 986,580-state SQL family also retains its hash. Targets/cache lifetimes,
native row/work/output caps, exact duration and proof-checker limits are unchanged.

## Complete finite checks and reproducible commands

`MembershipBitsCheck.bend` streams ten-byte records through the actual native
loader/hash. `research/check-membership-bits.py` regenerates records from the
read-only SQL family, compares native results to independent Python arithmetic
and binds all relevant source/data identities. The native check covers:

- **All 986,580 stored members**, with zero false negatives.
- 10,000 deterministic differential cases, matching the complete result
  fingerprint. All 29 observed filter false positives are rejected by SQL.
- Short-filter rejection and malformed-key-record detection.
- A separate 138-case native target audit: 32 members, the 29 false positives,
  64 definite filter misses and thirteen bag/full-word guard cases. Raw mode
  makes 125 SQL lookups; filtered mode makes 61. All answers match.
- Corrupted data and wrong-target descriptors reject before output. Six filtered
  one-/two-piece fixture graphs reproduce the earlier raw tables and pass fresh
  full actual/SQL/canonical compiled leaf-Atlas acceptance and both full controls.

Run the complete stored-member gate with a fresh output path:

```sh
make test-membership-bits MEMBERSHIP_OUT=../artifacts/fresh-member-check
```

Its defaults name the retained frozen dataset/filter. Override `MEMBERSHIP_DB`
and `MEMBERSHIP_FILTER` together for another family. This is finite executable
evidence for the identified files, not a universal hash/codec or backend theorem.
The pure core also passes ordinary source checking, without a new correctness law.

## Same-binary sequential ABBA

The instrumented binary runs raw, filtered, filtered, raw sequentially. Each run
uses two million native work units, cache power thirteen, one runtime thread,
GPU off and a forty-five-second cap. All make **595,960 Game calls**, emit the
same 1,079 rows, record 500 cache hits and remain UNKNOWN at work exhaustion.

| Run | Filter | Seconds | SQL lookups |
|---|---|---:|---:|
| A1 | Off | 9.882099 | 349,085 |
| B1 | On | 0.500801 | 1,302 |
| B2 | On | 0.480376 | 1,302 |
| A2 | Off | 10.066872 | 349,085 |

Median time changes 9.974486 to 0.490588 seconds: **20.3317x on this fixed
workload**. Each run has 405,989 membership calls and 56,904 domain rejections;
filtering skips 347,783 physical SQL lookups. The complete partial table has SHA
`04fea6dd7fd4d4faa2b839ca539899a926ceead405c13e32eedff3334372f661`.
The previously accepted 931-row initial-O subgame reconstructs byte-identically
from every run, preserving its complete checked certificate as well as the
unaccepted rest of the emitted prefix. This is not a whole-root success or a
universal/native-versus-JS speedup claim.

Timed raw command RSS is 60.08–60.63 MiB; filtered command RSS is 63.19–63.25 MiB.
These component observations do not establish an aggregate or hard-memory bound.

## Larger all-phase cohort and complete root acceptance

Freeze one highest-incoming NEEDS root per phase from the 717-program checkpoint.
Four workers each use a fresh machine, sixty-four million native work units,
cache power thirteen, eight-MiB trace/table caps and fifty wall seconds. No
ordinary proof-checker limit increases. The five queries make 67,976,057 actual
Game calls and 76,106 SQL lookups in 13.62 driver seconds. These discovery timings
are not a worker-scaling comparison.

The phase-zero/two/four/six queries exhaust work and remain UNKNOWN. Phase eight
finds a complete candidate for root **`01000000010303010100`** after 589,522 work
units / 326,520 Game calls, in 0.343 observed command seconds. A truthful host
projection removes seven unreachable rows from its 3,496 emitted rows. All
3,489 retained rows pass fresh complete actual replay, independent full-word SQL
inclusion, canonical compiled exact-leaf-Atlas acceptance and both full removed-
leaf/wrong-bag controls: **5,040 next-bag orders / 977 distinct leaves**.

Standard exact-duration Boundary acceptance, strict height-eight/half-pressure
enumeration and independently matching disk census pass. The standard receipt
uses the compiled exact graph checker, matching the report's duration. Canonical
leaf-Atlas acceptance also checks the complete ranked graph. Neither is a new
literal/kernel proof, producer-correctness theorem or safe-family witness.

The new checkpoint is `artifacts/native-prefilter/checkpoint/work.sqlite`, SHA
`69e2a963197bf66b3375dc077d94e4eae5439f6264a84c46c92150a2155ccf1b`.
It has 985,424 states, 718 selected programs and 641,226 edges: one new READY
root, 977 edges to existing states and zero state growth. It supports exits used
by eleven older programs. All prior geometry/programs/edges/attempts and the
complete initial entry remain unchanged; one accepted attempt is appended.
Phase eight becomes 544 READY / 10,677 NEEDS. Exact witnesses still eliminate
all 718 selected programs in one round. Other policies remain possible.

## Evidence and gates

All data, raw comparisons, UNKNOWNs, checked root receipts, source snapshots and
the checkpoint are under ignored `artifacts/native-prefilter/`. Full project
`make test`, native exact/bounded/frontier integration, SQL-DAG regression,
stored-member gate, filtered fixture checks and the final independent audit pass.
The footer binder-order compiler error and initial audit-script syntax error
are retained and corrected without changing rules, target data or proof limits.
The 350-file retained manifest (144,455,612 bytes) is
`artifacts/native-prefilter/manifest.json`, SHA-256
`a0286f4c650d8dc914c22c2549348b587e33e6a7077fd1b786b7b09611dfb189`.

Maximum timed command RSS across this stage is 623,476,736 bytes (594.59 MiB),
from the legacy SQL-DAG regression's native compilation. It is separate from
the search runtime measurements. Compilers and materialized canonical checks
remain part of the unproved whole-pipeline memory bound.

Game/public laws/proofs and pins are unchanged from `2f77b2c0`. Existing raw
native/JS backends remain available. Optional kernel, external skill-tool, GPU
and root Cargo/merge gates remain unrun. Formal Rust/host/file/decoder/backend/
completeness bridges, certified safe closure and guaranteed entry into that
closed set remain open.
