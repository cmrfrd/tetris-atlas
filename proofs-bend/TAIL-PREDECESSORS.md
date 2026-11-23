# Bounded recovery of complete frontier offers

All **179,734** complete groups identified in [MERGED-HEIGHT.md](MERGED-HEIGHT.md)
are now independently accepted. Exactly 100 were already in the old census;
**179,634 distinct complete states are added**, taking the represented frontier
from 1,105,557 to **1,285,191 states**, including its prior carried dependencies.
The separate general bank remains 122,838 facts in 967 sources. This is finite
conditional-return evidence, not new initial-piece coverage or safe closure.

## Recovery without raising caps

The original bounded rank-two/three producers had completed the relevant AND
joins in disk offers before their output row cap stopped materialization.
Recovery takes the exact SQL difference between complete offer groups and
emitted roots, then partitions that difference into at most 1,024 parents per
command. Every raw database, original report and child catalog is frozen by
hash. Each parent keeps its original current-piece moves and full child states.

| Rank | Recovered parent groups | Separately checked shards | Sources in expanded rank catalog |
|---:|---:|---:|---:|
| 2 | 128,921 | 127 | 148 |
| 3 | 50,813 | 53 | 122, including 35 old carry sources |

Each command copies only required lower-rank dependencies, folds exact full
states and relocates postorder references. The **65,536-row cap counts all
imported/generated/partial/unused data**. The largest actual shard contains
5,360 rows. Original discovery limits remain unchanged; materialization itself
uses zero Game calls. A fifty-wall-second process-group cap applies per copy
command. Source tables stay below eight MiB/65,536 rows, source catalogs below
4,096 entries/two MiB, source row handles below eight, and SQL caches at eight
MiB with no mmap and file-backed temporary storage.

The four-worker cohort performs copying and then one-worker full checking per
job, so at most four actual Game workers overlap. It finishes all 180 jobs in
51.24 observed wall seconds. The new physical tables have 504,742 rows including
repeated dependencies. Do not confuse that physical count with distinct states
or recovered parent counts.

## Complete independent checks

Every physical row passes the unchanged full `check-suffix-root-bank.py` wrapper:
actual Game replay, per-root compiled exact Bend ReturnDag acceptance, both full
leaf controls, independent complete terminal SQL inclusion and raw-byte index
reconstruction. There are 592 complete range receipts, covering every row.
Raw replay makes 1,701,765 Game calls; the recorded canonical-call upper bound
is 5,382,603. These are executable finite checks, not 179,734 newly literal Bend
laws, a backend theorem or a kernel verdict.

A separate audit reconstructs every raw complete-group/request/root binding and
checks all moves and child complete states against their original source rows.
It checks request coverage in both directions, source/table/receipt identities,
all range coverage, and an exact union with the immutable old census. Every
imported dependency is already known; the only additions are the 179,634 parent
states. All recovered states are disjoint from the same-target/current-bag
49,744-fact negative bank. Game, C and selected checkpoint hashes are unchanged.

A one-positive-row control returns UNKNOWN with one unused imported row and no
accepted parent. A forged raw-database hash rejects before creating table or
report output. Neither control is installed as a new positive source. Observed
component RSS and the measured source-FD bounds are retained in `resources.json`
and the full audit. Materializers observe at most three source-row FDs and
27,607,040–30,769,152 bytes RSS; range replay observes 46,465,024–103,907,328
bytes RSS. These do not establish a hard or aggregate memory bound.

## Reuse and next obligation

Use the independently audited catalogs under ignored
`artifacts/c-frontier-tail-recovery/`:

- `rank2-complete-offers-catalog.json` contains the old rank-two sources plus
  every accepted recovered rank-two shard.
- `rank3-complete-offers-catalog.json` contains the old rank-three/carry sources
  plus every accepted recovered rank-three shard.
- `audit.json` and `census.sqlite` identify the exact represented state union.

The rank-three recovery uses the original rank-two child catalog. It does **not**
already propagate the new rank-two states. No higher-rank search or actual-first-
drop census is rerun in this increment. Propagate these larger lower-rank sets
through fresh bounded joins, recover completed capped groups again if necessary,
and require full actual-origin and exact all-order checks for any new initial
response. Existing T24/T27 proofs are preserved; the other six first pieces and
all target continuation/closure obligations remain open.

[BALANCED-PREDECESSORS.md](BALANCED-PREDECESSORS.md) subsequently interleaves
piece/source scans and propagates an affected-mask cone, adding 30,301 checked
states for 1,315,492 represented states. Actual-first coverage remains T24/T27;
that increment does not complete the remaining source scans or closure.

Local materializer/controller/auditor sources, 180 requests and source-binding
records, all complete receipts, controls and logs are retained in that directory.
Independent audit SHA-256 is
`53966070f2735447d510166a53aeb6e6577f1624a276e99c4923f288db62aef4`.
Cohort report SHA-256 is
`d1fba7dfc3045137c8abb267212701def7825be5146a58943c29d3d18d5676bf`;
new census SHA-256 is
`3de323c0e86f53c4c4c290053f386b5c63353bc5d1b7a61ffefc12f0c09253c7`.
The final 4,190-file artifact manifest covers 330,286,806 bytes, SHA-256
`11c614a4d72dd19f068571c9b2afbaa2f84493f8130f74aa60ef11e35fc021c9`.
No public producer/verifier/proof source changes. The unchanged default suite
passed on `f090f59a` with 115 general/29 example laws, 34 core/78 specification
mutations and 26 negatives; it is not repeated for this evidence-only increment.
Native/kernel/external/GPU/root Cargo and merge gates are not run. RULES,
PERFORMANCE and the root guide need no edit because semantics, runtime and
shared workflow are unchanged. The finite-source checker still has its generic
ordinary Bend soundness theorem; host decoding and compiler correspondence,
all-seven entry, a nonempty closed set and infinite play remain open.
