# Faster exact membership and a high-dependency phase-six return

A previously pending phase-six board now has a checked online seven-piece
return into the unchanged external candidate. It supports an exit used by
**132 older programs**. A separate checkpoint reaches **714 READY / 984,710
NEEDS**, adding no states. The selected closed subset remains empty;
infinite play is still unproved. This continues [CURRENT-PIECE.md](CURRENT-PIECE.md).

The subsequent [ALL-PHASES.md](ALL-PHASES.md) batch reuses this immutable
checkpoint and measured membership backend, extending coverage to four pending
roots per phase. Its separate checkpoint reaches 717 accepted programs.

## Select dependencies beyond the phase-eight pilot

The four phase-six NEEDS roots with most incoming selected programs are frozen
from the 713-program checkpoint. Their incoming counts are 136, 132, 132 and
130. Existing phase-six programs supply the candidate subgames: eighty source
tables contain 287,134 physical rows, but the scan retains only 3,655 rank-five/
six headers. Tables are read one at a time; component selection caches at most
two source tables. Observed scan/selection peaks are 46.11 / 27.91 MiB, not
universal hard-memory bounds.

Actual first/two-step enumeration makes 231,520 Game calls and finds 41 matching
contexts. Selection chooses 25 exact-state, root-reachable source projections:
23 rank-five and two rank-six components. Every selected component passes fresh
complete actual all-row/all-order replay, independent full-word SQL membership,
canonical compiled Bend leaf-Atlas acceptance and both full rejection controls.
These cover 120 or 720 remaining orders respectively. No old target-specific
negative result transfers. Relevance contexts are hints, not policies that may
choose an earlier move after observing a later piece.

| Root key | Incoming programs | Imported rows | Distinct facts |
|---|---:|---:|---:|
| `00000000000000030303` | 136 | 332 | 331 |
| `00000303030303030303` | 132 | 3,293 | 1,655 |
| `00010100000001010101` | 132 | 908 | 897 |
| `01030301000000000000` | 130 | 284 | 283 |

Each bank stays below the existing 8,192 imported-row/fact caps. All copied
words and relocated references match their accepted component sources. Separate
actual Game replay checks every bank row and recorded relevance witness; an
invalid first-move control rejects. No full-root fact is imported.

## Fixed-size prefilter, exact SQL acceptance

A **2,097,152-byte** little-endian bitset indexes the frozen 986,580-state target
with four deterministic bit positions per key. Missing a bit rejects membership;
every possible hit still runs the unchanged exact SQL lookup. Before hashing
or constructing a ten-byte key, bag zero and all ten full integer columns in
0..255 are required. Intermediate Game/memo states retain all eleven U32 words.
The bitset is not an approximate acceptance predicate or a packed game state.

All 986,580 stored members survive the filter. Ten thousand differential cases
agree with raw SQL, including 24 actual false positives rejected by SQL. Seven
bag/width/overflow/type guards pass, and altered filter bytes are rejected by
the constructor's digest check. The final audit independently reconstructs
every bit in Python from the complete SQL family and matches the file exactly.
These are finite implementation checks, not a universal hash/host/backend proof.

The bitset SHA-256 is
`8c0b2117c8131487bbb2af3f869c1bb7c9e6e971c9534f0cb6e02090fc621edc`.
The exact SQL family and its descriptor remain byte-identical. SQLite retains
its eight-MiB page cache and zero mmap; the rejected membership cache stays off.

## Equal-certificate ABBA comparison

Fresh sequential ABBA runs use the earlier known root, with all imported hints
disabled. Every run makes exactly **3,294,240 Game calls** and reproduces the
same previously accepted certificate, SHA-256
`b100dc57f60b27473d5d031e56fadcbdfc16acf1985cc02408eb83f42ff4325a`.

| Run | Prefilter | Observed seconds | Physical SQL lookups |
|---|---|---:|---:|
| A1 | Off | 20.003 | 1,999,106 |
| B1 | On | 2.807 | 9,140 |
| B2 | On | 2.782 | 9,140 |
| A2 | Off | 22.103 | 1,999,106 |

Median time falls from 21.053 to 2.795 seconds: **7.53x faster on this fixed
search workload**, with no Game-kernel change. The filter avoids 1,989,966
physical SQL lookups. This is not a universal or native/Rust throughput claim.
The unchanged measured membership module is selected for the following searches.

## Preserve caps and recover checked work

Four concurrent queries keep their sixteen-million Game-call / sixty-wall
limits, 32,768 memo entries, 65,536 imported-plus-generated rows and eight-MiB
final JSON cap. All four finish their full call budget in 13.60–14.01 observed
seconds and remain **UNKNOWN**, with final counters available. No losing state
or full return is inferred from their caps. The initial checkpoint remains
unchanged, with an explicit reference to its immutable database.

One query emits three completed rank-six candidates after O, I and S. Their
original cap result remains UNKNOWN. Actual first responses and every transitive
row are captured from the exact prefix/suffix and freshly checked: full 720-order
actual replay, independent SQL inclusion, canonical compiled Bend acceptance and
both full rejection controls pass for all three. Adding them preserves the
original 908-row bank prefix byte-for-byte and gives **3,063 rows / 2,742 facts**.
All import/memo/positive/output bounds remain unchanged.

A separate feedback query allows 32 million untrusted search calls while
keeping sixty wall seconds and all proof-checker limits unchanged. It finds a
complete root after **13,122,360 calls**, within the original sixteen-million
cap, in 10.14 observed seconds. There are 15,344 physical SQL lookups and
6,530,745 prefilter rejections. Checked subgames are reused 103 times. This
does not establish a paired whole-query reuse speedup.

The root is `00010100000001010101`: exhausted bag, six occupied bottom-row
cells at zero-based columns **1, 2, 6, 7, 8, 9**. Its 4,514-row certificate passes
all **5,040 next-bag orders**, reaching **1,120 distinct exact leaves**. Fresh
complete actual replay/SQL inclusion, full canonical leaf-Atlas acceptance and
both full rejection controls pass. Standard Boundary acceptance, strict-target
enumeration and matching disk census pass too. Game still has twenty playable
rows; height eight constrains target membership, not intermediate play. These
are compiled-Bend/host computational certificates, not new literal/kernel proofs.

## Separate monotone checkpoint and remaining closure

`artifacts/external-phase-six/feedback/checkpoint/work.sqlite`, SHA-256
`a871c4a2dcf68e5ad50220d7f1b5425b7b6c89e70550c996e72b2ab5991cff8b`,
contains 985,424 states, 714 programs and 636,428 edges. Only the new root changes
NEEDS to READY, with 1,120 new parent/endpoint edges to existing states and one
checked attempt. All old metadata, programs, edges and attempts remain. The
source checkpoint, frozen SQL target and complete initial entry retain their
hashes. The earlier UNKNOWN query stays recorded separately from this later
certificate settling its finite continuation claim. No state is excluded.

Phase-six coverage becomes 81 READY / 883,046 NEEDS. Despite supporting an exit
used by 132 old programs, the new policy still does not close the family: exact
witnesses eliminate all 714 selected programs in one round. Additional
continuations or different responses remain possible. Certifying closure across
the current five-phase worklist, together with guaranteed safe entry, remains
open.

## Evidence and gates

Sources, selected/captured components, independent bitset reconstruction, raw
ABBA timings, original UNKNOWNs and new checkpoint are under ignored
`artifacts/external-phase-six/`. A helper initially named `select.py` shadowed
Python's standard module and stopped validation before any component checks.
Its exact source/error log are retained; renaming it leaves the selected bytes
and source digest unchanged. The subsequent full checks pass without weakening
claims or increasing proof-checker limits.

Seed-component checks take 7.89 seconds, four-query discovery 14.26, captured
checks 3.80, feedback discovery 10.43, full-root validation 59.60, standard
continuation checks 0.93, installation 12.21 and final audit 12.49. Maximum
completed command RSS is 239,845,376 bytes (228.73 MiB), for an initial capped
query. The fixed filter size and entry caps do not prove a hard process or
aggregate memory bound. The CPU/memory comparison remains workload-specific.

Public Game/proof/native sources and pins are unchanged from `d4cf18cd`.
Prior ordinary 114-law/native evidence applies without rerun. Ordinary limits
remain ten CPU / sixty wall seconds. Optional kernel, external skill-tool, GPU
and root Cargo/merge gates remain unrun. Formal Rust correspondence, host/file/
decoder/backend and search-completeness proofs remain open.

The 663-file retained manifest, 115,174,230 bytes, is
`artifacts/external-phase-six/manifest.json`, SHA-256
`e6e2faa1e6de82d3ccd9816fb71d645a71e1108ec51e4d53aab275d9ebacc371`.
