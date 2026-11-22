# Boundary saturation and missing intermediate states

Adding every board in the frozen 986,580-member boundary candidate to the
1,651,505-state corpus still leaves **no nonempty closed subset of that exact
2,637,367-state union**. The independently checked first-response interface has
718 positive roots, exactly the old corpus's bag-zero interface. A survival
strategy needs further intermediate states; enlarging only this boundary pool
cannot repair closure.

This is finite compiled-Game/host evidence, composed with the earlier complete
exclusion in [POOLED-CLOSURE.md](POOLED-CLOSURE.md). It is not unrestricted
Tetris loss, a new literal Bend proof term, a kernel verdict, or an infinite-play
certificate. Its source checkpoint stays at **718 READY / 984,706 NEEDS**.
The subsequent separately installed 725-program checkpoint is documented in
[SUFFIX-BANK.md](SUFFIX-BANK.md).
A fresh interface check now also covers the expanded corpus from
[DISK-SUFFIX.md](DISK-SUFFIX.md): **1,659,944 U states plus B**, with 725
overlapping boundaries, gives **2,645,799 states and no nonempty closed subset**.
The earlier counts below remain their original historical experiment. The
new projection and independent complete replay are described at the end.

## Classification without expanding another million states

Let U be the previously checked 1,651,505-state universe, including actual init
with bag 127. Let B be the frozen exhausted-bag, height-eight SQL family of
986,580 boards. This bound restricts the candidate, not the twenty-row Game.
Each boundary's fresh draw permits all seven pieces. For every piece, search
all forty rotation/column codes until finding a legal complete successor in U.
If all seven have witnesses, the boundary passes the interface test. Otherwise
retain the first piece with no response in U and enumerate all forty moves for
that piece. A passing interface does not establish a complete return or safety.

`research/classify-boundary-interface.mjs` performs this untrusted scan.
`check-boundary-interface.mjs` independently constructs actual Game values,
replays each positive move, checks the full eleven-word child against its U ID,
and regenerates all forty moves of a rejected piece. Every successful fresh-bag
placement in those cases has exactly the expected six-piece, nonzero mask.
Invalid/top-out placements provide no response. No later draw selects the
current move.

The 241 chunks contain at most 4,096 roots and eight MiB of binary data each.
A 104-byte record stores eleven state words, the first failed piece (7 means
all pass), seven move codes and seven child IDs. Unused slots are 40/0. The
scanner supports up to 32 chunks per invocation; the actual cohort uses 16
chunks per worker and four workers, with fifty-wall-second component limits.
Each SQLite connection uses an eight-MiB cache, no mmap and disk temporary
storage. These settings and record caps are not a total process-memory bound.

`verify-boundary-interface.py` checks complete, nonoverlapping chunk coverage,
receipt identities, ranges, aggregate counts and independent replay. It uses
at most four workers and fifty wall seconds per component. Missing/repeated
chunks reject; interrupted verification remains PARTIAL_UNKNOWN. Existing
output directories and completed producer files cannot be overwritten.

From the repository root, one producer slice and a complete replay are:

```sh
bun --smol --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/classify-boundary-interface.mjs \
  artifacts/boundary-interface/inputs.json path/to/pinned-game.mjs \
  artifacts/fresh-interface/worker-0 0 16 4

python3 proofs-bend/research/verify-boundary-interface.py \
  artifacts/boundary-interface/inputs.json path/to/pinned-game.mjs \
  artifacts/boundary-interface/scan/summary.json artifacts/fresh-interface-check
```

The producer arguments end with first chunk, count and stride. Other lanes
start at 1/2/3, then 64/65/66/67 in the next wave. A single slice is incomplete.
The input descriptor binds the sorted ten-byte root file, root count/bytes,
U descriptor and target SQL identity. U retains exact 44-byte states and dense
IDs. The complete summary contains every receipt and its digest, root/positive
counts, failure histogram and COMPLETE_UNTRUSTED_INTERFACE status. Completed
metadata alone cannot replace the independent replay.

## Complete result and composed rank witness

The producer makes 39,443,150 actual Game calls. Complete independent replay
makes 39,440,203 calls: earlier positive pieces need only their selected move,
whereas a failed piece requires all forty codes. Both classify all 986,580 roots:

| First unsupported current piece | Roots |
|---|---:|
| O | 985,179 |
| I | 669 |
| S | 14 |
| Z, T, L, J | 0 |
| All seven supported | 718 |

The positive key set equals the 718 READY keys and all bag-zero states of U.
`check-boundary-union.py` checks that partition, every source SQL key against
the root export, all classification ranges/receipts, and identities of the old
complete action-coverage/closure/exclusion reports. It reuses the separately
checked old rank witness rather than re-enumerating U's 145,258,520 moves.

The composed witness assigns rank 1 to each new member of B outside U, with
its rejected piece as the adversarial choice. That piece has no successful
successor in U. Its successful successors have six pieces left, so cannot be
new bag-zero members of B either. For states already in U, use their old rank
plus one and the old adversarial piece. Old in-U children have smaller shifted
ranks; any child newly admitted from B has rank 1. Thus every legal retained
response decreases a well-founded finite rank. No nonempty closed subset of
U union B exists. This permits history-dependent move choices too; confinement
to this finite family, rather than one fixed selected policy, is what fails.

To check this composition against the retained complete replay:

```sh
python3 proofs-bend/research/check-boundary-union.py \
  artifacts/boundary-interface/inputs.json \
  artifacts/boundary-interface/scan/summary.json \
  artifacts/boundary-interface/delivery-checked/report.json \
  artifacts/pooled-closure-next/exclusion.json artifacts/fresh-union.json
```

## Constructive suffix probes

The fourteen roots first missing S are still NEEDS. One belongs to the checked
initial-entry frontier; together they are endpoints of 44 selected parent/child
edges (a parent can occur more than once across roots). They are search priorities,
not proved losing states or interchangeable with a safe boundary.

An exact disk bank indexes 23,613 distinct rank-five states from all 718 accepted
source tables. A two-placement online predecessor probe of those fourteen
roots makes 81,277 Game calls and finds no complete seven-choice root. Extending
the bank to ranks four through six yields 117,108 exact facts; a three-placement
probe makes 806,994 calls and also finds no complete root. Partial response hints
are not promoted, and neither result transfers a negative claim to unrestricted
Game.

A further bank contains 1,539,710 exact states at ranks one through six,
referencing 2,172,321 physical source rows. Four workers attempt each full
seven-piece return with sixteen-million Game-call and fifty-wall-second caps,
32,768 memo entries and 65,536 emitted rows. All fourteen raw-SQL attempts hit
the wall limit before a final report. They remain UNKNOWN; retained empty logs
supply no completed Game-call count. No root or checkpoint is changed.

The optional prefilter and revised move-order experiments are retained separately
under `artifacts/filtered-suffix-bridge/`. A four-MiB full-state prefilter passes
independent coverage of all 1,539,710 bank members and 10,000 finite differential
cases (21 false positives); possible hits still require exact SQL. A known-empty
root control passes full actual/SQL/canonical checks and both full rejection
controls in 4,535 rows / 76 Game calls. The initial move order times out even on
that control; output-path and launch-order errors are retained and corrected.
A revised bounded cohort finds seven untrusted full-root candidates and leaves
seven UNKNOWN after 154,175,644 Game calls. Subsequent complete validation,
including a separate repair of one rejected candidate, and monotone installation
are recorded in [SUFFIX-BANK.md](SUFFIX-BANK.md). None is presumed safe merely
because it returns to B.

## Checks and trust boundary

`make test-boundary-interface BOUNDARY_INTERFACE_OUT=../artifacts/fresh-controls`
is self-contained. It builds the pinned Game, classifies two small boundaries,
rechecks an actual nine-state old corpus, and checks its ten-state boundary union.
The odd-cell negative fixture is not claimed reachable. False-negative,
wrong-successor, wrong-mask, short-file, missing-chunk, duplicate-chunk and
changed-target controls reject even with updated data digests. Completed
producer output is preserved. These are finite runtime controls, not new laws.

The delivered oracle replays every production shard. Game SHA-256 remains
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`;
compiled Game is `b1c0fbcfeea9985b67091efa47296fe76f98022d72742b74521595ac3a702d07`.
B has SQL SHA `c8357b306b3fe6c313d6747b311333370e8131b7aa854269c6f2fcf9f76de2d2`;
U has SQL SHA `0fe728d395ae6442335c0e5c9cfa58b2911045c7603395342d5ffa644cc047a5`.
No Game, public law/proof, producer-native source or pin changes are made.
Ordinary limits remain ten CPU / sixty wall seconds. Formal Rust, host/file/
decoder/compiler/backend bridges, a hard memory bound, kernel/external/GPU/root
workspace/merge gates and the actual safe-family-plus-entry obligation remain
open or unrun. The infinite-play goal is active.

The finite gate and full 241-shard delivered replay pass. Coverage report SHA is
`e7a428001a2af65b4982ca2ddc1570ecd19ea729e34c9e7bba50aa810c07a943`;
composed exclusion report SHA is
`194a8a706153536b9a04b2a8d28bb03ae195d6310addc16549d204c723a404fb`.
The finite audit passes. The boundary-stage manifest retains 1,131 files /
114,406,379 bytes, SHA
`4e8aacab1dd02e802a7507d64a96119a9caf55b7c818a6210f95b117e1bf8207`.
Measured scanner/replay command RSS is 52.73–105.72 MiB; the timed composed
check uses 47.86 MiB. These are component measurements, not aggregate or hard
bounds. A tiny finite control gate briefly overlaps a four-worker search cohort;
the search-cohort limit is not a measured aggregate process bound.
Public laws/proofs are unchanged, so prior ordinary 114-law/default evidence
applies without rerun. Native producer regressions are unchanged and not repeated.

## Fresh expanded-corpus union through an exact six-piece projection

The full eleven-word successor of a fresh-bag placement has six remaining
pieces. The new interface lookup therefore uses every such state of expanded
U3, rather than querying its irrelevant bag phases. This changes lookup IO,
not Game or the admitted transition relation. The projection contains 115,961
states with dense local IDs and an `origin` ID in the full corpus.

`check-boundary-union.py` accepts the descriptor kind
`all-exact-six-piece-states-v1`. It independently streams the full source corpus,
checks that every six-piece state appears unchanged, then checks the reverse
mapping, unique origins, dense IDs and all descriptor/database hashes. Old
exclusion dependencies, bag-zero partition and rank witnesses still refer to
full U3. An incomplete projection cannot justify a negative interface result.
The maintained `test-boundary-interface` gate now exercises a complete projected
case and independently rehashed omitted-state, wrong-origin and extra-mask
controls, in addition to the previous direct-mode controls.

Four scanner workers classify all 986,580 B roots in 241 chunks, using
39,443,281 actual Game calls. Three independent replay workers make 39,439,958
calls. Exactly 725 roots support every current piece, equal to U3's complete
bag-zero interface; first unsupported-piece counts are O 985,179, I 669 and S 7.
The complete SQL export/partition and composed rank checks pass. Adding 985,855
new bag-zero boundaries to U3 still cannot provide a nonempty closed policy.
This result concerns only U3 union B; newly accepted intermediate components
require fresh coverage before any exclusion transfers to them.

From the worktree root, the retained union check is reproducible with a fresh
output path:

```sh
python3 proofs-bend/research/check-boundary-union.py \
  artifacts/boundary-suffix/inputs.json \
  artifacts/boundary-suffix/scan/summary.json \
  artifacts/boundary-suffix/checked/report.json \
  artifacts/pooled-closure-suffix/exclusion.json artifacts/fresh-expanded-union.json
```

The input descriptor SHA is
`9f404757efb1e4e1f4922ee5608c875b3cd47d3b544917f4a246eba57a31b339`;
complete independent coverage is
`5bc74456b39ad8fd404d9f8a6ac1edfc23b7938a8888608db601e8243d4a6a01`;
composed exclusion is
`24dc120c242fe05a0ce7029029eea7bb4e978f273afcd83a34a6ca041208be5f`.
The union checker SHA is
`1e852084615b32fccdbbfdfda6693284686f8ce8e3365819ef40417b8553ff5c`.
The final maintained gate passes all ten mutations; its receipt is
`artifacts/boundary-suffix/delivery-controls/report.json`, SHA
`ada99781dd25238b53a010cb9a7c664dac49804fb77efed8072f1f9e4a72203d`.
The original direct/projected scratch controls are preserved separately.

Game, public laws/proofs, native adapters and pins are unchanged. Prior ordinary
114-law/default and native checks apply without rerun; no new literal/kernel
claim follows. Existing fifty-wall-second runtime limits, four-Game-worker cap,
ten-CPU/sixty-wall ordinary limits and eight-MiB SQL caches are unchanged.
Kernel, external/GPU/root workspace/merge gates are unrun. The checkpoint stays
725 READY; safe closure, guaranteed entry, backend bridges and hard memory
remain open.


## Latest post-entry corpus

[ENTRY-CLOSURE.md](ENTRY-CLOSURE.md) adds all fifteen freshly accepted tables,
including the alternate T response and earlier prefix suffixes. Its full corpus
has 1,662,252 states. A fresh complete six-piece projection contains 115,967
states. The new 241-shard scan/replay checks all 986,580 B roots: exactly 726
pass, matching its complete bag-zero interface. First unsupported O/I/S counts
are 985,179 / 669 / 6. Full SQL partition/projection/rank composition checks
exclude every nonempty closed subset of the exact 2,648,106-state union. The
726-program checkpoint is unchanged. Earlier U3 reports above keep their original
identities and scope; no old exclusion is inherited by a new family unchecked.
The new six S priorities remain corpus-relative hints, not losing-game facts.
