# Balanced predecessor scheduling and bounded propagation

The bounded producer now interleaves available-piece obligations and old/new
child sources. Its checked pilot and dependency-directed propagation add
**30,301 distinct conditional return states**, taking the represented frontier
to **1,315,492 states**. The separate general bank remains 122,838 facts in 967
sources. Actual first-drop coverage is unchanged: only T24 and T27 match accepted
first-bag return programs. Safe closure and infinite play remain open.

## Why the earlier scan missed a whole response piece

The original rank-three mask 112 (T/L/J) scan reaches its 262,144-offer cap with
127,238 L offers, 134,906 J offers and **zero T offers**. Its zero complete AND
joins therefore gives no game impossibility result. The source-order control
reproduces every original table byte, work counter and raw SQL offer tuple in
both directions before changing scheduling.

The new scan alternates between available-piece child streams. Inside each
stream, it takes up to 256 child roots from old sources, then from newly
recovered sources, continuing while either remains. All source handles share
the existing eight-FD cache. The policy format and actual Game transition are
unchanged: an emitted parent still needs one successful response for every
available current piece before any later draw is known.

| Mask-112 run | Child roots entered | T / L / J roots entered | Complete parents | Stop |
|---|---:|---|---:|---|
| Original source-order control | 71,738 | 0 / 33,166 / 38,572 | 0 | Offer cap |
| Balanced, original child bank | 65,305 | 21,769 / 21,768 / 21,768 | 10,838 | Offer cap |
| Balanced, recovered child bank | 87,947 | 29,316 / 29,316 / 29,315 | 13,115 | Offer cap |

Both balanced outputs pass fresh complete all-row acceptance. Their root union
has 18,383 states; 296 are already known, so **18,087 are added**. All dependencies
are already represented. The expanded input has 247,566 eligible child-root rows
across these three masks; the cap still leaves substantial input unexplored,
and even the last entered root may be partial. No inverse completeness follows.
These observations show improved completed-program coverage under the same caps;
they are not a paired throughput or universal runtime improvement.

## Propagating only affected masks

Only supersets of mask 112 can gain an immediate predecessor from these new
rank-three roots. The next stages preserve all older compatible sources and
propagate into four rank-four, six rank-five and four rank-six masks. Each stage
passes a fresh complete source/union audit before reuse at the next rank.

| Stage | Checked new source tables | Parent rows in those sources | Newly distinct states | Cumulative frontier |
|---|---:|---:|---:|---:|
| Two rank-three pilots | 2 | 23,953, with overlap | 18,087 | 1,303,278 |
| Rank four | 4 | 11,471 | 11,089 | 1,314,367 |
| Rank five | 6 | 1,148 | 1,118 | 1,315,485 |
| Rank six | 2, plus two empty outputs | 7 | 7 | 1,315,492 |

All fourteen rank-four/five/six discovery commands finish without a producer
cap. An independent metadata audit counts every eligible child-source root by
piece/lane and checks exact equality with their processed counts. It also checks
that every complete group in retained raw offers is emitted. No extra tail
materialization is needed in this cohort; the generic tail-copy hook is retained
but is not exercised by these stages.

The two rank-six positive sources have masks 119 and 123; masks 125 and 126 remain
UNKNOWN with empty output. A fresh actual-init census tests all forty first move
codes for all seven pieces: **280 Game calls**, full eleven-word comparisons,
and the existing I3-negative regression guard. The new four-cell S/Z-mask boards
match no actual first S/Z drop. No new initial response is delivered. A separate
64-call check follows the old B policy through all 24 O/I/S/Z four-draw orders;
seven prefixes match the new rank-three roots. These are reachable search hints,
pending separate projected origin-bound suffix acceptance, not complete first-
piece or all-first-bag entry proofs.

## Acceptance, controls and resources

All **14 new positive tables / 265,723 physical rows** pass the unchanged complete
suffix-root-bank wrapper, including actual replay, per-root compiled exact Bend
acceptance, both full leaf controls, independent complete SQL terminal inclusion
and raw-byte index reconstruction. Four successive independent audits reconstruct
the exact state unions and prove zero overlap with the same-target/current-bag
49,744 negative facts. Every newly added state is a parent; imported dependencies
were already known. These are finite executable acceptance results, not new
literal Bend laws, kernel verdicts or a compiler/backend theorem.

A one-call control remains UNKNOWN with zero rows/parents. A one-positive-row
control retains one unused imported row and no parent, reporting both its offer
and positive-row caps. A forged selected-source report hash rejects before
creating output. The two pilot full-check wrappers use two Game workers each;
their simultaneous total is four. Propagation uses four jobs, each with at most
one actual Game worker. No overlapping cohorts exceed four.

The unchanged per-command limits are sixteen million actual Game calls, fifty
wall seconds with an internal forty-second stop, 65,536 total positive rows
including imported/partial/unused data, 262,144 offers and 64 million geometric
proposals. Height-eight parent and temporary-merge restrictions, first-bag cell
bounds, eight source FDs, eight-MiB SQL cache, no mmap and file temp storage remain.
Source tables stay below eight MiB/65,536 rows and catalogs below 4,096 entries/
two MiB. The sixteen balanced discovery commands use 4,720,544 Game calls.
Observed producer RSS spans 78,692,352–109,150,208 bytes; these controls and
observations do not establish a hard aggregate memory bound.

## Next experiment and retained identities

Partition remaining mask-112 work by exact parent keys and bounded child-source
ranges, then AND-join offers across ranges within each parent partition. Keep
all per-command caps, including the join's own retained-offer bound. A hash may
route a disk partition but must never replace exact complete-state membership.
Recheck every completed program before propagating again.
[BUCKETED-PREDECESSORS.md](BUCKETED-PREDECESSORS.md) subsequently implements and
independently checks this finite experiment, adding 93,576 states for a
1,409,068-state frontier while actual-first coverage remains unchanged.
Broader targets, intermediate heights and safe-set closure remain separate
directions; no search restriction
is added to the twenty-row canonical game.

All offline sources, controls, reports, raw tables, independent audits, selected
prefix guidance and the actual-first-drop census are retained under ignored
`artifacts/c-balanced-propagation/`. Source identities:

| Artifact | SHA-256 |
|---|---|
| Balanced producer | `45b0aa221b4ac4ab8870454e0728ce79bb935f45a2aa2f578ccc0ecb8598bafe` |
| Complete cohort audit | `6e035ecf2497421bf3916884c4fe112c01a7cab42576c6eee90633387e4a327c` |
| Final frontier census | `2d510edd05151007ed2cf3be5d03e176a5a8e7c3bdc6f52382cd8a54dadb4653` |

The final 1,247-file manifest covers 505,500,595 bytes, SHA-256
`e1b2c91c5a7c59888f5662b30268d1e178f2bfcf056393daa9766c20a910a49e`.

Game, public proofs, verifiers, native/vendor/adapter files, C and the selected
checkpoint remain unchanged. No producer is promoted to the public API. The
unchanged default suite passed on `f090f59a`: 115 general/29 example laws, 34
core/78 specification mutations and 26 negatives; it is not repeated for this
evidence-only increment. Native/kernel/external/GPU/root Cargo/merge gates are
unrun. RULES, PERFORMANCE and the root guide need no edit because there is no
new ordinary law, Game optimization or shared workflow change. All-seven initial
entry, a certified nonempty closed safe set and infinite play remain unproved.
