# Bounded component selection and one further continuation

One previously unresolved board now has a checked online seven-piece return
into the unchanged external candidate. A separate checkpoint advances to
**710 READY / 984,714 NEEDS**, adding no states. All selected programs still
have unsupported exits, so no closed safe family or infinite-play witness is
established. This continues [PHASE-REUSE.md](PHASE-REUSE.md).

## Reuse within the existing import cap

The ten accepted source tables contain 42,267 physical rows and 39,294 distinct
rank/full-state keys. Structural sharing, while preserving the original
3,924-row accepted prefix byte-for-byte, reduces the physical rows to 39,407.
This still exceeds the existing 8,192-row import cap. No global header-only
policy replacement is used: complete stored decisions and child structures
must agree for structural sharing. Optimal compression is not claimed.

Actual first-step enumeration makes 5,880 Game calls across the 21 pending
regional roots. None of the accepted full tables' rank-six facts matches those
first-step states. The initial rank-six-only plan is retained. Exact second-
step enumeration then makes 1,209,600 calls, finding 26 matching rank-five
states in 47 root/current-piece/next-piece contexts. These are candidate
matches, not completed adversarial obligations: the other choices still matter.

A greedy relevance-per-added-row selection imports 21 additional rank-five
components. The resulting bank has **6,952 rows / 6,841 exact facts**, including
the unchanged accepted prefix and 3,028 added rows. It remains below the
8,192-row cap; the total imported-plus-generated cap remains 65,536. Matching
depth-two contexts increase from ten to 47. This is heuristic selection, with
no optimality or search-speedup theorem.

Every selected row is independently compared to an accepted source using exact
tuple interning of headers, moves and recursive child classes. Digest equality
does not stand in for semantic structural equality. Each added row is covered
by at least one of 21 separately projected components. All 21 projections pass
actual all-row/all-order replay, independent full-word Python SQL leaf inclusion,
complete canonical compiled Bend acceptance into their exact small leaf Atlas,
and both full removed-leaf/wrong-bag rejection controls. Each component covers
all 120 orders of its five remaining pieces. Their union plus the unchanged
accepted prefix covers every imported row. Merger/decoder/backend correspondence
is still a host trust obligation, not a new Bend theorem.

Bank SHA-256:
`26206894f51235b94fbaa715a0262fde22e1b05b6b03d18a2d3aae1bb3f7b2e6`.
The 723,008-byte physical prefix is SHA-256
`cc2b2e5f9d330a5c515c34c589b5fd7b2eea6237779968337feb227c0453f457`.

## Full-root revisit and validation

Four workers revisit exactly the 21 earlier pending regional roots, prioritizing
depth-two relevance and then exact key. Query limits remain sixteen million
Game calls, 32,768 memo entries, 65,536 combined positive rows, eight MiB of
final JSON and sixty wall seconds. The rejected membership cache stays disabled;
the raw SQL module is byte-identical, with eight-MiB page caches and mmap zero.
The fixed 20x10 Game, current-piece quantifiers and target are unchanged.

One new root finishes: key `01010101010100010001`, exhausted bag, bottom row
occupied except columns **6 and 8** (zero-based). It uses 10,785,240 Game calls,
5,478,090 SQL lookups and 125 imported-fact hits, taking 57.45 observed seconds.
The unpaired scheduling/timing does not establish a causal reuse speedup.
Twenty other board queries time out UNKNOWN with no final call/RSS counts.
Known-root zero-transition reuse and one-transition UNKNOWN controls pass.

The new 4,763-row certificate covers all **5,040 next-bag orders**, reaching
**1,289 distinct exact leaves**. Complete actual replay, full-word SQL inclusion,
canonical compiled Bend leaf-Atlas acceptance and both full rejection controls
pass. Standard compiled Boundary acceptance, strict-target enumeration and
matching disk census also pass. The current move is fixed before later actual
draws. Twenty rows remain playable; height eight constrains target membership.
This is computational certificate acceptance, not a new literal/kernel theorem.

An isolated monotone checkpoint has 985,424 states, 710 complete programs and
630,888 edges. Its SHA-256 is
`6c9b620b30171c8ca440fd18020be6f8acfdc8c91132eb91d646bbd3100acf2b`.
Only the new root is promoted: 1,289 new parent/endpoint edges, all to existing
states, and one new checked attempt. All old states, geometry, entry flags,
programs, edges and attempts remain. The source 709-program checkpoint, exact
986,580-state target and complete initial entry retain their hashes. Earlier
attempt records remain UNKNOWN even where this separate certificate now settles
the finite continuation claim. No state is excluded or classified losing.

Two old programs reach this newly supported root, but exact witnesses eliminate
all 710 selected programs in one closure round. Phase-eight coverage becomes
537 READY / 10,684 NEEDS. Full all-phase closure and guaranteed entry into a
certified safe family remain necessary for infinite play.

## Retained partial evidence and next work

Inspection of the earlier 21 timeout suffixes identifies 70 rank-six candidate
rows matching actual first-step successors. Three roots have candidates for
O, I, S, Z, T and L, leaving J unrepresented: `00010001010101010101`,
`01010001010101010001`, and `01010101010001010100`. At this checkpoint these
raw components are **unaccepted**. Complete transitive replay, exact SQL leaf
inclusion, canonical compiled Bend acceptance and rejection controls are
required before reuse.
Once checked, they could let later searches focus on missing current-piece
responses. Seven-choice coverage and safe-family closure remain required.

Private sources, both plans, projections, all checks, original UNKNOWNs,
partial inventory and checkpoint are under ignored
`artifacts/external-bank-fold/`. Three follow-on commands initially ran before
validation finished and stopped on missing artifacts before installation.
Their dependency-error logs are retained; the ordered rerun passes. No proof
claim or limit was weakened to recover.

Public Game/proof/native sources and pins are unchanged from `d962f8b9`.
Prior ordinary 114-law/native evidence applies without rerun; ordinary limits
remain ten CPU / sixty wall seconds. Optional kernel, external skill-tool, GPU
and root Cargo/merge gates remain unrun. Formal Rust correspondence, host
orchestration, decoder/backend, search completeness and hard aggregate memory
bounds remain open. Entry-count bounds are not process-RAM bounds.

Observed component validation takes 6.76 seconds, regional discovery 357.97,
full new-root leaf-Atlas validation 70.74, standard continuation checks 0.80,
installation 12.08 and final audit 8.72. The largest completed timed command
reports 186,712,064 bytes (178.06 MiB) RSS, for the winning producer. This is
higher than the preceding experiment's completed regional peak; no causal
memory comparison is established. Killed jobs and aggregate concurrent peak
remain unmeasured. Every retained timeout stream is inspected; none contains
a complete matching rank-seven query root.

The 497-file retained manifest, 118,601,030 bytes, is
`artifacts/external-bank-fold/manifest.json`, SHA-256
`4bb16ed48a2c5a05c0658bec402590dcc5abf9858f5678fab40450fce217e648`.

[CURRENT-PIECE.md](CURRENT-PIECE.md) subsequently checks eighteen of those raw
responses, then finds the missing J cases and accepts three complete root
programs in a separate 713-program checkpoint. The other 52 inventoried raw
components remain unaccepted; the historical UNKNOWN attempts stay unchanged.
