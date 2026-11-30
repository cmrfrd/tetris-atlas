# Open obligations

The goal is one online strategy that survives forever from the actual empty
board for every legal sequence of seven-piece bags.

| Claim | Completion criterion |
| --- | --- |
| Closed safe family | Exhibit a nonempty complete-state family with a legal response after every available current piece, such that every exact successor remains inside the family. Verify bag consumption and refill. |
| Compact value certificate | Exhibit a pure score of the exact visible turn and a positive threshold. Prove the actual init admits every first draw and that one deterministic successful placement at each qualifying turn leads to an admitted successor whose every legal next draw still meets the threshold. See [value theory](REFERENCE.md#value-functions-for-online-safety). |
| Raw-bit linear policy | Find a finite support and affine coefficients for which the actual fixed argmax preserves the support on every legal draw and the actual init passes entry. See [linear policy](REFERENCE.md#linear-policy-on-raw-board-bits). |
| Impossibility for raw-bit affine play | Cover every fixed coefficient assignment by legal losing play from empty. The checked T→O witness supplies an actual local conflict. Prove its turns are forced or supply another cover of the coefficient space. See [affine obstructions](REFERENCE.md#obstructions-to-a-raw-bit-affine-policy). |
| Compact score banks | Fit short lists of affine forms per action and prove closure of the actual max-score selector plus entry. The four-board repair verifies two drops. |
| Entry from empty | Prove the initial state belongs to that family, or give a safe online policy that always enters it after finitely many draws. |
| Bounded renewal search | Find a finite family of exhausted-bag boards of height at most one, starting from empty, whose accepted online return programs keep every completed board at height at most six and return within five bags. A work or resource cap is UNKNOWN. |
| Search completeness | Move enumeration and deduplication retain exactly one representative of every in-bounds successful outcome within the height envelope. Positive beam widths prune that list and support only witness discovery. Even with width zero, the search commits to a first successful local tree. An impossibility result would require exhaustive coverage across conflicting roots and visible turns. |
| Certificate soundness at scale | Keep producer and checker separate. Bind exact inputs, all moves, all draw branches, endpoints and output bytes. UNKNOWN or capped work cannot certify a negative. |
| Independent kernel check | Run the optional `make verdict` backend on the current proof closure. Ordinary Bend checking is a distinct result. |
| Scalable board codec | Prove universal modular height rank/select equivalence and the count bounds for guarded native construction. Prove that every successful packed image replay gives exact rank and select, establish builder acceptance under explicit size bounds, and add a checked byte-level interchange format. Extend the wide representation to positive-hole keys, verify the wide query path and its native bounds, unify the positive-hole and zero-hole builders, and resolve the independent kernel export of the generic exact-count premise. |
| Compact algebraic board codec | Bind a valid configuration once to construct dense encode and decode functions, with an explicit memory bound and no board enumeration. Use the checked binomial weights and cache transparency to prove that required and forbidden masks, reconstructed prefixes, and the column convolution count exactly the residual board language. Prove the native arithmetic bounds. Assess sparse tables and faster queries across the supported shape range. Verify exact arithmetic and construction across the catalog. |
| Reachability exclusions | The production cursor’s accepted words are unreachable from empty by the checked full-height theorem. Structural inclusion, exact reference subtraction and dense reference rank/select are checked for the combined exclusion. The native exclusion-offset walk agrees with the counted exclusion tree at every valid prefix. Natural-number rank correction using that walk is exact. Multi-digit and lifted scalar subtraction are exact and canonical under checked input bounds. The structural native selection walk agrees with table selection given exact canonical counts at every prefix and matching leaf tests. The filtered selection walk agrees with retained table selection under the same premises and a two-digit starting exclusion count. The production starting exclusion count fits in two digits. Exact canonical counts against the residual automaton suffice for the native selection premise on its reference tree. Native counts are checked at rejected prefixes and short suffixes through four bits. Prove exact canonical counts for longer live row-sweep paths and identify the residual language with the catalog. The unrestricted sweep preserves numeric values at symbolic radix factors. Still connect that sweep to the labelled residual language, verify the public ID guard and base rank premises, and verify the earlier 3,672-layout filter. Split-hole bucket counts are exact and every accepted split word decodes to a board unreachable from empty. The original and split buckets are pairwise disjoint at every prefix. The opt-in mixed format uses the six-bucket sum. Exact native prefix masses, structural inclusion, unreachability, subtraction and dense reference rank/select are checked for all applicable keys. The mixed root exclusion count fits in two radix digits. The mixed native offset walk and natural-number correction agree with the reference. Mixed native selection agrees with the reference given exact canonical structural weights, matching leaves, a canonical index, and a fitted removal count. Wide structural rank is numerically exact with valid output digits under the exact-weight premise. Verify the base sweep, connect wide digit correction, tighten the rank digit bound to the public allowance, and verify the public decode guard. Develop one-hole prefixes and evaluate larger workloads. See the [checked codec results](STATUS.md) and [exclusion laws](REFERENCE.md). |
| Roof-family exclusions | The executable gapped-ceiling filter preserves every legal history from empty. For playable-height boards its exact result depends only on the column heights and their upper five bits. A native rolling count handles one fixed profile word and arbitrary fixed cells. The row weights, gate, hole identity and terminal selection are checked. The segmented counter factors out the shared lower rows of the height-17 subset. Hole addition, the combined budget and residue, and wide multiplication are checked. A checked upper-eight law and a bounded native producer cover the height-17 subset. The producer keeps three columns and row summaries while using checked rolling geometry, ceiling and parity laws. It counts upper groups for prefixes within its Cartesian-product allowance. A bounded two-layer counter merges geometry keys with guarded capped-run representatives. The guard preserves height and each canonical lane’s fit and distance comparison, and the class laws lift those observations to the original canonical window predicate. The geometry projection preserves the window, successor and terminal decision under the bin guard. The coefficient laws establish exact join and capped column shift by hole count and parity. The grouped choices preserve additive contributions and charge each original byte once. The relaxed geometry and weighted row-correction laws permit removing explicit upper-row summaries. Two native counters agree on the exact 85-hole root count, which reduces the minimum fixed-width capacity from 198 bits to 197. An opt-in dense walk handles whole configurations and fixed-prefix suffixes. Checked interval laws prove that the actual branch guards accept exact canonical counts and reconstruct the right-child weights, and that retained subtraction is exact. Checked walk laws relate the actual encoder's numeric rank and the decoder's canonical-ID behavior to the same retained reference under a shared interval and leaf invariant. The fork constructor derives that invariant from exact canonical parent and zero-child receipts plus both child invariants. The checked prefix laws identify the native mask splitter with physical cell observations, factor the masks at the band boundary, and identify row-correction options and lower-row forced and free cell counts. Verify native array and coefficient transfers, the weighted upper traversal, and adaptive counter correspondence for every prefix to discharge the invariant for a complete plan. Given that invariant, a counted retained reference, and its exact canonical root capacity, the encoder fits the public digit bound. Under those premises the native operations recover the original board and canonical ID. The first four zero bits now open a checked exclusion-free interval without preparing the full root. Measure representative full-root setup and query costs beyond this interval, and reduce repeated counting at shallow prefixes. A separate first-gap argument checks fit and contact for an active aligned lane. The guarded reduction does not require that argument or a completeness proof for the profile reader. See the [local laws](Proofs/CodecRoofLocalLaws.bend), [board law](Proofs/CodecRoofBoardLaws.bend), [class laws](Proofs/CodecRoofClassLaws.bend) and [counter](REFERENCE.md#reachability-sampling). |
| Board codec correspondence | Prove the streaming structural rule agrees generally with the original Bend predicate. Add the remaining Rust exclusions and prove raw-board packing and exact Rust rank agreement. Keep reachability and snapshot compatibility explicit. |
| Rust correspondence | Prove that the Bend variant agrees with the canonical Rust engine on pieces, orientations, hard drop, clearing, loss and bag behavior. |

The executable [row sweep](Tetris/CodecRowSweep.bend) now uses two
rolling layers of grouped counts. Its local laws check binomial
multiplicity and the empty and full row decisions. Prove that
each reachable column-major prefix reconstructs the intended
masks and remaining budgets, that grouped transfer preserves
the count of labelled row histories, and that the rolling table
represents those counts. Then lift the exact suffix count through
the scalar and wide rank and select routines. The wide constructor
uses short base-`2^37` counts and can construct every valid catalog
key. Prove table-index and native limb bounds, that reachable
counts satisfy the checked comparison's digit validity premise,
exact borrow, scalar-count safety on short reachable suffixes,
and exact accounting on reachable prefixes. The geometric and
unread-cell cutoffs, per-bit charge, live budget payment and restored
balance across a step now check. Induct from the compiler's initial state
to identify each reachable packed column with the consumed bits
and show that adjacent cursor states follow the checked column
decomposition as each cell is consumed.
Relate the reconstructed row masks and residue to
the same completion language. Lift the checked nonempty/empty
partition to complete row histories and show its count agrees
with the grouped transfer whenever the cap cutoff holds.
The split multiplier checks both stage bounds and the outgoing
carry. The unrestricted row loop's weights are bounded at widths
through 14, and a valid in-range nonempty query fits that width.
The binomial factors are bounded for groups up to thirteen cells.
Decoding an in-range natural table index bounds the active columns,
holes, and residue. Prove that the grouped loops maintain those
group sizes and exact weights. Natural packing and decoding are
mutual inverses on the logical table. The tracked table and its
native addresses fit for bounded states at catalog dimensions.
Show that reachable transfers preserve the coordinate bounds and
relate the limb arithmetic model to native word operations.

The checked composition law `return_search_verified_new_game` covers every
finite legal draw prefix for a verified family. The companion
`return_search_verified_lookup` proves one visible-turn policy reproduces each
recorded move. The overnight pilot seeks a concrete family that satisfies the
verifier. Its resource limits and UNKNOWN results leave the question open.
