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
| Reachability exclusions | Verify the full-height isolated two-column family symbolically and connect its prefix counts and native wide subtraction to the exact retained language. The finite native scan has checked all 3,672 members under the full 20-row model. Find larger backward-closed families and count them without a board table. Overflow rows cannot be completed by a merge from a live board. The top row after a positive clear comes from physical row 19 plus the number of cleared rows. Every merged overflow row consists of exact sprite bits. A successful positive clear produces a contiguous top row, so an observed gap forces zero lines. The two-cap column decomposition yields the exact two-cell top row. Link the concrete family predicate to this decomposition, then prove that both caps persist across a zero-clear predecessor. Indexed solidity transfers to the corresponding parent column when no rows clear. Transport the checked packed-lane overlap to actual legal landed geometry to handle the isolated cap strips. Combine the checked weighted cap-bit prefix with the ordinary-height prefix and role continuation counts, then verify disjoint exact subtraction. Keep lower caps separate from unrestricted play and leave unresolved searches unknown. |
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
