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
| Compact algebraic board codec | Bind a valid configuration once to construct dense encode and decode functions, with an explicit memory bound and no board enumeration. Use the checked binomial weights and cache transparency to prove that required and forbidden masks, reconstructed prefixes, and the column convolution count exactly the residual board language. Prove the native arithmetic bounds. Assess sparse tables and faster queries across the supported shape range. Extend exact arithmetic and construction coverage to every catalog key. |
| Board codec correspondence | Prove the streaming structural rule agrees generally with the original Bend predicate. Add the remaining Rust exclusions and prove raw-board packing and exact Rust rank agreement. Keep reachability and snapshot compatibility explicit. |
| Rust correspondence | Prove that the Bend variant agrees with the canonical Rust engine on pieces, orientations, hard drop, clearing, loss and bag behavior. |

For a polynomial-space alternative to the row sieve, sweep rows from
top to bottom. In the untouched suffix, count how many columns have
begun. If `a` of `s` suffix columns have begun, choosing `k` occupied
cells among those `a` and opening `j` more columns has multiplicity
`C(a, k) × C(s − a, j)` and spends `a − k` holes. Track the first
partially fixed column separately and remember whether any higher row
was occupied. The completed-column masks and the current row totals
decide emptiness and fullness. Two rolling row layers would track
column counts, the hole budget, and the cell residue. Prove this
grouped count against the column-major residual language before
using it as another suffix-count function for rank and select.

The checked composition law `return_search_verified_new_game` covers every
finite legal draw prefix for a verified family. The companion
`return_search_verified_lookup` proves one visible-turn policy reproduces each
recorded move. The overnight pilot seeks a concrete family that satisfies the
verifier. Its resource limits and UNKNOWN results leave the question open.
