# Open obligations

The goal is one online strategy that survives forever from the actual empty
board for every legal sequence of seven-piece bags.

| Claim | Completion criterion |
| --- | --- |
| Closed safe family | Exhibit a nonempty complete-state family with a legal response after every available current piece, such that every exact successor remains inside the family. Verify bag consumption and refill. |
| Entry from empty | Prove the initial state belongs to that family, or give a safe online policy that always enters it after finitely many draws. |
| Bounded renewal search | Find a finite family of exhausted-bag boards of height at most one, starting from empty, whose accepted online return programs keep every completed board at height at most six and return within eight bags. A work or resource cap is UNKNOWN. |
| Renewal composition theorem | Prove in Bend that a verified family of per-root return trees with leaf membership and one consistent visible-turn policy survives every finite legal draw prefix from `Game.init()`. Current laws establish the acceptance components, not this final composition. |
| Search coverage | Existing `play_representative_rotation`, `reduced_action_catalog_complete`, `return_search_direct_catalog_equiv`, and `return_search_duplicate_sound` laws cover rotation aliases, in-bounds action enumeration, direct-scan equivalence, and sound duplicate equality. Prove that deduplication retains at least one witness of every successful result before interpreting a failed bounded search as exhaustive. Positive certificates do not need this completeness claim. |
| Certificate soundness at scale | Keep producer and checker separate. Bind exact inputs, all moves, all draw branches, endpoints and output bytes. UNKNOWN or capped work cannot certify a negative. |
| Independent kernel check | Run the optional `make verdict` backend on the current proof closure. Ordinary Bend checking is a distinct result. |
| Rust correspondence | Prove that the Bend variant agrees with the canonical Rust engine on pieces, orientations, hard drop, clearing, loss and bag behavior. |

The scoped next step is a bounded native Bend run with one versus four threads
on the same fuel, followed by an overnight run only if its resource behavior is
understood. The existing acceptance checker must replay any candidate. No
finite run or UNKNOWN result establishes infinite play.
