# Open obligations

The goal is one online strategy that survives forever from the actual empty
board for every legal sequence of seven-piece bags.

| Claim | Completion criterion |
| --- | --- |
| Closed safe family | Exhibit a nonempty complete-state family with a legal response after every available current piece, such that every exact successor remains inside the family. Verify bag consumption and refill. |
| Entry from empty | Prove the initial state belongs to that family, or give a safe online policy that always enters it after finitely many draws. |
| Certificate soundness at scale | Keep producer and checker separate. Bind exact inputs, all moves, all draw branches, endpoints and output bytes. UNKNOWN or capped work cannot certify a negative. |
| Independent kernel check | Run the optional `make verdict` backend on the current proof closure. Ordinary Bend checking is a distinct result. |
| Rust correspondence | Prove that the Bend variant agrees with the canonical Rust engine on pieces, orientations, hard drop, clearing, loss and bag behavior. |

The next research design should start with one bounded Bend-native parallel
computation and an independent Bend certificate checker, then measure complete
serial/parallel agreement. Research remains paused until the user resumes it.
