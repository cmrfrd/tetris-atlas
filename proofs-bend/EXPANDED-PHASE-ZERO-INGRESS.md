# Search for new ways into the expanded phase-eight family

The [phase-four closure exclusion](PHASE-SIX-FULL-PREDECESSOR.md)
shows that a closed family from empty needs a phase-four board
outside the original 45. Two finite checks constrain where to
look for new routes.

## Check the four known phase-zero return starts at full height

The four 130-cell phase-zero boards that can finish the
74-cell anchor's three-bag route would have to be entered
from a phase-two board. The anchor-specific check only
needed to cover 102 occupied cells. Here the normalized
phase-two domain has at most 172 cells, giving a full-bag
budget of 200.

Both inverse enumerators check all 31 suffix masks after I
then L. The exact five-piece layer has 20 states. Independently
verified inversions give 768 starts before L and 22,646 starts
before I. L then I excludes 12,895. Among the remaining 9,751,
each fails a legal three-draw prefix containing I, L and one
other piece. Separate replay checks every assigned obstruction
over 69,048,541 placement attempts. The finite exhaustion
covers arbitrary legal placements.

No normalized phase-two board can guarantee entry to these
four in one bag. A new anchor cannot close through just these
four starts, even if its phase-two boards exceed 102 cells.
Policies into a larger phase-zero target remain separate.

The reverse pass takes 11.41 seconds at 81.9 MiB peak RSS.
Four workers run at most concurrently. The largest observed
independent replay command peaks at 84.3 MiB. Evidence is
indexed by `artifacts/phase-two-four-global/delivery.json`,
SHA-256
`6b5490da49bac8454836e461957f0fe28b1c67532014279320cf57b90a3347de`.

## Check the first pressure range for different phase-zero starts

From phase zero at or below 90 cells, the next bag ends at or
below 118. Exactly 118 members of the checked 4,490-board
phase-eight family are in that range. Use every such member as
a joint target, so the policy can choose among them after each
draw. The independent inverse checks cover all 63 suffix
masks at budget 118. The exact layer after I then O is empty.

No normalized phase-zero board through 90 occupied cells can
guarantee the next-bag handoff into the 4,490. The reverse pass
takes 12.55 seconds at 72.8 MiB peak RSS per observed command.
Evidence is indexed by
`artifacts/phase-zero-expanded-low-90/delivery.json`, SHA-256
`0a6d97f48bcd23430a6f986b197ef2194e855a9bf6f8247e5fcf0bd662d66e58`.

The direct Game and proof sources are unchanged. The ordinary
Bend gate passed. Full suites and the optional kernel verdict
were skipped. Higher phase-zero tiers, safe closure and
guaranteed entry from empty remain open.
