# Reuse the exact phase-two return family

The [mirrored phase-two family](MIRRORED-PHASE-TWO.md)
has 12 checked phase-two starts. The six original
policies reach the same two phase-zero boards on every bag
order. Their reflections reach the two mirrored boards.

Admit the 12 policy options and the two previously absent
mirrored phase-zero continuations to the current
[11,421-option menu](I-FIRST-FIFTH.md). The streaming
[rank checker](BAG-CLOSURE-RANKS.md) independently verifies
the resulting catalog of 11,435 options at 10,444 starts.
All 12 phase-two starts survive round one. The sequence
of retained sizes is 10,444, 47, 1 and 0.

## Improve the two original phase-zero exits

Both original phase-zero starts have a full next-bag
policy. Their existing endpoints mostly fall outside the
catalog of 2,679 checked phase-eight starts. Keep the
first five moves and fold the last two toward that
catalog. Both height-four trials have an obligation
without an offer. The first start's height-six and
height-eight trials reach the offer cap at 128 retained
offers per obligation. Lowering that number to 64 lets
both trials complete. The height-six choices give the
same endpoint counts as the height-eight choices at
their respective starts.

| Phase-zero start | Original endpoints | Folded endpoints | Newly required |
|---|---:|---:|---:|
| `00010101010103010003` | 1,604 | 837 | 752 |
| `00010101010103010300` | 1,130 | 588 | 554 |

Paired Game replay checks all 5,040 orders at each start
and confirms the first five moves. The two missing sets
share four boards, for 1,302 distinct continuation
queries.

The four-worker pressure search accepts 1,300 programs in
327.2 seconds. Both unresolved starts pass after reflection.
Compiled Bend, pressure checking and independent Game
replay check all 1,302 continuations. The first combined
audit uses the wrong manifest field and stops. The
corrected audit binds the folded choice digest and passes.

Compiled Bend accepts the 837- and 588-board handoffs
against their exact continuation catalogs and rejects a
removed leaf and a wrong terminal bag.

## Check the longer route and the new pruning rounds

The earlier S-first fourth-bag route reaches the six
original phase-two starts. They force the fifth bag into
the two phase-zero boards above, and the new handoffs
cover every sixth- and seventh-bag order. The source route
is reached after 128,582 audited three-bag prefixes.
Taking the 720 orders beginning with S in bag four and
all following orders gives **11,852,344,942,018,560,000
seven-bag orders** under that audited opening.

The combined menu has **12,739 options at 11,746 starts**.
It retains 49 starts after one round, seven after two,
and none after three. The six original phase-two winners
are the new second-round survivors. Both phase-zero
handoffs still leave the first-round set on some draws,
so the added routes extend finite survival while safe
renewal remains open.

The rank checker independently verifies all 18,491,774
endpoint edges in 19.1 seconds at 25.3 MiB peak RSS.
Spooling the newly added catalog rows and reading them
back produces byte-identical catalogs and certificates,
reducing producer peak RSS from 183 MiB to 31 MiB. The
four-worker continuation run peaks at 84 MiB per observed
command. These are individual command peaks.

The artifacts are under `artifacts/phase-two-readmission/`
at revision `ec0e468a`. The delivery digest is
`422595c47bb2af6e2b02bb0aa85b39c1aee21dcbc0c8ef753febddd58971bd87`.
Focused checks passed. Full Bend, optional and Rust
suites were skipped for this documentation-only change.
Universal entry and infinite play remain open.

[PHASE-FOUR-PRUNING.md](PHASE-FOUR-PRUNING.md) checks the
first- and second-round sets with arbitrary legal placements.
