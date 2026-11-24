# Six exact phase-two returns to two phase-zero boards

All six starts left by the [height-two return bound](LOW-BOUNDARY-RETURN.md)
have a compiled Bend certificate. Each guarantees a return to the same
two phase-zero boards under every legal bag order. This proves the
exact winning set for the 92-board target among normalized,
collectively packed phase-two boards with at most twelve cells.
It also proves that the two-board
subtarget has the same winning set in that domain.

## Check the six possible starts

Search forward from each height-three, twelve-cell board in the
audited upper layer. A move outside a verified child upper layer
cannot complete the bag. A missing upper layer leaves the child
search unrestricted. The solver uses every legal current draw and
selects a move before the next draw. Each accepted policy has 162
rows. Independent compiled Game replay checks all 5,040 orders per
start. The exact compiled Bend checker accepts every policy and
rejects removal of a reached leaf and a wrong terminal bag.

All six policies reach exactly these two exhausted boards, given
as ten hexadecimal column words:

- `00010101010103010003`
- `00010101010103010300`

The previous upper bound excludes every other source in scope.
Every winner for the two-board target also wins for the 92-board
superset. The six witnesses give the reverse inclusion.

## Check entry from phase four

Run the complete inverse recurrence into the six phase-two
boards with budgets 42 and 52. These cover phase-four starts
with at most fourteen and twenty-four occupied cells, respectively.
The two inverse implementations independently agree on 250
layers, and empty-child induction checks the four remaining
layers. Both full-bag winning layers are empty. At budget 52
the six-piece layers are nonempty only after first draws S, Z
and T. This excludes a guaranteed full-bag return from all
221,149 in-budget starts in the audited third-bag frontier.

The exact first-move preimages have 12, 6 and 9 boards for S, Z
and T, respectively. Joining those boards to the audited frontier
finds one reached start, after an S draw. That start has column
words `[1,0,1,3,3,7,1,3,1,1]` and occurs after 128,582 three-bag
orders. The selected S move is R90 at column zero. Its remaining
six moves have a 78-row online policy that reaches two of the six
phase-two boards on all 720 orders. Compiled Bend accepts the
suffix and rejects the two target controls.

Replace the S branch of a height-four pressure policy with this
suffix. The other six first-draw branches match the original
moves on all their orders. Compiled Bend, the pressure audit and
independent replay accept the full fourth bag. This covers
648,053,280 four-bag orders from empty. The S-first branch
accounts for 92,579,040 of those orders and gives
466,598,361,600 covered five-bag orders reaching the two
phase-zero boards. Both destinations have existing checked
programs for the next bag, giving 2,351,655,742,464,000 covered
six-bag orders on this conditional branch. Guaranteed entry
and safe closure remain open.

## Resource use and receipts

The local artifacts are under `artifacts/six-phase-two/`.
`solve.mjs` and `certify.mjs` produce and check the six
policies. `reverse.py` and `audit.py` check the exact
predecessor layers. `first.py` joins the exact first-draw
preimages to the third-bag frontier. `certify-s-first.mjs`,
the paired replay and `seal.py` bind the reached branch and
its continuation counts. An initial audit reused a local name
for both a directory and a receipt. The corrected audit passes.

The predecessor scan took 83.9 seconds with four workers and
peaked at 152 MiB per observed command. On one frozen forward
query, recording bound-rejected states only when a final
certificate needs them reproduced the original decisions and
placement count. In an A/B/B/A comparison, peak RSS fell from
281–286 MiB to 149–150 MiB. The measured query time fell from
1.02–1.08 seconds to 0.87 seconds. These figures describe that
input and do not establish a general throughput improvement.

Focused checks passed. The maintained Bend sources and build
gates are unchanged. The full Bend suite, optional BendTT
and native/SQLite gates, and root Rust gates were skipped.


[MIRRORED-PHASE-TWO.md](MIRRORED-PHASE-TWO.md) checks the
orientation union and a new reached Z-first branch.
