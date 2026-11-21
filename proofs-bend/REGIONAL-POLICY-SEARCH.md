# Regional policy repair and the floor-hole obstruction

The arithmetic component is established in REGIONAL-BUDGET.md. This experiment
tries to find the missing closed regional controllers. It exports none. It also
identifies a candidate obstruction in the bottom-prefix-only restriction that
should be resolved before more search is spent on that model. The full-game
infinite-play goal and original worklist remain unchanged.

## Disk-backed policy repair

The new untrusted producer expands all local current-piece obligations at each
selected state. It stores all permitted placement alternatives in SQLite but
follows one selected response per piece. When a state has no available response,
producer-local failure propagates backwards and parents try other placements.
Reachability is recomputed after repairs; detached work is not mistaken for an
obligation of the current policy. An OPEN frontier or resource limit remains
UNKNOWN. A provisional closed label would require every root-reachable state to
be expanded with every allowed current piece covered, followed by independent
transition and closure checking. No such label was obtained here.

Exact keys contain five U32 columns, the regional mode and remaining mask
(28 bytes). Work runs with two workers, an 8 MiB SQLite page cache per task,
file-backed temporary storage, a 50,000-state cap, and a 120-second/task limit.
A long-lived pinned Bun process evaluates the already typechecked/compiled Bend
Region.step; it returns bounded per-state option messages. The local admission
caps remain forty cells and deficit forty-eight. This is a finite storage/work
configuration, not a measured hard whole-pipeline RSS limit.

Four abstract controls pass: a closed cycle, adversarial failure despite another
safe choice, repair to an alternate move, and exhaustion that stays UNKNOWN.
The repair control actually changes a selected response. An initial Python
syntax error and its correction are retained; no failed launch is a game result.

All four initial regional tasks reach their wall limits:

| Region / initial mode | Expanded | Move repairs | Reachable expanded | Reachable OPEN |
|---|---:|---:|---:|---:|
| Left / 0 | 5,086 | 2,099 | 2,994 | 3,078 |
| Left / 1 | 6,677 | 4,984 | 1,494 | 862 |
| Right / 0 | 4,635 | 1,478 | 3,169 | 5,090 |
| Right / 1 | 6,302 | 1,716 | 4,624 | 3,351 |

The totals are 22,700 expansions and 10,277 repairs, all UNKNOWN. Failure labels
are local producer records for this exact restriction; they are not losing
states of standard Tetris. No negative certificate is claimed.

Two separately identified resumes copy the mode-one checkpoints and preserve
their original database hashes. A pending-state index and cached state count
reduce bookkeeping; transition/choice semantics, target and module bytes stay
unchanged. The 120-second resumes add 4,129 left expansions / 3,556 repairs and
1,453 right expansions / 1,353 repairs. They remain UNKNOWN, with respective
reachable frontiers of 863 and 3,627 OPEN states. Structural checks cover every
stored state before and after each resume: expanded entries have one selected
choice for each enabled piece and references to existing non-failed entries;
OPEN/failed entries have no selected policy. Source/checkpoint digest audits
pass. These are not independent all-choice Game replay or typed closure proofs.
The six retained databases total 61,124,608 bytes.

## A restriction that blocks the needed recovery

The regional model retains only clears whose full-row mask is a bottom prefix.
An opening S or Z in five empty columns always leaves an occupied row-one cell
above a missing row-zero cell in some column: the low two bits are `10`.
All twenty-eight legal opening rotation/column cases for those two pieces pass
this finite observation against compiled Bend Region.step.

The proposed general obstruction is:

1. A hard drop adds cells at or above each affected column's old top. Therefore
   a column with low bits `10` keeps them during merge.
2. Its missing row-zero cell prevents a full bottom row. If a model allows only
   bottom-prefix clears, no nonempty clear can occur while that barrier remains.
3. Without clears, every retained tetromino adds four regional cells. After an
   opening S, a forty-cell budget permits at most nine further placements.
   Such a model cannot supply an infinite regional controller against S-first
   inputs, regardless of the search algorithm or initial I-assignment parity.

The local merge-preservation and zero-prefix-mask implications are now ordinary
Bend laws in `FLOOR-BARRIER.md`. The whole restricted-history growth bound and
resulting regional impossibility argument remain unformalized. Neither is a
standard-Tetris impossibility claim. Finite controls check 121,200
actual pre-clear merges on 505 normalized seeded twenty-row boards with a
marked `10` column and find no barrier change. The rule restricting clears,
rather than a failure of canonical Tetris, is the suspected obstruction.

The excluded recovery is concrete. A legal I drop from the valid raw board
`[2,3,3,3,3,3,1,1,1,1]` at R0/column six fills row one while row zero remains
incomplete. The full-row mask is two, and actual Game.play clears that row,
removing the cover above the bottom hole. This calculation passes a standalone
ordinary Bend literal check. The analogous five-column guard-board move is
legal in Game but rejected by Region.step. No new-game reachability is claimed
for that particular raw board.

A second witness starts from actual init. Extracting the fixed order
`S,O,I,Z,T,L,J` from the already checked initial online policy gives seven actual
plays, with masks zero for the first six and mask two at the seventh. The first
S is R0/column seven; the final J is R180/column zero. A generated standalone
Bend GameHistory from init checks every recorded draw, move, successor and line
count, plus the final raw full-row mask. Its final board is
`[3,3,3,1,3,15,3,3,1,0]` with exhausted bag and one cleared line. This is a real
reachable non-prefix-clear example, not a new all-order continuing witness.
The first trace-extraction attempt used the copied audit's directory instead
of its recorded component database directory; that failure and corrected source
are retained. Neither the checker nor the existing policy was modified.

The checked local barrier implications justify ending further prefix-only
controller search. Any replacement regional contract must handle actual non-prefix
clears correctly, or discovery should return to the full canonical game.
The scalar budget laws remain valid independently of this restriction.

## Validation and evidence

The new numeric proofs are committed separately as `79f400ee`: 105 public laws /
24 examples, 34 core / 55 spec mutations and twenty negative controls pass
`make test`. No further tracked proof/runtime source changes occur in this
research follow-up, and the unchanged native sources retain their passing gate.
The private regional module's earlier typecheck/finite controls remain valid;
the source/checkpoint and literal GameHistory controls described above pass.
Optional BendTT, external skill tools, GPU and unrelated root merge gates remain
unrun. There is no exported regional certificate to independently certify.

The exact initial/resume sources, databases and controls remain in
`artifacts/bounded-frontier/regions/policy-repair/` and `policy-repair-resume/`.
The merge controls, literal checks and reachable trace remain under
`artifacts/regional-floor-block/`. The evidence manifest is
`artifacts/regional-budget/policy-repair-manifest.json`. Relevant guides and
native/frontier docs were reviewed; canonical workflow/interfaces stay unchanged.
The main 251-READY / 85,357-open checkpoint is byte-identical, with zero exclusions.
No safe-set closure or full-game infinite-play proof follows from this increment.
