# Full rows must touch the landed piece

Four universal ordinary Bend laws tighten the clearing support needed by inverse
search. `Rules/RowSupport.bend` exposes the exact sprite already used by the
proved actual-merge/columnwise-OR correspondence. It is proof-facing; the game
runtime and its fixed ten-column board remain unchanged.

| Law | Guarantee |
|---|---|
| `overlay_full_rows_frame` | Any cellwise OR overlay preserves the old full-row mask outside the overlay's actual occupied rows. No premise. |
| `merge_rows_touch_sprite` | If the old board has no full rows, every merged full row is in the landed sprite's occupied-row mask. |
| `merge_full_row_touched` | Under that normalization premise, a row observed full across all ten merged columns has at least one actual sprite cell. |
| `clear_sprite_row_bound` | Under normalization, the actual correctly initialized four-fuel clear reports at most the number of distinct occupied sprite rows. |

All 32 stored row bits participate, including overflow 20–31, with bit 0 at the
floor. Sprite support and full-row masks use coordinates **before clearing**.
No live, packed, fit or reachability premise is added. The raw merge primitive
includes clipping near the right wall and a no-op for columns>=10; these laws
do not turn such primitive calls into legal plays. The pointwise statement
covers every Nat row; out-of-width rows cannot satisfy its full-row premise.
The count statement counts rows, not the four tetromino cells.

`Proofs/RowSupport.bend` proves a Boolean row frame, lifts it by word-width
induction and specializes it through `Merge.actual`. Normalization removes the
old full-row contribution. A structural inclusion-to-cell lemma handles all
row indices without assuming that out-of-width observation commutes with NOT.
The existing structural subset-count and complete-four-fuel-clearing proofs
then identify and bound the actual reported count. This introduces no axiom or
admitted obligation and does not modify existing theorem premises.

The separate literal `Examples/RowSupport.bend` pins a horizontal I completing
row 4: its actual row mask is 16, while the old four-row spawn band is 30. The
actual accepted draw and play clear exactly one row. This is a raw valid-board
example; reachability of that starting board from init is not claimed.

A fresh blind reviewer back-translated only stripped statements and permitted
pure dependencies before proof construction. Its scope and premises agree.
One Base excerpt incidentally exposed an unrelated arithmetic proof, but no
target implementation or intent document. Exact source bindings and review
record remain under `artifacts/row-support/review/`. A second fresh blind
review confirms each field of the closed literal before final adoption; its
record is under `artifacts/row-support/literal-review/`.

Compiled finite checks exhaust all 1,048,576 one-row old/sprite patterns and
344,064 one-row-board/canonical-shape/column cases, including columns 0–11.
Another 10,000 seeded raw 32-bit overlays and 10,000 raw merges test overflow and
holes. Independent scalar OR/AND observations check overlays, full masks and
occupancy; actual four-fuel counts obey the bound under normalization.
The 4,275,949 probe calls finish in 3.839646 seconds, under 40 internal/50 external
wall seconds and 16 million calls. These finite checks are falsification, not a
proof of the backend or a throughput benchmark. Seed is 0x12345678.

Eight registered mutants cover missing normalization on all three dependent
claims, missing full-row premise, using old-board rather than sprite support,
a bound decreased by one, and shifting the sprite one row or one column.
Each is rejected at its intended theorem after a fresh positive baseline.
Three persistent literal negatives show why normalization and fullness are
needed; six typed canaries exercise generic nonnormalized framing, row 31,
actual overflow clearing, column 10 and out-of-width observation.

The final `make -C proofs-bend test` passes in 392.352496 seconds: 139 public,
34 example and two helper law declarations across 120 pure files, 50 fresh
positive baselines, all 151 mutants (34 Game / 117 specification), all 39
negatives, sixteen tooling-control groups and every existing finite integration.
Observed maximum child RSS is 664,223,744 bytes, a component observation rather
than an aggregate or enforced memory bound. The independent audit preserves
all 135 prior public statements, all existing pure module implementations, every
old example and all 143 prior mutation rows. Checker caps
remain 10 CPU / 60 wall seconds per entry, with at most four actual Game workers.
Optional BendTT kernel verdict and uninstalled upstream lawcheck/statechart
utilities remain unrun. Native/SQLite and root Rust checks are skipped because
their source/dependency closures are unchanged; no root-main merge is performed.
The first probe import mismatch and two rejected proof drafts are retained
in ignored artifacts; neither premises nor budgets were weakened. The source
and evidence binding is `artifacts/row-support/audit.json`, with its companion
manifest; the default log, focused/default mutation reports, finite checks and
review bindings remain alongside it. A draft audit counted only certificate
rejections as all mutants; the corrected audit independently requires 117
certificate plus 34 core rejections. Its link scanner was also narrowed from
recursive same-name documents (including an upstream vendor README) to the six
explicitly changed project guides. Vendor sources remain unchanged. Neither
audit-draft issue affected the passing proof gate.

These facts justify restricting an actual clear's candidate mask to the landed
sprite rows. [PARENT-RESTORE.md](PARENT-RESTORE.md) later composes row insertion
with actual sprite removal, and [SUBMASKS.md](SUBMASKS.md) establishes complete
fixed-metadata mask coverage. [INVERSE-GRID.md](INVERSE-GRID.md) adds complete
geometric action/shift/candidate coverage. [INVERSE-STATE.md](INVERSE-STATE.md)
then supplies pure complete-state bag coverage and exact legal replay filtering.
Host insertion/traversal still needs its own correspondence evidence. No safe
closed family or universal entry from the actual empty board is established here.
