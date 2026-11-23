# Complete factored geometric predecessor carrier

Five universal ordinary Bend laws establish a finite carrier containing every
one-step **board** predecessor of an actual successful play from a live,
normalized parent. `Rules/InverseGrid.bend` exposes fixed action/shift lists and
`parents(child,piece,move,shift)`, which needs no unknown parent board. A caller
can traverse forty actions and twenty-four shifts, retaining one bucket of at
most sixteen boards at a time. The arithmetic ceiling is 15,360 candidate
occurrences per fixed child/piece. No flat list of that size is constructed.

| Law | Exact guarantee |
|---|---|
| `successful_action_in_catalog` | Any specified actual `Played` result has its rotation/column in the forty-action catalog. No live, normalized or valid-bag premise. |
| `live_landing_shift_in_grid` | On any live parent, the canonical actual shift belongs to the explicit list 8–31. Any Nat column is included. |
| `inverse_mask_grid_bridge` | At the actual landing shift, the static bucket's mask list equals `Submasks.actual` as a whole list, with no validity premise. |
| `inverse_parent_bucket_bound` | For any raw child, canonical piece/rotation, Nat column and Nat shift, the parent bucket has at most sixteen entries. |
| `geometric_predecessor_covered` | Live, normalized parent plus an exact successful-play equality implies membership of the actual action, actual shift and exact parent board in the corresponding child/piece bucket. |

`Covered` is precisely those three membership witnesses. The first two catalogs
are independent of the parent. The third list is computed only from the child,
piece, move and shift. The theorem identifies the correct bucket using the
parent's actual shift; exhaustive traversal does not need to know that parent.
Thus this closes geometric **candidate coverage**, rather than merely inversion
assuming undiscovered metadata. It covers every transition satisfying the
premises, including unreachable parents; finite sampling is not its scope.

Candidate generation is deliberately unfiltered. Entries may be invalid,
already lost, nonnormalized, incorrectly landed, unreachable, duplicated or fail
to replay to the child. Every admitted predecessor still needs validation with
the actual `Game.play`, plus the relevant admission/draw checks. Catalog columns
0–9 include width-invalid actions. The bound concerns entries, not distinct
boards. No universal uniqueness or execution-cost theorem is supplied. One
small output bucket is a structural storage opportunity, not a hard or aggregate
process-memory guarantee.

All ten U32 columns and all 32 stored row bits are preserved. Row 0 is the floor;
mask and sprite coordinates are before compaction. Liveness excludes parent
bits 20–31; normalization excludes full parent rows. No packedness premise is
needed. The next board comes from the supplied `Played` result. `remaining` is
any U32 with no valid-bag, accepted-draw or reachability requirement. These are
board-predecessor laws, without prior-bag enumeration or a complete-state inverse.

`Proofs/InverseGrid.bend` first derives the actual width check from acceptance,
then combines canonical positive width with the existing forty-action coverage.
Canonical empty-board shift ceilings and established live shift bounds give
membership in 8–31. The static mask bridge is definitional. A list mapping lemma
lifts the actual full-mask membership and parent-restoration equality into an
exact parent-board membership witness. Projection into the four-row band and
structural output counts bound every bucket. No axiom or admitted obligation
is added. Existing Game, laws and shared proof bodies remain unchanged.

A fresh blind reviewer translated the five stripped statements and closed
literal before proof construction. Its report agrees with the exact premises,
parent-independent carrier, list equality, one-way completeness, board-only
scope and unproved soundness/host obligations. Sources and hashes remain under
`artifacts/inverse-grid/review/`. The first proof draft required an explicit type
for a local `AtlasMove` constructor; only that annotation was corrected, with
its diagnostic retained. No theorem premise or resource cap changed.

`Examples/InverseGrid.bend` pins lengths 40/24, the 15,360 slot ceiling, horizontal
I masks `[0,16]`, the exact parent list `[child,parent]`, a tight sixteen-entry
vertical-I bucket and the raw invalid-column behavior `[child]`. This literal
contains no successful-play equality. Eight separate typed canaries exercise
the last catalog action, both shift endpoints, a raw lost-board mask bridge,
a non-grid raw bucket, actual one-line and four-line predecessor coverage, and
the successful raw play showing why normalization is needed.

Finite compiled controls check all 8,064 piece/rotation/column/shift buckets with
columns 0–11 and shifts 8–31 on seeded raw children. All 39,436 candidate entries
agree with an independent coordinate restoration model and exact scalar submask
sets. Another 446,880 raw plays check 33,196 accepted actions and 110,880 live-shift
instances. There are 6,330 exact parent recoveries, including 63 nonzero clears.
The seed is `0x72eb814f`; 588,288 probe entry calls finish in 1.595320 seconds, below
forty internal/fifty external wall seconds and sixteen million calls. These are
finite controls through compiled Bend, not a universal backend-correspondence
proof or a throughput measurement. No Atlas rows are retained from these tests.

Ten mutants omit successful-action acceptance, shift liveness, each of the
three main coverage premises, or the sixteenth bucket entry; remove the first
or last shift; move the static sprite by one; or skip restoring deleted rows.
Five persistent negative controls show why acceptance, liveness, normalization
and the sixteen-entry ceiling cannot be discarded. All old mutation rows remain.

The final `make -C proofs-bend test` passes in 518.353129 seconds: 153 public,
37 example and two helper declarations across 129 pure files; 54 fresh positive
baselines; all 181 mutants (34 Game / 147 specification); all 53 negatives;
sixteen tooling-control groups; and all existing finite integrations. Eight
separate typed canaries also pass with exit zero and the exact ordinary verdict.
Observed maximum child RSS is 653,672,448 bytes, a component observation rather
than an aggregate or enforced memory bound.

The independent audit preserves all 148 previous public statements, prior pure
implementations/examples and all 171 prior mutation rows. It checks reviewed
general/literal bindings, every selector, full source coverage, changed guides,
and all fresh proof-control logs and mutated target hashes. Exact reports,
sources and review identities remain under `artifacts/inverse-grid/`;
`audit.json` binds the final source and companion evidence manifest.
Ordinary proof limits remain ten CPU/sixty wall seconds per
entry, with at most four actual Game workers across concurrent work. Optional
BendTT kernel checking and uninstalled upstream lawcheck/statechart tooling
remain unrun; no new state-machine core is added. Native/SQLite/root Rust gates
are skipped because their source and dependency closures are unchanged. Root
guide, kernel PERFORMANCE and SQLite docs need no edit. No installation,
root-main merge or push is performed.

The existing mixed-window/taller inverse producers and retained banks are not
changed. Their restricted ranges do not automatically coincide with this full
carrier, and no previous UNKNOWN becomes LOSS.
[INVERSE-STATE.md](INVERSE-STATE.md) subsequently supplies pure complete-state
bag coverage and an exact admission/draw/play gate. Host traversal/import/replay
correspondence still needs its own evidence.
Canonical Rust correspondence is not established by this Bend extension.
A nonempty certified safe closed family and guaranteed entry from the actual
empty-board initial state remain open. Geometric coverage supplies a complete
reference carrier for the next producer work; it does not establish infinite play.
