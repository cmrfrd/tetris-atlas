# Literal T24 online first-bag return

[PHASE-SIX-CONTINUATION.md](PHASE-SIX-CONTINUATION.md) subsequently proves one
specific next-bag branch from the literal eighteen-cell terminal board
`[0,0,0,0,3,7,7,7,15,7]`: current J followed by all 720 residual orders reaches
one exhausted phase-six board. It supplies no all-seven next-bag policy or
closure guarantee for this target family.

`Examples/T24Return.bend` establishes two closed laws in the ordinary pinned
Bend checker:

- `t24_prefix_reaches`: drawing T at init and hard-dropping R180 at zero-based
  column four succeeds with zero lines, reaching columns
  `[0,0,0,0,1,3,1,0,0,0]` and remaining mask 111.
- `t24_suffix_program`: there exists one nonempty checked online ReturnTree from
  that state into the 41 literal exhausted-bag states, with depth at most six.

The tree is chosen before future draws; every available current piece has a
successful actual Game response. The explicit target compares all ten U32
columns and the entire bag mask. Because all target masks are zero, legal paths
consume exactly the six remaining pieces: **all 720 permutations** of O/I/S/Z/L/J.
The opening move is fixed before those draws. The law permits history-dependent
tree position and does not assert a globally stationary policy.

The target is a subset of the same 730-state candidate C. Membership does not
provide any second-bag continuation. The laws establish neither the other six
initial pieces, closure, infinite play nor formal Rust correspondence. This is
a second accepted T-first placement alongside T27; all-seven coverage is unchanged.

## Evidence and proof structure

[FIRST-BAG-FRONTIER.md](FIRST-BAG-FRONTIER.md) records the bounded mask search.
The original T24 DAG has 362 rows, 757 available-piece edges, 720 logical paths
and 41 distinct terminal states. Full acceptance independently checks the actual
initial action, every reachable row/order and complete successor, full-word SQL
membership in C, compiled exact Bend acceptance and both full leaf-removal and
wrong-bag controls. Rebinding the claimed opening to legal T25 rejects.

The public module constructs a `D.Program` directly using existing
`Proofs/ReturnDag.bend` edge/assembly helpers. Each of the 362 local programs
supplies literal validity, successful-play equality and an already constructed
child tree proof. The 41 terminal helpers supply Finish/check proofs. Available
edges retain exact line counts; absent pieces use dummy edges whose children
carry no gameplay obligation. Bag validity/refill prevents an all-unavailable
valid node. The final law calls the root program. It does not assert a specific
DAG representation or node count; those are separate data-binding evidence.

Two initial ground laws about the exact literal DAG also pass within the same
limits, but use nearly the full allowance. Renumbering that same graph and
sorting targets by frequency does not improve the observed check cost and is
retained as a rejected optimization. The direct compositional proof checks with
less CPU in these observations and uses more memory. No general performance
improvement or checker-limit increase is claimed.

| Ordinary proof entry | Wall / user / system seconds | Observed RSS bytes |
|---|---|---:|
| Original ground DAG | 8.79 / 9.58 / 0.30 | 259,014,656 |
| Reordered ground DAG | 8.89 / 9.70 / 0.30 | 259,424,256 |
| Compositional artifact | 7.77 / 8.59 / 0.28 | 364,134,400 |
| Final public compositional module | 7.97 / 8.67 / 0.30 | 365,838,336 |

Every entry uses the unchanged **ten-CPU-second / sixty-wall-second** wrapper.
These are ordinary checker results, not optional BendTT kernel verdicts.

A clean blind statement review inspects only the frozen claim and stripped
transitive definitions before the compositional proof. It confirms existential
online-tree semantics, the inhabited actual prefix, complete residual draws and
all finite/closure limitations. An earlier review accidentally exposed imported
`#` comments; that review is not counted as clean. Separate clean literal and
semantic reviews are preserved. No human semantic approval or kernel result is
inferred from those reviews.

`literal-audit.json` binds every public literal state, response, turn mask,
line count, child reference, leaf and law statement to the accepted binary,
actual transition extraction and frozen reviewed claim. Its first draft only
failed on trailing-newline handling; the corrected audit passes without changing
proof data. This is a source-binding audit, separate from the proof checker.

## Default gate and identities

`make check` checks both `PROOF.bend` and this module as separate ordinary entries,
with the same per-entry limits. The large fixture is not imported by the generic
entry, so unrelated mutations need not recheck it. `make test` also mutates the
opening column, one target board and the available root O response. Each control
first checks its unmodified mirror, then requires rejection at the corresponding
proof/helper. A helper failure is recorded as such rather than called a failure
at the final law.

Final `make test` passes in 317.08 observed wall seconds: 115 general laws,
29 example laws, 34 core and 78 specification/certificate mutations, and
26 negative controls. The report and full log are retained in `default-check/`.

| Artifact | SHA-256 |
|---|---|
| Original T24 certificate | `cdde1ca248745826b782592822b6826712dbe71129e485d48f79468ac05dfd41` |
| Frozen semantic claim | `0c6e1eace7bf63764257bb474d2b33cf8685ac1834ea83661a8682892ac1e1d0` |
| Public module | `1628f0b085af8e05dd0bf463383b53be20b5d3cd75fbbb7e5dbfe7bed35bf0fc` |
| Game.bend | `ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec` |

Retained ignored evidence is `artifacts/c-phase-eight-predecessors/`: `T24/`,
`T24-forged-opening/`, `response-checks/`, frozen review bundles,
`semantic-review.json`, all proof attempt logs, `literal-audit.json` and
`default-check/`. Generated binaries/databases/logs are not committed. The final 18,014-file
artifact manifest covers 2,187,195,174 bytes, SHA-256
`4d376dd3cbe84f960e2656a9fe2cc620080c2d7437fc4ac91178fd4bba3f8974`.

Game, generic proofs, native search, SQLite vendor and adapter remain unchanged.
All eighteen current vendor identities match the pinned local manifest; prior
native compatibility checks in [SQLITE.md](SQLITE.md) remain separate evidence.
No recopy, installation or backend replacement is needed. Native/kernel,
external lawcheck/statechart, GPU, root Cargo and root-main merge gates are not
run for this isolated proof addition. Kernel/backend correctness and Rust
correspondence remain open. PERFORMANCE and the root guide need no edit:
there is no Game optimization or shared workflow change. Relevant local workflow,
rule map, proof status and research docs are updated in this change.
