# Complete finite entry into the uniform endpoint family

There is a computationally checked online strategy from actual empty/full-bag
init for every ordered pair of seven-bags, ending in the same height-eight /
half-deficit-twenty family used by the current closure research. It covers
**25,401,600 ordered bag pairs**, with no missing first-boundary continuation.
The resulting 879,134-board frontier is not certified closed. Infinite play and
M2/M3 remain open.

A later [checked repair](ENTRY-REPAIR.md) changes four initial ordered-pair
histories while preserving all-order entry and its target. Its separate frontier
has 879,133 states and 1,653,600 edges; the original policy/artifacts below remain
unchanged. Neither frontier is a closed safe set.

[HYBRID-TWO-BAG-ENTRY.md](HYBRID-TWO-BAG-ENTRY.md) records a separate,
smaller complete policy for the same endpoint family. Its repaired
frontier contains 574,209 distinct boards.

Earlier finite entries remain valid under their original targets. This result
connects a complete entry to the current endpoint contract: exhausted bag,
actual maximum height at most eight, and each fixed five-column half with at
most forty physical cells and deficit `5*max_height - cells <=20`.
All intermediate moves use the unchanged twenty-row game, canonical hard drop
and row clearing, no hold/lookahead, and actual bag consumption/refill.

## Selected online strategy and reuse

The existing height-three first-bag entry reaches 1,638 exact complete states
for all 5,040 orders. A new conversion explicitly starts at Game.init with bag
127, replays each of its seven current-piece shards and produces one exact
postorder DAG. Its actual endpoint/order histogram matches the original corpus.
The converted entry has 5,309 rows / 552,136 table bytes and passes the unchanged
canonical compiled pure Bend checker and current strict endpoint audit.

At an exhausted boundary, select the continuation by the actual eleven-word
state before the next bag is drawn. The continuation's moves are likewise fixed
responses to each current piece before later draws. No complete permutation
selects a program or an earlier response.

Screening the earlier 1,638-state general-height corpus finds 1,507 selected
legacy programs whose exported leaf sets meet the current contract. Exported
leaves are only screening hints. Every selected legacy prefix tree is then
actually replayed and converted, with all moves, initial words, header/footer,
5,040 leaves and their ordered binary digest checked. Exact structurally equal
nodes may share one postorder row; no approximate state quotient is assumed.
The 13,050,620 source decision rows become 4,292,549 DAG rows / 446,425,096 table
bytes. This is a node-count observation; the legacy JSONL encoding differs.

All 1,507 converted programs pass fresh canonical compiled Bend, independent
strict all-row actual Game replay, complete root-reachable extraction/census
and separate all-order actual-play endpoint enumeration. Legacy exhausted roots
retain bag zero rather than being silently replaced by init's bag 127.

The other 131 exported leaf sets do not meet the current contract. Their old
certificates remain valid evidence for their old targets, not negative Tetris
facts. Fresh native seven-placement / sixteen-million-tick searches accept a
current-contract continuation from every one of these 131 exact roots. These
positives receive the same canonical/strict replay and complete census checks;
fresh independent all-order enumeration is added during composition.

Canonical pure Bend also accepts the converted first-bag program against
**Atlas containing exactly all 1,638 selected continuation starts**. Removing a
reached target or replacing every target's exhausted bag with 127 rejects.
This explicit check uses the canonical linear membership predicate, not the
private hash-based search hint. The Atlas constructor alone asserts no safety
or closure of later endpoints.

## Exact composition and frontier

Every first-boundary endpoint has one checked matching continuation. Its
positive first-bag order weight is reproduced from actual replay. Thus summing
`weight * 5040` gives 25,401,600 ordered pairs without expanding that whole tree.
The independent component replays cover 8,260,560 order cases: one first-bag
entry plus all 1,638 distinct continuation roots.

`artifacts/entry-reuse/composition/frontier.sqlite`, SHA-256
`9f3c204f5f62f8109cec673e99e4f64bec1d2f64ad07623b2c20c7052f1f46e8`,
contains 879,134 distinct complete second-boundary states, 1,638 selected
continuations and 1,653,601 exact parent/endpoint/duration edges. Its observed
size is 463,589,376 bytes. Every duration is seven; every second-boundary board
has exhausted bag, is normalized/admitted through successful actual play and
meets the current endpoint contract.

| Physical cells | Distinct second-boundary states |
|---|---:|
| 6 | 4,804 |
| 16 | 141,756 |
| 26 | 362,393 |
| 36 | 289,348 |
| 46 | 80,833 |

Independent delivery audit reconstructs the selected program bank, exact roots,
all component endpoint sets and the complete disk state/edge union. Both set
differences are empty. Every frontier state is reached through this online
composition from actual init. It checks all program/table/receipt identities,
phase progression, target bounds and the explicit Atlas receipt binding.

The 44-program partial policy in LOCAL-POLICY-REPAIR.md and every older worklist
remain unchanged. This is an alternative initial policy and separate frontier.
No second-boundary state matches a READY root in that 44-program checkpoint, so
its checked continuations are not automatically reused here. Subsequent closure
work must cover the reachable frontier and the later 4/2/0/8 cell phases; this
finite phase-six frontier is not a closed family.

## Bounds, controls and retained unsuccessful work

Four independent component pipelines use one bounded graph at a time, sixty
wall seconds per component command and eight MiB SQLite caches. Source trees
and converted tables have eight MiB caps. Bank admission has a two GiB output
cap and two GiB free-disk floor. The checked bank occupies 801,611,750 bytes;
its observed run is 400.86 seconds. Composition uses an eight MiB cache with
file-backed temporary storage, a two-million-state / 1.5 GiB database cap and
the same free-disk floor. The selected bank/composition runs hit none of their
caps. The explicit Atlas computation
is a separate compiled-runtime batch; its positive and two negative evaluations
have an approximately 102.48-second log-timestamp observation while other audit
work ran. No ordinary proof-checker limit changed. These are finite workload
observations, not isolated throughput results or hard whole-pipeline RSS bounds.
The previous 221 MiB observation belongs to its different specified workload.

Four converter controls reject a missing prefix decision, invalid move,
substituted starting bag and corrupted leaf export after updating descriptors
and source-report digests. Four composition controls reject a missing
continuation, substitution by another valid program, omitted edge and omitted
frontier state; database digests/counts are updated for the disk defects.
The two explicit Atlas controls reject too. Controls do not supply a universal
proof of the file decoders or transformers.

The initial reuse inventory overlaps 841 roots of the older 1,943-endpoint
pressure entry; 753 exported programs pass its preliminary leaf screen.
The full screening corpus supplies 1,507 hints, enlarged by four existing
checked roots for a private 1,511-state search target. Its bucket lookup compares
all eleven words; 535,432 compiled finite membership/bit-defect/raw controls
agree with an independent exact set. Both flat and original move-ordering
initial-entry queries exhaust sixty-four million ticks and remain UNKNOWN.
Those searches do not produce the selected entry or an impossibility result.
The complete selected entry uses the converted older policy plus the checked
131 fresh continuations instead. All new native searches use fresh power-sixteen caches,
eight MiB emitted caps, one native thread and GPU off.

Development diagnostics remain retained: a 1.8 MiB screened metadata file exceeds
a helper's one MiB metadata cap; its specific loader is corrected to a bounded
four MiB read. An independent audit started before the long compiled Atlas
receipt existed and stops on that missing dependency. A fresh delivery audit
passes after the receipt is available. Neither is a game counterexample or a
change to the game contract or ordinary proof-checker limits. No unfinished
attempt is promoted.

## Gates and remaining proof obligations

`make test-native-return` passes again. The two private producer source checks
pass at the unchanged ten CPU / sixty wall second ordinary-checker limits.
Public proof/game/native sources remain unchanged; the passing full ordinary
suite at `adf107ed` still applies: 108 public laws, 25 examples, 34 core / 62 spec
mutants and 24 negatives. Game.bend remains `167ef832`, SHA-256
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`.
The toolchain/dependencies are unchanged. Optional BendTT kernel, external
lawcheck/statechart, GPU and unrelated root Cargo/merge gates remain unrun.
Root/scoped guides, RULES and native/frontier guides were reviewed; existing
interfaces and workflows remain applicable.

Sources, exact starts, raw searches, converted certificates, receipts, audits,
rejection controls and manifests live under `artifacts/entry-reuse/`. This is
compiled-Bend/host computational evidence, not a new literal certificate theorem,
proved decoder/backend bridge, kernel verdict or formal Rust correspondence.
The remaining survival obligation is to certify non-losing closure for a set
containing this reachable frontier, or establish a different closed policy set
with guaranteed online entry. No such closed set is established here.

## Audited compact storage follow-up

[BOUNDARY-KEY.md](BOUNDARY-KEY.md) records six later ordinary codec laws and a
separate exact ten-byte-key copy of this complete frontier. All state/program
keys pass compiled Bend wire checks, and independent bidirectional SQL inverse
comparison preserves every row and field across all three tables. Four semantic
corruption controls reject. The copy is 152,580,096 bytes (67.09% smaller);
construction/audit process peaks are 45.70/66.56 MiB. The original database/hash,
programs and 44-program checkpoint remain unchanged. This storage follow-up
adds no continuation, closure or infinite-play claim. Full default/native gates
pass at codec commit `191f148a`: 114 public laws / 25 examples / 34 core and 72
spec mutants / 26 negatives; previously unrun optional/root gates remain unrun.

[COMPACT-CLOSURE.md](COMPACT-CLOSURE.md) records a later separate continuation
worklist preserving every state in this frontier: forty rechecked old programs
plus thirty-nine new positives, one queried UNKNOWN and 63,213 new third-boundary
states. These are partial continuations, not complete third-bag coverage or closure.
The follow-up adds 31 next-phase programs (110 READY total) while retaining the
queried UNKNOWN and all earlier states. Four checked conditional responses for
that root supply no complete root policy; the same document records the bounds.
