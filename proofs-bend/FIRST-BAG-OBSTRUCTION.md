# Checked obstruction to the fixed first-bag target

No online policy can guarantee entry from the empty board into the exact
699-state target after one bag. The environment can start with O, then I;
every player response has a checked continuation counterstrategy for that
target. This is finite host computational evidence using the compiled pure
Bend Game, not a new Bend proof term or BendTT kernel verdict.

The target is `artifacts/compact-exact-return/target.json`, SHA-256
`74023b9214abfe66d0d965c9ddaa2cd6c4bb0917a5291e1056dd44d4daa0b487`.
Its 699 exhausted-bag states have checked finite continuations; they are not
certified safe. The result does not classify Tetris losing, refute later entry,
refute other targets, or establish infinite play.

## Alternating quantifiers and complete opening coverage

For every online player policy, there is a legal first-bag permutation starting
O,I that causes loss or ends outside this particular target. The remaining
five draws in the counterstrategy can depend on earlier placements. We do not
claim that one fixed remaining permutation defeats every policy or that an
offline player with lookahead cannot reach the target.

[COUNTER-BANK.md](COUNTER-BANK.md) and
[SHARED-COUNTER.md](SHARED-COUNTER.md) already checked O columns 8 and 0.
The new experiment independently handles columns 1 through 7. Actual Game draws
O from init, enumerates all forty rotation/column codes, and matches each played
successor to one of the nine checked parents. There are 36 played aliases and
four invalid codes. The exhausted-empty start is also checked against actual
full-bag init; they give the same post-draw obligations.

For each middle O column, the subsequent I draw has seventeen distinct complete
played states, represented by 34 codes, and six invalid codes. All 119 resulting
five-placement component obligations are independently accepted. Each counter
node chooses an available environment piece and checks every one of the forty
player move codes. Played children retain the exact ten columns, bag and one
smaller rank. References go strictly backward. Final played leaves must have
exhausted bags and lie outside the exact target. Invalid and top-out responses
have distinct encodings and are checked against actual Game outcomes.

The shared prefix and 212-byte record format from SHARED-COUNTER are unchanged.
All **41,010,958 new rows / 1,640,438,320 move cases** pass in 5,120 disjoint,
complete ranges, with four workers and at most 8,192 rows per range. The reader
retains a 4,096-header cache and reads 256-record blocks. The accepted shared
prefix supplies the earlier-row induction; its original unfinished root is
never promoted. Whole-file and range hashes bind replay to the exact bytes.

Seven actual I-parent compositions and one actual O-opening composition pass.
Controls reject a missing I component, wrong child rank, wrong O position,
missing middle parent and an attempted composition using only the two edges.

## Finite producer bounds and preserved failures

Four producers use the earlier limits: sixteen million Game transitions,
32,768 evicting memo entries with no terminal memo, at most 16,384 imported
exact negative facts, 65,536 positive nodes, one million logical counter rows
and sixty wall seconds per query. The shared prefix occupies 399,912 rows,
leaving at most 600,088 new rows per query. Output JSON is capped at eight MiB.
The ten-GiB directory and 2.5-GiB free-space thresholds are checked before
queries; they are not hard aggregate storage bounds. No proof limit changes.

The source run takes 743.10 observed seconds: 117 ordinary counterstrategy
reports and two UNKNOWN timeouts. All 119 resource guards pass. The two timed-out
files contain complete final root records with the requested exact state and
rank. Separate derived reports identify the original UNKNOWN result and emitted
bytes, retain `producerVerdict: UNKNOWN_TIMEOUT`, and report no invented
transition count. Those reports are only untrusted candidates. Full independent
replay accepts both, along with the other 117. Original timeout results remain
unchanged. Truncated-frame, wrong-start and wrong-rank recovery controls reject.

The first validation attempt times out while preparing component 86, before
semantic range replay. Its source, 85 completed preparations and failure log are
retained. The corrected controller streams physical SHA checks in Python before
and after replay; the Bun preparer still checks actual prefix/root transitions,
file sizes and identities. The semantic range reader is unchanged. Five fresh
preparation controls pass/reject as expected, including wrong actual/declared
opening, unfinished root promotion and wrong target namespace. The corrected
119-component replay takes 582.71 observed seconds, including preparation and
range/hash coordination. These timings are observations, not a controlled
throughput comparison.

The maximum observed producer command RSS is 281,903,104 bytes (268.84 MiB);
replay reaches 104,120,320 bytes (99.30 MiB). These are individual process
observations, not aggregate four-worker RSS or hard memory bounds.

## Lossless storage and replay restoration

The 119 raw suffixes total **8,694,323,096 bytes**. Deterministic level-one gzip
archives retain the same data in **481,185,519 bytes**. Raw and decompressed
SHA-256 values are checked before each owned raw copy is removed; an atomic
index records the exact original path, byte count, raw hash and archive hash.
Only this experiment's suffix copies are replaced. The common accepted prefix,
prior experiments and worklist/entry databases are unchanged.

During production, twenty already finished suffixes were temporarily archived
and then restored with exact byte/hash checks before validation. All twenty
restorations pass. Final archival takes 91.88 observed seconds. The first
certificate is restored again as an exact-path control and retained raw.

Existing Bun tools consume the original raw paths. From the worktree root:

```sh
python3 artifacts/compact-middle-counter/materialize.py 1   # one component
python3 artifacts/compact-middle-counter/materialize.py all # every raw suffix
```

Materialization verifies restored hashes and requires enough free space for the
requested raw data plus two GiB. The archives are storage representations, not
new trusted proof encodings. The final audit independently decompresses all
119 archives, rebinds every semantic range to its original bytes and checks
whole-file/root identities. Missing bytes or incomplete coverage cannot accept.

## Delivery, unchanged evidence and remaining obligation

Evidence lives under ignored `artifacts/compact-middle-counter/`: original and
recovered reports, both validation attempts, complete receipts, parent/opening
checks, archive/materialization controls, native gate, audit and manifest.
The delivery audit and manifest identify the exact final bytes.
The audit passes in 15.05 observed seconds. The 11,448-file manifest is SHA-256
`bddf1ac80ef92b8ad30ff1b6172e233e20a68bc6337bc3fd2d3979ed3408738f`.

The production worklist remains **699 READY / 984,725 NEEDS**; the selected
programs' largest closed subset remains empty. The repaired initial entry still
covers all **25,401,600 ordered bag pairs**. Database hashes remain respectively
`7bdbbc5a8357deaa60ded504ce3b570da70b25ca9294998fe484b89905f0bf85`
and `f7e4bcec366a34182262c1c1a6e1448bc1434b5fba560a0eef77f4a3388b00f3`.
No state is relabeled losing or excluded.

Game, public proof/native sources and pinned toolchain are unchanged from
`81509237`. Fresh `make -C proofs-bend test-native-return` passes. The previously
passing ordinary 114-law suite at `191f148a` applies to unchanged sources; it is
not rerun for these private experiments/documentation. Ordinary proof limits
remain ten CPU / sixty wall seconds. Optional BendTT kernel, external lawcheck/
statechart, GPU and root Cargo/merge gates remain unrun. Formal Rust
correspondence and file-decoder/backend proofs remain open.

Do not retry the same first-bag entry claim into these exact 699 states: it is
now refuted computationally, although older resource-limited attempts retain
their historical UNKNOWN statuses. Discovery must change the target or entry
horizon and still establish a universally closed family plus guaranteed entry.
A changed target needs a fresh negative-fact namespace; old counterstrategy
facts cannot be reused as negatives for a larger target. Earlier positives may
be reused only after their actual leaves satisfy the new target. The complete
infinite-play objective remains open.

[ENTRY-ROOT-UNION.md](ENTRY-ROOT-UNION.md) next checks a larger 1,855-state
target containing every existing first-bag continuation start. Actual entry
passes compiled Bend, but all recorded continuation policies still have exits;
the larger family is not certified safe either.
