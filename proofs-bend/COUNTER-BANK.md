# Reused counter facts and a checked opening constraint

For the fixed 699-state target, an initial **O at R0 / column 8** cannot guarantee
a return by the end of the bag. The environment can draw **I** next: all seventeen
distinct legal I-placement successors have independently checked five-placement
counterstrategies. A final actual-Game check covers all forty I move codes and
composes those facts into a six-placement counterstrategy after the O move.
This applies to that exact target and horizon. It does not classify the empty
board losing, refute other O placements, or establish anything about infinite
play. Subsequent unrestricted full-bag searches remain **UNKNOWN**.

## Completed rows from an unfinished search

[EARLIER-RETURN.md](EARLIER-RETURN.md)'s unhinted full-bag query stopped at its
transition budget with root zero and UNKNOWN. Its stream nevertheless contains
399,912 completed negative rows: each chooses one legal environment draw and
has already finalized all forty player-response obligations. The unfinished
parent is never emitted as a completed row.

Fresh independent replay checks every row in 49 ranges / four workers:
15,996,480 actual move cases, 4.58 observed seconds. Full range coverage, row
bytes, target, source and whole-file identity are checked. The result explicitly
accepts **row facts only**; the original root remains UNKNOWN and no complete
counterstrategy for it is inferred. The existing range verifier and its
valid/invalid controls are unchanged.

Deduplication extracts 11,813 distinct facts of rank at least two: 11,440 at rank
two, 353 at rank three, nineteen at rank four and one at rank five. Each key
retains all eleven U32 state words and its remaining rank. No exhausted-board
ten-byte encoding is applied to partial-bag states. These are conditional facts
about returning to the exact target, not losing Tetris states.

The target remains SHA-256
`74023b9214abfe66d0d965c9ddaa2cd6c4bb0917a5291e1056dd44d4daa0b487`:
all 699 READY roots from the unchanged selected worklist. Those roots have finite
checked continuations; they are not certified safe.

## Parallel current-piece obligations

Actual Game replay starts with empty/exhausted bag, draws O and places R0 at
column 8, then draws I. Enumerating all forty I move codes yields 34 played
codes, grouped into seventeen exact successor states, and six invalid codes.
Grouping uses complete-state equality, including the remaining mask. Each
successor is searched for all five remaining draws online; no future full
permutation chooses an earlier response.

Four workers search all seventeen tasks with fixed bounds: sixteen million
`Game.play` calls, 32,768 evicting memo entries, 65,536 positive nodes, one million
counter rows and sixty wall seconds per query. At most 16,384 immutable row
facts are imported separately from the memo; the bank has 11,813. The earlier
thirty-row positive conditional program is also available as an exact hint.
Counter records stream to disk. Directory/free-space thresholds are checked
before queries; these are not hard aggregate memory or disk bounds.

Each output copies the accepted 399,912-row prefix without changing its IDs or
references, then appends newly completed rows. Imported facts refer to their
actual prefix rows. A known I-response root is therefore reused with zero new
search transitions. All other results are produced under the same bounds.
The run finishes in 82.90 observed seconds / 218,180,680 transition calls, with
seventeen candidate counterstrategies and no positive or UNKNOWN component.
Producer verdicts alone are not acceptance.

Independent preparation replays each explicit O/I prefix, directly compares
every inherited byte against the accepted source, checks exact root state/rank,
and binds the target and file hashes. Four replay workers then check **every
appended row**, including unused rows, in 681 disjoint ranges. The accepted
prefix is reused only through its complete earlier row checks and identical
bytes. New replay covers **5,454,470 rows / 218,178,800 move cases** in 98.91
observed seconds. All seventeen complete five-placement counterstrategies pass.

Controls accept the already checked inherited root and reject a changed
inherited row even after its file hash is recomputed, a mismatched actual I
response, and an attempted promotion of an unfinished root. No source file,
target member or historical attempt is excluded.

## Compose the actual I draw

`parent-counter.json` is a small external-reference proof package. It retains
the seventeen accepted counter-root identities and checks every actual I move
from columns `[0,0,0,0,0,0,0,0,3,3]`, mask 126. Each played response must match a
component's complete state and rank five; invalid responses do not advance play.
Thus I supplies a legal counter-draw against all possible placements after this
O opening. No new giant concatenated proof table is needed for the parent.

Actual replay also checks that placing this O from `Game.init()` (full bag) and
from empty/exhausted bag reaches the same parent state. It does not equate the
two input states or truncate their bag bits. Parent controls reject a missing
successor proof, wrong child rank and different opening O position.

The composed counterstrategy is checked host computational evidence using the
compiled pure Bend Game. It is not a new Bend proof term or kernel verdict.
It shows that any online one-bag return policy into this **specific** target
must avoid this O response when O is drawn first. Other placements, later
returns, larger targets and continued survival elsewhere remain open.

## Full-bag retry, memory and certificate cost

The accepted facts provide 12,100 distinct immutable negative search keys after
adding newly checked higher-rank rows and the composed parent. Two unrestricted
seven-placement searches start from empty/exhausted bag. One uses the existing
flat score; the other reverses columns for scoring only. The target, actual
state, piece identities and transition rules stay unchanged; no reflection
quotient is assumed. The flat lane uses the new opening fact and skips that
branch. Both lanes remain UNKNOWN at sixteen million transition calls each.

The largest observed timed-command RSS is 224,755,712 bytes (214.34 MiB), for
the mirrored full retry. Component production reaches 205.84 MiB; appended-row
replay reaches 96.44 MiB. These are individual command observations, not
aggregate four-worker memory, hard memory bounds or controlled throughput claims.

The physical evidence is substantial: the seventeen branch counter files total
2,597,630,488 bytes because each retains the same 84,781,344-byte prefix. There
are 1,156,347,640 bytes of newly appended records. Counting the shared prefix
once gives 5,854,382 logical rows. Reusing its verification saves replay, but
does not make the stored branch files compact. The separate parent references
the already checked components; it does not duplicate their tables again.

## Evidence and remaining obligation

`artifacts/compact-counter-bank/delivery-audit.json` rebinds exact inherited and
appended range bytes, complete coverage, bank facts, every branch root, all
forty parent responses, controls and retry settings. It passes in 10.10 observed
seconds. The 1,654-file manifest is SHA-256
`179e4c4298113f2d0ef5a23fa19c7e98578c9acc60100e90c9572c4afd9fb76a`.
All generated sources, counter files, receipts and raw logs stay under ignored
artifacts. The selected database and complete initial two-bag entry retain
their exact digests; no alternative is installed or state classified losing.

Native integration passes again. Public Game/proof/native sources and toolchain
are unchanged; the passing 114-law ordinary suite at `191f148a` still applies,
with unchanged ten-CPU/sixty-wall ordinary proof limits. Optional BendTT kernel,
external lawcheck/statechart and GPU gates remain unrun. Root Cargo/merge checks
are also unrun.
Formal Rust correspondence and decoder/backend obligations remain open.

At this checkpoint, other initial O responses or a different target/horizon
remain candidates. A certified closed safe family and guaranteed entry are
still required for infinite play.
The selected worklist remains 699 READY / 984,725 NEEDS; the preserved entry
still covers all 25,401,600 ordered initial bag pairs.

[SHARED-COUNTER.md](SHARED-COUNTER.md) later checks the left-edge O opening
independently and replaces repeated copied prefixes with one shared file and
separate append files. It records the exact storage saving, new reader controls
and unresolved full-bag retries. The historical evidence above is preserved.

[FIRST-BAG-OBSTRUCTION.md](FIRST-BAG-OBSTRUCTION.md) subsequently covers all
remaining O responses and refutes guaranteed first-bag entry into the exact
699-state target. A new target or later entry horizon is required; the earlier
UNKNOWN attempt records remain unchanged.
