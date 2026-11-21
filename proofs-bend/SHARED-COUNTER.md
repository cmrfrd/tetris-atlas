# Shared counter files and the other edge opening

An independent search and replay now rules out **O at R0 / column 0** for a
guaranteed one-bag return to the fixed 699-state target. As with column 8 in
[COUNTER-BANK.md](COUNTER-BANK.md), the environment can draw I next and defeat
every I placement for this target. The new result uses actual left-edge
transitions; no reflection of the board, pieces or target is assumed.

Both tested edge responses must therefore be avoided by any one-bag return
policy into this exact target when O is first. This checkpoint leaves middle
placements open; [FIRST-BAG-OBSTRUCTION.md](FIRST-BAG-OBSTRUCTION.md) subsequently
checks all of them and refutes the whole first-bag target claim. Other targets,
longer returns and infinite play remain open. The target contains supported
finite-return roots, not certified safe states. Both unrestricted full-bag
retries remain **UNKNOWN**.

## One logical table, two physical files

The prior experiment copied the same 399,912-row accepted prefix into every
branch output. The new private producer references that immutable prefix and
writes only new 212-byte records into its branch file. The record contents,
complete eleven-word state, rank, chosen environment piece and forty response
references are unchanged. No column or partial-bag bits are narrowed.

Let N be the accepted prefix length. Logical IDs keep their original meaning:

| Logical record | Physical file | Byte offset |
|---|---|---:|
| 1 through N | Shared accepted prefix | `(id - 1) * 212` |
| N + 1 onward | Branch append file | `(id - N - 1) * 212` |

The descriptor binds both file hashes/counts, their total logical length and
the root. Preparation checks the accepted prefix identity, actual file sizes,
both hashes, the root's exact state/rank and the actual forced placement prefix.
The reader resolves older references across either file. It keeps at most 4,096
child-state headers and reads 256-record blocks. Complete coverage of every new
record, combined with the earlier accepted prefix, supplies the same finite
postorder induction. This is a host file-layout change, not a new Bend encoding
theorem or a proved decoder/backend bridge.

The prefix remains the 84,781,344-byte file whose original whole-query root is
UNKNOWN. Only its independently accepted completed row facts are reused. Its
file hash, complete earlier acceptance and target namespace are required; an
unfinished root is never promoted to a complete counterstrategy.

## Actual left-edge current-piece tasks

Starting with empty/exhausted bag, actual Game draws O and places R0 at column
0, then draws I. All forty I move codes give seventeen distinct played states
(34 codes) and six invalid codes. Each complete successor, including its bag,
is searched online for all five remaining draws. Future permutations never
choose an earlier move.

Four workers retain the earlier limits: sixteen million transition calls,
32,768 evicting memo entries, at most 16,384 imported exact facts, 65,536 positive
nodes, one million total logical counter records and sixty wall seconds per
query. The imported prefix occupies 399,912 logical IDs, so at most 600,088 new
records can be appended. Directory/free-space thresholds are checked before
queries; they are not hard aggregate memory/disk bounds.

All seventeen producer counterstrategies finish within those bounds: 234,344,400
transition calls in 125.80 observed seconds. Fresh independent prefix and
shared-file preparation pass. Four replay workers check **5,858,506 new records
/ 234,340,240 actual move cases**, covering every appended record in 731 disjoint
ranges, in 127.27 observed seconds. All seventeen complete components pass.
Each counter node chooses one legal environment draw and checks every player
response, preserving the adversarial quantifiers.

This left-edge batch has zero imported-negative or positive-hint hits and no
production response references into the shared prefix. Its negative search work
is fresh. A separate valid control explicitly references older records in the
shared file and passes, exercising that reader path. It is not counted as a
reachable left-edge query root.

The controls also reject a self-reference, missing response, false refutation
of the previously checked winning one-piece control, wrong opening edge,
unfinished root and wrong shared-prefix identity. A valid forced-prefix input
passes preparation. Preparation alone is never a complete replay verdict.

## Compose the I draw and retry the whole bag

The parent check covers every I move from columns
`[3,3,0,0,0,0,0,0,0,0]`, mask 126. Each played response must match one accepted
rank-five component exactly. Thus I is a legal counter-draw after this opening
for returning to the target by the end of the bag. Actual replay checks the
same parent from both `Game.init()` and empty/exhausted bag. Missing-component,
wrong-child-rank and wrong-opening-position controls reject.

This is host computational counterstrategy evidence using the compiled pure
Bend Game. It does not classify the empty board losing, refute survival outside
the target, or supply a new Bend proof term/kernel verdict. The target remains
SHA-256 `74023b9214abfe66d0d965c9ddaa2cd6c4bb0917a5291e1056dd44d4daa0b487`.

The two checked edge constraints join the existing facts in a 12,101-key search
packet. Fresh unrestricted seven-placement flat and reversed-score retries both
exhaust sixteen million transitions at UNKNOWN. The flat retry uses both edge
facts. Reversing the score order never reflects actual states or assumes a
symmetry of the target. No complete one-bag return program is established.

## Storage, resources and retained failures

The seventeen append files total **1,242,003,272 bytes**. Including the shared
prefix once gives 1,326,784,616 bytes, compared with 2,683,286,120 bytes for the
same new records with seventeen copied prefixes: **1,356,501,504 bytes saved**.
The existing historical counter files are preserved. This is exact storage
accounting for equivalent new records, not a timing or throughput comparison.

The largest observed timed-command RSS is 254,820,352 bytes (243.02 MiB), for a
component producer. Replay reaches 103,989,248 bytes (99.17 MiB). These are
individual observations, not aggregate four-worker RSS or hard memory bounds.

The first launch stopped at a duplicate JavaScript binding before any search
ran. Its source, seventeen launch results and logs are retained. The corrected
producer passes a syntax build before the successful run. The first successful
audit is retained alongside a final stronger audit that also rebinds the prior
right-edge result and its target namespace. None of these failures/refinements
changes Tetris rules, proof limits or state admission.

## Evidence and remaining work

`artifacts/compact-shared-counter/delivery-audit.json` rebinds both physical
files, every range/root, current-piece coverage, controls, edge facts and retry
settings. It passes in 6.02 observed seconds. The 1,726-file manifest is SHA-256
`733d81a3d2fc86bf54090cb4da072a1b307d85c90fa1461fd1e8685ff50867dc`.
All generated source, data and logs remain under ignored artifacts. The selected
699-program worklist and complete two-bag entry retain their exact digests.

Native integration passes again. Public Game/proof/native sources and toolchain
are unchanged; the passing 114-law ordinary suite at `191f148a` still applies
with unchanged ten-CPU/sixty-wall proof limits. Optional BendTT kernel, external
lawcheck/statechart and GPU gates remain unrun. Root Cargo/merge checks, formal
Rust correspondence and decoder/backend proofs also remain open.

With the subsequent complete opening obstruction, further discovery must use a
different supported target/horizon, then establish complete safe-family closure
and guaranteed entry. The worklist remains 699 READY / 984,725 NEEDS and the
preserved initial entry covers all 25,401,600 ordered bag pairs. Infinite play
is not established.
