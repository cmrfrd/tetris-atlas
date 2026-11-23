# Taller two-piece predecessors and all T24 terminal boards

All **41 terminal boards of the accepted T24 program** are now queried for all
seven possible next pieces against the enlarged two-piece hint bank. The 287
queries finish without a work, row or time cutoff. **Only the existing J12
response at `[0,0,0,0,3,7,7,7,15,7]` is accepted.** The other 286 responses remain
UNKNOWN for unrestricted C return. No board has complete seven-choice coverage;
safe closure and guaranteed entry from actual empty init remain open.

This increment completes the frozen two-piece input construction under existing
caps and tests its concrete effect. Its complete retained-input coverage is not an
inverse-completeness theorem about the canonical Game.

## Sparse exact row insertion

The 35,124 accepted taller one-piece states from
[BOUNDARY-RESPONSE-REPAIR.md](BOUNDARY-RESPONSE-REPAIR.md) are losslessly split
into seven mask-specific sources. All rows receive fresh full acceptance.
The next inverse layer permits parents and temporary placements through height
sixteen, with parent cell cap 38, retaining the eighteen-cell initial-boundary
search envelope. The Game itself remains twenty rows, with overflow preserved
until after clearing; these source bounds are discovery restrictions.

The worker inserts removed rows with exact shifts, caching expansions by the
full removal mask for each child. It avoids a dense table over all column/mask
combinations. There are at most 112 removal masks for the used geometry (60
when I is absent), with at most 111 cached expansions observed. An independent
coordinate reconstruction checks 524,288 cases: all eight-bit insertion inputs,
and all twelve-bit child words against every tetromino-span removal mask through
row fifteen. This finite control does not prove inverse enumeration complete.

Under frozen height-eight inputs and restrictions, the new worker reproduces
the old mask-three table, all raw offer fields and work counts exactly:
18,321 rows, 83,996 offers and 980,018 Game calls. Disabling the later bucket
extension reproduces that result again. Full U32 words and exact 44-byte state
keys are retained throughout; high columns are tested against bounds, not masked.

## Complete frozen input under unchanged caps

The first 21 mask commands yield checked positive outputs, but seven stop at
the 262,144-offer cap. Their positive rows remain valid; their missing output
stays UNKNOWN. The exact union adds 33,725 eligible states without replacing
any older fact or source identifier.

The seven capped masks are then each scanned in eight independent parent
buckets. Routing uses a SHA-256 prefix of the full parent state. SQL still uses
the entire key; sharing a hash bucket never identifies states. Both available
piece responses for any parent route to the same bucket, so complete AND groups
can be materialized locally without a cross-bucket policy choice.

All **56 commands finish without resource exhaustion**, retaining 4,545,071 offers and
306,297 complete parent groups. Every group is materialized and freshly accepted.
Independent checks cover exact parent routing, per-piece frozen child-input
accounting, source-child bindings, both directions of complete-group/emitted-root
equality, and preservation of **all 1,835,008 prior raw offers with identical
response fields**. Partial offers are not admitted positive facts.

Fourteen whole-mask sources that finish within their limits plus the 56 bucket sources form an exact
376,539-state two-piece family. A separate raw union agrees in both directions
with every known indexed two-piece positive under the stated phase-six,
cell-38 and height-sixteen predicates. This establishes known-positive coverage,
not coverage of all mathematically possible Tetris predecessors.

The final old-first index adds another 145,777 facts: **179,502 newly eligible
states in total**, reaching **2,072,086 facts / 1,700 sources**. Its catalog is
1,266,693 bytes. The same-target/current-bag checked negative bank has zero
overlap. The complete retained family reaches actual parent height fourteen;
initial reachability of arbitrary conditional parents is not asserted.

Discovery commands retain caps of sixteen million Game calls, fifty wall seconds with an
internal forty-second stop, 64 million geometric proposals, 262,144 offers,
65,536 combined generated/imported/partial/unused positive rows, eight source
FDs and eight-MiB SQL caches with no mmap and file temporary storage. At most
four actual Game workers run across discovery and acceptance. Bucketing repeats
geometry work; these results are not a parallel-scaling or speedup theorem.

All **84 retained tables / 926,815 physical rows / 943 complete ranges** pass
fresh actual Game replay, per-root compiled exact Bend acceptance, both full
leaf controls, exact terminal SQL membership and raw index reconstruction.
Repeated dependencies and split source copies are included in physical counts.
Source discovery uses 73,130,343 Game calls; independent raw replay uses
2,743,306 calls, with a 6,783,987 canonical-call upper bound.

## Concrete next-bag coverage

A first seven-query pilot on the single known boundary still finds only J12.
The final cohort includes all 41 literal terminal states from T24's independently
accepted all-order replay: thirteen eight-cell and twenty-eight eighteen-cell
boards, all with height at most four. Their next-bag endpoint cell phase is six;
the new family leaves first-bag phase-eight membership unchanged.

Each query uses all forty canonical actions at visited states, an evicting
32,768-entry memo, a four-million discovery-call allowance, the same combined
positive-row cap and a two-piece suffix cut. The final cohort uses
**766,777,172 discovery Game calls** and takes 300.77 observed cohort seconds.
The largest query uses 3,762,588 calls. These are completed fixed-cut searches;
their misses remain UNKNOWN for other C-return programs or longer horizons.

The four-MiB static filter is separately rebuilt for each immutable index.
Independent Python coverage checks every final indexed member and 10,000
differential cases (56 false positives), retaining full-key SQL after possible
hits. Fresh complete concrete-boundary origin, all-720-order actual replay,
singleton C membership, compiled Bend acceptance and both leaf controls pass
for J12 again; its 63-row bytes reproduce the existing literal proof source.

Controls also pass for one-call UNKNOWN, one-row UNKNOWN with an unused charged
import, invalid-height rejection before output, a valid taller two-response
mirror and rejection of its rebound missing available edge. A separate routing
gate accepts the real parent bucket and rejects rebound wrong-bucket metadata;
that gate alone is not full source acceptance. Query RSS spans
65,044,480–156,450,816 bytes. Configured resources and component observations
do not establish hard or aggregate memory bounds.

## Evidence and remaining obligation

Ignored `artifacts/c-tall-two-piece/` retains source variants, frozen catalogs,
all source/query receipts, both exact index unions, routing/family/filter checks,
controls and rejected audit drafts. The first bucket-audit draft assumed every
mask used 112 removal masks; the corrected piece-specific count is 60 or 112.
The first family-audit draft miscounted its expected total by four; the corrected
audit derives the total from actual source rows and independently checks exact
index equality. Failed logs and partial audit databases remain preserved. No
Game, witness or checker contract is weakened to correct either host audit.

The final audit SHA-256 is
`36ca8169594dc291895d667cef1e5c5f1f9c14e41bf0d8206e6526e3d097bbb3`.
The final database SHA-256 is
`7ccdfacd8ad3279263bc00155d299ec508382164bcfc51f5718dcb2c731102f0`;
its catalog SHA-256 is
`662ddb6c2cb7d67b22cd55d16145fc3f730aad7fda284b0f80aa01b67e08bb14`.
Game, public proofs/laws, ordinary/runtime checkers, vendor/adapter, toolchain,
C and the selected old checkpoint remain unchanged from `ffc82ec6`.
The earlier default-suite pass applies to unchanged public code; default,
kernel/external/native/JS-Wasm/GPU/root Cargo/merge gates are not rerun here.
No new ordinary law or backend/correspondence theorem is claimed.

This two-piece basis does not supply continuing all-seven responses at any T24
terminal board. More higher-level predecessors built solely from the same
basis would mostly reschedule the already exhausted fixed-cut work. The next
evidence must address the unrestricted gap: independently checked obstructions,
inverse-completeness/height reasoning, a separately identified strategy or target
family, or longer-horizon entry. The full safe-set and empty-init goal remains
active; conditional state counts do not establish it.

[REFLECTION-TARGET.md](REFLECTION-TARGET.md) subsequently tests a separately
identified union of C and its reflections, with freshly accepted reflected and
mixed-piece sources. It preserves this original target, bank, checkpoint and
all UNKNOWNs. Those larger-target results do not turn the current fixed-cut
misses into unrestricted negatives or certify either target as safe.
