# Exact external-memory target and one new continuation

A previously pending phase-eight board now has a checked online seven-piece
return into a frozen **986,580-state candidate family**. Every one of the
5,040 next-bag orders succeeds, with 1,427 distinct endpoints already in the
old worklist. A separate continuation checkpoint advances to **700 READY /
984,724 NEEDS**, adding no states. The family remains uncertified safe and its
selected programs still have no nonempty closed subset.

The new root is `00010101010100010101`: one occupied bottom row except columns
0 and 6, exhausted bag, eight occupied cells. Its 3,924-row certificate fixes
each response before later draws. No future ordering, hold or lookahead selects
an earlier move. Intermediate play uses the unchanged twenty-row Game; the
eight-row bound describes target membership only.

## Freeze a larger family without materializing it in RAM

The exact family is the union of all 985,424 discovered states in
[BANK-CLOSURE.md](BANK-CLOSURE.md)'s checkpoint and the 1,638 initial
continuation starts in [ENTRY-REPAIR.md](ENTRY-REPAIR.md). The latter add 1,156
keys. At freeze time, 1,855 roots have checked finite programs and 984,725 lack
continuations. Every selected old program's complete endpoints lie in this
union. This does not establish closure at the unresolved states.

`artifacts/external-exact-return/target.sqlite` has 986,580 exact keys in
17,391,616 bytes, SHA-256
`c8357b306b3fe6c313d6747b311333370e8131b7aa854269c6f2fcf9f76de2d2`.
Its descriptor is SHA-256
`7350d858f97593551c37d65ecfb51e6a61d50d33b7971c82a8d425d0d34eb4ac`.
SQL set comparisons in both directions verify the exact source union. An
initial comparison used incorrect SQL compound-expression grouping and failed;
its source/log/database remain preserved. Correct grouping passes without
changing the intended set or game rules.

Lookup uses Bun 1.3.9's built-in SQLite, with a read-only connection, eight-MiB
page cache and memory mapping disabled. No dependency is installed. Before
constructing a ten-byte key, it checks exactly eleven full state words, actual
bag zero and every column an integer in 0..255. Overflow, partial/fresh bags,
wrong width and malformed words reject before narrowing. The ten bytes retain
all column bits within this exhausted/height-eight domain. Internal game and
memo states keep all ten U32 columns, actual bag and rank; no partial-bag codec
or clipping is introduced.

All 986,580 stored members pass lookup. Controls reject valid-domain nonmembers,
full rows, bag changes, overflow/truncation aliases, negative/fractional/large
columns and wrong width. Writes reject and the database hash stays unchanged.
Complete inclusion of the old 1,855-state target is checked, permitting reuse
of its positive facts and its compiled-Bend-accepted actual-init first-bag entry.
The old and new target identities are kept separate. No negative cache transfers.
These are finite implementation checks, not a universal host codec theorem.

## Bounded pilot across all five phases

Ten pending roots, two per cell phase, use four workers, sixteen million Game
transitions, 32,768 FIFO memo entries, 65,536 total positive rows including the
bounded imported bank, eight-MiB JSON and sixty wall seconds per query. Search
does not memoize terminal states. Rank-one membership is looked up once per
candidate, without a second SQL query during recursion. Output/free-space
thresholds are pre-query guards, not hard aggregate resource bounds.

Three controls precede discovery: known empty-root reuse, an actual one-piece
SQL-target return, and a one-transition UNKNOWN from empty with hints disabled.
The last control requires progress even though empty already belongs to the
target. All thirteen resource guards pass.

One pending root completes after **3,294,240 Game transitions / 2,000,961 SQL
queries**, in 43.18 observed seconds, with zero imported-positive hits. Nine
pending jobs end UNKNOWN with exit -9 at the sixty-second cap. Their final
transition counts are unavailable; they are not counted as sixteen-million-
transition completions or losing states. Retained binary suffixes have no
complete emitted root matching their requests; their partial rows remain
unaccepted. The entire pilot takes 180.66 observed seconds.

## Complete leaf checking with a small Atlas

The winning graph passes separate actual all-row/all-order replay: 3,924 rows,
6,921 selected edges, 1,913 physical terminal edges and 5,040 logical orders.
Every stored row is root-reachable. A small explicit Atlas contains exactly
its 1,427 actual distinct leaves. Independent Python SQLite code checks every
complete leaf word against the frozen family, without using the producer's
lookup module.

The unchanged canonical compiled Bend checker accepts the entire graph against
this exact leaf Atlas. Full calls reject removing an actual leaf and forging
all target bags. Finite leaf inclusion supplies the connection to the larger
SQL family; no million-state Atlas value is constructed. The two-positive
validation, including the one-piece control, takes 91.31 observed seconds with
sixty-wall limits per component. This is computational acceptance, not a new
literal certificate theorem or BendTT kernel verdict.

The full program also passes the standard compiled Boundary checker, standard
streamed frontier/disk census and independent 5,040-order enumeration against
the existing strict height-eight/half-pressure target. All 1,427 census states
match the independently decoded leaves. The ordinary compiled model, player
quantifiers and checker limits are unchanged.

The report identifies a host certificate export and lists actual producer
dependencies. Separate strict-target, standard Boundary, external membership
and leaf-Atlas receipts supply that
evidence in the accepted `program.json`. Consumers must inspect those receipts
instead of imposing the old native-producer source-header assumption.

## One monotone installation, with original evidence preserved

`artifacts/external-exact-return/checkpoint/work.sqlite`, SHA-256
`b62aeb74494eadd40a924dbf675925e31a442719a4e31e5a91460abf34a2f489`,
is an isolated copy of the old checkpoint. Only the new root changes NEEDS to
READY and receives the checked program. All 1,427 seven-placement edges are new
at that parent, but every child was already represented. Totals are 985,424
states, **700 programs / 616,062 edges / zero new states**. One checked attempt
is appended; every old state/geometry/entry flag, program, edge and attempt is
preserved. The old database and complete 25,401,600-pair initial entry keep
their exact hashes.

The frozen SQL target remains byte-identical; its known-root labels describe
the freeze, not a mutable coverage counter. The new checkpoint records the
additional continuation separately. Phase-eight coverage becomes 527 READY /
10,694 NEEDS; all other phase counts are unchanged.

Every selected program still has an actual endpoint outside the 700 supported
roots. Concrete exit witnesses eliminate all 700 in one closure round. This
negative concerns those selected choices only; it does not exclude any state
or refute different responses. Initial entry into the larger candidate family
is checked, but complete safe-family closure and infinite play remain open.

## Evidence and gates

Private sources, both target builds, membership tests, original UNKNOWNs,
complete candidate checks, standard receipts, new checkpoint, closure witnesses
and final audit live under ignored `artifacts/external-exact-return/`. The audit
reconstructs set equality, entry inclusion, certificate bytes, leaf membership,
monotone installation and all source identities. Public Game/proof/native
sources and pins are unchanged from `59374db0`.

Fresh native integration passes; prior ordinary 114-law evidence applies without
a rerun. Ordinary limits remain ten CPU / sixty wall seconds. Optional BendTT
kernel, external lawcheck/statechart, GPU and root Cargo/merge gates remain
unrun. Formal Rust correspondence, host codec/SQL inclusion orchestration,
decoder/backend and search-completeness proofs remain open. No safe Atlas
witness or achieved infinite-play milestone is supplied.

The target build takes 20.49 observed seconds, all-member/guard/inclusion checks
1.01, monotone installation 8.58 and final audit 12.87. Fresh native integration
takes 47.85 seconds for its full suite. Largest completed timed-command RSS is
112,099,328 bytes (106.91 MiB), for the winning producer; killed jobs have no
completed RSS report. These are individual observations, not aggregate RAM,
hard bounds or controlled throughput comparisons.

The earlier successful audit is retained beside the final version, which also
rebinds every known-root metadata choice, request bytes, canonical engine/
checker identities and actual checkpoint row counts.
The 152-file manifest is SHA-256
`4dde4c08f87d68bcb2251944f09c25248f4e903cd1972200f86b4661a73146a1`.

[PHASE-REUSE.md](PHASE-REUSE.md) continues from this immutable checkpoint,
reusing exact checked subgames from the new program. It records the rejected
bounded membership cache, regional searches and their separate validation and
installation evidence. The target and historical results above remain fixed.

[BANK-FOLD.md](BANK-FOLD.md) further selects 21 checked partial components
within the original import cap. One more pending root obtains a fully checked
return into this same frozen target; a separate checkpoint has 710 programs.
Target membership still does not imply safe-family closure.

[CURRENT-PIECE.md](CURRENT-PIECE.md) reuses this same frozen target for eighteen
checked captured responses and three new complete root strategies. Exact leaf
inclusion and full canonical acceptance pass; the separate 713-program worklist
still has no nonempty selected closed subset.

[PHASE-SIX.md](PHASE-SIX.md) independently reconstructs a fixed-size negative
prefilter for this exact target; possible hits still require SQL. A measured
equal-certificate improvement and checked response recovery support one further
full continuation. The target stays frozen and uncertified safe.
