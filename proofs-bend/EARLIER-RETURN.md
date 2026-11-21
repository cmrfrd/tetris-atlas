# Earlier response search and streamed counterstrategies

The fixed 699-state target from [EXACT-TARGET.md](EXACT-TARGET.md) now has a
checked **four-placement conditional return covering all 24 remaining orders**.
There are also sixteen independently checked counterstrategies: fifteen for
four remaining placements after selected original O,I,S prefixes, and one for
five remaining placements after the original O,I responses from empty. The
latter requires changing at least one of those earlier responses if this exact
target is retained. Full-bag searches still remain **UNKNOWN**; neither result
establishes a safe family or infinite play.

## Fixed target and earlier-prefix experiment

The target remains exactly the 699 complete READY roots, SHA-256
`74023b9214abfe66d0d965c9ddaa2cd6c4bb0917a5291e1056dd44d4daa0b487`.
Every target bag is exhausted. These roots have checked finite continuations;
they are not certified safe. No target, board, bag or policy assumption is
weakened. The canonical twenty-row hard-drop Game remains byte-for-byte unchanged.

The first host search replays each of the earlier sixteen roots' original
responses to O,I,S, then searches all four remaining placements. At every state
the environment chooses a legal current piece; the player chooses a move before
any later draw. Complete future permutations never choose earlier moves.
The action domain contains all forty rotation/column codes; equal actual
successor states may share search work. Invalid placements and top-outs do not
supply a return. Non-prefix line clears remain available.

Each query allows at most 16,000,000 actual `Game.play` calls, 32,768 evicting
memo entries, 65,536 positive nodes, an 8 MiB final JSON and sixty wall seconds. Host
transition calls are different units from the native producer's work ticks.
Four workers find one candidate and fifteen untrusted negative results; the
negative results remain labelled UNKNOWN until separately certified. A FIFO
ring implementation replaces repeated scans for the oldest Map key. Source,
parameters and original results are retained rather than overwritten.

## Checked four-placement return from a particular empty-board prefix

Start with the **empty exhausted-bag board**, then use the original responses:
O at rotation zero / column 8, I at rotation zero / column 4, and S at rotation
zero / column 2. The resulting complete state has columns
`[0,0,1,3,3,1,1,1,3,3]` and remaining mask 120: Z,T,L,J.

A thirty-row online DAG returns to eight exact target states for all 24 legal
orders of those four pieces. Two producer variants supply separately checked
evidence for this conditional result. Independent prefix replay, canonical
compiled pure Bend explicit `Atlas` acceptance, all-row actual replay,
independently decoded all-order enumeration and matching disk census pass.
Removing a reached endpoint or changing the target bags makes the Atlas check
reject. The two accepted censuses have the same digest.

This removes the prior constraint on the fourth response, which had been fixed
to the original Z move. It does not establish entry for other first-three-piece
prefixes or a complete one-bag return from empty. The actual new-game state has
a full bag; the existing complete two-bag entry from that state is preserved.

## Complete counterstrategies after selected earlier responses

A second producer emits negative certificates to disk instead of retaining all
negative nodes in memory. A record has 53 U32 words / 212 bytes: ten columns,
the remaining bag, rank, one chosen environment piece and forty response
references. Its ID is its file position. Successful nonterminal responses refer
strictly to older records with the exact successor and one less rank. Invalid
and top-out outcomes have distinct markers. For the last placement the checker
computes the actual endpoint and checks nonmembership directly, avoiding a
separate stored terminal node for every response.

The producer has a 32,768-entry memo, at most 65,536 retained positive nodes and
one million streamed counter records (212,000,000 bytes), sixteen million
transition calls and sixty wall seconds per query. It does not memoize rank-zero
states. Directory/free-space thresholds are checked before queries; they are
not hard aggregate memory or disk bounds. Exhaustion leaves UNKNOWN.

Independent checking accepts fifteen four-placement counterstrategies after the
other original O,I,S prefixes. It also accepts a stronger five-placement
counterstrategy after the empty board's original O/I responses. That state is
`[0,0,0,0,1,1,1,1,3,3]` with mask 124. The counterstrategy's first draw is **Z**.
Its subsequent legal draws ensure that every legal choice of player placements
either loses or finishes the remaining bag outside this exact target.

The five-placement certificate has 345,027 records / 73,145,724 bytes, SHA-256
`a052db2620d0ef209cb00f9e6f2de0b18471f8eaf129c9df1c982d9f523261f5`.
It refutes any exact-target return policy that keeps those O/I responses when
the bag starts O,I. It does not refute different earlier placements, a different
target, continued survival elsewhere, or infinite play in Tetris.

All sixteen certificates are checked in 88 disjoint ranges of at most 8,192
records, using four workers. Each worker reads 256-record blocks and keeps at
most 4,096 child-state headers. Every row is checked, including unused rows;
all forty responses at its selected legal draw are replayed with actual Game.
Complete range coverage, segment bytes, whole-file hashes, actual original
prefixes and exact roots are rebound before accepting a global counterstrategy.
Strictly older references make the local checks a finite induction.

The checks cover **647,667 records / 25,906,680 actual move cases**, including
21,370,156 terminal move cases, in 8.15 observed seconds. A valid one-piece
nonmember row passes. A false terminal marker, forged bag, missing response and
false refutation of the previously accepted winning control reject. These are
host exhaustive counterstrategy certificates using the compiled Game, not new
Bend proof terms or kernel verdicts.

## Full-bag retry and memory correction

The checked partial-state facts are collected as exact search hints: sixteen
negative roots and the thirty positive DAG rows. They accelerate search only;
every new positive would still require complete canonical Atlas acceptance and
independent replay. No original state, attempt or program is excluded.

Four fresh seven-placement queries start from the lowest-cell phase-zero roots,
including empty, with no fixed prefix. The first hinted implementation caches
terminal states as well as interior states. Although the live memo has a fixed
entry count, allocation churn reaches a measured **2,460,270,592-byte** command
peak RSS. That implementation and its four UNKNOWN results are retained as
rejected resource evidence.

The replacement checks terminal target membership directly and memoizes only
interior states. Repeating the same four starts and transition budgets finishes
in 15.26 observed seconds; all four remain UNKNOWN after 64 million transition
calls in total. Its maximum timed-command RSS is **187,744,256 bytes (179.05
MiB)**. The counter replay's maximum is **97,861,632 bytes (93.33 MiB)**. These
are individual observations, not aggregate four-worker RSS, hard memory bounds
or controlled throughput claims. The earlier unhinted full-bag search is also
retained at UNKNOWN, with an incomplete counter stream; its rows are not counted
as an accepted global counterstrategy.

## Evidence and next obligation

`artifacts/compact-earlier-return/delivery-audit.json` rebinds all accepted
prefix/Atlas/census evidence and every counter range to actual source bytes.
It passes in 2.69 observed seconds and confirms that the selected production
database and repaired complete two-bag entry retain their exact digests. The
515-file manifest is SHA-256
`f1f8b5262dd9bb5eaececa83be9c3e847d879dc434ca6e69ea513ff4cf3b6708`.
Generated scripts, binaries, certificates, logs and rejected evidence stay under
ignored artifacts. No new conditional program is installed into the worklist.

Native integration passes again. Public Game/proof/native sources and toolchain
are unchanged; the passing 114-law ordinary suite at `191f148a` still applies,
with unchanged ten-CPU/sixty-wall ordinary proof limits. Optional BendTT kernel,
external lawcheck/statechart, GPU and root Cargo/merge checks remain unrun.
Formal Rust correspondence and decoder/backend obligations remain open.

The checked O/I counterstrategy identifies an earlier response combination that
a full-bag return to this target must avoid. Further search must change those
responses or find another target with checked continuations, then establish
complete policy closure and guaranteed entry. The selected 699-program graph
still has uncovered exits, 984,725 states remain pending, and the preserved
25,401,600-ordered-pair initial entry supplies no infinite-play theorem alone.

[COUNTER-BANK.md](COUNTER-BANK.md) later checks every completed row in the
unfinished stream as a conditional fact, while preserving its UNKNOWN root.
Seventeen freshly checked I-response counterstrategies compose into a stronger
constraint on the opening O placement. This adds no full-bag positive or closed
safe set, and preserves the finite scope of the results above.
