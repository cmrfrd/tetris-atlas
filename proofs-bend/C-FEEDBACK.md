# Board-specific prefix feedback and eight checked responses

This continues [C-MASK58.md](C-MASK58.md) toward the original online infinite-play
objective. The exact C candidate, target identities, Game and 730-program boundary
checkpoint are unchanged. C is still not certified safe.

## Capture checked missing responses

The restricted initial-prefix producer now retains candidate four-piece states
from a two-drop parent when a particular third draw has no move into the frozen
four-piece bank. It records full 44-byte child/parent states, the actual three-move
prefix and the observed piece. Captures are offline search requests, not new
strategy choices or losing facts. Earlier choices may be incompatible across
future draws until a complete online root is accepted.

Each query keeps at most **256 distinct captures** in a separate disk SQL table.
Across all seven initial pieces this retains 1,792 rows, **1,761 distinct states**
and **111 parent/current-piece groups**. There are 24,235 dropped capture offers
at the caps; these are offers, not a count of distinct omitted states. Capture
coverage is incomplete, and none of those omissions is a negative game fact.

The instrumented search matches the old baseline exactly on status, reason,
Game calls, bank hits/lookups, memo entries/evictions, supported choices and
generated spool bytes. Both use **68,057 calls**. The known positive also emits
the same complete certificate bytes and passes full acceptance. Work/row caps
remain UNKNOWN.

A separate checker replays every retained three-drop witness from actual init,
checks the parent after the second drop and the full child state, and confirms
the child misses the identified bank. For each represented parent/piece it
independently checks all forty actual placements for absence of a bank hit.
These 9,816 calls check every retained capture/group, not every possible missing
prefix branch. A forged parent rejects even after hashes are rebound. Foreign
SQL IO remains outside every pure proof closure.

## Search candidate placements and accept complete suffixes

The frozen selection tries at most two score-ordered states per captured group.
Sixteen previously requested states are skipped as a heuristic, without treating
their old UNKNOWNs as losses. It selects 215 distinct requests across 111 groups;
209 run and six queued alternatives are skipped only after a group candidate
passes full acceptance. Already running attempts are retained.

The batch uses **131,070,117 Game calls** in 60.64 seconds overall, with at most
four Game workers including sequential acceptance inside those worker slots.
**Eight complete four-piece continuations pass** actual-init prefix binding,
all 24 future orders, exact C SQL membership, canonical compiled Bend acceptance
and both full removal/wrong-bag rejection controls. They satisfy eight observed
parent/draw responses, not all draws from those parents. A known partial-bag
positive also passes full acceptance before discovery.

The other **201 attempted roots remain UNKNOWN**, none hitting the one-million-
call setting. Six skipped alternatives also remain UNKNOWN. This is not complete
existential response coverage for all captured states or any unrestricted losing
claim. Observed query times are 0.07–1.58 seconds and command maximum RSS is
78.14–116.44 MiB.

The accepted tables have 164 distinct complete states, with 110 outside fixed U4,
possibly overlapping other extensions. No earlier corpus exclusion transfers to
this enlarged union without fresh complete all-move checking.

## Checked bank extension and actual feedback

A separate positive-only bank grows from 884 to **892 source tables**, adding
**112 facts**, for **8,677 exact state facts**. All 35 four-piece masks remain
represented. The independent complete eligibility/index checker replays
**3,958,653 selected Game edges** over 2,162,717 reachable source rows. It finds
18,662 eligible physical rows and 109 eligible source roots and checks complete
forward/reverse index equality. Its command maximum RSS is 140.13 MiB.
Database SHA-256:
`067b612d785a3ce402b8c760e38cb2b0cb8598058abf2b4661f6d951f003739c`.
This adds partial-bag hints, not READY boundary programs or a closed policy.

Fresh restricted initial-prefix searches with this bank still produce no accepted
initial response: all seven terminate UNKNOWN without hitting their ceilings,
using **68,095 calls**. No complete initial root can be composed. Observed baseline
query times are 0.09–0.10 seconds and maximum RSS is 67.09–76.11 MiB. These
producer failures are not independently certified cut exclusions.

A matched capture run has equal inputs except the capture setting and matches
all baseline decisions/counters/spool bytes. Complete retained capture checking
again passes in 9,816 calls, as does a freshly rebound forged-parent control.
The new sample still has 1,761 states in 111 groups, but exactly **eight old groups
disappear—the eight accepted responses**. Each is replaced by a different
unsupported draw at that same parent. There are 1,625 retained and 136 new request
states. This is direct finite feedback from accepted continuations; none of the
newly exposed responses is accepted yet.

`artifacts/c-capture-feedback/advanced-groups.json` freezes those eight partially
covered parents and all 136 retained next candidates; 131 have not previously
been requested. The next step is to prioritize these next draws and try further
candidate placements until a complete continuation is accepted or the bounded
request remains UNKNOWN. A parent still needs responses for every permitted
current piece, followed by full online root acceptance and C policy closure.

## Resource and proof limits

The usual ceiling remains sixteen million Game calls / fifty wall seconds per
discovery unit. Suffix attempts use the smaller one-million-call setting and
prefix attempts four million. At most four Game workers run total. Existing
memo and combined-positive-row caps remain 32,768 and 65,536. Capture state uses
its own eight-MiB SQL cache, zero mmap and 256-row cap; other SQL connections keep
their existing cache/no-mmap settings. These data limits and command observations
are not hard or aggregate memory proofs. Capture query RSS is 67.42–73.61 MiB
before extension and 67.36–72.36 MiB afterward. Equal decisions/certificates are
correctness controls, not a universal speedup claim.

Game, public Bend laws/proofs, pins and native SQLite/vendor are unchanged.
Ordinary 114-law/default and native regressions are not repeated. Kernel,
external/GPU/root workspace/merge and formal Rust/host/codec/backend/hard-memory
gates remain open or unrun. Original attempts, banks, captured prefixes and the
boundary checkpoint are preserved. Safe closure, universal initial entry and
infinite play remain unproved.

| Local stage | Audit SHA-256 | Manifest: files / bytes / SHA-256 |
|---|---|---|
| `c-prefix-feedback` | `abf2ca9415fcc9d7c6aa0ce3ed6004df31cd281623c46bf9199014107cb4cc99` | 83 / 2,107,574 / `a246596ecab0b8e1423d3e3a0da8dbfee955544543b35b3c514009728b247286` |
| `c-capture-suffixes` | `98da94cec9197f3b2568c718661be40f7388e2a2195afda026b0f712a0b75592` | 994 / 1,915,693 / `8330946fd2c3994510a1a1bf3e94ca4a80ac9d50944bfe27f47c8662fc74dbde` |
| `c-capture-bank` | `6131af2be5ddb6d8caf60c77c37ebf18f014c42e4409f6648fab294628da73a0` | 10 / 2,067,079 / `f8bee89990338ef05e149b2bb2505568ba4f225ba045de072663c20e43b54f45` |
| `c-capture-cut` | `7198bfe473c9cd1d864e8724fe24080d3ed8aa1b944afaab3dc708d285a6d000` | 64 / 109,810 / `4cf2a103586b3915cb5bcf147b79131af8cc23dc11d0e59cb2e0b8de477ca29b` |
| `c-capture-feedback` | `0a443630078480a6b51bdcbedf77d5886925e8eca0541478de374509e893f0e5` | 85 / 2,275,557 / `0b7d3967667e599a86c05f4cd64de6299cbbca384c47da4c9cf1085814223c81` |
