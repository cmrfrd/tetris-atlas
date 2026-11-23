# Shared final placements for a smaller two-bag frontier

[Hybrid two-bag entry](HYBRID-TWO-BAG-ENTRY.md) supplies a checked policy
through two bags. This experiment changes only selected final placements of
its second-bag programs. The objective is to reduce the number of exact
boundary obligations, keeping the endpoint family and the full two-bag
coverage. A smaller frontier still needs a continuing strategy.

## Freeze the exact choices

The same complete first-bag program reaches 930 exhausted starts. From the
930 selected second-bag graphs, the frozen scan takes every reachable
rank-one row, excluding unused physical rows. The 1,328,414 reachable
physical occurrences share 953,016 distinct complete states. Each state
has the sole available draw encoded by its bag mask. The same final action
can therefore be used at that exact state regardless of earlier history.

The target catalogue is exactly the prior repaired frontier of 574,209
complete exhausted states. Its 84 roots with checked third-bag
continuations are marked separately. Each of 233 scanner jobs evaluates
all forty canonical move codes by calling compiled Bend Game. Successful
successors must have bag zero and fit the guarded ten-byte endpoint key
before exact SQL lookup. Aliases share an offer only if their full boards
agree. The scan makes 38,120,640 placement calls and emits 1,362,775
eligible offers. Exactly 1,203 unique requests have an offer to a checked
third-bag continuation. Every request has at least one eligible offer.

A disk-backed selection pass prefers a checked continuation whenever one
is available. It then prefers already used targets, followed by global
incidence and deterministic tie breaks. A deletion pass removes a selected
target if every incident obligation still has another selected alternative
in its required continuation tier. Removing later targets cannot increase
any request's choice count. The pass shrinks the greedy set from 497,128
to 487,963 candidates. This selection is untrusted and makes no claim of a
globally minimum frontier.

Each scanner job has up to 4,096 requests and 163,840 placement calls.
Game processes run at most four at a time. Selection stores one byte per
request for its remaining choice count and bounded arrays indexed by the
frozen target list. Exact reverse incidences, requests and selected
moves are on disk. SQLite uses eight MiB page caches, mmap disabled and
file temporary storage. The data bounds do not establish whole-pipeline
resident memory limits.

## Recheck the selected policy

An independent byte audit checks all 930 rewritten tables. Exactly 235,129
move words change, each for the available draw in a reachable rank-one row.
All other words compare byte-for-byte, including the complete state,
bag, rank, program references and every earlier move. The original
checked first-bag graph and all 930 continuation starts are preserved.

All 930 revised graphs pass compiled Bend, independent all-row pressure
checking and separate actual replay of all 5,040 next-bag orders per
component. The four-worker verification cohort took 164.15 observed seconds.
The two-bag composition therefore still covers all **25,401,600 ordered
pairs**. Independent endpoint census matches the selected target set in
both directions. The output has **487,963 exact endpoints**, a reduction
of 86,246 from the repaired hybrid frontier and 391,171 from the original
strict frontier. It contains no board outside the repaired frontier.
The component-to-endpoint relation has 921,514 distinct edges.

## Count and extend known continuation coverage

A separate tally propagates path counts down the already checked DAGs,
then replays each final action in Game. It checks each component sums to
5,040 and binds its endpoint set to independent full-order replay. The
unchanged first-bag graph supplies the multiplicity for each exact
second-bag program start. Multiplying component counts by those
multiplicities accounts for all ordered bag pairs without generating
one record for each pair.

All 84 previously checked third-bag roots remain reachable. The number
of first-two-bag orders that reach one of these roots rises from 226,228
to 303,721. The selection gives priority to these roots at every
reachable final state with an eligible known continuation among the
frozen offers.

Twenty-five previously unresolved endpoints were selected by highest
ordered-pair weight, five from each represented physical cell count.
Each starts on the verified folded frontier. All 25 pass fresh compiled
Bend, actual pressure checks and independent replay of all 5,040 new
draw orders. Searches use the previously pinned pressure producer with
a sixteen-million-work cap, power-16 cache, eight MiB output cap and
fifty-second external cap per command.

After those checks there are **109 checked third-bag roots**, reached
by **562,829 ordered pairs** under the folded policy. This establishes
finite third-bag coverage on about 2.2 percent of the ordered pairs.
There are 487,854 second-bag roots still open for third-bag continuation.
Safe closure of the candidate family and universal entry into a closed
safe set remain open.

## Evidence and limits

The work is under `artifacts/terminal-frontier-fold/`. The exact new
frontier digest is
`be293590b092dac3a50bd7982c8167f8d270dc2fa713fd36557e9a6dc0c138ec`.
The scan took 210.17 observed seconds. Maximum per-command RSS was
106,905,600 bytes across the scanners and 84,213,760 bytes across the
compiled Bend component checks. Each worker verifies one bounded
graph at a time. These are measurements of individual commands.

The Game, maintained pure proof corpus, acceptance wrapper and build
targets match the preceding revision. The previous full Bend gate
covers those same sources. This turn runs the finite Game, Bend,
byte-audit, endpoint and weighted-continuation checks described above.
Optional BendTT, native/SQLite and root Rust gates were not rerun for
this isolated documentation and computation turn.


[BRIDGED-RENEWAL.md](BRIDGED-RENEWAL.md) installs a separately checked
J branch and extends the weighted third-bag coverage audit.
