# Checked return from a pending initial-entry board

The board `01000001070703030303` now has a checked online seven-piece return
into the frozen external candidate B. A separate monotone checkpoint has
**726 READY / 984,698 NEEDS**, adding one complete program and 960 endpoint
edges, with no new worklist states. Twelve older selected programs reach this
newly supported root. The selected closed subset remains empty; infinite play
and guaranteed entry into a certified safe set remain open.

This continues [ENTRY-PREFIX.md](ENTRY-PREFIX.md). The new certificate settles
the finite return claim for full state `[1,0,0,1,7,7,3,3,3,3,0]`; all earlier
UNKNOWN search attempts retain their original status. The game remains fixed
20x10 hard drop, no hold/lookahead and every legal seven-bag ordering. Height
eight restricts endpoint membership, not intermediate Game transitions.

## Root-reachable hints and separate current-piece budgets

The first new hint index preserves all 725 old source IDs and appends the six
freshly accepted components from the previous stage. It contains 1,491,028 exact
44-byte states from 731 sources, adding 1,151 facts. Independent complete
source-row/reachability/union checks pass. Its four-MiB filter covers every
member; 10,000 differential cases include 22 false positives, always checked
with exact SQL. The index remains an untrusted discovery hint.

One query now addresses one specified current piece. It searches for a fixed
first move and a complete six-piece continuation from its actual successor,
without rediscovering earlier current-piece responses. A directly imported
source root is converted into a generated row with tagged external child refs,
then projected through the unchanged capped disk store. A known O control
reproduces its existing certificate bytes. One-call and one-row controls remain
UNKNOWN, with distinct work/positive-data exhaustion reasons.

Three workers query the pieces independently, retaining the existing sixteen-
million-call, fifty-wall-second, 32,768-memo and 65,536 combined-positive-row
caps. O/I/S/Z reuse takes 2/1/2/1 Game calls. L succeeds in 11,096,161 calls and
J in 13,294,159; T reaches sixteen million and remains UNKNOWN. Complete
independent first-action replay, every row and all 720 remaining orders, exact
SQL leaf admission, canonical compiled Bend leaf-Atlas acceptance and both
complete removed-leaf/wrong-bag controls pass for all six positive responses.
The newly found L/J components contain 415/348 rows and 81/67 distinct B leaves.
The seven response queries total 40,390,326 calls including the capped T query;
checking, controls and earlier discovery are separate work.

## Partition the unresolved T choice by its actual first placement

A second frozen hint index appends these accepted components without changing
old source IDs. It contains 1,491,595 full states from 737 sources, adding 567
facts. Complete independent structural checks and every-member filter checks
pass; 10,000 differential cases include 23 SQL-rejected false positives.

The forty actual T move codes partition into 34 distinct successful successor
states and six invalid placements. A heuristic orders the distinct states for
scheduling only. Three workers each explore a different fixed first move, with
the same per-query budgets. No exhausted branch is declared losing. A known O
fixed-move control reproduces its earlier bytes; one-call/one-row controls and
invalid move 40 reject or remain UNKNOWN as appropriate.

Nine T first placements are attempted in three waves. Codes 32, 10, 1, 0, 11,
31 and 21 each exhaust sixteen million calls. Codes **26 and 27** yield complete
responses after 1,260,729 and 6,207,323 calls. Both pass fresh actual first-action,
all-row/all-720-order, exact SQL and canonical compiled Bend checks, including
both full rejection controls. They contain 642/614 rows and 147/137 B leaves.
Twenty-five other distinct first placements are explicitly unattempted, since
an accepted response suffices for this existential choice. The nine attempts
total 119,468,052 search calls. No completeness or universal speedup claim is
inferred from the scheduler or its heuristic order.

The retained fixed-move producer can reproduce code 26 with a fresh output
folder from the worktree root:

```sh
bun --smol --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  artifacts/entry-t-response/search.mjs \
  artifacts/entry-t-response/inputs.json \
  artifacts/native-sql-bounded/delivery-checks/game.mjs \
  artifacts/fresh-t26-response 4 4 26
```

The final arguments are root ordinal, current-piece index and fixed move code.
The generated WIN report remains untrusted until complete acceptance. These
are retained local research sources, not a newly published Bend proof API.

## Complete seven-choice program and monotone installation

Composition selects the accepted T code-26 response and the other six accepted
components. Each current move is fixed before the next draw. Source/receipt
identities are checked, references relocated and exact state/rank duplicates
shared by the existing disk projection. The result has **3,390 rows / 6,194
selected edges** and covers every one of the **5,040** full-bag orders.

Fresh independent actual all-row/all-order replay checks the combined program.
All 960 distinct actual endpoints pass full-word domain guards and exact B SQL
membership. Full canonical compiled Bend acceptance passes against the exact
leaf Atlas; removing a leaf and forging its bag both reject. Standard Boundary
acceptance, strict-target enumeration and disk endpoint census also pass, with
equal complete endpoint sets. Component acceptance alone is not substituted for
these full-root checks.

Only then is the new root installed in a separate copy of the 725-program
checkpoint. All 985,424 old state records, geometry, entry flags, prior programs,
edges and attempts are preserved. Exactly 960 new parent/endpoint edges and
one accepted attempt are added, with no state growth or exclusion. The new
checkpoint has 651,291 edges. The former checkpoint, B and complete initial
entry retain their original hashes.

The final independent audit checks all receipt identities, installed endpoint
sets, state/program/attempt preservation and every fixed-policy exit witness.
All 726 selected roots are eliminated in the closure analysis, so no nonempty
closed subset of these particular selected programs is established. This does
not exclude alternative programs or unrestricted Tetris states.

The accepted table contributes 1,839 states outside the previously checked U3:
one bag-zero root already in B and **1,838 new intermediate states**. Their
counts by remaining-piece rank 6/5/4/3/2/1 are 5/33/119/342/676/663. The earlier
2,645,799-state U3 union B exclusion does not cover this extension. Fresh full
alternative coverage is required before making any larger-corpus closure claim.

## Evidence, limits and remaining work

Both stages retain immutable requests, sources, banks, caps, raw UNKNOWNs,
accepted components, full controls and audits under ignored
`artifacts/entry-response-search/` and `artifacts/entry-t-response/`.

| Identity | SHA-256 |
|---|---|
| Full combined report | `8ae034301860a00e546198d6e923505c68d10544b1cef5d4e4e131a19b682602` |
| Full fresh acceptance | `8b64863b2b5df9f5f2fb0e7e3599c931bf4ca0f51146a4764b63584f40942fa0` |
| New checkpoint database | `e3e479d8f47b5fec161faaa9c38d9985c397d381ab597c618aef1fd270450133` |
| Final independent audit | `89537609322c52657408090e4b4bec083cccd93636031d8c4beaeeccf8974b29` |

The largest completed measured command RSS is 178,896,896 bytes (170.61 MiB).
Configured row/memo/disk/SQL-cache bounds and collection checkpoints do not
establish a hard or aggregate process-memory bound. Every worker keeps its own
8 MiB SQLite cache, zero mmap and fixed SQL/filter identities. At most three
Game workers are used here; the project ceiling remains four. Search components
keep fifty-wall-second limits, full canonical checks sixty wall seconds, and
ordinary proof checks ten CPU / sixty wall seconds. No budget is silently raised.

Game, public laws/proofs, native adapters and pins remain unchanged from
`c1adddb6`. Prior ordinary 114-law/default and native regression evidence applies
without rerun. New evidence is finite compiled-Game/host certificate acceptance,
not new literal proof terms, a kernel verdict, formal Rust/host/file/decoder/
backend soundness or a survival theorem. No new dependency is installed; kernel,
external/GPU/root workspace/merge gates remain unrun. Root guidance, RULES,
SQLite and Game performance docs need no behavioral edit for this experiment.

The subsequent [ENTRY-CLOSURE.md](ENTRY-CLOSURE.md) completes this expansion
using all fifteen newly accepted component/full-root tables. Fresh complete
replay and ranked checking exclude every nonempty closed subset of the resulting
1,662,252-state corpus and its 2,648,106-state union with B. The old exclusion
was not transferred unchecked. This checkpoint is unchanged.

Further work can use these newly checked suffixes to repair further
pending roots in a separately frozen experiment. A nonempty certified closed
policy plus guaranteed entry from actual empty init, and the formal backend and
hard-memory obligations, remain necessary for the full objective.

| Retained stage | Files / bytes | Manifest SHA-256 |
|---|---:|---|
| `entry-response-search` | 133 / 98,781,255 | `077725ea9ebca8e5600f5c0b09b47761495dca38994337a305dcb05d5babdb33` |
| `entry-t-response` | 152 / 201,236,619 | `c5cdb19033de9e5457fa5fc670f67f25189411d14ecc7f418bb8f27a06d25105` |
