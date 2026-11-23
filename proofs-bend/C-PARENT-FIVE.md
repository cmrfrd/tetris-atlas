# Two checked five-piece continuations after T then O

This continues [C-FEEDBACK.md](C-FEEDBACK.md) toward the original online
infinite-play objective. The exact 730-board C candidate, Game and selected
boundary checkpoint remain unchanged. C is still not certified safe.

## Advance the eight partial parents

The next frozen requests contain 136 candidates for eight newly exposed draws
at previously partly covered parents. Five previously requested roots are
skipped as a heuristic, without promoting their UNKNOWNs to losing facts.
All 131 fresh candidates are queued in score order per group, stopping queued
alternatives only after a complete accepted continuation. There are 107 actual
attempts: two pass, 105 remain UNKNOWN and 24 alternatives are skipped after
acceptance. None of the UNKNOWNs reaches its one-million-call cap.

The two accepted four-piece continuations cover all 24 remaining orders with
actual-init prefix binding, full row/order replay, exact SQL C membership,
canonical compiled Bend acceptance and both removal/wrong-bag rejection
controls. The batch uses 49,731,495 calls in 24.25 seconds with at most four Game
workers. Its accepted 39 states include 30 outside fixed U4, possibly overlapping
other extensions. Old corpus exclusions do not transfer unchecked.

The separately checked bank reaches 894 source tables / 8,707 facts. The new
responses belong to two parents after initial T move 27 followed by O at column
one or zero. Both parents have remaining mask 110: **I/S/Z/L/J**.

A complete actual interface scan checks the two-drop prefixes and all forty
moves for each of the five remaining pieces, using 404 calls. It finds three
already supported draws at one parent and two at the other. Five missing
parent/draw interfaces yield 153 fresh candidate states. Searches attempt 23:
five complete four-piece continuations pass, 18 remain UNKNOWN without reaching
the cap, and 130 queued alternatives are skipped after acceptance. These
4,482,196 calls take 2.78 seconds overall. Each success receives the same full
24-order/SQL/canonical controls. Their 86 stored rows contain 71 distinct states,
59 outside fixed U4, possibly overlapping previous extensions.

## Compose and check complete five-piece roots

The five new responses complete every permitted current-piece choice at both
parents. Each root commits one legal move for the observed current piece and
then follows its corresponding four-piece strategy. Future draws are not known
when that response is selected.

| Root columns, with remaining mask 110 | Actual initial prefix | Stored rows | Future orders | Distinct C endpoints |
|---|---|---:|---:|---:|
| `0,3,3,0,0,0,0,1,3,1` | T move 27, O move 1 | 80 | 120 | 9 |
| `3,3,0,0,0,0,0,1,3,1` | T move 27, O move 0 | 71 | 120 | 11 |

Move code is `10 * rotationIndex + column` in the canonical rotation order.
These alternatives cover the same 120 possible remaining piece orders from
different boards, not 240 distinct initial bag permutations.

Each final composition binds its five exact source tables, selected rows,
moves and receipt identities. Three/two children come from the base bank and
two/three from the new accepted responses respectively. Dependencies extending
beyond that base bank are explicit; its identity alone cannot justify them.
An intermediate no-op provenance assertion and fixed interface-count description
are corrected before the final exports. Older versions remain separate; full
acceptance and the final bank check are repeated for the corrected provenance.

Both final roots pass actual-init **two-drop** prefix replay, every stored row,
all **120** remaining orders, full-word exact SQL C admission, canonical compiled
Bend acceptance and both full leaf-removal/wrong-bag controls. A forged two-drop
prefix rejects after its input/request hashes are rebound. Final reports and
receipts are under `artifacts/c-parent-five/exports-03/`; the acceptance union is
`accepted-03.json`. These are finite compiled-Game/host witness checks, not new
literal or kernel-verified Bend proof terms.

## Bank and initial-entry status

The final positive bank includes five new four-piece and two five-piece sources,
reaching **901 source tables / 8,746 exact facts**. Use
`artifacts/c-parent-bank/inputs-final.json` and `checked-final/report.json`.
The independent complete checker replays **3,959,214 selected Game edges** over
2,162,993 reachable source rows and checks full eligibility/index equality. It
finds 18,938 eligible physical rows and 118 eligible source roots. SQL database
SHA-256:
`ef161475677e31418e40572706bb5d5f2ab70b1c24852c8bbd013efdcd5dcacb`.

Fresh restricted initial-prefix attempts still accept no complete first-piece
response. All seven terminate UNKNOWN without hitting their ceilings, using
68,478 calls. Their intermediate catalog references earlier accepted C5 exports
with byte-identical certificate tables; the corrected final catalog is separately
rechecked against the same exact SQL facts. Work/row UNKNOWN controls and the
known partial positive pass. No full initial root is composed or installed.

In particular, the T/O continuations do not supply responses to every possible
second draw after T, nor every possible initial piece. Next expand compatible
five-piece parents for other second draws, prioritizing the first unsupported
branch of the T response. Complete initial entry into C and certified closure of
a nonempty reachable C subset remain separate obligations for infinite play.
The old 730-program boundary checkpoint and selected policy remain unchanged.

## Resources and open gates

Game workers never exceed four total, including sequential acceptance in their
slots; the two composed-root acceptance jobs use two. Discovery keeps the usual
sixteen-million-call/fifty-wall ceiling, with one-million settings for suffix
queries and four million for prefix queries. Existing 32,768-entry memo,
65,536 combined-positive-row cap and eight-MiB/no-mmap SQL settings remain.
Advanced-query maximum RSS is 78.55–112.70 MiB; parent-draw queries measure
79.27–98.95 MiB. The final bank checker measures 138.02 MiB command maximum RSS.
These data bounds and observations do not prove hard or aggregate process memory.

Game, public Bend laws/proofs, pins and native SQLite/vendor are unchanged.
Ordinary 114-law/default and native regressions are not repeated; kernel,
external/GPU/root workspace/merge and formal Rust/host/codec/backend/hard-memory
gates remain open or unrun. Safe closure, universal initial entry and infinite
play remain unproved.

| Local stage | Audit SHA-256 | Manifest: files / bytes / SHA-256 |
|---|---|---|
| `c-advanced-suffixes` | `302b452eb96c99d4994ce33fbcdea8f1b01f91ef2901843ca5d1544af9d5d3cf` | 492 / 1,063,083 / `ea67078450322be5fbcde502c11953f48a6fd3d9053555e05e1eede0d92869c5` |
| `c-advanced-bank` | `0d062d8505afa9ac743600a779ffe2cd2b16ade1c592cc36766c17121f9acf93` | 9 / 2,001,541 / `24b8798c3c1ebb1e5564948b3e1a08f3bdf4f1571c8f11fd21af0fde2d9b8477` |
| `c-parent-draw-suffixes` | `adf5dbb3ecc67b16065cf83e8ab98b005254e9808cd7ab76a1df6765591534ed` | 202 / 705,285 / `c8c9c1587550bd220f1612bd55e65834f433f8553d25995fdc4523fb4f00dc6a` |
| `c-parent-five` | `63c60e12c24de5faee90ca0b893058ea4ff758539bfa35cac5c95121bbb336d8` | 142 / 380,982 / `d4509f22f33a1326fb386f3d1f5736dfba4aaef7562582b4673707eb074dfd22` |
| `c-parent-bank` | `addb9c04d39693ac69d1737b5d62f24fbef96231e5040c6b66d2d340fcc9acb7` | 14 / 3,471,985 / `8f44bbe2cbf0a37323903372316b1d14a76c3f2eb6b6b3f33cf34be76414407a` |
| `c-five-prefix-cut` | `5c77d7051d89fc58826d9b20bd2b198968a84d9c83dc3680e3521f1efdcaecf6` | 63 / 108,012 / `bd142639fb9eea8ab41c2a1b945e484bb5f9ec0c914160db307f200d53dc54b7` |
