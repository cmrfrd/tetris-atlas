# Alternative first placements and a fixed suffix-cut obstruction

This continues [C-SUFFIX.md](C-SUFFIX.md) with the same exact 730-board C
candidate, game, target identities, source bank and selected checkpoint. The
objective remains survival from actual empty init for every legal seven-bag
ordering. C is not certified safe.

## Fixed first-placement search

Complete actual enumeration and a separate replay check cover all forty move
codes for each current piece on the exhausted empty boundary. Distinct successor
counts are O: 9, I/S/Z: 17 each, T/L/J: 34 each; aliases and invalid placements
partition all forty codes. Candidates are ordered by the existing score with
move-code ties. Ranks one, two and three are tried for every current piece;
rank zero and all other unattempted alternatives remain UNKNOWN.

All **21** fixed-placement attempts finish their four-million-call budgets:
**84,000,000 Game transitions**, zero complete responses, all UNKNOWN. Four
workers run at most, each with the unchanged fifty-second wall ceiling,
32,768-entry memo and 65,536 combined positive-row cap. Observed query times are
5.38–7.33 seconds and command maximum RSS is 116.97–128.06 MiB. These measurements
and structure caps do not establish a hard or aggregate memory bound.

The new runner derives suffix depth from the actual remaining bag. Its positive
control fixes T at move 21 from one five-piece state, imports a known eligible
four-piece suffix, and projects twenty rows. Complete actual first-action and
row/order replay checks all 24 future orders and five distinct actual endpoints.
C-specific independent SQL membership and canonical compiled Bend acceptance
pass, and removal of a leaf or substitution of its bag rejects. This rechecks
an existing partial-bag continuation; it is not a new full empty-board response.
One-call and one-row controls correctly remain UNKNOWN. Validators bind C's
identity explicitly rather than copying an old B membership receipt.

## Why expanding the four-piece bank is a useful next step

The exact 7,840-state hint index has four-piece states for only **16 of 35**
possible remaining-piece masks. For a five-piece mask to admit an immediate
response into this fixed four-piece bank for every possible next draw, each of
its five one-piece deletions must be represented. Only mask 55 passes this
necessary condition. No six-piece mask has all its deletions equal to that one
supported five-piece mask; thus no six- or seven-piece mask passes the next
layers.

This is a finite obstruction to **always entering the existing four-piece hint
set exactly when four pieces remain**, irrespective of chosen placements.
It does not exclude later entry into rank-three/two/one hints, new suffix
programs, another entry horizon, or unrestricted returns into C. The recursive
search already permits later entry, so this observation does not explain all
its UNKNOWNs or prove a game loss.

Python computes the complete mask layers and a missing-draw witness for every
rejected mask. A separate checker reconstructs mask support from the full SQL
index, checks all layers/witnesses and replays all 448 available one-draw cases
on actual Game states. An isolated forged support layer rejects. These are
finite host/compiled-Game checks, not new universal Bend proof terms.

The same checker then follows **all 210 ordered three-draw prefixes** of the
previously accepted empty-boundary B program. It obtains **197 distinct**
four-piece states covering all 35 masks; **108** have masks absent from the
current four-piece bank. Eleven endpoints already occur in that bank. Every
distinct state's stored three-move witness is replayed from actual `Game.init()`
as well as from its bag-zero source, with equal complete successors. In total
the mask and prefix checker uses 1,298 Game calls. This is concrete finite
prefix reachability, not guaranteed entry into a safe set. In particular, it
does not discharge the general formal init/refill bridge.

The frozen next requests prioritize those 108 missing-mask states, keeping full
eleven-word states and actual three-move witnesses. Expanding complete online
four-piece returns here can improve the bank before another deep empty-root
search. Every proposed continuation still needs full actual/SQL/canonical
acceptance and controls; broader coverage alone cannot establish policy closure.

## Retained evidence and open gates

Local sources, receipts and results are under ignored
`artifacts/c-first-placements/`. Two prototype setup errors—an absent summary
ordinal and treating compiled init as a value—are retained with rejected source
versions. Both are corrected before accepted receipts. No original artifact is
modified, and the 730-program checkpoint remains unchanged.

| Receipt | SHA-256 |
|---|---|
| Full audit | `8a51360e09d0c873ff8619f6995f877c3560c2799bf9ff03b1ebf9a2855cfac3` |
| Partial-bag positive and complete controls | `23561fde88634cb9b4c68984fce8c74e7253439f9720069923442341cbe45b0a` |
| Complete mask/prefix requests | `80f3babbf983f4d45865fa3d8bebf0e478d45c296f2fe608ce0572ef7bf033c3` |
| Mask layers and rejection witnesses | `6788d01099b974c1874b003f6a4cbe20e4d2ccfdc46d84a9c7e04ab038db4a47` |

The local manifest covers 144 files / 416,896 bytes, SHA-256
`aefd3f8fcc1ad18b688b35796f8305bd59b5aa6bddc8b9b895cf5b227737701d`.
Game, public Bend laws/proofs, native SQLite/vendor and pins are unchanged.
Ordinary 114-law/default and native regressions are not repeated. Kernel,
external/GPU/root workspace/merge, formal Rust/host/codec/backend and hard-memory
gates remain open or unrun. No certified closed family, universal safe-entry
policy or infinite-play milestone is supplied.

[C-PREFIX.md](C-PREFIX.md) completes these 197 attempts, accepting 99 complete
four-piece continuations and retaining 98 UNKNOWNs. It checks a separate 882-table
bank and retries initial responses, which remain UNKNOWN. The original requests,
mask audit and checkpoint here remain unchanged.
