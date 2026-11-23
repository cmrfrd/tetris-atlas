# Boundary response retries and taller late-clear hints

The missing current-piece responses at exhausted boundary
`[0,0,0,0,3,7,7,7,15,7]` remain **UNKNOWN**. The only complete accepted response
is still J12 from [PHASE-SIX-CONTINUATION.md](PHASE-SIX-CONTINUATION.md).
This experiment adds checked last-move hints and removes an avoidable SQL
bottleneck; it supplies no additional boundary response or safe-closure proof.

## Search scope and unchanged goal

All searches use the canonical twenty-row Game, actual full-state draw/play,
current-piece-first online choice order, and the same frozen candidate C.
The remaining objective is still a nonempty policy-closed family plus guaranteed
entry from actual empty init for every legal bag ordering.

Four suffix cuts at ranks 5/4/3/2 each evaluate all seven current pieces from
the concrete boundary. All finish without resource exhaustion and reproduce
only the existing J12 certificate. Their other answers are misses relative to
the configured suffix cut, not unrestricted C-return obstructions.

A separate mode continues through the entire remaining bag when hints miss.
It retains all forty actual actions and exact terminal C membership. All six
missing-piece searches exhaust their work allowance. Another cohort fixes
first moves to O2/I0/S6/Z14/T21/L1, using the older complete return-to-B program
as scheduling guidance; J12 is the control. These six searches also exhaust
their work allowance. Selecting a first move before any future draw does not
give the resulting policy lookahead. No B-only suffix is admitted as a C proof.

Each query keeps at most four actual Game workers across the cohort, a 32,768
entry evicting memo, 65,536 combined generated/imported/partial/unused positive
rows, eight source FDs and an eight-MiB SQL cache with no mmap and file temporary
storage. Later queries use 15.5 million discovery transitions, reserving 500,000
of the unchanged sixteen-million total command allowance for export replay.
An internal forty-second stop precedes the fifty-wall-second process limit.
The earlier cut queries use four million discovery calls. Every resource miss
remains UNKNOWN and emits no accepted root.

## Taller one-piece predecessors

The earlier phase-six lane limits both parents and temporary placements to
height eight. This experiment separately tries height twelve for one-piece
predecessors of the same 82 phase-six C boards, retaining the eighteen-initial-
cell bound of at most 42 parent cells. It does not change the Game's height.

The height-eight control exactly reproduces the prior 24,252 rows, all raw
offers and 166,921 Game calls. Height twelve finishes without a cap, using
227,773 Game calls and producing **35,124 conditional one-piece programs**.
Every physical row receives fresh actual replay, per-root compiled Bend
acceptance, both full leaf controls, exact terminal SQL membership and raw
index reconstruction, in 35 complete range receipts.

There are **10,872 additional states** relative to the earlier rank-one family:

| Parent height | Additional states |
|---:|---:|
| 8 | 4 |
| 9 | 2,984 |
| 10 | 2,628 |
| 11 | 2,628 |
| 12 | 2,628 |

An independent finite check covers all 1,048,576 expansion-table cases. The four
new height-eight parents are separately replayed: actual vertical I placements
temporarily reach height nine, clear three rows, and end in C. These are valid
conditional states; initial reachability and inverse completeness are not claimed.

The exact old-first raw/receipt union preserves every earlier eligible fact and
source identifier. It adds **10,871 newly eligible facts** because one of the
additional states was already in the general bank. The merged bank has
**1,892,584 facts / 1,623 sources**, with zero overlap against the checked
same-target/current-bag negative bank. Its catalog is 1,210,419 bytes. Full U32
columns remain in the 44-byte state key, including parents above height eight;
only guarded exhausted C endpoints use ten-byte keys.

## Exact SQL fallback and finite filter coverage

The existing four-MiB, three-bit full-state filter is rebuilt for this new bank.
An independent Python implementation checks **every one of the 1,892,584 indexed
members** for absence of false negatives. Ten thousand deterministic differential
cases include 43 false positives, each correctly rejected by exact SQL. Possible
filter hits always perform the full-key SQL lookup; filter bits never certify
membership or a program.

Equal-input cut-five controls preserve all seven results, all 5,373 Game calls
and the J certificate bytes. Exact hint SQL lookups fall from **1,491 to 10** in
that finite control. This is a lookup-count observation, not a universal or
paired throughput claim.

With a one-piece suffix cut and the taller bank, unfiltered retries stop at the
internal wall limit. The filtered retries reach their work limit instead, but
still add no complete response. Across **56 response queries and 14 equal-input
control queries**, there are 311,761,754 discovery Game calls. Eighteen queries
hit their work allowance, six hit the internal time limit, ten reproduce the
same J response, and 36 exhaust only their configured cut search. Every missing
response remains UNKNOWN for the unrestricted problem. The unattempted fixed-
first/taller-cut configuration is retained as an input, not counted as a result.

Seven controls pass: fresh complete J acceptance; one-call and one-row UNKNOWN;
a rebound all-zero filter rejected by exhaustive member coverage; forced-positive
filter bits followed by an exact SQL miss; an accepted live height-twelve mirror;
and semantic rejection of its rebound available-move-40 mutation. The row control
retains one unused generated row and charges it to the cap. Observed query RSS
is 60,555,264–153,796,608 bytes; configured caches, filter size and component RSS
do not prove a hard or aggregate memory bound.

## Validation identities and remaining work

Ignored evidence is `artifacts/c-boundary-response-repair/`: immutable producer
variants, configurations, all cohort reports/logs, complete taller-source
acceptance, raw/index unions, filter/geometry checks and rejected controls.
The final audit has SHA-256
`fd384e7a8083db874afcebb73d01d86cf6b2324f9e6fed6b09fa0d3d4d20bae1`.
The merged database has SHA-256
`e840558e1621dab79f22ceaeec241ed60495c46a2348bf6d96d50c0783d88cf0`;
the catalog has SHA-256
`a8ab74c777c0bca255440523cb1664cff4c686ed185560bc1f57e9fa50dc2b86`.

Game, public Bend laws/proofs, ordinary/runtime checkers, vendor, adapter,
toolchain, C and the selected old checkpoint are unchanged from `e87ff7d6`.
The J response has fresh complete concrete-boundary/all-720-order/SQL/compiled
acceptance and both leaf controls. Other repeated J copies are bound to the
same exact origin/move/successor and certificate bytes. No new ordinary theorem
is claimed. The prior full default-suite pass is reused for unchanged public
code; default/kernel/external/native/JS-Wasm/GPU/root Cargo/merge gates are not
rerun for this data/documentation increment.

The next obligation is complete current-piece coverage and continuing target
closure, with actual empty-board entry. Larger conditional banks and higher
bounded search throughput do not establish any of these. Current resource/cut
misses neither refute C-return existence nor justify treating C as safe.
