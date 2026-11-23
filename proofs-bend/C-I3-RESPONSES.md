# Conditional C returns after I3

Three complete five-piece online policies return to the unchanged 730-state
candidate C after actual prefixes from init. C remains an uncertified target;
these finite policies do not prove infinite play or a complete initial I response.
The source revision for this experiment is `72a16579`.

| Actual prefix | Certificate rows | Remaining orders | Distinct C leaves |
|---|---:|---:|---:|
| I3, S1 | 88 | 120 | 21 |
| I3, T27 | 127 | 120 | 29 |
| I3, Z6 | 68 | 120 | 8 |

Move numbers are `rotation * 10 + column`, using the unchanged Game catalog.
Each policy responds to the current piece before future draws.
The original batches leave O, L and J second-piece cases after I3 UNKNOWN.
[OBSTRUCTION-FOREST.md](OBSTRUCTION-FOREST.md) subsequently checks a finite
obstruction for the O case across all placements, ruling out a guaranteed
first-bag C return using I3. The earlier UNKNOWN reports remain unchanged;
these three accepted conditional policies remain valid for their own prefixes.

## Frozen inputs and searches

The baseline bank is `artifacts/c-l7-recovery-bank/inputs.json`, with 941 tables
and 9,085 exact full-state facts. `artifacts/c-i3-profile/` enumerates 145 distinct
legal second-placement parents after I3 with 29,241 actual Game calls. Support
profiles only rank candidates; a missing bank hit is not a negative certificate.
`c-i3-parent-search/requests.json` freezes the six second-piece groups and all
145 alternatives, using support/score/move ties and rank-round-robin scheduling.

| Stage under `artifacts/` | Accepted / UNKNOWN / skipped | Work-capped | Actual Game calls | Overall seconds |
|---|---|---:|---:|---:|
| `c-i3-parent-search` | 3 / 78 / 64 | 11 | 294,284,598 | 131.26 |
| `c-i3-parent-retry` | 3 / 78 / 64 | 10 | 288,130,884 | 128.94 |
| `c-i3-cap-expansion` | 0 / 10 / 0 | 0 | 131,209,530 | 66.64 |

The first two stages use four million calls and fifty wall seconds per query.
Retry uses the separately checked 961-table bank below and reproduces exactly
the same three certificate byte sequences. The third stage separately retries
only the ten work-capped cases at sixteen million calls per query, retaining the
fifty-second wall limit. Nine are O alternatives; one is the already-covered Z
case's alternate Z12 placement. All ten finish UNKNOWN without reaching that
new cap. Uncapped producer failure is still not an independently proved obstruction.

The unchanged baseline producer SHA-256 is
`d8e421c19c17428b51a6c84ba36a442bdaef6b9f7776e4a3e6cee93d7e5fa508`.
Each stage includes a known complete C4 control with full 24-order acceptance.
Queued alternatives are skipped only after a complete policy for their group
passes acceptance. Original statuses and spools remain retained.

The maintained whole-root obstruction planner separately checks all 145 frozen
jobs against the two existing negative sources: 145 scheduled, zero skips.
`artifacts/c-i3-plan/plan.json` is a post-search eligibility check; it did not
preschedule these already-completed attempts. No negative origin matches these
jobs, so no old obstruction excludes an I3 parent.

## Independently accepted witnesses and recovery

Every accepted C5 policy passes actual two-drop origin binding from init,
complete row/successor replay, all 120 remaining orders, full-word exact SQL
leaf membership, canonical compiled Bend leaf-Atlas acceptance and complete
removed-leaf/wrong-bag rejection controls. The C5 table SHA-256 values are:

- I3/S1: `87e6781aed8642eb292e19d74ab81abf64e8148a75724bf657e31792d633d9be`.
- I3/T27: `78e0b07d5415ca6c186162f9ec4e2229804fedf1617d6b562688192769dd3730`.
- I3/Z6: `ef1c478abe3bf39c644079a15e60adca2b87aa89758c449e94a6906505ffabe3`.

Positive spool recovery retains the original UNKNOWN source reports, generated
row IDs, full states and external catalog identities. Reachable dependencies
are projected to ordinary certificate IDs before acceptance; tagged references
are never accepted as certificate IDs.

| Recovery | Raw roots / already known / exported | Export rows | Remaining orders each | Prefix-discovery calls |
|---|---|---|---:|---:|
| `c-i3-captures` C4 | 11 / 8 / 3 | 29, 36, 22 | 24 | 16,362 |
| `c-i3-three-captures` C3 | 42 / 28 / 14 | 107 total | 6 | 48,017 |
| `c-i3-two-captures` C2 | 1 / 0 / 1 | 3 | 2 | 17,498 |

No recovery reaches its 64-offer cap or drops a retained offer. C4 prefixes are
I3/Z12/O0, I3/L0/O0 and I3/L22/O0. The C2 prefix is
I3/O8/S1/Z10/T24, recovered from expanded query 18. All 18 recovered roots have
UNKNOWN source C5 parents; accepting a component does not promote that parent.
Every export passes actual-prefix, full-row/order, SQL and canonical checks with
both full leaf controls. Rebound forged-prefix controls for C3 and C2 reject.
This does not claim every positive row of every source spool has been harvested.

## Checked bank and regression

The independently rechecked banks grow as follows:

| Bank under `artifacts/` | Tables | Exact facts |
|---|---:|---:|
| `c-i3-bank` | 944 | 9,153 |
| `c-i3-capture-bank` | 947 | 9,174 |
| `c-i3-recovery-bank` | 961 | 9,257 |
| **`c-i3-final-bank`** | **962** | **9,259** |

The final bank gains 174 facts and 21 tables over the baseline. Independent
eligibility/index equality checking replays 3,963,087 selected Game edges over
2,165,052 reachable physical rows, with 20,997 eligible rows and 179 eligible
source roots. Final database SHA-256:
`f53a59542fb6b051422245c0dc6ff06dbffe0a32aab233df0134f56c292a5d63`.
Catalog SHA-256:
`2bd6eccd79ada250d9b8c75b475aba969b49021f75342a9fe7699a1d12b14a8b`.
A fresh exact comparison against all 49,744 checked negative facts finds zero
overlap. This receipt does not enable the previously rejected hot-loop cache.

`artifacts/c-i3-regression/` repeats known-positive, one-call and one-row controls
and all seven initial cases against the final bank. Its 54,433 discovery calls
reproduce the same 419-row T policy, all 720 remaining orders and 65 distinct C
leaves, with fresh complete acceptance and both full controls. The other six
initial cases remain UNKNOWN. This restricted prefix cut does not rule out
other initial strategies. The selected boundary checkpoint stays byte-identical
at `7d79aba455dfc22a5e035942e6a703f1edee1275105b262dc083a6445135f809`;
no policy is installed and its selected closure remains empty.

## Resources, provenance and remaining work

Four actual Game workers total remain the maximum, including acceptance within
worker slots. Memo 32,768, combined positive rows 65,536 including unused rows,
4,096 source tables, 65,536 rows/eight MiB per source, eight cached source FDs,
and eight-MiB/no-mmap SQL settings remain unchanged. Ordinary proof checks retain
ten CPU/sixty wall seconds. Maximum query-command RSS ranges are
61.13–135.61 MiB initially, 58.38–125.97 MiB on bank retry, and
117.02–235.44 MiB on larger-budget retry. These are process observations, not
hard aggregate-memory guarantees or paired performance comparisons.

Final artifact accounting is `artifacts/c-i3-final-bank/audit.json`, SHA-256
`fe8894f272c8b777ad5643db294e669ab3ba9cae0b984c0baa6680df56394423`.
It binds inputs, producers, reports/spools, acceptance receipts, source states,
bank checks and regression identities. Each `c-i3-*` directory retains a local
file/byte/hash manifest. The final bank manifest has 12 files / 2,175,358 bytes,
SHA-256 `b4bd95a1920d48582c97b98fa756a232b57c977572b612bd38cc69a11df94f1f`.
An initial final-bank checker invocation had an extra argument and rejected on
its existing-path guard; its log is retained. The corrected invocation passes
without changing source or overwriting earlier evidence.

Game, public laws/proofs, toolchain, C and vendor/adapter sources are unchanged.
These results are finite compiled-Game/host computational acceptance, not new
literal or kernel-verified Bend proof terms. Default 114-law, native search,
kernel, external/GPU, root Cargo and merge gates were not repeated for these
isolated experiments and documentation. The separate SQLite native compatibility
recheck is documented in [SQLITE.md](SQLITE.md). `RULES.md` and `PERFORMANCE.md`
need no edit: no semantics or validated optimization changes here.

The subsequent forest supplies an independent finite obstruction for I3 under
this target and horizon. Next use another opening or a longer return horizon.
Complete all-initial-piece entry,
nonempty safe-family closure, formal Rust/host/codec/backend correspondence,
hard total-memory bounds and infinite play remain open.
