# Checked I-prefix continuations into C

The new results establish two complete five-piece continuations after actual
empty-board prefixes **I6, S4** and **I6, T23**. Each covers every one of the 120
remaining piece orders without lookahead or hold. Ten further four-piece
continuations pass complete checks. The reusable bank reaches **924 source
tables / 8,941 exact facts**, 131 more facts than [C-FIRST-T.md](C-FIRST-T.md).

A full initial-I response is still UNKNOWN. These conditional continuations do
not cover every second piece, and the unchanged 730-board C candidate remains
uncertified. The checked initial-T response is retained; the other six initial
cases, full initial entry and safe policy closure remain open.

## Rank openings using exact full states

The first producer scan enumerates all 128 distinct legal first placements for
the six unresolved initial pieces, and their 17,476 distinct second-drop parents.
It scans all forty third-placement codes for each remaining current piece, using
3,526,160 Game calls in 22.72 seconds. It binds the existing 912-source bank and
compiled Game identity. The frozen output ranks I6 and L7 first, each with eleven
missing interfaces when selecting the best second parent per observed piece.

These are actual producer profiles for discovery ranking, with separate binding
and accounting audits. A missing bank hit is not a C-return impossibility or a
checked losing fact. No symmetry, move commutation, truncated board key or future
piece knowledge is assumed.

## Search the missing I6 interfaces

The first frozen selection chooses six compatible second-piece parents after
I6. Its eleven missing parent/draw interfaces produce 264 candidate third-drop
states. At most four workers run, including full acceptance within those slots.
There are 124 attempts: five complete C4 continuations pass, 119 remain UNKNOWN
without reaching their caps, and 140 queued alternatives are skipped only after
a corresponding candidate passes full acceptance. The batch uses 48,254,090 Game
calls in 23.63 seconds overall, with one million calls and fifty wall seconds per
attempt. This completes the S4 parent and improves Z15.

Each positive passes actual-init three-drop prefix binding, every stored row,
all 24 remaining orders, full-word exact SQL C membership, canonical compiled
Bend acceptance and both full leaf-removal/wrong-bag rejection controls. A known
partial positive repeats the same acceptance. The search producer is byte-identical
to the previously controlled C4 producer; no solver or proof limit is changed.

A separate 917-source / 8,875-fact bank passes complete independent source,
selected-policy eligibility and exact-index equality checking. A fresh I6 profile
then identifies the remaining gaps. Eight alternative parents, two for each of
O/Z/L/J, produce 691 candidates across 29 missing interfaces. There are 559
attempts: five further C4 continuations pass, 554 remain UNKNOWN without hitting
their caps, and 132 queued alternatives are skipped after acceptance. This batch
uses 193,060,749 calls in 101.11 seconds overall, with the same per-attempt limits.
A new 922-source / 8,939-fact bank passes complete independent checking.

The final I6 profile still has complete parents only for S4 and T23. Its best
O1, Z15, L3 and J0 choices have respectively 3, 4, 4 and 4 of five direct bank
interfaces. These support counts describe the frozen hint cut; they do not reject
other placements, later entry or unrestricted Tetris strategies.

## Compose complete five-piece policies

Composition binds each selected child source/table/row/move and the complete
catalog/profile identities. It replays the actual two-drop prefix and all five
selected third-piece interfaces, then projects a normal rank-decreasing DAG.
Future pieces are chosen only after the current move has been committed.

| Actual initial prefix | Stored rows | Remaining orders | Distinct C endpoints | Table SHA-256 |
|---|---:|---:|---:|---|
| I6, S4 | 98 | 120 | 17 | `a06b1f71a2905eac16ac9c0ea28c101819e270d315114cfbf606f6b24bd00914` |
| I6, T23 | 116 | 120 | 22 | `2903e5e53e2a86d58f25f4acade240f4f9b2348c025f6c5147a86edd95cb0991` |

Both policies receive fresh actual-prefix, full-row/order, exact SQL and canonical
compiled Bend acceptance with both full leaf controls. A forged second move,
with its request/input/report hashes rebound, rejects against the old claimed
successor. The two graphs contain 214 distinct full states, 56 outside fixed U4,
possibly overlapping other later extensions. Prior exclusions do not transfer
without fresh complete all-move coverage and an independent closure audit.

Final reports and receipts are in `artifacts/c-i6-five/exports/` and
`accepted.json`. These are finite compiled-Game/host certificates, not new
literal or kernel-verified Bend proof terms or formal backend theorems.

## Reuse, controls and next work

The final reusable descriptor is **`artifacts/c-i6-five-bank/inputs.json`**.
Its 924 sources / 8,941 facts pass independent checking over 3,961,215 selected
Game edges, 2,164,027 reachable physical rows, 19,972 eligible rows and 141 eligible
source roots. Database SHA-256:
`47cf67061eaf28bc8e1cb6c716161d68e250a322f3a723efb865c19b5d0fad78`.
Catalog SHA-256:
`18ce3a5c9e389c6c1b1e48431c5f58a9badd8f2428ecf61eaf6bd41cfae2abf5`.

A fresh seven-case prefix regression uses 54,427 discovery calls. It reproduces
the identical 419-row T certificate and repeats all 720-order/actual-init/SQL/
canonical controls. All six other initial pieces remain UNKNOWN without reaching
their caps. The known partial positive and one-call/one-row UNKNOWN controls pass.
Earlier UNKNOWN attempts and selected boundary programs are preserved.

A fresh expanded-bank scan repeats all 128 openings / 17,476 parents in 24.64
seconds with 3,526,160 calls. It confirms five remaining direct-interface gaps
at the best I6 parents; L7 still has eleven. These are hint-cut priorities, not
loss facts. The scan retains full output and observed process memory separately
from the bounded search workers.

Next try a different compatible initial opening, such as L7, or a broader return
horizon for the unresolved I6 branches. An unsuccessful fixed C4 hint cut cannot
reject later entry or a different strategy. A complete seven-choice initial root
still needs full fresh acceptance.
Even complete entry into C would leave certification of a nonempty policy-closed
subset and guaranteed entry into that subset before infinite play follows.

[C-L-RESPONSES.md](C-L-RESPONSES.md) subsequently checks L-prefix policies and
positive spool components, extending the bank to 941 sources / 9,085 facts.
Its fresh initial regression retains the same T response; full I/L coverage and
safe closure remain unresolved.

## Resource and validation limits

C4 query maximum RSS ranges are 74.77–113.59 MiB for the first batch and
81.38–113.78 MiB for alternatives. The final complete bank checker measures
142.27 MiB; prefix regression queries range from 65.69 to 76.59 MiB. These are
observations, not hard or aggregate memory bounds or controlled speed comparisons.
The expanded opening profile measures 161.14 MiB maximum RSS.
The 32,768-entry memo, 65,536 combined-positive-row cap, source/FD limits and
eight-MiB/no-mmap SQL settings are unchanged. Every interruption, cap, skipped
candidate and producer failure remains UNKNOWN without separate negative evidence.

Game, rules, public Bend laws/proofs, pins, native SQLite/vendor, C and the old
730-program boundary checkpoint remain unchanged. No new ordinary public law is
introduced. Ordinary 114-law/default, native, kernel, external/GPU, root Cargo
and merge gates are not repeated for these isolated experiments/documents.
Formal Rust/host/codec/backend correspondence, hard total-memory bounds and
infinite play remain unresolved. `RULES.md` and `PERFORMANCE.md` need no changes
because neither semantics nor a measured optimization is delivered.

| Local stage | Audit SHA-256 | Manifest: files / bytes / SHA-256 |
|---|---|---|
| `c-initial-interface` | `6ff6151f3d73ec67f0f935149f00d3d1f9e9b0f3ced94b116859f25733ed95a6` | 4 / 19,217,442 / `3b3f9281cae0d7d9a29bafaf13bff77f00918b2c3e2eb44a8653cffaa49f83e0` |
| `c-i6-suffixes` | `07efca520b1091ccae432d6a388a00ab77dce76d5a9c505f1654f6563e40f048` | 608 / 1,495,560 / `d3feb70df11e458d4cd1c0e0d235b09c9f841001a5a669a03038e8a398bac60b` |
| `c-i6-bank` | `d474f24bc6dcb2dcf353638dfb086f83f6daee55e896436334581d77dfb2edd0` | 10 / 2,141,082 / `534410e953881de21e146f4a554eeeae34efb7a622f350848b55999bb9492aeb` |
| `c-i6-profile` | `c0fcc6527c6aad1c12825999ee11b2e1101289cbdf2906a9dcc67ee02f674206` | 3 / 159,721 / `f2403cd9091b405ec2d74a99397e9a1eea9ce43bd9059837125ba4bed4ab0ced` |
| `c-i6-alternatives` | `b050d47d45d3ab8347b672af30a2b9b63c40f3d2e3ccb939e9937e7dbd483f7e` | 2,347 / 4,679,693 / `b3fd4f0281d92e9b90a61bbff8630a405b3f227917cdba6d80ca11ed31d91191` |
| `c-i6-alternative-bank` | `190b26fd56e815643da42b17e0f77507e7442f48fce4f5f6770bd81e21ba6e11` | 9 / 2,510,184 / `4d63e375942da42eb6398c3222756deb2efb56f420d5e778ac55e285b03b5e3d` |
| `c-i6-final-profile` | `246cb640f32f5b8c20f8c30df0582a88463f8e1c308451cd2f48b794e216a92f` | 3 / 160,576 / `9115031853fdbda8d82fa124fcfd4e2d33ad0166f7b9bb8737df2c0f73722800` |
| `c-i6-five` | `9fbd656473c5b5bc008d27d812e42304cd2fc19d7a460718ab628cc61681c160` | 55 / 107,964 / `a2b0ee1e5c4063770a16e4419b07883686f82742fc2cd13a1d5a58311eb9a047` |
| `c-i6-five-bank` | `9e724a1f0cd10c5b7e49a238a282b27edf5cea56585f99a69466365c49f1ca6d` | 9 / 1,932,483 / `0501a174c843721199cce1d70530491456ce2f97546014d82c99ee62e68940b4` |
| `c-i6-regression` | `10eb14ac3a0f85b29fdcb3341344a7db6507b9611b6a3c0678f470162b1b1d34` | 80 / 187,314 / `25293b958552f9b4df2c7771f961fb1c37b509ba744445f999d785f1b90268fd` |
| `c-initial-interface-expanded` | `7a08e16e5685f75a1765ca107477c28275630757ce761d5febd33719269681a3` | 5 / 19,222,246 / `75e2ba2220af086bc90f0b64b3e08542152eb2d5eda1961b06e505e9b217545c` |
