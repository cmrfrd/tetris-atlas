# Checked mask-58 returns and complete mask support

This continues [C-PREFIX.md](C-PREFIX.md) toward an online infinite-play strategy
from actual empty init for every legal seven-bag ordering. The exact 730-board C
candidate, Game, target identities and selected boundary checkpoint are unchanged.
C is still not certified safe.

## Exact three-drop frontier and an old-bank obstruction

Enumerating all legal placements of O, S and J in all possible orders from actual
`Game.init()` gives 60 distinct states after one drop, 1,440 after two, and
**12,784 after three**, all with remaining mask **58 (I/Z/T/L)**. There are 14,285
stored states including init. The producer uses 62,520 Game calls and an exact
44-byte-state disk index, retaining one concrete prefix witness per state.

A separate checker replays every stored witness and independently checks every
legal successor of every level-zero/one/two state against the next level. Complete
forward/reverse equality passes in 103,812 Game calls. A control removes one real
successor while rebinding hashes and counts; the checker rejects the missing
transition. Thus this is a checked finite prefix frontier, not merely a sample.
One witness per endpoint does not specify compatible online earlier choices.

Against the **old 8,537-fact bank**, none of these 12,784 states has a response
into the stored three-piece suffixes for every next draw. The producer uses
511,364 calls. Independent checking replays all forty actual placements for an
available unsupported piece at every state, plus any preceding selected hits,
using 511,362 calls. For 12,782 states the unsupported piece is I; for two it is
Z after an I hit. A deliberately false missing-I witness rejects on a real bank
hit. This excludes that particular one-step bridge into that frozen bank only.
It does not exclude other three-piece programs, unrestricted C returns, or later
bank extensions. In particular, the new bank below is outside its scope.

## Two new complete four-piece continuations

A frozen set of **64 fresh frontier states** is searched: top candidates under
the existing score, followed by a deterministic spread of IDs, excluding the
five old selected-prefix mask-58 requests. Two old direct-I-hit states turn out
to be among those exclusions; the initial setup lookup rejects and is corrected
before discovery. Its rejected sources/control output remain retained.

Full four-piece searches use **25,317,065 Game calls** in 12.38 seconds with at
most four Game workers, including acceptance in the same worker slots. Two
continuations pass fresh actual-init prefix binding, complete actual row replay,
all **24 future orders**, exact C membership and canonical compiled Bend
acceptance. Removing a leaf or forging its bag rejects in both cases. A known
partial-bag positive and a one-call UNKNOWN control also pass.

| Root columns, with remaining mask 58 | Actual prefix witness | Rows / distinct leaves |
|---|---|---:|
| `0,3,3,7,7,3,0,0,0,0` | O move 4, J move 1, S move 2 | 23 / 3 |
| `1,3,3,7,3,3,0,0,0,0` | O move 4, J move 12, S move 0 | 22 / 3 |

Move code is `10 * rotationIndex + column`, using the canonical rotation order.
Each is a strategy for all remaining draws from that root, not a new-game policy.
The other **62 remain UNKNOWN**, none hitting its one-million-call budget. This
sample does not exhaust the 12,784-state frontier. Discovery query times range
from 0.16 to 0.83 seconds and command maximum RSS from 82.98 to 99.33 MiB.

The two tables contain 45 distinct complete states; 27 are outside fixed U4,
possibly overlapping other later extensions. No old corpus exclusion transfers
to the enlarged union without fresh complete all-move coverage and checking.

## New bank and the initial-prefix test

A separate positive-only bank grows to **884 source tables / 8,565 exact facts**,
adding 28 facts. All **35 possible four-piece masks** now have stored continuations.
The unchanged independent checker replays **3,958,341 selected Game edges**,
reconstructs eligibility over 2,162,553 reachable rows and checks full index
identity. It finds 18,498 eligible physical rows and 101 eligible source roots.
The SQL database SHA-256 is
`1fa9842f035ed87d2f23537aa00ddc4bb17d1fdc2d1fbd41d4e50161f296b0bd`.

Every five-, six- and seven-piece mask now passes the necessary mask-only support
test for this rank-four cut. This is **not** a geometric strategy: boards with
the same bag mask can have different legal successors.

A restricted producer then searches online first/second/third placements into
this fixed four-piece bank for each possible initial current piece. Seven
attempts terminate UNKNOWN without hitting their four-million-call ceilings,
using **68,057 calls total**. The known partial-bag positive passes all 24 future
orders and both full acceptance controls; one-call and one-row caps remain
UNKNOWN. There is no accepted initial response or complete root to compose.
These uncapped producer failures are not an independently checked cut exclusion
and do not reject other C-return programs. Observed query times are 0.09–0.13
seconds and command maximum RSS is 65.78–75.59 MiB.

Next, capture the first unsupported third-piece branches of this restricted
prefix search, retain their actual two-/three-drop witnesses and solve complete
four-piece continuations from those boards. Feed only fully accepted positives
into a separately checked bank. This focuses expansion on board-level missing
responses; repeating only mask coverage cannot close the prefix policy. Earlier
placements must remain compatible across future draws before any initial-entry
claim. C still additionally needs certified policy closure and guaranteed entry
into that closed subset for the original infinite-play goal.

## Limits, evidence and open gates

Discovery units retain sixteen-million-call / fifty-wall-second hard ceilings;
the full suffix sample uses the smaller one-million-call setting. At most four
Game workers run in total. SQL uses eight-MiB caches, zero mmap and disk temporary
storage. The special prefix enumerator caps 100,000 nodes and 64 MiB database
size; the bridge scan caps positive captures at 64, and captures none. Existing
suffix memo and combined-positive-row bounds remain 32,768 and 65,536.
The prefix producer/checker measure 63.25/66.81 MiB command maximum RSS; the bridge
producer/checker 125.44/65.06 MiB; the complete expanded-bank checker 140.25 MiB.
These bounds and observed measurements are not hard or aggregate process-memory
proofs. Runtime compiled Bend checks remain separate from ordinary proof gates.

No Game, public Bend law/proof, native SQLite/vendor, pin or root-checkpoint change
is made. Ordinary 114-law/default and native regressions are not repeated;
kernel, external/GPU/root workspace/merge and formal Rust/host/codec/backend/
hard-memory gates remain open or unrun. No nonempty certified closed family,
universal initial entry or infinite-play milestone is established.

| Local stage | Audit SHA-256 | Manifest: files / bytes / SHA-256 |
|---|---|---|
| `c-mask58-prefixes` | `ed11b09a705197163a049aa6a35b2adba736e3e1478358ed2182bc0e18ecce37` | 13 / 3,916,151 / `3c15c92e01e9787aac7c7427e33913805665ad74644db09299cc42e2f2a63813` |
| `c-mask58-bridge` | `da9b09a6ec0418128a7a92210724850efde1f25169895bb600fe4ca4bd65849b` | 15 / 3,919,625 / `310a899fb1a850d3c92f90de9254de8000a8f8eaa8c0140cc508ffb554ea094a` |
| `c-mask58-search` | `5eacfbb8a8c5ecff4fa611562e3e27e5ee984f70dd29340f63efa38962136843` | 330 / 681,406 / `5d0aa3f9a853d14834e717674e5d264fd1539af49e92c4591113c42f50267da5` |
| `c-mask58-bank` | `e9c263c9b2904a39a2a0bb87f10a39aff35a2872ee6d371c2b79ded1b2c2a167` | 10 / 1,855,063 / `e6b652804016e386bd70cce05b01342be78daca0fb36ab10b1c50e58dc2b2050` |
| `c-prefix-cut` | `f3b041172acfb7622ad269c0637ec1b65cd0251b2a79c61f8d0868f5de757b8a` | 64 / 110,196 / `8c9c3a1c1fe4caa1a13987d8acf4a785f6cd9df345a11e3e4fd1e75fb2c15a87` |
