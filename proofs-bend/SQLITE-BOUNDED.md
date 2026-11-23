# Native SQL returns with positive bounded duration

[BOUNDED-SUFFIX-REUSE.md](BOUNDED-SUFFIX-REUSE.md) subsequently tests the stricter
C target at four actual openings with thirteen placements left. All native and
bank-assisted queries remain UNKNOWN. Its separate capped host store reuses a
checked C2 policy with extra budget under fresh actual/SQL/canonical checks;
the native runner, source identities and accepted checkpoints are unchanged.

The separate native SQL runner can now stop at an admitted exhausted-bag
boundary before its horizon. Five fourteen-placement searches remain **UNKNOWN**.
Four captured intermediate subgames pass full checks, and a composition control
covers **25,401,600 ordered bag pairs in 3,976 rows**. No new full root is accepted
or installed: the checkpoint remains **718 READY / 984,706 NEEDS**, with empty
selected closure. Infinite play from empty remains open.

This extends [NATIVE-PREFILTER.md](NATIVE-PREFILTER.md). Existing exact-duration
SQL/native/JS runners, Game, public laws/proofs and toolchain pins are unchanged.

## Duration and interface

`research/SqliteBoundedDag.bend` overlays the existing pure `NativeDag` machine.
Only visits below the root may finish early. At a bag boundary, or the final
depth, IO supplies exact membership in the fixed SQL family. A missed boundary
with positive remaining depth resumes search; a final miss fails that branch.
An already-admitted root still has to respond to every available current piece.
Successful early leaves are delivered directly and never inserted into the
memo as zero-move winning programs. Completed positive program rows retain their
actual moves and references. A fresh machine/cache belongs to one target and
duration mode for its entire query.

`SqliteBoundedDagMain.bend` owns IO, and `sqlite-bounded-dag.mjs` validates and
streams the native output. Both require explicit bounded-duration metadata.
Missing/null/exact/unknown producer modes cannot be accepted as bounded. The
current SQL adapter admits only bag zero with all ten full columns <=255; the
intermediate game still has twenty playable rows. Current-piece choices precede
future draws, preserving the online quantifiers and no-lookahead rule.

From the repository root, after creating a fresh artifact directory:

```sh
mkdir -p artifacts/my-bounded-search
proofs-bend/scripts/bend proofs-bend/Tetris/Game.bend \
  -o artifacts/my-bounded-search/game.mjs
proofs-bend/scripts/bend proofs-bend/research/SqliteBoundedDagMain.bend \
  -o artifacts/my-bounded-search/native
bun --smol --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/sqlite-bounded-dag.mjs \
  --native artifacts/my-bounded-search/native \
  --engine artifacts/my-bounded-search/game.mjs \
  --database artifacts/external-exact-return/target.sqlite \
  --filter artifacts/external-phase-six/filter.json \
  --out artifacts/my-bounded-search/query \
  --depth 14 --work 64000000 --cache 13 --wall 50
```

The default root is empty with bag mask 127. `--start` supplies ten full column
words followed by the remaining bag mask. From an exhausted-bag root, horizon
fourteen allows actual returns after seven or fourteen placements. `--filter none`
selects raw SQL. The validated conservative filter, exact SQL on every possible
hit, and full-word guards are unchanged. Search order may explore a second bag
before trying another first-bag placement; a larger horizon need not resolve an
earlier UNKNOWN within a fixed work budget.

## Checking without expanding order paths

`check-sqlite-bounded-dag.mjs` replays every stored row against the actual compiled
Game, verifies descending ranks/full successor states/all permitted pieces, and
collects the complete terminal leaf Atlas. A postorder BigInt duration histogram
counts logical terminal prefixes. Each prefix is weighted by its legal extensions
to the horizon; their sum must equal the complete legal horizon order count.
This avoids enumerating every ordered bag pair. The independent Python harness
checks every complete leaf against read-only SQL with an eight-MiB page cache;
database hashing streams in 64-KiB chunks. Canonical compiled Bend then checks
the entire graph against that exact leaf Atlas. Removing a reachable leaf and
replacing every leaf bag by 127 must both reject. An exact checker cannot
substitute for the bounded checker.

To check a positive discovery report, compile
`Rules/BoundedReturnDag.bend` to a module, then run:

```sh
python3 proofs-bend/research/check-sqlite-bounded-dag.py path/to/query \
  --accept path/to/query/report.json \
  --engine path/to/pinned-game.mjs --checker path/to/bounded-checker.mjs
```

The query directory must have no existing validation logs with the same names.
Keep earlier receipts in a separate retained directory for a fresh recheck.
The additional standard bounded Boundary receipt, disk reachability extraction
and exact `(state,duration)` census remain required before checkpoint installation.
Captured subgames are separate claims from their UNKNOWN source roots.

The native search retains the existing cache power 0..16, 65,536 emitted-row cap,
eight-MiB trace/table caps, 2,048-byte line buffer, 4,096-character stderr retention,
U32 work bound and sixty-second wall maximum. Every non-WIN/fault/cap stays
UNKNOWN without an accepted table. The extra duration checker materializes one
capped graph, leaf Atlas and at most seventy duration counts per node; the
canonical compiled check also materializes its graph. This is finite storage,
not a proved aggregate process-memory bound or a disk-streaming-only pipeline.

## Finite controls and actual search evidence

Run the standalone native gate from `proofs-bend/` with a fresh path:

```sh
make test-sqlite-bounded-dag SQLITE_BOUNDED_OUT=../artifacts/fresh-bounded-check
```

Eight O/O-I graphs cover raw caches 0/1/16 and two all-positive-filter controls.
All pass complete actual/SQL/canonical leaf-Atlas checks and both full controls.
Tests also cover positive root progress, continuation after a missed boundary,
work/byte/wall limits, database errors, invalid parameters, mode substitutions,
corrupt/wrong-database filter descriptors and an altered legal move whose updated
table hash passes integrity but whose leaf fails exact SQL membership.

The actual cohort freezes the highest-incoming NEEDS root in each of phases
0/2/4/6/8 from the 718-program checkpoint. Four workers use fresh fourteen-step
machines, 64m native work each, cache thirteen and fifty wall seconds. All five
exhaust work and remain UNKNOWN: 83,723,632 Game calls / 38,796 physical SQL
lookups / 414 emitted rows. Driver time is 27.38 seconds under concurrent
regression work; this is not a scaling or performance comparison. No attempts,
states, edges or selected programs are inserted into the checkpoint.

Four root-reachable subgame projections pass fresh full actual/SQL/canonical
acceptance, rejection controls, standard bounded Boundary checks and matching
disk census. Their rows/actual durations/distinct leaves are respectively
21/4/2, 26/4/4, 154/5/25 and 1/1/1. The last has declared horizon eight but
returns after its one remaining piece; it does not play a second bag.

The mixed-duration control composes two already-accepted programs at one
matching complete endpoint. It is a host transformation, not native discovery
or a new accepted root. Its 3,976 reachable rows have 5,034 logical seven-step
prefixes and 30,240 fourteen-step paths:
`5034 * 5040 + 30240 = 25401600`. All 968 exact leaves pass independent SQL and
full canonical acceptance/controls. Standard bounded checking and disk census
agree, with 475 seven-step and 1,281 fourteen-step physical terminal edges.
Physical edges, logical prefixes and distinct leaves are different counts.

## Evidence, gates and open work

Evidence is retained under ignored `artifacts/native-sql-bounded/`, including
the complete cohort, UNKNOWN prefixes, captures, composition provenance,
receipts/census, rejected controls, source snapshots and final audit/manifest.
The initial unsupported `Nat.is_zero` and reusable-pattern-binder build errors
are retained and corrected. No game rule, target, public law or proof limit changes.
A receipt-refresh output-name collision is also retained; fresh log names keep
both earlier receipt sets intact. Final checks use the delivered streaming-hash
harness, with earlier source versions and receipts retained separately.

Full `make test`, `make test-native-return`, `make test-sqlite-dag`, the new
bounded SQL gate and the pure overlay's ordinary check pass. The unchanged
filter's all-member/differential evidence remains in `NATIVE-PREFILTER.md`;
it is bound to the same sources/data/target, rather than claimed as a fresh run.
Ordinary proof limits remain ten CPU / sixty wall seconds. Optional kernel,
external lawcheck/statechart, GPU and root Cargo/merge gates remain unrun.
Native runtime/compiler/host/file/decoder correctness, formal Rust correspondence,
hard memory, complete safe-family closure and guaranteed entry into that closed
family remain open. The next search obligation is still a complete online
continuation from unresolved boundary roots and eventual closure across all phases.

Timed cohort command RSS is 49.58–58.14 MiB. Compilation reaches 651.09 MiB
in the retained checks. These are component observations, not aggregate or hard
memory bounds; native/host timing is not a new throughput claim. The checkpoint
retains SHA `69e2a963197bf66b3375dc077d94e4eae5439f6264a84c46c92150a2155ccf1b`.
The mixed report has SHA
`7948c600c4e874605a914f16082791130dd1deb3b7dcbcbeaca96638a0cc62be`.
The 888-file retained manifest (9,180,112 bytes) is
`artifacts/native-sql-bounded/manifest.json`, SHA
`557793c2e9a8abaef402df6a7a8ff9e5724f5aca7ff79feaa8e847318beb667e`.

[POOLED-CLOSURE.md](POOLED-CLOSURE.md) subsequently checks all move alternatives
in the old program-state corpus, finds no closed subset there, and freezes an
expanded candidate. Its new experiments preserve this checkpoint and evidence.
