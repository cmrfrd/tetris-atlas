# Clearing predecessors and the remaining entry gap

The checked conditional hint bank now contains **122,701 distinct complete
states in 966 sources**. This adds the literal J suffix in [J-RETURN.md](J-RETURN.md)
and two independently checked clearing sources to the preceding 69,847-state
bank. It removes that bank's rank-four cell-phase obstruction, but the new
opening and phase-two boundary searches find no additional complete response.
Safe-family closure and infinite play remain open.

## Bounded inverse generation with clearing

The ignored producer `artifacts/c-clearing-predecessors/clearing.mjs` proposes
predecessors by inserting full rows into a child board, then subtracting a
translated canonical tetromino. Every inserted row must intersect the piece.
Each proposal must pass actual forward draw/play replay with exactly the
specified number of cleared lines and the entire eleven-word child state.
An AND join emits a parent only when it has a response for every available
current piece into a row of one lower rank. Responses depend on current state
and piece before later draws. The no-clear case remains included.

A 128-KiB word-spreading table constructs height-eight expanded columns;
per-child expansion data is discarded between children. SQL holds offers and
postorder accepted nodes. Both experiments restrict every parent to height at
most eight and **at most 28 occupied cells**. They use fresh output directories,
fifty-wall-second process-group limits, sixteen million actual Game calls,
65,536 positive rows, 262,144 offers per rank and an additional 64-million
geometric-candidate cap. An internal 45-second stop leaves room to write a
truthful partial report. SQL caches are eight MiB with no mmap and file-backed
temporary storage. These are explicit data/work limits, not a hard total-memory
or inverse-completeness theorem.

| Frozen terminal seeds | Rows by rank 1 / 2 / 3 / 4 | Actual Game calls | Result | Observed seconds |
|---|---|---:|---|---:|
| Empty board only | 292 / 2,585 / 2,992 / 212 | 2,978,251 | No rank-five row generated within this restricted construction | 6.37 |
| All 27 phase-zero C boards | 6,604 / 43,558 / 0 / 0 | 4,076,532 | Rank-three offer cap; remaining work UNKNOWN | 9.49 |

The capped source retains only 50,162 complete lower-rank programs. Partial
rank-three offers are not emitted or imported as positives. The empty source's
6,081 rows form a separate complete output of this restricted run; its zero at
rank five does not exclude a Tetris strategy, other inverse choices, larger
parents, different seeds or a longer horizon. No inverse completeness or
initial reachability of these rows is claimed.

A final read-only inventory finds **172 complete three-piece offer groups**
inside the capped source's retained 262,144 offers. They are not emitted or
accepted programs and are excluded from the bank totals. The next immediate
step is bounded materialization of these already complete groups, followed by
full independent acceptance; it does not require raising the offer cap.

## Acceptance and exact bank union

The unchanged public `check-suffix-root-bank.py` independently checks every
stored row, every actual response and complete successor, source admission,
postorder/rank conditions, all terminal SQL leaves, and an exact raw-byte index.
Every root separately passes the compiled **exact** Bend ReturnDag checker and
both full removed-leaf/wrong-bag controls. The two source verifiers use two
workers each, preserving four actual Game workers total. Later overlap between
the deeper search and default suite also preserves that total.

| Source | Rows | Largest projected root | Raw replay calls | Canonical-call upper bound |
|---|---:|---:|---:|---:|
| J suffix | 8 | 8 | 27 | 87 |
| Empty-seeded clearing | 6,081 | 15 | 30,592 | 160,020 |
| Phase-zero-seeded clearing | 50,162 | 3 | 187,440 | 542,508 |

Independent replay observes zero through three cleared lines on selected
clearing-source edges. The existing semantic gate separately includes a
four-line-clearing control. Large-source acceptance is finite compiled/host
evidence with unproved decoder/backend bridges; the small J witness also has
the ordinary literal proofs described separately.

The composite catalog adds three `exact-suffix-root-bank-v1` sources, each bound
to its complete fresh receipt. An independent raw-source reconstruction matches
the old-first exact SQL union, including row/source selection and no extras.
J contributes one new fact, the empty source 6,028, and the phase-zero source
46,825: **52,854 new facts**. Full disjointness with all 49,744 checked same-C,
current-bag negatives passes. Prior source bytes and the old bank stay intact.

The larger lookup index is not an eager program import. Search still charges
all generated/imported, unused and partial rows against the same 65,536-row cap,
with 32,768 memo entries, 4,096 sources maximum and eight source FDs. Source files
retain their 65,536-row/eight-MiB limits. No accepted backend or toolchain changes.

## What the searches establish

The empty-seeded source adds **212 rank-four phase-four states**, which were
absent from the old bank. Exact host phase arithmetic, using the existing
proved game-history cell equation, now admits all five even root phases
optimistically at cut four. The prior fixed-cut phase exclusion applies only
to its old bank; it does not apply to this expanded bank. Passing this necessary
counting test supplies no geometric connection or closed policy.

All 35 phase-two C roots are frozen from exact SQL keys. For each, seven
independent current-piece searches try an online prefix into the checked bank:

| Minimum reusable suffix rank | Queries | Workers | Search Game calls | Observed cohort seconds | Result |
|---:|---:|---:|---:|---:|---|
| 4 | 245 | 4 | 2,378,440 | 8.71 | All UNKNOWN |
| 3 | 245 | 2 | 38,784,409 | 121.78 | All UNKNOWN |

Every command remains below its four-million-search-call allowance and fifty
wall seconds, with no reported work/row/wall cap reason. The longer cohort is
many bounded commands, not one enlarged command. There is no accepted component
or whole boundary response from either cohort. Missed hints remain UNKNOWN;
neither result is a complete inverse, losing-game or unrestricted C-return
exclusion. No boundary checkpoint is installed.

A fresh initial cut-two regression permits fifteen million search calls per
command, reserving room below the sixteen-million-command ceiling for export
replay. With two workers it takes 59.17 cohort seconds and 15,044,674 search
calls. It again accepts only T27: the **same** 419-row certificate, 720 future
orders and 65 exact C leaves. Six other initial responses remain uncapped
UNKNOWNs. The complete normal origin/replay/SQL/full-control pipeline passes;
an additional fresh public all-row **exact** checker run passes for all 419
rows. The legacy initial acceptance harness uses its bounded checker with exact
host replay; this additional receipt makes the exact duration check explicit.
J reuses the new root and saves 176 calls in this single run. Differing
concurrency and unpaired timings establish no performance improvement.

The clearing sources terminate in cell phase zero; a fixed first bag from empty
ends in phase eight. Thus they do not by themselves provide the missing initial
response. A useful later initial-entry experiment would target phase-eight C
leaves and impose the necessary per-rank first-bag cell bound
`cells <= 4 * (7 - remaining)`, preserving all moves and UNKNOWN semantics.
Here remaining counts placements still needed to finish the first bag, with
zero at its terminal before any refill; it is not the effective next-draw mask.
Reachable-prefix intersections should guide further generation rather than
bank size alone. For closure, additional boundary continuations across all five
phases or variable-duration returns still need actual complete acceptance.
The same C and selected 730-READY / 984,694-NEEDS checkpoint remain fixed; the
earlier selected-policy closure result is unchanged and does not exclude a
larger family containing new states.

## Validation and evidence

The focused literal J proofs and three defects, complete default suite,
all three new-source full wrappers, exact composite/index/negative audit,
initial acceptance, exact T control and both complete phase-two cohorts are
the applicable gates. Ordinary limits remain ten CPU and sixty wall seconds.
Game, generic proof implementations, native/vendor/adapter sources and pins
are unchanged. Native integration, optional kernel/lawcheck/statechart/external/
GPU and root Cargo/merge gates are not run. Root guidance and `PERFORMANCE.md`
need no edit; no validated production optimization is delivered.

Raw outputs, scripts, receipts, command RSS and limitations remain ignored under
`artifacts/c-clearing-predecessors/`. `audit.json` binds final sources and data;
`files-manifest.json` binds this stage's file/byte/hash inventory. Explicit caps
and observed component RSS are not hard aggregate process-memory guarantees.
Producer-command RSS is 100.72–109.48 MiB; clearing-range commands are
70.98–99.09 MiB; phase-two cut-three commands are 81.45–86.33 MiB; initial
commands are 67.53–116.12 MiB. These are component observations on the retained
workloads, with no paired speed/memory promotion.

| Artifact | SHA-256 |
|---|---|
| Empty-seeded table | `820a9fc6bdacdbb3b4ea784b278220c55cecb7d648a029fc02f865e83fd53b43` |
| Phase-zero-seeded table | `b68a6373b3d5f06d11359ec4b710074acc517cc1990897b4662eb9a7240aaed5` |
| Composite catalog | `b5687cac85c32616f72258d4657c237a99a44506098be9b4a1d6ff5064759908` |
| Composite database | `853bbc4c16b7fe92db702867484354401632c54b1672546fc48d58cf4753237d` |

The final inventory covers 2081 files / 74773777 bytes.
Audit SHA-256: `ab3885d4c1c2e9776e5814ec48bef0fe3633a16aeb1693e8988d3ed72bf73a38`.
Manifest SHA-256: `9c936a8835636c4b34977f1a1ff98e2a862e7565d2bcd4af0282ffb83de5ba25`.
