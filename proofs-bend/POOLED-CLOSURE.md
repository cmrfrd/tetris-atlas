# All-move closure search over a finite state corpus

The 718 selected programs supply **1,540,429 distinct complete states**. After
evaluating every available current piece and all forty move codes, and checking
the results independently, this corpus has **no nonempty policy-closed subset**.
This is stronger finite evidence than the earlier failure of the selected moves:
alternative legal placements within the same corpus do not repair closure.
It is a compiled-Bend/host computation, not a new literal or kernel proof.
A fresh 1,651,505-state enrichment also has empty closure after full independent
move-set and ranked-witness checks.

The later 1,659,944-state extension in [DISK-SUFFIX.md](DISK-SUFFIX.md) adds the
seven accepted suffix-program tables. Fresh replay of all 145,941,840 moves and
a separate import/rank audit also find no nonempty closed subset. Its result
is scoped to that exact expanded corpus; no old negative is transferred.

This does not make these Tetris states losing. A successful strategy must leave
this particular corpus. Infinite play and entry into a certified safe set remain
open. Its source checkpoint stays byte-identical at **718 READY / 984,706 NEEDS**.

[BOUNDARY-INTERFACE.md](BOUNDARY-INTERFACE.md) extends this finite exclusion to
the union with all 986,580 frozen boundary candidates, without materializing
another million intermediate nodes. That 2,637,367-state union also has no
nonempty closed subset; new intermediate states are required.

## Exact state universe and online quantifiers

The frozen universe unions every stored state from the 718 selected seven-piece
programs, their exhausted-bag roots, and actual `Game.init()`. It deduplicates
2,173,039 physical source rows into 1,540,429 states. Source program/report/table
hashes are checked; all 718 root contracts retain their complete words.

Keys are eleven little-endian U32 words: ten columns followed by the bag mask.
The compact height-eight/exhausted-bag key is unsuitable for intermediate nodes.
Init's bag 127 and an exhausted empty board's bag zero remain distinct. No
future order, hold slot, truncated columns or rank-based state identification
is introduced. The actual twenty-row Game supplies draws and hard-drop outcomes.

At each state the environment chooses an available current piece. A policy can
then choose one legal move before another draw is known. Closure requires such
a response for **every** available current piece. Equal complete states may share
work; no later piece determines an earlier move.

## Bounded parallel expansion and independent replay

`research/expand-state-universe.mjs` reads an immutable SQLite universe using an
eight-MiB page cache, no mmap and file-backed temporary storage. Each chunk has
at most 2,048 states. It evaluates all forty move codes for each actual drawable
piece, deduplicates identical successors per piece, and retains exact successor
IDs only when the complete successor is in the universe. Missing successors
are outside this candidate family, rather than declared losing in Tetris.

Twelve-byte records contain parent ID, child ID and `40*piece + move`. Per-chunk
binary output is capped at eight MiB. The worker supports at most thirty-two
chunks per invocation; this experiment uses sixteen and four workers, with a
fifty-wall-second command limit. Completed output paths cannot be overwritten;
incomplete files and receipts remain separate. Engine, source, adapters and
universe identities are bound. The engine digest is pinned to this Game revision.

`check-state-universe.mjs` independently uses nested rotation/column constructor
loops to regenerate the entire successor set for each chunk. It checks exact
equality, permitted pieces, admitted states, ID/range/size bounds and hashes.
It binds the actual database and compiled Game before replay. An omitted action
or forged successor must fail even when its table digest is updated.

The complete 753-chunk pass evaluates **118,600,280 Game calls** and retains
**2,947,362 distinct parent/piece/successor alternatives**. The delivered checker
repeats every move and matches every set. The promoted producer also reproduces
all four real pilot binary shards byte-for-byte. Full prototype expansion and
its source snapshots are retained; the public producer adds metadata/resource
guards and refuses existing final output files.

From the repository root, one worker slice is:

```sh
bun --smol --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/expand-state-universe.mjs \
  artifacts/pooled-closure/universe.json path/to/pinned-game.mjs \
  artifacts/fresh-expansion/worker-0 0 16 4
```

The final arguments are first chunk, chunk count and stride. Other lanes start
at 1/2/3; later waves start at 64/65/66/67, and so on. One successful slice is
not a complete universe pass. Require exact, nonoverlapping coverage of every
chunk and its independent replay before accepting a closure result. The frozen
controller and receipts under `artifacts/pooled-closure/` reproduce this cohort.

The universe schema is `nodes(id INTEGER PRIMARY KEY, state BLOB UNIQUE)` with
exactly 44 bytes per state and dense IDs 1..N. The descriptor binds the database
hash and node count, capped at two million. The action-summary protocol records
every chunk receipt and a complete status only after full coverage; the retained
action graph is capped at twenty million edges. Source admission, exact draw
coverage and metadata are checked rather than inferred from labels alone.

## Disk-backed closure and a separate exclusion witness

`close-state-universe.py --base <corpus> --seconds 45` imports the frozen action
summary and builds reverse edges and a count for each available state/piece
obligation. It initially removes states with a zero-response obligation. Each
removed child decrements its still-active parents' counts; a parent is removed
when any permitted piece has no remaining response. No unprocessed or partially
imported graph is accepted. Capped slices return `PARTIAL_UNKNOWN`; resumption
requires identical source, universe and action-summary identities.

Every removal records a permitted adversarial piece and a strictly ordered rank.
`check-state-universe-exclusion.py` does not rerun the deletion queue. It matches
every imported database edge against the independently replayed raw shards,
checks that every universe state has exactly one removal witness, the chosen
piece is available, and **every** retained response to that piece has an earlier
removed child. Combined with complete actual Game move-set replay, these ranks
rule out continuing legal non-losing play forever inside this exact corpus,
regardless of the player's choices/history.
The actual initial state is included explicitly in that audit.

Both the prototype and delivered closure implementation eliminate all 1,540,429
states. The delivered pass completes in 41.72 observed seconds; no policy is
exported. These timings are component observations, not a worker-scaling study.
A nonempty result would remain an untrusted candidate until separate actual
Game/visible-turn/closure checking and the required Bend acceptance. The generic
conditional survival laws do not turn an empty output into a safe-set witness.

For an empty candidate, run the separate witness check with matching complete
coverage, action-summary and closure receipts:

```sh
python3 proofs-bend/research/check-state-universe-exclusion.py \
  artifacts/pooled-closure/universe.json \
  artifacts/pooled-closure/expansion/summary.json \
  artifacts/pooled-closure/public-independent/report.json \
  artifacts/pooled-closure/public-closure/closure/progress.json \
  artifacts/fresh-corpus-exclusion.json
```

## Earlier READY-target attempts

`artifacts/ready-directed/` first freezes only the 718 READY boundary states as
a separate exact SQL target. The complete native filter gate passes all 718
members, 10,000 differential cases and malformed/short controls. The selected
empty-board policy has 1,152 distinct exits, only 500 of them READY. One root
per phase, selected by greatest READY-exit fraction, is tried at exact seven and
bounded fourteen placements. All ten exhaust 64m native work and stay UNKNOWN.
The empty root uses actual bag 127. No main state or target is changed.

Of the 718 target boards, 709 have solid columns. A private pruning pilot checks
all 709 against compiled Potential and canonical SolidBoundary, obtaining zero
potential throughout. Its private overlay uses the existing proved solid-return
cutoff; its header/controller explicitly identify that pruning. A tight legal I
control at the factor-four boundary accepts, a strictly excessive potential
control makes zero Game calls, and positive root progress is retained. The pure
overlay passes ordinary checking; Game and public proofs are unchanged.

Five seven-placement producer searches finish with negative verdicts; five
fourteen-placement searches exhaust work. **All remain UNKNOWN** because these
producer negatives have no independent negative certificate. They are distinct
from the fully replayed pooled-graph exclusion above. The nine other READY
boards are absent only from that separate solid target, never excluded from
the main worklist or ultimate goal.

## Expanded candidate, memory and gates

The next frozen universe adds all successful immediate responses from the 718
READY roots: **201,040 Game calls / 111,076 new states**, all with six pieces left.
It retains every old state and ID and now has **1,651,505 states**. Its source is
`artifacts/pooled-closure-next/universe.json`, database SHA
`0fe728d395ae6442335c0e5c9cfa58b2911045c7603395342d5ffa644cc047a5`.
Its fresh complete pass evaluates 145,258,520 moves and retains 3,072,802
alternatives. Independent constructor-loop replay, full closure and the separate
import/rank audit pass, again finding no nonempty closed subset. No earlier
removal or target-specific negative transfers. Initial entry and the main
worklist remain unchanged. Both exact families must be broadened before this
approach can produce a survival certificate.

| Corpus | States | Game calls per complete pass | Alternatives | Closed subset |
|---|---:|---:|---:|---:|
| Old program-state union | 1,540,429 | 118,600,280 | 2,947,362 | 0 |
| All READY first responses added | 1,651,505 | 145,258,520 | 3,072,802 | 0 |

The first universe occupies 174,825,472 database bytes; raw alternatives occupy
35,368,344 bytes. Delivered closure uses 235,712,512 database bytes. Expansion
command RSS is 75.38–81.11 MiB; delivered replay is 63.69–76.88 MiB; delivered
closure is 67.92 MiB. The maps are chunk-local and SQLite counters/queues live
on disk. Compilation and other gates are separate costs. Neither component RSS
nor entry/file limits prove a hard aggregate process-memory bound.
The second pass has 76.39–81.09 MiB expansion-command RSS, 64.00–172.13 MiB
replay-command RSS and 70.08 MiB closure-command RSS. The larger replay peak is
retained as a performance lead; no memory optimization or hard bound is inferred.

Run `make test-state-universe STATE_UNIVERSE_OUT=../artifacts/fresh-world-check`
from `proofs-bend/`. Finite actual Game controls cover seven states / 1,400 moves,
including bag-zero refill, actual init, aliases and ceiling loss. Wrong-child,
omitted-action, range and byte-cap mutations reject; existing output is preserved.
The real tiny Game corpus also passes full closure/exclusion checking. Altering
an imported move or choosing an unavailable adversarial piece rejects, even
with a freshly recomputed database digest.
Abstract controls cover a closed cycle, adversarial failure, an alternate-action
repair, an empty fixed point and same-source resumption. Their synthetic graph
edges are explicitly **not** Tetris transition witnesses.

The new gate, complete delivered all-move replay, delivered full closure,
independent exclusion audit and native exact/bounded/frontier regression pass.
Both corpus exclusion receipts use the delivered independent checker, which
matches every imported edge as well as the earlier-rank witnesses.
The initial Uint8Array/Buffer mismatch is retained and corrected; no failed
pilot is a Tetris result. Prior ordinary 114-law/default evidence applies to the
unchanged Game/public proof closure; ordinary limits remain ten CPU / sixty wall
seconds. No new laws or proof terms are claimed. Kernel, external skill tools,
GPU and root Cargo/merge gates remain unrun. Rust/host/file/decoder/compiler
bridges, a hard memory bound, a nonempty safe family and guaranteed entry into
it remain open. Evidence, source versions and manifests are retained under
ignored `artifacts/ready-directed/` and `artifacts/pooled-closure/`.

## External construction assumptions

The [FUN 2024 paper](https://drops.dagstuhl.de/storage/00lipics/lipics-vol291-fun2024/LIPIcs.FUN.2024.16/LIPIcs.FUN.2024.16.pdf)
discusses a seven-bag perpetual strategy with hold and three preview pieces in
Section 5. Its arbitrary-sequence lower-bound construction uses SZ padding in
Section 2.1. The [community construction](https://harddrop.com/wiki/Playing_forever)
also explicitly assumes hold and previews. Inference for this project: those
results establish neither survival nor impossibility under our no-hold,
no-preview seven-bag contract. An inspected
[tiling repository](https://github.com/KJH-code/tetris-dynamic-tilings) describes
fixed-arrival and hold-enabled tools; those supply no all-order online witness
here. Sources were reviewed on 2026-11-22; no external code or dependency is
imported, and the target rules remain unchanged.

## Retained manifests

| Directory under `artifacts/` | Files | Bytes | Manifest SHA-256 |
|---|---:|---:|---|
| `ready-directed` | 199 | 5,801,510 | `802d3f883dd8fb357a9a5674924465591f6e6ee55d3a9c48075f72f0e9217c38` |
| `pooled-closure` | 3,381 | 713,405,260 | `6ad58ac4785dd6d3e75f6a95fe1300c675d187e99ea67c02725f932def05aa02` |
| `pooled-closure-next` | 2,500 | 481,924,671 | `8f81a1124d1e77004440d2ab7c925faa2b1078c2f971714b90fe449e63d82602` |

Each directory contains `manifest.json`. Large database copies, source versions,
failed controls and earlier receipts remain local and ignored by Git.
