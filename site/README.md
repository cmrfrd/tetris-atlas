# Tetris Atlas site

One page that plays a single game of Tetris without end, beside a map of
every board that game can rest on between bags.

The game is computed live in the browser. After each piece is revealed, the
page searches the rest of the bag for a placement from which every possible
order of the remaining pieces can still be played through to a resting
board. Nothing is recorded and nothing loops.

```text
      │                    │    ┌────────────────────────────────────────┐
      │        ░░          │    │ ▒▒▒ ▒▒▒ ▒▒▒ ▒▒▒ ▒▒▒ ▒▒▒ ▒▒▒            │
      │        ░░░░        │    │ ▒▒▒ ▒▒▒ ▒▒▒ ▒▒▒ ▒▒▒ ▒▒▒ ▒▒▒            │
      │                    │    │ ▒▒▒ ▒▒▒ ▒▒▒ ╭──────●▒▒▒ ▒▒▒            │
      │      ██          ██│    │ ▒▒▒ ▒▒▒ ╭───╯ ▒▒▒ ▒▒▒ ▒▒▒              │
      │████  ████    ██████│    │ ○───────╯ ▒▒▒ ▒▒▒ ▒▒▒ ▒▒▒ ▒▒▒          │
      └────────────────────┘    └────────────────────────────────────────┘
       I  J  L  O  S  T  Z       ○ empty board                ● last rest

       pieces        48,213      resting boards                 1,045,374
       bags           6,888      visited this game                  6,214
       lines         19,283
```

- **The board** is the full 10 by 20 well. Settled cells are dark; the piece
  in play and rows as they clear are light.
- **The bag row** shows the seven pieces: struck through once played, on a
  light cell while in play.
- **The map** has one point for every resting board. The left five column
  heights, read from the left wall inward, give x; the right five, read
  from the right wall inward, give y. A board and its mirror image swap
  coordinates, so the map is symmetric about its diagonal. The marker moves
  only when a bag ends.

## It is one static file

`npm run build` writes a single `dist/index.html`. The script, the worker,
the styles, the fonts and the board list are all inside it. It makes no
network request and runs when opened straight from disk; any static host
can serve the same file unchanged.

```text
   dist/index.html
   ┌──────────────────────────────────────────────────────────┐
   │  page                         worker (inlined)           │
   │  ┌────────────────────┐       ┌────────────────────────┐ │
   │  │ runner: one piece   │ next  │ board list  568 KB     │ │
   │  │ at a time           │──────▶│ game rules             │ │
   │  │ board canvas        │ step  │ move selector          │ │
   │  │ bag row, counters   │◀──────│ shuffled bags          │ │
   │  │ map canvas          │◀──────│ map point counts       │ │
   │  └────────────────────┘ raster └────────────────────────┘ │
   └──────────────────────────────────────────────────────────┘
```

## Run and check

Developed and checked with Node 25 and npm 11.

```sh
npm install
npm run dev          # local development server with reload
npm run typecheck
npm test             # about 15 seconds
npm run build        # writes dist/index.html
```

Longer checks:

```sh
GOLDEN=full npm test                               # every recorded move, 100 bags
BENCH=1 npx vitest run tests/bench-player.test.ts  # selector speed
```

## What the tests establish

- **The game rules reproduce a recorded native game.** The
  engine reproduces every board, line count and bag mask of a 3,584-piece
  game recorded from the native `rule-player-ready`.
- **The selector matches the native player move for move.** The first 350
  moves are compared by default and all 3,584 with `GOLDEN=full`.
- **The board list is the pinned one.** It is checked by length and SHA-256
  before the game starts, and the page shows a plain message if it differs.
- **The look stays consistent.** Colours, type sizes and spacing live in
  `src/ui/tokens.ts`; a test fails if another file holds a raw colour, a
  pixel font size, a rounded corner, a shadow or a gradient.

## Layout

```text
src/engine/   game rules, board list, move selector, session, worker
src/ui/       tokens, layout, timeline, runner and the three views
src/family/   leaf.gaps, the board list
tests/        fixtures/ready-game.txt is the recorded native game
docs/         design.md and plan.md
```

## Build the optional graph index once

The web app does not generate the graph at startup. The Rust builder uses
the workspace game and the repository's pinned Rust toolchain. Generation
is an offline job that takes hours and multiple gigabytes of disk and RAM.
Keep its output under `artifacts/`. Use a fresh directory when changing
the placement policy or game rules.

```sh
export ATLAS_GRAPH="$PWD/../artifacts/explorer/graph"
export CARGO_TARGET_DIR="$PWD/../artifacts/explorer/target"
export RAYON_NUM_THREADS=6
cargo build --locked --release --manifest-path graph/Cargo.toml
builder="$CARGO_TARGET_DIR/release/atlas-graph"
"$builder" replay
"$builder" walk "$ATLAS_GRAPH" 144
"$builder" index "$ATLAS_GRAPH"
```

The limit bounds the number of breadth-first layers. A nonempty frontier
at the limit is an incomplete traversal. Rerunning `walk` resumes from the
last finished layer. The `index` command replays all stored moves, requires
closure and then publishes the range index. Run `check DIR` for a separate
read-only replay. During generation, `preview DIR N` makes the first N
finished layers available in a partial index. Never use a preview
as a completion record.

The full graph for the shipped policy occupies about 11.2 GiB on disk.
Lowering `RAYON_NUM_THREADS` limits
CPU use during generation. Each worker has a bounded search cache. The
largest frontiers still need several gigabytes of shared memory.

## The two data files

Both were copied from the `experiment/rule-player` worktree on 2026-12-18.

| File | Bytes | What it is |
| --- | ---: | --- |
| `src/family/leaf.gaps` | 568,391 | The resting boards `rule-player-ready` plays in: 522,780 stored, 1,045,374 counting mirror images. SHA-256 `ecfbe731f7daa8e7cb470a328fbbe70e56521b2cdeb820a8ea327ba3d28285b3` |
| `tests/fixtures/ready-game.txt` | 122,631 | `READY`, then the native player's answer to each of 3,584 pieces |

## What this page does not claim

The page shows a strategy playing; it does not prove anything by itself.
That this set of boards is closed, so that the game can always continue,
was established outside this directory by exhaustive native replay and by
the Bend proofs. The tests here show only that this TypeScript port agrees
with the native player on one recorded game. See `docs/design.md` for what
is in and out of scope.
