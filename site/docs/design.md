# Tetris Atlas site — design

Agreed in conversation on 2026-12-18. Items marked *(call)* were decided by
the author of this document and not discussed; correct them freely.

## Intent

An art piece that exhibits the solution to Tetris. One game plays without
end against every draw, computed live in the visitor's browser. Supporting
visualizations are readings taken from that same game. Nothing on the page
is illustrative: every mark comes from the real strategy and the real set
of boards.

## What this increment builds

```text
      ┐                    ┌    ┌────────────────────────────────────────┐
      │        ░░          │    │  ·    ░▒░        ·          ░▒▓▒░     ·│
      │        ░░░░        │    │      ▒▓█▓▒           ╭────────●        │
      │                    │    │                      │                 │
      │      ██          ██│    │        ╭─────────────╯                 │
      │████  ████    ██████│    │  ○─────╯  ░▒▓▒░                        │
      └────────────────────┘    └────────────────────────────────────────┘

       I  J  L  O  S  T  Z       ○ empty board                ● last rest
       ─     ░     ─  ─

       pieces        48,213      resting boards                 1,045,374
       bags           6,888      visited this game                  6,214
       lines         19,283
```

- **The board.** 10 columns by 20 rows, two walls and a floor, no grid and
  no annotation. Settled cells are one dark mass. The live piece is the only
  light thing: it appears above its column, holds, drops and darkens.
- **Under the board,** in a column exactly as wide as the board: the bag as
  seven letters (played ones struck through, the current one lit), then
  three counters with labels on the left edge and digits on the right.
- **The map,** to the right, a square as tall as the board. Every board the
  game can rest on between bags is a point. The marker moves only when a bag
  ends, and a line joins consecutive rests.
- **Under the map,** a block mirroring the one under the board: a legend and
  two counts.

## Goals

- The game shown is the real online strategy, reproducing the native
  `rule-player-ready` move for move.
- It runs indefinitely in a browser tab without stalling the page.
- It is one static file with no server behind it.
- The page reads as one composed object on a desktop screen and stays whole
  on a phone.

## Not in this increment

- The "every answer" panel, the height strip, and letting the visitor force
  a draw.
- Zooming the map.
- Any written account of the proof, or any claim about it. The page carries
  a title and labels only.
- Hosting it anywhere. The build needs no host.

## What would make it a failure

- A recorded or looping game presented as live.
- Any drawn element that is not derived from the game or the board list.
- A look borrowed from the arcade game: its piece colours, logo or frame.

## Decisions

- **Which boards the map shows** *(call)*: the 1,045,374-board set that
  `rule-player-ready` plays in, because the map must show where this game
  can actually rest. The 4,628,646-board family needs a player sized for
  its full list, which has not been built for the browser.
- **Who draws the pieces:** a fair shuffle of each seven-piece bag, fresh on
  every visit.
- **Map addressing** *(call)*: the left five columns, read from the left
  wall inward, give x. The right five, read from the right wall inward, give
  y. Mirroring a board then swaps x and y, so the map is symmetric about its
  diagonal and the game's left-right symmetry is visible. The empty board is
  the bottom-left corner.
- **The trail** *(call)*: the last 35 jumps are drawn as straight lines that
  fade with age, each cased in paper so it reads across dense parts of the
  map. Older rests are counted but not drawn: marked as points they could
  not be told apart from the map's own ink.
- **Pace** *(call)*: about 0.8 seconds per piece. With reduced motion
  requested, pieces are placed without the drop or the flash.
- **Title** *(call)*: `Tetris Atlas` at the top left, on the board's left
  wall.
- **Bags counter** *(call)*: bags opened, so it reads 1 during the first bag.

## Design system

Made with the frontend-design skill. Every screen, now and in later
increments, is built from this section and nothing outside it.

**Principles**

- One unit. The board cell is the unit of the whole page. Every size,
  gap and line height is a whole number of cells or a fixed fraction of one.
- One "now" colour. Chalk marks what is happening at this instant and is
  used for nothing else.
- Nothing decorative. Every mark is the game, the board list, or a label
  for one of them.
- Only the game moves. No page-load animation, no hover effects.

**Colour** — three colours and one tint

| Name | Value | Used for |
| --- | --- | --- |
| Paper | `#7E8B90` | the ground, everywhere |
| Graphite | `#161C1F` | settled cells, map points, lines, all text |
| Graphite soft | `#4A5458` | played bag letters, the older end of the trail |
| Chalk | `#F6F4EE` | the live piece and its bag letter's cell, rows as they clear, the map marker |

Graphite on paper measures 4.9:1 and chalk on paper 3.19:1. Dark means
settled, light means now, and both sit on the same mid-tone sheet. Pieces
carry no colour of their own; shape identifies them.

**Type** — STIX Two Text, self-hosted, regular and italic only, no bold

| Role | Size | Line |
| --- | --- | --- |
| Text: labels, counters, bag letters | 0.62 cell | 1 cell |
| Title | 1.24 cell | 2 cells |

Italic is reserved for piece letters, the way variables are set in a
proof. Numbers use tabular lining figures. Sentence case throughout.
Text is left-aligned; counter digits are right-aligned to their block.

**Space** — whole cells, with one exception

| Distance | Cells |
| --- | --- |
| Page margin | 2 (1 when stacked) |
| Title to board | 1 |
| Board to map | 2 |
| Board to bag row, bag row to counters | 1 |
| Between bag letters | ½ |

Seven one-cell bag letters with six half-cell gaps span the board's ten
cells exactly. The letter of the piece in play sits on a chalk cell, the
same square as on the board, with the letter in graphite so it stays
readable. The whole composition is centred in the window.

**Line** — one stroke weight, `max(1px, cell / 14)`, in graphite, for the
walls, the floor, the map frame, the trail, the ring and the strike-through.
The keyboard focus ring is the same line doubled. A trail line is cased in
paper three lines wide.

**Shape** — squares, plus one disc (the map marker) and one ring (the
empty board), both a quarter cell in radius on the map and in its legend. No rounded corners, no shadows, no gradients, no cards.

**Words** — the title `Tetris Atlas` and seven labels: `pieces`, `bags`,
`lines`, `empty board`, `last rest`, `resting boards`, `visited this game`.
Two notices replace the counters when something is wrong: `The board list
didn't load. Reload the page to try again.` and `The game stopped. Reload
the page to start again.`

**Review against the usual defaults.** The first proposal was checked
against the looks the skill lists as generic, and two things changed:

- The chalk-yellow line-clear accent was removed. Clearing rows now flash
  in chalk, which keeps the rule that light means now and leaves one fewer
  colour.
- Paper was darkened from `#8A979B` to `#7E8B90`. On the lighter tone the
  live piece measured 2.74:1 against the ground, below the 3:1 floor.

The thin lines and square corners stay because they are the well and the
cells themselves, not page chrome.

**Keeping it consistent in code.** All of these values live in one tokens
module and are published as CSS custom properties. A test fails the build
if any other file contains a raw colour or a pixel font size.

## Approaches

How the game gets into the browser:

1. **Port the player to TypeScript** — chosen. The online selector is small:
   the hard-drop game, a base-7 board key, a membership set decoded from a
   568,391-byte gap stream, and a seven-ply search with one pruning test.
   A recorded 3,584-piece native game gives an exact move-for-move check.
2. **Compile the native player to WebAssembly.** Rejected: the executable is
   Bend-generated C driven through `fork`, pipes and a macOS digest call,
   none of which exist in a browser.
3. **Replay recorded games.** Rejected: a recording ends, and the piece is a
   game that does not.

## Constraints

- **Purely static, no server.** The build is a single self-contained
  `index.html` with the script, worker, styles, fonts and board list inlined.
  It runs when opened from disk and makes no network request. Any static
  host can serve the same file unchanged.
- TypeScript, as requested. Vite, Vitest and no UI framework *(call)*.
- The site lives in `site/` on branch `feat/atlas-site` and does not touch
  the Rust workspace.
- Two data files are committed with the site: the board list (568,391 bytes)
  and the recorded game used as a test fixture (122,631 bytes). The project
  guide forbids committing generated data unless asked, so approving this
  design is that request.
- The repository ignores `data/`, `*.bin` and `*.png`; site assets avoid
  those names.

## Left to the builder

Canvas drawing details, the exact density-to-ink curve for map points, and
the internal representation used inside the search.
