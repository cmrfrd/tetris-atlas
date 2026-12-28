# Tetris Atlas

Explore a seven-bag strategy from the empty board. The board on the left
plays a live game. The graph on the right shows where each possible draw
can take it. The player chooses the placement after seeing the current
piece, with no hold or preview. This is a
[weak solution](https://en.wikipedia.org/wiki/Solved_game#Weak_solution)
for survival under these rules. The strategy works from the empty board
for every legal bag order. See [what was checked](docs/design.md#evidence-and-limits).

## Run locally

Use Bun. From the `site` directory run

```sh
bun install --frozen-lockfile
bun run dev
```

Open the URL Vite prints. Both the development server and `bun run preview`
pick up an existing graph in `../artifacts/explorer/graph`. Set
`ATLAS_GRAPH` to serve another directory. Reload the page after replacing an
index.

For a previously built graph, `bun run dev` is all you need to restart.
Editing the viewer, replaying a game or changing the layout reuses the
archive. Autoplay reads the manifest once and computes the current arrows
locally. Hovering over an indexed position starts a page read immediately.
Moving to another position cancels any pending preview.

To build the portable viewer, run `bun run build` and open
`dist/index.html`. This single file contains the game, fonts, worker,
strategy data and overview. It runs offline. To browse the individual
positions of the full graph, serve the page over HTTP with the optional
index described below.

## Explore

The explorer opens in **Interactive**. The center board matches the game
on the left. Each colored arrow shows where one possible draw leads.
The game starts playing unless you prefer reduced motion. In Interactive,
the highlighted bag letter, bold arrow and tinted landing mark the piece
in play. While paused, hovering over a bag piece highlights the same
arrow and landing as hovering over its board. Select either to play that draw.
Each preview shows the piece where it lands. A light gray band marks each
row that will clear. The game board keeps its landing ghost.

**Draw depth** adds up to three rings of possible draws. Start at the
center and follow a path outward. Hover for a larger landing beside the
pointer or focus a board to see it beside that board. The preview also
identifies alternate paths to the same state. Select a board to take the entire
path. Back steps through each draw in the live game. You can change the
depth while playing. Each new board keeps the selected number of rings.

Choose **Network** at the top left to see the five-bag cycle. Choose
**Interactive** in the same spot to pause on the current board. Returning
to Network keeps your pan and zoom.

Follow the 635 dots clockwise. Each color covers seven draws from one bag.
A hollow dot starts each bag. Deeper shading and a bold label mark the
current bag. Each draw moves one spoke clockwise. The center shows
which of the 35 draws comes next and the current cell class. Open **?**
and hover or focus a legend entry to highlight it on the network.

Read the number on the rim of each spoke as the last digit of the occupied
cell count. The filled number marks the current spoke. Hover over a number,
tap it or use Tab to highlight every spoke with that class. In Bag 1, for example,
class 4 appears with six pieces left and again with one left. After 35 draws
the bag size and cell class repeat. The board can be different.

Hover over a dot to highlight its spoke and see its bag and draw number.
The purple marker previews the exact current board and State ID, even
without the index. Other dots preview the first indexed board in their group
when one is available.
Zoom in to read the remaining pieces and cell class on each dot. For
example, `IJOST · 8` means I, J, O, S and T remain and the cell count ends
in 8. Zoom closer to see the boards you can reach with the next draw.

- **Follow the purple marker.** Each colored arrow is a possible draw.
  The bold one matches the piece in the well. Pause and hover over an
  arrow to preview a placement, or choose it to play the move.
- **Use the camera** in the bottom right of each view. The four buttons
  toggle inspection, zoom out, zoom in and fit the whole diagram.
  Drag to pan. Pinch or scroll to zoom. During play the marker moves
  and the camera stays where you put it.
- **Inspect a position.** Select the marker to open the current board.
  With the index, choose another dot to pause on the first board that
  matches its remaining pieces and cell class.
  Shift-click a colored arrow to inspect its exact successor. The well and
  piece buttons follow the inspected position. Indigo marks cells with
  unknown original colors. New placements keep their piece colors.
  Without the index, choosing a dot plays a route to its group.
- **Read a state.** The copyable **State ID** above the game identifies
  the occupied cells and the remaining bag before the next draw. For
  example, the empty board has ID `3Z` with a full bag and `2N` with
  J, O, S and T left. The **?** beside either ID shows the calculation.
  Interactive also shows **Remaining bag** and **Cell class**.
  For example, `24 ≡ 4 (mod 10)` means 24 occupied cells leave a remainder
  of four when divided by ten. The Atlas searches only that class within
  the remaining bag.
- **Browse positions.** Choose **Pause to browse** in the **Position browser**
  to pause the game and see your position among the indexed boards for
  the same remaining bag and cell class. This list matches one network dot.
  Each dot in the browser
  is one board and the purple dot marks your selection. Hover for a preview
  or select a dot to inspect its moves. The number in the middle is the
  board’s place in this list. Type a position and press Enter to jump there.
  Use **−** and **+** to move one position. A full page holds four rows of 50
  boards. **Previous page** and **Next page** move 200 positions, stopping
  at the last board if the page is short.
- **Find a state.** Choose **Find by State ID** at the right of the position
  browser, shown as a magnifier on narrow screens. Paste an ID to open
  the exact indexed position, even if it belongs to a different bag.
  Search ignores capitalization and accepts earlier decimal State IDs.
  A miss keeps your selection. Escape closes the search. Browsing and
  lookup require the index.
- **Explore a branch.** After selecting an indexed board, follow its
  arrows. The back button under **Playback** retraces inspected positions.
  **Network** or Escape restores the paused game. **Play** starts a new
  game at the selection. Undo stops at that board.

### Game controls

**Bag state** shows which pieces remain. Choose a colored piece to try
that draw. The Atlas selects its placement. Faded pieces have already
been played. **Step forward** draws one random piece from the remaining
bag, even when you’re previewing another piece. The highlight stays on the
drawn piece after it lands. Hover over another available piece to preview
its placement. Adjust **Speed** from 0.25× to 8×.
At 4× and 8× the game skips the white line-clear flash and uses more of
each turn to show the falling piece.
Hover over a button or focus it with the keyboard for a short hint.
The **?** beside the view switch explains the active diagram. Other **?**
buttons explain individual fields. Hover, focus or tap **ⓘ** in the header
for the rules, how the strategy was found and what it guarantees.
Use the email address by the Tetris Atlas title to reach Alex directly.
For bug reports, the bug icon beside **ⓘ** opens a draft to `alex+atlas@taoa.io`.
If a particular position is involved, copy its State ID into the message.

**Restart** returns to an empty board with all seven pieces available.
**Random** chooses a position uniformly from the index, including its
remaining bag. With no index, it plays a short random sequence from empty
and opens the resulting position. Both buttons pause on the new board,
clear undo history and keep the current view and speed.

Space toggles playback. Left arrow goes back and right arrow draws a random
piece. A piece letter chooses that draw. Brackets adjust speed. Escape leaves inspection.
Reduced-motion preferences start the game paused and skip animated drops.

### Follow a loop

Choose **Restart** and press these piece letters one at a time.
To see all five bags on one diagram, open **Network**.
Wait for each drop. Each group is one bag.

```text
LZTJSIO   JIOZLTS   LTJZSIO   TLSJZIO   LJSZTIO
```

The last O fills the two-column gap, clears two lines and returns to the
same empty board with all seven outgoing arrows. This illustrates one
cycle. The full graph check covers every legal draw from every indexed
position.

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
bun run dev
```

The limit bounds the number of breadth-first layers. A nonempty frontier
at the limit is an incomplete traversal. Rerunning `walk` resumes from the
last finished layer. The `index` command replays all stored moves, requires
closure and then publishes the range index. Run `check DIR` for a separate
read-only replay. During generation, `preview DIR N` makes the first N
finished layers browsable with a **partial** label. Never use a preview
as a completion record.

The full graph for the shipped policy occupies about 11.2 GiB on disk.
The browser reads it in small ranges. Lowering `RAYON_NUM_THREADS` limits
CPU use during generation. Each worker has a bounded search cache. The
largest frontiers still need several gigabytes of shared memory.

The native files stay local. Vite serves byte ranges for development.

## Test

For a quick check, `bun run test:fuzz` compares seeded hard drops with a
cell-by-cell simulation, checks State IDs and exercises all bag masks.
`bun run test:mutate` first runs this baseline and then changes one rule
at a time in memory. Each change must cause a test assertion to fail.
The runner never edits the source files.

```sh
bun run typecheck
bun test
bun run test:mutate
GOLDEN=full BENCH=1 bun test
bun --bun playwright install chromium
bun run test:browser
cargo fmt --manifest-path graph/Cargo.toml --all -- --check
cargo clippy --manifest-path graph/Cargo.toml --locked --all-targets -- -D warnings
cargo test --manifest-path graph/Cargo.toml --locked
```

With Chrome already installed, use `CHROME_CHANNEL=chrome bun run test:browser`
instead of installing Chromium. Local browser tests start a private preview server
and write failures under `../artifacts/explorer/playwright`. The shared
[browser fixture](tests/browser/fixtures.ts) blocks mail links during tests.
Check contact and bug report addresses via their `href` without activating them.

Disk-backed tests need a local index covering at least the first refill. The full
native recording comparison against the index requires a complete graph.
The offline player and synthetic page tests run without any graph files.
For a shorter timing check, run
`BENCH=1 bun test ./tests/bench-player.test.ts`.
It times individual draws. It also measures how long it takes to prepare
all current choices over ten bags and replay those bags after undo.
