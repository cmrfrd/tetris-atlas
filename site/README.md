# Tetris Atlas

Explore a seven-bag strategy one draw at a time. The game on the left
starts playing from an empty board. The graph on the right shows where
each possible draw can take it. The player chooses the placement after
seeing the current piece, with no hold or preview. This is a
[weak solution](https://en.wikipedia.org/wiki/Solved_game#Weak_solution)
for survival under these rules. The strategy works from the empty board
for every legal bag order. See [what was checked](docs/design.md#evidence-and-limits).

## Run locally

Use the Bun version pinned in [package.json](package.json). From the `site` directory run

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
archive. Autoplay loads only the graph manifest and computes the moves
locally. Pausing in Interactive loads the current position’s index page
and graph slice. Hovering over an indexed position starts a page read
immediately.
Moving to another position cancels any pending preview.

To build the portable viewer, run `bun run build` and open
`dist/index.html`. This single file contains the game, fonts, worker,
strategy data and overview. It runs offline. To browse the individual
positions of the full graph, serve the page over HTTP with the optional
index described below.

## Test a production build locally

The production site needs a [complete graph](#build-the-optional-graph-index-once).
The build reuses `ATLAS_GRAPH` or the default graph above. It checks the
strategy, page hashes and first keys, then packages the viewer and graph
in `../artifacts/explorer/production/`. Allow about 4 GB of extra space
for staging. A failed packaging step leaves the last build intact.
Keep that output directory dedicated to the generated site. A rebuild can
restore missing graph bundles if the release still has its `index.html`
and a valid `atlas/index.json`. It refuses to replace unrelated files or
symbolic links. See
[how the release is built](docs/design.md#from-source-to-release).

```sh
bun run build:production
bun run preview:production
```

Open the printed loopback URL. This preview uses Cloudflare’s local
runtime with the same assets and [cache rules](server/_headers) as the
public site. Local servers and browser tests discover their own ports.
Stop the preview with Ctrl+C.

Install Chromium once with `bun --bun playwright install chromium` or set
`export CHROME_CHANNEL=chrome` to use installed Chrome. Run these commands
against the existing build to repeat individual checks.

```sh
bun run test:production
bun run test:cloudflare
```

The first tests gameplay, network failures, prefetching and the browser
worker. The second checks the published file list, routing, response bytes, caching
and resource use in the local Cloudflare runtime. See the
[measurement scope](docs/design.md#production-checks).

For a shorter edit and test cycle after the first production build, run
`bun run test:viewer`. It rebuilds the current viewer and sharing files,
links the packaged graph into a private temporary directory and runs the
browser behavior tests against Cloudflare’s local runtime. Use
`bun run test:viewer prefetch.e2e.ts` to focus on prefetching. This command
leaves the release directory untouched.

Both `test:viewer` and `bench:viewer` check the files in `atlas/` against
its manifest before building the viewer. They check names and file types
without reading the bundles. Run `bun run build:production` if files are
missing or after changing the graph, its format or how it is packaged.

Use `bun run bench:viewer` to time the latest viewer in isolation. To measure
the packaged release, run `bun run test:production performance.e2e.ts --reporter=list`.
The Interactive benchmark compares the same indexed moves with no preview,
a brief preview and a completed preview. It reports the time from selection
to board update, requests started after selection and total graph bytes.
The suite also checks game worker memory and repeated navigation through
cached boards, including retained page memory after stepping back.
Use `bun run test:production prefetch.e2e.ts` to run just the prefetch tests.

## Deploy to Cloudflare

[wrangler.json](wrangler.json) defines the asset directory and the
`tetrisatlas.com` custom domain. The site uses Workers Static Assets.
Gameplay runs in each browser. There is no application server, database
or bucket to provision. See the [architecture diagram](docs/design.md#static-hosting).

Run `bun run check:production` for a fresh build, the default and indexed
Bun tests and both production suites. `bun run deploy:check` includes those
steps and a Wrangler dry run. Both commands stay local and require no login.

Only `bun run deploy:production` publishes. Use the account that owns the
[active zone](https://developers.cloudflare.com/workers/configuration/routing/custom-domains/).
Check the hostname for existing services before the first deploy. Keep
credentials outside the repository.

```sh
bun --bun wrangler login
bun run deploy:production
```

The deploy command checks authentication, rebuilds, runs the release
checks and publishes the tested directory. Once HTTPS is ready, run
`bun run test:live` to exercise the public domain. Network interruptions
in these tests are simulated inside the test browser.

### Link previews and search

Edit the title, description and image description in [server/site.ts](server/site.ts).
The [HTML](index.html) uses those values for link previews before JavaScript
starts. The production build publishes [the 1200 × 630 PNG](assets/social-preview.png)
separately so playing the game never requires downloading it. The preview
URL, canonical URL and sitemap use the custom domain from [wrangler.json](wrangler.json).

Run `bun run test:production --grep "Link previews"` after building to
check the metadata, image and sitemap locally. After publishing, use
`bun run test:live --grep "Link previews"` to check the public responses.

## Explore

Use **Theme** beside the bug icon to choose **Light**, **Dark** or **System**.
System follows your device, including changes while the game is running.
The viewer remembers an override in this browser when storage is available.
Switching themes keeps your position, playback and camera intact.

The explorer opens in **Interactive** at **draw depth 1**, showing every
possible next piece. The first game plays automatically from the empty
board unless your device requests reduced motion. **Pause** lets you
choose a draw. **Restart** returns to the empty board and waits for you.

To explore a shared destination, select **Restart**, set **Draw depth**
to **3** and play **I → S → J**.
The 24 possible orders for the next three draws lead to just four states
in the outer ring. Select one to see the six ways to reach it.

The center board matches the game on the left. Each colored arrow shows
where one possible draw leads. During playback, the highlighted bag letter,
bold arrow and tinted landing mark the piece in play. While paused,
hovering over a bag piece highlights the same arrow and landing as
hovering over its board. Select either to play that draw.
Each preview shows the piece where it lands. A shaded band marks each
row that will clear. The game board keeps its landing ghost. A legal landing
that reaches above the ceiling stays in place until its rows clear.

**Draw depth** adds up to three rings of possible draws. Start at the
center and follow a path outward. Hover for a larger landing beside the
pointer or focus a board to see it beside that board. The preview also
identifies alternate paths to the same state. Select a board to take the entire
path. Back steps through each draw in the live game. You can change the
depth while playing. Each new board keeps the selected number of rings.

At depth 2 or 3, **Merge paths** is on by default. Draw orders share a
destination when the board after line clears and the remaining bag both
match. Turn it off to see each draw order separately.

A numbered board or hollow indigo dot marks a shared state. Zoom in to
see the boards. Hover over an arrow for the landing, or over the destination
for the draw orders, State ID, remaining bag and cell class. Select a shared
state to compare the steps, then choose the order to follow. The chosen board
moves to the center. Follow the boards still in reach as they move inward
and their new neighbors appear. **Back** reverses the motion, even partway
through a move. In a live game it undoes one piece. When browsing indexed
positions, it returns to the previous inspection, including the full path
you chose.

The small diagram below the view switch previews the other view. Select
**Network** at the top left to see the five-bag cycle. Choose **Interactive**
or the diagram beneath it to pause on the current board. This preview
shows one landing for each piece left in the bag.
The marker opens into that board and its colored arrows spread out into
individual landings. Switching views preserves the State ID, inspection
history and network camera. In Interactive, hover over a landing or focus
it to trace the same draws on the small map. Select the map to fit the
whole network.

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
  Drag to pan. Pinch or scroll to zoom. Scroll all the way in over the marker
  to inspect that board, or all the way out in Interactive to see its family.
  During play the marker moves and the camera stays where you put it.
- **Inspect a position.** Select the marker to open the current board.
  With the index, choose another dot to pause on the first board that
  matches its remaining pieces and cell class.
  Shift-click a colored arrow to inspect its exact successor. The well and
  piece buttons follow the inspected position. Indigo marks cells with
  unknown original colors. New placements keep their piece colors.
  While the index loads or is unavailable, the current marker and normal
  draws still work. Other dots and Shift-click never play pieces for you.
  In the standalone viewer, selecting another dot plays a route to its group.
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
  Press Escape or leave the field to discard an edit.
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
  While a position loads, the board, bag and page stay on the last
  confirmed position. Press Back to cancel the request without losing
  your place. If a read fails, choose **Retry** to reopen that destination.
  Switching to **Network** keeps the selection. Escape from either view
  restores the paused game in Network. **Play** starts a new game at the
  selection. Undo stops at that board.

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
remaining bag. It waits for the index and stays disabled if the index fails.
In standalone mode, it plays a short random sequence from empty and
opens the resulting position. Both buttons pause on the new board,
clear undo history and keep the current view and speed.

While a position opens, the bag, Step forward and both diagrams disable
draws together. If the game worker stops, use **Reload** to start again.
An unavailable position index alone still allows ordinary play.

Tab into the Interactive diagram once at any depth. Left and right cycle
through possible draws from the same board. Up returns to the preceding
draw and down previews the next one. Enter or Space follows the focused path.
At a shared state, use Up and Down to compare paths in the picker, Enter to
choose one or Escape to return to the board. Tab or Shift+Tab leaves the diagram.

Outside the diagram, Space toggles playback. Left arrow goes back and right arrow
draws a random piece. A piece letter chooses that draw. Brackets adjust speed.
Escape leaves inspection and returns to the game in Network.
Reduced-motion preferences start the game paused and skip animated drops
and view transitions.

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

The limit bounds the number of breadth-first layers. If the frontier is
still open at the limit, `walk` reports the position and move counts and
exits without writing a completion record. Rerunning `walk` resumes from
the last finished layer. The `index` command replays all stored moves, requires
closure and then publishes the range index. Run `check DIR` for a separate
read-only replay. During generation, `preview DIR N` makes the first N
finished layers browsable with a **partial** label. Never use a preview
as a completion record.

The full graph for the shipped policy occupies about 11.2 GiB on disk.
The browser reads it in small ranges. Lowering `RAYON_NUM_THREADS` limits
CPU use during generation. Each worker has a bounded search cache. The
largest frontiers still need several gigabytes of shared memory.

The [native files](docs/design.md#full-graph-on-disk) stay local. Vite
serves byte ranges for development. The production build converts the same
graph into small independent files for static hosting. See
[the design notes](docs/design.md#static-hosting) for the file layout and limits.

## Test

Choose the suite based on the files available. Run the commands from `site/`.

| Command | Required graph | Coverage |
|---|---|---|
| `bun test` | None | Engine, UI logic, synthetic archives, packaging and property tests |
| `bun run test:browser:standalone` | None | Portable build with no position index, including offline play |
| `bun run test:indexed` | [Complete native graph](#build-the-optional-graph-index-once) | Lookups, transitions and replay against the recorded game |
| `bun run test:browser` | Complete native graph | All local browser scenarios, including navigation and search |
| `bun run test:viewer` | Packaged release | Rebuilt viewer using existing production assets |

`bun test` has the same coverage whether a graph exists or not. Set
`GOLDEN=full` for the full recording and `BENCH=1` for optional timings.
Set `ATLAS_GRAPH` to use a native index outside the default directory.
Both suites that require it fail before running cases if the index or
required files are missing, incomplete or packaged for the website.

```sh
bun run typecheck
GOLDEN=full BENCH=1 bun test
bun --bun playwright install chromium
cargo fmt --manifest-path graph/Cargo.toml --all -- --check
cargo clippy --manifest-path graph/Cargo.toml --locked --all-targets -- -D warnings
cargo test --manifest-path graph/Cargo.toml --locked
```

Local browser and viewer tests run two isolated contexts at a time. Append
`--workers=1` on a busy machine. To run a [single feature](tests/browser/explorer),
use e.g. `bun run test:browser explorer/state-id.e2e.ts`. Mark cases that need
the index with `{ tag: '@indexed' }` so the standalone run excludes them.
Production checks, performance benchmarks and live checks default to one worker.

With Chrome already installed, use `CHROME_CHANNEL=chrome bun run test:browser`
instead of installing Chromium. Local browser tests start a private preview server
and write failures under `../artifacts/explorer/playwright` or
`../artifacts/explorer/playwright-standalone`. The shared
[browser fixture](tests/browser/fixtures.ts) checks for uncaught errors and
alerts and blocks mail links across tabs. For slow reads, use `holdRequests`
to delay the next match or every match until the test callback returns.
Await its `started` promise before asserting the pending state.
Check contact and bug report addresses via their `href` without activating them.

For a shorter timing check, run
`BENCH=1 bun test ./tests/bench-player.test.ts`.
It times individual draws. It also measures how long it takes to prepare
all current choices over ten bags and replay those bags after undo.

### Property-based fuzzing

`bun test` includes [fast-check](https://fast-check.dev/) properties for hard
drops, State IDs, graph records, run boundaries and navigation. A separate cell
simulation checks the drop, row clears and the cells left in the visual stack.
Random sequences of jumps, view switches, cancellations, misses, Back and Escape check the
visible position and controls against a history of confirmed visits.
Unit tests cover every bag mask deterministically.

```sh
bun run test:fuzz
FUZZ_SEED=42 FUZZ_RUNS=10000 bun run test:fuzz
```

The default seed is fixed. `FUZZ_RUNS` sets the case count per property.
To replay a minimized failure, set `FUZZ_SEED` and `FUZZ_PATH` from the
report and select just that property with `-t`, for example
`bun run test:fuzz -t 'hard drops'`. Keep the failing example as a unit test.

### Mutation testing

For this optional check, put the standalone `fallow` binary from
[Fallow 4.1.0](https://github.com/fallow-rs/fallow/releases/tag/v4.1.0)
on your `PATH`. Its [Bun runner](https://fallow.tools/docs/reference/mutation/)
requires Bun 1.4 or later in the 1.x series.
[The configuration](tests/mutation.json) pairs the archive index, graph
inventory, board, pieces, network, State ID, navigation, board painter and
animation timing with their deterministic Bun tests. The indexed and Cloudflare
suites run separately in `check:production` so mutation testing needs no native
graph or release bundle. Run the properties separately so Fallow can
distinguish failed assertions from exceptions.

```sh
bun run test:mutate --plan
bun run test:mutate
bun run test:mutate --no-cache --format json --output-file ../artifacts/mutation-testing/site/verified.json
```

The first command previews the scope. The second reuses cached results.
Use the uncached report for review because cached results can omit failure
details. Keep the worktree unchanged during a run and check the report’s
`completion` field. A passing score can still accompany a partial run.
Add `--compare <previous-report.json>` to list regressions against a saved full run.

Tests must reach every mutation site and meet the score floor in the
configuration. Fallow includes timeouts
in its score, so review timeouts, exceptions and assertion failures
separately. Check survivors for missing assertions or equivalent behavior.
