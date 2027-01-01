# Exploring the Atlas

## What a position means

A position is the full 10-column board after line clearing and the set of
pieces available before the next draw. An empty remainder normalizes to a
fresh seven-piece bag. Two paths merge exactly when occupancy and the
normalized bag agree. Piece color records the history of the game on the
left. The same occupancy can arise from different placements, so a board
miniature colors just the incoming placement where the edge is known.

For each available piece the player picks the first placement in its
catalog that can answer every ordering through the end of this bag and
return to the specified family. The player sees the board, remaining bag
and current draw. Choosing a branch changes the draw. The placement still
comes from the player. The game uses hard drops, ten columns, twenty
playable rows, no hold and no lookahead.

The viewer uses the [playable dimensions](../src/engine/geometry.ts) for
board storage, placement bounds and graph decoding. The
[piece catalog](../src/engine/pieces.ts) defines the bag and the number
of draws left at each depth. The [refill keys](../src/engine/family.ts)
use base seven because a resting column can have height zero through six.

The [five-bag loop](../README.md#follow-a-loop) was found by tracing
predecessors from the empty board through the first 35 layers. The player
computes each placement as the visitor supplies the draws. The final O
clears two lines and returns to the exact root.

## Interactive and Network

The header’s **ⓘ** explains the game, how the strategy was built and what
survival from the empty board means. The **?** beside the view switch
explains the active diagram. Both work with hover, keyboard focus or touch.
Base UI owns the open state of help and State ID search so Tab can move
past a popup as soon as it closes. Escape dismisses help without moving
focus from the page. From an About link it returns focus to the info button.

**Interactive** opens paused with three rings and shared paths merged.
The center matches the well.
One arrow leads to a successor for each piece still available. The arrow
is a single filled SVG path. Its endpoints use the intersections of the
line between board centers with the two thumbnail rectangles, leaving
room for the tip even on diagonal branches or tall stacks.

A landing thumbnail shows the placement before compaction. Translucent gray
bands mark the rows in the move’s clear mask. The game keeps the
landing ghost, and Network thumbnails show settled destinations.
The [board painter](../src/ui/board-view.ts) uses one landing for the
ghost and the fall. It prepares the compacted shapes only on the first
frame after the flash, so a hover never builds them.
During autoplay and single drops, Interactive emphasizes only the first
arrow for the piece in play, with a bold letter and a tinted landing.
The same letter lights up in **Remaining bag** so the draw stays legible
even when the diagram is small. Later rings remain possible continuations.

[Draw depth](../src/ui/draw-layout.ts) allocates one angular sector per
draw prefix. With a full bag there are 7, 42 and 210 paths of lengths
one, two and three. A prefix can cross a refill. On demand the worker
expands each settled State ID once per request using the same player as
the live session. It never supplies future draws to the placement rule.
Separate paths to one state retain their different landing previews.
Hover and playback dim the board artwork and arrows. Every thumbnail keeps
an opaque background so a crossing line cannot be mistaken for a piece.

[Merge paths](../src/ui/state-rings.ts) is on by default at depths two and
three. It groups paths by the exact State ID after clears and bag refill.
The rings have different bag sizes, so no state can belong to two of them.
A shared board shows the settled cells and its number of incoming draw
orders. Each source and piece has one arrow, even when several orders
reach that source.
Small nodes switch from dots to board drawings as the camera zooms in.
On dense rings, each tiny dot’s tap area expands up to one pixel on
either side, stopping halfway to the next dot.
An arrow previews its own landing. On a shared node the picker shows
each order and all of its pre-clear landings. No order plays until selected.

The diagram has one Tab stop, identified by the draw path. Left and right
cycle through siblings. Up visits the parent and down visits its first child.
At the root or deepest ring, an arrow with no destination keeps focus in
place. After reducing depth, Tab returns to the closest visible prefix.
Enter or Space selects the focused path or opens the picker at a shared node.
The picker keeps the keyboard prefix, including when two routes share
an ending. Up and Down compare orders. Escape returns focus to the node.
Hover or focus highlights the paths that meet there. On other paths,
the boards and letter badges keep a solid background as their colors dim,
so no line shows through a board or letter. Selecting a path
in a live game records every draw for undo. When browsing, the destination
opens as one inspection and Back restores the previous inspected board.
Only the active root and depth can receive replies. Changing depth leaves
playback running. At depth two or three the worker sends each new board
and its rings in one update. Neither view needs archive pages for playback.

[Moving to a selected board](../src/ui/draw-motion.tsx) starts after the
worker or archive confirms the destination. The previous diagram remains
visible while an indexed position waits for its expansion. Short waits
use the same delayed loading message as the rest of the viewer.
The inspector retains at most two worker expansions by board
and depth so Back can reuse the parent’s rings. Pressing Back before the
first frame cancels the pending move without displaying the child. A marker
traces multi-draw routes. The chosen landing becomes the center and its next
choices open around it.

[Matching the two diagrams](../src/ui/draw-transition.ts) uses play order
in both directions. After taking I, the old I → S → O landing becomes S → O.
Both paths must end at the same State ID. In the expanded tree each path
keeps its own landing. In the merged view, matching happens before grouping
so a shared state moves once even when its first listed path starts with a
different piece. Each incoming link follows its endpoints. At depth one
only the selected board carries over.

Shared boards travel along the inspector’s elliptical rings. The previous
SVG group stays inert for the duration of the move. Both diagrams hide
the stationary copies of each moving tile until it arrives. Back follows
the same curves in reverse, including an immediate reversal partway through
a draw. An immediate reversal also restores the original pan and zoom.
A live Back uses the last piece. Each indexed history entry keeps
the order used to reach its destination. Searches and unrelated jumps have
no intervening draws.

A manual selection begins at the current camera coordinates and fits the
new diagram. The animation never advances the game, edits history or
fetches another position. A camera gesture can finish it immediately.
Reduced motion, offscreen targets and playback above 2× skip the effect.
Fast playback keeps the selected draw highlight.

The top-left button switches between Interactive and Network. Opening
Interactive from Network pauses playback. Both views show the same
confirmed State ID, including after a jump to an indexed position. The
network stays mounted and inert during inspection, preserving pan and zoom.
Back under Playback retraces visits across both views. Escape leaves the
visit history and returns to the suspended game in Network.

Both views reserve the same square below the switch for a preview, at every
draw depth. It stays visible as the main diagram zooms. On small screens
the position details sit beside that square.
The lower-left overview in a zoomed network still fits the whole graph.

In Network, the [miniature under Interactive](../src/ui/overview.tsx) shows
the confirmed board and its first ring of landings before clears. It uses
the same layout and silhouettes as Interactive. The outgoing moves are
already available, so the miniature needs no additional archive reads or
worker requests. It shares the button’s action, tooltip and keyboard focus.
Opening it preserves the chosen draw depth.

**Network** shows a single five-bag cycle. Each dot groups boards with
the same remaining pieces and cell class. There are 127 nonempty sets
of pieces and five possible cell classes, giving 635 dots. Five hollow
dots mark full bags, one for each class.

Each piece belongs to 64 sets. Across five classes this gives
7 × 64 × 5 = 2,240 directed links. Drawing a piece removes it from
the set, and the last draw restores the full bag. Each placement adds
four occupied cells modulo ten, even across a line clear. These two
rules determine the destination dot for each draw. The exact placement
and resulting board still depend on the source board.

Each indexed position contributes to one dot and one move per outgoing
link. Adding up the dot counts gives the number of positions, and
adding up the link counts gives the number of moves. Bag size and cell
class determine one of 35 spokes.

Each colored sector covers seven clockwise draws. Boundaries fall halfway
between spokes so the full bag and its six smaller bag sizes share one
sector. Dots, background links and rim numbers share the sector color.
Live choices keep their piece colors. The active sector has a deeper tint
and a bold bag number. The small network map repeats the sectors without text. Its
filled marker tracks the displayed family. A hollow ring marks the paused
game when it belongs to another family. Hover over a landing or focus
it to trace that draw path on the inset. A shared destination highlights
all matching paths. A row in the picker highlights only that draw order. Select the inset to return to a fitted view of the cycle.

Each spoke connects a row of dots to its cell class on the rim. The first
bag reads 0, 4, 8, 2, 6, 0, 4 from the full bag down to one piece left.
The filled number marks the current spoke. Hovering over a dot outlines
only its own number. Hovering over a number, tapping it or tabbing to its class
highlights all seven matching spokes across the five bags. A tap can
focus a class without triggering hover. Only touch uses that focus as
a highlight, so a mouse click cannot pin a second class. Comparison
uses the layout alone and leaves the game and camera in place.

The center shows the current cell class and next draw within the cycle,
both derived from the position. An indexed board can enter anywhere on
the wheel without a move history. The Network **?** includes a legend.
Hover, focus or tap an entry to highlight the current position, board
families, refills, draws, bags or cell classes.

The [Cycle layout](../src/ui/network-layout.ts) uses the same radius for
a given set of remaining pieces in all five bags. The main view, inset and
camera share one set of coordinates. At closer zoom, each group shows the remaining
pieces and cell class. The next zoom level uses the displayed successors as
board thumbnails without fetching archive pages. The colored arrows
and moving marker use the same curves. A target dot takes its draw, while
other dots stay clickable above passing arrows. Previews open on pointer
motion so a passing dot under a stationary pointer cannot trigger a lookup.
On touchscreens the camera records the actual SVG target under the finger
and uses it if the browser sends the click to a neighboring target.
Panning and pinch zoom still use the normal gesture handlers.
The marker previews the displayed vertex directly, so the
thumbnail and State ID match the position a click will open even without
an index. Starting playback or changing the position dismisses that preview.

The bottom-right camera offers inspection, zoom out, zoom in and fit in
each view. The camera stays put during playback. Interactive measures
the viewport with the camera before first paint. At the innermost scroll
limit, scrolling over the marker opens its exact position. At the outermost
scroll limit in Interactive, the same gesture in reverse shows its family.

[Family zoom](../src/ui/family-zoom.tsx) projects the family through the
current network camera and pairs each piece with its first-ring landing.
The endpoint on the map represents the family **after** line clears.
The landing in Interactive shows how that board is reached, **before** the
highlighted rows clear. The [angle calculation](../src/ui/zoom-geometry.ts)
keeps both sets of arrows in clockwise order and chooses a common turn
that minimizes the longest arc. The network moves as a single layer.
Only the center board and at most seven landings animate individually.
If a piece is partway down, the pin follows its exact progress on the
edge until it meets the center board. The arrows stay anchored to the
family. The remaining rings fade with the diagram, reusing its released SVG on
the way out. A new input or resize ends the transition immediately.
Reduced motion, an offscreen family or restoring a different game skips it.

The position browser uses the same three columns in both rows. The title
and **Find by State ID** sit above the page arrows. The position number and
dots share the center of the diagram. On smaller screens the controls
shorten to icons and the camera moves below the strip.

### Reading a position

- **State ID** appears above the game and in the Interactive heading.
  It identifies the occupied cells and the remaining bag before a draw.
  Both help buttons show the same calculation using JavaScript BigInts.

  ```js
  base32((pack(board) << 7n) | bag)
  ```

  The low seven bits mark the remaining pieces O, I, S, Z, T, L and J,
  from low to high. The solver keeps zero until it checks the refill
  board. For the next draw, graph lookup and public ID,
  [a completed bag maps to mask `127`](../src/engine/pieces.ts).
  A stored ID or archive record with a zero mask is invalid.
  The [encoder](../src/engine/state-id.ts) keeps every occupied cell,
  including overhangs. Colors, draw history and hover previews do not
  affect the ID. Computing and copying IDs work offline. The game keeps
  the label, code, help and copy controls on one row. The Interactive
  heading reserves two lines for longer codes.
- **Remaining bag** and cell class identify a network dot. A State ID
  identifies one position within it. An empty board with J, O, S and T
  remaining has ID `2N`, so it belongs to a different dot from the initial
  state `3Z` even though both boards are empty.
- **Cell class** gives the count of occupied cells modulo ten.
  For example, `24 ≡ 4 (mod 10)` means 24 occupied cells put the board in class 4.
  Each placement adds four and each clear removes ten. From empty the
  possible remainders are 0, 2, 4, 6 and 8. Within a bag, exact lookup
  can skip every range belonging to the other four classes. The count
  aligns on its ones digit so the ≡ sign and remainder keep
  their positions when a leading digit appears or disappears.
  Across successive fresh bags the classes cycle through
  0 → 8 → 6 → 4 → 2 → 0, since seven pieces add 28 cells before
  clears. Repeating both the bag size and the remainder takes a multiple
  of 35 drops.
- **Position** in the **Position browser** is a one-based ordinal within
  one network dot (remaining pieces and cell class). The strip orders its
  ranges by shortest distance from empty,
  then by the archive’s packed column key within a distance. This ordering
  is independent of the displayed State ID. Each dot denotes one board
  in a grid of four rows by 50 columns, read left to right, then top to
  bottom. A full page contains 200 positions.
  The − and + controls step one board. Page arrows keep the same slot
  on the adjacent page, clamping to the last board on a short final page.
  The selected position determines the page, including after an ID search
  or a step back in history. The dots need no per-board fetch until preview
  or selection. Index storage pages are independent of this interface.
  Enter submits a position number. Leaving the field or pressing Escape
  discards the draft. The confirmed number stays visible until the requested
  board arrives, including if the read fails. The magnifier opens
  a separate field for a State ID. A match opens the corresponding family
  and page together. Only an exact indexed match changes the selection.
  Escape cancels the search and restores focus to the magnifier.
  Pressing Escape again exits inspection.
  While the index loads or a request has failed, selecting a distant dot or
  Shift-clicking an arrow leaves the game untouched. The live marker and
  ordinary draws still work. Opening the portable file or receiving an
  explicit HTTP 204 from the local server enables standalone route playback.
  A missing HTTP file (404) reports an unavailable index and offers Retry.

### How the short ID works

Decode the ten columns starting at the low end of the packed board,
from left to right. For each column, read three bits.

- Values 0 through 6 give the height of a solid column.
- Value 7 introduces the exact column mask. Read groups of four bits,
  most significant group first. Each group's high bit means another
  group follows. The other three bits are payload. If the payload
  describes a solid column, restore seven omitted ones below it. For
  example, payload zero means height seven. A column with holes stores
  its full mask, so those two cases never overlap.

Column zero comes first on decode. Reading exactly ten columns recovers
trailing empty columns even when the integer has no leading zeros.
A horizontal I at the left of an empty floor packs as four heights of
one, giving `585`. Its bag mask is `125`. The result is `75005` in
decimal and `297X` on screen.

The viewer uses the Crockford Base32 alphabet. Input ignores case and
accepts O as 0 and I or L as 1. An otherwise digits-only code gets a
leading `U` so it cannot collide with earlier decimal State IDs. Bare
digits retain the earlier encoding, with cell (x, y) in bit 10y + x
above the seven bag bits. The decoder checks the format and bounds,
then lookup checks membership using the archive's separate column key.

Across the 638,824,629 states of the complete index described below,
the display lengths in characters were

| Encoding | Median | 95th percentile | Maximum |
| --- | ---: | ---: | ---: |
| Row-major decimal | 18 | 25 | 37 |
| Row-major Base58 | 11 | 14 | 21 |
| Packed decimal | 13 | 17 | 37 |
| Packed Base58 | 7 | 10 | 21 |
| Packed Base32 with numeric prefix when needed | 9 | 12 | 24 |

Base32 allows case-insensitive entry. A global row number would also
fit in nine decimal digits, but finding that number during live play
would require index reads. These codes work directly from the state.

### Playback and starting positions

On first load the viewer asks the worker to play **I → S → J** from empty
before sending the first scene. The [session](../src/engine/session.ts)
uses the same legal moves, colors and undo history as a manual draw.
The remaining L, O, T and Z give 24 three-draw paths to four states.
That makes shared destinations visible immediately, even offline.
**Back one piece** can retrace the opening all the way to empty.

**Step forward** and the right arrow key outside the diagram sample uniformly from the outgoing
edges of the displayed board. Each remaining piece has one edge. A preview
or an undo never fixes the next draw. Choosing a specific piece or arrow
follows that edge directly. After a manual drop, the well shows the settled
board and the bag highlights the last draw. The next preview begins on
hover, focus, undo or resumed play. Stepping during inspection stays in
the inspected branch until **Play** starts a game there.

**Restart** and **Random** start a paused game, reset undo and inspection history,
and keep the current view and speed. **Restart** always starts with the
empty board and full bag. **Random** waits for the index check to finish
and stays disabled while the index is unavailable.

With an index, every stored pair of board and remaining bag has equal
probability. The [sampler](../src/engine/random.ts) rejects the incomplete
tail of the 32-bit range before taking a remainder. The
[archive](../src/engine/archive.ts) subtracts group sizes from that rank
until it reaches the selected group.
The remainder is the board’s zero-based index within the group. This needs
at most a directory slice and a row page. The decoded position also supplies
the position browser directly. A failed read leaves the previous game intact.
Restart or a second Random cancels an outstanding read.

In standalone mode, the worker plays 1 to 14 legal draws from empty and
keeps only the endpoint. This samples short paths, so positions need
not be equally likely. The worker knows the colors of all the pieces
on this path.

## Runtime

[Theme](../src/ui/theme.tsx) owns the appearance preference separately from the
game. The HTML head restores the saved choice before the app starts. Without
an override it follows the device. The same [palette](../src/ui/tokens.ts)
drives the page, SVG and the three canvases. The graph's five bag colors
adapt to the background. The seven piece colors stay fixed. Changing theme
repaints the current frame without starting a game or reading another page.

[Explorer](../src/ui/explorer.ts) owns the worker, playback clock and live
commands. Its [navigation model](../src/ui/navigation.ts) holds the live
snapshot and any inspected board. The well, bag, diagram and position
browser all read the same confirmed position. The network marker and
its outgoing arrows follow that selection. The suspended game retains its
own stack, chosen draw and playback clock until Back, Escape or Play.
Function components subscribe to the model that owns each field directly.
Reading through another model's subscription on every parent render can
retain observers long after the visitor has left a board.

An indexed move, page jump or State ID search opens one destination.
Only a successful read can replace the selection or add to Back history.
Selecting another family leaves Network visible until its record arrives.
A failed read offers Retry in the original view. Switching views cancels
an outstanding request and keeps the last confirmed record.
Random uses the same cancellation rules and starts a new game once its
record arrives. The worker checks the start before it replaces the board.
Numbering a live board updates only its entry in the browser. Its board
and available moves are already known, so the game can continue offline.

- [Network](../src/ui/network.tsx) keeps its [camera](../src/ui/camera.tsx)
  and [focus](../src/ui/network-focus.ts) mounted behind Interactive.
  The marker, arrows, hover card and legend read the same focus.
- [Interactive](../src/ui/atlas-view.tsx) owns a separate camera, the
  [inspection](../src/ui/inspection.ts) and the
  [draw tree](../src/ui/draw-tree.ts). Closing this view cancels its
  pending reads and expansion without moving the network camera.
- [Position browser](../src/ui/position-browser.tsx) uses the confirmed
  ordinal for the strip, page buttons and number field. Search text,
  clipboard feedback, help and thumbnails live on their individual controls.

The Expressive React adapter renders the controls and small SVGs. React
layout effects synchronize canvas and SVG drawing with the mounted elements.
Base UI handles help popovers and one shared tooltip for the buttons.
Labels and controls
use a shared type scale in IBM Plex Sans with tabular digits. STIX is
reserved for the wordmark and popover titles. The author credit sits beside
the title on wider screens and directly below it on phones, keeping the
game and header controls in place.
D3 controls the camera. The viewer computes the network coordinates
from the bag and class. Canvas paints the gapless well, the overview
inset and the position strip. Hovering moves a separate cursor over the
strip without repainting the dots. Indexed previews in the strip and on
other network dots share the archive’s bounded page cache. Hover starts a
read keyed by group and position. Leaving a dot aborts that read and
prevents late results from replacing the next preview.

In paused Interactive, [prefetching](../src/ui/inspection.ts) waits for 80 ms of
hover or keyboard focus on one destination. A branch uses the board **after**
its last placement and clears, even at draw depth three. A bag piece targets
its first move. A committed manual drop can start the read during its
animation, including on touch screens. The step and page buttons use the
destination's group and ordinal. The board, selection and history stay unchanged.
Autoplay, hidden tabs, offline mode, Save-Data and reported slow connections
skip speculative reads. The game and preview still work without the index.

The [position reader](../src/engine/position-reader.ts) keeps one pending
destination. A new target cancels the previous warmup. A click on the same
board and normalized bag or the same group and ordinal takes over the read.
The archive verifies the bytes before a result is usable. Failed speculation
is silent. A click inherits the preview's deadline and retry allowance. If
the preview returns corrupt bytes, the click can use that allowance to
fetch and verify them again. A timeout goes directly to the Retry control.
The verified page cache is shared. There is no per-branch cache or recursive
download of the visible tree.

One clock drives the drop and marker. It uses animation frames during a
drop, sleeps between draws and stops in a hidden tab. At 4× and 8× the
clock shifts time from the pause into the drop. It jumps directly to the
settled rows on landing.

The worker returns the board and all current outgoing edges in one update
for both views. Each snapshot carries a position token so an earlier turn
cannot replace it.

The inlined worker verifies the length and SHA-256 of the resting-board
file before decoding it. It signals `ready` only after checking the board
count and the empty board. A failed load discards any previous session.
Sorted half-keys are split into prefix offsets
and paired 12-bit suffixes. The membership index takes 922,102 bytes.
The worker remembers up to 512 recent placements per family for
undo, replay and repeated visits. The key includes all ten columns, the
drawn piece and the remaining pieces. It saves just the catalog move,
so the game still performs the drop and line clears on each visit.
Old entries leave in insertion order.

On a miss the [player](../src/engine/player.ts) tries two search modes in order.
The selected mode applies to the current piece and every subsequent draw
until the bag empties.

1. **Optimized** tries distinct in-bounds placements. It rejects continuations
   when the remaining pieces have too few cells or too little horizontal reach
   to fill the rows that must clear. A cache stores up to 16,384 answers.
   A hit requires the same ten 32-bit columns and bag mask. The mask and
   answer each take one byte.
2. **Exhaustive** runs only when the first pass finds no reply. It starts
   with fresh hints, tries all rotations at every column and skips the
   pruning and answer cache. The drop itself rejects out-of-bounds moves.

Both passes clear rows before checking for a loss, require a reply to every
possible remaining draw and check family membership at the end of the bag.
Each depth reuses a single scratch board. The [search tests](../tests/search.test.ts)
exercise move order, the independent retry and the work saved by pruning.

Both players try the current draw in a fixed catalog order. Only the
recursive search for a continuation can try a recent winning placement
for each shape first. Hints live for one search. They still have to pass
the normal checks. An unsuccessful hint leaves all other candidates
available. The Rust builder also tries the more restrictive draws first
when checking whether every draw has a reply. Its per-worker cache holds
32,768 full keys and Boolean answers. Neither optimization changes the
placement tie-break or the order in the stored record.

Undo retains at most 112 previous positions. With one piece left the
worker can compute the next set of replies while the final piece is on
screen, because the remaining draw is forced. Prepared replies are
accepted only for the exact destination.
The archive and Interactive view never supply future draws to the player.

With an index, opening a different group pauses the game. In standalone mode, the
explorer follows a shortest sequence of legal draws to the selected bag
and cell class. The normal player chooses
each placement. The route specifies no particular board.
The two views share up to 32 previous selections. Back restores the last board, its colors and the
selected draw without a network request. Searching for the currently
verified State ID also needs no read. An unverified live board still needs
an exact match in the index. During a pending inspection the last board,
family and page stay visible and play and stepping are disabled. Back
cancels that read without consuming history. Retry reopens a failed
destination. Stale responses are discarded.
Existing cells in a board selected by number appear in indigo because
the index stores no unique history. Following an edge carries known
colors through line clears. Escape restores the suspended game.
Play starts a new session with the selected occupancy, remaining bag
and colored cells. The worker checks that every occupied cell is drawn
exactly once and verifies family membership for a fresh bag. No earlier
moves are inferred. The marker follows the remaining bag from the first draw.

## Full graph on disk

The [Rust builder](../graph/src/main.rs) starts at the empty board with
all pieces available. Each row stores one legal placement per possible
draw. Children are computed with `crates/tetris-game`, sorted, deduplicated
and compared with earlier layers in their phase. The key keeps the
physical orientation, cavities and bag. Reflection is used only for
membership in the resting-board family. A layer is published by rename
after its rows have been written. Resuming replays the finished layers.

The checked archive for the pinned family and this placement order has
63 layers, 638,824,629 distinct positions and 1,738,485,570 directed moves.
It reaches 1,045,331 different refill boards, including the empty start.
The other 43 family members do not occur under this policy from empty.
The browser gets its totals from the loaded manifest.

The `atlas/1` files are little-endian. A binary layer contains fixed-width
rows with no per-file header. Traversal, replay and indexing share the
[native row layout](../graph/src/layer.rs). The
[viewer](../src/engine/archive-format.ts) computes the same width independently.
Each remaining piece adds one reply byte to the key. A fresh bag starts
with a 23-byte row, and the last draw uses a 17-byte row.

| Field | Layout |
| --- | --- |
| Board | Ten 12-bit column masks, column zero in the low bits, bit zero at the floor |
| Bag | One byte at offset 15, with a set bit for each available draw |
| Replies | One byte per available piece in O, I, S, Z, T, L, J order |
| Row size at depth d | 16 + 7 − (d mod 7) bytes |

The builder rejects a column that does not fit the storage field. The
12-bit packing is a checked property of what can be stored here. It does
not change the physical loss rule. Each reply is an index into the Rust
placement catalog. The two vertical J orientations are renamed when
converting to the player's convention. The [reader](../src/engine/archive.ts)
replays the drop and row compaction to derive the physical destination.

- `layer-N` contains the positions first encountered at distance N.
- `complete` records position, edge and layer counts after the frontier empties.
- `pages` stores a 16-byte first key followed by a 32-byte SHA-256 digest
  for each page of at most 1,024 rows. A page never crosses a bag or layer.
- `index.json` records format, family identity, completeness, totals, page
  size, runs and their directory digests. The overview needs only this manifest.

A run covers one partition at one depth. The [native writer](../graph/src/index.rs)
keeps named fields until it writes `runs[i]` as
`[partition, depth, firstRow, count, firstPage]`. Row numbers start over at
each depth. Page numbers span the entire `pages` file. When the bag changes,
the writer finishes the previous page and moves the new run’s first row
to the start of the same buffer. It reads one run’s directory at a time
to compute `hashes[i]`.

The partition number is `127 × (remainder / 2) + normalized bag mask − 1`.
A complete index covers all 635 partitions. Each network dot uses one
partition directly. The [manifest reader](../src/engine/archive-index.ts)
validates the runs once and keeps two views of the same records. The packager
uses file order. The position browser groups runs by partition in depth
order. Each run’s local offset counts the rows in earlier runs of that
partition, so a returning partition continues its previous numbering.

In development the browser reads a directory slice and the needed row page
by byte range.
Autoplay uses the worker for all outgoing arrows in both views. Interactive
keeps the position browser in place with a muted grid. During playback,
**Pause to browse** replaces the number selector. It pauses the game just
like the playback control. The selector returns in the same space and the
browser highlights the current board once its position is known. This
keeps the diagram steady and avoids reading an archive page on every move.
The browser verifies both digests and caps the raw cache at 1 MiB. It checks
the expected length of each directory and page even on cache hits. If a file
fails decoding or verification, the next read of that file bypasses the
browser's HTTP cache until a valid response replaces it. One row page
is at most 23,552 bytes. Finding an exact successor may check several
layers. Equality uses the complete key. The digests detect inconsistent
files relative to the manifest. Distribution still requires a trusted
manifest and transport.

## Static hosting

```text
Build machine                           Cloudflare
+--------------------------+            +-------------------------------+
| Bun + Vite               |  Wrangler  | tetrisatlas.com               |
| Viewer + verified pages  | ---------> | Workers Static Assets         |
+--------------------------+            | /                  HTML       |
                                        | /social-preview.png Share art |
                                        | /atlas/index.json  Manifest   |
                                        | /atlas/*.bin       On demand  |
                                        +---------------+---------------+
                                                        | HTTPS
                                                        v
                                        +-------------------------------+
                                        | Browser                       |
                                        | Board + interactive diagrams  |
                                        |      |               |        |
                                        |      v               v        |
                                        | Game Web Worker  Graph reader |
                                        | Local decisions  Page cache   |
                                        +-------------------------------+
```

The browser worker computes the replies for each draw. The graph reader
loads positions when a visitor explores the index. Cloudflare serves the
files without a custom request handler or database.

### From source to release

The [Vite configuration](../vite.config.ts) builds one self-contained
HTML file. Its head includes the canonical URL, Open Graph and X card
tags, and the site name as JSON-LD. Sharing services can read these
without running the game.

The [hosted viewer](../server/viewer.ts) uses Vite’s build API with an
extra plugin. It checks the strategy pin and emits the preview PNG,
header rules, a sitemap listing the home page and a `robots.txt` pointing
to the sitemap. Cloudflare may prepend its managed crawler directives.
The domain and release directory come from [Wrangler](../wrangler.json).

The [release task](../server/production.ts) builds the viewer in a fresh
directory, then packages the graph there. Files must fit the remaining
asset budget. The previous build stays available during packaging. The task
checks the previous release before staging and again before replacement.
Its manifest identifies the files the build owns. Missing bundles can be
rebuilt. Unexpected entries and symbolic links stop replacement.

Development and portable Vite previews use the [local range
server](../server/graph/serve.ts) on the native graph. A production
preview uses [Miniflare](../server/preview.ts) on the staged assets.
For viewer-only tests and benchmarks, the [test setup](../tests/browser/viewer.ts)
checks the [graph inventory](../server/graph/inventory.ts) before starting
Vite. It derives the distinct file names from the validated runs and
compares them with one listing of `atlas/`, including hidden entries.
Every expected file must be present and regular. Only the manifest is read.
The setup then links the graph into a temporary viewer build and removes
that build even after a test failure. The [Cloudflare tests](../tests/cloudflare.ts)
independently check the full release and graph file sizes.

[Workers Static Assets](https://developers.cloudflare.com/workers/static-assets/billing-and-limitations/)
returns whole files for range requests. The [packager](../server/graph/package.ts)
therefore splits each run into its own directory and independent gzip
bundles. The JSON manifest
adds `storage: "gzip-bundles"` and keeps the native counts and digests.
The [format](../src/engine/archive-format.ts) is shared by the browser,
packager and local server.

Each directory includes the first key and SHA-256 digest of every page
in that run. Its digest identifies the directory and all its data.
Bundle names include that digest, the bundle width and the bundle number.
The browser can cache these immutable files across viewer updates. It
revalidates the manifest and HTML. The [header rules](../server/_headers)
ship with the assets.

Each bundle covers at most 40 pages, or 942,080 bytes before compression.
The browser bounds both input and decompressed output at 1 MiB per read.
It streams the gzip data into a decoder and keeps only the requested
page after checking its digest. The 1 MiB cache limit covers retained
directory and page bytes. Active downloads and decoding use additional
temporary memory.

After the HTML loads, the inline game worker can play through a
disconnect. An uncached position still needs a connection. Each
[lookup](../src/engine/graph-request.ts) gets eight seconds from the first
network read for all its directories and bundles together. A connection
failure or gateway response (502, 503 or 504) can consume its single retry.
The manifest has its own budget. Reconnecting retries a failed manifest.
A failed selection keeps the last confirmed board. **Retry** starts a new
lookup with a fresh budget. Leaving the selection cancels its read.

## Production checks

- The [indexed tests](../tests/archive.indexed.ts) run separately from
  the synthetic fixtures. They share the [native graph checks](../server/graph/native.ts)
  with the packager and the full local browser suite. Startup checks cover
  the manifest and file sizes. Packaging also verifies page and layer data.
- [Cloudflare tests](../tests/cloudflare.ts) check the release inventory
  against the [Free plan limits](https://developers.cloudflare.com/workers/platform/limits/)
  and serve real files through Miniflare and workerd. Sixteen groups of
  four simultaneous reads cover the viewer, manifest, directories and
  bundles. The 95th percentile for both the full sample and binary reads
  must stay below 100 ms. The sampled asset isolates together must stay
  below 64 MiB.
- [Browser tests](../tests/browser/production.e2e.ts) exercise the shipped
  graph on desktop and mobile, including offline play, interrupted
  searches, late responses, corrupt files and recovery. The live suite
  uses the same cases over HTTPS.
- [Prefetch tests](../tests/browser/prefetch.e2e.ts) cover the selected
  destination, page navigation, interrupted and corrupt responses,
  connection preferences, leaving Interactive during a download and
  clicks that race the download.
- The [Interactive benchmark](../tests/browser/performance.e2e.ts) compares
  three passes over the same recorded path after opening an indexed board.
  Chromium's HTTP cache is disabled and each graph read has 50 ms of added
  delay. The first pass selects immediately. The second previews each
  destination for 150 ms. The third waits for the expected transfers
  before selecting. All passes must load the same files and byte
  counts and show the same boards. Warm selections must start no new reads,
  halve the median time to the board update and improve the 95th percentile.
  This measures a successful prefetch. The time spent previewing is excluded
  and a visitor who changes targets can spend bytes on an unused preview.
- [Game worker tests](../tests/browser/performance.e2e.ts) replay twice
  the undo window with the graph disabled. Chromium compares every State
  ID against the native game and periodically checks the painted board
  and available pieces. The 95th percentile from key event to board state
  update must stay below 100 ms with reduced motion. Sampled worker memory
  must stay below 32 MiB.
- The [navigation benchmark](../tests/browser/performance.e2e.ts) opens
  32 boards and steps back through their exact State IDs. After four
  warm-up cycles, another twelve cycles must cause no graph transfers
  and retain less than 1.5 MiB of additional page heap after garbage
  collection. This checks the UI subscriptions separately from the worker.

These are local regression budgets. Memory samples cover used V8 heap,
plus backing storage for the worker. They exclude other process memory and can miss
short-lived peaks. Local timings depend on hardware and load. Public
requests also include network and edge latency.

## Evidence and limits

The two inputs come from the native rule player.

| File | Scope |
| --- | --- |
| [leaf.gaps](../src/family/leaf.gaps) | 568,391 bytes, 522,780 mirror representatives, 1,045,374 physical resting boards |
| [ready-game.txt](../tests/fixtures/ready-game.txt) | 3,584 native answers including rotations, columns, clears, bag masks and all ten columns |

The fixture comparison tests agreement on that recording. The first-bag
test compares all 7,616 outgoing choices from 4,069 positions and checks
the 876 distinct refill destinations. The index tests also sample each
group at each recorded depth and check the five-bag return to empty.
The full membership test checks the
compact index on all 7¹⁰ keys. These checks do not prove general equivalence
of the JavaScript and Rust players.

A complete directory requires a separate replay of every stored answer
using the workspace game. The replay reconstructs the exact frontier from
empty, checks each record against it, validates bag consumption, loss and
refill membership, and requires the frontier to become empty with matching
totals. This checks reachability and closure of the stored directed policy.
It does not rerun the winning-move search. A different safe reply could
also pass a closure check. This native computation is distinct from
machine checking a proof in BendTT. A partial index makes no claim about
coverage beyond its last completed layer.
