# Tetris board codec

`tetris-codec` converts a board to an integer ID and converts that ID back to the same board.
IDs fill the range `0..BOARD_COUNT` without gaps, and the empty board has ID `0`.

```text
                   encode
    Tetris board -----------> BoardId
                 <-----------
                   decode
```

All expensive work happens when the crate is built. For each supported configuration the build
script generates a table, and the library embeds it. At run time, encoding and decoding each walk
that table once, with one step per board cell, and allocate nothing.

The codec rejects boards that break its rules. A board that passes them can still be unreachable
in play: an ID does not certify reachability or a strategy that survives forever.

## Usage

Use the repository's pinned nightly Rust toolchain.

```rust
#![feature(generic_const_exprs)]
#![allow(incomplete_features)]

use tetris_codec::{board_id::BoardId, codec::BoardCodec};
use tetris_game::{StandardTetris, TetrisBoard};

const CODEC: BoardCodec<StandardTetris, 4, 2> = BoardCodec::new();

fn main() -> Result<(), tetris_codec::error::Error> {
    let board = TetrisBoard::from_limbs([3, 3, 0, 0, 0, 0, 0, 0, 0, 0]);
    let id = CODEC.encode(&board)?;
    assert_eq!(CODEC.decode(id), board);

    // An ID converts to and from a plain integer. The way back is range-checked.
    let raw = u64::from(id);
    assert_eq!(BoardId::try_from(raw)?, id);
    Ok(())
}
```

`BoardCodec<C, ROWS, MAX_HOLES>` has three parameters. Together they are a *configuration*.

| Parameter | Meaning |
|---|---|
| `C` | Game configuration. Supplies the board width and the engine's board height. |
| `ROWS` | Height cap. The codec assumes play that never leaves a board taller than this after a clear. |
| `MAX_HOLES` | Most holes an encoded board may have. A hole is an empty cell below an occupied cell in its column. |

Boards earlier in a game can exceed the hole cap, and a piece can extend above the height cap
before rows clear. The rules consider all seven tetrominoes, even if `C::PIECE_SET` has fewer.
They do not track bag order.

| API | Purpose |
|---|---|
| `BoardCodec::new()` | Creates the zero-sized codec. Every check happens at compile time. |
| `encode` / `decode` | Convert an engine board to a `BoardId` and back. |
| `encode_rows` / `decode_rows` | The same for bottom-first `[u16; ROWS]` row masks. |
| `BoardId::try_from(u64)` / `u64::from(id)` | Convert between an ID and a plain integer. |
| `BOARD_COUNT` | Number of boards the configuration admits. |
| `ID_BYTES` | Size of the ID's integer. |

Encoding returns an `Error` that names the rule a rejected board breaks. Decoding cannot fail,
because a `BoardId` is always in range.

## Supported configurations

The crate supports a fixed list of configurations, declared in
[`generator/codec_configuration.rs`](generator/codec_configuration.rs). Using any other
combination stops compilation with a message that names that file. To support a new combination
of columns, height cap and hole cap, add an entry to the list.

An entry must have 1 to 14 columns and a height cap of 2 to 28 rows, and its hole cap must not
exceed what the board can hold. The list's own file defines these limits as constants, and every
error message is built from its constants. A large hole cap makes the table larger and slower to
generate.

Every mistake in the list stops the build, at the earliest point it can be known:

```text
    mistake in the list                     caught                          reported as
    -------------------------------------   -----------------------------   ---------------------------
    width, height cap or hole cap outside   while the list is compiled      compile error at the
    the limits                                                              entry's own line
    the same configuration listed twice     while the list is compiled      compile error at the list
    more boards than a u64 ID can number    while its table is generated    build script panic naming
                                            (known only after counting)     the configuration
    a codec for a configuration that is     while the caller is compiled    compile error naming
    not in the list                                                         codec_configuration.rs
```

The build script also stops, naming the piece and rotation, if a piece shape from the canonical
engine breaks an assumption the rules rely on.

A codec's height cap must also not exceed the game's board height. A codec that breaks this
fails to compile. The engine itself limits how tall a game can be.

## IDs and sizes

`BoardId<C, ROWS, MAX_HOLES>` wraps the smallest of `u8`, `u16`, `u32` and `u64` that holds every
ID, and has that integer's size and alignment. The configuration is part of the type, so Rust
rejects an ID from another game, height cap or hole cap even when both use the same integer.

```text
    BOARD_COUNT of the configuration
                 |
                 v
    largest ID = BOARD_COUNT - 1
                 |
                 v
    smallest of u8, u16, u32, u64 that holds it
                 |
                 v
    BoardId<C, ROWS, MAX_HOLES>
    +-- that integer
    +-- zero-sized marker for the game configuration
```

| Columns | Height cap | Hole cap | Boards | ID bits | ID integer |
|---:|---:|---:|---:|---:|---|
| 10 | 2 | 0 | 25,635 | 15 | `u16` |
| 10 | 4 | 1 | 58,149,719 | 26 | `u32` |
| 10 | 4 | 2 | 392,054,014 | 29 | `u32` |
| 10 | 5 | 1 | 459,948,915 | 29 | `u32` |
| 10 | 6 | 1 | 2,551,894,523 | 32 | `u32` |
| 10 | 20 | 0 | 3,219,940,489,101 | 42 | `u64` |

An ID is a board's position among the admitted boards, ordered by column and within a column from
the top cell down. Mirrored boards have distinct IDs unless the board is symmetric.

```text
    A 4-column board with a height cap of 3. The numbers give the order in which
    cells are compared, most significant first. The table decides them in this order.

    row 2 (top)      0   3   6   9
    row 1            1   4   7  10
    row 0 (floor)    2   5   8  11

                    col col col col
                     0   1   2   3
```

IDs depend on the rules. After a rule changes, stored IDs name different boards: create new
datasets or encode the original boards again. The crate has no compatibility decoder.

## How it works

A configuration's table is a decision graph. Each node asks whether one cell is occupied. Cells
are asked in a fixed order, by column and within a column from the top down, and boards whose
remaining cells are constrained in the same way share nodes.

```text
                         cell occupied?
                          /          \
                     no /            \ yes
                       v              v
                  zero child       one child
                       \              /
                        further cells
                               |
                      +--------+--------+
                      |                 |
                    reject            accept
                    no ID         board has an ID
```

Each node stores the number of admitted boards below its zero branch. Encoding adds that number
whenever it takes the one branch, and the total is the ID. Decoding compares the ID with the same
number to choose a branch.

```text
    A made-up table over three cells that admits four boards.
    Each node shows the cell it decides and its zero-branch count.

                       root: cell 0, count 3
                      0 /                 \ 1
            A: cell 1, count 2         D: cell 1, count 1
            0 /           \ 1          0 /           \ 1
    B: cell 2,       C: cell 2,     E: cell 2,       reject
       count 1          count 0        count 1
     0 /   \ 1       0 /   \ 1      0 /   \ 1
   accept accept   reject accept  accept reject

    board    path               counts added on one-branches     ID
    000      root, A, B         none                              0
    001      root, A, B         B: 1                              1
    011      root, A, C         A: 2, then C: 0                   2
    100      root, D, E         root: 3                           3

    Decoding ID 2:  root  2 < 3   cell 0 empty
                    A     2 >= 2  cell 1 occupied, 0 remains
                    C     0 >= 0  cell 2 occupied            ->  board 011
```

A unit test in [`src/decision_table.rs`](src/decision_table.rs) builds exactly this table.

### The six admission rules

The graph admits a board when it passes all six rules below. Each is a necessary condition for a
board to arise in play that respects the height cap, so the rules never exclude such a board.

Each rule is described the same way: what it says, why it holds, when it applies, which error
the codec reports for a board that breaks it, and one rejected and one admitted example.

```text
    #  occupied    .  empty    o  the last piece
    Every picture is a board of 6 columns with a height cap of 4 and a hole cap of 2,
    drawn top row first.

    Rule 1: cell count                                    reports OccupancyResidue
      Says     the number of occupied cells is a multiple of gcd(4, columns).
      Why      a piece adds 4 cells, and a cleared row removes one cell per column.
      Applies  to every configuration.

      rejected       admitted       With 6 columns the count must be even.
      ......         ......
      ......         ......
      ......         ......
      #.....         ##....
      1 cell         2 cells

    Rule 2: hole cap                                      reports TooManyHoles
      Says     the board has at most MAX_HOLES holes. A hole is an empty cell with an
               occupied cell above it in its column.
      Why      it is the configuration's own limit, not a fact about Tetris.
      Applies  whenever a board could hold more holes than the cap.

      rejected       admitted
      ......         ......
      ####..         .###..
      ...#..         ...#..
      #####.         ####..
      3 holes        2 holes

    Rule 3: rows                                          reports FullRow or EmptyInternalRow
      Says     no row is full, and no empty row lies below an occupied row.
      Why      a full row is cleared as soon as it forms, the rows above a cleared row
               drop down, and a piece always rests on the floor or on another cell.
      Applies  to every configuration.

      rejected       rejected       admitted
      ......         ......         ......
      ......         ##....         ......
      ##....         ......         ##....
      ######         ####..         ####..
      full row       empty row
                     under cells

    Rule 4: top-row runs at the cap                       reports UnsupportedTopRun
      Says     in a top row at the height cap, at most one run of cells has no cell
               directly below it, and that run is at most three cells long.
      Why      a piece that ends at the cap can leave one such run, of at most three
               cells, and never two.
      Applies  from 4 columns, with a hole cap of at least 2.

      rejected       admitted
      #...#.         #....#         Left: both top runs hang over empty cells.
      .#...#         .#...#         Right: the run in column 5 rests on the cell below
      ###.##         ###.##         it, so only the run in column 0 is unsupported.
      ###.##         ###.##

    Rule 5: the isolated-cap family                       reports ImpossibleBoard
      Says     the board is not in this family: it has exactly one hole; at least two
               columns reach the cap and no two of them are adjacent; one of them
               holds the hole, above the floor and within the top four rows; every
               other column is solid and no taller than the hole's row.
      Why      lifting any last piece off such a board leaves another board of the
               family, so none of them can be reached from an empty board.
      Applies  from 5 columns, with a height cap of at least 4 and a hole cap of at
               least 1.

      rejected       admitted
      #.#...         #.#...         Left: columns 0 and 2 reach the cap, and column 0
      ..#...         #.#...         holds the board's only hole.
      #.#...         #.##..         Right: there is no hole, so the board is outside
      #.##..         #.##..         the family.

    Rule 6: a last piece                                  reports ImpossibleBoard
      Says     if the top row at the cap has two or more separate runs, some tetromino
               can be lifted off the board without leaving an empty row.
      Why      one piece cannot have made two separate runs, so the board before the
               last piece also reached the cap, and it had no empty row.
      Applies  from 5 columns, except where rules 1 to 5 already imply it.

      rejected       admitted
      #.#...         o...#.         Left: the only tetromino that can be lifted is the
      #.#...         o...#.         vertical I in column 2, and lifting it empties the
      #.#.#.         o...##         bottom row.
      ..#...         o##.##         Right: the vertical I marked o lifts off, and every
                                    row keeps another cell.
```

A unit test encodes every example above and checks the outcome shown.
[`generator/admission_rules.rs`](generator/admission_rules.rs) implements each rule as one
function, in this order. The canonical engine supplies the piece shapes.

## Where things live

```text
    generator/codec_configuration.rs        the supported configurations
                   |
                   v
    build.rs, once per configuration:
      generator/decision_diagram.rs         general engine for Boolean functions of the cells
      generator/admission_rules.rs          the rules above, built with that engine
      generator/counted_graph.rs            table nodes with board counts, written as a table file
                   |
                   v
    one table file per configuration in Cargo's OUT_DIR, plus a catalogue
    that records each table's root, board count and record counts
                   |
                   v
    src/table_format.rs                     the stored records and the file layout
    src/embedded_tables.rs                  embeds each table; maps a configuration to its table
    src/configuration.rs                    type-level configuration and the ID integer choice
    src/decision_table.rs                   the two walks: rank (encode) and unrank (decode)
    src/codec.rs, src/board_id.rs           the public BoardCodec and BoardId
```

Graph generation never runs in the library or at run time. `generator/` is compiled into the
build script, and into the unit tests that compare each embedded table with a freshly built
graph. `src/table_format.rs` is shared by the build script and the library.

The build script runs again only when the generator, the table format or the canonical engine
changes. It then rebuilds every table, which takes roughly ten seconds, and rewrites only the
files whose contents changed.

At run time a call touches only the codec's own table:

```text
    Caller               BoardCodec                DecisionTable
      |                      |                          |
      | new()                |                          |
      |--------------------->|   zero-sized: the type selects the table
      |                      |                          |
      | encode(&board)       |                          |
      |--------------------->| board within the cap?    |
      |                      | rank(cells)              |
      |                      |------------------------->| prefix jump, then
      |                      |<------- Some(rank) ------| one step per cell
      |<---- Ok(BoardId) ----|                          |
      |                      |   None: name the broken rule and return Err
      |                      |                          |
      | decode(id)           |                          |
      |--------------------->| unrank(id)               |
      |                      |------------------------->| one step per cell
      |                      |<------ cell values ------|
      |<------- board -------|                          |
```

Each configuration has its own embedded arrays, so the linker can discard the tables a program
does not use. A table stores its nodes in one of two widths, chosen by the size of the graph. A
table for a board with at least eight cells also stores prefix jumps, which replace the first
eight steps of encoding with one lookup. A table file holds only these records; the diagram at
the top of [`src/table_format.rs`](src/table_format.rs) draws its layout. The build script
writes each file in the byte order of the target, so the library reads it unchanged on
little-endian and big-endian targets alike, including when cross-compiling.

## Tests and benchmarks

Run these commands from the workspace root:

```sh
cargo test --locked -p tetris-codec
cargo clippy --locked -p tetris-codec --all-targets -- -D warnings
cargo bench -p tetris-benches --bench benches -- board_codec/
cargo bench -p tetris-benches --bench benches -- board_codec_six_columns/
```

The tests compare every board of several small configurations with an independent oracle that
replays moves in the canonical engine. They also check round trips, counts, error precision, the
embedded tables against freshly built graphs, and the Boolean engine against truth tables.
Audits replay legal play in the engine and check that no board it reaches is excluded, and a
pinned digest per ten-column configuration detects any renumbering of IDs. Passing these checks
does not prove that every represented board is reachable.
Run the repository's full workspace checks before merging.

The fixed benchmark set measures encoding and decoding of engine boards and row masks. Each
configuration uses 256 board samples from fixed-seed legal play, set up outside the timed work.

| Collection | Configurations | Timed cases |
|---|---|---:|
| Ten columns | Heights 4, 5, 6 with holes 0 through 4, plus height/hole pairs 2/0, 2/4, 20/0 | 72 |
| Six columns | Height 3 with 2 holes | 4 |

Compare results with the same host, toolchain, features, samples, and benchmark settings.
Use `never-inline` only for assembly inspection, not normal performance measurements.

## Reachability research

The playground sampler searches for legal histories and candidate impossible boards.
Sampling does not change codec membership. A board with no sampled visit remains unknown.

```sh
cargo run --release -p tetris-playground --bin tetris_codec_reachability -- run --help
```

Keep datasets tied to their codec rules and ID ordering. The sampler fingerprints the codec's
source files, so a change to them can prevent a dataset from resuming even when IDs stay the same.
Use the sampler's verification command to replay saved evidence.
