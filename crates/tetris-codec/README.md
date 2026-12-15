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

use tetris_codec::{BoardCodec, BoardId};
use tetris_game::{StandardTetris, TetrisBoard};

const CODEC: BoardCodec<StandardTetris, 4, 2> = BoardCodec::new();

fn main() -> Result<(), tetris_codec::Error> {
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
| `ID_BITS` / `ID_BYTES` | Fewest bits that hold every ID, and the size of the ID's integer. |
| `table_payload_bytes()` | Bytes in the embedded node and prefix arrays. |

Encoding returns an `Error` that names the rule a rejected board breaks. Decoding cannot fail,
because a `BoardId` is always in range.

## Supported configurations

The crate supports a fixed list of configurations, declared in
[`generator/codec_configuration.rs`](generator/codec_configuration.rs). Using any other
combination stops compilation with a message that names that file. To support a new combination
of columns, height cap and hole cap, add an entry to the list.

An entry must have 1 to 14 columns and a height cap of 2 to 28 rows, and its hole cap must not
exceed what the board can hold. [`src/limits.rs`](src/limits.rs) defines these limits, and every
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

The build script also returns an error, naming the piece and rotation, if a piece shape from the
canonical engine breaks an assumption the rules rely on.

A codec's height cap must also fit the game's board height, and that height must be at most 28
rows. A game that breaks this fails to compile.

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
    0 0 0    root, A, B         none                              0
    0 0 1    root, A, B         B: 1                              1
    0 1 1    root, A, C         A: 2, then C: 0                   2
    1 0 0    root, D, E         root: 3                           3

    Decoding ID 2:  root  2 < 3   cell 0 empty
                    A     2 >= 2  cell 1 occupied, 0 remains
                    C     0 >= 0  cell 2 occupied            ->  board 0 1 1
```

A unit test in [`src/decision_table.rs`](src/decision_table.rs) builds exactly this table.

The graph admits a board when it passes these rules. Each is a necessary condition for a board to
arise in play that respects the height cap, so the rules never exclude such a board.

1. The occupied-cell count is a multiple of `gcd(4, columns)`.
2. The board has at most `MAX_HOLES` holes.
3. No row is full, and no empty row lies below an occupied row.
4. At the height cap, at most one run of top-row cells lacks support, and it has at most three cells.
5. The board is not in a known family of boards that no legal move can enter.
6. A board with two or more separate runs at the height cap is the result of placing some
   tetromino without clearing a row.

```text
    #  occupied      .  empty      o  the last piece      height cap of 4 in each picture

    rule 2: a hole            rule 3: a full row         rule 3: a floating row
    . . . .                   . . . .                    . . . .
    # # # .                   . . . .                    # . . #
    . # # .  <- empty cell    # # # #  <- should have    . . . .  <- empty row below
    # # # .     under a cell  # . # #     been cleared   # # . #     an occupied row

    rule 4: two unsupported top runs
    # . . . # .     The top row has two runs, in columns 0 and 4. Neither has a
    . # . . . #     cell directly below it. A piece that ends at the cap can
    # # # . # #     leave one such run of at most three cells, never two.
    # # # . # #

    rule 5: the isolated-cap family
    # . # . . .     Columns 0 and 2 reach the cap and are not adjacent.
    . . # . . .     Column 0 holds the board's only hole, above the floor.
    # . # . . .     Every other column is solid and no taller than the hole's row.
    # . # # . .     Lifting any last piece off leaves a board of the same family.

    rule 6: separate runs at the cap need a last piece
    o . . . # .     The top row has two runs, so one piece cannot have made both.
    o . . . # .     Some tetromino must lift off and leave no empty row. Here the
    o . . . # #     vertical I marked o can: it stands on the floor and every row
    o # # . # #     keeps another cell. This board is admitted.
```

A unit test encodes each pictured board and checks the outcome shown.
Rules 4 to 6 apply only where they are sound and not already implied.
[`generator/admission_rules.rs`](generator/admission_rules.rs) states the conditions and the
argument for each rule. The canonical engine supplies the piece shapes.

## Where things live

```text
    generator/codec_configuration.rs        the supported configurations
                   |
                   v
    build.rs, once per configuration:
      generator/decision_diagram.rs         general engine for Boolean functions of the cells
      generator/admission_rules.rs          the rules above, built with that engine
      generator/counted_graph.rs            table nodes with board counts
      src/table_format.rs                   binary layout, writer and reader
                   |
                   v
    one table file per configuration in Cargo's OUT_DIR
                   |
                   v
    src/embedded_tables.rs                  embeds each table; maps a configuration to its table
    src/configuration.rs                    type-level configuration and the ID integer choice
    src/decision_table.rs                   the two walks: rank (encode) and unrank (decode)
    src/codec.rs, src/board_id.rs           the public BoardCodec and BoardId
```

Graph generation never runs in the library or at run time. `generator/` is compiled into the
build script, and into the unit tests that compare each embedded table with a freshly built
graph. `src/limits.rs` and `src/table_format.rs` are shared by the build script and the library.

The build script runs again only when the generator, the table format or the canonical engine
changes. It then rebuilds every table, which takes roughly ten seconds, and rewrites only the
files whose contents changed. It records each table's generation time and size in
`codec-build.tsv` next to the tables.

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
eight steps of encoding with one lookup. The diagram at the top of
[`src/table_format.rs`](src/table_format.rs) defines the file layout. Inspection tools can pass
a table file's bytes to `table_format::BinaryTable::parse`.

## Tests and benchmarks

Run these commands from the workspace root:

```sh
cargo test --locked -p tetris-codec
cargo clippy --locked -p tetris-codec --all-targets -- -D warnings
cargo run --release -p tetris-codec --example board_roundtrip
cargo bench -p tetris-benches --bench benches -- board_codec/
cargo bench -p tetris-benches --bench benches -- board_codec_six_columns/
```

The tests compare every board of several small configurations with an independent oracle that
replays moves in the canonical engine. They also check round trips, counts, error precision, the
embedded tables against freshly built graphs, and the Boolean engine against truth tables.
Ignored audits additionally check that legal histories are never excluded. Passing these checks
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
