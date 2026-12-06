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

An entry must have 1 to 14 columns and a height cap of 2 to 28 rows, its hole cap must not exceed
what the board can hold, and its board count must fit `u64`. The build fails if an entry breaks
one of these limits. A large hole cap makes the table larger and slower to generate.

A codec's height cap must also fit the game's board height, and that height must be at most 28
rows. A game that breaks this fails to compile.

## IDs and sizes

`BoardId<C, ROWS, MAX_HOLES>` wraps the smallest of `u8`, `u16`, `u32` and `u64` that holds every
ID, and has that integer's size and alignment. The configuration is part of the type, so Rust
rejects an ID from another game, height cap or hole cap even when both use the same integer.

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

The graph admits a board when it passes these rules. Each is a necessary condition for a board to
arise in play that respects the height cap, so the rules never exclude such a board.

1. The occupied-cell count is a multiple of `gcd(4, columns)`.
2. The board has at most `MAX_HOLES` holes.
3. No row is full, and no empty row lies below an occupied row.
4. At the height cap, at most one run of top-row cells lacks support, and it has at most three cells.
5. The board is not in a known family of boards that no legal move can enter.
6. A board with two or more separate runs at the height cap is the result of placing some
   tetromino without clearing a row.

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
