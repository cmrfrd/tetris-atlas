# Tetris board codec

`tetris-codec` converts a board to an integer ID and converts that ID to the same board.
IDs fill the range `0..BOARD_COUNT` without gaps. The empty board has ID `0`.

```text
                   encode
    Tetris board -----------> integer ID
                 <-----------
                   decode
```

The build generates common configurations natively and caches their tables.
The compiler selects the ID backing integer. Other configurations use the same constructor in const evaluation.
Runtime queries read shared tables and do not allocate memory.

The codec rejects boards that break its rules. Some boards that pass these rules can still be unreachable during play.
An ID does not certify reachability or a strategy that survives forever.

## Usage

Use the repository's pinned nightly Rust toolchain.

```rust
#![feature(generic_const_exprs)]
#![allow(incomplete_features, long_running_const_eval)]

use tetris_codec::BoardCodec;
use tetris_game::{StandardTetris, TetrisBoard};

fn main() -> Result<(), tetris_codec::Error> {
    type Codec = BoardCodec<StandardTetris, 4, 2>;
    const CODEC: Codec = Codec::new();

    let board = TetrisBoard::from_limbs([3, 3, 0, 0, 0, 0, 0, 0, 0, 0]);
    let id = CODEC.id(&board)?;
    let restored = CODEC.board_from_id(id)?;

    assert_eq!(restored, board);
    Ok(())
}
```

The call to `CODEC.id(&board)` lets Rust infer the board dimensions from `StandardTetris`.
Decoding returns the same native board type. Here the board has 10 columns and 20 rows, with a codec height cap of 4.

`BoardCodec<C, ROWS, MAX_HOLES>` has three parameters:

| Parameter | Meaning |
|---|---|
| `C` | Game configuration. Supplies the board width and native board height. |
| `ROWS` | Height cap for every board after row clearing in the assumed history. |
| `MAX_HOLES` | Maximum holes in the board to encode. A hole is an empty cell below an occupied cell in its column. |

Earlier boards can exceed the hole limit. A placed piece can extend above the height cap before rows clear.
The rules consider all seven tetrominoes, including when `C::PIECE_SET` contains fewer pieces.
They do not track bag order.

The supported range is 1 to 14 columns and a height cap of 2 to 28 rows.
The cap must fit the native game height. The native game height must also be at most 28 rows.
One-row configurations fail at compile time.

These ranges do not guarantee that every combination compiles.
Construction must fit the node budget, and the board count must fit `u64`.
Large hole limits can make compilation slow or exceed those limits.
`try_new()` returns constructor configuration errors, but it cannot recover from a const-evaluation failure.

## IDs and sizes

Each ID wraps the smallest supported integer that holds every ID.
For example, 256 boards need IDs `0..=255`, which fit in `u8`.

```text
    compiled board count
             |
             v
    IdWidth<BYTES>
    BYTES = 1, 2, 4, or 8
             |
             v
    u8, u16, u32, or u64
             |
             v
    BoardId<C, ROWS, MAX_HOLES>
    private integer + zero-sized marker
```

`BoardId<C, ROWS, MAX_HOLES>` ties the integer to one codec configuration.
Rust rejects IDs from another game configuration, height cap, or hole limit, even when both IDs use `u32` storage.
The wrapper has the same size and alignment as its backing integer.

Encoding creates valid IDs. `BoardId::try_from(raw_u64)` checks the configuration and the dense range before creating an ID.
`id.get()` returns the backing integer. `u64::from(id)` returns its numeric value as `u64`.
Both operations return a copy and provide no mutable access to the stored integer.
Raw data still needs the correct configuration and encoding version when stored or read.

| Columns | Height cap | Hole cap | Boards | ID bits | Backing integer |
|---:|---:|---:|---:|---:|---|
| 10 | 2 | 0 | 25,635 | 15 | `u16` |
| 10 | 4 | 1 | 58,149,719 | 26 | `u32` |
| 10 | 4 | 2 | 392,054,014 | 29 | `u32` |
| 10 | 5 | 1 | 459,948,915 | 29 | `u32` |
| 10 | 6 | 1 | 2,551,894,523 | 32 | `u32` |
| 10 | 20 | 0 | 3,219,940,489,101 | 42 | `u64` |

ID bits describe the minimum packed width. The backing integer can use more bits.
For example, a 29-bit ID uses a four-byte `u32`.

| API | Purpose |
|---|---|
| `id` / `board_from_id` | Convert native engine boards with configuration-specific IDs. |
| `id_rows` / `rows_from_id` | Convert bottom-first `[u16; ROWS]` row masks. |
| Methods ending in `_u64` | Convert with explicit `u64` IDs. |
| `BOARD_COUNT` | Number of represented boards. |
| `ID_BITS` / `ID_BYTES` | Minimum packed bits and native integer bytes. |
| `table_payload_bytes()` | Bytes in the retained node, level, and prefix arrays. Excludes metadata and compiler scratch memory. |
| `required_bytes(bits)` | Bytes for a dense payload with this many bits per board. Does not allocate or create a file. |

A one-byte payload per board needs `BOARD_COUNT` bytes.
This payload is separate from the codec's graph tables.

Mirrored boards have distinct IDs unless the board itself is symmetric.
IDs depend on the current rules and ordering. After either changes, create new datasets or encode the original boards again.
The crate has no compatibility decoder.

## How it works

The codec uses one reduced decision graph.
Each decision asks whether one cell is occupied. Decisions follow columns from left to right and cells from top to bottom.
Identical remaining decisions share graph nodes.

```text
                         cell occupied?
                          /          \
                     no /            \ yes
                       v              v
                  zero child       one child
                       \              /
                        further decisions
                               |
                      +--------+--------+
                      |                 |
                    reject            accept
                    no ID         board receives ID
```

Each node stores the number of accepted boards below its zero branch.
Encoding adds this count when it takes the one branch.
Decoding uses the same count to choose a branch.

The graph rejects full rows, empty internal rows, too many holes, and incompatible occupied-cell counts.
It also applies top-support, predecessor, and isolated-column restrictions where their conditions hold.
These restrictions assume the stated height cap. They do not establish exact reachability from an empty board.
The canonical engine supplies the piece geometry and game behavior.

### Build-time construction

The crate generates a fixed set of configurations for the examples, tests, and benchmarks.
This set includes 10 columns, heights 4 through 6, and hole limits 0 through 4.
It also includes narrow and tall boundary cases.

```text
    rules + canonical piece geometry
                   |
           native graph builder
                   |
        pack each configuration separately
                   |
       checked cache in Cargo OUT_DIR
                   |
                   v
    GameDimensions<C, ROWS, MAX_HOLES>
                   |
          configuration registered?
             /             \
           yes              no
            |                |
      cached records    const graph builder
            |                |
            |           pack live records
             \              /
              v            v
           CompiledConfig::TABLES
           +-- Small, Medium, or Wide records
           +-- optional cell levels
           +-- optional encoding prefixes
                   |
            compiled board count
                   |
            smallest ID integer
```

Both paths use the same graph constructor and packing rules. They produce the same IDs.
A type-level switch prevents cached configurations from instantiating the const constructor.
The fallback preserves support for other parameters without a registration requirement.
The workspace limits in [`src/construction.rs`](src/construction.rs) apply to both paths.
The symbolic node budget controls scratch space. The emitted table stores only live packed records.

Each configuration has independent runtime arrays. The linker can discard unused tables.
The build does not create a universal pool or an excluded-board list.
Runtime queries do not use construction scratch arrays.

[`codegen/codec_configuration.rs`](codegen/codec_configuration.rs) lists the configurations
generated at build time and selects the fixed scratch workspace for each native constructor call.
The build script writes the resulting graph to a binary table. Tests use the same native builder
to compare the embedded tables against fresh graphs.
The generated `codec-tables.rs` lists each configuration and its binary file.
[`src/decision.rs`](src/decision.rs) uses that catalogue to embed the tables and resolve counts
and typed arrays at compile time. Little-endian targets use a checked whole-array cast for
decision nodes. Big-endian targets convert the integer fields during constant evaluation.

The cache lives in Cargo's private build output directory under `target/`. The build verifies
each file's digest before the compiler embeds it directly from the cache. Cache files use the
generator's timestamp so publishing them avoids an extra Cargo rebuild. Cargo watches the active
blobs and checksums for changes. The cache directory is keyed by the SHA-256 digest of the compiled
generator, which includes the linked engine code. Library-only edits reuse the generated graphs.
Deleting Cargo's build outputs removes the cache.
The build writes generation times, table sizes, and cache hits to `codec-build.tsv`.

Unregistered configurations can still take a long time in const evaluation and emit progress
warnings. Add frequently used configurations to the crate's native generation set when needed.
The set is bounded: generating every possible parameter combination is not practical.

### Binary table format

Binary files are under `cache/<fingerprint>/` in the codec build script's `OUT_DIR` and
are named by columns, row cap, and hole cap, as in `10-4-2.bin`. The generated
`codec-tables.rs` names the cache directory used by that build. The format
uses unsigned little-endian integers. The packet diagram in
[`src/binary_table.rs`](src/binary_table.rs) defines the file layout, including
the supported node widths and optional traversal sections.

Rust inspection tools can pass a byte slice to `binary_table::BinaryTable::parse`
and read its decision nodes, levels, and prefix jumps. The reader checks the header
and section bounds. Its `header()` method exposes the configuration and graph
metadata as native integers. Codec tests compare the decoded records and
accelerators with the shared graph constructor.

### Runtime queries

`BoardCodec` contains only `PhantomData<C>` and occupies zero bytes.
Its type supplies the shared tables. Creating another handle does not rebuild the graph or copy its arrays.

```text
    Caller           BoardCodec         Shared tables
      |                  |                    |
      | new()            |                    |
      |----------------->|                    |
      |<-- empty handle -|                    |
      |                  |                    |
      | id(&board)       |                    |
      |----------------->| rank board cells   |
      |                  |------------------->|
      |                  |<----- u64 rank ----|
      |                  | wrap rank in ID    |
      |<---- Ok(id) -----|                    |
      |                  |                    |
      | board_from_id(id)|                    |
      |----------------->| select cell values |
      |                  |------------------->|
      |                  | check range, walk  |
      |                  |<---- cell bits ----|
      |<--- Ok(board) ---|                    |
```

Some configurations use a prefix table to skip the first eight encoding decisions.
Graphs that skip cell decisions retain cell levels for traversal.
Both paths use the same graph rules and ID order.

Invalid boards and out-of-range IDs return `Error` values.
Encoding checks native board height or row-mask width before graph traversal.
If the graph rejects a board, further checks select a more specific error when possible.

## Tests and benchmarks

Run these commands from the workspace root:

```sh
cargo test --locked -p tetris-codec
cargo clippy --locked -p tetris-codec --all-targets -- -D warnings
cargo run --release -p tetris-codec --example board_roundtrip
cargo bench -p tetris-benches --bench benches -- board_codec/
cargo bench -p tetris-benches --bench benches -- board_codec_six_columns/
```

Tests check round trips, counts, invalid inputs, packed records, Boolean operations, and small exhaustive board sets.
Ignored audits also check legal histories and false exclusions.
Passing these checks does not prove that every represented board is reachable.
Run the repository's full workspace checks before merging.

The fixed benchmark set measures native-board and row-mask encoding and decoding.
Each configuration uses 256 board samples from fixed-seed legal play. Fixture setup occurs outside the timed work.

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

Keep datasets tied to their codec rules and ID ordering.
Changes to source fingerprints can prevent dataset resume, even when behavior stays the same.
Use the sampler's verification command to replay saved evidence.
