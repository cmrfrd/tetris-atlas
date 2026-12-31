#![feature(generic_const_exprs)]
//! # State Trajectory Recorder
//!
//! Plays Tetris using single beam search and records the trajectory of
//! `(board, piece, placement)` states to a compact binary file for visualization.
//!
//! ## Binary format
//!
//! The output is a flat binary file of fixed-size records (no header).
//! Each record is 218 bytes:
//!
//! | Field               | Type        | Bytes |
//! |---------------------|-------------|-------|
//! | board               | [u8; 200]   | 200   |
//! | piece               | u8          | 1     |
//! | placement           | u8          | 1     |
//! | height              | u32 LE      | 4     |
//! | lines_cleared       | u32 LE      | 4     |
//! | cumulative_lines    | u32 LE      | 4     |
//! | cell_count          | u32 LE      | 4     |
//!
//! The board is serialized as a flat 200-element array (10 cols x 20 rows,
//! column-major order) of 0/1 values, bottom row first. Board and cell count
//! describe the state before the move. Height and both line counts describe the
//! result. The piece is its one-hot mask and the placement is its orientation index.
//! Keep the layout in sync with the companion Python reader in trajectory.py.
//!
//! ## Usage
//!
//! ```sh
//! cargo run --release -p tetris-playground --bin tetris_state_trajectory
//! ```
//!
//! Then run the companion Python script:
//!
//! ```sh
//! uv run crates/tetris-playground/src/bin/visualizations/state_trajectory/plot_trajectory.py
//! ```

use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;
use tetris_game::{StandardTetris, TetrisBoard, TetrisGame, TetrisGameConfig};
use tetris_search::{BeamTetrisState, ScoredState, TetrisBeamSearch, height_mse_beam_tetris_score};

const BEAM_WIDTH: usize = 1024;
const MAX_DEPTH: usize = 8;
const MAX_MOVES: usize = <tetris_game::TetrisPieceOrientation<10>>::TOTAL_NUM_ORIENTATIONS;
const NUM_STEPS: usize = 500_000;
const LOG_EVERY: usize = 10_000;
const FLUSH_EVERY: usize = 1_000;
const OUTPUT_FILE: &str = "artifacts/data/state_trajectory.bin";

const BOARD_CELLS: usize = StandardTetris::COLS * StandardTetris::ROWS;
const RECORD_SIZE: usize = BOARD_CELLS + 2 + 4 * size_of::<u32>();

fn board_to_flat_array(board: TetrisBoard<10, 20>) -> [u8; BOARD_CELLS] {
    let mut flat = [0; BOARD_CELLS];
    for (dest, &column) in flat
        .chunks_exact_mut(StandardTetris::ROWS)
        .zip(board.as_limbs())
    {
        for (row, cell) in dest.iter_mut().enumerate() {
            *cell = ((column >> row) & 1) as u8;
        }
    }
    flat
}

/// Write one record as raw bytes into the buffer.
fn write_record(
    writer: &mut impl Write,
    board: &[u8; BOARD_CELLS],
    piece: u8,
    placement: u8,
    height: u32,
    lines_cleared: u32,
    cumulative_lines: u32,
    cell_count: u32,
) -> std::io::Result<()> {
    writer.write_all(board)?;
    writer.write_all(&[piece, placement])?;
    writer.write_all(&height.to_le_bytes())?;
    writer.write_all(&lines_cleared.to_le_bytes())?;
    writer.write_all(&cumulative_lines.to_le_bytes())?;
    writer.write_all(&cell_count.to_le_bytes())?;
    Ok(())
}

#[allow(
    clippy::cast_precision_loss,
    reason = "Floating-point values here are approximate scores, tensor math, or reporting statistics; exact state identifiers remain integers."
)]
fn main() {
    tetris_search::set_global_threadpool();

    let mut game = <TetrisGame>::new();
    let mut search =
        TetrisBeamSearch::<BEAM_WIDTH, MAX_DEPTH, MAX_MOVES>::new(height_mse_beam_tetris_score);

    // Ensure output directory exists
    if let Some(parent) = std::path::Path::new(OUTPUT_FILE).parent() {
        std::fs::create_dir_all(parent).expect("Failed to create output directory");
    }

    let file = File::create(OUTPUT_FILE).expect("Failed to create output file");
    let mut writer = BufWriter::with_capacity(RECORD_SIZE * FLUSH_EVERY, file);

    let start = Instant::now();
    let mut total_steps = 0u64;

    println!("Recording {NUM_STEPS} steps with BEAM_WIDTH={BEAM_WIDTH}, MAX_DEPTH={MAX_DEPTH}");
    println!("Record size: {RECORD_SIZE} bytes, flush every {FLUSH_EVERY} steps");

    for step in 0..NUM_STEPS {
        if game.board.is_lost() {
            println!("Game over at step {step}");
            break;
        }

        let state = BeamTetrisState::new(game);
        let Some(ScoredState {
            root_action: Some(placement),
            ..
        }) = search.search_top_with_state_best_effort(state, MAX_DEPTH)
        else {
            println!("No plan found at step {step}");
            break;
        };

        let board_flat = board_to_flat_array(game.board);
        let cell_count = game.board.count();

        let result = game.apply_placement(placement);
        if result.is_lost {
            println!("Lost at step {step}");
            break;
        }

        write_record(
            &mut writer,
            &board_flat,
            placement.piece.mask(),
            placement.orientation.index(),
            game.board.height(),
            result.lines_cleared,
            game.lines_cleared,
            cell_count,
        )
        .expect("Failed to write record");

        total_steps += 1;

        // Flush periodically so data is persisted incrementally
        if (step + 1) % FLUSH_EVERY == 0 {
            writer.flush().expect("Failed to flush");
        }

        if (step + 1) % LOG_EVERY == 0 {
            let secs = start.elapsed().as_secs_f64();
            let rate = (step + 1) as f64 / secs;
            println!(
                "step={} lines={} height={} rate={:.0}/s",
                step + 1,
                game.lines_cleared,
                game.board.height(),
                rate
            );
        }
    }

    writer.flush().expect("Failed to flush");
    let elapsed = start.elapsed().as_secs_f64();
    let file_size_mb = (total_steps as f64 * RECORD_SIZE as f64) / (1024.0 * 1024.0);
    println!("Recorded {total_steps} steps in {elapsed:.1}s ({file_size_mb:.1} MB)");
    println!("Wrote trajectory to {OUTPUT_FILE}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trajectory_offsets_match_the_python_reader() -> std::io::Result<()> {
        let mut board = TetrisBoard::new();
        board.set_bit(0, 0);
        board.set_bit(3, 9);
        board.set_bit(9, 19);
        let mut bytes = vec![];
        write_record(
            &mut bytes,
            &board_to_flat_array(board),
            64,
            37,
            19,
            2,
            0x1234_5678,
            3,
        )?;
        assert_eq!(bytes.len(), RECORD_SIZE);
        assert_eq!(bytes.len(), 218);
        for (index, &cell) in bytes[..200].iter().enumerate() {
            assert_eq!(cell, u8::from(matches!(index, 0 | 69 | 199)));
        }
        assert_eq!(
            &bytes[200..],
            &[
                64, 37, 19, 0, 0, 0, 2, 0, 0, 0, 0x78, 0x56, 0x34, 0x12, 3, 0, 0, 0
            ]
        );
        Ok(())
    }
}
