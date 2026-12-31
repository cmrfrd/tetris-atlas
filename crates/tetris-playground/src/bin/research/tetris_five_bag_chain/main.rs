#![feature(generic_const_exprs)]
//! Search for empty-to-empty returns on a reproducible stream of known five-bag sequences.
//! Each new sequence clears the tree and reuses its allocations. The filter and the
//! search budget are heuristics. Independent replay checks each reported return.

use std::time::Instant;

use clap::{Parser, Subcommand};
use crossterm::{
    event::{self, Event, KeyCode, KeyEvent, KeyModifiers},
    terminal,
};
use tetris_game::{
    StandardTetris, TetrisBoard, TetrisGameConfig, TetrisPiece, TetrisPiecePlacement,
};
use tetris_playground::bags::BAG_PERMUTATION_COUNT;
use tetris_playground::five_bag::search::{nonterminal_value, rank_priors};
use tetris_playground::five_bag::tree::{DEADLINE_CHECK_MASK, Placements, PuctTree, TreeOptions};
use tetris_playground::five_bag::{
    BAG_COUNT, TOTAL_PIECES, build_sequence, next_random_word, parse_bag_tuple, replay_witness,
};

#[allow(
    clippy::cast_possible_truncation,
    reason = "Keep the existing machine-width stream before reducing to a bag index."
)]
fn random_bags(rng: &mut u64) -> [usize; BAG_COUNT] {
    std::array::from_fn(|_| next_random_word(rng) as usize % BAG_PERMUTATION_COUNT)
}

const MCTS_EXPLORATION: f32 = 0.8;
#[allow(
    clippy::cast_possible_truncation,
    reason = "StandardTetris has twenty playable rows."
)]
const MAX_HEIGHT: u32 = StandardTetris::ROWS as u32;
const MAX_CHILDREN: usize = 64;
const PRIOR_NOISE_AMPLITUDE: f32 = 0.2;

/// Restart at this limit. Every non-root node needs exactly one incoming edge.
const NODE_BUDGET: usize = 2_000_000;

const OPTIONS: TreeOptions = TreeOptions {
    exploration: MCTS_EXPLORATION,
    rank_priors: &rank_priors::<MAX_CHILDREN>(),
    noise_amplitude: PRIOR_NOISE_AMPLITUDE,
    max_nodes: NODE_BUDGET,
};

/// Restart with the next noise seed whenever the arena is full.
fn run_until_deadline(
    tree: &mut PuctTree,
    pieces: &[TetrisPiece; TOTAL_PIECES],
    deadline: Instant,
    progress_every: u64,
    mut on_progress: impl FnMut(u64, &PuctTree),
) -> (Option<Placements>, u64) {
    let mut iterations = 0u64;
    let mut restart = 0;
    tree.reset(*pieces, restart);
    loop {
        if tree.node_count() >= NODE_BUDGET {
            restart += 1;
            tree.reset(*pieces, restart);
        }
        let witness = tree.iterate(empty_cycle_filter, |board, path| {
            (nonterminal_value(board, path.len(), TOTAL_PIECES), None)
        });
        iterations += 1;
        if witness.is_some() {
            return (witness, iterations);
        }
        if progress_every > 0 && iterations.is_multiple_of(progress_every) {
            on_progress(iterations, tree);
        }
        if iterations & DEADLINE_CHECK_MASK == DEADLINE_CHECK_MASK && Instant::now() >= deadline {
            return (None, iterations);
        }
    }
}

/// Default filter for empty-to-empty 5-bag search.
/// Applies a necessary line bound followed by a heuristic hole threshold.
#[allow(
    clippy::cast_possible_truncation,
    reason = "The fixed five-bag sequence contains exactly 35 pieces."
)]
fn empty_cycle_filter(board: TetrisBoard<10, 20>, step: usize) -> bool {
    if board.height() > MAX_HEIGHT {
        return false;
    }
    let cells = board.count();
    let remaining = TOTAL_PIECES as u32 - step as u32;
    let cells_to_add = remaining * 4;

    // Total cells that need to be cleared via line clears.
    // Each line clear removes 10 cells. Need total / 10 lines.
    // Each piece can clear at most 4 lines.
    let total_cells_to_clear = cells + cells_to_add;
    let lines_needed = total_cells_to_clear.div_ceil(10);
    let max_lines_possible = remaining * 4;
    if lines_needed > max_lines_possible {
        return false;
    }

    // Too many holes makes clearing very unlikely.
    // Each hole typically needs at least 1 piece to uncover.
    let holes = board.total_holes();
    holes <= remaining / 2
}

// --- CLI ---

#[derive(Parser)]
#[command(name = "tetris_five_bag_chain")]
#[command(about = "5-bag chain solver with PUCT/MCTS")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Run the chain solver (default). Solve random 5-bags until global timeout.
    Run {
        /// Per-sequence timeout in seconds.
        #[arg(long, default_value_t = 60)]
        timeout: u64,
        /// Global timeout in seconds.
        #[arg(long, default_value_t = 360)]
        global_timeout: u64,
        /// RNG seed for bag generation.
        #[arg(long, default_value_t = 0xCAFE_BABE)]
        seed: u64,
    },
    /// Spot-check a single 5-bag sequence. Runs until solved (no time limit).
    Spotcheck {
        /// Five comma-separated bag permutation indices (0-5039).
        #[arg(value_name = "BAGS")]
        bags: String,
        /// Log progress every N iterations (0 to disable).
        #[arg(long, default_value_t = 500_000)]
        log_every: u64,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        None | Some(Command::Run { .. }) => {
            let (timeout, global_timeout, seed) = match cli.command {
                Some(Command::Run {
                    timeout,
                    global_timeout,
                    seed,
                }) => (timeout, global_timeout, seed),
                _ => (60, 360, 0xCAFE_BABE),
            };
            cmd_run(timeout, global_timeout, seed);
        }
        Some(Command::Spotcheck { bags, log_every }) => {
            let bag_indices = match parse_bag_tuple(&bags) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            };
            cmd_spotcheck(bag_indices, log_every);
        }
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "These casts produce approximate heuristic scores or reporting statistics; state identities and counters stay integer-valued."
)]
fn cmd_run(per_seq_timeout: u64, global_timeout: u64, seed: u64) {
    let overall_start = Instant::now();
    let global_deadline = overall_start + std::time::Duration::from_secs(global_timeout);
    let mut rng = seed;
    let mut solved = 0usize;
    let mut attempted = 0usize;

    // Preserve the initial allocation draw so existing seeds produce the same workloads.
    let mut search = PuctTree::new(build_sequence(random_bags(&mut rng)), OPTIONS);

    loop {
        if Instant::now() >= global_deadline {
            break;
        }
        attempted += 1;

        let bag_indices = random_bags(&mut rng);
        let pieces = build_sequence(bag_indices);

        let seq_start = Instant::now();
        let seq_deadline =
            (seq_start + std::time::Duration::from_secs(per_seq_timeout)).min(global_deadline);

        let (witness, iterations) =
            run_until_deadline(&mut search, &pieces, seq_deadline, 0, |_, _| {});
        let seq_elapsed = seq_start.elapsed().as_secs_f64();

        let status = match witness {
            Some(ref path) if replay_witness(&pieces, path, MAX_HEIGHT).is_some() => {
                solved += 1;
                " true"
            }
            Some(_) => "INVAL",
            None => "false",
        };

        eprintln!(
            "chain={:<4} solved={:<5} time={:>7.3}s iters={:>12} bags=[{:>4},{:>4},{:>4},{:>4},{:>4}] nodes={:>12} edges={:>12}",
            attempted,
            status,
            seq_elapsed,
            iterations,
            bag_indices[0],
            bag_indices[1],
            bag_indices[2],
            bag_indices[3],
            bag_indices[4],
            search.node_count(),
            search.edge_count(),
        );
    }

    let total_elapsed = overall_start.elapsed().as_secs_f64();
    eprintln!("=== chain complete ===");
    eprintln!("solved={solved}/{attempted} wall={total_elapsed:.1}s");
    eprintln!(
        "solve_rate={:.1}%",
        100.0 * solved as f64 / attempted.max(1) as f64
    );
    println!("{solved}");
}

#[allow(
    clippy::let_underscore_must_use,
    reason = "Interactive status output is best effort; losing the terminal does not change search state."
)]
fn print_raw(s: &str) {
    use std::io::Write;
    let mut stderr = std::io::stderr().lock();
    let _ = stderr.write_all(s.as_bytes());
    let _ = stderr.flush();
}

fn interactive_viewer(
    pieces: &[TetrisPiece; TOTAL_PIECES],
    placements: &[TetrisPiecePlacement<10>; TOTAL_PIECES],
) {
    // Pre-compute all board states
    let mut boards: [TetrisBoard<10, 20>; TOTAL_PIECES + 1] =
        [TetrisBoard::<10, 20>::new(); TOTAL_PIECES + 1];
    let mut lines_at_step = [0u32; TOTAL_PIECES];
    for (step, placement) in placements.iter().copied().enumerate() {
        let mut board = boards[step];
        let result = board.apply_piece_placement(placement);
        boards[step + 1] = board;
        lines_at_step[step] = result.lines_cleared;
    }

    let mut cursor: usize = 0; // 0 = empty board, 1..=35 = after step 0..34

    terminal::enable_raw_mode().ok();
    eprintln!("\x1b[2J\x1b[H"); // clear screen

    loop {
        // Clear and redraw
        eprint!("\x1b[H\x1b[2J");

        let board = boards[cursor];

        if cursor == 0 {
            print_raw("=== Step: START (empty board) ===\r\n");
        } else {
            let step = cursor - 1;
            print_raw(&format!(
                "=== Step {step:>2}/{TOTAL_PIECES}: piece={} placement={:>3} lines={} ===\r\n",
                pieces[step],
                placements[step].index(),
                lines_at_step[step],
            ));
        }

        print_raw(&format!(
            "cells={:>2} height={:>2}\r\n",
            board.count(),
            board.height()
        ));

        // Render board with \r\n line endings for raw mode
        let board_str = format!("{board}");
        for line in board_str.lines() {
            print_raw(line);
            print_raw("\r\n");
        }

        if cursor == TOTAL_PIECES {
            print_raw("\r\n  ** EMPTY BOARD — witness complete! **\r\n");
        }

        print_raw(&format!(
            "\r\n[→/Enter] next  [←/Backspace] prev  [q/Ctrl-C] quit  [{cursor}/{}]\r\n",
            TOTAL_PIECES
        ));

        // Wait for key
        match event::read() {
            Ok(Event::Key(KeyEvent {
                code, modifiers, ..
            })) => match code {
                KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
                    if cursor < TOTAL_PIECES {
                        cursor += 1;
                    }
                }
                KeyCode::Left | KeyCode::Backspace => {
                    cursor = cursor.saturating_sub(1);
                }
                KeyCode::Home => cursor = 0,
                KeyCode::End => cursor = TOTAL_PIECES,
                KeyCode::Char('q') => break,
                KeyCode::Char('c') if modifiers.contains(KeyModifiers::CONTROL) => break,
                _ => {}
            },
            Ok(_) => {}
            Err(_) => break,
        }
    }

    terminal::disable_raw_mode().ok();
    eprintln!();
}

#[allow(
    clippy::cast_precision_loss,
    reason = "These casts produce approximate heuristic scores or reporting statistics; state identities and counters stay integer-valued."
)]
fn cmd_spotcheck(bag_indices: [usize; BAG_COUNT], log_every: u64) {
    let pieces = build_sequence(bag_indices);
    let mut search = PuctTree::new(pieces, OPTIONS);

    eprintln!(
        "spotcheck bags=[{},{},{},{},{}] — running until solved (no time limit)...",
        bag_indices[0], bag_indices[1], bag_indices[2], bag_indices[3], bag_indices[4],
    );

    let start = Instant::now();
    // Effectively no deadline — 1 year
    let deadline = Instant::now() + std::time::Duration::from_secs(365 * 24 * 3600);
    let (witness, iterations) =
        run_until_deadline(&mut search, &pieces, deadline, log_every, |iters, s| {
            let elapsed = start.elapsed().as_secs_f64();
            eprintln!(
                "  progress iters={:>12} time={:>7.1}s nodes={:>12} edges={:>12} iters/s={:.0}",
                iters,
                elapsed,
                s.node_count(),
                s.edge_count(),
                iters as f64 / elapsed.max(1e-9),
            );
        });
    let elapsed = start.elapsed().as_secs_f64();

    if let Some(ref p) = witness {
        if replay_witness(&pieces, p, MAX_HEIGHT).is_some() {
            eprintln!(
                "SOLVED time={elapsed:.3}s iters={iterations} nodes={} edges={}",
                search.node_count(),
                search.edge_count()
            );
            eprintln!();
            // Print summary, then launch interactive viewer
            let mut board: TetrisBoard<10, 20> = TetrisBoard::<10, 20>::new();
            for (step, placement) in p.iter().copied().enumerate() {
                let result = board.apply_piece_placement(placement);
                eprintln!(
                    "  step={step:>2} piece={} placement={:>3} lines={} cells={:>2} height={:>2}",
                    pieces[step],
                    placement.index(),
                    result.lines_cleared,
                    board.count(),
                    board.height(),
                );
            }
            eprintln!();
            interactive_viewer(&pieces, p);
            return;
        }
        eprintln!("INVALID WITNESS");
    } else {
        eprintln!("NOT SOLVED (should not happen with no deadline) iters={iterations}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_drop_filter_requires_empty_and_earlier_steps_limit_holes() {
        assert!(empty_cycle_filter(TetrisBoard::new(), TOTAL_PIECES));
        assert!(!empty_cycle_filter(
            TetrisBoard::from_limbs([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
            TOTAL_PIECES
        ));
        let cavity = TetrisBoard::from_limbs([2, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(!empty_cycle_filter(cavity, TOTAL_PIECES - 1));
        assert!(empty_cycle_filter(cavity, TOTAL_PIECES - 2));
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn default_chain_stream_keeps_the_original_first_two_sequences() {
        let mut rng = 0xCAFE_BABE;
        let _initial = random_bags(&mut rng);
        assert_eq!(random_bags(&mut rng), [2358, 4587, 2603, 1095, 1332]);
        assert_eq!(random_bags(&mut rng), [60, 3309, 4482, 3005, 3258]);
    }
}
