//! Prints, for each query board and piece, every result of the canonical engine's legal hard drops.
//!
//! Used by the Bend2 family verifier (`proofs-bend/search-c/verify_family.c xcmp`) to compare its
//! own drop, clear and loss code with this crate. It only reads the public API.
//!
//! Input (stdin): one query per line, `K c0 c1 ... c9`, with `K` one of `OISZTLJ` and `cN` the
//! column words of a 20-row board (bit r of word c is row r of column c).
//!
//! Output (stdout): one line per query, the sorted distinct tokens of every placement returned by
//! `TetrisPiecePlacement::all_from_piece`. A token is `P` (kept) or `L` (lost on the 20-row board)
//! followed by the ten column words of the board after the drop and the row clear, in hex and
//! separated by commas. The post-clear board of a losing drop is read from the same drop on a
//! 28-row board, which keeps it instead of replacing it by the terminal marker.

use std::io::{self, BufRead, BufWriter, Write};

use tetris_game::{TetrisBoard, TetrisPiece, TetrisPiecePlacement};

type Board20 = TetrisBoard<10, 20>;
type Board28 = TetrisBoard<10, 28>;

fn piece_of(letter: &str) -> Option<TetrisPiece> {
    Some(match letter {
        "O" => TetrisPiece::O,
        "I" => TetrisPiece::I,
        "S" => TetrisPiece::S,
        "Z" => TetrisPiece::Z,
        "T" => TetrisPiece::T,
        "L" => TetrisPiece::L,
        "J" => TetrisPiece::J,
        _ => return None,
    })
}

fn token(lost: bool, limbs: &[u32; 10]) -> String {
    let words: Vec<String> = limbs.iter().map(|w| format!("{w:x}")).collect();
    format!("{}{}", if lost { 'L' } else { 'P' }, words.join(","))
}

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let mut out = BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let Some(piece) = fields.next().and_then(piece_of) else {
            return Err(io::Error::other(format!("bad query: {line}")));
        };
        let mut limbs = [0u32; 10];
        for limb in &mut limbs {
            *limb = fields
                .next()
                .and_then(|f| f.parse().ok())
                .ok_or_else(|| io::Error::other(format!("bad query: {line}")))?;
        }
        let mut tokens: Vec<String> = Vec::new();
        for &placement in TetrisPiecePlacement::<10>::all_from_piece(piece) {
            let mut b20 = Board20::from_limbs(limbs);
            let mut b28 = Board28::from_limbs(limbs);
            let r20 = b20.apply_piece_placement(placement);
            let r28 = b28.apply_piece_placement(placement);
            if r28.is_lost || r20.lines_cleared != r28.lines_cleared {
                return Err(io::Error::other(format!("28-row board disagrees: {line}")));
            }
            if !r20.is_lost && b20.as_limbs() != b28.as_limbs() {
                return Err(io::Error::other(format!("kept boards differ: {line}")));
            }
            tokens.push(token(r20.is_lost, b28.as_limbs()));
        }
        tokens.sort();
        tokens.dedup();
        writeln!(out, "{}", tokens.join(" "))?;
    }
    out.flush()
}
