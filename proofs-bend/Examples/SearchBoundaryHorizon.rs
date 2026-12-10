use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

use tetris_game::{TetrisBoard, TetrisPiece, TetrisPieceBagState, TetrisPiecePlacement};

const COLS: usize = 10;
const ROWS: usize = 20;
const MAX_HOLES: u32 = 2;
const MAX_HORIZON: u16 = 256;
const DRAW_ORDER: [TetrisPiece; 7] = [
    TetrisPiece::S,
    TetrisPiece::Z,
    TetrisPiece::J,
    TetrisPiece::L,
    TetrisPiece::T,
    TetrisPiece::O,
    TetrisPiece::I,
];

type Board = TetrisBoard<COLS, ROWS>;
type Placement = TetrisPiecePlacement<COLS>;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct State {
    columns: [u32; COLS],
    remaining: u8,
}

#[derive(Clone, Copy, Debug)]
struct Refutation {
    rank: u16,
    draw: TetrisPiece,
}

#[derive(Clone, Copy, Default)]
struct Bounds {
    survives: u16,
    loses: Option<Refutation>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Survives,
    Defeated,
    Unknown,
}

struct Search {
    height: u32,
    budget: usize,
    expanded: usize,
    memo: HashMap<State, Bounds>,
}

impl State {
    const EMPTY: Self = Self {
        columns: [0; COLS],
        remaining: TetrisPieceBagState::FULL_MASK,
    };

    fn bag(self) -> TetrisPieceBagState {
        TetrisPieceBagState::try_from(self.remaining).expect("normalized valid bag")
    }

    fn replies(self, piece: TetrisPiece, height: u32) -> impl Iterator<Item = Self> {
        let mut bag = self.bag();
        bag.remove(piece);
        if bag.empty() {
            bag.fill();
        }
        let remaining = u8::from(bag);
        let board = Board::from_limbs(self.columns);

        Placement::ALL_PLACEMENTS
            .iter()
            .filter(move |placement| placement.piece == piece)
            .filter_map(move |placement| {
                let mut next = board;
                let result = next.apply_piece_placement(*placement);
                (!result.is_lost && next.height() <= height && next.total_holes() <= MAX_HOLES)
                    .then(|| Self {
                        columns: *next.as_limbs(),
                        remaining,
                    })
            })
    }
}

impl Search {
    fn solve(&mut self, state: State, depth: u16) -> Verdict {
        let bounds = self.memo.get(&state).copied().unwrap_or_default();
        if depth <= bounds.survives {
            return Verdict::Survives;
        }
        if bounds.loses.is_some_and(|loss| depth >= loss.rank) {
            return Verdict::Defeated;
        }
        if self.expanded >= self.budget {
            return Verdict::Unknown;
        }
        self.expanded += 1;

        let mut unknown = false;
        let bag = state.bag();
        for piece in DRAW_ORDER.into_iter().filter(|&piece| bag.contains(piece)) {
            let mut replies: Vec<_> = state.replies(piece, self.height).collect();
            replies.sort_unstable_by_key(|next| {
                let board = Board::from_limbs(next.columns);
                (board.total_holes(), board.height())
            });

            let mut escaped = false;
            let mut undecided = false;
            let mut child_rank = 0;
            for next in replies {
                match self.solve(next, depth - 1) {
                    Verdict::Survives => {
                        escaped = true;
                        break;
                    }
                    Verdict::Defeated => {
                        let loss = self.memo[&next]
                            .loses
                            .expect("defeated child has a witness");
                        child_rank = child_rank.max(loss.rank);
                    }
                    Verdict::Unknown => undecided = true,
                }
            }

            if !escaped && !undecided {
                let loss = &mut self.memo.entry(state).or_default().loses;
                let rank = child_rank + 1;
                if loss.is_none_or(|known| rank < known.rank) {
                    *loss = Some(Refutation { rank, draw: piece });
                }
                return Verdict::Defeated;
            }

            unknown |= !escaped;
        }

        if unknown {
            return Verdict::Unknown;
        }

        let bounds = self.memo.entry(state).or_default();
        bounds.survives = bounds.survives.max(depth);
        Verdict::Survives
    }

    fn write_certificate(&self, output: &str, depth: u16) -> Result<()> {
        let mut file = BufWriter::new(File::create(output)?);
        writeln!(file, "BAG-LOSS {} {depth}", self.height)?;
        let mut pending = vec![State::EMPTY];
        let mut rows = Vec::new();
        let mut seen = HashSet::new();
        while let Some(state) = pending.pop() {
            if !seen.insert(state) {
                continue;
            }
            let loss = self.memo[&state].loses.ok_or("missing cached refutation")?;
            rows.push((loss.rank, state.remaining, state.columns, loss.draw.index()));
            pending.extend(state.replies(loss.draw, self.height));
        }

        rows.sort_unstable();
        for (rank, remaining, columns, draw) in rows {
            write!(file, "{remaining} {rank} {draw}")?;
            for column in columns {
                write!(file, " {column}")?;
            }
            writeln!(file)?;
        }
        file.flush()?;
        println!("certificate_states={}", seen.len());
        Ok(())
    }
}

fn verify(input: &str) -> Result<()> {
    let mut lines = BufReader::new(File::open(input)?).lines();
    let header = lines.next().ok_or("missing certificate header")??;
    let mut fields = header.split_whitespace();
    if fields.next() != Some("BAG-LOSS") {
        return Err("wrong certificate type".into());
    }
    let height = parse(&mut fields)?;
    let depth = parse::<u16>(&mut fields)?;
    if height > ROWS as u32 || fields.next().is_some() {
        return Err("invalid certificate header".into());
    }

    let mut table = HashMap::new();
    for line in lines {
        let line = line?;
        let mut fields = line.split_whitespace();
        let remaining = parse(&mut fields)?;
        let rank = parse(&mut fields)?;
        let id = parse::<usize>(&mut fields)?;
        let draw = *TetrisPiece::all().get(id).ok_or("invalid piece index")?;
        let mut columns = [0; COLS];
        for value in &mut columns {
            *value = parse(&mut fields)?;
        }
        let board = Board::from_limbs(columns);
        if remaining == 0
            || TetrisPieceBagState::try_from(remaining).is_err()
            || rank == 0
            || fields.next().is_some()
            || board.is_lost()
            || board.height() > height
            || board.total_holes() > MAX_HOLES
            || columns.iter().fold(u32::MAX, |a, b| a & b) != 0
        {
            return Err("invalid certificate state".into());
        }
        let state = State { columns, remaining };
        if table.insert(state, Refutation { rank, draw }).is_some() {
            return Err("duplicate state".into());
        }
    }

    let root = table
        .get(&State::EMPTY)
        .ok_or("missing empty-board witness")?;
    if root.rank > depth {
        return Err("root exceeds claimed horizon".into());
    }

    let mut edges = 0;
    for (&state, &loss) in &table {
        if !state.bag().contains(loss.draw) {
            return Err("certificate used an unavailable draw".into());
        }
        for next in state.replies(loss.draw, height) {
            let child = table.get(&next).ok_or("legal reply has no witness")?;
            if child.rank >= loss.rank {
                return Err("rank failed to descend".into());
            }
            edges += 1;
        }
    }
    println!(
        "verified height={height} holes={MAX_HOLES} rank={} states={} admitted_replies={edges}",
        root.rank,
        table.len()
    );
    Ok(())
}

fn parse<T: std::str::FromStr>(fields: &mut std::str::SplitWhitespace<'_>) -> Result<T>
where
    T::Err: Error + 'static,
{
    Ok(fields.next().ok_or("missing certificate field")?.parse()?)
}

fn main() -> Result<()> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    match arguments.as_slice() {
        [command, input] if command == "verify" => verify(input),
        [command, height, horizon, budget, output] if command == "search" => {
            let mut search = Search {
                height: height.parse()?,
                budget: budget.parse()?,
                expanded: 0,
                memo: HashMap::new(),
            };
            let depth = horizon.parse()?;
            if search.height > ROWS as u32 || depth > MAX_HORIZON {
                return Err(format!("experiment supports at most {ROWS} rows and {MAX_HORIZON} placements").into());
            }
            let verdict = match search.solve(State::EMPTY, depth) {
                Verdict::Survives => "survives",
                Verdict::Defeated => {
                    search.write_certificate(output, depth)?;
                    "defeated"
                }
                Verdict::Unknown => "unknown",
            };
            println!(
                "{verdict} height={} holes={MAX_HOLES} horizon={depth} expanded={} cached={}",
                search.height,
                search.expanded,
                search.memo.len()
            );
            Ok(())
        }
        _ => Err("usage: horizon search HEIGHT HORIZON NODE_BUDGET CERTIFICATE | horizon verify CERTIFICATE".into()),
    }
}
