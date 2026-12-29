//! Breadth-first traversal from empty. Positions with the same available
//! pieces and occupied cell count modulo ten fall in one of 35 phases.
//! Revisits can only occur a multiple of 35 steps later.
use crate::layer::{CELL_CLASSES, KEY_BYTES, RowLayout};
use crate::policy::{BAG_SIZE, Board, COLUMNS, FULL, Piece, Policy};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

// The two periods (seven draws and five cell classes) are coprime.
const PHASES: usize = BAG_SIZE * CELL_CLASSES;
const COLUMN_BITS: u32 = 12;
const BAG_SHIFT: u32 = COLUMNS as u32 * COLUMN_BITS;
const COLUMN_MASK: u32 = (1 << COLUMN_BITS) - 1;
// The index reads the final byte of each key as the entire bag.
const _: () = assert!(BAG_SHIFT + u8::BITS == u128::BITS);

const BATCH: usize = 16_384;
const MAX_CANDIDATES: usize = 175_000_000;
const MAX_NODES: usize = 950_000_000;
const MAX_BYTES: usize = 18_000_000_000;

#[derive(Copy, Clone, Eq, Ord, PartialEq, PartialOrd, Debug)]
struct Key(u128);

impl Key {
    fn new(board: Board, mask: u8) -> Result<Self> {
        let columns = board.as_limbs();
        ensure!(
            columns.iter().all(|&c| c <= COLUMN_MASK),
            "column exceeds graph storage: {columns:?}"
        );
        let mut packed = u128::from(mask);
        for &column in columns.iter().rev() {
            packed = packed << COLUMN_BITS | u128::from(column);
        }
        Ok(Self(packed))
    }

    fn mask(self) -> u8 {
        (self.0 >> BAG_SHIFT) as u8
    }

    fn board(self) -> Board {
        Board::from_limbs(std::array::from_fn(|i| {
            (self.0 >> (i as u32 * COLUMN_BITS)) as u32 & COLUMN_MASK
        }))
    }
}

#[derive(Default, Debug, PartialEq)]
pub struct Counts {
    pub nodes: usize,
    pub edges: usize,
    pub layers: usize,
}

impl Counts {
    fn read(root: &Path) -> Result<Self> {
        let text =
            fs::read_to_string(root.join("complete")).context("missing completion record")?;
        let numbers = text
            .split_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let [nodes, edges, layers] = numbers[..] else {
            bail!("malformed completion record");
        };
        Ok(Self {
            nodes,
            edges,
            layers,
        })
    }

    fn save(&self, root: &Path) -> Result<()> {
        let summary = format!("{} {} {}\n", self.nodes, self.edges, self.layers);
        let tmp = root.join("complete.partial");
        fs::write(&tmp, summary)?;
        fs::rename(tmp, root.join("complete"))?;
        Ok(())
    }
}

fn expand(policy: &Policy, batch: &[Key]) -> Result<(Vec<Key>, Vec<u8>)> {
    let mut successors = Vec::new();
    let mut records = Vec::new();
    for &key in batch {
        let mask = key.mask();
        let board = key.board();
        records.extend(key.0.to_le_bytes());
        for piece in Piece::all() {
            if mask & piece.mask() == 0 {
                continue;
            }
            let (m, next) = policy
                .choose(board, mask, piece)
                .with_context(|| format!("no reply at {key:?} for {piece}"))?;
            let left = mask ^ piece.mask();
            successors.push(Key::new(next, if left == 0 { FULL } else { left })?);
            records.push(m.index());
        }
    }
    Ok((successors, records))
}

fn unseen(mut candidates: Vec<Key>, root: &Path, depth: usize) -> Result<Vec<Key>> {
    candidates.par_sort_unstable();
    candidates.dedup();
    // Earlier copies must have the same bag size and cell class.
    let stride = RowLayout::at_depth(depth).stride;
    for i in (depth % PHASES..depth).step_by(PHASES) {
        let previous = fs::read(root.join(format!("layer-{i}")))?;
        ensure!(previous.len().is_multiple_of(stride), "truncated layer {i}");
        let mut past = previous
            .chunks_exact(stride)
            .map(|row| {
                let bytes = row
                    .first_chunk::<KEY_BYTES>()
                    .expect("stride includes a key");
                Key(u128::from_le_bytes(*bytes))
            })
            .peekable();
        candidates.retain(|k| {
            while past.peek().is_some_and(|prior| prior < k) {
                past.next();
            }
            past.peek() != Some(k)
        });
    }
    Ok(candidates)
}

/// Reconstruct every child with the workspace game. The verifier reads
/// placement IDs, independently of the selector and its pruning and cache.
fn replay_layer(
    policy: &Policy,
    source: &[Key],
    layer: &[u8],
    edge_count: usize,
) -> Result<Vec<Key>> {
    ensure!(
        layer.len() == KEY_BYTES * source.len() + edge_count,
        "malformed graph layer"
    );
    let mut next = Vec::with_capacity(edge_count);
    let mut bytes = layer;
    for &key in source {
        ensure!(
            bytes.starts_with(&key.0.to_le_bytes()),
            "layer key mismatch at {key:?}"
        );
        bytes = &bytes[KEY_BYTES..];
        for piece in Piece::all() {
            if key.mask() & piece.mask() == 0 {
                continue;
            }
            let (&id, tail) = bytes.split_first().context("truncated move")?;
            bytes = tail;
            let m = tetris_game::TetrisPiecePlacement::ALL_PLACEMENTS
                .get(id as usize)
                .context("invalid move")?;
            ensure!(piece == m.piece, "wrong piece at {key:?}");
            let mut board = key.board();
            ensure!(
                !board.apply_piece_placement(*m).is_lost,
                "top out at {key:?}"
            );
            let left = key.mask() ^ piece.mask();
            if left == 0 {
                ensure!(policy.listed(board), "unlisted refill from {key:?}");
            }
            next.push(Key::new(board, if left == 0 { FULL } else { left })?);
        }
    }
    ensure!(bytes.is_empty(), "trailing graph data");
    Ok(next)
}

fn generate_layer(
    policy: &Policy,
    frontier: &[Key],
    layer: &Path,
    depth: usize,
    edge_count: usize,
) -> Result<Vec<Key>> {
    let start = Instant::now();
    let temporary = layer.with_extension("partial");
    let mut file = BufWriter::new(File::create(&temporary)?);
    let mut next = Vec::with_capacity(edge_count);
    let mut progress = Instant::now();
    for (b, batch) in frontier.chunks(BATCH).enumerate() {
        let parts = batch
            .par_chunks(8)
            .map(|part| expand(policy, part))
            .collect::<Result<Vec<_>>>()?;
        for (mut children, records) in parts {
            next.append(&mut children);
            file.write_all(&records)?;
        }
        if progress.elapsed().as_secs() >= 30 {
            eprintln!(
                "depth={depth} progress={}/{} so far in {:.1}s",
                ((b + 1) * BATCH).min(frontier.len()),
                frontier.len(),
                start.elapsed().as_secs_f32()
            );
            progress = Instant::now();
        }
    }
    file.flush()?;
    fs::rename(temporary, layer)?;
    Ok(next)
}

enum Task {
    Generate,
    Check,
}

/// In check mode a missing layer always fails, even if the selector could
/// regenerate it. Equality with the frontier checks reachability, uniqueness
/// and coverage. A closure claim additionally requires an empty frontier.
fn traverse(root: &Path, depth_limit: usize, task: Task) -> Result<Counts> {
    let policy = Policy::load()?;
    let start = Instant::now();
    let mut frontier = vec![Key::new(Board::new(), FULL)?];
    let mut counts = Counts::default();
    for depth in 0..depth_limit {
        let t = Instant::now();
        let count = frontier.len();
        let layer = root.join(format!("layer-{depth}"));
        let row = RowLayout::at_depth(depth);
        let edge_count = row.replies * count;
        let layer_bytes = row.stride * count;
        ensure!(
            edge_count <= MAX_CANDIDATES
                && counts.nodes + count <= MAX_NODES
                && counts.nodes * KEY_BYTES + counts.edges + layer_bytes <= MAX_BYTES,
            "graph budget reached at layer {depth}, nodes={count}, arcs={edge_count}"
        );
        let next = if matches!(task, Task::Check) || layer.is_file() {
            ensure!(
                layer
                    .metadata()
                    .with_context(|| format!("missing layer {depth}"))?
                    .len()
                    == layer_bytes as u64,
                "wrong size for layer {depth}"
            );
            replay_layer(&policy, &frontier, &fs::read(&layer)?, edge_count)
                .with_context(|| format!("replaying layer {depth}"))?
        } else {
            generate_layer(&policy, &frontier, &layer, depth, edge_count)?
        };
        ensure!(next.len() == edge_count);
        counts.nodes += count;
        counts.edges += edge_count;
        counts.layers += 1;
        drop(frontier);
        frontier = unseen(next, root, depth + 1)?;
        frontier.shrink_to_fit();
        eprintln!(
            "depth={depth} expanded={count} states={} arcs={} new={} step={:.3}s elapsed={:.3}s",
            counts.nodes,
            counts.edges,
            frontier.len(),
            t.elapsed().as_secs_f32(),
            start.elapsed().as_secs_f32()
        );
        if frontier.is_empty() {
            return Ok(counts);
        }
    }
    bail!(
        "nonempty frontier at depth {depth_limit}, traversal incomplete ({} positions, {} moves)",
        counts.nodes,
        counts.edges
    )
}

pub fn walk(root: &Path, depth_limit: usize) -> Result<()> {
    fs::create_dir_all(root)?;
    ensure!(!root.join("complete").exists(), "graph is already complete");
    traverse(root, depth_limit, Task::Generate)?.save(root)
}

pub fn check(root: &Path) -> Result<Counts> {
    let expected = Counts::read(root)?;
    let actual = traverse(root, expected.layers, Task::Check)?;
    ensure!(actual == expected, "completion record differs from replay");
    ensure!(
        !root.join(format!("layer-{}", actual.layers)).exists(),
        "extra layer after closure"
    );
    Ok(actual)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The empty physical board and all seven placement ordinals in Rust order.
    const FIRST: [u8; 23] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 127, 0, 9, 26, 43, 77, 94, 128,
    ];

    #[test]
    fn physical_key_keeps_all_columns_and_the_bag() -> Result<()> {
        assert_eq!(Key::new(Board::new(), FULL)?.0, 127_u128 << 120);
        let board = Board::from_limbs([1, 0, 9, 36, 17, 7, 11, 256, 15, 4095]);
        for bag in 1..=FULL {
            let key = Key::new(board, bag)?;
            assert_eq!(key.mask(), bag);
            assert_eq!(key.board(), board);
        }
        assert!(Key::new(Board::from_limbs([4096, 0, 0, 0, 0, 0, 0, 0, 0, 0]), FULL).is_err());
        Ok(())
    }

    #[test]
    fn first_bag_has_the_same_rows_on_generation_and_replay() -> Result<()> {
        let root = std::env::temp_dir().join(format!("atlas-first-bag-{}", std::process::id()));
        fs::create_dir(&root)?;
        let result = check_first_bag(&root);
        fs::remove_dir_all(&root)?;
        result
    }

    fn check_first_bag(root: &Path) -> Result<()> {
        // A bounded walk leaves a nonempty frontier, even at a bag boundary.
        let error = walk(root, 7).unwrap_err();
        assert!(error.to_string().contains("4069 positions, 7616 moves"));
        assert!(!root.join("complete").exists());
        assert_eq!(fs::read(root.join("layer-0"))?, FIRST);
        let sizes = [23, 154, 882, 3900, 12426, 26010, 29325];
        for (depth, bytes) in sizes.into_iter().enumerate() {
            assert_eq!(
                fs::metadata(root.join(format!("layer-{depth}")))?.len(),
                bytes
            );
        }
        crate::index::build(root, Some(7))?;
        let preview: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("index.json"))?)?;
        assert_eq!(preview["nodes"], 4069);
        assert_eq!(preview["edges"], 7616);
        assert_eq!(preview["complete"], false);
        // Even a matching summary cannot certify the open frontier.
        fs::write(root.join("complete"), "4069 7616 7\n")?;
        assert_eq!(check(root).unwrap_err().to_string(), error.to_string());
        Ok(())
    }

    #[test]
    fn replay_checks_pieces_and_records_without_the_search() -> Result<()> {
        let policy = Policy::load()?;
        let root = [Key::new(Board::new(), FULL)?];
        let children = replay_layer(&policy, &root, &FIRST, 7)?;
        assert_eq!(children.len(), 7);
        for (piece, child) in Piece::all().into_iter().zip(children) {
            assert_eq!(child.mask(), FULL ^ piece.mask());
            assert_eq!(
                child
                    .board()
                    .as_limbs()
                    .iter()
                    .map(|c| c.count_ones())
                    .sum::<u32>(),
                4
            );
        }
        // The seventh draw of the recorded native game clears a row and
        // consumes the last Z. It exercises the partial mask and refill.
        let z = Piece::Z;
        let parent = Key::new(Board::from_limbs([7, 7, 3, 7, 4, 7, 7, 5, 4, 7]), z.mask())?;
        let mut row = parent.0.to_le_bytes().to_vec();
        let reply = policy
            .choose(parent.board(), z.mask(), z)
            .context("expected Z reply")?;
        row.push(reply.0.index());
        assert_eq!(
            replay_layer(&policy, &[parent], &row, 1)?,
            [Key::new(
                Board::from_limbs([3, 3, 7, 15, 0, 3, 3, 1, 0, 3]),
                FULL
            )?]
        );
        assert_eq!(expand(&policy, &[parent])?.1, row);
        for (index, byte) in [(3, 1), (15, 126), (16, 9), (22, 255)] {
            let mut bad = FIRST;
            bad[index] = byte;
            assert!(replay_layer(&policy, &root, &bad, 7).is_err());
        }
        assert!(replay_layer(&policy, &root, &FIRST[..22], 7).is_err());
        let last = [Key::new(Board::new(), Piece::O.mask())?];
        let mut unlisted = vec![0; KEY_BYTES + 1];
        unlisted[KEY_BYTES - 1] = Piece::O.mask();
        let mut tall = [0; 10];
        tall[0] = 127;
        let tall = Key::new(Board::from_limbs(tall), Piece::O.mask())?;
        unlisted[..KEY_BYTES].copy_from_slice(&tall.0.to_le_bytes());
        assert!(replay_layer(&policy, &[tall], &unlisted, 1).is_err());
        assert!(replay_layer(&policy, &last, &unlisted, 1).is_err());
        Ok(())
    }

    #[test]
    fn replay_refuses_a_false_completion_and_a_truncated_layer() -> Result<()> {
        let root = std::env::temp_dir().join(format!("atlas-check-{}", std::process::id()));
        fs::create_dir(&root)?;
        let result = check_fixture(&root);
        fs::remove_dir_all(&root)?;
        result
    }

    fn check_fixture(root: &Path) -> Result<()> {
        fs::write(root.join("layer-0"), FIRST)?;
        let home = Key::new(Board::new(), FULL)?;
        let other = Key::new(Board::from_limbs([3, 3, 3, 3, 3, 0, 0, 0, 0, 0]), FULL)?;
        assert_eq!(unseen(vec![other, home, other], root, 35)?, [other]);
        assert_eq!(unseen(vec![other, home, other], root, 7)?, [home, other]);
        let first = Key::new(Board::from_limbs([3, 3, 0, 0, 0, 0, 0, 0, 0, 0]), 126)?;
        let second = Key::new(Board::from_limbs([0, 0, 3, 3, 0, 0, 0, 0, 0, 0]), 126)?;
        let third = Key::new(Board::from_limbs([0, 0, 0, 0, 3, 3, 0, 0, 0, 0]), 126)?;
        let layer = [first, second]
            .into_iter()
            .flat_map(|k| k.0.to_le_bytes().into_iter().chain([0; 6]))
            .collect::<Vec<_>>();
        fs::write(root.join("layer-1"), layer)?;
        assert_eq!(unseen(vec![third, second, third], root, 36)?, [third]);
        fs::remove_file(root.join("layer-1"))?;
        assert!(check(root).is_err());
        crate::index::build(root, Some(1))?;
        let preview: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("index.json"))?)?;
        assert_eq!(preview["complete"], false);
        assert_eq!(preview["runs"], serde_json::json!([[126, 0, 0, 1, 0]]));
        assert_eq!(fs::metadata(root.join("pages"))?.len(), 48);
        Counts {
            nodes: 1,
            edges: 7,
            layers: 1,
        }
        .save(root)?;
        assert!(
            check(root)
                .unwrap_err()
                .to_string()
                .contains("nonempty frontier")
        );
        assert!(crate::index::build(root, None).is_err());
        assert!(crate::index::build(root, Some(1)).is_err());
        Counts {
            nodes: 8,
            edges: 49,
            layers: 2,
        }
        .save(root)?;
        assert!(
            check(root)
                .unwrap_err()
                .to_string()
                .contains("missing layer 1")
        );
        assert!(!root.join("layer-1").exists());
        fs::write(root.join("layer-0"), &FIRST[..22])?;
        assert!(check(root).unwrap_err().to_string().contains("wrong size"));
        Ok(())
    }
}
