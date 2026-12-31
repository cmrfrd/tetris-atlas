//! Reusable PUCT tree for a known five-bag sequence.
//!
//! Each non-root node has one incoming edge. Siblings occupy a contiguous
//! range. The indexed empty-return solver can merge paths and therefore
//! keeps its own graph, while sharing move ranking and edge statistics.

use super::TOTAL_PIECES;
use super::search::{
    ActionEdge, Candidates, DEFAULT_PLACEMENT, PriorNoise, ranked_candidates, select_child,
    terminal_failure_value,
};
use tetris_game::{TetrisBoard, TetrisPiece, TetrisPiecePlacement};

const INITIAL_CAPACITY: usize = 64 * 1024;
/// Amortize wall-clock reads while preserving the benchmark’s polling interval.
pub const DEADLINE_CHECK_MASK: u64 = (1 << 13) - 1;

pub type Placements = [TetrisPiecePlacement<10>; TOTAL_PIECES];

#[derive(Clone, Copy, Debug)]
pub struct TreeOptions {
    pub exploration: f32,
    pub rank_priors: &'static [f32],
    pub noise_amplitude: f32,
    /// Includes the root. A partial expansion retains the highest-ranked children.
    pub max_nodes: usize,
}

#[derive(Default)]
struct Node {
    board: TetrisBoard<10, 20>,
    visits: u32,
    first_edge: u32,
    child_count: u8,
    expanded: bool,
}

pub struct PuctTree {
    options: TreeOptions,
    pieces: [TetrisPiece; TOTAL_PIECES],
    noise: Option<PriorNoise>,
    nodes: Vec<Node>,
    edges: Vec<ActionEdge>,
    scratch: Candidates,
}

impl PuctTree {
    /// Start an unperturbed search on an empty board.
    ///
    /// # Panics
    /// The budget must include the root and fit in 32-bit edge offsets.
    pub fn new(pieces: [TetrisPiece; TOTAL_PIECES], options: TreeOptions) -> Self {
        assert!(
            (1..=u32::MAX as usize).contains(&options.max_nodes),
            "tree budget must include the root and fit the edge offsets"
        );
        let capacity = INITIAL_CAPACITY.min(options.max_nodes);
        let mut nodes = Vec::with_capacity(capacity);
        nodes.push(Node::default());
        Self {
            options,
            pieces,
            noise: None,
            nodes,
            edges: Vec::with_capacity(capacity - 1),
            scratch: Candidates::new(),
        }
    }

    /// Clear all statistics, keeping the buffers. A zero seed disables noise.
    pub fn reset(&mut self, pieces: [TetrisPiece; TOTAL_PIECES], seed: u64) {
        self.pieces = pieces;
        self.noise = (seed != 0).then_some(PriorNoise {
            seed,
            amplitude: self.options.noise_amplitude,
        });
        self.nodes.clear();
        self.nodes.push(Node::default());
        self.edges.clear();
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Run one simulation. The filter sees the depth *after* the drop.
    /// The evaluator sees exactly the placements made to reach a new leaf.
    /// Callers must replay any returned witness before accepting it.
    pub fn iterate(
        &mut self,
        keep: impl Fn(TetrisBoard<10, 20>, usize) -> bool,
        evaluate: impl FnOnce(
            TetrisBoard<10, 20>,
            &[TetrisPiecePlacement<10>],
        ) -> (f32, Option<Placements>),
    ) -> Option<Placements> {
        let mut path = [(0, 0); TOTAL_PIECES];
        let mut prefix = [DEFAULT_PLACEMENT; TOTAL_PIECES];
        let mut depth = 0;
        let mut current = 0;
        let (value, witness) = loop {
            let node = &self.nodes[current];
            let board = node.board;
            if depth == TOTAL_PIECES {
                break if board.count() == 0 {
                    (1.0, Some(prefix))
                } else {
                    (terminal_failure_value(board), None)
                };
            }
            if !node.expanded && self.expand(current, depth, &keep) {
                break evaluate(board, &prefix[..depth]);
            }
            let node = &self.nodes[current];
            let first = node.first_edge as usize;
            let children = &self.edges[first..first + usize::from(node.child_count)];
            let Some(index) = select_child(node.visits, children, self.options.exploration) else {
                break (-1.0, None);
            };
            path[depth] = (current, first + index);
            prefix[depth] = children[index].placement;
            current = children[index].child;
            depth += 1;
        };

        self.nodes[current].visits = self.nodes[current].visits.saturating_add(1);
        for &(parent, edge) in &path[..depth] {
            self.nodes[parent].visits = self.nodes[parent].visits.saturating_add(1);
            self.edges[edge].record(value);
        }
        witness
    }

    fn expand(
        &mut self,
        current: usize,
        depth: usize,
        keep: impl Fn(TetrisBoard<10, 20>, usize) -> bool,
    ) -> bool {
        let candidates = ranked_candidates(
            &mut self.scratch,
            self.nodes[current].board,
            self.pieces[depth],
            depth,
            self.noise,
            |board| keep(board, depth + 1),
        );
        let first = self.edges.len();
        let room = self.options.max_nodes - self.nodes.len();
        for (candidate, &prior) in candidates.iter().zip(self.options.rank_priors).take(room) {
            let id = self.nodes.len();
            self.nodes.push(Node {
                board: candidate.board,
                ..Node::default()
            });
            self.edges
                .push(ActionEdge::new(candidate.placement, id, prior));
        }
        let node = &mut self.nodes[current];
        node.expanded = true;
        node.first_edge = u32::try_from(first).expect("tree edge offsets must fit u32");
        node.child_count =
            u8::try_from(self.edges.len() - first).expect("the placement catalog fits u8");
        node.child_count != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::five_bag::search::rank_priors;
    use crate::five_bag::{known_return, replay_witness};

    const OPTIONS: TreeOptions = TreeOptions {
        max_nodes: 128,
        exploration: 1.0,
        rank_priors: &rank_priors::<5>(),
        noise_amplitude: 1.0,
    };

    #[test]
    fn equal_failed_choices_remain_balanced_when_revisited() {
        // Every first move succeeds and every second move is pruned. A fresh
        // dead end and a revisited one must both lower the same edge's value.
        let mut tree = PuctTree::new(
            [TetrisPiece::O; TOTAL_PIECES],
            TreeOptions {
                rank_priors: &[0.2; 5],
                ..OPTIONS
            },
        );
        tree.iterate(|_, depth| depth == 1, |_, _| (0.0, None));
        assert_eq!(tree.node_count(), 6);
        for round in 1..=4 {
            for _ in 0..5 {
                tree.iterate(|_, depth| depth == 1, |_, _| (0.0, None));
            }
            for child in &tree.nodes[1..] {
                assert_eq!(child.visits, round);
            }
        }
    }

    #[test]
    fn large_searches_allocate_incrementally_and_poll_every_8192_steps() {
        let tree = PuctTree::new(
            [TetrisPiece::O; TOTAL_PIECES],
            TreeOptions {
                max_nodes: 2_000_000,
                ..OPTIONS
            },
        );
        // Accommodate the first 65,536 nodes without reserving the full arena.
        assert!((65_536..131_072).contains(&tree.nodes.capacity()));
        assert!((65_535..131_072).contains(&tree.edges.capacity()));
        let polls: Vec<_> = (0..25_000)
            .filter(|i| i & DEADLINE_CHECK_MASK == DEADLINE_CHECK_MASK)
            .collect();
        assert_eq!(polls, [8191, 16383, 24575]);
    }

    #[test]
    fn partial_expansion_never_advertises_missing_edges() {
        let pieces = [TetrisPiece::O; TOTAL_PIECES];
        for budget in [1, 2, 5, 6, 7, 11, 12] {
            let mut tree = PuctTree::new(
                pieces,
                TreeOptions {
                    max_nodes: budget,
                    ..OPTIONS
                },
            );
            for _ in 0..20 {
                let witness = tree.iterate(|_, _| true, |_, _| (0.5, None));
                assert_eq!(witness, None);
                assert_eq!(tree.node_count(), tree.edge_count() + 1);
                assert!(tree.node_count() <= budget);
                for node in &tree.nodes {
                    let begin = node.first_edge as usize;
                    let end = begin + usize::from(node.child_count);
                    assert!(end <= tree.edge_count());
                    for edge in &tree.edges[begin..end] {
                        let mut next = node.board;
                        assert!(!next.apply_piece_placement(edge.placement).is_lost);
                        assert_eq!(next, tree.nodes[edge.child].board);
                    }
                }
            }
            assert_eq!(tree.node_count(), budget);
            assert_eq!(tree.nodes[0].visits, 20);
            assert_eq!(usize::from(tree.nodes[0].child_count), (budget - 1).min(5));
        }
    }

    #[test]
    fn reset_discards_all_previous_choices_and_a_dead_end_stays_closed() {
        let mut tree = PuctTree::new([TetrisPiece::O; TOTAL_PIECES], OPTIONS);
        tree.iterate(|_, _| true, |_, _| (0.5, None));
        assert_eq!(tree.edge_count(), 5);
        let allocations = (tree.nodes.capacity(), tree.edges.capacity());
        tree.reset([TetrisPiece::I; TOTAL_PIECES], 9);
        assert_eq!((tree.nodes.capacity(), tree.edges.capacity()), allocations);
        assert_eq!(tree.node_count(), 1);
        assert_eq!(tree.edge_count(), 0);
        assert_eq!(tree.noise.map(|n| n.seed), Some(9));
        assert_eq!(tree.nodes[0].visits, 0);
        tree.iterate(|_, _| true, |_, _| (0.5, None));
        assert!(
            tree.edges
                .iter()
                .all(|edge| edge.placement.piece == TetrisPiece::I)
        );
        tree.reset([TetrisPiece::T; TOTAL_PIECES], 0);
        assert!(tree.noise.is_none());
        assert_eq!(
            tree.iterate(|_, _| false, |_, _| panic!("pruned leaf")),
            None
        );
        assert_eq!(
            tree.iterate(
                |_, _| panic!("already pruned"),
                |_, _| panic!("pruned leaf")
            ),
            None
        );
        assert_eq!(tree.nodes[0].visits, 2);
        assert_eq!(tree.node_count(), 1);
    }

    #[test]
    fn exact_return_observes_the_right_move_prefix_and_shares_all_visits() {
        let (pieces, moves) = known_return();
        let mut tree = PuctTree::new(pieces, OPTIONS);
        let mut board = TetrisBoard::new();
        let after = moves.map(|placement| {
            assert!(!board.apply_piece_placement(placement).is_lost);
            board
        });
        for depth in 0..TOTAL_PIECES {
            let mut evaluated = false;
            let witness = tree.iterate(
                |next, step| next == after[step - 1],
                |leaf, prefix| {
                    evaluated = true;
                    assert_eq!(prefix, &moves[..depth]);
                    assert_eq!(
                        leaf,
                        if depth == 0 {
                            TetrisBoard::new()
                        } else {
                            after[depth - 1]
                        }
                    );
                    (0.5, None)
                },
            );
            assert!(evaluated);
            assert_eq!(witness, None);
        }
        let witness = tree.iterate(
            |_, _| panic!("path is expanded"),
            |_, _| panic!("terminal node"),
        );
        assert_eq!(witness, Some(moves));
        assert!(replay_witness(&pieces, &moves, 20).is_some());
        assert_eq!(tree.node_count(), TOTAL_PIECES + 1);
        for (step, node) in tree.nodes.iter().enumerate() {
            assert_eq!(node.visits as usize, TOTAL_PIECES + 1 - step);
        }
    }

    #[test]
    fn terminal_board_with_material_cannot_yield_a_witness() {
        let (pieces, mut moves) = known_return();
        let mut tree = PuctTree::new(pieces, OPTIONS);
        let mut board = TetrisBoard::new();
        for &placement in &moves[..TOTAL_PIECES - 1] {
            board.apply_piece_placement(placement);
        }
        let last = TOTAL_PIECES - 1;
        moves[last] = *TetrisPiecePlacement::<10>::all_from_piece(pieces[last])
            .iter()
            .find(|&&p| {
                let mut next = board;
                !next.apply_piece_placement(p).is_lost && next.count() > 0
            })
            .expect("another legal final placement");
        board = TetrisBoard::new();
        let after = moves.map(|placement| {
            assert!(!board.apply_piece_placement(placement).is_lost);
            board
        });
        for _ in 0..=TOTAL_PIECES {
            assert_eq!(
                tree.iterate(|next, step| next == after[step - 1], |_, _| (0.5, None)),
                None
            );
        }
        assert_eq!(tree.nodes[TOTAL_PIECES].visits, 1);
    }
}
