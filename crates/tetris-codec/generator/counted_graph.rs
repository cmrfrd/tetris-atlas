//! Turns a finished decision diagram into the counted nodes a table stores.
//!
//! The diagram shares one node between a function and its complement. A table has no
//! complemented edges, so each node is written once per form that the root reaches.
//! Every table node also records how many admitted boards lie below its zero branch,
//! which is what lets a walk through the table compute a board's ID.

use super::decision_diagram::{DecisionDiagram, Edge, TRUE};
use crate::limits::occupancy_modulus;
use crate::table_format::{Node, TERMINAL_NODE_COUNT};

/// Table index of the terminal that rejects.
const REJECT: u32 = 0;
/// Table index of the terminal that accepts.
const ACCEPT: u32 = 1;

/// A configuration's decision graph, ready to be written as a table.
///
/// `nodes[0]` and `nodes[1]` are the rejecting and accepting terminals. Every other
/// node refers to earlier nodes.
pub(crate) struct CountedGraph {
    pub nodes: Vec<Node>,
    pub root: u32,
    pub board_count: u64,
}

impl CountedGraph {
    /// Expands `root` into table nodes and counts the boards below every branch.
    ///
    /// `cols` and `rows` give the board the diagram's variables describe.
    ///
    /// # Panics
    ///
    /// Panics if the board count does not fit `u64`, or if the graph of a
    /// residue-constrained width skips a cell.
    pub(crate) fn new(diagram: &DecisionDiagram, root: Edge, cols: usize, rows: usize) -> Self {
        let cells = cols * rows;
        let reached = reached_forms(diagram, root);

        // Terminal slots are never read as decisions.
        let terminal = Node {
            zero: 0,
            one: 0,
            zero_count: 0,
            var: u16::MAX,
        };
        let mut nodes = vec![terminal; TERMINAL_NODE_COUNT];

        // `boards_below[i]` counts the boards table node `i` accepts over the cells from
        // its own cell onward. `table_index[edge]` is the table node written for an edge.
        let mut boards_below = vec![0u64; TERMINAL_NODE_COUNT];
        boards_below[ACCEPT as usize] = 1;
        let mut table_index = vec![REJECT; diagram.node_count() * 2];
        table_index[TRUE as usize] = ACCEPT;

        let count = |nodes: &[Node], boards_below: &[u64], child: u32, from_cell: usize| {
            boards_from(nodes, boards_below, child, from_cell, cells)
        };

        // Children precede their parents, so every child is written before it is used.
        for index in 1..diagram.node_count() {
            let node = diagram.node(index);
            let cell = usize::from(node.variable);
            for complement in 0..2 {
                if reached[index] & (1 << complement) == 0 {
                    continue;
                }

                let zero = table_index[(node.zero ^ complement) as usize];
                let one = table_index[(node.one ^ complement) as usize];
                let zero_count = count(&nodes, &boards_below, zero, cell + 1);
                let one_count = count(&nodes, &boards_below, one, cell + 1);
                let total = zero_count
                    .checked_add(one_count)
                    .expect("codec count exceeds u64");

                table_index[index * 2 + complement as usize] =
                    u32::try_from(nodes.len()).expect("table node index fits u32");
                nodes.push(Node {
                    zero,
                    one,
                    zero_count,
                    var: node.variable,
                });
                boards_below.push(total);
            }
        }

        let root = table_index[root as usize];
        let board_count = count(&nodes, &boards_below, root, 0);
        assert!(board_count > 0, "a codec must contain the empty board");

        let graph = Self {
            nodes,
            root,
            board_count,
        };
        if occupancy_modulus(cols) > 1 {
            graph.assert_every_cell_is_decided(cells);
        }
        graph
    }

    /// Checks that every accepting path decides every cell in order.
    ///
    /// The cell-count rule of even widths makes each cell matter, and the table then
    /// omits per-node cell levels. A skipped cell would silently corrupt that walk.
    fn assert_every_cell_is_decided(&self, cells: usize) {
        assert!(self.root > ACCEPT && self.nodes[self.root as usize].var == 0);

        for node in &self.nodes[TERMINAL_NODE_COUNT..] {
            for child in [node.zero, node.one] {
                if child == ACCEPT {
                    assert!(usize::from(node.var) + 1 == cells);
                } else if child != REJECT {
                    assert!(self.nodes[child as usize].var == node.var + 1);
                }
            }
        }
    }
}

/// Marks which forms of each diagram node the root reaches.
///
/// Bit 0 is set when the node is reached uncomplemented and bit 1 when complemented.
fn reached_forms(diagram: &DecisionDiagram, root: Edge) -> Vec<u8> {
    let mut reached = vec![0u8; diagram.node_count()];
    let mark = |reached: &mut [u8], edge: Edge| {
        if edge > TRUE {
            reached[(edge >> 1) as usize] |= 1 << (edge & 1);
        }
    };
    mark(&mut reached, root);

    // Parents follow their children, so one backward pass reaches everything.
    for index in (1..diagram.node_count()).rev() {
        let node = diagram.node(index);
        for complement in 0..2 {
            if reached[index] & (1 << complement) != 0 {
                mark(&mut reached, node.zero ^ complement);
                mark(&mut reached, node.one ^ complement);
            }
        }
    }
    reached
}

/// Counts the boards `child` accepts over the cells from `from_cell` onward.
///
/// Cells between `from_cell` and the child's own cell are free: each doubles the count.
fn boards_from(
    nodes: &[Node],
    boards_below: &[u64],
    child: u32,
    from_cell: usize,
    cells: usize,
) -> u64 {
    if child == REJECT {
        return 0;
    }

    let child_cell = if child == ACCEPT {
        cells
    } else {
        usize::from(nodes[child as usize].var)
    };
    let free_cells = child_cell - from_cell;
    assert!(free_cells < 64, "codec count exceeds u64");

    let boards = u128::from(boards_below[child as usize]) << free_cells;
    u64::try_from(boards).expect("codec count exceeds u64")
}
