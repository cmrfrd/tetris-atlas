//! Turns a finished decision diagram into the counted nodes a table stores.
//!
//! A table differs from the diagram in three ways, and this module bridges each one.
//!
//! - The diagram shares one node between a function and its complement. A table has no
//!   complemented edges, so a node is written once per form that the root reaches.
//! - The diagram omits a decision that does not affect the result. A table decides
//!   every cell on every accepting path, so each omitted cell gets a node whose two
//!   branches agree.
//! - Every table node records how many admitted boards lie below its zero branch,
//!   which is what lets a walk through the table compute a board's ID.
//!
//! ```text
//!     diagram: cell 1 does not matter          table: every cell is decided
//!     after cell 0 is empty
//!
//!          cell 0                                   cell 0, count 2
//!         0 /  \ 1                                 0 /  \ 1
//!       cell 2   reject                         cell 1    reject
//!      0 /  \ 1                                0 |  | 1    both branches agree,
//!    accept  reject                             cell 2      count 1: half of its
//!                                              0 /  \ 1     two boards
//!                                            accept  reject
//!
//!     admitted boards: 000 and 010             IDs 0 and 1
//! ```

use super::codec_configuration::CodecConfiguration;
use super::decision_diagram::{DecisionDiagram, Edge, TRUE};
use super::table_writer::TableNode;
use crate::table_format::{ACCEPT, REJECT};

/// The two terminals occupy the first node indices.
const TERMINAL_NODE_COUNT: usize = 2;

/// A configuration's decision graph, ready to be written as a table.
///
/// `nodes[0]` and `nodes[1]` are the rejecting and accepting terminals. Every other
/// node refers to earlier nodes.
pub(crate) struct CountedGraph {
    pub nodes: Vec<TableNode>,
    pub root: u32,
    pub board_count: u64,
}

impl CountedGraph {
    /// Expands `root`, a function of `configuration`'s cells, into table nodes.
    ///
    /// # Panics
    ///
    /// Panics if the configuration admits more boards than a `u64` ID can number. The
    /// build script generates every table, so this stops the build.
    pub(crate) fn new(
        diagram: &DecisionDiagram,
        root: Edge,
        configuration: CodecConfiguration,
    ) -> Self {
        let reached = reached_forms(diagram, root);
        let mut graph = GraphBuilder::new(configuration);

        // `table_index[edge]` is the table node written for a diagram edge.
        let mut table_index = vec![REJECT; diagram.node_count() * 2];
        table_index[TRUE as usize] = ACCEPT;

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
                let zero = graph.deciding_from(zero, cell + 1);
                let one = graph.deciding_from(one, cell + 1);
                table_index[index * 2 + complement as usize] = graph.push(cell, zero, one);
            }
        }

        let root = graph.deciding_from(table_index[root as usize], 0);
        let board_count = graph.boards_below[root as usize];
        assert!(board_count > 0, "a codec must contain the empty board");

        Self {
            nodes: graph.nodes,
            root,
            board_count,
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

/// Accumulates table nodes together with the bookkeeping needed to count boards.
struct GraphBuilder {
    /// The configuration being counted, named when its board count is too large.
    configuration: CodecConfiguration,
    nodes: Vec<TableNode>,

    /// The cell each node decides. The accepting terminal sits after the last cell.
    cell_of: Vec<usize>,

    /// The number of boards each node accepts over the cells from its own cell onward.
    boards_below: Vec<u64>,

    /// For each node, the node that precedes it by one undecided cell, or zero if none
    /// has been needed yet.
    free_cell_parent: Vec<u32>,
}

impl GraphBuilder {
    fn new(configuration: CodecConfiguration) -> Self {
        let cells = configuration.cols * configuration.rows;

        // Terminal slots are never read as decisions.
        let terminal = TableNode {
            zero: REJECT,
            one: REJECT,
            zero_count: 0,
        };
        let mut boards_below = vec![0; TERMINAL_NODE_COUNT];
        boards_below[ACCEPT as usize] = 1;

        Self {
            configuration,
            nodes: vec![terminal; TERMINAL_NODE_COUNT],
            cell_of: vec![cells; TERMINAL_NODE_COUNT],
            boards_below,
            free_cell_parent: vec![0; TERMINAL_NODE_COUNT],
        }
    }

    /// Appends the node that decides `cell` and returns its index.
    ///
    /// Each child must reject or decide the next cell.
    fn push(&mut self, cell: usize, zero: u32, one: u32) -> u32 {
        for child in [zero, one] {
            assert!(
                child == REJECT || self.cell_of[child as usize] == cell + 1,
                "a table node's children must decide the next cell"
            );
        }

        // No node accepts more boards than the whole table, so the first sum that
        // leaves `u64` is also the earliest sign that the board count does.
        let zero_count = self.boards_below[zero as usize];
        let one_count = self.boards_below[one as usize];
        let Some(boards) = zero_count.checked_add(one_count) else {
            self.board_count_overflow()
        };

        let index = u32::try_from(self.nodes.len()).expect("table node index fits u32");
        self.nodes.push(TableNode {
            zero,
            one,
            zero_count,
        });
        self.cell_of.push(cell);
        self.boards_below.push(boards);
        self.free_cell_parent.push(0);
        index
    }

    /// Stops generation for a configuration with too many boards to number.
    #[cold]
    #[allow(
        clippy::panic,
        reason = "generation runs in the build script, where this panic stops the build"
    )]
    fn board_count_overflow(&self) -> ! {
        let CodecConfiguration {
            cols,
            rows,
            max_holes,
        } = self.configuration;
        panic!(
            "codec configuration {cols} columns, height cap {rows}, hole cap {max_holes}: \
             it admits more than {} boards, and a board ID is a u64. \
             Lower its height cap or hole cap in generator/codec_configuration.rs.",
            u64::MAX
        )
    }

    /// Returns a node that accepts what `node` accepts and starts deciding at `cell`.
    ///
    /// The cells before `node`'s own cell do not affect the result, so each gets a node
    /// whose two branches agree. These nodes are shared between all callers.
    fn deciding_from(&mut self, mut node: u32, cell: usize) -> u32 {
        if node == REJECT {
            return REJECT;
        }

        while self.cell_of[node as usize] > cell {
            if self.free_cell_parent[node as usize] == 0 {
                let parent = self.push(self.cell_of[node as usize] - 1, node, node);
                self.free_cell_parent[node as usize] = parent;
            }
            node = self.free_cell_parent[node as usize];
        }
        node
    }
}

#[cfg(test)]
mod tests {
    use super::CountedGraph;
    use crate::generator::codec_configuration::CodecConfiguration;
    use crate::generator::decision_diagram::{DecisionDiagram, TRUE, not};
    use crate::table_format::{ACCEPT, REJECT};

    /// A function of the middle cell alone gets a node for every cell.
    #[test]
    fn undecided_cells_receive_nodes_whose_branches_agree() {
        // One column of three rows: three cells.
        let configuration = CodecConfiguration::new(1, 3, 0);
        let mut diagram = DecisionDiagram::new(3);
        let middle = diagram.variable(1);
        let graph = CountedGraph::new(&diagram, not(middle), configuration);

        // Four of the eight boards leave the middle cell empty.
        assert_eq!(graph.board_count, 4);

        let first = graph.nodes[graph.root as usize];
        assert_eq!(first.zero, first.one);
        assert_eq!(first.zero_count, 2);

        let second = graph.nodes[first.zero as usize];
        assert_eq!(second.one, REJECT);
        assert_eq!(second.zero_count, 2);

        let third = graph.nodes[second.zero as usize];
        assert_eq!((third.zero, third.one), (ACCEPT, ACCEPT));
        assert_eq!(third.zero_count, 1);
    }

    /// Accepting every board of more than 64 cells needs more IDs than a `u64` holds.
    #[test]
    #[should_panic(expected = "it admits more than 18446744073709551615 boards")]
    fn a_board_count_beyond_u64_stops_generation() {
        let configuration = CodecConfiguration::new(5, 13, 0);
        let cells = configuration.cols * configuration.rows;
        assert!(cells > u64::BITS as usize);

        let diagram = DecisionDiagram::new(cells);
        let _ = CountedGraph::new(&diagram, TRUE, configuration);
    }
}
