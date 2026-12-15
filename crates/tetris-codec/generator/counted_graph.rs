//! Turns a finished decision diagram into the table file the library embeds.
//!
//! This happens in two steps. [`CountedGraph::new`] converts the diagram into counted
//! table nodes, and [`encode`] writes those nodes in the layout that
//! `src/table_format.rs` draws.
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
use crate::table_format::{
    ACCEPT, NarrowNode, PREFIX_CELLS, PREFIX_ENTRIES, PrefixJumps, REJECT, WideNode,
};

/// The two terminals occupy the first node indices.
const TERMINAL_NODE_COUNT: usize = 2;

/// One decision node with full-width fields, before it is narrowed to a stored record.
///
/// `zero` and `one` are the node indices taken when the node's cell is empty or
/// occupied. `zero_count` is the number of admitted boards below the zero branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TableNode {
    pub zero: u32,
    pub one: u32,
    pub zero_count: u64,
}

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

/// The stored node widths. A table uses the narrowest one that holds its graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NodeKind {
    Narrow,
    Wide,
}

impl NodeKind {
    /// Selects the narrowest records for a graph of `node_count` nodes.
    ///
    /// No zero-branch count exceeds the board count, so the board count bounds them all.
    pub(crate) const fn for_graph(node_count: usize, board_count: u64) -> Self {
        if node_count <= u16::MAX as usize + 1 && board_count <= u32::MAX as u64 {
            Self::Narrow
        } else {
            Self::Wide
        }
    }
}

/// Returns whether a table for a board of `cells` cells stores prefix jumps.
///
/// A board with fewer cells than the jumps cover has none.
pub(crate) const fn has_prefix_jumps(cells: usize) -> bool {
    cells >= PREFIX_CELLS
}

/// Follows the first [`PREFIX_CELLS`] decisions from `root` for every cell pattern.
pub(crate) fn prefix_jumps(nodes: &[TableNode], root: u32) -> PrefixJumps {
    let mut jumps = PrefixJumps {
        ranks: [0; PREFIX_ENTRIES],
        nodes: [REJECT; PREFIX_ENTRIES],
    };
    for pattern in 0..PREFIX_ENTRIES {
        let mut node = root;
        let mut rank = 0;
        for cell in (0..PREFIX_CELLS).rev() {
            if node == REJECT {
                break;
            }
            let decision = nodes[node as usize];
            if pattern & (1 << cell) == 0 {
                node = decision.zero;
            } else {
                rank += decision.zero_count;
                node = decision.one;
            }
        }
        jumps.nodes[pattern] = node;
        jumps.ranks[pattern] = rank;
    }
    jumps
}

/// The byte order a table's integers are written in.
///
/// The library reads a table's bytes exactly as they are stored. A table is therefore
/// written in the byte order of the target it will be embedded in, which can differ
/// from the byte order of the machine that runs the build script.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ByteOrder {
    Little,
    Big,
}

impl ByteOrder {
    /// Puts one integer's bytes, given least significant byte first, in this order.
    fn arrange<const N: usize>(self, mut least_significant_first: [u8; N]) -> [u8; N] {
        if self == Self::Big {
            least_significant_first.reverse();
        }
        least_significant_first
    }
}

/// Serializes a graph of a board with `cells` cells: its nodes, then its prefix jumps.
///
/// Each integer is written in `byte_order`, and each record's fields in the order the
/// record declares them, so the result is the memory image of the records on a target
/// with that byte order.
///
/// # Panics
///
/// Panics if a node field does not fit the record width selected for the graph, which
/// would mean a child index or count exceeds the node or board count.
pub(crate) fn encode(
    nodes: &[TableNode],
    root: u32,
    board_count: u64,
    cells: usize,
    byte_order: ByteOrder,
) -> Vec<u8> {
    let mut bytes = Vec::new();

    macro_rules! append_nodes {
        ($record:ident) => {
            for node in nodes {
                let stored = $record {
                    zero: node.zero.try_into().expect("child index fits the record"),
                    one: node.one.try_into().expect("child index fits the record"),
                    zero_count: node
                        .zero_count
                        .try_into()
                        .expect("zero-branch count fits the record"),
                };
                bytes.extend(byte_order.arrange(stored.zero_count.to_le_bytes()));
                bytes.extend(byte_order.arrange(stored.zero.to_le_bytes()));
                bytes.extend(byte_order.arrange(stored.one.to_le_bytes()));
            }
        };
    }
    match NodeKind::for_graph(nodes.len(), board_count) {
        NodeKind::Narrow => append_nodes!(NarrowNode),
        NodeKind::Wide => append_nodes!(WideNode),
    }

    if has_prefix_jumps(cells) {
        let jumps = prefix_jumps(nodes, root);
        for rank in jumps.ranks {
            bytes.extend(byte_order.arrange(rank.to_le_bytes()));
        }
        for node in jumps.nodes {
            bytes.extend(byte_order.arrange(node.to_le_bytes()));
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::{
        ByteOrder, CountedGraph, NodeKind, TableNode, encode, has_prefix_jumps, prefix_jumps,
    };
    use crate::generator::codec_configuration::CodecConfiguration;
    use crate::generator::decision_diagram::{DecisionDiagram, TRUE, not};
    use crate::table_format::{
        ACCEPT, NarrowNode, PREFIX_CELLS, PREFIX_ENTRIES, PrefixJumps, REJECT, WideNode, records,
    };

    /// The byte order of the machine running the tests, which is also their target.
    const NATIVE: ByteOrder = if cfg!(target_endian = "big") {
        ByteOrder::Big
    } else {
        ByteOrder::Little
    };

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

    const TERMINAL: TableNode = TableNode {
        zero: REJECT,
        one: REJECT,
        zero_count: 0,
    };

    #[test]
    fn narrow_records_are_selected_exactly_when_every_field_fits() {
        assert_eq!(NodeKind::for_graph(65536, 1), NodeKind::Narrow);
        assert_eq!(
            NodeKind::for_graph(65536, u32::MAX as u64),
            NodeKind::Narrow
        );
        assert_eq!(
            NodeKind::for_graph(65536, u32::MAX as u64 + 1),
            NodeKind::Wide
        );
        assert_eq!(NodeKind::for_graph(65537, 1), NodeKind::Wide);
    }

    /// Writes a one-decision graph and reads its records back from the bytes.
    #[test]
    fn encoded_nodes_read_back_unchanged() {
        // The only node accepts the board whose single cell is empty.
        let decision = TableNode {
            zero: ACCEPT,
            one: REJECT,
            zero_count: 1,
        };
        let nodes = [TERMINAL, TERMINAL, decision];

        let bytes = encode(&nodes, 2, 1, 1, NATIVE);
        assert!(!has_prefix_jumps(1));
        assert_eq!(bytes.len(), nodes.len() * size_of::<NarrowNode>());

        let stored: [NarrowNode; 3] = records::<3, { size_of::<NarrowNode>() }, _>(&bytes, 0);
        for (stored, original) in stored.iter().zip(nodes) {
            assert_eq!(u32::from(stored.zero), original.zero);
            assert_eq!(u32::from(stored.one), original.one);
            assert_eq!(u64::from(stored.zero_count), original.zero_count);
        }
    }

    /// Builds a graph that accepts only the empty board of `PREFIX_CELLS` cells.
    fn empty_board_chain() -> (Vec<TableNode>, u32) {
        let mut nodes = vec![TERMINAL; 2];
        let mut below = ACCEPT;
        for _ in 0..PREFIX_CELLS {
            nodes.push(TableNode {
                zero: below,
                one: REJECT,
                zero_count: 1,
            });
            below = u32::try_from(nodes.len() - 1).expect("node index fits u32");
        }
        (nodes, below)
    }

    /// A board with enough cells gets its prefix jumps after the nodes.
    #[test]
    fn prefix_jumps_follow_the_nodes() {
        let (nodes, root) = empty_board_chain();

        let bytes = encode(&nodes, root, 1, PREFIX_CELLS, NATIVE);
        let node_bytes = nodes.len() * size_of::<NarrowNode>();
        assert_eq!(bytes.len(), node_bytes + size_of::<PrefixJumps>());

        let [jumps]: [PrefixJumps; 1] =
            records::<1, { size_of::<PrefixJumps>() }, _>(&bytes, node_bytes);
        assert_eq!(jumps, prefix_jumps(&nodes, root));
        assert_eq!((jumps.nodes[0], jumps.ranks[0]), (ACCEPT, 0));
        assert_eq!(jumps.nodes[1], REJECT);
    }

    /// The two byte orders write the same fields in the same places; only the bytes
    /// inside each integer are reversed.
    #[test]
    fn byte_order_reverses_the_bytes_of_each_integer_and_nothing_else() {
        let node = TableNode {
            zero: 0x0102,
            one: 0x0304,
            zero_count: 0x0506_0708,
        };
        let nodes = [TERMINAL, TERMINAL, node];
        let last_record = (nodes.len() - 1) * size_of::<NarrowNode>();

        // A NarrowNode stores its count, then its zero child, then its one child.
        let little = encode(&nodes, 2, 1, 1, ByteOrder::Little);
        assert_eq!(little[last_record..], [8, 7, 6, 5, 2, 1, 4, 3]);

        let big = encode(&nodes, 2, 1, 1, ByteOrder::Big);
        assert_eq!(big[last_record..], [5, 6, 7, 8, 1, 2, 3, 4]);
    }

    /// Checks the same property for the other records a table can hold: wide nodes and
    /// prefix jumps.
    #[test]
    fn byte_order_reverses_each_integer_of_wide_nodes_and_prefix_jumps() {
        let (nodes, root) = empty_board_chain();

        // A board count beyond u32 selects wide records.
        let board_count = u64::from(u32::MAX) + 1;
        let little = encode(&nodes, root, board_count, PREFIX_CELLS, ByteOrder::Little);
        let big = encode(&nodes, root, board_count, PREFIX_CELLS, ByteOrder::Big);
        assert_eq!(
            little.len(),
            nodes.len() * size_of::<WideNode>() + size_of::<PrefixJumps>()
        );
        assert_eq!(big.len(), little.len());
        assert_ne!(big, little);

        // The width of every integer, in file order: each node's count and two children,
        // then every prefix rank, then every prefix node.
        let widths = nodes
            .iter()
            .flat_map(|_| [size_of::<u64>(), size_of::<u32>(), size_of::<u32>()])
            .chain(std::iter::repeat_n(size_of::<u64>(), PREFIX_ENTRIES))
            .chain(std::iter::repeat_n(size_of::<u32>(), PREFIX_ENTRIES));

        let mut offset = 0;
        for width in widths {
            let mut reversed = little[offset..offset + width].to_vec();
            reversed.reverse();
            assert_eq!(
                big[offset..offset + width],
                reversed,
                "integer at byte {offset}"
            );
            offset += width;
        }
        assert_eq!(offset, little.len());
    }
}
