//! Writes a counted decision graph as the table file the library embeds.
//!
//! `src/table_format.rs` defines the records and draws the file layout.

use crate::table_format::{
    NarrowNode, PREFIX_CELLS, PREFIX_ENTRIES, PrefixJumps, REJECT, WideNode,
};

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

/// Serializes a graph of a board with `cells` cells: its nodes, then its prefix jumps.
///
/// # Panics
///
/// Panics if a node field does not fit the record width selected for the graph, which
/// would mean a child index or count exceeds the node or board count.
pub(crate) fn encode(nodes: &[TableNode], root: u32, board_count: u64, cells: usize) -> Vec<u8> {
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
                bytes.extend_from_slice(bytemuck::bytes_of(&stored));
            }
        };
    }
    match NodeKind::for_graph(nodes.len(), board_count) {
        NodeKind::Narrow => append_nodes!(NarrowNode),
        NodeKind::Wide => append_nodes!(WideNode),
    }

    if has_prefix_jumps(cells) {
        bytes.extend_from_slice(bytemuck::bytes_of(&prefix_jumps(nodes, root)));
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::{NodeKind, TableNode, encode, has_prefix_jumps, prefix_jumps};
    use crate::table_format::{ACCEPT, NarrowNode, PREFIX_CELLS, PrefixJumps, REJECT, records};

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

        let bytes = encode(&nodes, 2, 1, 1);
        assert!(!has_prefix_jumps(1));
        assert_eq!(bytes.len(), nodes.len() * size_of::<NarrowNode>());

        let stored: [NarrowNode; 3] = records::<3, { size_of::<NarrowNode>() }, _>(&bytes, 0);
        for (stored, original) in stored.iter().zip(nodes) {
            assert_eq!(u32::from(stored.zero), original.zero);
            assert_eq!(u32::from(stored.one), original.one);
            assert_eq!(u64::from(stored.zero_count), original.zero_count);
        }
    }

    /// A board with enough cells gets its prefix jumps after the nodes.
    #[test]
    fn prefix_jumps_follow_the_nodes() {
        // A chain that accepts only the empty board of PREFIX_CELLS cells.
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
        let root = below;

        let bytes = encode(&nodes, root, 1, PREFIX_CELLS);
        let node_bytes = nodes.len() * size_of::<NarrowNode>();
        assert_eq!(bytes.len(), node_bytes + size_of::<PrefixJumps>());

        let [jumps]: [PrefixJumps; 1] =
            records::<1, { size_of::<PrefixJumps>() }, _>(&bytes, node_bytes);
        assert_eq!(jumps, prefix_jumps(&nodes, root));
        assert_eq!((jumps.nodes[0], jumps.ranks[0]), (ACCEPT, 0));
        assert_eq!(jumps.nodes[1], REJECT);
    }
}
