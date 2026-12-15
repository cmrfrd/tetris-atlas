//! Binary layout of a configuration's decision table, with its reader and writer.
//!
//! A table stores one decision graph. Node 0 rejects and node 1 accepts. Every other
//! node decides one board cell and refers to earlier nodes, and every accepting path
//! decides every cell in order. A node's zero-branch count is the number of admitted
//! boards that leave its cell empty.
//!
//! Each row below shows four bytes in file order. Integers are unsigned and
//! little-endian. The header gives the number of nodes (N) and prefix jumps (P), and
//! the node kind selects the record width (W). Indices start at zero.
//!
//! ```text
//!                   0                   1                   2                   3
//!                   0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
//! Byte offset      +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+ Header
//! 0                |                         Magic ("TCOD")                        |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//! 4                | Format version|    Columns    |    Row cap    |   Node kind   |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//! 8                |                     Root node index (u32)                     |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//! 12               |                       Node count N (u32)                      |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//! 16               |                   Board count (low 32 bits)                   |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//! 20               |                   Board count (high 32 bits)                  |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//! 24               |                         Hole cap (u32)                        |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//! 28               |                   Prefix jump count P (u32)                   |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+ Node i
//!                  |                    Narrow (kind 1, W = 8)                     |
//! 32 + W*i         |                    Zero-branch count (u32)                    |
//! 36 + W*i         |        Zero child (u16)       |        One child (u16)        |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//!                  |                    Wide (kind 2, W = 16)                      |
//! 32 + W*i         |                 Zero-branch count (low 32 bits)               |
//! 36 + W*i         |                 Zero-branch count (high 32 bits)              |
//! 40 + W*i         |                        Zero child (u32)                       |
//! 44 + W*i         |                        One child (u32)                        |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+ Prefix jump k
//! 32 + W*N + 12*k  |                    Destination node (u32)                     |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//! 36 + W*N + 12*k  |                 Accumulated rank (low 32 bits)                |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//! 40 + W*N + 12*k  |                Accumulated rank (high 32 bits)                |
//! 32 + W*N + 12*P  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+ End of file
//! ```

use crate::limits::{MAX_COLS, MAX_ROWS, MIN_COLS, MIN_ROWS, maximum_holes};
use bytemuck::{Pod, Zeroable};

const MAGIC: [u8; 4] = *b"TCOD";
const VERSION: u8 = 3;
const HEADER_BYTES: usize = size_of::<TableHeader>();
const PREFIX_BYTES: usize = size_of::<PrefixRecord>();

/// Index of the node that rejects a board.
pub(crate) const REJECT: u32 = 0;
/// Index of the node that accepts a board.
pub(crate) const ACCEPT: u32 = 1;
/// The two terminals occupy the first node indices.
pub(crate) const TERMINAL_NODE_COUNT: usize = 2;

/// Number of leading cells an encoding prefix jump covers.
pub(crate) const PREFIX_CELLS: usize = 8;
/// Number of prefix jumps: one per pattern of the leading cells.
pub(crate) const PREFIX_ENTRIES: usize = 1 << PREFIX_CELLS;

/// Returns how many prefix jumps a table for a board of `cells` cells stores.
///
/// A board with fewer cells than a prefix covers has none.
pub(crate) const fn prefix_entries(cells: usize) -> usize {
    if cells >= PREFIX_CELLS {
        PREFIX_ENTRIES
    } else {
        0
    }
}

/// One decision node with full-width fields.
///
/// `zero` and `one` are the node indices taken when the node's cell is empty or
/// occupied. `zero_count` is the number of admitted boards below the zero branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableNode {
    pub zero: u32,
    pub one: u32,
    pub zero_count: u64,
}

/// Stored node with `u16` children and a `u32` count.
///
/// The count comes first and the record is aligned to its eight bytes, so one load
/// fetches the whole node.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(8))]
pub(crate) struct NarrowNode {
    pub zero_count: u32,
    pub zero: u16,
    pub one: u16,
}

/// Stored node with `u32` children and a `u64` count.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct WideNode {
    pub zero_count: u64,
    pub zero: u32,
    pub one: u32,
}

/// The stored node widths. A table uses the narrowest one that holds its graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum NodeKind {
    Narrow = 1,
    Wide = 2,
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

    const fn record_bytes(self) -> usize {
        match self {
            Self::Narrow => size_of::<NarrowNode>(),
            Self::Wide => size_of::<WideNode>(),
        }
    }
}

/// The result of following the first `PREFIX_CELLS` (eight) decisions for one cell pattern.
///
/// `node` is the node reached and `rank` the sum of the zero-branch counts passed on
/// the way, so encoding can replace those steps with one lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixJump {
    pub node: u32,
    pub rank: u64,
}

/// Configuration and graph metadata in the binary header's field order.
///
/// Parsed headers expose their integer fields in native byte order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct TableHeader {
    magic: [u8; 4],
    version: u8,
    pub cols: u8,
    pub rows: u8,
    node_kind: u8,
    pub root: u32,
    node_count: u32,
    pub board_count: u64,
    pub max_holes: u32,
    prefix_count: u32,
}

impl TableHeader {
    // The same swap converts to and from the little-endian file layout.
    const fn swap_on_big_endian(self) -> Self {
        Self {
            root: self.root.to_le(),
            node_count: self.node_count.to_le(),
            board_count: self.board_count.to_le(),
            max_holes: self.max_holes.to_le(),
            prefix_count: self.prefix_count.to_le(),
            ..self
        }
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct PrefixRecord {
    node: [u8; 4],
    rank: [u8; 8],
}

/// Structural error in a binary table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseError {
    InvalidHeader,
    UnsupportedVersion,
    InvalidSections,
}

impl core::fmt::Display for ParseError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(match self {
            Self::InvalidHeader => "invalid codec table header",
            Self::UnsupportedVersion => "unsupported codec table version",
            Self::InvalidSections => "invalid codec table sections",
        })
    }
}

impl core::error::Error for ParseError {}

// A stored node's integers sit at the same byte positions as the native record's, so
// converting between file and native order is a per-field byte swap on big-endian targets.
macro_rules! swap_node_on_big_endian {
    ($node:ident) => {
        $node.zero = $node.zero.to_le();
        $node.one = $node.one.to_le();
        $node.zero_count = $node.zero_count.to_le();
    };
}

/// Defines the reader method that copies a table's nodes into an array of one record type.
macro_rules! node_array_reader {
    ($name:ident, $record:ty) => {
        /// Copies the stored nodes into native records during constant evaluation.
        ///
        /// `N` is the node count for the table's own record type and zero for the other.
        pub(crate) const fn $name<const N: usize>(self) -> [$record; N] {
            let bytes = if N == 0 { &[] } else { self.nodes };
            let mut nodes: [$record; N] = cast_records::<N, { size_of::<$record>() }, _>(bytes);

            if cfg!(target_endian = "big") {
                let mut index = 0;
                while index < N {
                    let node = &mut nodes[index];
                    swap_node_on_big_endian!(node);
                    index += 1;
                }
            }
            nodes
        }
    };
}

/// Read-only view of a binary table. Parsing checks the layout and the header's bounds.
///
/// Inspecting records is safe even when their graph values are inconsistent.
#[derive(Clone, Copy, Debug)]
pub struct BinaryTable<'a> {
    header: TableHeader,
    node_kind: NodeKind,
    nodes: &'a [u8],
    prefix: &'a [[u8; PREFIX_BYTES]],
}

impl<'a> BinaryTable<'a> {
    /// Reads a binary table without allocation or alignment requirements.
    pub const fn parse(bytes: &'a [u8]) -> Result<Self, ParseError> {
        let Some((header, payload)) = bytes.split_first_chunk::<HEADER_BYTES>() else {
            return Err(ParseError::InvalidHeader);
        };
        let header = bytemuck::must_cast::<_, TableHeader>(*header).swap_on_big_endian();
        if !matches!(header.magic, MAGIC) {
            return Err(ParseError::InvalidHeader);
        }
        if header.version != VERSION {
            return Err(ParseError::UnsupportedVersion);
        }

        let node_count = header.node_count as usize;
        let node_kind = NodeKind::for_graph(node_count, header.board_count);
        let cols = header.cols as usize;
        let rows = header.rows as usize;
        if cols < MIN_COLS
            || cols > MAX_COLS
            || rows < MIN_ROWS
            || rows > MAX_ROWS
            || header.max_holes as usize > maximum_holes(cols, rows)
            || node_count < TERMINAL_NODE_COUNT
            || header.root as usize >= node_count
            || header.board_count == 0
            || header.node_kind != node_kind as u8
        {
            return Err(ParseError::InvalidHeader);
        }

        let prefix_count = header.prefix_count as usize;
        let node_width = node_kind.record_bytes();
        if prefix_count != prefix_entries(cols * rows) || node_count > payload.len() / node_width {
            return Err(ParseError::InvalidSections);
        }
        let (nodes, prefix_bytes) = payload.split_at(node_count * node_width);
        let (prefix, trailing) = prefix_bytes.as_chunks::<PREFIX_BYTES>();
        if prefix.len() != prefix_count || !trailing.is_empty() {
            return Err(ParseError::InvalidSections);
        }

        Ok(Self {
            header,
            node_kind,
            nodes,
            prefix,
        })
    }

    /// Returns the configuration and graph metadata.
    pub const fn header(&self) -> TableHeader {
        self.header
    }

    /// Returns the number of nodes, including both terminals.
    pub const fn node_count(&self) -> usize {
        self.header.node_count as usize
    }

    /// Decodes one node.
    pub fn node(self, index: usize) -> Option<TableNode> {
        let offset = index.checked_mul(self.node_kind.record_bytes())?;
        let bytes = self.nodes.get(offset..)?;

        macro_rules! decode {
            ($record:ty) => {{
                let mut node: $record =
                    bytemuck::must_cast(*bytes.first_chunk::<{ size_of::<$record>() }>()?);
                swap_node_on_big_endian!(node);
                TableNode {
                    zero: node.zero.into(),
                    one: node.one.into(),
                    zero_count: node.zero_count.into(),
                }
            }};
        }

        Some(match self.node_kind {
            NodeKind::Narrow => decode!(NarrowNode),
            NodeKind::Wide => decode!(WideNode),
        })
    }

    /// Decodes the prefix jump for one pattern of the leading cells.
    pub const fn prefix_jump(self, index: usize) -> Option<PrefixJump> {
        if index < self.prefix.len() {
            Some(decode_prefix(self.prefix[index]))
        } else {
            None
        }
    }

    /// Returns the node count if the table stores `kind` records, and zero otherwise.
    pub(crate) const fn node_count_for(self, kind: NodeKind) -> usize {
        if self.node_kind as u8 == kind as u8 {
            self.node_count()
        } else {
            0
        }
    }

    /// Returns the number of stored prefix jumps.
    pub(crate) const fn prefix_count(self) -> usize {
        self.prefix.len()
    }

    node_array_reader!(narrow_nodes, NarrowNode);
    node_array_reader!(wide_nodes, WideNode);

    /// Copies the stored prefix jumps into an array during constant evaluation.
    pub(crate) const fn prefix_jumps<const N: usize>(self) -> [PrefixJump; N] {
        let mut prefix = [PrefixJump { node: 0, rank: 0 }; N];
        let mut index = 0;
        while index < N {
            prefix[index] = decode_prefix(self.prefix[index]);
            index += 1;
        }
        prefix
    }
}

/// Reinterprets a byte section as exactly `N` records of `W` bytes each.
#[allow(
    clippy::panic,
    reason = "Invalid embedded records must fail constant evaluation"
)]
const fn cast_records<const N: usize, const W: usize, T: Pod>(bytes: &[u8]) -> [T; N] {
    let (records, []) = bytes.as_chunks::<W>() else {
        panic!("incomplete embedded codec record");
    };
    let Some((records, [])) = records.split_first_chunk::<N>() else {
        panic!("embedded codec section length does not match the array");
    };
    bytemuck::must_cast(*records)
}

const fn decode_prefix(bytes: [u8; PREFIX_BYTES]) -> PrefixJump {
    let record: PrefixRecord = bytemuck::must_cast(bytes);
    PrefixJump {
        node: u32::from_le_bytes(record.node),
        rank: u64::from_le_bytes(record.rank),
    }
}

/// Follows the first [`PREFIX_CELLS`] decisions for every pattern of the leading cells.
///
/// A pattern's most significant bit is the first cell. A pattern the graph rejects
/// early keeps the rejecting node.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "only the build script writes tables")
)]
pub(crate) fn prefix_jumps(nodes: &[TableNode], root: u32) -> [PrefixJump; PREFIX_ENTRIES] {
    std::array::from_fn(|pattern| {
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
        PrefixJump { node, rank }
    })
}

/// Serializes a decision graph in the layout documented at the top of this module.
///
/// # Panics
///
/// Panics if a header field or node field does not fit its stored width. A node field
/// that does not fit means a child index or count exceeds the node or board count.
#[allow(dead_code, reason = "only the build script writes tables")]
pub(crate) fn encode(
    cols: usize,
    rows: usize,
    max_holes: usize,
    root: u32,
    board_count: u64,
    nodes: &[TableNode],
) -> Vec<u8> {
    let node_kind = NodeKind::for_graph(nodes.len(), board_count);
    let prefix_count = prefix_entries(cols * rows);

    let header = TableHeader {
        magic: MAGIC,
        version: VERSION,
        cols: u8::try_from(cols).expect("column count fits u8"),
        rows: u8::try_from(rows).expect("row cap fits u8"),
        node_kind: node_kind as u8,
        root,
        node_count: u32::try_from(nodes.len()).expect("node count fits u32"),
        board_count,
        max_holes: u32::try_from(max_holes).expect("hole cap fits u32"),
        prefix_count: u32::try_from(prefix_count).expect("prefix count fits u32"),
    };

    let mut bytes = Vec::with_capacity(
        HEADER_BYTES + nodes.len() * node_kind.record_bytes() + prefix_count * PREFIX_BYTES,
    );
    bytes.extend_from_slice(bytemuck::bytes_of(&header.swap_on_big_endian()));

    macro_rules! append_nodes {
        ($record:ident) => {
            for node in nodes {
                let mut stored = $record {
                    zero: node.zero.try_into().expect("child index fits the record"),
                    one: node.one.try_into().expect("child index fits the record"),
                    zero_count: node
                        .zero_count
                        .try_into()
                        .expect("zero-branch count fits the record"),
                };
                swap_node_on_big_endian!(stored);
                bytes.extend_from_slice(bytemuck::bytes_of(&stored));
            }
        };
    }
    match node_kind {
        NodeKind::Narrow => append_nodes!(NarrowNode),
        NodeKind::Wide => append_nodes!(WideNode),
    }

    if prefix_count != 0 {
        for jump in prefix_jumps(nodes, root) {
            let record = PrefixRecord {
                node: jump.node.to_le_bytes(),
                rank: jump.rank.to_le_bytes(),
            };
            bytes.extend_from_slice(bytemuck::bytes_of(&record));
        }
    }

    bytes
}

#[cfg(test)]
mod tests {
    use super::{
        BinaryTable, HEADER_BYTES, NarrowNode, NodeKind, PREFIX_ENTRIES, ParseError, VERSION,
        WideNode,
    };
    use crate::embedded_tables::supported::{
        c5_r4_h1::BYTES as ODD_WIDTH, c10_r4_h2::BYTES as NARROW, c10_r20_h0::BYTES as WIDE,
    };

    #[test]
    fn reads_a_narrow_table_from_unaligned_bytes() {
        let mut padded = vec![0];
        padded.extend_from_slice(NARROW);
        let table = BinaryTable::parse(&padded[1..]).expect("open little-endian table");
        let header = table.header();

        assert_eq!(header.cols, 10);
        assert_eq!(header.rows, 4);
        assert_eq!(header.max_holes, 2);
        assert_eq!(header.board_count, 392_054_014);
        assert_eq!(table.node_count_for(NodeKind::Narrow), table.node_count());
        assert_eq!(table.node_count_for(NodeKind::Wide), 0);
        assert!(table.node(header.root as usize).is_some());
        assert!(table.node(table.node_count()).is_none());
        assert!(table.node(usize::MAX).is_none());
        assert!(table.prefix_jump(PREFIX_ENTRIES - 1).is_some());
        assert!(table.prefix_jump(PREFIX_ENTRIES).is_none());
    }

    #[test]
    fn reads_wide_tables_and_tables_of_odd_width() {
        let wide = BinaryTable::parse(WIDE).expect("open wide table");
        assert_eq!(wide.node_count_for(NodeKind::Wide), wide.node_count());
        let root = wide
            .node(wide.header().root as usize)
            .expect("root is stored");
        assert_eq!(root.zero_count, 3_078_800_465_810);

        // The first cell of an empty board is empty, so the zero branch holds ID 0.
        let odd = BinaryTable::parse(ODD_WIDTH).expect("open odd-width table");
        let root = odd
            .node(odd.header().root as usize)
            .expect("root is stored");
        assert!(root.zero_count > 0 && root.zero_count < odd.header().board_count);
    }

    #[test]
    fn rejects_malformed_layout() {
        for length in [0, HEADER_BYTES - 1, HEADER_BYTES, NARROW.len() - 1] {
            assert!(BinaryTable::parse(&NARROW[..length]).is_err());
        }
        let mut bytes = NARROW.to_vec();
        bytes.push(0);
        assert_eq!(
            BinaryTable::parse(&bytes).expect_err("reject trailing bytes"),
            ParseError::InvalidSections
        );
        bytes.pop();

        // Offsets: 0 magic, 4 version, 5 columns, 7 node kind, 28 prefix jump count.
        for (offset, value, error) in [
            (0, b'X', ParseError::InvalidHeader),
            (4, VERSION.wrapping_add(1), ParseError::UnsupportedVersion),
            (5, 0, ParseError::InvalidHeader),
            (7, 0, ParseError::InvalidHeader),
            (28, 1, ParseError::InvalidSections),
        ] {
            bytes[offset] = value;
            assert_eq!(
                BinaryTable::parse(&bytes).expect_err("reject malformed header"),
                error
            );
            bytes[offset] = NARROW[offset];
        }
        bytes[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            BinaryTable::parse(&bytes).expect_err("reject invalid root"),
            ParseError::InvalidHeader
        );
    }

    #[test]
    fn record_layouts_match_the_documented_widths() {
        assert_eq!(size_of::<NarrowNode>(), 8);
        assert_eq!(align_of::<NarrowNode>(), 8);
        assert_eq!(size_of::<WideNode>(), 16);
        assert_eq!(std::mem::offset_of!(NarrowNode, zero_count), 0);
        assert_eq!(std::mem::offset_of!(WideNode, zero_count), 0);
    }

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
}
