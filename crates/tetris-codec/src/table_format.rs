//! Binary layout of a configuration's decision table, with its reader and writer.
//!
//! Each row shows four bytes in file order. Integers are unsigned and little-endian.
//! The header gives the number of nodes (N), levels (L), and prefix jumps (P).
//! Node kind selects the record width (W). The node, level, and prefix indices
//! below start at zero. The node section includes both terminals.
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
//! 24               |         Hole cap (u16)        |   Prefix jump count P (u16)   |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//! 28               |                       Level count L (u32)                     |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+ Node i
//!                  |                    Small (kind 1, W = 6)                      |
//! 32 + W*i         |        Zero child (u16)       |        One child (u16)        |
//! 36 + W*i         |    Zero-branch count (u16)    |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//!                  |                    Medium (kind 2, W = 8)                     |
//! 32 + W*i         |                    Zero-branch count (u32)                    |
//! 36 + W*i         |        Zero child (u16)       |        One child (u16)        |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//!                  |                    Wide (kind 3, W = 16)                      |
//! 32 + W*i         |                 Zero-branch count (low 32 bits)               |
//! 36 + W*i         |                 Zero-branch count (high 32 bits)              |
//! 40 + W*i         |                        Zero child (u32)                       |
//! 44 + W*i         |                        One child (u32)                        |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+ Levels
//! 32 + W*N + 2*j   |    Decision level j (u16)     |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+ Prefix jumps
//! 32+W*N+2*L+12*k  |                    Destination edge (u32)                     |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//! 36+W*N+2*L+12*k  |                 Accumulated rank (low 32 bits)                |
//!                  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//! 40+W*N+2*L+12*k  |                Accumulated rank (high 32 bits)                 |
//! 32+W*N+2*L+12*P  +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+ End of file
//! ```

use crate::limits::{MAX_COLS, MAX_SYMBOLIC_ROWS, MIN_ROWS, maximum_holes, occupancy_modulus};
use bytemuck::{Pod, Zeroable};
use tetris_macros::Getters;

const MAGIC: [u8; 4] = *b"TCOD";
const VERSION: u8 = 2;
const HEADER_BYTES: usize = size_of::<TableHeader>();
const PREFIX_BYTES: usize = size_of::<PrefixRecord>();
const LEVEL_BYTES: usize = size_of::<u16>();

/// The false and true terminals occupy node indices 0 and 1.
pub(crate) const TERMINAL_NODE_COUNT: usize = 2;

/// A decision node before it is packed to the narrowest record that fits.
///
/// `zero` and `one` are node indices. `zero_count` is the number of accepted boards
/// below the zero branch, including any free cells skipped before the zero child.
/// `var` is the cell this node decides.
#[derive(Clone, Copy)]
pub(crate) struct Node {
    pub zero: u32,
    pub one: u32,
    pub zero_count: u64,
    pub var: u16,
}

/// Number of leading decisions covered by the encoding jump table.
pub(crate) const PREFIX_BITS: usize = 8;
pub(crate) const PREFIX_ENTRIES: usize = 1 << PREFIX_BITS;

/// Decision record with u16 child indices and completion counts.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct SmallNode {
    pub zero: u16,
    pub one: u16,
    pub weight: u16,
}

/// Decision record with u16 children and u32 completion counts.
///
/// The binary medium format uses this field order and little-endian integers.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(8))]
pub(crate) struct MediumNode {
    pub weight: u32,
    pub zero: u16,
    pub one: u16,
}

/// Decision record with u32 child indices and u64 completion counts.
///
/// Putting the weight first preserves the native layout used before binary embedding.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct WideNode {
    pub weight: u64,
    pub zero: u32,
    pub one: u32,
}

/// A compiled decision prefix and its preceding completion count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixJump {
    pub edge: u32,
    pub rank: u64,
}

/// The lossless widths used for both binary and native decision records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum NodeKind {
    Small = 1,
    Medium = 2,
    Wide = 3,
}

/// Selects the smallest records that can represent the graph.
///
/// The total board count provides a conservative bound on zero-branch weights.
pub(crate) const fn storage_kind(len: usize, count: u64) -> NodeKind {
    if len <= u16::MAX as usize + 1 && count <= u16::MAX as u64 {
        NodeKind::Small
    } else if len <= u16::MAX as usize + 1 && count <= u32::MAX as u64 {
        NodeKind::Medium
    } else {
        NodeKind::Wide
    }
}

/// Returns one level per node for carriers whose graph can skip variables.
pub(crate) const fn level_entries(cols: usize, nodes: usize) -> usize {
    if occupancy_modulus(cols) == 1 {
        nodes
    } else {
        0
    }
}

/// Returns the prefix table size for carriers with a parity-constrained bit code.
pub(crate) const fn prefix_entries(cols: usize, rows: usize) -> usize {
    let cells = cols * rows;
    if occupancy_modulus(cols) > 1 && cells >= PREFIX_BITS && cells <= u64::BITS as usize {
        PREFIX_ENTRIES
    } else {
        0
    }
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
    pub max_holes: u16,
    prefix_count: u16,
    level_count: u32,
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
            level_count: self.level_count.to_le(),
            ..self
        }
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct PrefixRecord {
    edge: [u8; 4],
    rank: [u8; 8],
}

/// A decoded decision record, widened to fit every node kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryNode {
    pub zero: u32,
    pub one: u32,
    pub weight: u64,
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

impl NodeKind {
    const fn record_bytes(self) -> usize {
        match self {
            Self::Small => size_of::<SmallNode>(),
            Self::Medium => size_of::<MediumNode>(),
            Self::Wide => size_of::<WideNode>(),
        }
    }
}

// Node integers use the same byte positions as their native records.
macro_rules! node_endianness {
    ($node:ident) => {
        $node.zero = $node.zero.to_le();
        $node.one = $node.one.to_le();
        $node.weight = $node.weight.to_le();
    };
}

macro_rules! native_nodes {
    ($name:ident, $record:ty) => {
        pub(crate) const fn $name<const N: usize>(self) -> [$record; N] {
            let bytes = if N == 0 { &[] } else { self.nodes };
            let mut nodes: [$record; N] = native_array::<N, { size_of::<$record>() }, _>(bytes);

            if cfg!(target_endian = "big") {
                let mut index = 0;
                while index < N {
                    let node = &mut nodes[index];
                    node_endianness!(node);
                    index += 1;
                }
            }
            nodes
        }
    };
}

/// Read-only view of a binary table. Parsing checks layout and header bounds.
/// Inspecting records is safe even when their graph values are inconsistent.
#[derive(Clone, Copy, Debug, Getters)]
pub struct BinaryTable<'a> {
    /// Returns the configuration and graph metadata.
    #[getter(copy)]
    header: TableHeader,
    node_kind: NodeKind,
    nodes: &'a [u8],
    levels: &'a [[u8; LEVEL_BYTES]],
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
        let node_kind = storage_kind(node_count, header.board_count);
        let cols = header.cols as usize;
        let rows = header.rows as usize;
        if cols == 0
            || cols > MAX_COLS
            || rows < MIN_ROWS
            || rows > MAX_SYMBOLIC_ROWS
            || header.max_holes as usize > maximum_holes(cols, rows)
            || node_count < TERMINAL_NODE_COUNT
            || header.root as usize >= node_count
            || header.board_count == 0
            || header.node_kind != node_kind as u8
        {
            return Err(ParseError::InvalidHeader);
        }

        let level_count = header.level_count as usize;
        let prefix_count = header.prefix_count as usize;
        let node_width = node_kind.record_bytes();
        if level_count != level_entries(cols, node_count)
            || prefix_count != prefix_entries(cols, rows)
            || node_count > payload.len() / node_width
        {
            return Err(ParseError::InvalidSections);
        }
        let (nodes, remaining) = payload.split_at(node_count * node_width);
        if level_count > remaining.len() / LEVEL_BYTES {
            return Err(ParseError::InvalidSections);
        }
        let (level_bytes, prefix_bytes) = remaining.split_at(level_count * LEVEL_BYTES);
        let (levels, _) = level_bytes.as_chunks::<LEVEL_BYTES>();
        let (prefix, trailing) = prefix_bytes.as_chunks::<PREFIX_BYTES>();
        if prefix.len() != prefix_count || !trailing.is_empty() {
            return Err(ParseError::InvalidSections);
        }

        Ok(Self {
            header,
            node_kind,
            nodes,
            levels,
            prefix,
        })
    }

    /// Returns the number of decision records, including both terminals.
    pub const fn node_count(&self) -> usize {
        self.header.node_count as usize
    }

    /// Decodes one decision record.
    pub fn node(self, index: usize) -> Option<BinaryNode> {
        let offset = index.checked_mul(self.node_kind.record_bytes())?;
        let bytes = self.nodes.get(offset..)?;

        macro_rules! decode {
            ($record:ty) => {{
                let mut node: $record =
                    bytemuck::must_cast(*bytes.first_chunk::<{ size_of::<$record>() }>()?);
                node_endianness!(node);
                BinaryNode {
                    zero: node.zero.into(),
                    one: node.one.into(),
                    weight: node.weight.into(),
                }
            }};
        }

        Some(match self.node_kind {
            NodeKind::Small => decode!(SmallNode),
            NodeKind::Medium => decode!(MediumNode),
            NodeKind::Wide => decode!(WideNode),
        })
    }

    /// Reads the variable index stored for a node when the graph can skip decisions.
    pub const fn level(self, index: usize) -> Option<u16> {
        if index < self.levels.len() {
            Some(u16::from_le_bytes(self.levels[index]))
        } else {
            None
        }
    }

    /// Decodes an accelerator entry indexed by the leading board bits.
    pub const fn prefix_jump(self, index: usize) -> Option<PrefixJump> {
        if index < self.prefix.len() {
            Some(decode_prefix(self.prefix[index]))
        } else {
            None
        }
    }

    pub(crate) const fn node_count_for(self, kind: NodeKind) -> usize {
        if self.node_kind as u8 == kind as u8 {
            self.node_count()
        } else {
            0
        }
    }

    pub(crate) const fn level_count(self) -> usize {
        self.levels.len()
    }

    pub(crate) const fn prefix_count(self) -> usize {
        self.prefix.len()
    }

    native_nodes!(small_nodes, SmallNode);
    native_nodes!(medium_nodes, MediumNode);
    native_nodes!(wide_nodes, WideNode);

    /// Materializes the native decision levels during constant evaluation.
    pub(crate) const fn levels<const N: usize>(self) -> [u16; N] {
        let mut levels: [u16; N] = native_array::<N, LEVEL_BYTES, _>(self.levels.as_flattened());
        if cfg!(target_endian = "big") {
            let mut index = 0;
            while index < N {
                levels[index] = u16::from_le(levels[index]);
                index += 1;
            }
        }
        levels
    }

    /// Materializes the native prefix accelerator during constant evaluation.
    pub(crate) const fn prefix_jumps<const N: usize>(self) -> [PrefixJump; N] {
        let mut prefix = [PrefixJump { edge: 0, rank: 0 }; N];
        let mut index = 0;
        while index < N {
            prefix[index] = decode_prefix(self.prefix[index]);
            index += 1;
        }
        prefix
    }
}

#[allow(
    clippy::panic,
    reason = "Invalid embedded records must fail constant evaluation"
)]
const fn native_array<const N: usize, const W: usize, T: Pod>(bytes: &[u8]) -> [T; N] {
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
        edge: u32::from_le_bytes(record.edge),
        rank: u64::from_le_bytes(record.rank),
    }
}

/// Follows the first `PREFIX_BITS` decisions for every leading bit pattern.
///
/// Each entry holds the node reached and the rank accumulated on the way, so encoding
/// can replace its first `PREFIX_BITS` steps with one lookup.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "only the build script writes tables")
)]
pub(crate) fn prefix_jumps(nodes: &[Node], root: u32) -> [PrefixJump; PREFIX_ENTRIES] {
    std::array::from_fn(|pattern| {
        let mut edge = root;
        let mut rank = 0;
        for bit in (0..PREFIX_BITS).rev() {
            if edge == 0 {
                break;
            }
            let node = nodes[edge as usize];
            if pattern & (1 << bit) == 0 {
                edge = node.zero;
            } else {
                rank += node.zero_count;
                edge = node.one;
            }
        }
        PrefixJump { edge, rank }
    })
}

/// Serializes a decision graph in the layout documented at the top of this module.
///
/// # Panics
///
/// Panics if a node field does not fit the record width selected for the graph, which
/// would mean a child index or branch count exceeds the node or board count.
#[allow(dead_code, reason = "only the build script writes tables")]
pub(crate) fn encode(
    cols: u8,
    rows: u8,
    max_holes: u16,
    root: u32,
    board_count: u64,
    nodes: &[Node],
) -> Result<Vec<u8>, ParseError> {
    let node_kind = storage_kind(nodes.len(), board_count);
    let level_count = level_entries(usize::from(cols), nodes.len());
    let prefix_count = prefix_entries(usize::from(cols), usize::from(rows));

    let header = TableHeader {
        magic: MAGIC,
        version: VERSION,
        cols,
        rows,
        node_kind: node_kind as u8,
        root,
        node_count: u32::try_from(nodes.len()).map_err(|_| ParseError::InvalidHeader)?,
        board_count,
        max_holes,
        prefix_count: u16::try_from(prefix_count).map_err(|_| ParseError::InvalidSections)?,
        level_count: u32::try_from(level_count).map_err(|_| ParseError::InvalidSections)?,
    };

    let mut bytes = Vec::with_capacity(
        HEADER_BYTES
            + nodes.len() * node_kind.record_bytes()
            + level_count * LEVEL_BYTES
            + prefix_count * PREFIX_BYTES,
    );
    bytes.extend_from_slice(bytemuck::bytes_of(&header.swap_on_big_endian()));

    macro_rules! append_nodes {
        ($record:ident) => {
            for node in nodes {
                let mut packed = $record {
                    zero: node.zero.try_into().expect("child index fits the record"),
                    one: node.one.try_into().expect("child index fits the record"),
                    weight: node
                        .zero_count
                        .try_into()
                        .expect("branch count fits the record"),
                };
                node_endianness!(packed);
                bytes.extend_from_slice(bytemuck::bytes_of(&packed));
            }
        };
    }
    match node_kind {
        NodeKind::Small => append_nodes!(SmallNode),
        NodeKind::Medium => append_nodes!(MediumNode),
        NodeKind::Wide => append_nodes!(WideNode),
    }
    if level_count != 0 {
        for node in nodes {
            bytes.extend_from_slice(&node.var.to_le_bytes());
        }
    }
    if prefix_count != 0 {
        for jump in prefix_jumps(nodes, root) {
            let record = PrefixRecord {
                edge: jump.edge.to_le_bytes(),
                rank: jump.rank.to_le_bytes(),
            };
            bytes.extend_from_slice(bytemuck::bytes_of(&record));
        }
    }

    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::{
        BinaryNode, BinaryTable, HEADER_BYTES, MediumNode, NodeKind, ParseError, SmallNode,
        VERSION, WideNode, storage_kind,
    };
    use crate::embedded_tables::supported::{
        c5_r4_h1::BYTES as SMALL, c10_r4_h2::BYTES as MEDIUM, c10_r20_h0::BYTES as WIDE,
    };

    #[test]
    fn reads_a_medium_table_with_prefixes_from_unaligned_bytes() {
        let mut padded = vec![0];
        padded.extend_from_slice(MEDIUM);
        let table = BinaryTable::parse(&padded[1..]).expect("open little-endian table");
        let header = table.header();

        assert_eq!(header.cols, 10);
        assert_eq!(header.rows, 4);
        assert_eq!(header.max_holes, 2);
        assert_eq!(header.board_count, 392_054_014);
        assert!(table.node(header.root as usize).is_some());
        assert!(table.node(table.node_count()).is_none());
        assert!(table.node(usize::MAX).is_none());
        assert!(table.level(header.root as usize).is_none());
        assert!(table.prefix_jump(255).is_some());
        assert!(table.prefix_jump(256).is_none());
    }

    #[test]
    fn reads_small_and_wide_nodes_and_optional_levels() {
        let small = BinaryTable::parse(SMALL).expect("open small table");
        let root = small.header().root as usize;
        assert_eq!(
            small.node(root),
            Some(BinaryNode {
                zero: 391,
                one: 407,
                weight: 11_666
            })
        );
        assert_eq!(small.level(root), Some(0));
        assert_eq!(small.level(small.node_count()), None);
        assert_eq!(small.prefix_jump(0), None);

        let wide = BinaryTable::parse(WIDE).expect("open wide table");
        let root = wide.header().root as usize;
        assert_eq!(
            wide.node(root),
            Some(BinaryNode {
                zero: 1340,
                one: 1342,
                weight: 3_078_800_465_810
            })
        );
        assert_eq!(wide.level(root), None);
        assert_eq!(wide.prefix_jump(0), None);
    }

    #[test]
    fn rejects_malformed_layout() {
        for length in [0, HEADER_BYTES - 1, HEADER_BYTES, MEDIUM.len() - 1] {
            assert!(BinaryTable::parse(&MEDIUM[..length]).is_err());
        }
        let mut bytes = MEDIUM.to_vec();
        bytes.push(0);
        assert_eq!(
            BinaryTable::parse(&bytes).expect_err("reject trailing bytes"),
            ParseError::InvalidSections
        );
        bytes.pop();

        for (offset, value, error) in [
            (0, b'X', ParseError::InvalidHeader),
            (4, VERSION.wrapping_add(1), ParseError::UnsupportedVersion),
            (5, 0, ParseError::InvalidHeader),
            (7, 0, ParseError::InvalidHeader),
            (26, 1, ParseError::InvalidSections),
            (28, 1, ParseError::InvalidSections),
        ] {
            bytes[offset] = value;
            assert_eq!(
                BinaryTable::parse(&bytes).expect_err("reject malformed header"),
                error
            );
            bytes[offset] = MEDIUM[offset];
        }
        bytes[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            BinaryTable::parse(&bytes).expect_err("reject invalid root"),
            ParseError::InvalidHeader
        );
    }

    #[test]
    fn packed_children_and_weights_are_selected_without_narrowing_loss() {
        assert_eq!(size_of::<SmallNode>(), 6);
        assert_eq!(std::mem::size_of::<MediumNode>(), 8);
        assert_eq!(std::mem::align_of::<MediumNode>(), 8);
        assert_eq!(size_of::<WideNode>(), 16);
        assert_eq!(std::mem::offset_of!(WideNode, weight), 0);
        assert_eq!(storage_kind(65536, 65535), NodeKind::Small);
        assert_eq!(storage_kind(65536, 65536), NodeKind::Medium);
        assert_eq!(storage_kind(65536, u32::MAX as u64), NodeKind::Medium);
        assert_eq!(storage_kind(65536, u32::MAX as u64 + 1), NodeKind::Wide);
        assert_eq!(storage_kind(65537, 1), NodeKind::Wide);
    }
}
