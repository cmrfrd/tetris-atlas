//! Decision-node records and the rules that select a table's optional sections.

use crate::limits::occupancy_modulus;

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
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct SmallNode {
    pub zero: u16,
    pub one: u16,
    pub weight: u16,
}

/// Decision record with u16 children and u32 completion counts.
///
/// The binary medium format uses this field order and little-endian integers.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(8))]
pub(crate) struct MediumNode {
    pub weight: u32,
    pub zero: u16,
    pub one: u16,
}

/// Decision record with u32 child indices and u64 completion counts.
///
/// Putting the weight first preserves the native layout used before binary embedding.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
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
pub(crate) const fn level_count(cols: usize, nodes: usize) -> usize {
    if occupancy_modulus(cols) == 1 {
        nodes
    } else {
        0
    }
}

/// Returns the prefix table size for carriers with a parity-constrained bit code.
pub(crate) const fn prefix_count(cols: usize, rows: usize) -> usize {
    let cells = cols * rows;
    if occupancy_modulus(cols) > 1 && cells >= PREFIX_BITS && cells <= u64::BITS as usize {
        PREFIX_ENTRIES
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::{MediumNode, NodeKind, SmallNode, WideNode, storage_kind};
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
