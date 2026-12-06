//! Lossless record widths and traversal accelerators shared by both construction paths.

use crate::construction::{Node, occupancy_modulus};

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

/// Packs nodes whose children and completion counts fit in u16.
#[allow(
    clippy::cast_possible_truncation,
    reason = "Each record is asserted to fit its u16 children and completion count before narrowing."
)]
pub(crate) const fn small<const N: usize>(nodes: &[Node]) -> [SmallNode; N] {
    let mut out = [SmallNode {
        zero: 0,
        one: 0,
        weight: 0,
    }; N];

    // Retain only the live records in the selected runtime representation.
    let mut i = 0;
    while i < N {
        let n = nodes[i];
        assert!(
            n.zero <= u16::MAX as u32
                && n.one <= u16::MAX as u32
                && n.zero_count <= u16::MAX as u64
        );
        out[i] = SmallNode {
            zero: n.zero as u16,
            one: n.one as u16,
            weight: n.zero_count as u16,
        };
        i += 1;
    }

    out
}

/// Packs u16 children with u32 completion counts.
#[allow(
    clippy::cast_possible_truncation,
    reason = "Each record is asserted to fit its u16 children and u32 completion count before narrowing."
)]
pub(crate) const fn medium<const N: usize>(nodes: &[Node]) -> [MediumNode; N] {
    let mut out = [MediumNode {
        zero: 0,
        one: 0,
        weight: 0,
    }; N];

    // Retain only the live records in the selected runtime representation.
    let mut i = 0;
    while i < N {
        let n = nodes[i];
        assert!(
            n.zero <= u16::MAX as u32
                && n.one <= u16::MAX as u32
                && n.zero_count <= u32::MAX as u64
        );
        out[i] = MediumNode {
            zero: n.zero as u16,
            one: n.one as u16,
            weight: n.zero_count as u32,
        };
        i += 1;
    }

    out
}

/// Packs u32 children with u64 completion counts.
pub(crate) const fn wide<const N: usize>(nodes: &[Node]) -> [WideNode; N] {
    let mut out = [WideNode {
        zero: 0,
        one: 0,
        weight: 0,
    }; N];

    // Retain only the live records in the selected runtime representation.
    let mut i = 0;
    while i < N {
        let n = nodes[i];
        out[i] = WideNode {
            zero: n.zero,
            one: n.one,
            weight: n.zero_count,
        };
        i += 1;
    }

    out
}

/// Extracts decision levels for diagrams with skipped variables.
pub(crate) const fn levels<const N: usize>(nodes: &[Node]) -> [u16; N] {
    let mut out = [0; N];

    // Preserve variable positions for traversal across skipped decisions.
    let mut i = 0;
    while i < N {
        out[i] = nodes[i].var;
        i += 1;
    }

    out
}

/// Builds prefix jumps from the first `PREFIX_BITS` significant board decisions.
pub(crate) const fn prefix<const N: usize>(nodes: &[Node], root: u32) -> [PrefixJump; N] {
    let mut out = [PrefixJump { edge: 0, rank: 0 }; N];
    let mut index = 0;

    // Precompute the destination and accumulated rank for each leading bit pattern.
    while index < N {
        let mut edge = root;
        let mut rank = 0;
        let mut bit = PREFIX_BITS;
        while bit > 0 && edge != 0 {
            bit -= 1;
            assert!(edge > 1);
            let node = nodes[edge as usize];
            if index & (1 << bit) == 0 {
                edge = node.zero;
            } else {
                rank += node.zero_count;
                edge = node.one;
            }
        }
        out[index] = PrefixJump { edge, rank };
        index += 1;
    }

    out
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
