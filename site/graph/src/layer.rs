//! Shared layout of a breadth-first layer in the atlas/1 archive.
use crate::policy::{BAG_SIZE, COLUMNS};

pub const KEY_BYTES: usize = size_of::<u128>();
// A placement adds four cells and a clear removes ten. Only even residues occur.
pub const CELL_STEP: usize = 2;
pub const CELL_CLASSES: usize = COLUMNS / CELL_STEP;

/// Each row has a physical key followed by one byte per possible draw.
pub struct RowLayout {
    pub replies: usize,
    pub stride: usize,
}

impl RowLayout {
    pub const fn at_depth(depth: usize) -> Self {
        let replies = BAG_SIZE - depth % BAG_SIZE;
        Self {
            replies,
            stride: KEY_BYTES + replies,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_widths_restart_at_every_refill() {
        for start in [0, 7, 35, 56] {
            let rows = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| RowLayout::at_depth(start + i));
            assert_eq!(rows.each_ref().map(|r| r.replies), [7, 6, 5, 4, 3, 2, 1, 7]);
            assert_eq!(rows.map(|r| r.stride), [23, 22, 21, 20, 19, 18, 17, 23]);
        }
    }
}
