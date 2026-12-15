//! Board geometry limits and the counting facts every part of the codec relies on.

/// Smallest board width.
pub(crate) const MIN_COLS: usize = 1;
/// Largest width whose canonical engine placement catalog fits in a byte.
pub(crate) const MAX_COLS: usize = 14;
/// Smallest height cap supported by the codec.
pub(crate) const MIN_ROWS: usize = 2;
/// Largest height cap, and largest game height a codec accepts.
///
/// The engine's 32-bit columns need room above the board for a whole piece.
pub(crate) const MAX_ROWS: usize = 28;

/// Maximum holes that can lie below the highest occupied cell of each column.
pub(crate) const fn maximum_holes(cols: usize, rows: usize) -> usize {
    cols * (rows - 1)
}

/// Returns `gcd(4, cols)`, the cell-count modulus preserved by play.
///
/// A tetromino adds four cells; each cleared line removes `cols` cells.
pub(crate) const fn occupancy_modulus(cols: usize) -> usize {
    if cols.is_multiple_of(4) {
        4
    } else if cols.is_multiple_of(2) {
        2
    } else {
        1
    }
}
