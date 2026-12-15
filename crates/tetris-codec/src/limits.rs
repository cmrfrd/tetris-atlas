//! Facts about boards that both the library and the table generator rely on.

/// Largest height cap, and largest game height a codec accepts.
///
/// The engine's 32-bit columns need room above the board for a whole piece.
pub(crate) const MAX_ROWS: usize = 28;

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
