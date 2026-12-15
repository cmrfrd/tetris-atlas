//! The codec configurations this crate supports.
//!
//! [`SUPPORTED_CONFIGURATIONS`] is the single list. The build script generates one
//! embedded table per entry, and a codec exists for exactly those entries. To support
//! another combination of width, height cap and hole cap, add it here.

use const_format::formatcp;
use std::fmt;

/// Smallest board width.
pub(crate) const MIN_COLS: usize = 1;
/// Largest width whose canonical engine placement catalog fits in a byte.
pub(crate) const MAX_COLS: usize = 14;
/// Smallest height cap.
pub(crate) const MIN_ROWS: usize = 2;
/// Largest height cap.
///
/// The engine's 32-bit columns need room above the board for the tallest piece, and the
/// engine refuses to place a piece on a taller board.
pub(crate) const MAX_ROWS: usize = 28;

/// Most holes a board can have: every cell below the top cell of every column.
pub(crate) const fn maximum_holes(cols: usize, rows: usize) -> usize {
    cols * (rows - 1)
}

/// One supported configuration: board width, height cap and hole cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CodecConfiguration {
    pub cols: usize,
    pub rows: usize,
    pub max_holes: usize,
}

impl CodecConfiguration {
    /// Creates a configuration within the limits the codec can represent.
    ///
    /// [`SUPPORTED_CONFIGURATIONS`] is a constant, so its entries are checked while the
    /// list is compiled: an entry outside the limits stops compilation at its line.
    ///
    /// # Panics
    ///
    /// Panics if the width, height cap or hole cap is outside the limits.
    pub(crate) const fn new(cols: usize, rows: usize, max_holes: usize) -> Self {
        assert!(
            cols >= MIN_COLS && cols <= MAX_COLS,
            "{}",
            formatcp!("codec configuration: width must be {MIN_COLS}..={MAX_COLS} columns")
        );
        assert!(
            rows >= MIN_ROWS && rows <= MAX_ROWS,
            "{}",
            formatcp!("codec configuration: height cap must be {MIN_ROWS}..={MAX_ROWS} rows")
        );
        assert!(
            max_holes <= maximum_holes(cols, rows),
            "codec configuration: hole cap exceeds the most holes its board can hold"
        );

        Self {
            cols,
            rows,
            max_holes,
        }
    }

    const fn equals(self, other: Self) -> bool {
        self.cols == other.cols && self.rows == other.rows && self.max_holes == other.max_holes
    }
}

/// Returns whether a list names the same configuration twice.
const fn has_duplicates(configurations: &[CodecConfiguration]) -> bool {
    let mut first = 0;
    while first < configurations.len() {
        let mut second = first + 1;
        while second < configurations.len() {
            if configurations[first].equals(configurations[second]) {
                return true;
            }
            second += 1;
        }
        first += 1;
    }
    false
}

const _: () = assert!(
    !has_duplicates(SUPPORTED_CONFIGURATIONS),
    "SUPPORTED_CONFIGURATIONS lists a configuration twice"
);

/// Formats as `cols-rows-holes`, the stem of the configuration's table file.
impl fmt::Display for CodecConfiguration {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}-{}-{}", self.cols, self.rows, self.max_holes)
    }
}

const fn config(cols: usize, rows: usize, max_holes: usize) -> CodecConfiguration {
    CodecConfiguration::new(cols, rows, max_holes)
}

/// Every supported configuration, as `config(columns, height cap, hole cap)`.
pub(crate) const SUPPORTED_CONFIGURATIONS: &[CodecConfiguration] = &[
    // Standard ten-column boards: the configurations used for research and benchmarks.
    config(10, 2, 0),
    config(10, 2, 1),
    config(10, 2, 2),
    config(10, 2, 4),
    config(10, 4, 0),
    config(10, 4, 1),
    config(10, 4, 2),
    config(10, 4, 3),
    config(10, 4, 4),
    config(10, 5, 0),
    config(10, 5, 1),
    config(10, 5, 2),
    config(10, 5, 3),
    config(10, 5, 4),
    config(10, 6, 0),
    config(10, 6, 1),
    config(10, 6, 2),
    config(10, 6, 3),
    config(10, 6, 4),
    config(10, 20, 0),
    // Narrow boards: small enough to compare every board with an independent oracle.
    config(1, 2, 0),
    config(1, 3, 2),
    config(2, 3, 1),
    config(3, 2, 2),
    config(3, 3, 2),
    config(4, 2, 1),
    config(4, 3, 2),
    config(4, 4, 0),
    config(5, 2, 1),
    config(5, 2, 4),
    config(5, 3, 0),
    config(5, 3, 1),
    config(5, 3, 2),
    config(5, 3, 3),
    config(5, 3, 4),
    config(5, 4, 1),
    config(6, 2, 1),
    config(6, 3, 2),
    config(6, 4, 1),
    config(6, 4, 2),
    config(6, 4, 3),
    config(6, 4, 4),
    config(7, 3, 1),
    config(7, 7, 1),
    // Tall and wide boards: skipped cells, both table record widths and the size limits.
    config(1, 28, 0),
    config(9, 20, 0),
    config(14, 10, 0),
];

#[cfg(test)]
mod tests {
    use super::{CodecConfiguration, has_duplicates};
    use super::{MAX_COLS, MAX_ROWS, MIN_ROWS, maximum_holes};

    // The same checks stop compilation when they fail for an entry of the list.
    // Called at run time here, they panic with the same messages.

    #[test]
    #[should_panic(expected = "width must be")]
    fn a_board_wider_than_the_limit_is_rejected() {
        let _ = CodecConfiguration::new(MAX_COLS + 1, MIN_ROWS, 0);
    }

    #[test]
    #[should_panic(expected = "height cap must be")]
    fn a_height_cap_below_the_limit_is_rejected() {
        let _ = CodecConfiguration::new(MAX_COLS, MIN_ROWS - 1, 0);
    }

    #[test]
    #[should_panic(expected = "height cap must be")]
    fn a_height_cap_above_the_limit_is_rejected() {
        let _ = CodecConfiguration::new(MAX_COLS, MAX_ROWS + 1, 0);
    }

    #[test]
    #[should_panic(expected = "hole cap exceeds")]
    fn a_hole_cap_the_board_cannot_hold_is_rejected() {
        let _ = CodecConfiguration::new(MAX_COLS, MIN_ROWS, maximum_holes(MAX_COLS, MIN_ROWS) + 1);
    }

    #[test]
    fn limit_messages_state_the_current_limits() {
        let outcome =
            std::panic::catch_unwind(|| CodecConfiguration::new(MAX_COLS + 1, MIN_ROWS, 0));
        let payload = outcome.expect_err("a board wider than the limit is rejected");
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .expect("the panic carries a message");
        assert!(
            message.contains(&format!("..={MAX_COLS} columns")),
            "{message}"
        );
    }

    #[test]
    fn duplicate_entries_are_detected() {
        let first = CodecConfiguration::new(MAX_COLS, MIN_ROWS, 0);
        let second = CodecConfiguration::new(MAX_COLS, MAX_ROWS, 0);
        assert!(!has_duplicates(&[first, second]));
        assert!(has_duplicates(&[first, second, first]));
    }
}
