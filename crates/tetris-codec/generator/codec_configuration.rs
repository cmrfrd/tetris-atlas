//! The codec configurations this crate supports.
//!
//! [`SUPPORTED_CONFIGURATIONS`] is the single list. The build script generates one
//! embedded table per entry, and a codec exists for exactly those entries. To support
//! another combination of width, height cap and hole cap, add it here.

use crate::limits::{MAX_COLS, MAX_SYMBOLIC_ROWS, MIN_ROWS, maximum_holes};
use std::fmt;

/// One supported configuration: board width, height cap and hole cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CodecConfiguration {
    pub cols: usize,
    pub rows: usize,
    pub max_holes: usize,
}

impl CodecConfiguration {
    pub(crate) const fn new(cols: usize, rows: usize, max_holes: usize) -> Self {
        Self {
            cols,
            rows,
            max_holes,
        }
    }

    /// Checks the limits every entry of the list must respect.
    ///
    /// # Panics
    ///
    /// Panics if the width, height cap or hole cap is outside what the codec can represent.
    pub(crate) fn assert_within_limits(self) {
        assert!(
            (1..=MAX_COLS).contains(&self.cols),
            "{self}: width must be 1..={MAX_COLS}"
        );
        assert!(
            (MIN_ROWS..=MAX_SYMBOLIC_ROWS).contains(&self.rows),
            "{self}: height cap must be {MIN_ROWS}..={MAX_SYMBOLIC_ROWS}"
        );
        assert!(
            self.max_holes <= maximum_holes(self.cols, self.rows),
            "{self}: hole cap exceeds what the board can hold"
        );
    }
}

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
    // Tall and wide boards: skipped cells, every ID integer width and the size limits.
    config(1, 28, 0),
    config(1, 29, 0),
    config(1, 30, 0),
    config(1, 31, 0),
    config(9, 20, 0),
    config(14, 10, 0),
];

#[cfg(test)]
mod tests {
    use super::SUPPORTED_CONFIGURATIONS;
    use std::collections::HashSet;

    #[test]
    fn supported_configurations_are_distinct_and_within_limits() {
        let mut seen = HashSet::new();
        for &configuration in SUPPORTED_CONFIGURATIONS {
            configuration.assert_within_limits();
            assert!(
                seen.insert(configuration),
                "{configuration} is listed twice"
            );
        }
    }
}
