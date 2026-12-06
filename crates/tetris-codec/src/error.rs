//! The error type shared by encoding, decoding and ID conversion.

use std::fmt;

/// Reports invalid codec configurations, malformed boards and out-of-range IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The codec height cap does not fit a supported game configuration.
    InvalidConfiguration,
    /// The board extends above the codec height cap.
    HeightExceeded,
    /// A supplied row contains cells outside the configured columns.
    InvalidRowMask,
    /// An empty row lies below an occupied row.
    EmptyInternalRow,
    /// The board contains a full row that should have been cleared.
    FullRow,
    /// The occupied cell count violates the placement and line-clear modulus.
    OccupancyResidue,
    /// The board exceeds the configured hole limit.
    TooManyHoles,
    /// The top row violates the capped-history support restriction.
    UnsupportedTopRun,
    /// The board violates another capped-history reachability restriction.
    ImpossibleBoard,
    /// The ID is outside the dense range for this codec.
    InvalidId,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidConfiguration => {
                "codec cap must be 2..=28 and fit a game with at most 28 rows"
            }
            Self::HeightExceeded => "board exceeds the codec height cap",
            Self::InvalidRowMask => "row has occupied cells outside C::COLS",
            Self::EmptyInternalRow => "board has an empty row below an occupied row",
            Self::FullRow => "board has an uncleared full row",
            Self::OccupancyResidue => "occupied cells violate the tetromino/line-clear residue",
            Self::TooManyHoles => "board exceeds the hole cap",
            Self::UnsupportedTopRun => "top row violates the capped-history support restriction",
            Self::ImpossibleBoard => "board violates the capped-history reachability restrictions",
            Self::InvalidId => "ID is outside the codec's dense range",
        })
    }
}

impl std::error::Error for Error {}
