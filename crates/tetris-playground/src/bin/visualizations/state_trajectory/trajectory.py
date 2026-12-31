"""Read the Rust recorder's format and project board features for all four views."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

TRAJECTORY_FILE = Path("artifacts/data/state_trajectory.bin")
NCOLS, NROWS = 10, 20
FEATURE_BATCH = 4096
SMOOTH_WINDOW = 50
# main.rs writes board and cell_count before the move, height and lines after it.
# Each column runs from its bottom to its top. There is no header or alignment.
RECORD = np.dtype(
    [
        ("board", "u1", (NCOLS, NROWS)),
        ("piece", "u1"),
        ("placement", "u1"),
        ("height", "<u4"),
        ("lines_cleared", "<u4"),
        ("cumulative_lines", "<u4"),
        ("cell_count", "<u4"),
    ]
)


def read_trajectory(path: Path) -> np.ndarray:
    """Map complete records read-only. Never silently discard a truncated move."""
    count, partial = divmod(path.stat().st_size, RECORD.itemsize)
    if partial or not count:
        raise ValueError(f"{path} must contain whole {RECORD.itemsize}-byte records")
    return np.memmap(path, dtype=RECORD, mode="r", shape=(count,))


def board_features(columns: np.ndarray) -> np.ndarray:
    """Heights, holes, adjacent height changes, blockades, and two transition counts."""
    cols = columns.astype(np.float32, copy=False)
    heights = (cols * np.arange(1, NROWS + 1, dtype=np.float32)).max(axis=2)
    holes = heights - cols.sum(axis=2)
    bumps = np.abs(np.diff(heights, axis=1))
    # Each empty cell contributes the number of occupied cells above it.
    above = np.cumsum(cols[:, :, ::-1], axis=2)[:, :, ::-1]
    blockades = (above * (cols == 0)).sum(axis=2)
    # Both walls and the floor count as occupied. The ceiling is empty.
    horizontal = np.diff(cols, axis=1, prepend=np.float32(1), append=np.float32(1))
    vertical = np.diff(cols, axis=2, prepend=np.float32(1), append=np.float32(0))
    transitions = [
        np.count_nonzero(delta, axis=(1, 2))[:, None]
        for delta in (horizontal, vertical)
    ]
    return np.concatenate(
        [heights, holes, bumps, blockades, *transitions], axis=1, dtype=np.float32
    )


def extract_features(boards: np.ndarray, *, colvals: bool = False) -> np.ndarray:
    """Bound scratch memory independently of the number of recorded boards."""
    width = NCOLS if colvals else 4 * NCOLS + 1
    features = np.empty((len(boards), width), dtype=np.float32)
    powers = 1 << np.arange(NROWS, dtype=np.uint32)
    for start in range(0, len(boards), FEATURE_BATCH):
        batch = slice(start, start + FEATURE_BATCH)
        cols = boards[batch]
        if cols.max() > 1:
            raise ValueError("trajectory cells must be zero or one")
        features[batch] = cols @ powers if colvals else board_features(cols)
    if colvals:
        features /= np.maximum(1, features.max(axis=0))
    return features


@dataclass(frozen=True)
class Projection:
    coords: np.ndarray
    energy_share: np.ndarray
    norms: np.ndarray
    heights: np.ndarray
    cumulative_lines: np.ndarray


def project(
    records: np.ndarray, dimensions: int, *, colvals=False, temporal=False
) -> Projection:
    """Scale without centering and orient the axes toward larger feature norms.

    Percentages are shares of uncentered squared magnitude. The full feature
    vector includes wall and floor transitions even for an empty board.
    """
    if dimensions not in (2, 3) or len(records) < dimensions:
        raise ValueError(
            f"need at least {dimensions} records for a 2D or 3D projection"
        )
    features = extract_features(records["board"], colvals=colvals)
    norms = np.linalg.norm(features, axis=1)
    coords, energy = oriented_pca(features, dimensions, norms, temporal=temporal)
    return Projection(
        coords,
        energy,
        norms,
        records["height"].astype(np.float32),
        records["cumulative_lines"].copy(),
    )


def oriented_pca(features, dimensions, norms, *, temporal):
    """Project the feature matrix in place. Norms refer to the unscaled features."""
    if not np.ptp(features, axis=0).any():
        # Identical rows have at most one nonzero singular value. Avoid assigning
        # arbitrary signs or computing correlations for constant axes.
        coords = np.zeros((len(features), dimensions), dtype=np.float32)
        coords[:, 0] = norms
        energy = np.zeros(dimensions, dtype=np.float32)
        energy[0] = float(norms[0] != 0)
        return coords, energy
    stds = features.std(axis=0)
    stds[stds == 0] = 1
    features /= stds
    if temporal:
        # Only temporal smoothing requires SciPy.
        from scipy.ndimage import uniform_filter1d

        features = uniform_filter1d(features, size=SMOOTH_WINDOW, axis=0)

    _, singular, axes = np.linalg.svd(features, full_matrices=False)
    coords = features @ axes[:dimensions].T
    energy = singular**2
    if energy.any():
        energy /= energy.sum()
    if np.ptp(norms):
        for axis in coords.T:
            if np.ptp(axis) and np.corrcoef(axis, norms)[0, 1] < 0:
                axis *= -1
    return coords, energy[:dimensions]


def load_projection(dimensions: int, *, colvals=False, temporal=False) -> Projection:
    """Load the standard workspace recording for a command-line visualization."""
    try:
        records = read_trajectory(TRAJECTORY_FILE)
        print(f"Loaded {len(records):,} steps from {TRAJECTORY_FILE}")
        projection = project(records, dimensions, colvals=colvals, temporal=temporal)
    except FileNotFoundError as error:
        raise SystemExit(
            f"Trajectory file not found at {TRAJECTORY_FILE}. Run "
            "cargo run --release -p tetris-playground --bin tetris_state_trajectory first."
        ) from error
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(
        "Uncentered PCA",
        ", ".join(f"PC{k}={v:.3f}" for k, v in enumerate(projection.energy_share, 1)),
    )
    return projection
