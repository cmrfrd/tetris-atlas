# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "matplotlib",
# ]
# ///
"""
PCA visualization of a Tetris game state trajectory.

Reads the binary trajectory file produced by the tetris_state_trajectory binary,
runs PCA on all board states to reduce them to 2D, then plots the trajectory
as a colored path through the latent space.

Usage:
    uv run crates/tetris-playground/src/bin/visualizations/state_trajectory/plot_trajectory.py
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from trajectory import load_projection


def main():
    projection = load_projection(2)
    energy_share = projection.energy_share
    coords, norms = projection.coords, projection.norms
    heights, cumulative_lines = projection.heights, projection.cumulative_lines
    n = len(coords)

    # Build line segments for colored trajectory
    points = coords.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    t = np.linspace(0, 1, n - 1)

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # --- Top-left: trajectory colored by time ---
    ax = axes[0, 0]
    lc = LineCollection(segments, cmap="viridis", norm=plt.Normalize(0, 1))
    lc.set_array(t)
    lc.set_linewidth(0.3)
    ax.add_collection(lc)
    ax.scatter(*coords[0], c="lime", s=120, zorder=5, edgecolors="black", label="Start")
    ax.scatter(*coords[-1], c="red", s=120, zorder=5, edgecolors="black", label="End")
    ax.set_xlim(coords[:, 0].min() - 1, coords[:, 0].max() + 1)
    ax.set_ylim(coords[:, 1].min() - 1, coords[:, 1].max() + 1)
    ax.set_xlabel(f"PC1 ({energy_share[0]:.1%})")
    ax.set_ylabel(f"PC2 ({energy_share[1]:.1%})")
    ax.set_title(f"Trajectory colored by time ({n:,} steps)")
    ax.legend(loc="upper right")
    fig.colorbar(lc, ax=ax, label="Game progress (0=start, 1=end)")

    # --- Top-right: density heatmap colored by height ---
    ax2 = axes[0, 1]
    hb = ax2.hexbin(
        coords[:, 0],
        coords[:, 1],
        C=heights,
        reduce_C_function=np.mean,
        gridsize=60,
        cmap="hot",
        mincnt=1,
    )
    ax2.set_xlim(coords[:, 0].min() - 1, coords[:, 0].max() + 1)
    ax2.set_ylim(coords[:, 1].min() - 1, coords[:, 1].max() + 1)
    ax2.set_xlabel(f"PC1 ({energy_share[0]:.1%})")
    ax2.set_ylabel(f"PC2 ({energy_share[1]:.1%})")
    ax2.set_title("Mean board height (hexbin)")
    fig.colorbar(hb, ax=ax2, label="Mean height")

    # --- Bottom-left: time series of height + cumulative lines ---
    ax3 = axes[1, 0]
    steps = np.arange(n)
    ax3.plot(steps, heights, linewidth=0.4, alpha=0.7, label="Height", color="tab:blue")
    ax3_twin = ax3.twinx()
    ax3_twin.plot(
        steps,
        cumulative_lines,
        linewidth=0.8,
        alpha=0.9,
        label="Cumulative lines",
        color="tab:orange",
    )
    ax3.set_xlabel("Step")
    ax3.set_ylabel("Board height", color="tab:blue")
    ax3_twin.set_ylabel("Cumulative lines cleared", color="tab:orange")
    ax3.set_title("Height and lines over time")
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    # --- Bottom-right: density heatmap colored by feature norm ---
    ax4 = axes[1, 1]
    hb2 = ax4.hexbin(
        coords[:, 0],
        coords[:, 1],
        C=norms,
        reduce_C_function=np.mean,
        gridsize=60,
        cmap="inferno",
        mincnt=1,
    )
    ax4.set_xlim(coords[:, 0].min() - 1, coords[:, 0].max() + 1)
    ax4.set_ylim(coords[:, 1].min() - 1, coords[:, 1].max() + 1)
    ax4.set_xlabel(f"PC1 ({energy_share[0]:.1%})")
    ax4.set_ylabel(f"PC2 ({energy_share[1]:.1%})")
    ax4.set_title("Mean feature norm (hexbin)")
    fig.colorbar(hb2, ax=ax4, label="Mean ‖features‖")

    plt.tight_layout()

    out_path = "artifacts/data/state_trajectory_pca.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved plot to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
