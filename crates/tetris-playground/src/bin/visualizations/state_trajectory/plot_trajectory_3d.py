# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "plotly",
# ]
# ///
"""
Interactive 3D PCA visualization of a Tetris game state trajectory.

Projects 41 board features after scaling by standard deviation without centering.

Rendered with Plotly (WebGL). Pass --no-show to write the file without opening a browser.

Reads the binary trajectory file produced by the tetris_state_trajectory binary.

Usage:
    uv run crates/tetris-playground/src/bin/visualizations/state_trajectory/plot_trajectory_3d.py
"""

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from trajectory import load_projection


def main():
    parser = argparse.ArgumentParser(description="Plot the recorded trajectory in 3D")
    parser.add_argument(
        "--no-show", action="store_true", help="Save without opening a browser"
    )
    args = parser.parse_args()
    projection = load_projection(3)
    energy_share = projection.energy_share
    coords, norms = projection.coords, projection.norms
    heights, cumulative_lines = projection.heights, projection.cumulative_lines
    n = len(coords)

    max_points = 50_000
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=int)
        coords_sub = coords[idx]
        norms_sub = norms[idx]
        heights_sub = heights[idx]
        cumlines_sub = cumulative_lines[idx]
        steps_sub = idx
        print(f"Subsampled to {max_points:,} points for WebGL")
    else:
        coords_sub = coords
        norms_sub = norms
        heights_sub = heights
        cumlines_sub = cumulative_lines
        steps_sub = np.arange(n)

    n_sub = len(coords_sub)
    t_sub = np.linspace(0, 1, n_sub)

    axis_labels = {
        "xaxis_title": f"PC1 ({energy_share[0]:.1%})",
        "yaxis_title": f"PC2 ({energy_share[1]:.1%})",
        "zaxis_title": f"PC3 ({energy_share[2]:.1%})",
    }

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scatter3d"}, {"type": "scatter3d"}]],
        subplot_titles=[
            f"Trajectory colored by time ({n:,} steps)",
            "States colored by ‖features‖",
        ],
    )

    # --- Left: trajectory line colored by time ---
    # Plotly doesn't support per-segment coloring on a single line trace,
    # so we use a scatter with mode="lines+markers" and very small markers
    # that carry the color, plus lines connecting them.
    # For clean results, use markers only (tiny) with connecting lines.
    hover_time = [
        f"step {s:,}<br>height {int(h)}<br>lines {int(cl):,}<br>norm {nm:.1f}"
        for s, h, cl, nm in zip(steps_sub, heights_sub, cumlines_sub, norms_sub)
    ]

    fig.add_trace(
        go.Scatter3d(
            x=coords_sub[:, 0],
            y=coords_sub[:, 1],
            z=coords_sub[:, 2],
            mode="lines+markers",
            line={"color": t_sub, "colorscale": "Viridis", "width": 2},
            marker={
                "size": 1,
                "color": t_sub,
                "colorscale": "Viridis",
                "colorbar": {"title": "Progress", "x": 0.45, "len": 0.8},
                "opacity": 0.6,
            },
            hovertext=hover_time,
            hoverinfo="text",
            name="Trajectory",
        ),
        row=1,
        col=1,
    )

    # Start / end markers
    fig.add_trace(
        go.Scatter3d(
            x=[coords_sub[0, 0]],
            y=[coords_sub[0, 1]],
            z=[coords_sub[0, 2]],
            mode="markers",
            marker={"size": 8, "color": "lime", "line": {"width": 1, "color": "black"}},
            name="Start",
            hovertext=["Start — step 0"],
            hoverinfo="text",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[coords_sub[-1, 0]],
            y=[coords_sub[-1, 1]],
            z=[coords_sub[-1, 2]],
            mode="markers",
            marker={"size": 8, "color": "red", "line": {"width": 1, "color": "black"}},
            name="End",
            hovertext=[f"End — step {steps_sub[-1]:,}"],
            hoverinfo="text",
        ),
        row=1,
        col=1,
    )

    # --- Right: scatter colored by feature norm ---
    hover_norm = [
        f"step {s:,}<br>height {int(h)}<br>norm {nm:.1f}"
        for s, h, nm in zip(steps_sub, heights_sub, norms_sub)
    ]

    fig.add_trace(
        go.Scatter3d(
            x=coords_sub[:, 0],
            y=coords_sub[:, 1],
            z=coords_sub[:, 2],
            mode="markers",
            marker={
                "size": 1.5,
                "color": norms_sub,
                "colorscale": "Inferno",
                "colorbar": {"title": "‖features‖", "x": 1.0, "len": 0.8},
                "opacity": 0.5,
            },
            hovertext=hover_norm,
            hoverinfo="text",
            name="Norm",
        ),
        row=1,
        col=2,
    )

    # Layout
    scene_common = dict(
        **axis_labels,
        bgcolor="#0a0a0a",
        xaxis={"gridcolor": "#222", "zerolinecolor": "#333"},
        yaxis={"gridcolor": "#222", "zerolinecolor": "#333"},
        zaxis={"gridcolor": "#222", "zerolinecolor": "#333"},
    )

    fig.update_layout(
        scene=scene_common,
        scene2=scene_common,
        paper_bgcolor="#0a0a0a",
        plot_bgcolor="#0a0a0a",
        font={"color": "gray"},
        title={
            "text": f"Tetris State Trajectory — 3D PCA on board features ({n:,} steps)",
            "font": {"color": "white", "size": 16},
        },
        showlegend=True,
        legend={"font": {"color": "white"}},
        width=1600,
        height=800,
    )

    out_html = "artifacts/data/state_trajectory_pca_3d.html"
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_html, auto_open=not args.no_show)
    print(f"Saved interactive 3D plot to {out_html}")

    # Static export is optional so the HTML viewer can run without a browser.
    try:
        out_png = "artifacts/data/state_trajectory_pca_3d.png"
        fig.write_image(out_png, width=1600, height=800, scale=2)
        print(f"Saved static image to {out_png}")
    except (ImportError, ValueError, RuntimeError, OSError) as e:
        print(
            f"Static image export skipped (use uv run --with kaleido --script and Chrome for PNG): {e}"
        )


if __name__ == "__main__":
    main()
