# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "matplotlib",
#     "Pillow",
# ]
# ///
"""
Animated 3D webp of a Tetris state trajectory through PCA space.

The camera slowly orbits the point cloud while a tracing line with a leading dot
advances through the trajectory. Uses matplotlib's 3D projection rendered to
PIL images, then assembled into webp.

Projects 41 board features after scaling by standard deviation without centering.

Usage:
    uv run crates/tetris-playground/src/bin/visualizations/state_trajectory/animate_trajectory_3d.py
    uv run ... --speed 3 --duration 20   # slow mode
"""

import argparse
import io
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image, ImageDraw, ImageFont

from trajectory import load_projection
from trajectory_playback import (
    DPI,
    FIG_SIZE,
    FPS,
    playback_options,
    sample_frame,
    timeline,
)

# Camera: full orbits over the video duration
ELEV_BASE = 25
ELEV_AMP = 10  # gentle nod up/down
AZIM_START = -60
AZIM_ORBITS = 0.5  # half orbit over the video


def parse_args():
    parser = argparse.ArgumentParser(description="Animate 3D Tetris state trajectory")
    return playback_options(parser)


def render_frame(
    ax,
    fig,
    coords_sub,
    norms_sub,
    energy_share,
    trail_coords,
    dot_coord,
    elev,
    azim,
    hud_text,
):
    """Render one frame by updating the 3D axes and returning a PIL Image."""
    ax.cla()

    # Faint background scatter
    ax.scatter(
        coords_sub[:, 0],
        coords_sub[:, 1],
        coords_sub[:, 2],
        c=norms_sub,
        cmap="inferno",
        s=0.3,
        alpha=0.08,
        rasterized=True,
    )

    # Bright trail
    if len(trail_coords) > 1:
        pts = trail_coords.reshape(-1, 1, 3)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        t_arr = np.linspace(0, 1, len(segs))
        lc = Line3DCollection(segs, cmap="plasma", linewidths=1.5, alpha=0.9)
        lc.set_array(t_arr)
        ax.add_collection3d(lc)

    # Leading dot
    if dot_coord is not None:
        ax.scatter(
            *dot_coord, c="white", s=60, zorder=10, edgecolors="cyan", linewidths=1.5
        )

    # Start marker
    ax.scatter(
        *coords_sub[0], c="lime", s=50, zorder=8, edgecolors="white", linewidths=0.5
    )

    ax.set_xlim(coords_sub[:, 0].min() - 1, coords_sub[:, 0].max() + 1)
    ax.set_ylim(coords_sub[:, 1].min() - 1, coords_sub[:, 1].max() + 1)
    ax.set_zlim(coords_sub[:, 2].min() - 1, coords_sub[:, 2].max() + 1)
    ax.set_xlabel(f"PC1 ({energy_share[0]:.0%})", fontsize=8, color="gray")
    ax.set_ylabel(f"PC2 ({energy_share[1]:.0%})", fontsize=8, color="gray")
    ax.set_zlabel(f"PC3 ({energy_share[2]:.0%})", fontsize=8, color="gray")
    ax.tick_params(labelsize=6, colors="gray")
    ax.set_facecolor("#0a0a0a")
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#222222")
    ax.yaxis.pane.set_edgecolor("#222222")
    ax.zaxis.pane.set_edgecolor("#222222")
    ax.grid(True, alpha=0.15)

    ax.view_init(elev=elev, azim=azim)

    # Render to image buffer
    buf = io.BytesIO()
    fig.savefig(buf, format="raw", dpi=DPI, facecolor=fig.get_facecolor())
    buf.seek(0)
    w, h = int(fig.get_figwidth() * DPI), int(fig.get_figheight() * DPI)
    img = Image.frombytes("RGBA", (w, h), buf.read()).convert("RGB")

    # Draw HUD text
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size=16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((15, h - 25), hud_text, fill=(160, 160, 160), font=font)

    return img


def main():
    args = parse_args()
    duration_secs = args.duration

    projection = load_projection(3)
    energy_share = projection.energy_share
    coords, norms = projection.coords, projection.norms
    n = len(coords)

    # Subsample background scatter
    max_bg = 10_000
    if n > max_bg:
        bg_idx = np.linspace(0, n - 1, max_bg, dtype=int)
        coords_bg = coords[bg_idx]
        norms_bg = norms[bg_idx]
    else:
        coords_bg = coords
        norms_bg = norms

    positions, tail_length = timeline(n, duration_secs, args.speed, args.tail)
    total_frames = len(positions)
    suffix = "_slow" if args.speed > 0 else ""
    output_file = args.output or f"artifacts/data/state_trajectory_3d{suffix}.webp"

    print(
        f"Rendering {total_frames} frames at {FPS} fps ({duration_secs}s), tail={tail_length}"
    )
    print(f"Output: {output_file}")

    # Set up figure once
    fig = plt.figure(figsize=FIG_SIZE, facecolor="#0a0a0a")
    ax = fig.add_subplot(111, projection="3d")

    frames = []
    t_start = time.monotonic()
    log_every = 30

    for f_idx, position in enumerate(positions):
        i, dot, hud = sample_frame(projection, coords, position)
        # Trail
        tail_start = max(0, i - tail_length)
        if i > tail_start:
            trail = np.vstack([coords[tail_start : i + 1], dot.reshape(1, 3)])
        else:
            trail = dot.reshape(1, 3)

        # Camera orbit
        progress = f_idx / max(total_frames - 1, 1)
        azim = AZIM_START + 360 * AZIM_ORBITS * progress
        elev = ELEV_BASE + ELEV_AMP * np.sin(2 * np.pi * progress)

        img = render_frame(
            ax, fig, coords_bg, norms_bg, energy_share, trail, dot, elev, azim, hud
        )
        frames.append(img)

        if (f_idx + 1) % log_every == 0:
            elapsed = time.monotonic() - t_start
            fps_r = (f_idx + 1) / elapsed
            eta = (total_frames - f_idx - 1) / fps_r
            print(
                f"  frame {f_idx + 1}/{total_frames}  ({fps_r:.1f} frames/s, ETA {eta:.0f}s)"
            )

    plt.close(fig)
    elapsed = time.monotonic() - t_start
    print(
        f"Rendered {total_frames} frames in {elapsed:.1f}s ({total_frames / elapsed:.1f} frames/s)"
    )

    print("Encoding webp...")
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    t_enc = time.monotonic()
    frames[0].save(
        output_file,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // FPS,
        loop=0,
        quality=80,
    )
    enc_elapsed = time.monotonic() - t_enc
    out_mb = Path(output_file).stat().st_size / (1024 * 1024)
    print(
        f"Encoded in {enc_elapsed:.1f}s — {out_mb:.1f} MB webp saved to {output_file}"
    )


if __name__ == "__main__":
    main()
