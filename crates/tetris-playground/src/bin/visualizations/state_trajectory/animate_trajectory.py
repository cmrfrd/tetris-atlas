# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "scipy",
#     "matplotlib",
#     "Pillow",
# ]
# ///
"""
Animated MP4 of a Tetris state trajectory in a 2D latent space.

Embedding modes:
  --embed pca        Uncentered PCA (default)
  --embed temporal   Rolling-average smoothed features + PCA — consecutive
                     states share most of their window so PCA places them
                     close together, producing smooth trajectories.

Projects 41 board features or 10 normalized column values.

Usage:
    uv run .../animate_trajectory.py                     # PCA, fast
    uv run .../animate_trajectory.py --embed temporal    # smoothed PCA
    uv run .../animate_trajectory.py --embed temporal --speed 3
"""

import argparse
import io
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from PIL import Image, ImageDraw, ImageFont

from trajectory import SMOOTH_WINDOW, load_projection
from trajectory_playback import (
    DPI,
    FIG_SIZE,
    FPS,
    playback_options,
    sample_frame,
    timeline,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Animate Tetris state trajectory")
    parser.add_argument(
        "--embed",
        choices=["pca", "temporal"],
        default="pca",
        help="Embedding method: 'pca' (default) or 'temporal' (rolling average before PCA).",
    )
    parser.add_argument(
        "--features",
        choices=["full", "colvals"],
        default="full",
        help="Feature vector: 'full' (41-dim heights/holes/bumps/blockades/transitions) "
        "or 'colvals' (10-dim normalized raw column u32 values).",
    )
    return playback_options(parser)


def render_background(coords, axis_labels, segments_all, xlim, ylim, heights):
    """Render the static background (axes, height heatmap, faded trail, start marker) to a PIL Image."""
    fig, ax = plt.subplots(figsize=FIG_SIZE, facecolor="#0a0a0a")
    ax.set_facecolor("#0a0a0a")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(axis_labels[0], color="gray", fontsize=11)
    ax.set_ylabel(axis_labels[1], color="gray", fontsize=11)
    ax.tick_params(colors="gray", labelsize=9)
    ax.set_title("Tetris State Trajectory", color="white", fontsize=13, pad=12)
    for spine in ax.spines.values():
        spine.set_color("#333333")

    # Faint height heatmap — hexbin of mean height per region
    hb = ax.hexbin(
        coords[:, 0],
        coords[:, 1],
        C=heights,
        reduce_C_function=np.mean,
        gridsize=40,
        cmap="YlOrRd",
        mincnt=1,
        alpha=0.15,
        zorder=1,
        rasterized=True,
    )
    fig.colorbar(hb, ax=ax, shrink=0.6, label="Mean height", pad=0.02)

    full_trail = LineCollection(
        segments_all,
        colors=(1, 1, 1, 0.04),
        linewidths=0.3,
        rasterized=True,
        zorder=2,
    )
    ax.add_collection(full_trail)

    # Origin marker — the empty board (feature = zeros) maps here
    ax.scatter(
        0, 0, c="white", s=120, zorder=9, marker="+", linewidths=2, label="Empty board"
    )

    ax.scatter(
        coords[0, 0],
        coords[0, 1],
        c="lime",
        s=80,
        zorder=8,
        edgecolors="white",
        linewidths=0.8,
        label="Start",
    )

    fig.tight_layout()

    # Capture axes bbox for coordinate mapping before closing
    bbox = ax.get_position()
    fig_w_px = FIG_SIZE[0] * DPI
    fig_h_px = FIG_SIZE[1] * DPI
    ax_bbox_px = (
        bbox.x0 * fig_w_px,  # left
        bbox.x1 * fig_w_px,  # right
        bbox.y0 * fig_h_px,  # bottom
        bbox.y1 * fig_h_px,  # top
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor=fig.get_facecolor())
    buf.seek(0)
    bg_img = Image.open(buf).convert("RGB")

    plt.close(fig)
    return bg_img, ax_bbox_px


def data_to_pixel(coords_2d, xlim, ylim, ax_bbox_px, fig_h_px):
    """Convert PCA data coordinates to pixel coordinates in the rendered image."""
    ax_left, ax_right, ax_bottom, ax_top = ax_bbox_px

    x_frac = (coords_2d[:, 0] - xlim[0]) / (xlim[1] - xlim[0])
    y_frac = (coords_2d[:, 1] - ylim[0]) / (ylim[1] - ylim[0])

    px_x = ax_left + x_frac * (ax_right - ax_left)
    # matplotlib y=0 at bottom, PIL y=0 at top
    px_y = fig_h_px - (ax_bottom + y_frac * (ax_top - ax_bottom))

    return np.column_stack([px_x, px_y])


def main():
    args = parse_args()
    duration_secs = args.duration

    embed_name, feat_name = args.embed, args.features
    temporal = embed_name == "temporal"
    projection = load_projection(2, colvals=feat_name == "colvals", temporal=temporal)
    smooth = f", smooth={SMOOTH_WINDOW}" if temporal else ""
    axis_labels = [
        f"PC{k} ({v:.1%}{smooth})" for k, v in enumerate(projection.energy_share, 1)
    ]
    coords, heights = projection.coords, projection.heights
    n = len(coords)

    # Precompute segments
    points_all = coords.reshape(-1, 1, 2)
    segments_all = np.concatenate([points_all[:-1], points_all[1:]], axis=1)

    # Axis limits
    pad = 2
    xlim = (coords[:, 0].min() - pad, coords[:, 0].max() + pad)
    ylim = (coords[:, 1].min() - pad, coords[:, 1].max() + pad)

    # Render static background
    print("Rendering background...")
    bg_img, ax_bbox_px = render_background(
        coords, axis_labels, segments_all, xlim, ylim, heights
    )
    img_w, img_h = bg_img.size
    fig_h_px = FIG_SIZE[1] * DPI

    # Convert all PCA coords to pixel coords
    print("Computing pixel coordinates...")
    pixel_coords = data_to_pixel(coords, xlim, ylim, ax_bbox_px, fig_h_px)

    positions, tail_length = timeline(n, duration_secs, args.speed, args.tail)
    total_frames = len(positions)
    speed_tag = "slow" if args.speed > 0 else "fast"
    output_file = (
        args.output
        or f"artifacts/data/state_trajectory_{feat_name}_{embed_name}_{speed_tag}.mp4"
    )

    # Plasma colormap for tail
    cmap = plt.get_cmap("plasma")

    # Try to load a monospace font for the HUD
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size=14)
    except OSError:
        font = ImageFont.load_default()

    print(f"Rendering {total_frames} frames at {FPS} fps ({duration_secs}s)...")
    print(f"Tail length: {tail_length} steps")
    print(f"Frame size: {img_w}x{img_h}")
    print(f"Output: {output_file}")

    # Start ffmpeg — stream raw RGB frames in, encode mp4 out
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{img_w}x{img_h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        output_file,
    ]
    print(f"ffmpeg: {' '.join(ffmpeg_cmd)}")
    ffproc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=sys.stderr)

    t_start = time.monotonic()
    log_every = 300

    for f_idx, position in enumerate(positions):
        i, (dot_x, dot_y), hud = sample_frame(projection, pixel_coords, position)
        frame = bg_img.copy()
        draw = ImageDraw.Draw(frame)

        # Draw bright tail using layered polylines
        tail_start = max(0, i - tail_length)
        tail_len = i - tail_start
        if tail_len > 1:
            tail_pts = list(pixel_coords[tail_start : i + 1])
            tail_pts.append(np.array([dot_x, dot_y]))
            pts_list = [tuple(p) for p in tail_pts]
            for layer_width, t_offset in [(3, 0.0), (2, 0.3), (1, 0.7)]:
                rgba = cmap(t_offset + (1.0 - t_offset) * 0.8)
                color = (
                    int(rgba[0] * 255),
                    int(rgba[1] * 255),
                    int(rgba[2] * 255),
                )
                draw.line(pts_list, fill=color, width=layer_width)

        # Leading dot (glow + core)
        r_glow = 10
        draw.ellipse(
            [dot_x - r_glow, dot_y - r_glow, dot_x + r_glow, dot_y + r_glow],
            fill=(0, 255, 255),
        )
        r_dot = 5
        draw.ellipse(
            [dot_x - r_dot, dot_y - r_dot, dot_x + r_dot, dot_y + r_dot],
            fill=(255, 255, 255),
        )

        draw.text((15, img_h - 25), hud, fill=(160, 160, 160), font=font)

        # Stream raw RGB to ffmpeg
        ffproc.stdin.write(frame.tobytes())

        if (f_idx + 1) % log_every == 0:
            elapsed = time.monotonic() - t_start
            fps_render = (f_idx + 1) / elapsed
            eta = (total_frames - f_idx - 1) / fps_render
            print(
                f"  frame {f_idx + 1}/{total_frames}  ({fps_render:.0f} frames/s, ETA {eta:.0f}s)"
            )

    ffproc.stdin.close()
    ret = ffproc.wait()
    elapsed = time.monotonic() - t_start

    if ret != 0:
        print(f"ffmpeg exited with code {ret}", file=sys.stderr)
        sys.exit(ret)

    out_size_mb = Path(output_file).stat().st_size / (1024 * 1024)
    print(f"Done in {elapsed:.1f}s — {out_size_mb:.1f} MB mp4 saved to {output_file}")


if __name__ == "__main__":
    main()
