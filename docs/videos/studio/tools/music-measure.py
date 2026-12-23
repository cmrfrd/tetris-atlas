#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Measure candidate music tracks: length, tempo, loudness, how busy and bright they are, and the key.

The key is an estimate (the loudest pitch classes matched against major and minor profiles); it is
there to compare with the chimes, which play C, D, E, G and A. Only the first four minutes are read.

    uv run --script tools/music-measure.py track.mp3 [...]

Each file is decoded by ffmpeg to mono 11025 Hz; nothing in the files is executed.
"""
import re
import subprocess
import sys

import numpy as np

RATE = 11025
NAMES = "C C# D D# E F F# G G# A A# B".split()
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
# The chimes: C major pentatonic.
CHIME = {0, 2, 4, 7, 9}


def decode(path):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-t", "240", "-i", path, "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"])
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768


def loudness(path):
    out = subprocess.run(["ffmpeg", "-nostats", "-t", "240", "-i", path, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    tail = out[out.rfind("Summary:"):]
    return float(re.search(r"I:\s+(-?[\d.]+) LUFS", tail).group(1)), float(re.search(r"LRA:\s+([\d.]+) LU", tail).group(1))


def tempo(x):
    """Beats a minute, estimated: the lag between 50 and 160 beats a minute at which the track's attacks best repeat.
    A track can read at double or half its felt tempo."""
    n, hop = 1024, 256
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    spec = np.log1p(np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)))
    flux = np.maximum(np.diff(spec, axis=0), 0).sum(axis=1)
    flux -= flux.mean()
    rate = RATE / hop
    lags = np.arange(int(rate * 60 / 160), int(rate * 60 / 50) + 1)
    strength = np.array([np.dot(flux[:-lag], flux[lag:]) for lag in lags])
    return 60 * rate / lags[int(strength.argmax())]


def measure(path):
    x = decode(path)
    n, hop = 4096, 1024
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    spec = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1))
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    # Chroma from 65 Hz to 2 kHz.
    keep = (freqs >= 65) & (freqs <= 2000)
    pitch = np.round(12 * np.log2(freqs[keep] / 261.63)).astype(int) % 12
    chroma = np.zeros(12)
    np.add.at(chroma, pitch, (spec[:, keep] ** 2).sum(axis=0))
    chroma /= chroma.sum()
    best = max(((np.corrcoef(np.roll(profile, k), chroma)[0, 1], k, mode) for k in range(12) for profile, mode in ((MAJOR, "major"), (MINOR, "minor"))))
    score, tonic, mode = best
    steps = [0, 2, 4, 5, 7, 9, 11] if mode == "major" else [0, 2, 3, 5, 7, 8, 10]
    scale = {(tonic + s) % 12 for s in steps}
    # How busy: peaks of the rise in spectrum from frame to frame, per second.
    flux = np.maximum(np.diff(np.log1p(spec), axis=0), 0).sum(axis=1)
    flux = flux / (np.median(flux) + 1e-9)
    peaks = (flux[1:-1] > flux[:-2]) & (flux[1:-1] > flux[2:]) & (flux[1:-1] > 2.5)
    busy = peaks.sum() / (len(x) / RATE)
    centroid = float((spec * freqs).sum() / spec.sum())
    lufs, lra = loudness(path)
    whole = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path]))
    return dict(tempo=tempo(x), length=whole, lufs=lufs, lra=lra, busy=busy, centroid=centroid, key=f"{NAMES[tonic]} {mode}", confidence=score,
                chime_notes_in_key=len(CHIME & scale), chime_share=float(sum(chroma[list(CHIME)])))


for path in sys.argv[1:]:
    m = measure(path)
    name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    print(f"{name:44s} {m['length']/60:4.1f} min  about {m['tempo']:3.0f} bpm  {m['lufs']:6.1f} LUFS  range {m['lra']:4.1f} LU  busy {m['busy']:4.2f}/s  bright {m['centroid']:5.0f} Hz  "
          f"{m['key']:9s} ({m['confidence']:.2f})  chime notes in key {m['chime_notes_in_key']}/5  energy on chime notes {m['chime_share']:.0%}")
