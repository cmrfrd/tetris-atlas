#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Put each candidate music track under one narrated chapter, lowered while the voice speaks.

    uv run --script tools/music-demo.py

Reads docs/design/music-candidates.json: the candidate tracks (each kept as
artifacts/output/videos/studio/music/<name>/<name>.mp3) and the chapter to play them under. For
each track it writes <name>/under-narration.m4a beside it:

    music alone | the chapter, music lowered under each line | music alone, fading
       LEAD     |                                            |      TAIL

The lowering is written from the script's own timing (when each line starts, from the kept
chapter's cues, and how long it lasts, from the film's cues.json), not detected from the sound:

    level    open ──╮                 ╭── open
                    ╰─── lowered ─────╯
    voice           |  a line ... |
                 DOWN before     UP after; a gap shorter than GAP stays lowered

Every track is first set to the same loudness, OPEN_UNDER below the chapter's, so the candidates
compare fairly. The finished mix is raised to TARGET, the loudness YouTube plays at, through a
limiter that holds its peaks under PEAK (the chapters alone sit near -19 LUFS with peaks already
high, so a plain gain cannot reach it).
"""
import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
STUDIO = TOOLS.parent
MUSIC = STUDIO.parents[2] / "artifacts/output/videos/studio/music"
RATE = 48000
# Seconds of music alone before the chapter and after it; the last FADE of the tail fades out.
LEAD, TAIL, FADE = 4.0, 5.0, 2.5
# Music with nobody speaking sits this far under the chapter's loudness, and this much lower again under a line.
OPEN_UNDER, LOWERED = 8.0, 14.0
# The music starts down this long before a line and comes back over this long after it. Lines closer than GAP
# apart are treated as one, so the music does not pump between sentences.
DOWN, UP, GAP = 0.4, 0.8, 1.2
BEFORE, AFTER = 0.15, 0.25
# Integrated loudness of the finished mix, and the level its limiter holds peaks under (a fraction of full scale).
TARGET, PEAK = -14.0, 0.89


def decode(path, seconds=None):
    """A file's sound as float samples, one row per frame, two columns."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(RATE), "-f", "s16le"]
    if seconds is not None:
        command += ["-t", f"{seconds:.3f}"]
    raw = subprocess.check_output(command + ["-"])
    return np.frombuffer(raw, dtype=np.int16).reshape(-1, 2).astype(np.float32) / 32768


def save(samples, path):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


def loudness(samples):
    """Integrated loudness in LUFS, as ffmpeg's EBU R128 meter reads it."""
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "measure.wav"
        save(samples, path)
        report = subprocess.run(["ffmpeg", "-nostats", "-i", str(path), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    return float(re.search(r"I:\s+(-?[\d.]+) LUFS", report[report.rfind("Summary:"):]).group(1))


def master(mix, out):
    """Write the mix to `out` at TARGET loudness through a limiter; return the loudness reached."""
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "mix.wav"
        # Scaled so the file itself cannot clip; the gain below makes up for it.
        mix = mix * min(1.0, PEAK / float(np.abs(mix).max()))
        save(mix, path)
        need = TARGET - loudness(mix)
        # The limiter takes a little loudness back, so a second pass corrects the gain by what the first fell short.
        for _ in range(2):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-af", f"volume={need:.2f}dB,alimiter=limit={PEAK}:attack=4:release=70:level=0",
                            "-c:a", "aac", "-b:a", "192k", str(out)], check=True)
            reached = loudness(decode(out))
            need += TARGET - reached
    return reached


def spoken(film, chapter):
    """When someone is speaking in the kept chapter: merged (start, end) pairs in seconds."""
    starts = json.loads((MUSIC.parent / film / "chapters" / f"{chapter:02d}.cues.json").read_text())
    lasts = json.loads((STUDIO / "src/films" / film / "cues.json").read_text())
    spans = []
    for key, start in starts:
        a, b = start - BEFORE, start + lasts[key]["seconds"] + AFTER
        if spans and a - spans[-1][1] < GAP:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    return spans


def envelope(spans, frames):
    """The music's level in decibels at each frame: 0 when open, -LOWERED under a line, with ramps between."""
    points = [(0.0, 0.0)]
    for a, b in spans:
        points += [(LEAD + a - DOWN, 0.0), (LEAD + a, -LOWERED), (LEAD + b, -LOWERED), (LEAD + b + UP, 0.0)]
    times, levels = zip(*points)
    return np.interp(np.arange(frames) / RATE, times, levels)


def main():
    notes = json.loads((STUDIO / "docs/design/music-candidates.json").read_text())
    film, chapter = notes["demo"]["film"], notes["demo"]["chapter"]
    voice = decode(MUSIC.parent / film / "chapters" / f"{chapter:02d}.mp4")
    voice_level = loudness(voice)
    frames = int(LEAD * RATE) + len(voice) + int(TAIL * RATE)
    spans = spoken(film, chapter)
    gain = 10 ** (envelope(spans, frames) / 20)
    # A short fade in, and the tail's fade out.
    gain *= np.clip(np.arange(frames) / (0.5 * RATE), 0, 1) * np.clip((frames - np.arange(frames)) / (FADE * RATE), 0, 1)
    print(f"{film} chapter {chapter}: {len(voice) / RATE:.1f} s at {voice_level:.1f} LUFS, spoken {', '.join(f'{a:.1f}-{b:.1f}' for a, b in spans)}")
    for name in notes["tracks"]:
        music = decode(MUSIC / name / f"{name}.mp3", frames / RATE)
        if len(music) < frames:
            raise SystemExit(f"{name} is shorter than the demo")
        music = music[:frames]
        music *= 10 ** ((voice_level - OPEN_UNDER - loudness(music)) / 20)
        mix = music * gain[:, None]
        mix[int(LEAD * RATE):int(LEAD * RATE) + len(voice)] += voice
        out = MUSIC / name / "under-narration.m4a"
        print(f"{name:14s} mix {master(mix, out):6.1f} LUFS -> {out.relative_to(MUSIC.parent)}")


if __name__ == "__main__":
    main()
