"""Keep, join and verify the chapters of a film.

A chapter is rendered in the editor as its own project and already carries
its voice. This tool does the rest:

    python3 tools/film.py take seven-bag 1 '[["hole", 0], ["threat", 7.53], ...]'
        keep the chapter just rendered (output/seven-bag-01.mp4) and the line
        starts its scene recorded (window.__cues in the editor page)
    python3 tools/film.py join seven-bag
        join the kept chapters, in order, with chapter marks and subtitles
    python3 tools/film.py verify seven-bag
        check the joined film against the script, the cue times and itself

Kept chapters and the joined film are generated media and live in
artifacts/output/videos/studio/<film>/.
"""
from array import array
from pathlib import Path
import json
import re
import shutil
import subprocess
import sys

TOOLS = Path(__file__).resolve().parent
STUDIO = TOOLS.parent
sys.path.insert(0, str(TOOLS / "voice"))
from subtitles import build_srt, display  # noqa: E402
from voicecheck import differences  # noqa: E402

FPS = 60
RATE = 48000  # samples a second; 800 to a frame, so a chapter's sound can match its picture exactly
# The engine mixes the voice without a limiter, so chapters are rendered with headroom and the
# level is set here, once, for the whole film.
LEVEL = "volume=3dB,alimiter=limit=0.76:attack=4:release=70:level=0:latency=1"


class Film:
    def __init__(self, name):
        self.name = name
        self.source = STUDIO / "src/films" / name
        self.script = json.loads((self.source / "script.json").read_text())
        self.cues = json.loads((self.source / "cues.json").read_text())
        self.kept = STUDIO.parents[2] / "artifacts/output/videos/studio" / name
        self.text = {line["key"]: line["text"] for chapter in self.script["chapters"] for line in chapter["lines"]}

    def clip(self, number):
        return self.kept / "chapters" / f"{number:02d}.mp4"

    def starts(self, number):
        return [tuple(pair) for pair in json.loads(self.clip(number).with_suffix(".cues.json").read_text())]

    def chapters(self):
        """The chapters kept so far, which must be the first ones, in order."""
        kept = [c for c in self.script["chapters"] if self.clip(c["number"]).exists()]
        assert kept, "no chapter has been kept yet"
        assert [c["number"] for c in kept] == list(range(1, len(kept) + 1)), "kept chapters must be 1, 2, 3, ... with none missing"
        return kept


def probe(path):
    return json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_chapters", "-show_format", "-of", "json", str(path)]))


def frames(path):
    return int(next(s for s in probe(path)["streams"] if s["codec_type"] == "video")["nb_frames"])


def check_starts(film, chapter, starts, seconds):
    """A chapter's scene must say exactly its lines, in order, without overlap, inside the chapter."""
    keys = [line["key"] for line in chapter["lines"]]
    assert [key for key, _ in starts] == keys, (chapter["id"], [key for key, _ in starts], keys)
    for (key, start), following in zip(starts, [s for _, s in starts[1:]] + [seconds]):
        assert start >= 0 and start + film.cues[key]["seconds"] <= following + 1e-6, (key, start, following)


def take(film, number, starts):
    chapter = film.script["chapters"][number - 1]
    rendered = STUDIO / "output" / f"{film.name}-{number:02d}.mp4"
    assert rendered.exists(), rendered
    streams = {s["codec_type"]: s for s in probe(rendered)["streams"]}
    video = streams["video"]
    assert (video["width"], video["height"], video["avg_frame_rate"]) == (1920, 1080, f"{FPS}/1"), video
    assert "audio" in streams, "the chapter has no sound"
    starts = [(key, float(start)) for key, start in starts]
    check_starts(film, chapter, starts, frames(rendered) / FPS)
    film.clip(number).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rendered, film.clip(number))
    film.clip(number).with_suffix(".cues.json").write_text(json.dumps(starts) + "\n")
    # A still to show before the clip plays: its last frame.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.1", "-i", str(film.clip(number)), "-frames:v", "1",
                    "-update", "1", str(film.clip(number).with_suffix(".png"))], check=True)
    print(f"kept chapter {number}, {chapter['title']!r}: {frames(rendered) / FPS:.2f} s, {len(starts)} lines")


def clock(t):
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def join(film):
    chapters = film.chapters()
    work = film.kept / "join"
    work.mkdir(parents=True, exist_ok=True)
    listing, marks, timed, index, offset = [], [";FFMETADATA1", f"title={film.script['film']}"], [], [], 0.0
    # A chapter's sound is a little longer than its picture (the encoder pads it). Joined end to end,
    # that would push the voice later with every chapter, so each chapter's sound is first cut to the
    # exact length of its picture.
    sound = work / "sound.pcm"
    track = sound.open("wb")
    for chapter in chapters:
        clip = film.clip(chapter["number"])
        seconds = frames(clip) / FPS
        size = frames(clip) * (RATE // FPS) * 4  # two channels of 16 bits
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(clip), "-map", "0:a:0", "-ac", "2", "-ar", str(RATE),
                                       "-f", "s16le", "-"])
        assert abs(len(raw) - size) < RATE * 4 * 0.2, (chapter["id"], len(raw), size)
        track.write(raw[:size].ljust(size, b"\0"))
        starts = film.starts(chapter["number"])
        check_starts(film, chapter, starts, seconds)
        listing.append(f"file '{clip}'\nduration {seconds:.8f}\n")
        marks += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={round(1000 * offset)}", f"END={round(1000 * (offset + seconds))}",
                  f"title={chapter['title']}"]
        timed.append((starts, seconds))
        index.append((offset, chapter))
        offset += seconds
    track.close()
    (work / "chapters.txt").write_text("".join(listing))
    (work / "marks.ffmeta").write_text("\n".join(marks) + "\n")
    srt = film.kept / f"{film.name}.srt"
    srt.write_text(build_srt(timed, film.text, film.cues))
    (film.kept / f"{film.name}.txt").write_text("\n\n".join(
        f"{clock(at)}  {chapter['title']}\n\n" + "\n\n".join(display(line["text"]) for line in chapter["lines"])
        for at, chapter in index) + "\n")
    pending = work / "pending.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(work / "chapters.txt"),
                    "-i", str(srt), "-i", str(work / "marks.ffmeta"), "-f", "s16le", "-ar", str(RATE), "-ac", "2", "-i", str(sound),
                    "-map", "0:v:0", "-map", "3:a:0", "-map", "1:s:0",
                    "-map_metadata", "2", "-map_chapters", "2", "-c:v", "copy", "-af", LEVEL, "-c:a", "aac", "-b:a", "192k",
                    "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", "-metadata:s:a:0", "language=eng",
                    "-movflags", "+faststart", str(pending)], check=True)
    pending.replace(film.kept / f"{film.name}.mp4")
    sound.unlink()
    whole = "" if len(chapters) == len(film.script["chapters"]) else f" (chapters 1 to {len(chapters)} of {len(film.script['chapters'])})"
    print(f"{film.kept / (film.name + '.mp4')}: {clock(offset)}{whole}")


def read_srt(text):
    def seconds(stamp):
        h, m, s, ms = map(int, re.split("[:,]", stamp))
        return h * 3600 + m * 60 + s + ms / 1000
    for block in text.strip().split("\n\n"):
        _, times, body = block.split("\n", 2)
        a, b = map(seconds, times.split(" --> "))
        yield a, b, body


def loudness(path, rate=8000):
    """The sound of `path` as mono samples at `rate`."""
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(rate),
                                   "-f", "s16le", "-"])
    samples = array("h")
    samples.frombytes(raw)
    return samples, rate


def verify(film):
    chapters = film.chapters()
    path = film.kept / f"{film.name}.mp4"
    media = probe(path)
    video, audio, sub = [s for s in media["streams"] if s["codec_type"] != "data"]
    assert video["codec_name"] == "h264" and video["pix_fmt"] == "yuv420p"
    assert (video["width"], video["height"], video["avg_frame_rate"]) == (1920, 1080, f"{FPS}/1")
    assert audio["codec_name"] == "aac" and sub["codec_name"] == "mov_text"
    assert audio["tags"]["language"] == sub["tags"]["language"] == "eng"
    duration = float(video["duration"])
    assert abs(float(audio["duration"]) - duration) < .06, (audio["duration"], duration)
    assert len(media["chapters"]) == len(chapters)
    total, line_starts = 0, []
    for mark, chapter in zip(media["chapters"], chapters):
        assert mark["tags"]["title"] == chapter["title"]
        assert abs(float(mark["start_time"]) - total / FPS) < .001
        line_starts += [(key, total / FPS + start) for key, start in film.starts(chapter["number"])]
        total += frames(film.clip(chapter["number"]))
        assert abs(float(mark["end_time"]) - total / FPS) < .001
    assert int(video["nb_frames"]) == total and abs(duration - total / FPS) < .001
    print(f"{video['width']}x{video['height']} at {FPS} fps, {total} frames over {duration:.3f} s, {len(chapters)} chapters")

    # The voice is where the scenes say it is: each line is audible just after its start.
    samples, rate = loudness(path)
    level = lambda a, b: sum(abs(x) for x in samples[int(a * rate):int(b * rate)]) / max(1, int((b - a) * rate))
    for key, start in line_starts:
        assert level(start + .05, start + .8) > 300, (key, start, level(start + .05, start + .8))
    peak = max(abs(x) for x in samples) / 32768
    assert peak < .9, peak
    print(f"{len(line_starts)} lines audible at their recorded starts; peak {peak:.2f} of full scale")

    # The subtitles: as published, as carried in the file, and against the script.
    published = list(read_srt(path.with_suffix(".srt").read_text()))
    carried = list(read_srt(subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:s:0", "-f", "srt", "-"],
                                                    text=True)))
    assert len(published) == len(carried)
    previous = 0
    for (a, b, x), (c, d, y) in zip(published, carried):
        assert previous <= a < b <= duration and b - a >= .85, (a, b, x)
        assert x == y and abs(a - c) <= .002 and abs(b - d) <= .002, (a, b, x, c, d, y)
        assert len(x.splitlines()) <= 2 and max(map(len, x.splitlines())) <= 42
        previous = b
    spoken = " ".join(line["text"] for chapter in chapters for line in chapter["lines"])
    assert not differences(spoken, " ".join(t for _, _, t in published))
    print(f"{len(published)} subtitle cues match the script and the file")

    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-threads", "4", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0",
                    "-f", "null", "-"], check=True)
    print("full decode passed")


if __name__ == "__main__":
    command, film = sys.argv[1], Film(sys.argv[2])
    if command == "take":
        take(film, int(sys.argv[3]), json.loads(sys.argv[4]))
    elif command == "join":
        join(film)
    elif command == "verify":
        verify(film)
    else:
        sys.exit(__doc__)
