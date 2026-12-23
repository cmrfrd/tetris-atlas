#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-audio==0.6.4", "misaki[en]", "soundfile", "numpy", "pip", "mlx-whisper==0.4.3", "torch==2.8.0"]
# ///
"""Make the scratch voice of a film, check it back with speech-to-text, and write its cue times.

    uv run --script tools/voice/make-voice.py seven-bag

Reads src/films/<film>/script.json. Each line is spoken by Kokoro on the Metal GPU and kept in
artifacts/output/videos/studio/<film>/audio/; a line whose words have not changed is reused. Every
line is then transcribed and compared with the script, and the film's cues.json is written: how
long each line lasts and when each of its words starts. Exits nonzero if any line was misheard.

The author's recording will replace this voice; the check and the cue times work the same way on
recorded lines placed in the same folder.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.tts.utils import load_model

TOOLS = Path(__file__).resolve().parents[1]
STUDIO = TOOLS.parent
sys.path.insert(0, str(TOOLS / "voice"))
from voicecheck import report  # noqa: E402

RATE = 24000


def main(name):
    assert mx.default_device() == mx.Device(mx.gpu), "expected the Metal GPU"
    source = STUDIO / "src/films" / name
    script = json.loads((source / "script.json").read_text())
    voice, speed = script["voice"], script["speed"]
    kept = STUDIO.parents[2] / "artifacts/output/videos/studio" / name
    out = kept / "audio"
    out.mkdir(parents=True, exist_ok=True)
    link = source / "assets/audio"
    link.parent.mkdir(exist_ok=True)
    if not link.is_symlink() and not link.exists():
        link.symlink_to(os.path.relpath(out, link.parent), target_is_directory=True)
    if link.resolve() != out:
        raise ValueError(f"{link} must point to {out}")
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    lines = [(line["key"], line["text"]) for chapter in script["chapters"] for line in chapter["lines"]]
    keys = [key for key, _ in lines]
    assert len(keys) == len(set(keys)), "line keys name the audio files, so they must be unique"
    model = None
    for key, text in lines:
        digest = hashlib.sha256(f"{voice}|{speed}|{text}".encode()).hexdigest()
        path = out / f"{key}.wav"
        if manifest.get(key, {}).get("digest") == digest and path.exists():
            continue
        model = model or load_model("mlx-community/Kokoro-82M-bf16")
        audio = np.concatenate([np.array(r.audio) for r in model.generate(text=text, voice=voice, speed=speed, lang_code="a")])
        sf.write(path, audio, RATE)
        manifest[key] = {"digest": digest, "seconds": len(audio) / RATE}
        print(f"{key}: {len(audio) / RATE:.1f}s", flush=True)
    manifest = {key: manifest[key] for key in keys}  # drop lines that left the script
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"total {sum(m['seconds'] for m in manifest.values()):.0f}s, device {mx.default_device()}")
    heard = report(kept, {chapter["id"]: [(line["key"], line["text"]) for line in chapter["lines"]] for chapter in script["chapters"]})
    stt = json.loads((out / "stt.json").read_text())
    cues = {key: dict(seconds=manifest[key]["seconds"], starts=[round(t, 3) for t in stt[key]["starts"]]) for key in keys}
    (source / "cues.json").write_text(json.dumps(cues, separators=(",", ":")) + "\n")
    if not heard:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
