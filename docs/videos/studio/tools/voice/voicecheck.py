"""Speech-to-text check: transcribe every narration line and compare it with the script.

Numbers are compared by value, because the script spells them ("one ninety seven point zero two")
and Whisper writes digits ("197.02"). Every other word must match; spacing differences such as
"left over" for "leftover" are allowed. Transcripts are cached by audio digest in audio/stt.json,
with a start time for every word of the script line, which the scenes and the captions use.
"""
import hashlib
import json
import re
from difflib import SequenceMatcher

MODEL = "mlx-community/whisper-large-v3-turbo"
VERSION = "words-1"

UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
SCALES = {"hundred": 100, "thousand": 10**3, "million": 10**6, "billion": 10**9}
NUMBER_WORDS = set(UNITS) | set(TENS) | set(SCALES) | {"point"}

# Words that sound identical, so no transcript can tell them apart. Applied to what Whisper heard.
HOMOPHONES = {"eyepiece": "i piece", "eye": "i", "sells": "cells"}
# German umlauts, as Whisper spells them ("Koenig" for "König").
UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue"})


def tokens(text):
    """Lowercase words, digit numbers as values, and ',' wherever punctuation separates numbers."""
    text = text.lower().translate(UMLAUTS).replace("%", " percent").replace("'", "").replace("’", "")
    text = re.sub(r"(?<=\s)[-−](?=\s)|(?<=[0-9a-z])[-−](?=\d)", " minus ", f" {text} ")
    out = []
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?|[a-z]+|[.,;:?!]", text):
        t = m.group()
        if t[0].isdigit():
            out.append(float(t.rstrip(",").replace(",", "")))
        elif t.isalpha():
            out.append(t)
        else:
            out.append(",")
    return out


def value(words):
    """The value of a run of number words, including the spoken-year form "one ninety seven"."""
    if "point" in words:
        i = words.index("point")
        whole = value(words[:i]) if i else 0
        digits = "".join(str(UNITS[w]) for w in words[i + 1:])
        return whole + (int(digits) / 10 ** len(digits) if digits else 0)
    if len(words) >= 2 and words[0] in UNITS and 1 <= UNITS[words[0]] <= 9 and words[1] in TENS:
        return UNITS[words[0]] * 100 + value(words[1:])
    total = current = 0
    for w in words:
        if w in UNITS:
            current += UNITS[w]
        elif w in TENS:
            current += TENS[w]
        elif w == "hundred":
            current = max(current, 1) * 100
        else:
            total += max(current, 1) * SCALES[w]
            current = 0
    return total + current


def canonical(text):
    """Words, with every number (spelled or written) replaced by one value token."""
    raw, out, i = tokens(text), [], 0
    while i < len(raw):
        t = raw[i]
        if isinstance(t, float):
            i += 1
            # "448 million"
            while i < len(raw) and raw[i] in SCALES:
                t *= SCALES[raw[i]]
                i += 1
            # "1 and a half"
            if raw[i:i + 3] == ["and", "a", "half"]:
                t += 0.5
                i += 3
            out.append(t)
            continue
        run = []
        while i < len(raw) and isinstance(raw[i], str) and (
            raw[i] in NUMBER_WORDS or (raw[i] == "a" and i + 1 < len(raw) and raw[i + 1] in SCALES)
        ):
            run.append("one" if raw[i] == "a" else raw[i])
            i += 1
        if run and run != ["point"]:
            n = value(run)
            # "one and a half"
            if raw[i:i + 3] == ["and", "a", "half"]:
                n += 0.5
                i += 3
            out.append(float(n))
            continue
        if run:
            out.extend(run)
            continue
        if t != ",":
            out.append(t)
        i += 1
    return [round(t, 6) if isinstance(t, float) else t for t in out]


def differences(script, heard):
    """The mismatched stretches, ignoring ones that differ only in spacing."""
    for word, same in HOMOPHONES.items():
        heard = re.sub(rf"\b{word}\b", same, heard, flags=re.IGNORECASE)
    a, b = canonical(script), canonical(heard)
    found = []
    for op, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        left, right = a[i:j], b[k:l]
        if all(isinstance(x, str) for x in left + right) and "".join(left) == "".join(right):
            continue
        found.append((left, right))
    return found


def key_of(token):
    return "".join(re.findall(r"[a-z0-9]+", token.lower().translate(UMLAUTS)))


def align(text, heard, seconds):
    """A start time for each whitespace token of `text`, from Whisper's (word, start) pairs."""
    tokens = text.split()
    times = [None] * len(tokens)
    match = SequenceMatcher(None, [key_of(t) for t in tokens], [key_of(w) for w, _ in heard], autojunk=False)
    for block in match.get_matching_blocks():
        for i in range(block.size):
            times[block.a + i] = heard[block.b + i][1]
    # Spoken numbers come back as digits and don't match; spread those words between neighbours.
    known = [(-1, 0.0)] + [(i, t) for i, t in enumerate(times) if t is not None] + [(len(tokens), seconds)]
    for (i, a), (j, b) in zip(known, known[1:]):
        for k in range(i + 1, j):
            times[k] = a + (b - a) * (k - i) / (j - i)
    return times


def check(here, script):
    """Transcribe each line (cached) and return {key: (transcript, differences)} for failing lines."""
    import mlx_whisper

    audio = here / "audio"
    cache_path = audio / "stt.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    seconds = {k: v["seconds"] for k, v in json.loads((audio / "manifest.json").read_text()).items()}
    failing = {}
    for lines in script.values():
        for key, text in lines:
            wav = audio / f"{key}.wav"
            digest = hashlib.sha256(wav.read_bytes() + f"{MODEL}|{VERSION}|{text}".encode()).hexdigest()
            if cache.get(key, {}).get("digest") != digest:
                result = mlx_whisper.transcribe(str(wav), path_or_hf_repo=MODEL, word_timestamps=True)
                words = [(w["word"], w["start"]) for s in result["segments"] for w in s["words"]]
                cache[key] = {"digest": digest, "text": result["text"].strip(), "starts": align(text, words, seconds[key])}
            diff = differences(text, cache[key]["text"])
            if diff:
                failing[key] = (cache[key]["text"], diff)
    keys = {key for lines in script.values() for key, _ in lines}
    cache_path.write_text(json.dumps({k: v for k, v in cache.items() if k in keys}, indent=1))
    return failing


def report(here, script):
    failing = check(here, script)
    total = sum(len(lines) for lines in script.values())
    for key, (heard, diff) in failing.items():
        print(f"MISMATCH {key}: heard {heard!r}")
        for left, right in diff:
            print(f"    script {left} -> heard {right}")
    print(f"speech-to-text: {total - len(failing)}/{total} lines match the script")
    return not failing
