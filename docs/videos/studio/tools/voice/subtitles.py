"""Subtitles for a film: the script as it is spoken, cut into readable cues with the times of the spoken words.

Numbers are spelled out in the script (for the voice) and shown as digits here. A film can add
its own numbers and its own preferred breaks in `captions.json` beside its script.
"""
import re

from voicecheck import differences

MAX_LINE = 42


def wrap(words):
    """Two balanced lines when one line is too long."""
    text = " ".join(words)
    if len(text) <= MAX_LINE:
        return text
    best = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))))
    return " ".join(words[:best]) + "\n" + " ".join(words[best:])


def stamp(t):
    ms = round(t * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


NUMBERS = {
    "two thousand eight hundred eighty seven": "2,887",
    "one hundred seventy eight": "178",
    "one hundred eighty": "180",
    "one hundred twenty seven": "127",
    "one hundred forty megabytes": "140 megabytes",
    "fifty five million": "55 million",
    "four million six hundred twenty eight thousand six hundred forty six": "4,628,646",
    "seven hundred ninety six": "796",
    "six hundred sixty four": "664",
    "five thousand forty": "5,040",
    "four hundred thirty seven": "437",
    "five hundred two": "502",
    "two hundred eighty two million": "282 million",
    "one hundred eleven million": "111 million",
    "twenty three billion": "23 billion",
    "twenty eight": "28",
    "twenty one": "21",
    "forty seven": "47",
    "seventy nine": "79",
    "ninety eight": "98",
    "one hundred": "100",
    "forty six": "46",
}
# Split long clauses at a meaningful phrase. Each split keeps the next word's start time. Line keys
# repeat across films, so a split applies only where its phrase is in the line.
BREAK_BEFORE = {
    "tease": ["that keeps"], "future": ["we'd have"], "reverse": ["or force"],
    "inside": ["our opening"], "list": ["the winning moves"], "induct": ["and its"],
    "bridge": ["on every possible"], "checks": ["played every", "using its own"],
    "kernel": ["that a small"], "specific": ["and the next"], "gap": ["that the entire"],
    "size": ["with just"], "lose": ["on draw"], "share": ["with the same"],
    "even": ["and a minus"], "sound": ["that stays"], "cascade": ["keeps every"],
    "step": ["and ask"], "shortcut": ["than gaps"], "closed": ["and finish"],
}


# The shortest cue, in seconds, that stays a cue of its own.
SHORTEST = 0.9


# Words that belong to a spoken number. A phrase in NUMBERS becomes digits only when it is the whole
# number: "one hundred" inside "one hundred thirty seven" stays as words, since writing "100 thirty
# seven" would change what is said.
NUMBER_WORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
                "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
                "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million", "billion",
                "point", "a"}


def whole(match, text):
    """Whether a matched phrase stands alone: no number word joined to it on either side."""
    before, after = text[:match.start()], text[match.end():]
    prev = before.split()[-1].lower() if before.endswith(" ") and before.split() else ""
    nxt = after.split()[0].lower().rstrip(".,;:?!") if after.startswith(" ") and after.split() else ""
    return prev not in NUMBER_WORDS and (nxt not in NUMBER_WORDS or nxt == "a")


def display(text):
    for name, digits in NUMBERS.items():
        text = re.sub(r"\b" + name + r"\b", lambda m, t=text: digits if whole(m, t) else m.group(0), text, flags=re.I)
    return text


def timed_lines(key, text, times, duration):
    words = text.split()
    assert len(words) == len(times)
    cuts = {0, len(words)}
    for phrase in BREAK_BEFORE.get(key, []):
        if phrase in text:
            cuts.add(len(text[:text.index(phrase)].split()))
    for i, word in enumerate(words):
        if word.endswith((".", "?")) and len(" ".join(words[:i+1])) > 13:
            cuts.add(i+1)
    positions = sorted(cuts)
    fits = lambda a, b: all(len(line) <= MAX_LINE for line in wrap(display(" ".join(words[a:b])).split()).splitlines())

    def halves(a, b):
        """A long clause in two near its middle (preferring a comma); again while a half cannot fit in two lines."""
        split = min(range(a+1,b), key=lambda j: abs(j-(a+b)/2) - 3*words[j-1].endswith(","))
        return [g for part in [(a,split),(split,b)] for g in (halves(*part) if not fits(*part) and part[1] - part[0] > 1 else [part])]

    groups = []
    for a,b in zip(positions, positions[1:]):
        segment = display(" ".join(words[a:b]))
        if len(segment) > 76:
            groups.extend(halves(a, b))
        else:
            groups.append((a,b))
    # A cue too short to read (a one-word sentence such as "Four.") joins the cue after it, or the one
    # before it at the end of a line.
    end = lambda b: times[b] if b < len(words) else duration
    merged, start = [], None
    for a, b in groups:
        a = a if start is None else start
        if end(b) - times[a] < SHORTEST and b < len(words):
            start = a
            continue
        start = None
        merged.append((a, b))
    if len(merged) > 1 and end(merged[-1][1]) - times[merged[-1][0]] < SHORTEST:
        (a, _), (_, b) = merged[-2], merged.pop()
        merged[-1] = (a, b)
    for a,b in merged:
        segment = display(" ".join(words[a:b]))
        yield times[a], end(b), wrap(segment.split())


def build_srt(chapters, text, cues):
    """
    The SRT for `chapters`, played back to back. Each chapter is (line starts, seconds): the
    starts are the (key, start) pairs its scene recorded. `text` maps a line's key to its words
    and `cues` to its length and word times.
    """
    entries = []
    offset = 0
    for starts, duration in chapters:
        for key, start in starts:
            base = offset + start
            for a, b, t in timed_lines(key, text[key], cues[key]["starts"], cues[key]["seconds"]):
                entries.append((base + a, base + b, t))
        offset += duration
    result = []
    for i, (a, b, t) in enumerate(entries):
        end = min(entries[i + 1][0] - .04 if i + 1 < len(entries) else offset, max(b, a + 1))
        assert a < end and all(len(line) <= MAX_LINE for line in t.splitlines()), (a, end, t)
        result.append(f"{i + 1}\n{stamp(a)} --> {stamp(end)}\n{t}\n\n")
    spoken = " ".join(text[key] for starts, _ in chapters for key, _ in starts)
    assert not differences(spoken, " ".join(t for _, _, t in entries))
    return "".join(result)
