"""Check the data behind the seven-bag film against the research checkout, and derive what the scenes draw.

Extracts two real records, replays their full trees, and checks the recorded results against
src/films/seven-bag/data/evidence.json (written on the first run, compared on every later one).
Also writes play.json beside it: the three sequences the film plays, move by move, with the
cells each piece lands on.

    python3 src/films/seven-bag/tools/check.py [path to tetris-proofs-bend]

No compiler, search, archive extraction or network access is needed.
"""
from collections import Counter
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import json
import re
import struct
import sys

FILM = Path(__file__).resolve().parent.parent
STUDIO = FILM.parents[2]
DATA = FILM / "data"
sys.path.insert(0, str(STUDIO / "tools"))
from model import Sim, SHAPES, shape_up

ORDER = "IJLOSTZ"
EMPTY = (0,) * 10
FIRST = (0, 3, 7, 7, 7, 1, 7, 1, 1, 1)
OTHER = (0, 1, 7, 15, 7, 1, 7, 1, 1, 1)


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        while block := f.read(1024 * 1024):
            h.update(block)
        return h.hexdigest()


def extract(path, start):
    with path.open("rb") as f:
        while f.read(1) == b"R":
            *cols, length = struct.unpack("<10IQ", f.read(48))
            if tuple(cols) == start:
                return f.read(length)
            f.seek(length, 1)
    raise ValueError(start)


def footprint(piece, rotation):
    return sum(1 << (4*y+x) for x, y in shape_up(piece, rotation))


def masks(cells):
    result = [0] * 10
    for x, y in cells:
        result[x] |= 1 << y
    return tuple(result)


def decode(root, data):
    ranks = {p: sorted(SHAPES[p], key=lambda r: footprint(p, r)) for p in ORDER}
    stream = iter(data)
    seen = {}

    def walk(board, bag):
        if (board, bag) in seen:
            return
        replies = seen[board, bag] = {}
        for p in bag:
            code = next(stream)
            move = (p, ranks[p][code >> 4], code & 15)
            sim = Sim()
            sim.cells = {(x, y): "base" for x, mask in enumerate(board)
                         for y in range(mask.bit_length()) if mask & (1 << y)}
            sim.bag = set(bag)
            landed, clears = sim.place(move)
            assert sim.count == sum(m.bit_count() for m in board) + 4
            sim.clear(clears)
            after = masks(sim.cells)
            left = bag.replace(p, "")
            replies[p] = (move, code, after, clears)
            if left:
                walk(after, left)

    walk(root, ORDER)
    assert next(stream, None) is None

    def follow(order):
        board, left, path = root, ORDER, []
        for p in order:
            move, code, board, clears = seen[board, left][p]
            left = left.replace(p, "")
            path.append(dict(move=move, byte=code, after=board, clears=clears, left=left))
        return path

    ends = Counter(follow(order)[-1]["after"] for order in permutations(ORDER))
    assert ends.total() == 5040
    print("positions, moves, distinct landings:", len(seen), len(data), len(ends))
    return follow, ends, len(seen)


def landings(start, path):
    """Each step of a replayed path as {piece, cells, clears}: the cells are where the piece lands, before any clear."""
    sim = Sim()
    sim.cells = {(x, y): "start" for x, mask in enumerate(start) for y in range(mask.bit_length()) if mask & (1 << y)}
    steps = []
    for step in path:
        landed, clears = sim.place(tuple(step["move"]))
        assert list(clears) == list(step["clears"])
        steps.append(dict(piece=step["move"][0], cells=sorted([x, y] for x, y in landed), clears=list(clears)))
        sim.clear(clears)
        assert masks(sim.cells) == tuple(step["after"])
    return steps


def main(root):
    cert = root / "artifacts/certificate"
    run = cert / "run"
    logs = cert / "verification-667847af"
    checksums = {f: h for h, f in (line.split() for line in (run / "streams.sha256").read_text().splitlines())}
    inputs = {}
    for name in ["streams/000.bin", "streams/007.bin"]:
        inputs[name] = digest(run / name)
        assert inputs[name] == checksums[name]
    inputs["frozen.txt"] = digest(cert / "frozen.txt")
    assert inputs["frozen.txt"] == "c2b7e0569bb72d520e01be95c4cd07aedf995ba751f7dfe50412e9c8a10a3aad"
    data = extract(run / "streams/000.bin", EMPTY)
    later = extract(run / "streams/007.bin", FIRST)
    play, one, n = decode(EMPTY, data)
    more, two, m = decode(FIRST, later)
    assert (len(data), n, len(one), one[FIRST]) == (4015, 2031, 502, 437)
    assert (len(later), m, len(two)) == (1241, 517, 79)
    # The record for our first landing: which file holds it, and how many boards its bag can end on.
    second_record = dict(file=7, moves=len(later), positions=m, landings=len(two))
    for seq in ["IJ", "JI"]:
        shared = play(seq)[-1]
        assert shared["after"] == (0, 1, 1, 1, 1, 0, 0, 0, 1, 7)
        assert shared["left"] == "LOSTZ"
    # The opening record: the first reply to each piece, and how much the record holds.
    firsts = [play(p)[0] for p in ORDER]
    opening = dict(orders=5040, moves=len(data), positions=n, landings=len(one), ours=one[FIRST])
    # The T's rotations in the order the certificate numbers them (by footprint), as cells from the bottom left.
    t_ranks = sorted(SHAPES["T"], key=lambda r: footprint("T", r))
    t_rotations = [sorted([x, y] for x, y in shape_up("T", r)) for r in t_ranks]
    a, b, c = play("LOIZJTS"), play("LOIZJST"), more("IJLOSTZ")
    assert a[:5] == b[:5] and a[-1]["after"] == FIRST and b[-1]["after"] == OTHER
    assert sum(len(k["clears"]) for k in c) == 4
    assert t_ranks[a[5]["byte"] >> 4] == a[5]["move"][1] and a[5]["byte"] & 15 == a[5]["move"][2]
    assert sum(col.bit_count() for col in c[-1]["after"]) == 6
    # Check every distinct landing of both records against the actual frozen list.
    needed = {(" ".join(map(str, board))).encode() for board in set(one) | set(two) | {EMPTY}}
    with (cert / "frozen.txt").open("rb") as f:
        for count, line in enumerate(f, 1):
            needed.discard(line.strip())
    assert not needed and count == 4628646
    print("All 10,080 paths terminate in frozen.txt")
    rust, bend = [(logs / f"full.{lang}").read_text().splitlines() for lang in ("rust", "bend")]
    assert len(rust) == len(bend) == 48
    assert [s.replace("RUST_", "BEND_") for s in rust[:-1]] == bend[:-1]
    assert rust[-1].startswith("RUST_FULL_OK") and bend[-1].startswith("BEND_FULL_OK")
    receipts = [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", s)) for s in rust[:-1]]
    assert sum(r["edges"] for r in receipts) == 6119978143
    assert sum(r["roots"] for r in receipts) == 2314655
    assert all(r["family"] == count for r in receipts)
    assert 2 * 2314655 - 664 == count
    streams = sorted((run / "streams").glob("*.bin"))
    assert len(streams) == 47
    certificate = dict(family=count, records=2314655, self_mirror=664, files=len(streams))
    controls = (logs / "controls.log").read_text()
    assert controls.count("REJECTED ") == 21 and "REJECTED bend/missing" in controls
    assert "BEND_COVERAGE_OK family=4628646 roots=2314655 domain=282475249" in controls
    assert "FAMILY_CONTROLS_OK" in controls
    # What the two replays and the control runs measured.
    assert re.search(r"^RUST_FULL_OK .* streams=47 roots=2314655 symmetric=664 .* edges=6119978143 ", rust[-1] + " ")
    rejected = re.findall(r"^REJECTED (\w+)/(\w+)$", controls, re.M)
    assert len(rejected) == 21 and {("rust", k) for k in ["dropmove", "endout", "droproot"]} <= set(rejected)
    checks = dict(moves=6119978143, patterns=282475249, rejected=len(rejected), kinds=sorted({k for _, k in rejected}))
    print("47 matching archived Rust and native Bend receipts, 21 control rejections")
    search = root / "artifacts/director/symbolic/p"
    stages = [111004537]
    for log in ["sky6e.log", "sky6e-r14.log"]:
        stages += [int(v) for v in re.findall(r"^ROUND \d+ live=(\d+)", (search / log).read_text(), re.M)]
    assert len(stages) == 33 and stages[-3:] == [4628648, 4628646, 4628646]
    assert (7**10+1-6**10)//2 == stages[0]
    # Figures the film quotes about the search itself.
    holes = sum(any(m & (m + 1) for step in play(order) for m in step["after"]) for order in permutations(ORDER))
    assert holes == 2887
    first, last = [(search / log).read_text() for log in ["sky6e.log", "sky6e-r14.log"]]
    pairs = int(re.search(r"PRUNE_CUT round=1 .*? of (\d+) ", first).group(1))
    assert pairs == 55506784 and "4 bits per index" in first
    decided = [int(v) for v in re.findall(r"^ROUND \d+ .*decided=(\d+)", last, re.M)]
    assert decided[-1] == 46
    # Six processes ran the search: three stopped at their time limit, two finished a pass, one ran the last phase.
    seconds = ([float(v) for v in re.findall(r"^PRUNE_CUT .* secs=([\d.]+)", first, re.M)]
               + [float(v) for v in re.findall(r"^ROUND (?:1|14) .* secs=([\d.]+)", first, re.M)]
               + [float(re.search(r"PRUNE_FIXED_POINT .* secs=([\d.]+)", last).group(1))])
    assert len(seconds) == 6 and 11.5 < sum(seconds) / 3600 < 12
    status = " ".join((root / "proofs-bend/STATUS.md").read_text().split())
    lower = [[3, 4, 989527], [4, 9, 8717049], [5, 28, 25350275]]
    assert "(989,527 boards)" in status and "PRUNE_FIXED_POINT live=0 root=out H=20 K=127 rounds=4" in status
    assert "up to height 4: empty after nine rounds" in status and "8,717,049 boards of both parities" in status
    assert "up to height 5: empty after 28 rounds" in status and "25,350,275 boards" in status
    assert "Sample of 300 hole-free boards with heights up to 3, seven kinds, 20 rows: 68 winners both times; 151 seconds" in status
    assert "36.7 million states before, 10.5 seconds" in status
    # Every one of the six runs used ten threads.
    assert re.findall(r"^PRUNE H=.* threads=(\d+) ", first + last, re.M) == ["10"] * 6
    assert "makes different orders meet in the memo | 25% |" in status
    # The forward search that came first: solved starts, starts still pending, and what pruning the solved ones left.
    assert "| height ≤ 6, holes ≤ 2 | 10,390 | 9,854 | 536 | 1,543,768 | 9,854 → 2 → 0 |" in status
    forward = dict(solved=9854, pending=1543768, pruned=[9854, 2, 0])
    # The smaller game the method was tried on first: five kinds of piece, four rows.
    assert "PRUNE_FIXED_POINT live=796 rounds=2 checks=796 entry=WON" in status and "| O, I, S, L, J, cap 4 | 582,129 |" in status
    smaller = dict(kinds="OISLJ", rows=4, family=796)
    facts = dict(holes=holes, pairs=pairs, last_decided=decided[-1], hours=round(sum(seconds) / 3600, 1),
                 lower=lower, hole_cut=[151, 10.5, 300, 68], hint_saving=25, forward=forward, smaller=smaller)
    result = dict(sha256=inputs, t_first=a, s_first=b, second=c, stages=stages,
                  digests=[r["digest"] for r in receipts], samples=list(sorted(one))[::21], search=facts,
                  opening=opening, certificate=certificate, second_record=second_record, checks=checks)
    text = json.dumps(result, indent=1) + "\n"
    path = DATA / "evidence.json"
    if path.exists():
        assert path.read_text() == text, "Source data changed since the cut"
    else:
        path.write_text(text)
    for seq in (a, b, c):
        print([(step["move"], hex(step["byte"]), step["clears"]) for step in seq], seq[-1]["after"])
    # The same three sequences as the scenes draw them: where each piece lands, and the rows it clears.
    plays = dict(tFirst=landings(EMPTY, a), sFirst=landings(EMPTY, b), second=landings(FIRST, c),
                 firsts=[landings(EMPTY, [f])[0] for f in firsts], ij=landings(EMPTY, play("IJ")),
                 ji=landings(EMPTY, play("JI")), tRotations=t_rotations)
    (DATA / "play.json").write_text(json.dumps(plays, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else STUDIO.parents[3] / "tetris-proofs-bend")
