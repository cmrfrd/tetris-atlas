"""Check the numbers behind the census film against the ledger, and write what its scenes draw.

    python3 src/films/census-bounds/tools/check.py [path to the tetris-proofs checkout]

Reads the ledger in proofs/CENSUS.md and checks every bound the film shows (L0 to L11, U0 to U9),
the sizes the narration quotes (the 202-row table, the 128,202 caps, the 592,012 pairs, the
447,679,110 triples, about six hours), and the exact forms of U2 and U3. Replays the film's 14-move
word from L1's table with the board model (tools/model.py) on three different stacks, checking that
it clears five rows and leaves the same new row on each, and the stack itself untouched. The split of
each lower bound into stack rows and top rows is the earlier census film's; it is checked to add up to
the ledger. Ten moves of a real game give a board that is certainly reachable. The ledger's later rows (beyond the film's script) are recorded for the author.
Writes src/films/census-bounds/data/census.json.
"""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

FILM = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FILM.parents[2] / "tools"))
from model import FOURS_GAME, Sim  # noqa: E402

OUT = FILM / "data/census.json"
L = {0: 0.0, 1: 136.855, 2: 164.101, 3: 191.849, 4: 195.016, 5: 195.414, 6: 196.176,
     7: 196.587, 8: 196.682, 9: 196.751, 10: 196.846, 11: 197.020}
U = {0: 200.0, 1: 199.0, 2: 198.972, 3: 198.945, 5: 197.983, 6: 197.877, 7: 197.775, 8: 197.675, 9: 197.568}
# Each lower bound split by rows: (stack layers, stack bits, top rows, top bits), from the earlier census film.
ROWS = {
    0: (18, 0.0, 2, 0.0), 1: (18, 136.855, 2, 0.0), 2: (18, 164.101, 2, 0.0),
    3: (18, 177.455, 2, 14.394), 4: (18, 179.355, 2, 15.661), 5: (18, 179.776, 2, 15.638),
    6: (17, 169.391, 3, 26.785), 7: (17, 169.789, 3, 26.799), 8: (17, 169.789, 3, 26.893),
    9: (17, 169.952, 3, 26.799), 10: (17, 169.952, 3, 26.893), 11: (17, 169.952, 3, 27.068),
}
# A 14-move word from L1's table: it rests only on column 4 and leaves #####...#. on top.
WORD = [("I", 0, 1), ("O", 0, 0), ("Z", 0, 4), ("S", 0, 2), ("T", 0, 6), ("J", 2, 7), ("L", 2, 2),
        ("O", 0, 5), ("Z", 1, 0), ("J", 2, 7), ("I", 0, 4), ("S", 0, 2), ("T", 3, 8), ("L", 2, 0)]
# Three stacks, top row first; each has column 4 filled in its top row.
STACKS = [["##.###.#.#", "#.#######.", "####.#####"], ["#.#.#####.", "#####.##..", "##.#######"], ["...##.#..#", "#.#######.", "######.###"]]


def cells_of(pattern):
    return sorted([c, len(pattern) - 1 - i] for i, line in enumerate(pattern) for c, ch in enumerate(line) if ch == "#")


def play(pattern):
    sim = Sim()
    sim.bag = set("OISZTLJ")
    sim.cells = {(c, r): "#" for c, r in cells_of(pattern)}
    steps, clears = [], 0
    for move in WORD:
        landed, full = sim.place(move)
        sim.clear(full)
        clears += len(full)
        steps.append(dict(piece=move[0], cells=sorted([c, r] for c, r in landed), clears=list(full)))
    return sim, steps, clears


def main(proofs):
    ledger = (Path(proofs) / "proofs/CENSUS.md").read_text()
    commit, date = subprocess.run(["git", "-C", str(proofs), "log", "-1", "--format=%H %cs", "--", "proofs/CENSUS.md"],
                                  capture_output=True, text=True, check=True).stdout.split()
    rows = {m.group(1): (m.group(2).strip(), float(m.group(3)), m.group(4)) for m in
            re.finditer(r"^\| (L\d+|U\d+)[^|]*\| ([^|]+) \| ([\d.]+) \| ([^\n]*)$", ledger, re.M)}
    for k, v in L.items():
        assert rows[f"L{k}"][1] == v, (k, rows[f"L{k}"])
    for k, v in U.items():
        assert rows[f"U{k}"][1] == v, (k, rows[f"U{k}"])
    assert abs(math.log2((1023 ** 20 + 1) // 2) - U[2]) < 5e-4
    assert abs(math.log2(sum((1022 ** h + (-2) ** h) // 2 for h in range(21))) - U[3]) < 5e-4
    for needle in ["202-row gadget table", "128202 certified two-row caps", "592012 pairs", "447679110 triples", "about 6 hours to build",
                   "1009-1016 of 1022 rows"]:
        assert needle in ledger, needle
    # The sizes the film writes on screen, each found in the ledger above. The mirrored layers reach 1009 to 1016 rows
    # per state; the narration's "about one thousand ten" is the one the film shows.
    sizes = dict(patterns=1022, table=202, caps=128202, pairs=592012, triples=447679110, hours=6, mirrored=1010)
    assert sizes["patterns"] == 2 ** 10 - 2 and 1009 <= sizes["mirrored"] <= 1016
    for k, (layers, stack, top, cap) in ROWS.items():
        assert abs(stack + cap - L[k]) < 2e-3, k
    assert all(abs(ROWS[k][1] - 17 * math.log2(1022)) < 1e-3 for k in (9, 10, 11))
    played = []
    for pattern in STACKS:
        sim, steps, clears = play(pattern)
        assert clears == 5
        assert sorted([c, r] for c, r in sim.cells if r < 3) == cells_of(pattern), "the word must leave the stack untouched"
        assert sorted(c for c, r in sim.cells if r == 3) == [0, 1, 2, 3, 4, 8] and max(r for _, r in sim.cells) == 3
        played.append(dict(stack=cells_of(pattern), steps=steps))
    later = {k: rows[k][1] for k in rows if int(k[1:]) > (11 if k[0] == "L" else 9)}
    real = Sim()
    reachable = []
    for move in FOURS_GAME[:10]:
        landed, full = real.place(move)
        real.clear(full)
        reachable.append(dict(piece=move[0], cells=sorted([c, r] for c, r in landed), clears=list(full)))
    data = dict(lower=L, upper=U, rows=ROWS, maxRow=math.log2(1022), words=played, reachable=reachable,
                source=dict(path="proofs/CENSUS.md", commit=commit, date=date), later=later, sizes=sizes)
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"ledger at {commit[:8]} ({date}) matches L0-L11 and U0-U9; the word clears 5 rows on all 3 stacks; "
          f"later rows: {later}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else FILM.parents[6] / "tetris-atlas-proofs")
