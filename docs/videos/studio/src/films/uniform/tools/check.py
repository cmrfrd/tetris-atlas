"""Check what the "why random pieces always lose" slides draw, and write it.

    python3 src/films/uniform/tools/check.py <tetris.ps> [path to the tetris-proofs checkout]

The slides (src/films/uniform/) lay out Heidi Burgiel's argument that a game whose pieces are drawn
independently and uniformly ends with probability 1. Everything they show is made or read here:

* The paper. `tetris.ps` is the author's own preprint of "How to Lose at Tetris", fetched from
  http://www.geom.uiuc.edu/java/tetris/tetris.ps (The Geometry Center; the page that links it,
  http://www.geom.uiuc.edu/java/tetris/, calls it "a PostScript preprint of the author's research
  paper"). The file is checked against the hash below, then Ghostscript draws its pages and
  ImageMagick cuts them, with nothing added: the whole first page, pages 1 to 3 at reading size
  (for the scroll to Theorem 1), and the lines of Theorem 2 on page 6. The published version is
  The Mathematical Gazette 81 (491), July 1997, pages 194 to 200, doi 10.2307/3619195 (Crossref and
  the publisher's page, read on 2026-12-22); its opening paragraphs, the only part the publisher
  shows, match the preprint's.
* The lane play. S and Z alternate, starting with S. Every piece is placed upright in one of the
  five two-column lanes, the way the paper's proof and its Figure 3 describe: the two left lanes
  take Z, the three right lanes take S, and each piece goes to the lowest lane of its own kind. The
  board model (tools/model.py) drops every piece and clears every full row. The play stops at the
  first piece that no longer fits in a lane of its own kind; that piece then goes on the lowest
  lane of the other kind, and the two cells it leaves empty under itself are recorded.
* The Lean statement. `bfu_sz_lost_alternating` is read, as written, from
  proofs/Proofs/Bridges/BurgielFull.lean on the branch tetris-proofs (with git, so nothing is
  checked out). The Burgiel files are checked for skipped proofs. Nothing is built.
* The example draw: eighteen pieces from Python's `random.Random(1997)`, each `randrange(7)` into
  I J L O S T Z.
* The two-bag example: nine hand-picked placements for the orders I O T J L S Z and S Z ...,
  replayed on the board model, and a count over every way three bags in a row can hold their S
  and Z, for the longest stretch of S and Z a seven-bag can deal.

Writes src/films/uniform/data/uniform.json and the images in src/films/uniform/assets/paper/.
"""
import hashlib
import itertools
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

FILM = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FILM.parents[2] / "tools"))
from model import Sim  # noqa: E402

OUT = FILM / "data/uniform.json"
PAPER = FILM / "assets/paper"

PREPRINT = dict(
    url="http://www.geom.uiuc.edu/java/tetris/tetris.ps",
    page="http://www.geom.uiuc.edu/java/tetris/",
    sha256="6920d881362d44ceafd7341751f7a537b1bebb076d41440b62675bf91b4e4bd3",
    host="The Geometry Center",
    year=1996,  # "TeX output 1996.01.24" and "CreationDate: Sat Feb  3 16:04:18 1996" in the file
    pages=7,
)
CITATION = dict(
    title="How to Lose at Tetris", author="Heidi Burgiel", journal="The Mathematical Gazette",
    volume=81, issue=491, month="July", year=1997, pages=[194, 200], doi="10.2307/3619195",
)
# The paper's own words, typed from the preprint and checked by eye against the cut images.
QUOTES = dict(
    theorem1="The Tetris game consisting of only Z-tetrominoes alternating orientation will always end before 70,000 tetrominoes have been played.",
    theorem2="Almost all Tetris games must eventually end.",
    proof2="A randomly generated infinite string of tetrominoes will, with probability one, contain any given finite sequence of tetrominoes.",
)
# Numbers the paper gives: the bound in Theorem 1 as stated and as its proof counts it (page 4), the run that ends a
# game from any board (page 6), and the most pieces a lane player can place before a hole must form (page 4).
NUMBERS = dict(stated=70_000, counted=69_600, fromAnyBoard=127_200, beforeAHole=240)

# The pages are drawn at 216 dots an inch: three pixels to the point, so the paper's 10 pt text is 30 px.
DPI, THUMB_DPI = 216, 144
# The text column, with 4 pt of margin each side: 352 pt of the 612 pt page.
COLUMN = dict(left=390, width=1056)
PAGE_HEIGHT = 11 * DPI
# Rows of pixels on those pages, read off the drawn pages.
TITLE = dict(page=1, top=370, bottom=540)  # the title and the author's name
# The two lines of Theorem 1, and how far across the statement runs on each (from "The Tetris game" to "played.").
THEOREM_1 = dict(page=3, top=646, bottom=720, across=[[194, 1050], [10, 910]])
THEOREM_2 = dict(page=6, top=494, bottom=751)  # Theorem 2 and the first five lines of its proof
# "with proba-" at the end of the proof's first line and "bility one," at the start of its second: [left, right, top, bottom]
# in the cut of Theorem 2.
PROBABILITY_ONE = [[890, 1050, 78, 116], [10, 152, 114, 152]]

BRANCH = "tetris-proofs"
LEAN = "proofs/Proofs/Bridges/BurgielFull.lean"
BURGIEL_FILES = ["BurgielFull", "BurgielPotential", "BurgielTops", "BurgielWindow", "BurgielPlay", "BurgielDichotomy", "BurgielLanes"]
LEAN_NAMES = ["bfu_sz_lost", "bfu_not_solvable", "bfu_sz_lost_alternating", "bfu_sz_lost_from"]

Z_LANES, S_LANES = [0, 1], [2, 3, 4]
UPRIGHT = 1  # the rotation that stands an S or a Z two columns wide
SEED, DRAWS = 1997, 18
BAG = "IJLOSTZ"
# Two bags in a row whose S and Z meet: the first ends S, Z and the second starts S, Z.
FIRST, SECOND = "IOTJLSZ", "SZIOTJL"
TWO_BAGS = [("I", 0, 5), ("O", 0, 7), ("T", 2, 2), ("J", 0, 4), ("L", 1, 0), ("S", 0, 1), ("Z", 0, 4), ("S", 1, 0), ("Z", 0, 1)]


class Board(Sim):
    """The board model without a bag: any piece may come, and a board may be looked at once it is lost."""

    def place(self, move):
        self.bag = set(BAG)
        return super().place(move)

    def clear(self, full):
        self.cells = {(c, r - sum(f < r for f in full)): piece for (c, r), piece in self.cells.items() if r not in full}

    def copy(self):
        other = Board()
        other.cells = dict(self.cells)
        return other

    @property
    def lost(self):
        """Blocks above the top after the rows clear."""
        return any(r >= 20 for _, r in self.cells)

    @property
    def holes(self):
        return sorted([c, r] for c in range(10) for r in range(self.height(c)) if (c, r) not in self.cells)


def step(board, move):
    landed, full = board.place(move)
    board.clear(full)
    return dict(piece=move[0], cells=sorted([c, r] for c, r in landed), clears=list(full))


def lowest(board, lanes):
    return min(lanes, key=lambda k: (max(board.height(2 * k), board.height(2 * k + 1)), k))


def lane_play():
    """S and Z in turn, each upright on the lowest lane of its own kind, until one no longer fits."""
    board, steps = Board(), []
    while True:
        piece = "SZ"[len(steps) % 2]
        move = (piece, UPRIGHT, 2 * lowest(board, S_LANES if piece == "S" else Z_LANES))
        trial = board.copy()
        step(trial, move)
        if trial.lost:
            break
        steps.append(step(board, move))
        # Like stacks on like with no gap: the only empty cells under a piece are the five on the floor.
        assert len(board.holes) <= 5 and all(r == 0 for _, r in board.holes), board.holes
    before = board.holes
    heights = [board.height(c) for c in range(10)]
    forced_lane = lowest(board, Z_LANES if piece == "S" else S_LANES)
    forced = step(board, (piece, UPRIGHT, 2 * forced_lane))
    assert not board.lost and not forced["clears"]
    new = [hole for hole in board.holes if hole not in before]
    # The paper, page 4: "a hole two cells deep and one cell wide forms in the rightmost row of the lane".
    assert piece == "Z" and len(new) == 2 and new[0][0] == new[1][0] == 2 * forced_lane + 1 and new[1][1] == new[0][1] + 1, new
    assert len(steps) < NUMBERS["beforeAHole"]
    return dict(zLanes=Z_LANES, sLanes=S_LANES, steps=steps, heights=heights, forced=forced, forcedLane=forced_lane, holes=new,
                cleared=sum(len(s["clears"]) for s in steps))


def longest_stretch():
    """The longest stretch of pieces that are all S or Z, over every way three bags in a row can hold theirs."""
    places = [(s, z) for s in range(7) for z in range(7) if s != z]
    best = 0
    for bags in itertools.product(places, repeat=3):
        marks = [False] * 21
        for i, (s, z) in enumerate(bags):
            marks[7 * i + s] = marks[7 * i + z] = True
        run = 0
        for mark in marks:
            run = run + 1 if mark else 0
            best = max(best, run)
    return best


def two_bags():
    assert [m[0] for m in TWO_BAGS] == list(FIRST + SECOND[:2])
    board = Board()
    steps = [step(board, move) for move in TWO_BAGS]
    assert not board.holes and not any(s["clears"] for s in steps) and not board.lost
    return dict(first=list(FIRST), second=list(SECOND), steps=steps, longest=longest_stretch())


def statement(text, name):
    start = text.index(f"theorem {name}")
    end = text.index(":=", start)
    return [line.rstrip() for line in text[start:end].rstrip().splitlines()]


def lean(proofs):
    git = lambda *args: subprocess.run(["git", "-C", str(proofs), *args], capture_output=True, text=True, check=True).stdout
    text = git("show", f"{BRANCH}:{LEAN}")
    commit, date = git("log", "-1", "--format=%H %cs", BRANCH, "--", LEAN).split()
    for name in LEAN_NAMES:
        assert re.search(rf"\btheorem {name}\b", text), name
    for name in BURGIEL_FILES:
        body = git("show", f"{BRANCH}:proofs/Proofs/Bridges/{name}.lean")
        assert not re.search(r"\b(sorry|admit|native_decide)\b|^axiom ", body, re.M), f"{name} skips a proof or leaves the kernel"
    lines = statement(text, "bfu_sz_lost_alternating")
    bound = int(re.search(r"∃ n ≤ (\d+),", " ".join(lines)).group(1))
    assert bound == 201 * (201 * 311) == 12_564_711
    return dict(statement=lines, bound=bound, source=dict(path=LEAN, branch=BRANCH, commit=commit, date=date))


def paper(ps):
    data = ps.read_bytes()
    assert hashlib.sha256(data).hexdigest() == PREPRINT["sha256"], "not the preprint these slides were checked against"
    assert f"%%Pages: {PREPRINT['pages']}".encode() in data[:400]
    PAPER.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        draw = lambda dpi, name: subprocess.run(
            ["gs", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-q", "-sDEVICE=pnggray", f"-r{dpi}", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
             f"-sOutputFile={scratch}/{name}-%d.png", str(ps)], check=True)
        cut = lambda source, box, name: subprocess.run(["magick", f"{scratch}/{source}", "-crop", box, "+repage", "-strip", str(PAPER / name)], check=True)
        draw(THUMB_DPI, "thumb")
        draw(DPI, "read")
        subprocess.run(["magick", f"{scratch}/thumb-1.png", "-strip", str(PAPER / "page-1.png")], check=True)
        for page in (1, 2, 3):
            cut(f"read-{page}.png", f"{COLUMN['width']}x{PAGE_HEIGHT}+{COLUMN['left']}+0", f"read-{page}.png")
        cut("read-6.png", f"{COLUMN['width']}x{THEOREM_2['bottom'] - THEOREM_2['top']}+{COLUMN['left']}+{THEOREM_2['top']}", "theorem-2.png")
    return dict(preprint=PREPRINT, citation=CITATION, quotes=QUOTES, numbers=NUMBERS,
                thumb=dict(width=round(8.5 * THUMB_DPI), height=11 * THUMB_DPI),
                read=dict(width=COLUMN["width"], pageHeight=PAGE_HEIGHT, pxPerPoint=DPI / 72, title=TITLE, theorem1=THEOREM_1),
                theorem2=dict(width=COLUMN["width"], height=THEOREM_2["bottom"] - THEOREM_2["top"], page=THEOREM_2["page"], probabilityOne=PROBABILITY_ONE))


def main(ps, proofs):
    rng = random.Random(SEED)
    draw = "".join(BAG[rng.randrange(7)] for _ in range(DRAWS))
    repeat = next(i for i in range(DRAWS - 1) if draw[i] == draw[i + 1])
    lanes = lane_play()
    bags = two_bags()
    assert bags["longest"] == 4
    data = dict(paper=paper(ps), lanes=lanes, lean=lean(proofs), draw=dict(seed=SEED, pieces=list(draw), repeat=repeat), bags=bags)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "\n")
    print(f"lane play: {len(lanes['steps'])} pieces fit, {lanes['cleared']} rows cleared, heights {lanes['heights']}; piece {len(lanes['steps']) + 1} "
          f"(Z) goes on lane {lanes['forcedLane']} and leaves holes {lanes['holes']}")
    print(f"draw (seed {SEED}): {draw}, first repeat at {repeat}")
    print(f"two bags: {FIRST} then {SECOND}; longest stretch of S and Z over three bags: {bags['longest']}")
    print(f"Lean: {data['lean']['source']['path']} at {BRANCH} {data['lean']['source']['commit'][:8]} ({data['lean']['source']['date']}), bound {data['lean']['bound']:,}")
    print(f"paper: images in {PAPER}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else FILM.parents[6] / "tetris-atlas-proofs")
