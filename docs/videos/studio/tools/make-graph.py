"""Derive the data behind the rate, corridor and graph slides from the certificate.

Reads the frozen family list and the strategy streams of the seven-bag
certificate; writes src/components/tetris/data/family.json and walk.json. Nothing is
searched: boards are counted and stored moves are replayed. Takes about
twenty seconds and needs no packages.

    python3 tools/make-graph.py [path to tetris-proofs-bend]
"""
from itertools import permutations
from pathlib import Path
import json
import random
import struct
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "src/components/tetris/data"
sys.path.insert(0, str(HERE))
from model import Sim, SHAPES, shape_up  # noqa: E402

ORDER = "IJLOSTZ"
MIRROR = dict(zip("IJLOSTZ", "ILJOZTS"))
# A bag adds 28 cells and a line removes 10, so the last digit of the cell count steps through these.
DIGITS = [0, 8, 6, 4, 2]
SIDE = 7**5  # addresses along each side of a map
BAGS = 15
# The first two orders are the ones the film follows; the rest are a fixed shuffle.
FIRST_ORDERS = ["LOIZJTS", "IJLOSTZ"]
SEED = 2026


def heights(masks):
    assert all(m & (m + 1) == 0 for m in masks), "a resting board has solid columns"
    return [m.bit_length() for m in masks]


def address(h):
    """Left five columns from the left wall inward give x; right five from the right wall inward give y."""
    x = y = 0
    for i in range(5):
        x = x * 7 + h[i]
        y = y * 7 + h[9 - i]
    return x, y


def family(cert):
    """Count the boards of the family by the last digit of their cell count, and index them for membership tests."""
    boards = {d: 0 for d in DIGITS}
    tallest = {d: 0 for d in DIGITS}
    members = bytearray(7**10 // 8 + 1)
    total = 0
    with (cert / "frozen.txt").open() as f:
        for line in f:
            h = [int(m).bit_length() for m in line.split()]
            digit = sum(h) % 10
            boards[digit] += 1
            tallest[digit] = max(tallest[digit], sum(h))
            key = address(h)[0] * SIDE + address(h[::-1])[0]
            members[key >> 3] |= 1 << (key & 7)
            total += 1
    assert total == 4628646 and sum(boards.values()) == total
    return boards, tallest, members


def is_member(members, h):
    key = address(h)[0] * SIDE + address(h[::-1])[0]
    return bool(members[key >> 3] & (1 << (key & 7)))


class Streams:
    """The strategy records: one per board or its mirror image, in board order across 47 files."""
    def __init__(self, cert):
        self.files = sorted((cert / "run/streams").glob("*.bin"))
        assert len(self.files) == 47
        self.firsts = []
        for path in self.files:
            with path.open("rb") as f:
                assert f.read(1) == b"R"
                self.firsts.append(struct.unpack("<10IQ", f.read(48))[:10])

    def record(self, root):
        index = max(i for i, first in enumerate(self.firsts) if first <= root)
        with self.files[index].open("rb") as f:
            while f.read(1) == b"R":
                *cols, length = struct.unpack("<10IQ", f.read(48))
                if tuple(cols) == root:
                    return f.read(length)
                f.seek(length, 1)
        raise ValueError(root)


def footprint(piece, rotation):
    return sum(1 << (4 * y + x) for x, y in shape_up(piece, rotation))


RANKS = {p: sorted(SHAPES[p], key=lambda r: footprint(p, r)) for p in ORDER}


def decode(root, data):
    """Every reply of one record: {(board, pieces left): {piece: (move, board after)}}."""
    stream = iter(data)
    seen = {}

    def walk(board, bag):
        if (board, bag) in seen:
            return
        replies = seen[board, bag] = {}
        for p in bag:
            code = next(stream)
            move = (p, RANKS[p][code >> 4], code & 15)
            sim = Sim()
            sim.cells = {(x, y): "_" for x, mask in enumerate(board) for y in range(mask.bit_length()) if mask & (1 << y)}
            sim.bag = set(bag)
            sim.clear(sim.place(move)[1])
            after = [0] * 10
            for x, y in sim.cells:
                after[x] |= 1 << y
            replies[p] = (move, tuple(after))
            if len(bag) > 1:
                walk(tuple(after), bag.replace(p, ""))

    walk(root, ORDER)
    assert next(stream, None) is None
    return seen


def main(research):
    cert = research / "artifacts/certificate"
    OUT.mkdir(exist_ok=True)
    boards, tallest, members = family(cert)
    streams = Streams(cert)
    rng = random.Random(SEED)
    cells = {}  # (column, row) -> (piece, number of the placement that put it there)
    placed = lines = 0
    bags = []
    for number in range(BAGS):
        order = FIRST_ORDERS[number] if number < len(FIRST_ORDERS) else "".join(rng.sample(ORDER, 7))
        board = [0] * 10
        for x, y in cells:
            board[x] |= 1 << y
        board = tuple(board)
        assert is_member(members, heights(board))
        flipped = board[::-1] < board
        root = board[::-1] if flipped else board
        seen = decode(root, streams.record(root))
        # Every board this bag can end on, over all 5,040 orders.
        ends = set()
        via = {}  # the first order, as the game deals it, that ends on each board
        for draw in permutations(ORDER):
            at, left = root, ORDER
            for p in draw:
                at, left = seen[at, left][p][1], left.replace(p, "")
            end = at[::-1] if flipped else at
            ends.add(end)
            # A record stored for the mirror image deals the mirror pieces.
            via.setdefault(tuple(heights(end)), "".join(MIRROR[p] for p in draw) if flipped else "".join(draw))
        assert all(is_member(members, heights(end)) for end in ends)
        # This game's order, replayed with the stored replies. A record stored for the mirror image is read in the mirror.
        at, left, steps = root, ORDER, []
        for p in order:
            stored = MIRROR[p] if flipped else p
            move, after = seen[at, left][stored]
            sim = Sim()
            sim.cells = {((9 - x if flipped else x), y): owner for (x, y), owner in cells.items()}
            sim.bag = set(left)
            landed, full = sim.place(move)
            placed += 1
            for cell in landed:
                sim.cells[cell] = (p, placed)
            sim.clear(full)
            cells = {((9 - x if flipped else x), y): owner for (x, y), owner in sim.cells.items()}
            lines += len(full)
            steps.append(dict(piece=p, cells=sorted([(9 - x if flipped else x), y] for x, y in landed), clears=full))
            at, left = after, left.replace(stored, "")
            assert len(cells) == 4 * placed - 10 * lines
        h = heights([sum(1 << y for x, y in cells if x == col) for col in range(10)])
        assert is_member(members, h) and sum(h) == len(cells) and tuple(h) in {tuple(heights(e)) for e in ends}
        # Six of the other boards this bag could have ended on, spread evenly through the sorted list.
        rest_of = sorted(tuple(heights(e)) for e in ends if tuple(heights(e)) != tuple(h))
        others = [list(rest_of[(2 * i + 1) * len(rest_of) // 12]) for i in range(6)]
        assert tuple(h) in via
        bags.append(dict(order=order, mirrored=flipped, landings=len(ends), steps=steps, others=others,
                         otherOrders=[via[tuple(o)] for o in others],
                         rest=sorted([x, y, p, n] for (x, y), (p, n) in cells.items()),
                         heights=h, cells=len(cells), lines=lines, digit=len(cells) % 10, address=list(address(h))))
        print(number + 1, order, "mirror" if flipped else "", h, len(cells), "cells", lines, "lines", len(ends), "landings")
    assert [b["digit"] for b in bags[:5]] == [8, 6, 4, 2, 0]
    (OUT / "family.json").write_text(json.dumps(dict(
        total=sum(boards.values()), side=SIDE,
        groups=[dict(digit=d, boards=boards[d], mostCells=tallest[d]) for d in DIGITS]), separators=(",", ":")) + "\n")
    (OUT / "walk.json").write_text(json.dumps(dict(seed=SEED, bags=bags), separators=(",", ":")) + "\n")
    print({d: boards[d] for d in DIGITS})


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[4] / "tetris-proofs-bend")
