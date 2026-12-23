"""The game as `proofs/Proofs/Model` defines it, plus the two games from `CountSet.lean`."""

# Mirrors `Piece.shape` as (column, rowFromTop).
SHAPES = {
    "O": {0: [(0, 0), (0, 1), (1, 0), (1, 1)]},
    "I": {0: [(0, 0), (1, 0), (2, 0), (3, 0)], 1: [(0, 0), (0, 1), (0, 2), (0, 3)]},
    "S": {0: [(0, 1), (1, 0), (1, 1), (2, 0)], 1: [(0, 0), (0, 1), (1, 1), (1, 2)]},
    "Z": {0: [(0, 0), (1, 0), (1, 1), (2, 1)], 1: [(0, 1), (0, 2), (1, 0), (1, 1)]},
    "T": {
        0: [(0, 0), (1, 0), (1, 1), (2, 0)],
        1: [(0, 1), (1, 0), (1, 1), (1, 2)],
        2: [(0, 1), (1, 0), (1, 1), (2, 1)],
        3: [(0, 0), (0, 1), (0, 2), (1, 1)],
    },
    "L": {
        0: [(0, 1), (1, 1), (2, 0), (2, 1)],
        1: [(0, 0), (0, 1), (0, 2), (1, 2)],
        2: [(0, 0), (0, 1), (1, 0), (2, 0)],
        3: [(0, 0), (1, 0), (1, 1), (1, 2)],
    },
    "J": {
        0: [(0, 0), (0, 1), (1, 1), (2, 1)],
        1: [(0, 0), (0, 1), (0, 2), (1, 0)],
        2: [(0, 0), (1, 0), (2, 0), (2, 1)],
        3: [(0, 2), (1, 0), (1, 1), (1, 2)],
    },
}

FOURS_GAME = [
    ("I", 0, 1), ("T", 2, 5), ("O", 0, 8), ("L", 0, 1), ("S", 0, 4), ("Z", 1, 7), ("J", 3, 1),
    ("T", 0, 3), ("L", 3, 8), ("O", 0, 6), ("J", 0, 3), ("I", 0, 4), ("Z", 0, 7), ("S", 0, 5),
    ("J", 1, 1), ("I", 0, 1), ("S", 1, 8), ("T", 2, 1), ("O", 0, 4), ("Z", 0, 5), ("L", 2, 4),
    ("J", 2, 7), ("S", 1, 2), ("I", 1, 1), ("T", 2, 7), ("L", 2, 3), ("O", 0, 6), ("Z", 1, 2),
    ("S", 1, 8), ("O", 0, 4), ("Z", 1, 1), ("J", 2, 4), ("T", 1, 8), ("L", 3, 6), ("I", 1, 1),
    ("T", 0, 2), ("L", 2, 5), ("Z", 1, 8), ("J", 0, 2), ("I", 0, 3), ("S", 0, 7), ("O", 0, 1),
    ("J", 0, 5), ("O", 0, 3), ("I", 0, 6),
]

OPENING = [("L", 0, 0), ("J", 0, 3), ("I", 0, 6)]

TWOS_REST = [
    ("T", 2, 4), ("O", 0, 7), ("Z", 1, 1), ("S", 0, 3), ("L", 3, 8), ("Z", 1, 6), ("T", 0, 2),
    ("J", 1, 1), ("O", 0, 5), ("S", 1, 7), ("I", 1, 9), ("O", 0, 3), ("S", 0, 1), ("Z", 0, 4),
    ("J", 2, 6), ("L", 2, 1), ("I", 0, 4), ("T", 1, 7), ("I", 0, 1), ("O", 0, 5), ("T", 2, 1),
    ("L", 2, 4), ("Z", 1, 7), ("S", 1, 2), ("J", 0, 4), ("I", 1, 9), ("T", 0, 6), ("L", 3, 8),
    ("S", 1, 4), ("Z", 0, 5), ("O", 0, 8), ("J", 2, 5), ("I", 1, 1), ("S", 1, 2), ("T", 0, 2),
    ("J", 1, 1), ("L", 0, 4), ("O", 0, 7), ("Z", 1, 3), ("L", 3, 8), ("O", 0, 1), ("S", 0, 6),
    ("J", 1, 5), ("T", 0, 2),
]


def shape_up(piece, rot):
    """`Piece.shapeUp`: the lowest cell sits at row offset 0."""
    cells = SHAPES[piece][rot]
    top = max(row for _, row in cells)
    return [(col, top - row) for col, row in cells]


class Sim:
    """A board that separates `place` from the line clear, so scenes can animate each."""

    def __init__(self):
        self.cells = {}
        self.bag = set("OISZTLJ")

    @property
    def count(self):
        return len(self.cells)

    def height(self, col):
        return max((r + 1 for c, r in self.cells if c == col), default=0)

    def place(self, move):
        """Hard-drop a move. Returns its landed cells and the rows it filled."""
        piece, rot, col = move
        assert piece in self.bag, f"{piece} is not in {sorted(self.bag)}"
        self.bag = (self.bag - {piece}) or set("OISZTLJ")
        cells = shape_up(piece, rot)
        assert all(col + c < 10 for c, _ in cells)
        offset = max(max(self.height(col + c) - r, 0) for c, r in cells)
        landed = [(col + c, offset + r) for c, r in cells]
        self.cells.update((cell, piece) for cell in landed)
        rows = {r for _, r in self.cells}
        full = sorted(r for r in rows if all((c, r) in self.cells for c in range(10)))
        return landed, full

    def clear(self, full):
        self.cells = {
            (c, r - sum(f < r for f in full)): piece
            for (c, r), piece in self.cells.items()
            if r not in full
        }
        assert all(r < 20 for _, r in self.cells), "lost"


def play(moves, sim=None):
    sim = sim or Sim()
    counts = []
    for move in moves:
        sim.clear(sim.place(move)[1])
        counts.append(sim.count)
    return sim, counts


_, _fours = play(FOURS_GAME)
assert _fours == [4 * i for i in range(1, 46)]
_, _twos = play(OPENING + TWOS_REST)
assert _twos[2:] == [2 + 4 * i for i in range(45)]
