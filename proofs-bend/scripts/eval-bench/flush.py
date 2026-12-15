"""Reference flush game and a port of G.play, for the w2 checker-throughput measurement.

Shapes are decoded from proofs-bend/Tetris/Game.bend (G.shape). A flush move
drops a piece whose bottom profile fits the surface exactly; then the rows
below the lowest column clear (subtract the minimum height).
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = os.path.join(os.environ["EVAL_PROJ"], "Tetris", "Game.bend")  # run.sh sets EVAL_PROJ
KINDS = ["O", "I", "S", "Z", "T", "L", "J"]
ROTS = ["R0", "R90", "R180", "R270"]


def load_shapes():
    src = open(GAME).read()
    consts = {m.group(1): int(m.group(2)) for m in
              re.finditer(r"def (col_\d{4})\(\) -> U32:\s*\n\s*(\d+)", src)}
    table = {}
    for m in re.finditer(r"case (\w)\{\} (\w+\{\}|_):\s*\n\s*Shape\{([^}]*)\}", src):
        kind, rot, body = m.group(1), m.group(2), m.group(3)
        parts = [p.strip() for p in body.split(",")]
        words = [0 if p == "0" else consts[p[:-2]] for p in parts[:4]]
        width = int(parts[4][:-1])
        rots = ROTS if rot == "_" else [rot[:-2]]
        for r in rots:
            table[(kind, r)] = (words, width)
    return table


def column_profile(word):
    """(bottom, top) of a shape column word: cells are bits 28..31, bit 28+r is row r."""
    rows = [r for r in range(4) if word >> (28 + r) & 1]
    assert rows == list(range(rows[0], rows[-1] + 1))
    assert word & 3 == rows[0]
    return rows[0], rows[-1] + 1


def flush_shapes():
    """Distinct shapes in kind order, rotations R0..R270, first occurrence kept.
    Each shape: (kind, rotation, width, [(e_c, k_c)]) with e_c = 3 - bottom_c and
    k_c = cells in column c. Flush iff h[x+c] + e_c is the same for every c."""
    table = load_shapes()
    out = []
    for kind in KINDS:
        seen = set()
        for r in ROTS:
            words, width = table[(kind, r)]
            key = tuple(words)
            if key in seen:
                continue
            seen.add(key)
            cols = []
            for c in range(width):
                b, t = column_profile(words[c])
                cols.append((3 - b, t - b))
            assert all(w == 0 for w in words[width:])
            out.append((kind, r, width, cols))
    return out


SHAPES = flush_shapes()


def play(h, sid, x):
    """Flush play on a tuple of ten heights. None when not flush or out of range."""
    kind, rot, width, cols = SHAPES[sid]
    if x > 10 - width:
        return None
    t = h[x] + cols[0][0]
    for c, (e, k) in enumerate(cols):
        if h[x + c] + e != t:
            return None
    h2 = list(h)
    for c, (e, k) in enumerate(cols):
        h2[x + c] += k
    m = min(h2)
    return tuple(v - m for v in h2)


def moves_of_kind(kind):
    for sid, (k, rot, width, cols) in enumerate(SHAPES):
        if k == kind:
            for x in range(0, 11 - width):
                yield sid, x


def search(inv, h, mask, stats):
    """AND over kinds left (order O..J), OR over moves (shape order, column 0..9).
    stats[0] counts nodes (calls on a board), stats[1] counts play calls."""
    stats[0] += 1
    if mask == 0:
        return inv(h)
    for i, kind in enumerate(KINDS):
        if mask >> i & 1:
            found = False
            for sid, x in moves_of_kind(kind):
                stats[1] += 1
                s = play(h, sid, x)
                if s is not None and search(inv, s, mask & ~(1 << i), stats):
                    found = True
                    break
            if not found:
                return False
    return True


def inv6(h):
    return all(v <= 6 for v in h)


# ---- port of G.play (Tetris/Game.bend) on bit columns, for cross-checking ----

def g_height(bits):
    return bits.bit_length()


def g_play(cols, kind, rot, x):
    words, width = G_TABLE[(kind, rot)]
    if x > 10 - width:
        return "Invalid"
    win = [cols[x + c] if x + c < 10 else 0 for c in range(4)]

    def dist(s, bits):
        if s == 0:
            return 32
        return max(0, 28 + (s & 3) - g_height(bits))
    shift = min(dist(words[c], win[c]) for c in range(4))
    new = [win[c] | ((words[c] & 0xF0000000) >> shift) for c in range(4)]
    out = list(cols)
    for c in range(4):
        if x + c < 10:
            out[x + c] = new[c]
    full = 0xFFFFFFFF
    for v in out:
        full &= v
    lines = 0
    mask = full
    for _ in range(4):
        if mask == 0:
            break
        keep = (1 << ((mask & -mask).bit_length() - 1)) - 1
        coll = lambda b: (b & keep) | ((b >> 1) & ~keep & 0xFFFFFFFF)
        mask = coll(mask)
        out = [coll(v) for v in out]
        lines += 1
    if any(v >> 20 for v in out):
        return "TopOut"
    return tuple(out), lines


G_TABLE = load_shapes()


def heights_to_cols(h):
    return tuple((1 << v) - 1 for v in h)


def cols_to_heights(cols):
    h = []
    for v in cols:
        if v & (v + 1):
            return None  # a hole
        h.append(v.bit_length())
    return tuple(h)


def cross_check(n, seed=1):
    """Compare flush play with the G.play port on n random hole-free boards
    (min height 0, heights <= 15), every rotation and column."""
    import random
    rnd = random.Random(seed)
    agree = flush_moves = nonflush_holefree = 0
    for _ in range(n):
        h = [rnd.randint(0, rnd.choice([3, 6, 10, 15])) for _ in range(10)]
        h[rnd.randrange(10)] = 0
        h = tuple(h)
        for kind in KINDS:
            for rot in ROTS:
                words, width = G_TABLE[(kind, rot)]
                sid = next(i for i, s in enumerate(SHAPES)
                           if s[0] == kind and [ (3 - column_profile(words[c])[0],
                              column_profile(words[c])[1] - column_profile(words[c])[0])
                              for c in range(width)] == s[3])
                for x in range(10):
                    g = g_play(heights_to_cols(h), kind, rot, x)
                    f = play(h, sid, x)
                    if f is not None:
                        flush_moves += 1
                        assert g not in ("Invalid", "TopOut"), (h, kind, rot, x, g)
                        gh = cols_to_heights(g[0])
                        assert gh == f, (h, kind, rot, x, gh, f)
                        placed = list(h)
                        for c in range(SHAPES[sid][2]):
                            placed[x + c] += SHAPES[sid][3][c][1]
                        assert g[1] == min(placed), (h, kind, rot, x, g[1])
                        agree += 1
                    elif g not in ("Invalid", "TopOut") and cols_to_heights(g[0]) is not None:
                        nonflush_holefree += 1
    return agree, flush_moves, nonflush_holefree


if __name__ == "__main__":
    for s in SHAPES:
        print(s)
    print("shapes", len(SHAPES), "placements", sum(11 - s[2] for s in SHAPES))
    print("cross-check (agree, flush moves, non-flush moves giving hole-free boards):",
          cross_check(3000))
