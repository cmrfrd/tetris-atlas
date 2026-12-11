#!/usr/bin/env python3
"""Turn committed strategy-table literals back into a table.txt.

    table-from-literal.py OUT_TABLE_TXT ROOTS_FILE LITERAL.bend [LITERAL.bend ...]

ROOTS_FILE lists the root boards (rows "1 c0 .. c9" or ten columns). The
entries of every literal (`T.Entry{G.State{G.Board{..}, mask}, T.Reply{..}}`,
moves written inline or as `move_rR_C()` references) are pooled; for each
root the walk from its full-bag state follows the stored moves, plays them
with a transcription of the game (search-c/complete.c `play`, itself a
transcription of Tetris/Game.bend) to get each successor, and writes the
R, E and L rows that scripts/gen-strategy-table.py and
scripts/gen-family-proof.py read. A root whose walk misses a stored state
is written as `no_strategy` with no edges.

This is a test helper for the regression of gen-family-proof.py. A wrong
transcription only yields a table that the Bend check rejects.
"""
import re
import sys

PIECES = "OISZTLJ"
MASK = {p: 1 << k for k, p in enumerate(PIECES)}
ROTS = {"R0": 0, "R90": 1, "R180": 2, "R270": 3}

C1000, C1100, C0100, C1111 = 2147483651, 3221225474, 1073741826, 4026531840
C0110, C1110, C0010 = 1610612737, 3758096385, 536870913
SHAPES = [
    [([C1100, C1100, 0, 0], 2)] * 4,
    [([C1000] * 4, 4), ([C1111, 0, 0, 0], 1), ([C1000] * 4, 4), ([C1111, 0, 0, 0], 1)],
    [([C0100, C1100, C1000, 0], 3), ([C1100, C0110, 0, 0], 2), ([C0100, C1100, C1000, 0], 3), ([C1100, C0110, 0, 0], 2)],
    [([C1000, C1100, C0100, 0], 3), ([C0110, C1100, 0, 0], 2), ([C1000, C1100, C0100, 0], 3), ([C0110, C1100, 0, 0], 2)],
    [([C1000, C1100, C1000, 0], 3), ([C0100, C1110, 0, 0], 2), ([C0100, C1100, C0100, 0], 3), ([C1110, C0100, 0, 0], 2)],
    [([C0100, C0100, C1100, 0], 3), ([C1110, C0010, 0, 0], 2), ([C1100, C1000, C1000, 0], 3), ([C1000, C1110, 0, 0], 2)],
    [([C1100, C0100, C0100, 0], 3), ([C0010, C1110, 0, 0], 2), ([C1000, C1000, C1100, 0], 3), ([C1110, C1000, 0, 0], 2)],
]
M32 = 0xFFFFFFFF


def height(bits):
    return bits.bit_length()


def play(board, piece, rot, column):
    words, width = SHAPES[piece][rot]
    if column > 10 - width:
        return None
    win = [board[column + k] if column + k < 10 else 0 for k in range(4)]
    shift = 32
    for k in range(4):
        if words[k]:
            shift = min(shift, max(0, 28 + (words[k] & 3) - height(win[k])))
    b = list(board)
    for k in range(4):
        if column + k < 10:
            b[column + k] = win[k] | ((words[k] & 0xF0000000) >> shift)
    mask = M32
    for c in b:
        mask &= c
    for _ in range(4):
        if mask == 0:
            break
        low = mask & -mask
        keep = low - 1
        mask = (mask & keep) | ((mask >> 1) & ~keep)
        b = [(c & keep) | ((c >> 1) & ~keep) for c in b]
    if any(c >> 20 for c in b):
        return None
    return tuple(b)


ENTRY = re.compile(r"T\.Entry\{G\.State\{G\.Board\{([0-9, ]+)\}, (\d+)\}, T\.Reply\{(.*?)\}\}\]?")
MOVE = re.compile(r"P\.AtlasMove\{G\.(R\d+)\{\}, (\d+)n|move_r(\d+)_(\d+)\(\)")


def read_literals(paths):
    table = {}
    for path in paths:
        text = open(path).read()
        for m in ENTRY.finditer(text):
            board = tuple(int(x) for x in m.group(1).split(","))
            mask = int(m.group(2))
            moves = []
            for mv in MOVE.finditer(m.group(3)):
                if mv.group(1):
                    moves.append((ROTS[mv.group(1)], int(mv.group(2))))
                else:
                    moves.append((int(mv.group(3)) // 90, int(mv.group(4))))
            if len(moves) != 7:
                sys.exit("table-from-literal: bad reply in " + path)
            table.setdefault((board, mask), moves)
    return table


def read_roots(path):
    out = []
    for raw in open(path):
        f = raw.split()
        if not f or f[0].startswith("#"):
            continue
        out.append(tuple(int(x) for x in f[-10:]))
    return out


def main(argv):
    if len(argv) < 4:
        sys.exit(__doc__)
    table = read_literals(argv[3:])
    roots = read_roots(argv[2])
    rows, ends, seen_end = [], [], set()
    for root in roots:
        edges, seen, stack, ok = [], set(), [(root, 127)], True
        while stack and ok:
            key = stack.pop()
            if key in seen:
                continue
            seen.add(key)
            if key not in table:
                ok = False
                break
            board, mask = key
            for k, p in enumerate(PIECES):
                if not mask & MASK[p]:
                    continue
                rot, col = table[key][k]
                nxt = play(board, k, rot, col)
                if nxt is None:
                    ok = False
                    break
                after = mask & ~MASK[p]
                edges.append("E %s %d %s %d %d %s %d" % (" ".join(map(str, board)), mask, p, rot, col,
                                                         " ".join(map(str, nxt)), after))
                if after == 0:
                    if nxt not in seen_end:
                        seen_end.add(nxt)
                        ends.append(nxt)
                else:
                    stack.append((nxt, after))
        if ok:
            rows.append("R %s won" % " ".join(map(str, root)))
            rows.extend(edges)
        else:
            rows.append("R %s no_strategy" % " ".join(map(str, root)))
    rows.extend("L " + " ".join(map(str, b)) for b in ends)
    with open(argv[1], "w") as f:
        f.write("\n".join(rows) + "\n")
    print("roots=%d edges=%d ends=%d" % (len(roots), sum(r.startswith("E") for r in rows), len(ends)), file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv)
