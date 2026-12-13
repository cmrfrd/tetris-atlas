"""Independent replay of a `symbolic share` certificate dump (cert.txt), own drop/clear code.

usage: python3 -I verify_cert.py FAMILY.txt CERT.txt MASK
Replays every order from every family board through the certificate, checks every board
stays within 20 rows and every end board is in the family, and recounts distinct states
per number of kinds left.
"""
import sys
from collections import Counter

C = {"1000": 2147483651, "1100": 3221225474, "0100": 1073741826, "1111": 4026531840,
     "0110": 1610612737, "1110": 3758096385, "0010": 536870913}
SH = [  # piece -> rotations -> column words (as the C table)
    [["1100", "1100"]] * 4,
    [["1000"] * 4, ["1111"], ["1000"] * 4, ["1111"]],
    [["0100", "1100", "1000"], ["1100", "0110"], ["0100", "1100", "1000"], ["1100", "0110"]],
    [["1000", "1100", "0100"], ["0110", "1100"], ["1000", "1100", "0100"], ["0110", "1100"]],
    [["1000", "1100", "1000"], ["0100", "1110"], ["0100", "1100", "0100"], ["1110", "0100"]],
    [["0100", "0100", "1100"], ["1110", "0010"], ["1100", "1000", "1000"], ["1000", "1110"]],
    [["1100", "0100", "0100"], ["0010", "1110"], ["1000", "1000", "1100"], ["1110", "1000"]],
]
NROT = [1, 2, 2, 2, 4, 4, 4]


def cells(piece, rot):
    """[(dx, dy)] with dy measured from the piece's lowest cell"""
    out = []
    for dx, key in enumerate(SH[piece][rot]):
        nib = C[key] >> 28
        for r in range(4):
            if nib >> r & 1:
                out.append((dx, r))
    m = min(r for _, r in out)
    return [(dx, r - m) for dx, r in out]


CELLS = [[cells(p, r) for r in range(4)] for p in range(7)]


def height(w):
    return w.bit_length()


def drop(board, piece, rot, col):
    cs = CELLS[piece][rot]
    width = max(dx for dx, _ in cs) + 1
    if col < 0 or col + width > 10:
        return None
    low = {}
    for dx, dy in cs:
        low[dx] = min(low.get(dx, 99), dy)
    base = max(height(board[col + dx]) - low[dx] for dx in low)
    b = list(board)
    for dx, dy in cs:
        y = base + dy
        assert not b[col + dx] >> y & 1
        b[col + dx] |= 1 << y
    rows = max(height(w) for w in b)
    full = [y for y in range(rows) if all(w >> y & 1 for w in b)]
    for y in reversed(full):  # remove full rows, top first
        lowmask = (1 << y) - 1
        b = [(w & lowmask) | ((w >> (y + 1)) << y) for w in b]
    if any(w >> 20 for w in b):
        return None  # top-out
    return tuple(b)


def main():
    fam_path, cert_path, mask = sys.argv[1], sys.argv[2], int(sys.argv[3])
    fam = set()
    for line in open(fam_path):
        if line.strip() and not line.startswith("#"):
            fam.add(tuple(int(x) for x in line.split()[:10]))
    cert = {}
    for line in open(cert_path):
        v = [int(x) for x in line.split()]
        cert[(v[0], tuple(v[1:11]))] = v[11:18]
    kinds = [p for p in range(7) if mask >> p & 1]
    seen = set()
    ends = set()
    bad = Counter()
    nodes = 0

    def rec(b, S):
        nonlocal nodes
        nodes += 1
        if S == 0:
            if b in fam:
                ends.add(b)
            else:
                bad["end_outside"] += 1
            return
        mv = cert.get((S, b))
        if mv is None:
            bad["missing"] += 1
            return
        seen.add((S, b))
        for p in kinds:
            if not S >> p & 1:
                continue
            m = mv[p]
            if m == 255 or m // 16 >= NROT[p]:
                bad["no_move"] += 1
                continue
            nb = drop(b, p, m // 16, m % 16)
            if nb is None:
                bad["illegal"] += 1
                continue
            rec(nb, S & ~(1 << p))

    for r in sorted(fam):
        rec(r, mask)
    lv = Counter(bin(S).count("1") for S, _ in seen)
    lc = Counter(bin(S).count("1") for S, _ in cert)
    edges = sum(k * n for k, n in lv.items())
    print(f"PY_REPLAY roots={len(fam)} order_nodes={nodes} states={len(seen)} edges={edges} "
          f"ends={len(ends)} levels={dict(sorted(lv.items(), reverse=True))} cert_states={len(cert)} "
          f"cert_levels_match={lv == lc} bad={dict(bad)} "
          f"{'PY_OK' if not bad and len(seen) == len(cert) and lv == lc else 'PY_FAIL'}")


if __name__ == "__main__":
    main()
