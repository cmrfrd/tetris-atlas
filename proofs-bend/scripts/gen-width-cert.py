#!/usr/bin/env python3
"""Write a width certificate (Tetris/WidthCert.bend) as a Bend literal.

    gen-width-cert.py cert TABLE_TXT OUT.bend NAME [NOTE]

TABLE_TXT is the table.txt of `run-family-search.sh table`, the input of
scripts/gen-strategy-table.py. The won roots are merged exactly as that
script merges them (a state already stored keeps its move). The decision
states are then grouped by bag mask: the leaf of mask m lists the boards of
the states with bag m (mask 127 holds the roots, mask 0 the end boards), and
each move names the slot of its successor in the leaf of the bag left. A
leaf's nodes form a balanced binary tree (W.Pair, W.Tip) and a slot is the
path to a node, a word read from its lowest bit (1 = the high side).

The tree splits on mask bits 0..6, lowest first, and stops at a leaf as soon
as a subtree holds one mask. Each move is a reference to one
nullary def (move_r90_4()); absent pieces carry the one def arm_none(). The Bend checker
re-decides the certificate with `W.check`; a wrong literal fails the check
rather than proving anything false.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gst", os.path.join(HERE, "gen-strategy-table.py"))
gst = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gst)

PIECES = gst.PIECES
MASK = gst.MASK
DUMMY = None


def fail(msg):
    sys.exit("gen-width-cert: " + msg)


def leaves_of(table, ends):
    """mask -> list of boards in a fixed order, and (board, mask) -> slot."""
    leaves = {0: list(ends)}
    for (board, mask) in table:
        leaves.setdefault(mask, []).append(board)
    slots = {}
    for mask, boards in leaves.items():
        for k, b in enumerate(boards):
            if (b, mask) in slots:
                fail("a board twice in one leaf")
            slots[(b, mask)] = k
    return leaves, slots


def split_at(n):
    return (n + 1) // 2


def path(k, n):
    """The slot path of index k in a balanced tree of n nodes, as 'l'/'h' letters."""
    if n == 1:
        return ""
    h = split_at(n)
    return "l" + path(k, h) if k < h else "h" + path(k - h, n - h)


def path_word(p):
    """The slot word of a path: bit k is set when step k takes the high side."""
    return sum(1 << k for k, c in enumerate(p) if c == "h")


def arm_text(a):
    if a is None:
        return "arm_none()"
    rot, col, slot = a
    return "W.Arm{%s(), %d}" % (gst.move_name((rot, col)), path_word(slot))


def node_arms(board, mask, reply, slots):
    arms = []
    for p in PIECES:
        if not mask & MASK[p]:
            arms.append(DUMMY)
            continue
        rot, col, nxt, after = reply[p]
        if (nxt, after) not in slots:
            fail("successor missing from its leaf")
        arms.append((rot, col, slots[(nxt, after)]))
    return arms


def tree(masks, bit):
    """The certificate tree over a set of masks, splitting on `bit`."""
    if not masks:
        return ("V",)
    if len(masks) == 1:
        return ("L", next(iter(masks)))
    if bit > 6:
        fail("two masks agree on all seven bits")
    off = {m for m in masks if not m >> bit & 1}
    on = masks - off
    return ("S", tree(off, bit + 1), tree(on, bit + 1))


def emit(t, ind, leaf):
    pad = "  " * ind
    if t[0] == "V":
        return pad + "W.Vacant{}"
    if t[0] == "L":
        return leaf(t[1], ind)
    return pad + "W.Split{\n" + emit(t[1], ind + 1, leaf) + ",\n" + emit(t[2], ind + 1, leaf) + "}"


def mode_cert(src, out, name, note=None):
    roots, verdicts = gst.read_table(src)
    lost = [v for v in verdicts if v[1] != "won"]
    if lost:
        fail("%d of %d roots are not won; refusing to write a partial certificate" % (len(lost), len(verdicts)))
    table, order, ends = gst.merge(roots)
    leaves, index = leaves_of(table, ends)
    slots = {key: path(k, len(leaves[key[1]])) for key, k in index.items()}
    arms = {}
    for (board, mask), reply in table.items():
        arms[(board, mask)] = node_arms(board, mask, reply, slots)
    used = {a[:2] for v in arms.values() for a in v if a is not None}
    edges = sum(bin(m).count("1") for (_, m) in table)
    width = max(len(v) for v in leaves.values())

    def node_text(board, mask, pad):
        if mask == 0:
            parts = [arm_text(DUMMY)] * 7
        else:
            parts = [arm_text(a) for a in arms[(board, mask)]]
        return pad + "W.Node{%s, %s}" % (gst.board_text(board), ", ".join(parts))

    def nodes_text(boards, mask, ind):
        pad = "  " * ind
        if len(boards) == 1:
            return node_text(boards[0], mask, pad + "W.Tip{")[:] + "}"
        h = split_at(len(boards))
        return (pad + "W.Pair{\n" + nodes_text(boards[:h], mask, ind + 1) + ",\n" +
                nodes_text(boards[h:], mask, ind + 1) + "}")

    def leaf_text(mask, ind):
        pad = "  " * ind
        return pad + "W.Leaf{%d,\n%s}" % (mask, nodes_text(leaves[mask], mask, ind + 1))

    here = os.path.dirname(os.path.abspath(out))
    tetris = os.path.relpath(os.path.join(HERE, "..", "Tetris"), here)
    with open(out, "w") as f:
        f.write("import Base\n")
        f.write("import %s/Game.bend as G\n" % tetris)
        f.write("import %s/Policy.bend as P\n" % tetris)
        f.write("import %s/WidthCert.bend as W\n\n" % tetris)
        if note:
            for line in note.splitlines():
                f.write(("# " + line).rstrip() + "\n")
            f.write("#\n")
        f.write("# Written by scripts/gen-width-cert.py from %s.\n" % os.path.basename(src))
        f.write("# %d roots, %d decision states, %d edges, %d end boards, %d leaves, widest leaf %d.\n\n" %
                (len(roots), len(table), edges, len(ends), len(leaves), width))
        f.write(gst.move_defs(used))
        f.write("def arm_none() -> W.Arm:\n  W.Arm{P.AtlasMove{G.R0{}, 0n}, 0}\n\n")
        f.write("def %s() -> W.Cert:\n" % name)
        f.write(emit(tree(set(leaves), 0), 1, leaf_text) + "\n")
    print("roots=%d states=%d edges=%d ends=%d leaves=%d width=%d moves=%d" %
          (len(roots), len(table), edges, len(ends), len(leaves), width, len(used)), file=sys.stderr)


def main(argv):
    if len(argv) in (5, 6) and argv[1] == "cert":
        mode_cert(argv[2], argv[3], argv[4], argv[5] if len(argv) == 6 else None)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
