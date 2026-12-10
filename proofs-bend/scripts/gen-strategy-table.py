#!/usr/bin/env python3
"""Write strategy tables and board sets as Bend literals.

Input is the table.txt of `run-family-search.sh table` (Tetris/FamilyTable.bend):

    R <10 columns> won|out_of_budget|finished_lost ...   one per root
    E <10 columns> <mask> <piece> <rotation 0..3> <column> <10 columns> <after>
    L <10 columns>                                        an end board

Modes:

    gen-strategy-table.py table TABLE_TXT OUT.bend NAME [NOTE]
        Merge the strategies of every won root into one table and write the
        module OUT.bend defining NAME() -> T.Table as a literal trie, each
        move a reference to one nullary def per move used (move_r90_4()).
        NOTE, if given, is written into the module's header comment.
    gen-strategy-table.py ends TABLE_TXT
        Print the end boards the merged table reaches, one walk-format row
        ("1 c0 .. c9") per board, for use as a landing or root file.
    gen-strategy-table.py boards ROWS [ROWS ...]
        Print a Boards.BoardSet literal holding the boards of the given files
        (rows of 10 columns, walk rows "tag c0..c9", or L rows).
    gen-strategy-table.py plan-row PLAN
        Print the plan row (tag 1 and the ten words of FP.encode_plan) of a
        plan as the plan mode prints it, e.g. "O:R0@8,...,L:S?R0@5:R180@5",
        for the PLANS file of the table mode.

Roots are merged in file order. A state already stored by an earlier root
keeps its move: its whole subtree is stored too, so a later root's walk
stops there. The tries mirror `T.insert` and `Boards.insert` exactly; the
Bend checker re-decides every table with `T.check`, so a wrong literal
fails the check rather than proving anything false.
"""
import os
import sys

PIECES = "OISZTLJ"
MASK = {p: 1 << k for k, p in enumerate(PIECES)}
ROT = ["G.R0{}", "G.R90{}", "G.R180{}", "G.R270{}"]
M32 = 0xFFFFFFFF


def fail(msg):
    sys.exit("gen-strategy-table: " + msg)


# ---------------------------------------------------------------- input

def read_table(path):
    roots, edges, verdicts = [], {}, []
    current = None
    for raw in open(path):
        f = raw.split()
        if not f or f[0].startswith("#"):
            continue
        if f[0] == "R":
            board = tuple(int(x) for x in f[1:11])
            verdicts.append((board, f[11]))
            current = {} if f[11] == "won" else None
            if current is not None:
                roots.append((board, current))
        elif f[0] == "E":
            if current is None:
                fail("E row outside a won root")
            board = tuple(int(x) for x in f[1:11])
            mask, piece, rot, col = int(f[11]), f[12], int(f[13]), int(f[14])
            nxt = tuple(int(x) for x in f[15:25])
            after = int(f[25])
            if after != mask & ~MASK[piece]:
                fail("bad mask in row: " + raw.strip())
            key = (board, mask)
            reply = current.setdefault(key, {})
            if piece in reply and reply[piece] != (rot, col, nxt, after):
                fail("two moves for one decision: " + raw.strip())
            reply[piece] = (rot, col, nxt, after)
    return roots, verdicts


def read_boards(paths):
    out, seen = [], set()
    for path in paths:
        for raw in open(path):
            f = raw.split()
            if not f or f[0].startswith("#"):
                continue
            if f[0] == "L":
                f = f[1:]
            elif len(f) == 11:
                f = f[1:]
            if len(f) != 10:
                fail("not a board row: " + raw.strip())
            b = tuple(int(x) for x in f)
            if b not in seen:
                seen.add(b)
                out.append(b)
    return out


# ---------------------------------------------------------------- merge

def merge(roots):
    table, ends, order = {}, [], []
    end_seen = set()
    for board, strat in roots:
        start = (board, 127)
        if start not in strat:
            fail("won root without its first decision")
        stack = [start]
        while stack:
            key = stack.pop()
            if key in table:
                continue
            reply = strat.get(key)
            if reply is None:
                fail("strategy misses a reached decision state")
            b, mask = key
            for p in PIECES:
                if mask & MASK[p] and p not in reply:
                    fail("strategy misses piece %s at a reached state" % p)
            table[key] = reply
            order.append(key)
            for p in PIECES:
                if not mask & MASK[p]:
                    continue
                rot, col, nxt, after = reply[p]
                if after == 0:
                    if nxt not in end_seen:
                        end_seen.add(nxt)
                        ends.append(nxt)
                elif (nxt, after) not in table:
                    stack.append((nxt, after))
    return table, order, ends


# ---------------------------------------------------------------- tries

def fold_hash(words):
    x = 0
    for w in words:
        x = (((x << 3) & M32) + (x ^ w)) & M32
    return x ^ (x >> 16)


def bit(h, mask):
    return (h & mask) != 0


def table_split(fuel, ob, nb, mask, oh, nh, old, new):
    # T.split: a full split keeps [old, new]
    if fuel == 0:
        return ("B", [old, new])
    nxt = (mask << 1) & M32
    if not ob and not nb:
        return ("F", table_split(fuel - 1, bit(oh, nxt), bit(nh, nxt), nxt, oh, nh, old, new), ("V",))
    if ob and nb:
        return ("F", ("V",), table_split(fuel - 1, bit(oh, nxt), bit(nh, nxt), nxt, oh, nh, old, new))
    if not ob and nb:
        return ("F", ("B", [old]), ("B", [new]))
    return ("F", ("B", [new]), ("B", [old]))


def table_insert(t, here, mask, h, e, hash_of):
    # T.insert_at; buckets of two or more append at the end
    if t[0] == "V":
        return ("B", [e])
    if t[0] == "B":
        b = t[1]
        if e in b:
            return t
        if not b:
            return ("B", [e])
        if len(b) == 1:
            oh = hash_of(b[0])
            return table_split(32, bit(oh, mask), here, mask, oh, h, b[0], e)
        return ("B", b + [e])
    nxt = (mask << 1) & M32
    if not here:
        return ("F", table_insert(t[1], bit(h, nxt), nxt, h, e, hash_of), t[2])
    return ("F", t[1], table_insert(t[2], bit(h, nxt), nxt, h, e, hash_of))


def set_split(fuel, ob, nb, mask, oh, nh, old, new):
    # Boards.split: a full split keeps [new, old]
    if fuel == 0:
        return ("B", [new, old])
    nxt = (mask << 1) & M32
    if not ob and not nb:
        return ("F", set_split(fuel - 1, bit(oh, nxt), bit(nh, nxt), nxt, oh, nh, old, new), ("V",))
    if ob and nb:
        return ("F", ("V",), set_split(fuel - 1, bit(oh, nxt), bit(nh, nxt), nxt, oh, nh, old, new))
    if not ob and nb:
        return ("F", ("B", [old]), ("B", [new]))
    return ("F", ("B", [new]), ("B", [old]))


def set_insert(t, here, mask, h, board):
    # Boards.insert_at; buckets of two or more prepend
    if t[0] == "V":
        return ("B", [board])
    if t[0] == "B":
        b = t[1]
        if board in b:
            return t
        if not b:
            return ("B", [board])
        if len(b) == 1:
            oh = fold_hash(b[0])
            return set_split(32, bit(oh, mask), here, mask, oh, h, b[0], board)
        return ("B", [board] + b)
    nxt = (mask << 1) & M32
    if not here:
        return ("F", set_insert(t[1], bit(h, nxt), nxt, h, board), t[2])
    return ("F", t[1], set_insert(t[2], bit(h, nxt), nxt, h, board))


def emit(t, ind, prefix, leaf):
    pad = "  " * ind
    if t[0] == "V":
        return pad + prefix + ".Vacant{}"
    if t[0] == "B":
        return pad + prefix + ".Bucket{[" + ", ".join(leaf(x) for x in t[1]) + "]}"
    return (pad + prefix + ".Fork{\n" + emit(t[1], ind + 1, prefix, leaf) + ",\n" +
            emit(t[2], ind + 1, prefix, leaf) + "}")


def depth(t):
    return 1 + max(depth(t[1]), depth(t[2])) if t[0] == "F" else 0


def board_text(b):
    return "G.Board{" + ", ".join(map(str, b)) + "}"


def move_text(m):
    return "P.AtlasMove{%s, %dn}" % (ROT[m[0]], m[1])


# A table names each move by a nullary def of its module, written once, and
# each reply slot is a reference to it: one term node in the checker instead
# of three (AtlasMove, rotation, column). This cuts the checker's live heap
# for the parsed literal by about a quarter at the same CPU.
def move_name(m):
    return "move_r%d_%d" % (m[0] * 90, m[1])


def move_defs(moves):
    return "".join("def %s() -> P.AtlasMove:\n  %s\n\n" % (move_name(m), move_text(m)) for m in sorted(moves))


DUMMY = (0, 0)


def entry_text(key, table):
    board, mask = key
    reply = table[key]
    moves = [move_name(reply[p][:2]) + "()" if p in reply else move_name(DUMMY) + "()" for p in PIECES]
    return "T.Entry{G.State{%s, %d}, T.Reply{%s}}" % (board_text(board), mask, ", ".join(moves))


# ---------------------------------------------------------------- modes

def mode_table(src, out, name, note=None):
    roots, verdicts = read_table(src)
    lost = [v for v in verdicts if v[1] != "won"]
    if lost:
        fail("%d of %d roots are not won; refusing to write a partial table" % (len(lost), len(verdicts)))
    table, order, ends = merge(roots)
    hash_of = lambda e: fold_hash(list(e[0]) + [e[1]])
    trie = ("V",)
    for key in order:
        h = hash_of(key)
        trie = table_insert(trie, bit(h, 1), 1, h, key, hash_of)
    edges = sum(bin(m).count("1") for (_, m) in table)
    here = os.path.dirname(os.path.abspath(out))
    tetris = os.path.relpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Tetris"), here)
    with open(out, "w") as f:
        f.write("import Base\n")
        f.write("import %s/Game.bend as G\n" % tetris)
        f.write("import %s/Policy.bend as P\n" % tetris)
        f.write("import %s/StrategyTable.bend as T\n\n" % tetris)
        if note:
            for line in note.splitlines():
                f.write(("# " + line).rstrip() + "\n")
            f.write("#\n")
        f.write("# Written by scripts/gen-strategy-table.py from %s.\n" % os.path.basename(src))
        f.write("# %d roots, %d decision states, %d edges, %d end boards, trie depth %d.\n\n" %
                (len(roots), len(table), edges, len(ends), depth(trie)))
        used = {DUMMY} | {reply[p][:2] for reply in table.values() for p in reply}
        f.write(move_defs(used))
        f.write("def %s() -> T.Table:\n" % name)
        f.write(emit(trie, 1, "T", lambda k: entry_text(k, table)) + "\n")
    print("roots=%d states=%d edges=%d ends=%d depth=%d" % (len(roots), len(table), edges, len(ends), depth(trie)),
          file=sys.stderr)


def mode_ends(src):
    roots, verdicts = read_table(src)
    _, _, ends = merge(roots)
    for b in ends:
        print("1 " + " ".join(map(str, b)))


def mode_boards(paths):
    boards = read_boards(paths)
    trie = ("V",)
    for b in boards:
        h = fold_hash(b)
        trie = set_insert(trie, bit(h, 1), 1, h, b)
    print(emit(trie, 1, "Boards", board_text))
    print("boards=%d depth=%d" % (len(boards), depth(trie)), file=sys.stderr)


def move_code(text):
    rot, col = text.split("@")
    return (["R0", "R90", "R180", "R270"].index(rot) << 4) | int(col)


def mode_plan_row(text):
    words = {}
    for part in text.split(","):
        piece, body = part.split(":", 1)
        if "?" in body:
            partner, moves = body.split("?")
            present, absent = moves.split(":")
            index = PIECES.index(partner) + 1
        else:
            present = absent = body
            index = 0
        words[piece] = move_code(absent) | (move_code(present) << 6) | (index << 12)
    if sorted(words) != sorted(PIECES):
        fail("a plan needs one rule per piece")
    print("1 " + " ".join(str(words[p]) for p in PIECES) + " 0 0 0")


def main(argv):
    if len(argv) in (5, 6) and argv[1] == "table":
        mode_table(argv[2], argv[3], argv[4], argv[5] if len(argv) == 6 else None)
    elif len(argv) == 3 and argv[1] == "ends":
        mode_ends(argv[2])
    elif len(argv) == 3 and argv[1] == "plan-row":
        mode_plan_row(argv[2])
    elif len(argv) >= 3 and argv[1] == "boards":
        mode_boards(argv[2:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
