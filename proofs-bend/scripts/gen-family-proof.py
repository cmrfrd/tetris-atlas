#!/usr/bin/env python3
"""Turn a closed family and its strategy table into checked Bend proof files.

    gen-family-proof.py NAME FAMILY_TXT TABLE_TXT [--mirror] [--roots FILE]
        [--group] [--run N] [--chunk-edges N] [--part-states N] [--out DIR] [--note TEXT]

FAMILY_TXT holds the family's boards (rows "1 c0 .. c9", L rows or bare ten
columns); TABLE_TXT is the R/E/L table of the native searches, read exactly
as scripts/gen-strategy-table.py reads it (every root must be won). NAME is
a CamelCase stem, such as `Wiring`; laws are named from its snake case.

Written, under DIR (default: this proofs-bend directory):

    Tetris/<Name>Family.bend        the boards as layers, and the roots
    Proofs/<Name>Table.bend         the table literal and its entry runs
    Proofs/<Name>TablePart<k>.bend  subtries of the literal (--part-states)
    Proofs/<Name>TableCheck<c>.bend the check of each run, one chunk per file
    Proofs/<Name>Family.bend        the handoffs and, when complete, the root law

The landing test is "some layer holds the board" (`L.any_has`), or with
--mirror "some layer holds the board or its left-right mirror image"
(`ML.either_side`). Layer 0 holds the family's boards (with --group, only
those with the empty board's cell count modulo 10, the other residues
following as one layer each); when the family has the empty board, layer 0
is written `Boards.insert(Fam.first(), G.empty())`, the form the layered
reductions take.

With --roots FILE, the proof file states one law: every board of FILE (a
board set `Fam.roots()`), with a full bag ahead, wins that bag against every
order under every rotation at every column and lands where the test
accepts. Without --roots the roots are the whole family: each layer gets
that law, and when the family holds the empty board the file ends in

    law <name>_plays_forever:
      Branches.InfinitePlay()

through `mirrored_layers_play_forever` (--mirror) or
`layered_family_plays_forever` (Proofs/MirrorLayers.bend,
Proofs/LayeredFamily.bend). No statement carries a height or hole cap.

The only computed equations are the table facts: `T.check` against the
landing test, proven in runs (`T.check_entries` of `List.take` of entry
run k, `--run` entries each, default one run per chunk) joined by
`check_take_drop` and `check_split`, and one `T.roots` per layer. Every step
that mentions `F.closed` works on abstract arguments, and each `F.closed`
term is written the same way everywhere. A chunk holds runs up to
--chunk-edges table edges (default 20000) and is its own file, so a failing
run is found by checking that file alone; the proof file imports every
chunk and so re-checks them all: its cost is the whole table's (about
6.5 ms of CPU per edge), so the heavy budget holds up to about 45,000
edges. `--run 4` gives the short runs that keep each equation within the
proven kernel's fuel (as Proofs/ChainLink0.bend does for `--verdict`); the
entry list after run k is a chain of k drops, so very short runs on a
large table add list work quadratic in the run count.
--part-states N cuts the literal into subtrie files of at most N states.

Reductions: with --mirror the final law is `mirrored_layers_play_forever`,
the only one whose landing test accepts mirror images; it fixes the
candidates to `F.every_move`, so each layer's table result is lifted with
`closed_every_move`. Without --mirror `layered_family_plays_forever` is
used with the same lift, so the per-layer laws are statements about the
standard game rather than about the table.

The script never decides the proof: it warns when a root is not stored or
an end board lies outside the family, and writes the files anyway, so the
checker rejects them. It prints the Makefile lines and the frontier
replacement for the director.
"""
import argparse
import importlib.util
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)

spec = importlib.util.spec_from_file_location("gst", os.path.join(HERE, "gen-strategy-table.py"))
gst = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gst)

EMPTY = (0,) * 10

# Measured on the Wiring regression (1,966 edges, --check-only, one core):
# about 6.5 ms of checker CPU per table edge, and about 3 s for the imports
# of the proof file. The heavy budget of scripts/check.sh is 330 CPU s.
EDGE_S, FIXED_S, HEAVY_S = 0.0065, 3.0, 330


def fail(msg):
    sys.exit("gen-family-proof: " + msg)


def snake(name):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def mirror(board):
    return tuple(reversed(board))


def cells(board):
    return sum(bin(c).count("1") for c in board)


# ---------------------------------------------------------------- tries

def board_set(boards):
    trie = ("V",)
    for b in boards:
        h = gst.fold_hash(b)
        trie = gst.set_insert(trie, gst.bit(h, 1), 1, h, b)
    return trie


def set_text(boards, ind=1):
    if not boards:
        return "  " * ind + "Boards.empty()"
    return gst.emit(board_set(boards), ind, "Boards", gst.board_text)


def table_trie(order):
    hash_of = lambda e: gst.fold_hash(list(e[0]) + [e[1]])
    trie = ("V",)
    for key in order:
        h = hash_of(key)
        trie = gst.table_insert(trie, gst.bit(h, 1), 1, h, key, hash_of)
    return trie


def entries_of(trie, out):
    # T.entries: zero side first, buckets in stored order
    if trie[0] == "B":
        out.extend(trie[1])
    elif trie[0] == "F":
        entries_of(trie[1], out)
        entries_of(trie[2], out)
    return out


def size_of(trie):
    return len(entries_of(trie, []))


def cut(trie, limit, parts):
    # Replace each maximal subtree holding at most `limit` states by a part.
    if trie[0] == "V":
        return trie
    if trie[0] == "B" or size_of(trie) <= limit:
        parts.append(trie)
        return ("P", len(parts) - 1)
    return ("F", cut(trie[1], limit, parts), cut(trie[2], limit, parts))


def emit_table(t, ind, leaf):
    pad = "  " * ind
    if t[0] == "P":
        return pad + "Part%d.part()" % t[1]
    if t[0] == "V":
        return pad + "T.Vacant{}"
    if t[0] == "B":
        return pad + "T.Bucket{[" + ", ".join(leaf(x) for x in t[1]) + "]}"
    return pad + "T.Fork{\n" + emit_table(t[1], ind + 1, leaf) + ",\n" + emit_table(t[2], ind + 1, leaf) + "}"


def moves_used(keys, table):
    return {gst.DUMMY} | {table[k][p][:2] for k in keys for p in table[k]}


# ---------------------------------------------------------------- files

class Out:
    def __init__(self, root, name):
        self.root = root
        self.name = name
        self.files = []

    def path(self, rel):
        return os.path.join(self.root, rel)

    def imp(self, src_rel, target, project=True):
        # Import path from the generated file src_rel to target (relative to
        # the project for project files, to the output root for generated ones).
        base = PROJECT if project else self.root
        rel = os.path.relpath(os.path.join(base, target), os.path.dirname(self.path(src_rel)))
        return rel if rel.startswith(".") else "./" + rel

    def write(self, rel, text):
        p = self.path(rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)
        self.files.append(rel)


def header(out, rel, imports):
    lines = ["import Base"]
    for target, alias, project in imports:
        lines.append("import %s as %s" % (out.imp(rel, target, project), alias))
    return "\n".join(lines) + "\n\n"


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name")
    ap.add_argument("family")
    ap.add_argument("table")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--roots")
    ap.add_argument("--group", action="store_true")
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--chunk-edges", type=int, default=20000)
    ap.add_argument("--part-states", type=int, default=0)
    ap.add_argument("--out", default=PROJECT)
    ap.add_argument("--note", help="text for the proof file's header comment")
    a = ap.parse_args(argv[1:])
    Name = a.name
    if not re.fullmatch(r"[A-Z][A-Za-z0-9]*", Name):
        fail("NAME must be CamelCase")
    name = snake(Name)
    out = Out(os.path.abspath(a.out), Name)

    family = gst.read_boards([a.family])
    if not family:
        fail("empty family")
    roots_given = gst.read_boards([a.roots]) if a.roots else None
    tab_roots, verdicts = gst.read_table(a.table)
    lost = [v for v in verdicts if v[1] != "won"]
    if lost:
        fail("%d of %d table roots are not won; refusing to write a partial table" % (len(lost), len(verdicts)))
    table, order, ends = gst.merge(tab_roots)
    edges = sum(bin(m).count("1") for (_, m) in table)

    # Layers.
    has_empty = EMPTY in family
    if a.group:
        res = {}
        for b in family:
            res.setdefault(cells(b) % 10, []).append(b)
        keys = sorted(res)
        if has_empty:
            keys.remove(0)
            keys.insert(0, 0)
        groups = [res[k] for k in keys]
    else:
        groups = [family]
    first = [b for b in groups[0] if b != EMPTY]
    later = groups[1:]
    layer_exprs = (["Boards.insert(Fam.first(), G.empty())"] if has_empty else ["Fam.first()"]) + \
        ["Fam.layer%d()" % (i + 1) for i in range(len(later))]
    later_expr = "[]"
    for e in reversed(layer_exprs[1:]):
        later_expr = "Con{%s, %s}" % (e, later_expr)
    all_expr = "Con{%s, %s}" % (layer_exprs[0], later_expr)
    tails = []
    t = "[]"
    for e in reversed(layer_exprs):
        tails.append(t)
        t = "Con{%s, %s}" % (e, t)
    tails.reverse()  # tails[i] is the list after layer i
    side = ("ML.either_side(%s, board)" if a.mirror else "L.any_has(%s, board)") % all_expr
    mem = "~(board => %s)" % side

    # Producer-side warnings (the checker decides).
    fam_set = set(family)
    inside = lambda b: b in fam_set or (a.mirror and mirror(b) in fam_set)
    outside = [b for b in ends if not inside(b)]
    roots = roots_given if roots_given is not None else family
    missing = [b for b in roots if (b, 127) not in table]
    for b in outside:
        print("warning: end board outside the family: %s" % " ".join(map(str, b)), file=sys.stderr)
    if missing:
        print("warning: %d of %d roots have no table entry; their T.roots equation will fail" %
              (len(missing), len(roots)), file=sys.stderr)
    complete = roots_given is None or set(roots_given) == fam_set

    # ------------------------------------------------ Tetris/<Name>Family.bend
    fam_rel = "Tetris/%sFamily.bend" % Name
    text = header(out, fam_rel, [("Tetris/Game.bend", "G", True), ("Tetris/BoardSet.bend", "Boards", True)])
    text += ("# The boards of the %s family, as literal board sets, written by\n"
             "# scripts/gen-family-proof.py from %s: %d boards in %d layer(s)%s.\n"
             "# %s\n"
             "# Layer 0 is `first()`%s; layer k > 0 is `layer<k>()`.\n"
             "# These are chosen boards, not a cap: no height or hole limit is stated.\n\n" %
             (Name, os.path.basename(a.family), len(family), len(groups),
              ", grouped by cell count modulo 10" if a.group else "",
              "A handoff may land on a listed board or on its mirror image." if a.mirror else
              "A handoff lands on a listed board.",
              " with the empty board inserted" if has_empty else ""))
    text += "def first() -> Boards.BoardSet:\n%s\n\n" % set_text(first)
    for i, g in enumerate(later):
        text += "def layer%d() -> Boards.BoardSet:\n%s\n\n" % (i + 1, set_text(g))
    if roots_given is not None:
        text += "# The roots: the boards whose handoff Proofs/%sFamily.bend proves.\n" % Name
        text += "def roots() -> Boards.BoardSet:\n%s\n" % set_text(roots_given)
    out.write(fam_rel, text.rstrip("\n") + "\n")

    # ------------------------------------------------ Proofs/<Name>Table*.bend
    trie = table_trie(order)
    entries = entries_of(trie, [])
    tab_rel = "Proofs/%sTable.bend" % Name
    leaf = lambda k: gst.entry_text(k, table)
    parts = []
    skeleton = cut(trie, a.part_states, parts) if a.part_states > 0 else trie
    for k, part in enumerate(parts):
        rel = "Proofs/%sTablePart%d.bend" % (Name, k)
        keys = entries_of(part, [])
        ptext = header(out, rel, [("Tetris/Game.bend", "G", True), ("Tetris/Policy.bend", "P", True),
                                  ("Tetris/StrategyTable.bend", "T", True)])
        ptext += "# Part %d of the %s strategy table (Proofs/%sTable.bend): %d decision states.\n\n" % (
            k, Name, Name, len(keys))
        ptext += gst.move_defs(moves_used(keys, table))
        ptext += "def part() -> T.Table:\n" + emit_table(part, 1, leaf) + "\n"
        out.write(rel, ptext)

    # Runs and chunks.
    run_size = a.run if a.run > 0 else None
    edge_of = lambda k: bin(k[1]).count("1")
    runs = []  # (start, count, edges)
    chunks = []  # list of run indices
    cur, cur_edges = [], 0
    i = 0
    while i < len(entries):
        j, e = i, 0
        while j < len(entries) and (run_size is None or j - i < run_size):
            if run_size is None and e + edge_of(entries[j]) > a.chunk_edges and j > i:
                break
            e += edge_of(entries[j])
            j += 1
        if cur and cur_edges + e > a.chunk_edges:
            chunks.append(cur)
            cur, cur_edges = [], 0
        runs.append((i, j - i, e))
        cur.append(len(runs) - 1)
        cur_edges += e
        i = j
    if cur:
        chunks.append(cur)
    if not runs:
        fail("empty table")

    imports = [("Tetris/Game.bend", "G", True), ("Tetris/Policy.bend", "P", True),
               ("Tetris/StrategyTable.bend", "T", True)]
    imports += [("Proofs/%sTablePart%d.bend" % (Name, k), "Part%d" % k, False) for k in range(len(parts))]
    text = header(out, tab_rel, imports)
    text += ("# The strategy table of the %s family (Proofs/%sFamily.bend), written by\n"
             "# scripts/gen-family-proof.py from %s. Absent pieces carry the move R0\n"
             "# at 0, which the check never plays.\n"
             "# %d roots, %d decision states, %d edges, %d end boards, trie depth %d,\n"
             "# %d part file(s), %d run(s).\n#\n"
             "# rest<k>() is the entry list after the first k runs (`T.entries`\n"
             "# order); run k checks its first n_k entries.\n\n" %
             (Name, Name, os.path.basename(a.table), len(tab_roots), len(table), edges, len(ends),
              gst.depth(trie), len(parts), len(runs)))
    text += gst.move_defs(moves_used(entries_of_skeleton(skeleton), table))
    text += "def table() -> T.Table:\n" + emit_table(skeleton, 1, leaf) + "\n\n"
    text += "def rest0() -> +List<T.Entry>:\n  T.entries(table())\n\n"
    for k, (s, n, e) in enumerate(runs):
        text += "def rest%d() -> +List<T.Entry>:\n  List.drop(&2, T.Entry, rest%d(), %dn)\n\n" % (k + 1, k, n)
    out.write(tab_rel, text.rstrip("\n") + "\n")

    # ------------------------------------------------ Proofs/<Name>TableCheck<c>.bend
    lm_imports = [("Tetris/Game.bend", "G", True), ("Tetris/BoardSet.bend", "Boards", True),
                  ("Tetris/LayeredFamily.bend", "L", True), ("Tetris/MirrorLayers.bend", "ML", True),
                  ("Tetris/StrategyTable.bend", "T", True), (fam_rel, "Fam", False), (tab_rel, "Tab", False)]
    for c, chunk in enumerate(chunks):
        rel = "Proofs/%sTableCheck%d.bend" % (Name, c)
        text = header(out, rel, lm_imports)
        ce = sum(runs[r][2] for r in chunk)
        text += ("# 08. Online policies and entry\n#\n"
                 "# Chunk %d of the check of the %s strategy table: runs %d to %d, %d edges.\n"
                 "# Run k: the first n_k entries of `Tab.rest<k>()` pass `T.check_entries`\n"
                 "# against the family's landing test.\n\n" % (c, Name, chunk[0], chunk[-1], ce))
        for r in chunk:
            s, n, e = runs[r]
            text += ("# %d entries, %d edges.\n"
                     "def run%d() -> {T.check_entries(%s, Tab.table(), List.take(&2, T.Entry, Tab.rest%d(), %dn)) == True{} : Bool}:\n"
                     "  {==}\n\n" % (n, e, r, mem, r, n))
        out.write(rel, text.rstrip("\n") + "\n")

    # ------------------------------------------------ Proofs/<Name>Family.bend
    rel = "Proofs/%sFamily.bend" % Name
    imports = [("Tetris/Game.bend", "G", True), ("Tetris/Policy.bend", "P", True),
               ("Tetris/BoardSet.bend", "Boards", True), ("Tetris/BoundaryFamily.bend", "F", True),
               ("Tetris/LayeredFamily.bend", "L", True), ("Tetris/MirrorLayers.bend", "ML", True),
               ("Tetris/StrategyTable.bend", "T", True), (fam_rel, "Fam", False), (tab_rel, "Tab", False)]
    imports += [("Proofs/%sTableCheck%d.bend" % (Name, c), "Check%d" % c, False) for c in range(len(chunks))]
    imports += [("Proofs/StrategyTable.bend", "Table", True), ("Proofs/EveryMove.bend", "Every", True)]
    if a.mirror:
        imports += [("Proofs/MirrorLayers.bend", "Mirrored", True)]
    else:
        imports += [("Proofs/LayeredFamily.bend", "Layered", True)]
    imports += [("Proofs/ReturnBranches.bend", "Branches", True)]
    run_chunk = {r: c for c, chunk in enumerate(chunks) for r in chunk}
    target = "a listed board or the mirror image of one" if a.mirror else "a listed board"
    text = header(out, rel, imports)
    text += ("# 08. Online policies and entry\n#\n"
             "# The %s family: %d boards in %d layer(s) (Tetris/%sFamily.bend) and a\n"
             "# strategy table of %d decision states and %d edges (Proofs/%sTable.bend),\n"
             "# written by scripts/gen-family-proof.py.\n# Every handoff lands on %s.\n#\n"
             "#   T.check(landing, table) ─┐  runs in Proofs/%sTableCheck*.bend\n"
             "#                            ├─ table_closed ─> F.closed(T.moves(table), landing, roots)\n"
             "#   T.roots(table, roots) ───┘                          │ closed_every_move\n"
             "#                                                       v\n"
             "#                              L.handoff(every_move, landing, roots)\n" %
             (Name, len(family), len(groups), Name, len(table), edges, Name, target, Name))
    if complete and has_empty:
        text += ("#                                                       │ handoffs_cons, %s\n"
                 "#                                                       v\n"
                 "#                                                 InfinitePlay\n" %
                 ("mirrored_layers_play_forever" if a.mirror else "layered_family_plays_forever"))
    if a.note:
        text += "#\n" + "".join(("# " + line).rstrip() + "\n" for line in a.note.splitlines())
    text += ("#\n# The computed equations are the table facts; every step that mentions\n"
             "# `F.closed` works on abstract arguments, and the layer list is written\n"
             "# the same way everywhere, so no bag search is normalised.\n\n")
    eq = lambda lst: "{T.check_entries(%s, Tab.table(), %s) == True{} : Bool}" % (mem, lst)
    last = len(runs)
    text += "def tail%d() -> %s:\n  {==}\n\n" % (last, eq("Tab.rest%d()" % last))
    for k in range(last - 1, 0, -1):
        text += ("def tail%d() -> %s:\n"
                 "  Table.check_take_drop(%s, Tab.table(), Tab.rest%d(), %dn, Tab.rest%d(), {==},\n"
                 "    Check%d.run%d(), tail%d())\n\n" %
                 (k, eq("Tab.rest%d()" % k), mem, k, runs[k][1], k + 1, run_chunk[k], k, k + 1))
    text += ("def checked() -> {T.check(%s, Tab.table()) == True{} : Bool}:\n"
             "  Table.check_split(%s, Tab.table(), List.take(&2, T.Entry, Tab.rest0(), %dn), Tab.rest1(), {==},\n"
             "    Check%d.run0(), tail1())\n\n" % (mem, mem, runs[0][1], run_chunk[0]))
    text += ("# A closed list of a layer's boards is a handoff of that layer.\n"
             "def handoff_intro(~cands: G.Turn -> +List<P.AtlasMove>, ~into: G.Board -> Bool, from: Boards.BoardSet,\n"
             "  closed: {F.closed(~cands, ~into, Boards.boards(from)) == True{} : Bool}) ->\n"
             "  {L.handoff(~cands, ~into, from) == True{} : Bool}:\n  closed\n\n")

    def handoff_law(lname, from_expr, what, why):
        return ("def %s_rooted() -> {T.roots(Tab.table(), Boards.boards(%s)) == True{} : Bool}:\n  {==}\n\n"
                "# Guarantees: %s, each with a full bag ahead, win that bag against every order under every rotation at every column, and every end board is %s.\n"
                "# Why it matters: %s\n"
                "law %s:\n"
                "  {L.handoff(~F.every_move, %s, %s) == True{} : Bool}\n"
                "def %s():\n"
                "  handoff_intro(~F.every_move, %s, %s,\n"
                "    Every.closed_every_move(~T.moves(Tab.table()), %s, Boards.boards(%s),\n"
                "      Table.table_closed(~Tab.table(), %s, Boards.boards(%s), checked(), %s_rooted())))\n\n" %
                (lname, from_expr, what, target, why, lname, mem, from_expr, lname, mem, from_expr,
                 mem, from_expr, mem, from_expr, lname))

    if roots_given is not None:
        text += handoff_law("%s_roots_hand_off" % name, "Fam.roots()", "all boards of `Fam.roots()`",
                            "the listed roots enter the %s family in one certified bag." % Name)
    if complete:
        for i, e in enumerate(layer_exprs):
            text += handoff_law("%s_layer%d_hands_off" % (name, i), e, "all boards of layer %d" % i,
                                "one handoff per layer is the premise of the layered reduction.")
        mod = "Mirrored" if a.mirror else "Layered"
        hs = "ML.handoffs" if a.mirror else "L.handoffs"
        text += ("def handed() -> {%s(~F.every_move, ~%s, %s) == True{} : Bool}:\n" % (hs, all_expr, all_expr))
        body = "{==}"
        for i in range(len(layer_exprs) - 1, -1, -1):
            body = ("%s.handoffs_cons(~F.every_move, ~%s, %s, %s,\n    %s_layer%d_hands_off(), %s)" %
                    (mod, all_expr, layer_exprs[i], tails[i], name, i, body))
        text += "  " + body + "\n\n"
        if has_empty:
            law = "mirrored_layers_play_forever(~Fam.first(), ~%s, handed())" % later_expr if a.mirror else \
                "layered_family_plays_forever(~F.every_move, ~Fam.first(), ~%s, handed())" % later_expr
            text += ("# Guarantees: one strategy survives every finite legal draw sequence from the new game.\n"
                     "# Why it matters: the %s family, listed with its strategy table, proves infinite play with no height or hole cap.\n"
                     "law %s_plays_forever:\n  Branches.InfinitePlay()\n"
                     "def %s_plays_forever():\n  %s.%s\n\n" % (Name, name, name, mod, law))
        else:
            print("warning: the family has no empty board; no InfinitePlay law written", file=sys.stderr)
    out.write(rel, text.rstrip("\n") + "\n")

    # ------------------------------------------------ report
    print("wrote %d files under %s:" % (len(out.files), out.root))
    for f in out.files:
        print("  " + f)
    print("table: %d roots, %d states, %d edges, %d end boards; %d run(s) in %d chunk(s), %d part file(s)" %
          (len(tab_roots), len(table), edges, len(ends), len(runs), len(chunks), len(parts)))
    for c, chunk in enumerate(chunks):
        print("  chunk %d: %d run(s), %d edges" % (c, len(chunk), sum(runs[r][2] for r in chunk)))
    est = lambda e: FIXED_S + e * EDGE_S
    print("estimated check CPU (calibrated %.1f ms/edge + %.0f s): proof file %.0f s, chunk files %s s" %
          (EDGE_S * 1000, FIXED_S, est(edges), ", ".join("%.0f" % est(sum(runs[r][2] for r in ch)) for ch in chunks)))
    if est(edges) > HEAVY_S:
        print("warning: the proof file imports every chunk and re-checks it; at about %.0f CPU s it exceeds "
              "the heavy budget (%d s)" % (est(edges), HEAVY_S), file=sys.stderr)
    print("\nMakefile lines:")
    print("ENTRIES += %s" % " ".join([fam_rel, tab_rel] + ["Proofs/%sTablePart%d.bend" % (Name, k) for k in range(len(parts))]))
    print("CHAIN_ENTRIES += %s" % rel)
    if complete and has_empty:
        print("\nFrontier replacement (Proofs/InfinitePlay.bend): the import and the root's body:")
        print("import ./%sFamily.bend as %sFamily" % (Name, Name))
        print("  %sFamily.%s_plays_forever()" % (Name, name))


def entries_of_skeleton(t):
    # Keys stored inline in a skeleton (outside every part).
    if t[0] == "B":
        return list(t[1])
    if t[0] == "F":
        return entries_of_skeleton(t[1]) + entries_of_skeleton(t[2])
    return []


if __name__ == "__main__":
    main(sys.argv)
