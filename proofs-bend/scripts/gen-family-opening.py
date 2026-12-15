#!/usr/bin/env python3
"""Extract the empty-board strategy from the first stream and emit a Bend entry proof.

Run from proofs-bend with the prepared certificate directory and a fresh
output directory. Boundary.bend encodes the frozen family and Opening.bend
proves entry using only the empty record. Run both full verifiers separately
for closure. Closure.bend makes the remaining kernel premise explicit.
"""
import hashlib
import runpy
import struct
import sys
from collections import Counter
from itertools import groupby, permutations
from operator import itemgetter
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
HEADER = struct.Struct("<c10IQ")
RECORDS_PER_CHUNK = 50_000
MAX_MOVES = 7 + 42 + 210 + 840 + 2520 + 5040 + 5040
EMPTY = (0,) * 10
DRAW_ORDER = "IJLOSTZ"
FULL = (1 << len(DRAW_ORDER)) - 1
FAMILY_SHA256 = "c2b7e0569bb72d520e01be95c4cd07aedf995ba751f7dfe50412e9c8a10a3aad"
# The order affects sharing only. Starting in the middle shares many suffixes.
COLUMNS = (4, 5, 6, 7, 8, 9, 3, 2, 1, 0)
HEIGHT = {str((1 << h) - 1).encode(): h for h in range(7)}

# Reuse the project's literal generator and the independent drop implementation.
proof = SimpleNamespace(**runpy.run_path(str(PROJECT / "scripts/gen-family-proof.py")))
game = SimpleNamespace(**runpy.run_path(str(PROJECT / "search-c/verify_share_cert.py")))
gst = proof.gst


def find_record(source, start):
    """Within a chunk the order of the producer's workers is immaterial."""
    with source.open("rb") as stream:
        for _ in range(RECORDS_PER_CHUNK):
            header = stream.read(HEADER.size)
            if len(header) != HEADER.size:
                break
            tag, *columns, n = HEADER.unpack(header)
            if tag != b"R" or not 0 < n <= MAX_MOVES:
                raise ValueError("bad strategy header")
            if tuple(columns) == start:
                moves = stream.read(n)
                if len(moves) != n:
                    raise ValueError("short strategy record")
                return header + moves, moves
            stream.seek(n, 1)
    raise ValueError(f"no record for {start} in {source}")


def rotation_order(piece):
    def footprint(rotation):
        return sum(1 << (4 * y + x) for x, y in game.CELLS[piece][rotation])

    return sorted(range(game.NROT[piece]), key=footprint)


def read_strategy(moves, start=EMPTY):
    """Reconstruct the DFS in protocol order. Retain one reply per state and draw."""
    rotations = [rotation_order(p) for p in range(len(DRAW_ORDER))]
    choices = iter(moves)
    strategy = {}

    def walk(board, mask):
        if not mask or (board, mask) in strategy:
            return
        replies = {}
        for piece in DRAW_ORDER:
            if not mask & gst.MASK[piece]:
                continue
            p = gst.PIECES.index(piece)
            code = next(choices, None)
            if code is None or code >> 4 >= len(rotations[p]):
                raise ValueError("absent or invalid strategy move")
            rotation = rotations[p][code >> 4]
            column = code & 15
            child = game.drop(board, p, rotation, column)
            if child is None:
                raise ValueError("losing strategy move")
            rest = mask ^ gst.MASK[piece]
            replies[piece] = rotation, column, child, rest
            walk(child, rest)
        strategy[board, mask] = replies

    walk(start, FULL)
    if next(choices, None) is not None:
        raise ValueError("unused moves in strategy record")
    return gst.merge([(start, strategy)])


def check_ends(table, ends, start=EMPTY):
    """Exhaust the draw orders before exporting the proof."""
    landings = set()
    for order in permutations(DRAW_ORDER):
        state = start, FULL
        for piece in order:
            _, _, board, rest = table[state][piece]
            state = board, rest
        if rest:
            raise ValueError("unconsumed draw")
        landings.add(board)
    if landings != set(ends):
        raise ValueError("strategy endpoints differ")


def family_keys(path, ends):
    """One key per mirror pair, in the decision diagram's column order."""
    missing = {" ".join(map(str, board)).encode() for board in ends}
    digest = hashlib.sha256()
    order = itemgetter(*COLUMNS)
    keys = []
    with path.open("rb") as family:
        for line in family:
            digest.update(line)
            missing.discard(line.strip())
            board = bytes(HEIGHT[x] for x in line.split())
            key = order(board)
            if key <= order(board[::-1]):
                keys.append(bytes(key))
    if digest.hexdigest() != FAMILY_SHA256 or missing:
        raise ValueError("incorrect family or uncovered opening")
    keys.sort()
    return keys


def diagram(keys):
    """Merge identical suffixes bottom up. Index zero rejects at every depth."""
    prefixes = ((key, 1) for key in keys)
    layers = [None] * len(COLUMNS)
    for depth in reversed(range(len(COLUMNS))):
        nodes = [()]
        indices = {}
        parents = []
        for prefix, children in groupby(prefixes, key=lambda pair: pair[0][:-1]):
            edges = [0] * len(HEIGHT)
            for key, index in children:
                if edges[key[-1]]:
                    raise ValueError("duplicate family key")
                edges[key[-1]] = index
            node = tuple(edges)
            if node not in indices:
                indices[node] = len(nodes)
                nodes.append(node)
            parents.append((prefix, indices[node]))
        layers[depth] = nodes
        prefixes = parents
    if prefixes != [(b"", 1)]:
        raise ValueError("expected exactly one diagram root")
    return layers


def paths(layers):
    """Name shared subtrees and keep individual declarations small."""
    uses = [Counter()] + [Counter(i for node in layer for i in node if i) for layer in layers]
    definitions = {}

    def tree(depth, index):
        if not index:
            return "No{}"
        if depth == len(layers):
            return "Yes{}"
        name = f"k{depth}_{index}()"
        if name in definitions:
            return name
        children = (tree(depth + 1, i) for i in layers[depth][index])
        body = "Fork{" + ",".join(children) + "}"
        if depth in (0, 4) or uses[depth][index] > 1:
            definitions[name] = f"def {name} -> Paths:\n  {body}\n"
            return name
        return body

    root = tree(0, 1)
    return root, "\n".join(definitions.values())


def emit_boundary(out, keys):
    layers = diagram(keys)
    root, definitions = paths(layers)
    header = proof.header(out, "Boundary.bend", [
        ("Tetris/Game.bend", "G", True),
        ("Tetris/FamilyStream.bend", "R", True),
        ("Proofs/FamilyRepresentative.bend", "Reps", True),
    ])
    fields = "abcdefghij"
    cases = "".join(
        f"    case Con{{{h}n, tail}} Fork{{a, b, c, d, e, f, g}}: hit(tail, {fields[h]})\n"
        for h in range(len(HEIGHT))
    )
    values = ",".join(f"height({fields[i]})" for i in COLUMNS)
    out.write("Boundary.bend", header + """type Paths is Data:
  No{}
  Yes{}
  Fork{a: Paths, b: Paths, c: Paths, d: Paths, e: Paths, f: Paths, g: Paths}

def height(+column: U32) -> Nat:
  Bool.pick(Nat, U32.is_zero(R.invalid(column)), U32.popcount(column), 7n)

def hit(values: +List<Nat>, tree: Paths) -> Bool:
  match values tree:
    case Nil{} Yes{}: True{}
""" + cases + """    case _ _: False{}

""" + definitions + """
def accepts(board: G.Board) -> Bool:
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
""" + f"  hit([{values}], {root})\n" + """
def member(board: G.Board) -> Bool:
  Reps.family(~accepts, board)

def start() -> {member(G.empty()) == True{} : Bool}:
  {==}

def hole() -> {member(G.Board{2,0,0,0,0,0,0,0,0,0}) == False{} : Bool}:
  {==}

def tall() -> {member(G.Board{127,0,0,0,0,0,0,0,0,0}) == False{} : Bool}:
  {==}
""")
    nodes = sum(len(layer) - 1 for layer in layers)
    print(f"BOUNDARY_EMITTED representatives={len(keys)} nodes={nodes}")


def population(board):
    return sum(col.bit_count() for col in board)


def literal(board, mask):
    # Use the identical constructor in the reply and its expected type.
    # A named state can force conversion to evaluate the whole suffix.
    return f"G.State{{{gst.board_text(board)}, {mask}}}"


def decision(state, replies, indices, root):
    """Use stream order. Every child has one fewer remaining piece."""
    board, mask = state
    source = root if mask == FULL else literal(board, mask)
    depth = mask.bit_count() - 1
    terms = []
    for piece in DRAW_ORDER:
        if not mask & gst.MASK[piece]:
            terms.append("{==}")
            continue
        rotation, column, child, rest = replies[piece]
        index = indices[child, rest]
        lines, leftover = divmod(population(board) + 4 - population(child), len(board))
        if leftover or not 0 <= lines <= 4 or index >= indices[state]:
            raise ValueError("inconsistent successor")
        terms.append(
            f"Step.played_draw(~Reps.family(~Atlas.accepts), {depth}n, G.draw({source}, G.{piece}{{}}), "
            f"{gst.ROT[rotation]}, {column}n, {literal(child, rest)}, {lines}n, {{==}}, w{index}())"
        )
    return (f"  Step.assemble(~Reps.family(~Atlas.accepts), {depth}n, {source}, {{==}},\n    "
            + ",\n    ".join(terms) + ")\n\n")


def emit_bag(out, table, order, ends, filename, root, conclusion):
    """Share proofs by complete state. No strategy lookup is evaluated in the kernel."""
    text = [proof.header(out, filename, [
        ("Proofs/FamilyRepresentative.bend", "Reps", True),
        ("Tetris/Game.bend", "G", True),
        ("Boundary.bend", "Atlas", False),
        ("Proofs/FamilyCache.bend", "Cache", True),
        ("Proofs/FamilyDraw.bend", "Step", True),
    ])]
    states = [(b, 0) for b in ends] + sorted(order, key=lambda pair: pair[1].bit_count())
    indices = {state: i for i, state in enumerate(states)}
    for i, state in enumerate(states):
        board, mask = state
        if mask == FULL:
            text.append(conclusion)
        else:
            text.append(f"def w{i}() -> Cache.Won(~Reps.family(~Atlas.accepts), {mask.bit_count()}n, {literal(board, mask)}):\n")
        text.append(decision(state, table[state], indices, root) if mask else "  {==}\n\n")
    out.write(filename, "".join(text).rstrip() + "\n")
    edges = sum(mask.bit_count() for _, mask in order)
    print(f"{Path(filename).stem.upper()}_EMITTED positions={len(order)} moves={edges} ends={len(ends)}")


def emit_reduction(out):
    """Leave exactly the later-bag premise for the concrete predicate."""
    header = proof.header(out, "Closure.bend", [
        ("Tetris/Game.bend", "G", True),
        ("Proofs/FamilyDraw.bend", "Step", True),
        ("Boundary.bend", "Atlas", False),
        ("Opening.bend", "Opening", False),
        ("Proofs/FamilyRepresentative.bend", "Reps", True),
        ("Proofs/ReturnBranches.bend", "Branches", True),
        ("Proofs/FamilyPolicy.bend", "Policy", True),
        ("Proofs/FirstLossWords.bend", "Words", True),
    ])
    out.write("Closure.bend", header + """# 08. Online policies and entry
#
# Guarantees: ruling out a failed return to the frozen boundary family proves infinite play.
# Why it matters: all game data in the statement are fixed, and the first-bag proof supplies entry.
law frozen_boundary_suffices:
  for refute: Reps.FailedRepresentative(~Atlas.accepts) -> Empty
  Branches.InfinitePlay()
def frozen_boundary_suffices(refute):
  Reps.representatives_play_forever(~Atlas.accepts,
    Step.unpack(~Reps.family(~Atlas.accepts), G.init(), Opening.frozen_family_opening()), refute)

# Guarantees: the same return condition forces every first-loss count of the fixed visible-turn rule to zero.
# Why it matters: the rule consults the diagram and the turn without the strategy files or a separate recurrence.
law frozen_policy_zero:
  for refute: Reps.FailedRepresentative(~Atlas.accepts) -> Empty
  for +offset: Nat
  {Words.mass(~Unit, ~Policy.choose(~Reps.family(~Atlas.accepts)), Unit{}, offset, G.pieces(), G.init()) == 0n : Nat}
def frozen_policy_zero(refute, offset):
  Policy.representatives_zero(~Atlas.accepts,
    Step.unpack(~Reps.family(~Atlas.accepts), G.init(), Opening.frozen_family_opening()), refute, offset)
""")


# Keep the same type as Step.assemble. Expanding the alias here can
# cause the checker to evaluate the full search from the empty board.
CONCLUSION = """# 08. Online policies and entry
#
# Guarantees: there is an online strategy from empty into the displayed family after any first bag.
# Why it matters: the terminal equations check the family predicate on every distinct first-bag landing.
law frozen_family_opening:
  Cache.Won(~Reps.family(~Atlas.accepts), 7n, G.init())
def frozen_family_opening():
"""


def emit_opening(source, directory):
    record, moves = find_record(source / "streams/000.bin", EMPTY)
    table, order, ends = read_strategy(moves)
    check_ends(table, ends)
    keys = family_keys(source / "family.txt", ends)
    directory.mkdir(parents=True)
    (directory / "empty.bin").write_bytes(record + struct.pack("<cQ", b"Z", 1))
    (directory / "empty.txt").write_text("0 0 0 0 0 0 0 0 0 0\n")
    (directory / "ends.txt").write_text("".join(f"1 {' '.join(map(str, b))}\n" for b in ends))
    out = proof.Out(str(directory), "Opening")
    emit_boundary(out, keys)
    emit_bag(out, table, order, ends, "Opening.bend", "G.init()", CONCLUSION)
    emit_reduction(out)
    return ends


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: gen-family-opening.py CERTIFICATE_DIR NEW_OUTPUT_DIR")
    emit_opening(Path(sys.argv[1]), Path(sys.argv[2]))
