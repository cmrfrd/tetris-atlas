#!/usr/bin/env python3
"""Extract the empty-board strategy from the first stream and emit a Bend entry proof.

Run from proofs-bend with the prepared certificate directory and a fresh
output directory. Only the empty record is decoded here. Run both full
verifiers separately for closure and check Opening.bend for entry.
"""
import hashlib
import runpy
import struct
import sys
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
HEADER = struct.Struct("<c10IQ")
MAX_MOVES = 7 + 42 + 210 + 840 + 2520 + 5040 + 5040
EMPTY = (0,) * 10
DRAW_ORDER = "IJLOSTZ"
FULL = (1 << len(DRAW_ORDER)) - 1
FAMILY_SHA256 = "c2b7e0569bb72d520e01be95c4cd07aedf995ba751f7dfe50412e9c8a10a3aad"

# Reuse the project's literal generator and the independent drop implementation.
proof = SimpleNamespace(**runpy.run_path(str(PROJECT / "scripts/gen-family-proof.py")))
game = SimpleNamespace(**runpy.run_path(str(PROJECT / "search-c/verify_share_cert.py")))
gst = proof.gst


def empty_record(source):
    """Within a chunk the order of the producer's workers is immaterial."""
    with source.open("rb") as stream:
        for _ in range(50_000):
            header = stream.read(HEADER.size)
            if len(header) != HEADER.size:
                break
            tag, *columns, n = HEADER.unpack(header)
            if tag != b"R" or not 0 < n <= MAX_MOVES:
                raise ValueError("bad strategy header")
            if tuple(columns) == EMPTY:
                moves = stream.read(n)
                if len(moves) != n:
                    raise ValueError("short empty record")
                return header + moves, moves
            stream.seek(n, 1)
    raise ValueError("no empty-board record in chunk 000")


def rotation_order(piece):
    def footprint(rotation):
        return sum(1 << (4 * y + x) for x, y in game.CELLS[piece][rotation])

    return sorted(range(game.NROT[piece]), key=footprint)


def read_strategy(moves):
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
                raise ValueError("absent or invalid opening move")
            rotation = rotations[p][code >> 4]
            column = code & 15
            child = game.drop(board, p, rotation, column)
            if child is None:
                raise ValueError("losing opening move")
            rest = mask ^ gst.MASK[piece]
            replies[piece] = rotation, column, child, rest
            walk(child, rest)
        strategy[board, mask] = replies

    walk(EMPTY, FULL)
    if next(choices, None) is not None:
        raise ValueError("unused moves in empty record")
    return gst.merge([(EMPTY, strategy)])


def check_ends(path, table, ends):
    """Exhaust the opening orders and compare their landings to the frozen text."""
    landings = set()
    for order in permutations(DRAW_ORDER):
        state = EMPTY, FULL
        for piece in order:
            _, _, board, rest = table[state][piece]
            state = board, rest
        if rest:
            raise ValueError("unconsumed draw")
        landings.add(board)
    if landings != set(ends):
        raise ValueError("opening endpoints differ")
    missing = {" ".join(map(str, board)).encode() for board in ends}
    digest = hashlib.sha256()
    with path.open("rb") as family:
        for line in family:
            digest.update(line)
            missing.discard(line.strip())
    if digest.hexdigest() != FAMILY_SHA256 or missing:
        raise ValueError("incorrect family or uncovered opening")


def population(board):
    return sum(col.bit_count() for col in board)


def literal(board, mask):
    # Use the identical constructor in the reply and its expected type.
    # A named state can force conversion to evaluate the whole suffix.
    return f"G.State{{{gst.board_text(board)}, {mask}}}"


def decision(state, replies, indices):
    """Use stream order. Every child has one fewer remaining piece."""
    board, mask = state
    source = "G.init()" if mask == FULL else literal(board, mask)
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
            f"Step.played_draw(~member, {depth}n, G.draw({source}, G.{piece}{{}}), "
            f"{gst.ROT[rotation]}, {column}n, {literal(child, rest)}, {lines}n, {{==}}, w{index}())"
        )
    return (f"  Step.assemble(~member, {depth}n, {source}, {{==}},\n    "
            + ",\n    ".join(terms) + ")\n\n")


def emit(directory, table, order, ends):
    """Share proofs by complete state. No strategy lookup is evaluated in the kernel."""
    out = proof.Out(str(directory), "Opening")
    text = [proof.header(out, "Opening.bend", [
        ("Tetris/Game.bend", "G", True),
        ("Tetris/BoardSet.bend", "Boards", True),
        ("Proofs/FamilyCache.bend", "Cache", True),
        ("Proofs/FamilyDraw.bend", "Step", True),
    ]), "def ends() -> Boards.BoardSet:\n", proof.set_text(ends),
        "\n\ndef member(b: G.Board) -> Bool:\n  Boards.has(ends(), b)\n\n"]
    states = [(b, 0) for b in ends] + sorted(order, key=lambda pair: pair[1].bit_count())
    indices = {state: i for i, state in enumerate(states)}
    for i, state in enumerate(states):
        board, mask = state
        if state == (EMPTY, FULL):
            text.append(CONCLUSION)
        else:
            text.append(f"def w{i}() -> Cache.Won(~member, {mask.bit_count()}n, {literal(board, mask)}):\n")
        text.append(decision(state, table[state], indices) if mask else "  {==}\n\n")
    out.write("Opening.bend", "".join(text).rstrip() + "\n")
    edges = sum(mask.bit_count() for _, mask in order)
    print(f"OPENING_EMITTED positions={len(order)} moves={edges} ends={len(ends)}")


# Keep the same type as Step.assemble. Expanding the alias here can
# cause the checker to evaluate the full search from the empty board.
CONCLUSION = """# 08. Online policies and entry
#
# Guarantees: there is an online strategy from empty into the displayed set after any first bag.
# Why it matters: the set lists the landings of the empty record of the seven-piece witness.
law frozen_family_opening:
  Cache.Won(~member, 7n, G.init())
def frozen_family_opening():
"""


def main(source, directory):
    record, moves = empty_record(source / "streams/000.bin")
    table, order, ends = read_strategy(moves)
    check_ends(source / "family.txt", table, ends)
    directory.mkdir(parents=True)
    (directory / "empty.bin").write_bytes(record + struct.pack("<cQ", b"Z", 1))
    (directory / "empty.txt").write_text("0 0 0 0 0 0 0 0 0 0\n")
    (directory / "ends.txt").write_text("".join(f"1 {' '.join(map(str, b))}\n" for b in ends))
    emit(directory, table, order, ends)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: gen-family-opening.py CERTIFICATE_DIR NEW_OUTPUT_DIR")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
