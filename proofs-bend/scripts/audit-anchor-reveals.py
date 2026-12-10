#!/usr/bin/env python3
"""Compare the archived complete inverse layers and report reveal overlap."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
from pathlib import Path
import struct

SUFFIX_PIECES = dict(zip((1, 2, 4, 8, 16), "OISZT"))
PREDECESSOR = struct.Struct("<IIB")
SUFFIX_MASK = sum(SUFFIX_PIECES)
COLUMN_BITS = 6
COLUMNS_PER_WORD = 5
COLUMN_MASK = (1 << COLUMN_BITS) - 1
WORD_BITS = COLUMN_BITS * COLUMNS_PER_WORD


def verify_layer_parity(bend: Path, rust: Path) -> None:
    for depth in range(len(SUFFIX_PIECES) + 1):
        name = f"winning-{depth}.csv"
        with (bend / name).open(newline="") as first, (rust / name).open(newline="") as second:
            bend_rows = {tuple(map(int, row)) for row in csv.reader(first)}
            rust_rows = {tuple(map(int, row)) for row in csv.reader(second)}
        if bend_rows != rust_rows:
            raise ValueError(f"Bend and Rust differ at reverse depth {depth}")
        if depth == len(SUFFIX_PIECES) and any(mask == SUFFIX_MASK for _, _, mask in bend_rows):
            raise ValueError("archived layer contains a winning board for the suffix")
        print(f"reverse_layer={depth} matching_states={len(bend_rows)}")


def columns(low: int, high: int) -> tuple[int, ...]:
    return tuple(
        (word >> (COLUMN_BITS * col)) & COLUMN_MASK
        for word in (low, high)
        for col in range(COLUMNS_PER_WORD)
    )


def audit_reveals(predecessors: Path) -> None:
    support: dict[tuple[int, int], set[int]] = defaultdict(set)
    records = 0
    for low, high, piece in PREDECESSOR.iter_unpack(predecessors.read_bytes()):
        if piece not in SUFFIX_PIECES:
            raise ValueError(f"unexpected reveal mask {piece}")
        if (low | high) >> WORD_BITS:
            raise ValueError("nonzero board padding")
        support[low, high].add(piece)
        records += 1
    if not support:
        raise ValueError("empty predecessor file")

    print(f"predecessor_records={records} unique_boards={len(support)}")
    counts = Counter(piece for pieces in support.values() for piece in pieces)
    for piece, name in SUFFIX_PIECES.items():
        print(f"piece={name} boards={counts[piece]}")
    for left, right in combinations(SUFFIX_PIECES, 2):
        overlap = sum(left in pieces and right in pieces for pieces in support.values())
        print(f"pair={SUFFIX_PIECES[left]}{SUFFIX_PIECES[right]} boards={overlap}")


    by_skyline: dict[tuple[int, ...], dict[int, list[tuple[int, ...]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for (low, high), pieces in support.items():
        board = columns(low, high)
        skyline = tuple(word.bit_length() for word in board)
        for piece in pieces:
            by_skyline[skyline][piece].append(board)

    shared = [(skyline, pieces) for skyline, pieces in by_skyline.items() if len(pieces) > 1]
    print(f"distinct_skylines={len(by_skyline)} shared_skylines={len(shared)}")
    for skyline, pieces in sorted(shared):
        print(f"skyline={skyline}")
        for piece, boards in sorted(pieces.items()):
            print(f"  piece={SUFFIX_PIECES[piece]} columns={sorted(boards)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bend", type=Path, help="archived Bend reverse-layer directory")
    parser.add_argument("rust", type=Path, help="archived Rust reverse-layer directory")
    args = parser.parse_args()

    verify_layer_parity(args.bend, args.rust)
    suffix = f"predecessors-{SUFFIX_MASK:03}.bin"
    audit_reveals(args.bend / f"layer-{len(SUFFIX_PIECES)}" / suffix)


if __name__ == "__main__":
    main()
