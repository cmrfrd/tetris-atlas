#!/usr/bin/env python3
"""Exercise bag-closure rank equations with a closed cycle and a removed chain."""

import hashlib
from itertools import combinations, islice
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def board(cells, from_right=False):
    columns = bytes([1] * cells + [0] * (10 - cells))
    return (columns[::-1] if from_right else columns).hex()


def extended(columns):
    return "".join(f"{column:05x}" for column in columns)


def option(root, end):
    return {"root": root, "option": hashlib.sha256((root + end).encode()).hexdigest(),
            "ends": [end]}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def check(directory, catalog_rows, rank_rows, failure=None, bad_digest=False, *,
          append_rows=(), broken_boundary=False, reverse_appends=False):
    directory.mkdir()
    catalog = directory / "catalog.jsonl"
    ranks = directory / "ranks.jsonl"
    output = directory / "result.json"
    write_rows(catalog, catalog_rows)
    write_rows(ranks, rank_rows)
    appends = []
    for index, rows in enumerate(append_rows):
        path = directory / f"append-{index}.jsonl"
        write_rows(path, rows)
        appends.append(path)
    if broken_boundary:
        catalog.write_bytes(catalog.read_bytes().removesuffix(b"\n"))
    joined = b"".join(path.read_bytes() for path in (catalog, *appends))
    digest = "0" * 64 if bad_digest else hashlib.sha256(joined).hexdigest()
    checker = Path(__file__).with_name("check-bag-closure.py")
    order = reversed(appends) if reverse_appends else appends
    arguments = [argument for path in order for argument in ("--append", str(path))]
    completed = subprocess.run(
        [sys.executable, str(checker), str(catalog), str(ranks), digest, str(output), *arguments],
        text=True, capture_output=True, timeout=30,
    )
    if failure:
        assert completed.returncode == 1 and failure in completed.stderr, completed
        assert not output.exists()
    else:
        assert completed.returncode == 0, completed.stderr
        result = json.loads(output.read_text())
        assert (result["retained"], result["removed"], result["lastRemovalRound"]) == (5, 3, 3)


def main():
    closed = [board(phase) for phase in (0, 8, 6, 4, 2)]
    outside = board(8, from_right=True)
    chain = [bytes([3] * 5 + [0] * 5).hex(), board(2, True), board(4, True)]
    catalog = [option(a, b) for a, b in zip(closed, closed[1:] + closed[:1], strict=True)]
    catalog.append(option(closed[0], outside))
    catalog.extend(option(a, b) for a, b in zip(chain, [outside] + chain[:2], strict=True))
    ranks = [{"root": root, "rank": None} for root in closed]
    ranks.extend({"root": root, "rank": rank} for rank, root in enumerate(chain, 1))
    with tempfile.TemporaryDirectory(prefix="bag-closure-fixtures-") as temp:
        root = Path(temp)
        check(root / "valid", catalog, ranks)
        shards = (catalog[2:6], catalog[6:])
        check(root / "sharded", catalog[:2], ranks, append_rows=shards)
        check(root / "boundary", catalog[:2], ranks, "must end with a newline",
              append_rows=shards, broken_boundary=True)
        check(root / "reversed", catalog[:2], ranks, "SHA-256 mismatch",
              append_rows=shards, reverse_appends=True)
        check(root / "early", catalog, [*ranks[:-2], {**ranks[-2], "rank": 1}, ranks[-1]],
              "outlasts the claimed rank")
        check(root / "late", catalog, [*ranks[:-1], {**ranks[-1], "rank": 4}],
              "no option witnesses")
        check(root / "missing", catalog, ranks[:-1], "missing rank")
        check(root / "false-retained", catalog, [*ranks[:-1], {**ranks[-1], "rank": None}],
              "no option witnesses")
        check(root / "digest", catalog, ranks, "SHA-256 mismatch", bad_digest=True)
        check(root / "phase", [option(closed[0], closed[0]), *catalog[1:]], ranks,
              "incorrect bag phase")
        tall_cycle = [closed[0], extended([0x8007f] + [0] * 9),
                      *closed[2:4], extended([0] * 9 + [0x101])]
        tall_options = [option(a, b) for a, b in
                        zip(tall_cycle, tall_cycle[1:] + tall_cycle[:1], strict=True)]
        tall_ranks = [{"root": key, "rank": None} for key in tall_cycle] + ranks[5:]
        tall_catalog = tall_options + catalog[5:]
        many_ends = [extended([0x80000 | sum(1 << bit for bit in bits)] + [0] * 9)
                     for bits in islice(combinations(range(19), 7), 5_040)]
        check(root / "mixed-width", tall_catalog, tall_ranks,
              append_rows=([{**tall_options[0], "ends": many_ends}],))
        alias = extended(bytes.fromhex(closed[1]))
        check(root / "wide-alias", [option(closed[0], alias), *catalog], ranks,
              "noncanonical extended board key")
        check(root / "wide-phase", [option(closed[0], tall_cycle[-1]), *tall_catalog],
              tall_ranks, "incorrect bag phase")
    print("Bag closure rank fixtures passed")


if __name__ == "__main__":
    main()
