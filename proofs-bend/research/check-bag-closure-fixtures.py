#!/usr/bin/env python3
"""Exercise bag-closure rank equations with a closed cycle and a removed chain."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def board(cells, from_right=False):
    columns = bytes([1] * cells + [0] * (10 - cells))
    return (columns[::-1] if from_right else columns).hex()


def option(root, end):
    return {"root": root, "option": hashlib.sha256((root + end).encode()).hexdigest(),
            "ends": [end]}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def check(directory, catalog_rows, rank_rows, failure=None, bad_digest=False):
    directory.mkdir()
    catalog = directory / "catalog.jsonl"
    ranks = directory / "ranks.jsonl"
    output = directory / "result.json"
    write_rows(catalog, catalog_rows)
    write_rows(ranks, rank_rows)
    digest = "0" * 64 if bad_digest else hashlib.sha256(catalog.read_bytes()).hexdigest()
    checker = Path(__file__).with_name("check-bag-closure.py")
    completed = subprocess.run(
        [sys.executable, str(checker), str(catalog), str(ranks), digest, str(output)],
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
    print("Bag closure rank fixtures passed")


if __name__ == "__main__":
    main()
