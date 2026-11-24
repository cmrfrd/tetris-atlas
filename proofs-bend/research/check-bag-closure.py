#!/usr/bin/env python3
"""Verify simultaneous pruning ranks for a digest-pinned bag-policy catalog."""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path
import re
import sqlite3
import tempfile


MAX_ROOTS = 2_000_000
RETAINED = MAX_ROOTS + 1
MAX_ENDPOINTS = 5_040
# Allow one maximum-size row of twenty-bit column keys, including JSON separators.
MAX_OPTION_BYTES = MAX_ENDPOINTS * (50 + 4) + 256
KEY = re.compile(r"(?:[0-9a-f]{20}|[0-9a-f]{50})")
DIGEST = re.compile(r"[0-9a-f]{64}")


def records(path, limit, digest, *, require_newline=False):
    with path.open("rb") as stream:
        line_number = 0
        while line := stream.readline(limit + 1):
            line_number += 1
            if len(line) > limit:
                raise ValueError(f"{path}:{line_number} exceeds {limit} bytes")
            if require_newline and not line.endswith(b"\n"):
                raise ValueError(f"{path}:{line_number} must end with a newline before the next shard")
            digest.update(line)
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number} must contain one JSON object")
            yield item


def key(text):
    if not isinstance(text, str) or not KEY.fullmatch(text):
        raise ValueError(f"invalid board key {text!r}")
    if len(text) == 50 and all(int(text[i:i + 5], 16) <= 255 for i in range(0, 50, 5)):
        raise ValueError(f"noncanonical extended board key {text!r}")
    words = bytes.fromhex(text)
    phase = sum(word.bit_count() for word in words) % 10
    if phase % 2:
        raise ValueError(f"odd bag phase for {text}")
    return words, phase


def load_ranks(db, path):
    digest = hashlib.sha256()
    count = 0
    for item in records(path, 256, digest):
        if item.keys() != {"root", "rank"}:
            raise ValueError("expected root and rank in the rank certificate")
        root, _ = key(item["root"])
        rank = item["rank"]
        if rank is not None and (type(rank) is not int or not 1 <= rank <= MAX_ROOTS):
            raise ValueError(f"invalid removal rank for {item['root']}")
        count += 1
        if count > MAX_ROOTS:
            raise ValueError("too many roots")
        db.execute("INSERT INTO ranks (root, rank) VALUES (?, ?)",
                   (root, RETAINED if rank is None else rank))
    if not count:
        raise ValueError("empty rank certificate")
    return count, digest.hexdigest()


def minimum_rank(db, children):
    minimum = RETAINED
    # A missing end denotes a board outside the frozen universe, with rank zero.
    for offset in range(0, len(children), 256):
        chunk = children[offset:offset + 256]
        placeholders = ",".join("?" for _ in chunk)
        count, rank = db.execute(
            f"SELECT count(*), min(rank) FROM ranks WHERE root IN ({placeholders})", chunk
        ).fetchone()
        if count != len(chunk):
            return 0
        minimum = min(minimum, rank)
    return minimum


def catalog_records(catalog, appended, digest):
    paths = (catalog, *appended)
    for index, path in enumerate(paths):
        yield from records(path, MAX_OPTION_BYTES, digest, require_newline=index + 1 < len(paths))


def verify(db, catalog, ranks, expected_digest, *, appended=()):
    db.executescript("""
        PRAGMA cache_size=-8192;
        PRAGMA mmap_size=0;
        PRAGMA temp_store=FILE;
        CREATE TABLE ranks (
            root BLOB PRIMARY KEY,
            rank INTEGER NOT NULL,
            witness INTEGER NOT NULL DEFAULT 0
        ) WITHOUT ROWID;
    """)
    count, rank_digest = load_ranks(db, ranks)
    options = 0
    edges = 0
    digest = hashlib.sha256()
    for item in catalog_records(catalog, appended, digest):
        if item.keys() != {"root", "option", "ends"}:
            raise ValueError("expected root, option and ends in the catalog")
        root, phase = key(item["root"])
        option = item["option"]
        if not isinstance(option, str) or not DIGEST.fullmatch(option):
            raise ValueError(f"invalid option digest for {item['root']}")
        row = db.execute("SELECT rank, witness FROM ranks WHERE root = ?", (root,)).fetchone()
        if row is None:
            raise ValueError(f"missing rank for {item['root']}")
        rank, witness = row
        ends = item["ends"]
        if not isinstance(ends, list) or not 1 <= len(ends) <= MAX_ENDPOINTS:
            raise ValueError(f"invalid endpoint count for {option}")
        children = []
        for end in ends:
            child, end_phase = key(end)
            if end_phase != (phase + 8) % 10:
                raise ValueError(f"incorrect bag phase for endpoint {end} of {option}")
            children.append(child)
        if len(set(children)) != len(children):
            raise ValueError(f"duplicate endpoints for {option}")

        child_rank = minimum_rank(db, children)
        limit = RETAINED if rank == RETAINED else rank - 1
        if child_rank > limit:
            raise ValueError(f"option {option} outlasts the claimed rank of {item['root']}")
        if child_rank == limit and not witness:
            db.execute("UPDATE ranks SET witness = 1 WHERE root = ?", (root,))
        options += 1
        edges += len(children)

    if digest.hexdigest() != expected_digest:
        raise ValueError("catalog SHA-256 mismatch")
    missing = db.execute("SELECT hex(root) FROM ranks WHERE witness = 0 LIMIT 1").fetchone()
    if missing:
        raise ValueError(f"no option witnesses the claimed rank of {missing[0].lower()}")
    retained, last_round = db.execute(
        "SELECT count(CASE WHEN rank = ? THEN 1 END), "
        "max(CASE WHEN rank != ? THEN rank END) FROM ranks", (RETAINED, RETAINED)
    ).fetchone()
    return {
        "status": "PASS_BAG_CLOSURE_RANKS",
        "catalogSha256": expected_digest,
        "ranksSha256": rank_digest,
        "roots": count,
        "options": options,
        "endpointEdges": edges,
        "retained": retained,
        "removed": count - retained,
        "lastRemovalRound": last_round or 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("ranks", type=Path)
    parser.add_argument("catalog_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--append", action="append", type=Path, default=[],
                        help="additional catalog shard, in digest order (repeatable)")
    parser.add_argument("--temp-dir", type=Path, help="parent directory for the temporary SQLite file")
    args = parser.parse_args()
    if not DIGEST.fullmatch(args.catalog_sha256):
        parser.error("catalog_sha256 must be a lowercase SHA-256 digest")
    try:
        with tempfile.TemporaryDirectory(dir=args.temp_dir, prefix="bag-closure-") as directory:
            with closing(sqlite3.connect(Path(directory) / "ranks.sqlite")) as db:
                result = verify(db, args.catalog, args.ranks, args.catalog_sha256, appended=args.append)
        result["checkerSha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
