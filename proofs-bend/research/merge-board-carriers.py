"""Merge bounded binary board partitions without retaining the union in RAM."""

from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from hashlib import file_digest, sha256
from heapq import merge
from pathlib import Path
from tempfile import TemporaryDirectory

STRIDE = 40
PART_ROWS = 65_536
FAN_IN = 64


def batches(items: list[Path], size: int) -> Iterator[list[Path]]:
    for at in range(0, len(items), size):
        yield items[at : at + size]


def sorted_partition(source: dict, output: Path) -> None:
    count = source["rows"]
    assert 0 <= count <= PART_ROWS
    with Path(source["file"]).open("rb") as stream:
        payload = stream.read(STRIDE * count + 1)
    assert len(payload) == STRIDE * count
    assert sha256(payload).hexdigest() == source["sha256"]
    rows = sorted(payload[at : at + STRIDE] for at in range(0, len(payload), STRIDE))
    with output.open("xb") as stream:
        previous = None
        for row in rows:
            assert previous != row, "duplicate board in verified partition"
            stream.write(row)
            previous = row


def emit_merged(
    inputs: list[Path],
    output: Path,
    max_rows: int,
    validate: Callable[[bytes], None],
) -> int:
    assert len(inputs) <= FAN_IN
    with ExitStack() as stack:
        sources = [stack.enter_context(path.open("rb")) for path in inputs]
        streams = [iter(lambda source=source: source.read(STRIDE), b"") for source in sources]
        result = stack.enter_context(output.open("xb"))
        rows = 0
        previous = None
        for row in merge(*streams):
            assert len(row) == STRIDE
            assert previous is None or previous <= row
            if row == previous:
                continue
            assert rows < max_rows, "merged board row budget"
            validate(row)
            result.write(row)
            rows += 1
            previous = row
        return rows


def merge_partitions(
    parts: Iterable[dict], output: Path, max_rows: int, validate: Callable[[bytes], None]
) -> dict:
    """Return the digest and size of the sorted, distinct union.

    Each input descriptor must refer to an independently admitted partition.
    The callback validates rows while merging, before any output is published.
    """
    assert max_rows >= 0 and not output.exists()
    with TemporaryDirectory(prefix="merge-boards-", dir=output.parent) as scratch:
        directory = Path(scratch)
        runs = []
        for index, part in enumerate(parts):
            run = directory / f"part-{index:07}.bin"
            sorted_partition(part, run)
            runs.append(run)

        generation = 0
        while len(runs) > FAN_IN:
            compacted = []
            for index, inputs in enumerate(batches(runs, FAN_IN)):
                run = directory / f"merge-{generation}-{index:07}.bin"
                emit_merged(inputs, run, max_rows, validate)
                compacted.append(run)
                for item in inputs:
                    item.unlink()
            runs = compacted
            generation += 1

        complete = directory / "complete.bin"
        rows = emit_merged(runs, complete, max_rows, validate)
        with complete.open("rb") as stream:
            signature = file_digest(stream, "sha256").hexdigest()
        complete.rename(output)
    return {"rows": rows, "sha256": signature, "file": str(output.resolve())}
