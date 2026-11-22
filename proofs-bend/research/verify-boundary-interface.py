#!/usr/bin/env python3
"""Replay a complete sharded boundary interface; positives do not imply safety."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

parser = argparse.ArgumentParser(description=__doc__)
for name in ["input", "engine", "summary", "output"]:
    parser.add_argument(name, type=Path)
parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
args = parser.parse_args()
project = Path(__file__).resolve().parents[1]
repo = project.parent
checker = Path(__file__).with_name("check-boundary-interface.mjs")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    assert Path(path).stat().st_size <= 2097152, "oversized metadata"
    return json.loads(Path(path).read_text())


cfg, source = read(args.input), read(args.summary)
assert cfg["format"] == "boundary-interface-input-v1"
assert type(cfg["roots"]) is int and 1 <= cfg["roots"] <= 1600000
assert source["status"] == "COMPLETE_UNTRUSTED_INTERFACE"
records = sorted(source["records"], key=lambda item: item["chunk"])
assert [r["chunk"] for r in records] == list(range((cfg["roots"] + 4095) // 4096)), "missing or repeated chunks"
args.output.mkdir(parents=True, exist_ok=False)
begin = time.monotonic()
checker_sha = sha(checker)
results = []


def check(item):
    assert sha(item["receipt"]) == item["receiptSha256"]
    receipt = read(item["receipt"])
    low = item["chunk"] * 4096
    assert receipt["chunk"] == item["chunk"] and receipt["low"] == low
    assert receipt["rows"] == min(4096, cfg["roots"] - low)
    log = args.output / ("part-" + str(item["chunk"]).zfill(4) + ".log")
    command = ["/usr/bin/time", "-l", "bun", "--smol", "--no-env-file",
               "--config=" + str(project / "scripts/bunfig.toml"), "--no-install",
               str(checker), str(args.input.resolve()), str(args.engine.resolve()), item["receipt"]]
    with log.open("x") as stream:
        child = subprocess.Popen(command, cwd=repo, stdout=stream, stderr=stream, start_new_session=True)
        try:
            code = child.wait(timeout=50)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError("shard exceeded fifty wall seconds")
    assert code == 0, (item["chunk"], code, str(log))
    result = json.loads(log.read_text().splitlines()[0])
    assert result["status"] == "PASS_COMPLETE_FINITE_INTERFACE_SHARD"
    assert result["sourceSha256"] == checker_sha
    assert result["receiptSha256"] == item["receiptSha256"]
    return {"chunk": item["chunk"], "logSha256": sha(log), **result}


def report(status, error=None):
    result = {"status": status, "sourceSha256": sha(__file__), "checkerSha256": checker_sha,
              "inputSha256": sha(args.input), "scanSha256": sha(args.summary),
              "rows": sum(r["rows"] for r in results), "positive": sum(r["positive"] for r in results),
              "failures": [sum(r["failures"][p] for r in results) for p in range(7)],
              "gameCalls": sum(r["gameCalls"] for r in results), "workers": args.workers,
              "seconds": time.monotonic() - begin, "results": results,
              "scope": "Finite predecessor classification relative to the fixed exact corpus. No safety or unrestricted losing-state claim."}
    if error is not None:
        result["error"] = str(error)
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


try:
    for offset in range(0, len(records), 16):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results.extend(pool.map(check, records[offset:offset + 16]))
        report("PARTIAL_UNKNOWN")
        print(json.dumps({"chunks": len(results), "of": len(records), "seconds": time.monotonic() - begin}), flush=True)
    assert sum(r["rows"] for r in results) == cfg["roots"] == source["rows"]
    assert sum(r["positive"] for r in results) == source["positive"]
    assert [sum(r["failures"][p] for r in results) for p in range(7)] == source["failures"]
    assert sha(checker) == checker_sha
    final = report("PASS_COMPLETE_FINITE_INTERFACE")
except Exception as error:
    report("PARTIAL_UNKNOWN", error)
    raise
print(json.dumps({k: v for k, v in final.items() if k != "results"}), flush=True)
