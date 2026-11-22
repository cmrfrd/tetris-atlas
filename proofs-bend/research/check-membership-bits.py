#!/usr/bin/env python3
"""Compile and exhaustively check a finite frozen SQL family's native prefilter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sqlite3
import subprocess

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path, help="fresh artifact directory")
parser.add_argument("--database", type=Path, required=True)
parser.add_argument("--descriptor", type=Path, required=True)
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        while block := file.read(1048576):
            h.update(block)
    return h.hexdigest()


def run(command, name, success=True):
    with (out / (name + ".log")).open("w") as log:
        child = subprocess.Popen(["/usr/bin/time", "-l", *map(str, command)],
                                 stdout=log, stderr=log, start_new_session=True)
        try:
            code = child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError(name + " exceeded sixty wall seconds")
    assert (code == 0) == success, (name, code, str(out / (name + ".log")))


descriptor = args.descriptor.resolve()
database = args.database.resolve()
f = json.loads(descriptor.read_text())
assert f["format"] == "exact-target-prefilter-u32le-v1" and f["bytes"] == 2097152 and f["hashes"] == 4
data = Path(f["file"])
assert data.stat().st_size == 2097152 and sha(data) == f["sha256"]
assert sha(database) == f["targetDatabaseSha256"]
bits = data.read_bytes()


def maybe(key):
    a = 2166136261
    for value in key:
        a = ((a ^ value) * 16777619) & 0xffffffff
    b = a ^ (a >> 16)
    b = (b * 0x7feb352d) & 0xffffffff
    b ^= b >> 15
    b = (b * 0x846ca68b) & 0xffffffff
    step = (b ^ (b >> 16)) | 1
    return all(bits[((a + i * step) & 0xffffff) >> 3] & (1 << (((a + i * step) & 0xffffff) & 7)) for i in range(4))


db = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
db.executescript("PRAGMA cache_size=-8192; PRAGMA mmap_size=0; PRAGMA temp_store=FILE;")
expected = {}
count = 0
fingerprint = 2166136261
with (out / "members.bin").open("wb") as file:
    for key, in db.execute("SELECT key FROM states ORDER BY key"):
        assert type(key) is bytes and len(key) == 10 and maybe(key)
        file.write(key)
        count += 1
        assert count <= 1600000, "family exceeds bounded audit input"
        fingerprint = ((fingerprint ^ 1) * 16777619) & 0xffffffff
assert count == f["members"]
expected["members"] = {"rows": count, "missed": 0, "fingerprint": fingerprint, "malformed": 0}
rng = random.Random(20261122)
missed = 0
fingerprint = 2166136261
false_positives = []
with (out / "differential.bin").open("wb") as file:
    for _ in range(10000):
        key = bytes(rng.randrange(256) for _ in range(10))
        yes = bool(maybe(key))
        missed += not yes
        fingerprint = ((fingerprint ^ yes) * 16777619) & 0xffffffff
        file.write(key)
        if yes and db.execute("SELECT 1 FROM states WHERE key=?", (key,)).fetchone() is None:
            false_positives.append(key.hex())
db.close()
expected["differential"] = {"rows": 10000, "missed": missed, "fingerprint": fingerprint, "malformed": 0}
native = out / "check-members"
run([project / "scripts/bend", project / "research/MembershipBitsCheck.bend", "-o", native], "build")
for kind in ("members", "differential"):
    run([native, data, out / (kind + ".bin")], kind)
    assert json.loads((out / (kind + ".log")).read_text().splitlines()[0]) == expected[kind]
(out / "short-filter.bin").write_bytes(b"\0")
run([native, out / "short-filter.bin", out / "members.bin"], "short-filter", success=False)
(out / "malformed-keys.bin").write_bytes(b"\0")
run([native, data, out / "malformed-keys.bin"], "malformed-keys")
assert json.loads((out / "malformed-keys.log").read_text().splitlines()[0])["malformed"] == 1
assert sha(database) == f["targetDatabaseSha256"] and sha(data) == f["sha256"]
report = {"status": "PASS", "sourceSha256": sha(__file__), "descriptorSha256": sha(descriptor),
          "databaseSha256": sha(database), "filterSha256": sha(data), "nativeSha256": sha(native),
          "filterCoreSha256": sha(project / "research/MembershipBits.bend"),
          "loaderSha256": sha(project / "research/MembershipBitsIO.bend"),
          "checkerSourceSha256": sha(project / "research/MembershipBitsCheck.bend"),
          "expected": expected, "sqlRejectedFalsePositiveKeys": false_positives,
          "shortFilterRejected": True, "malformedRecordFlagged": True,
          "scope": "Complete finite stored-member check plus differential fingerprint/SQL controls and bounded native stream loading. No universal hash/codec, host/backend, kernel or survival theorem."}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
