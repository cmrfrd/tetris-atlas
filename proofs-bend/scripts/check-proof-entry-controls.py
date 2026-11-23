#!/usr/bin/env python3
"""Check entry coverage guards and reject a corrupted literal Bend example."""
from pathlib import Path
import json
import subprocess
import tempfile

from proof_cases import accepted, rejected, source_files, write_case
from proof_entries import ENTRIES, require_coverage

project = Path(__file__).resolve().parents[1]
scratch = Path(tempfile.mkdtemp(prefix="bend-proof-entries-", dir=project.parent / "artifacts"))
files = source_files(project, {})
checks = []
assert require_coverage(files) == files.keys()
checks.append("complete source corpus covered")


def refuse(label, changed, entries, expected):
    try:
        require_coverage(changed, entries)
    except RuntimeError as error:
        assert expected in str(error), str(error)
        checks.append(label)
    else:
        raise AssertionError(label)


refuse("omitted example entry rejected", files,
       tuple(entry for entry in ENTRIES if entry != "Examples/ALL.bend"), "Examples/Capacity.bend")
refuse("orphan example rejected", files | {"Examples/Forgotten.bend": b"import Base\n"},
       ENTRIES, "Examples/Forgotten.bend")
refuse("duplicate entry rejected", files, ENTRIES + (ENTRIES[0],), "Duplicate")
refuse("unknown entry rejected", files, ENTRIES + ("Missing.bend",), "Missing proof source")
refuse("broken transitive import rejected",
       files | {"Examples/ALL.bend": files["Examples/ALL.bend"] + b"import ./Missing.bend as Missing\n"},
       ENTRIES, "Missing proof source")
cycle = {"A.bend": b"import ./B.bend as B\n", "B.bend": b"import ./A.bend as A\n"}
assert require_coverage(cycle, ("A.bend",)) == cycle.keys()
checks.append("graph cycles terminate; Bend validation remains separate")

case = scratch / "case"
write_case(case, files)


def check(log_name):
    got = subprocess.run(["python3", str(project / "scripts/check.py"),
                          str(case / "Examples/ALL.bend"), "--check-only"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    (scratch / log_name).write_text(got.stdout)
    return got


positive = check("positive.log")
assert accepted(positive), positive.stdout
relative = "Examples/HeightEnvelope.bend"
old, new = b"([12n,16n,20n", b"([13n,16n,20n"
assert files[relative].count(old) == 1
changed = files | {relative: files[relative].replace(old, new, 1)}
assert require_coverage(changed) == changed.keys()
(case / relative).write_bytes(changed[relative])
negative = check("rejection.log")
location = "seven_drop_height_envelopes"
assert rejected(negative, location), negative.stdout
checks.append("reachable false example rejected by ordinary Bend after a valid baseline")
report = {"status": "PASS_PROOF_ENTRY_CONTROLS", "checks": checks,
          "sources": len(files), "entries": ENTRIES, "negativeLocation": location}
(scratch / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"status": report["status"], "controls": len(checks), "report": str(scratch / 'report.json')}))
