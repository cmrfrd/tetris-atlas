#!/usr/bin/env python3
"""Require the new geometric laws to reject isolated, well-typed core defects."""
from pathlib import Path
import shutil
import subprocess
import tempfile

project = Path(__file__).resolve().parents[1]
scratch = Path(tempfile.mkdtemp(prefix="bend-mutations-", dir=project.parent / "artifacts"))
source = (project / "Tetris" / "Game.bend").read_text()
mutations = [
    ("cells", "  3221225474\n", "  2147483650\n", "Laws.shape_cells"),
    ("offset", "  2147483651\n", "  2147483650\n", "Laws.shape_offsets"),
    ("width", "Shape{col_1100(), col_1100(), 0, 0, 2n}",
     "Shape{col_1100(), col_1100(), 0, 0, 1n}", "Laws.shape_width"),
    ("window", "Board{a, p, q, r, s, f, g, h, i, j}",
     "Board{a, p, q, r, s, g, f, h, i, j}", "Laws.window_round_trip"),
    ("bounds", "Nat.is_le(column, Nat.sub(10n, width))",
     "Nat.is_le(column, 10n)", "Laws.right_wall"),
]
for name, old, new, law in mutations:
    if source.count(old) != 1:
        raise RuntimeError(f"Mutation {name} needs one matching site; update it for the final core.")
    case = scratch / name
    (case / "Tetris").mkdir(parents=True)
    (case / "Tetris" / "Game.bend").write_text(source.replace(old, new, 1))
    for file in ("LAWS.bend", "PROOF.bend"):
        shutil.copyfile(project / file, case / file)
    got = subprocess.run(["python3", str(project / "scripts" / "check.py"),
                          str(case / "PROOF.bend"), "--check-only"],
                         capture_output=True, text=True, check=False)
    text = got.stdout + got.stderr
    (case / "rejection.log").write_text(text)
    if got.returncode == 0 or "SOME PROOFS FAIL" not in text or law not in text:
        raise RuntimeError(f"Mutation {name} was not rejected by {law}:\n{text}")
    print(f"Rejected core mutation {name}: {law}")
