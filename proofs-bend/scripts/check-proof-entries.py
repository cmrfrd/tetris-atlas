#!/usr/bin/env python3
"""Check the complete pure Bend source closure through the shared proof entries."""
import argparse
from pathlib import Path
import subprocess

from proof_cases import source_files
from proof_entries import ENTRIES, require_coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verdict", action="store_true", help="also use the optional BendTT kernel")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    files = source_files(project, {})
    tool_names = ("scripts/check-proof-entries.py", "scripts/proof_entries.py",
                  "scripts/proof_cases.py", "scripts/check.py", "scripts/bend",
                  "scripts/common.sh", "toolchain.env")
    tools = {name: (project / name).read_bytes() for name in tool_names}

    def unchanged_tools():
        if any((project / name).read_bytes() != data for name, data in tools.items()):
            raise RuntimeError("Proof checker inputs changed during the proof checks.")

    reached = require_coverage(files)
    print(f"Proof input coverage: {len(reached)} Bend files across {len(ENTRIES)} entries.", flush=True)
    flag = "--verdict" if args.verdict else "--check-only"
    for entry in ENTRIES:
        unchanged_tools()
        print(f"Checking {entry}", flush=True)
        result = subprocess.run(["python3", str(project / "scripts/check.py"),
                                 str(project / entry), flag], check=False)
        if result.returncode:
            raise SystemExit(result.returncode)
    if source_files(project, {}) != files:
        raise RuntimeError("Bend source files changed during the proof checks.")
    unchanged_tools()


if __name__ == "__main__":
    main()
