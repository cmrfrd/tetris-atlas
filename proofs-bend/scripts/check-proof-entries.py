#!/usr/bin/env python3
"""Check the complete pure Bend source closure through the shared proof entries."""
import argparse
from pathlib import Path
import subprocess

from proof_cases import source_files, bounded_map
from proof_entries import ENTRIES, require_coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verdict", action="store_true", help="also use the optional BendTT kernel")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2, help="bounded checker processes (default: 2)")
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
    def check_entry(entry):
        unchanged_tools()
        return subprocess.run(["python3", str(project / "scripts/check.py"),
                               str(project / entry), flag], check=False,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    failed = False
    for entry, result in zip(ENTRIES, bounded_map(check_entry, ENTRIES, args.jobs)):
        print(f"Checking {entry}", flush=True)
        print(result.stdout, end="", flush=True)
        failed |= result.returncode != 0
    if source_files(project, {}) != files:
        raise RuntimeError("Bend source files changed during the proof checks.")
    unchanged_tools()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
