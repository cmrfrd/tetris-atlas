#!/usr/bin/env python3
"""Bound proof checks to 10 CPU seconds / 60 wall seconds and require a verdict."""
import os
import resource
import signal
import subprocess
import sys
from pathlib import Path

project = Path(__file__).resolve().parents[1]


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))


command = [str(project / "scripts" / "bend"), *sys.argv[1:]]
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, start_new_session=True, preexec_fn=limits)
try:
    text, _ = process.communicate(timeout=60)
except subprocess.TimeoutExpired:
    os.killpg(process.pid, signal.SIGKILL)
    text, _ = process.communicate()
    print(text, end="")
    sys.exit("Bend proof check exceeded 60 wall seconds; obligation remains unresolved.")
print(text, end="")
if process.returncode or "ALL PROOFS CHECK" not in text.splitlines():
    sys.exit(1)
