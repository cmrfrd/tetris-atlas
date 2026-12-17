"""Merge bend-cache trace files written by separate (parallel) runs.

Usage: python3 -I merge.py OUT.json IN.json [IN.json ...]

Every input must carry the same "ver" (the same bend2, Base and bend-cache
sources). Traces are keyed by "<ns>:<name>#<event>[f]"; a trace is the
hashes of everything a passing check read, and the cache re-hashes them at
use, so any passing run's trace for a key is as good as another's. When two
inputs differ on a key the later input wins, the same rule the tool's own
write_store applies. Prints keys per input, conflicts and the total.
"""
import json
import os
import sys


def main():
    out, ins = sys.argv[1], sys.argv[2:]
    ver, traces, conflicts = None, {}, 0
    for p in ins:
        s = json.load(open(p))
        if ver is None:
            ver = s["ver"]
        elif s["ver"] != ver:
            sys.exit(f"{p}: ver {s['ver']} differs from {ver}")
        for k, tr in s["traces"].items():
            if k in traces and traces[k] != tr:
                conflicts += 1
            traces[k] = tr
        print(p, len(s["traces"]), "traces")
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"ver": ver, "traces": traces}, fh)
    os.replace(tmp, out)
    print(out, len(traces), "traces,", conflicts, "conflicting keys (later input kept)")


if __name__ == "__main__":
    main()
