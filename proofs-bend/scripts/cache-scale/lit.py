"""A large board-set literal for Shared.bend, built with eval-bench/gen4.py.

Usage: FAMILY=FILE python3 -I lit.py N OUT.bend QUERIES.txt

Writes the prefix-trie-with-string-leaves literal (BUCKET_P = 7) of N family
boards (all 4,628,646 when N is that or more; otherwise a seeded sample) as
`def set() -> T` with its type and `mem`, and writes member boards, one a
line as ten heights, to QUERIES.txt for the parts' membership queries.
"""
import os
import sys

os.environ.setdefault("BUCKET_P", "7")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval-bench"))
import gen4  # noqa: E402


def main():
    n, out, qfile = int(float(sys.argv[1])), sys.argv[2], sys.argv[3]
    members, _ = gen4.sample(n)
    code = gen4.bucket_code()
    cut = code.index("def mem(")
    lit = gen4.bucket_literal(members)
    with open(out, "w") as fh:
        fh.write(code[:cut] + "def set() -> T:\n  " + lit + "\n\n" + code[cut:])
    with open(qfile, "w") as fh:
        for k in range(5000):
            fh.write(" ".join(map(str, members[(k * 7919) % len(members)])) + "\n")
    print(out, len(members), "boards", len(lit), "literal bytes", os.path.getsize(out), "file bytes")


if __name__ == "__main__":
    main()
