import os
import sys, time, itertools
sys.path.insert(0, '.')
import flush
FAM = os.environ["FAMILY"]  # the witness family file; run.sh sets it
def word_h(w):
    w = int(w); h = w.bit_length(); assert w == (1 << h) - 1; return h
def family_rows(indices):
    want = set(indices); out = {}
    with open(FAM) as f:
        for i, line in enumerate(f):
            if i in want:
                out[i] = tuple(word_h(w) for w in line.split())
            if i > max(want): break
    return [out[i] for i in indices]
if __name__ == "__main__":
    N = 4628646
    idx = [0] + [N * k // 21 + 7 for k in range(1, 21)]
    rows = family_rows(idx)
    tot = 0
    for i, h in zip(idx, rows):
        st = [0, 0]; t = time.time()
        r = flush.search(flush.inv6, h, 127, st)
        tot += st[0]
        print(i, h, r, st, "%.2fs" % (time.time() - t))
    print("total nodes", tot)
