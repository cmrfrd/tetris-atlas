# size of the minimal left-to-right decision diagram of a hole-free board list (ten heights per board)
import sys, random
src = sys.argv[1]
order = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(10))
shuffle = len(sys.argv) > 3  # control: same count, random boards of the same universe (even, some empty column, <= B)
H = {(1 << h) - 1: h for h in range(0, 21)}
rows = []
for line in open(src):
    hs = [H[int(x)] for x in line.split()]
    rows.append(bytes(hs[i] for i in order))
n = len(rows); B = max(max(r) for r in rows)
if shuffle:
    random.seed(1); seen = set()
    while len(seen) < n:
        r = bytes(random.randint(0, B) for _ in range(10))
        if sum(r) % 2 == 0 and min(r) == 0: seen.add(r)
    rows = list(seen)
rows.sort()
# cur: list of (prefix, node id); start with full boards, node id 1 (accept)
cur = [(r, 1) for r in rows]
total = 0; sizes = []
for depth in range(9, -1, -1):
    table = {}; nxt = []; i = 0; m = len(cur)
    while i < m:
        p = cur[i][0][:depth]; kids = []
        while i < m and cur[i][0][:depth] == p:
            kids.append((cur[i][0][depth], cur[i][1])); i += 1
        key = tuple(kids)
        nid = table.get(key)
        if nid is None: nid = table[key] = (depth, len(table))
        nxt.append((p, nid))
    sizes.append(len(table)); total += len(table); cur = nxt
print("boards", n, "B", B, "order", order, "random" if shuffle else "list")
print("nodes per level (column 9 .. 0):", sizes, "total", total)
