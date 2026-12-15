"""Item 4: board-set literals. Writes set_<kind>_<N>_<mode>.bend.

kind: fold (list literal folded into a trie by the checker), trie (trie
literal), bst (balanced search-tree literal), bs (Tetris/BoardSet.bend).
mode: build (size law only) or query (size law plus R rounds of Q queries).
Boards are a seeded random sample of the family file; half the queries are
members, half are other family boards outside the sample.
Usage: python3 -I gen4.py KIND N [ROUNDS]
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FAM = os.environ["FAMILY"]  # the witness family file; run.sh sets it
FAM_N = 4628646
Q = 1000


def word_h(w):
    w = int(w)
    h = w.bit_length()
    assert w == (1 << h) - 1
    return h


def sample_all(seed=7):
    """Every family board; non-member queries are random height<=6 boards outside it."""
    rnd = random.Random(seed)
    with open(FAM) as f:
        members = [tuple(word_h(w) for w in line.split()) for line in f]
    mset = set(members)
    outside = []
    while len(outside) < Q // 2:
        b = tuple(rnd.randint(0, 6) for _ in range(10))
        if b not in mset:
            outside.append(b)
    queries = []
    for k in range(Q // 2):
        queries.append(members[rnd.randrange(len(members))])
        queries.append(outside[k])
    return members, queries


def sample(n, seed=7):
    if n >= FAM_N:
        return sample_all(seed)
    rnd = random.Random(seed)
    idx = rnd.sample(range(FAM_N), n + Q // 2)
    want = {i: k for k, i in enumerate(idx)}
    rows = [None] * len(idx)
    with open(FAM) as f:
        for i, line in enumerate(f):
            k = want.get(i)
            if k is not None:
                rows[k] = tuple(word_h(w) for w in line.split())
    members, outside = rows[:n], rows[n:]
    queries = []
    for k in range(Q // 2):
        queries.append(members[(k * 7919) % n])
        queries.append(outside[k])
    return members, queries


def nat_expr(n):
    if n <= 256:
        return f"{n}n"
    q, r = divmod(n, 100)
    base = f"Nat.mul({nat_expr(q)}, 100n)"
    return base if r == 0 else f"Nat.add({base}, {r}n)"


def lst(h):
    return "[" + ",".join(f"{v}n" for v in h) + "]"


def hrec(h):
    return "H{" + ",".join(f"{v}n" for v in h) + "}"


TRIE_TYPE = """# A height trie: ten levels, one child per height 0..6.
type T is Data:
  X{}
  Y{}
  N{c0: T, c1: T, c2: T, c3: T, c4: T, c5: T, c6: T}
"""


def trie_code():
    out = [TRIE_TYPE, "\ndef mem(hs: +List<Nat>, t: T) -> Bool:\n  match hs t:\n"]
    out.append("    case Nil{} Y{}: True{}\n")
    for h in range(7):
        kids = ", ".join(f"c{c}" for c in range(7))
        out.append(f"    case Con{{{h}n, rest}} N{{{kids}}}: mem(rest, c{h})\n")
    out.append("    case _ _: False{}\n\n")
    out.append("def ins(hs: List<Nat>, t: T) -> T:\n  match hs t:\n    case Nil{} _: Y{}\n")
    for h in range(7):
        kids = [f"ins(rest, X{{}})" if c == h else "X{}" for c in range(7)]
        out.append(f"    case Con{{{h}n, rest}} X{{}}: N{{{', '.join(kids)}}}\n")
        kids = [f"ins(rest, c{c})" if c == h else f"c{c}" for c in range(7)]
        out.append(f"    case Con{{{h}n, rest}} N{{{', '.join(f'c{c}' for c in range(7))}}}: N{{{', '.join(kids)}}}\n")
    out.append("    case _ t: t\n\n")
    out.append("""def size(t: T) -> Nat:
  match t:
    case X{}: 0n
    case Y{}: 1n
    case N{c0, c1, c2, c3, c4, c5, c6}:
      Nat.add(size(c0), Nat.add(size(c1), Nat.add(size(c2), Nat.add(size(c3), Nat.add(size(c4), Nat.add(size(c5), size(c6)))))))

def fill(bs: List<List<Nat>>, t: T) -> T:
  match bs:
    case Nil{}: t
    case Con{b, rest}: fill(rest, ins(b, t))

def hit(b: Bool) -> Nat:
  match b:
    case True{}: 1n
    case False{}: 0n

# Matching on acc forces each answer, so no query is retained.
# Each query unfolds set() afresh, so the strings a query expands are
# garbage afterwards instead of staying attached to one shared copy.
def probe(qs: +List<+List<Nat>>, +t: T, acc: Nat) -> Nat:
  match qs acc:
    case Nil{} _: acc
    case Con{q, rest} 0n: probe(rest, t, Nat.add(hit(mem(q, set())), 0n))
    case Con{q, rest} 1n+a: probe(rest, t, Nat.add(hit(mem(q, set())), 1n+a))

def rounds(k: Nat, +qs: +List<+List<Nat>>, +t: T, acc: Nat) -> Nat:
  match k:
    case 0n: acc
    case 1n+p: rounds(p, qs, t, probe(qs, t, acc))
""")
    return "".join(out)


def trie_literal(boards):
    root = {}
    for b in boards:
        node = root
        for v in b:
            node = node.setdefault(v, {})

    def emit(node, depth):
        if depth == 10:
            return "Y{}"
        return "N{" + ",".join(emit(node[h], depth + 1) if h in node else "X{}" for h in range(7)) + "}"
    return emit(root, 0)


BST_CODE = """type H is Data:
  H{a: Nat, b: Nat, c: Nat, d: Nat, e: Nat, f: Nat, g: Nat, h: Nat, i: Nat, j: Nat}

type T is Data:
  L{}
  B{key: H, lo: T, hi: T}

def then(c: Cmp, d: Cmp) -> Cmp:
  match c:
    case EQ{}: d
    case LT{}: LT{}
    case GT{}: GT{}

def cmp(x: H, y: H) -> Cmp:
  match x y:
    case H{a, b, c, d, e, f, g, h, i, j} H{p, q, r, s, t, u, v, w, k, l}:
      then(Nat.cmp(a, p), then(Nat.cmp(b, q), then(Nat.cmp(c, r), then(Nat.cmp(d, s), then(Nat.cmp(e, t),
      then(Nat.cmp(f, u), then(Nat.cmp(g, v), then(Nat.cmp(h, w), then(Nat.cmp(i, k), Nat.cmp(j, l))))))))))

def root_cmp(q: H, t: T) -> Cmp:
  match t:
    case L{}: EQ{}
    case B{k, lo, hi}: cmp(q, k)

# c is the comparison of q with the root of t.
def find(t: T, +q: H, c: Cmp) -> Bool:
  match t c:
    case L{} _: False{}
    case B{k, lo, hi} EQ{}: True{}
    case B{k, +lo, hi} LT{}: find(lo, q, root_cmp(q, lo))
    case B{k, lo, +hi} GT{}: find(hi, q, root_cmp(q, hi))

def mem(+q: H, +t: T) -> Bool:
  find(t, q, root_cmp(q, t))

def size(t: T) -> Nat:
  match t:
    case L{}: 0n
    case B{k, lo, hi}: 1n+Nat.add(size(lo), size(hi))

def hit(b: Bool) -> Nat:
  match b:
    case True{}: 1n
    case False{}: 0n

def probe(qs: +List<H>, +t: T, acc: Nat) -> Nat:
  match qs acc:
    case Nil{} _: acc
    case Con{q, rest} 0n: probe(rest, t, Nat.add(hit(mem(q, t)), 0n))
    case Con{q, rest} 1n+a: probe(rest, t, Nat.add(hit(mem(q, t)), 1n+a))

def rounds(k: Nat, +qs: +List<H>, +t: T, acc: Nat) -> Nat:
  match k:
    case 0n: acc
    case 1n+p: rounds(p, qs, t, probe(qs, t, acc))
"""


def bst_literal(boards):
    s = sorted(set(boards))

    def emit(lo, hi):
        if lo >= hi:
            return "L{}"
        mid = (lo + hi) // 2
        return f"B{{{hrec(s[mid])},{emit(lo, mid)},{emit(mid + 1, hi)}}}"
    return emit(0, len(s))


BS_CODE = """import ../../../proofs-bend/Tetris/Game.bend as G
import ../../../proofs-bend/Tetris/BoardSet.bend as S

def col(h: Nat) -> U32:
  match h:
    case 0n: 0
    case 1n: 1
    case 2n: 3
    case 3n: 7
    case 4n: 15
    case 5n: 31
    case 6n: 63
    case _: 127

def board(hs: +List<Nat>) -> G.Board:
  match hs:
    case Con{a, Con{b, Con{c, Con{d, Con{e, Con{f, Con{g, Con{h, Con{i, Con{j, Nil{}}}}}}}}}}}:
      G.Board{col(a), col(b), col(c), col(d), col(e), col(f), col(g), col(h), col(i), col(j)}
    case _: G.empty()

def fill(bs: List<+List<Nat>>, set: S.BoardSet) -> S.BoardSet:
  match bs:
    case Nil{}: set
    case Con{b, rest}: fill(rest, S.insert(set, board(b)))

def hit(b: Bool) -> Nat:
  match b:
    case True{}: 1n
    case False{}: 0n

def probe(qs: +List<+List<Nat>>, +t: S.BoardSet, acc: Nat) -> Nat:
  match qs acc:
    case Nil{} _: acc
    case Con{q, rest} 0n: probe(rest, t, Nat.add(hit(S.has(t, board(q))), 0n))
    case Con{q, rest} 1n+a: probe(rest, t, Nat.add(hit(S.has(t, board(q))), 1n+a))

def rounds(k: Nat, +qs: +List<+List<Nat>>, +t: S.BoardSet, acc: Nat) -> Nat:
  match k:
    case 0n: acc
    case 1n+p: rounds(p, qs, t, probe(qs, t, acc))
"""


ROPE_CODE = """
# A balanced binary rope of boards, so the literal nests only log2(N) deep.
type Rope is Data:
  RL{a: Nat, b: Nat, c: Nat, d: Nat, e: Nat, f: Nat, g: Nat, h: Nat, i: Nat, j: Nat}
  RC{l: Rope, r: Rope}

def fill_rope(rope: Rope, t: T) -> T:
  match rope:
    case RL{a, b, c, d, e, f, g, h, i, j}: ins([a, b, c, d, e, f, g, h, i, j], t)
    case RC{l, r}: fill_rope(r, fill_rope(l, t))
"""


def rope_literal(boards):
    def emit(lo, hi):
        if hi - lo == 1:
            return "RL{" + ",".join(f"{v}n" for v in boards[lo]) + "}"
        mid = (lo + hi) // 2
        return f"RC{{{emit(lo, mid)},{emit(mid, hi)}}}"
    return emit(0, len(boards))


# Heights 0..6 as the characters '0'..'6' (codes 48..54): the low three bits
# of the code are the height, read by matching the first three word bits.
STR_CODE = """
def digit(c: Char) -> Nat:
  match c:
    case Chr{U32{WCon{False{}, WCon{False{}, WCon{False{}, _}}}}}: 0n
    case Chr{U32{WCon{True{}, WCon{False{}, WCon{False{}, _}}}}}: 1n
    case Chr{U32{WCon{False{}, WCon{True{}, WCon{False{}, _}}}}}: 2n
    case Chr{U32{WCon{True{}, WCon{True{}, WCon{False{}, _}}}}}: 3n
    case Chr{U32{WCon{False{}, WCon{False{}, WCon{True{}, _}}}}}: 4n
    case Chr{U32{WCon{True{}, WCon{False{}, WCon{True{}, _}}}}}: 5n
    case Chr{U32{WCon{False{}, WCon{True{}, WCon{True{}, _}}}}}: 6n
    case _: 7n

# Ten characters per board.
def fill_str(s: String, t: T) -> T:
  match s:
    case SCon{a, SCon{b, SCon{c, SCon{d, SCon{e, SCon{f, SCon{g, SCon{h, SCon{i, SCon{j, rest}}}}}}}}}}:
      fill_str(rest, ins([digit(a), digit(b), digit(c), digit(d), digit(e), digit(f), digit(g), digit(h), digit(i), digit(j)], t))
    case _: t
"""


# Bucket: a trie literal on the first P columns whose leaves are strings
# holding the remaining 10-P heights of each board in that bucket.
P = int(os.environ.get("BUCKET_P", "5"))
BUCKET_CODE = """
type T is Data:
  X{}
  S{rest: String}
  N{c0: T, c1: T, c2: T, c3: T, c4: T, c5: T, c6: T}

def digit(c: Char) -> Nat:
  match c:
    case Chr{U32{WCon{False{}, WCon{False{}, WCon{False{}, _}}}}}: 0n
    case Chr{U32{WCon{True{}, WCon{False{}, WCon{False{}, _}}}}}: 1n
    case Chr{U32{WCon{False{}, WCon{True{}, WCon{False{}, _}}}}}: 2n
    case Chr{U32{WCon{True{}, WCon{True{}, WCon{False{}, _}}}}}: 3n
    case Chr{U32{WCon{False{}, WCon{False{}, WCon{True{}, _}}}}}: 4n
    case Chr{U32{WCon{True{}, WCon{False{}, WCon{True{}, _}}}}}: 5n
    case Chr{U32{WCon{False{}, WCon{True{}, WCon{True{}, _}}}}}: 6n
    case _: 7n

def same(c: Char, h: Nat) -> Bool:
  Nat.is_eq(digit(c), h)

# The query's last five heights against each five-character entry; Bool.and
# and Bool.or stop early, so a scan reads until the first match.
def scan(s: String, +q: +List<Nat>) -> Bool:
  match s:
    case SCon{a, SCon{b, SCon{c, SCon{d, SCon{e, rest}}}}}:
      Bool.or(entry(a, b, c, d, e, q), scan(rest, q))
    case _: False{}
"""

BUCKET_TAIL = """
def size_s(s: String) -> Nat:
  match s:
    case SCon{a, SCon{b, SCon{c, SCon{d, SCon{e, rest}}}}}: 1n+size_s(rest)
    case _: 0n

def mem(hs: +List<Nat>, t: T) -> Bool:
  match hs t:
"""


def suffix_pattern(k, last):
    names = "abcdefghij"[:k]
    pat = last
    for c in reversed(names):
        pat = f"SCon{{{c}, {pat}}}"
    return pat, names


def entry_code():
    k = 10 - P
    names = "abcdefghij"[:k]
    qn = ["p%d" % i for i in range(k)]
    qpat = "Nil{}"
    for v in reversed(qn):
        qpat = f"Con{{{v}, {qpat}}}"
    cond = f"same({names[-1]}, {qn[-1]})"
    for c, v in reversed(list(zip(names[:-1], qn[:-1]))):
        cond = f"Bool.and(same({c}, {v}), {cond})"
    args = ", ".join(f"{c}: Char" for c in names)
    return (f"def entry({args}, q: +List<Nat>) -> Bool:\n  match q:\n    case {qpat}:\n      {cond}\n"
            "    case _: False{}\n")


def bucket_code():
    k = 10 - P
    pat, names = suffix_pattern(k, "rest")
    code = BUCKET_CODE.replace("SCon{a, SCon{b, SCon{c, SCon{d, SCon{e, rest}}}}}", pat)
    code = code.replace("entry(a, b, c, d, e, q)", "entry(" + ", ".join(names) + ", q)")
    out = [code.replace("def scan(", entry_code() + "\ndef scan(")]
    out.append(BUCKET_TAIL.replace("SCon{a, SCon{b, SCon{c, SCon{d, SCon{e, rest}}}}}", pat))
    for h in range(7):
        kids = ", ".join(f"c{c}" for c in range(7))
        out.append(f"    case Con{{{h}n, rest}} N{{{kids}}}: mem(rest, c{h})\n")
    out.append("    case q S{s}: scan(s, q)\n    case _ _: False{}\n\n")
    out.append("""def size(t: T) -> Nat:
  match t:
    case X{}: 0n
    case S{s}: size_s(s)
    case N{c0, c1, c2, c3, c4, c5, c6}:
      Nat.add(size(c0), Nat.add(size(c1), Nat.add(size(c2), Nat.add(size(c3), Nat.add(size(c4), Nat.add(size(c5), size(c6)))))))

def hit(b: Bool) -> Nat:
  match b:
    case True{}: 1n
    case False{}: 0n

# Each query unfolds set() afresh, so the strings a query expands are
# garbage afterwards instead of staying attached to one shared copy.
def probe(qs: +List<+List<Nat>>, +t: T, acc: Nat) -> Nat:
  match qs acc:
    case Nil{} _: acc
    case Con{q, rest} 0n: probe(rest, t, Nat.add(hit(mem(q, set())), 0n))
    case Con{q, rest} 1n+a: probe(rest, t, Nat.add(hit(mem(q, set())), 1n+a))

def rounds(k: Nat, +qs: +List<+List<Nat>>, +t: T, acc: Nat) -> Nat:
  match k:
    case 0n: acc
    case 1n+p: rounds(p, qs, t, probe(qs, t, acc))
""")
    return "".join(out)


ENTRY = """def entry(a: Char, b: Char, c: Char, d: Char, e: Char, q: +List<Nat>) -> Bool:
  match q:
    case Con{p, Con{r, Con{s, Con{t, Con{u, Nil{}}}}}}:
      Bool.and(same(a, p), Bool.and(same(b, r), Bool.and(same(c, s), Bool.and(same(d, t), same(e, u)))))
    case _: False{}
"""


def bucket_literal(boards):
    root = {}
    for b in sorted(set(boards)):
        node = root
        for v in b[:P]:
            node = node.setdefault(v, {})
        node.setdefault("s", []).append("".join(str(v) for v in b[P:]))

    def emit(node, depth):
        if depth == P:
            return 'S{"' + "".join(node["s"]) + '"}'
        return "N{" + ",".join(emit(node[h], depth + 1) if h in node else "X{}" for h in range(7)) + "}"
    return emit(root, 0)


def main():
    kind, n = sys.argv[1], int(float(sys.argv[2]))
    r = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    members, queries = sample(n)
    mset = set(members)
    hits = sum(1 for q in queries if q in mset) * r
    tag = f"{kind}{P if kind == 'bucket' else ''}_{sys.argv[2]}_{'build' if r == 0 else 'q' + str(r)}{'_nosize' if os.environ.get('NOSIZE') else ''}"
    out = ["import Base\n\n"]
    if kind == "fold":
        out.append(trie_code())
        out.append("\ndef boards() -> List<List<Nat>>:\n  [" + ",\n   ".join(lst(b) for b in members) + "]\n\n")
        setexpr = "fill(boards(), X{})"
        qtype = "List<+List<Nat>>"
        qlit = "[" + ",\n   ".join(lst(q) for q in queries) + "]"
        sizeexpr = "size(t)"
    elif kind == "rope":
        out.append(trie_code())
        out.append(ROPE_CODE)
        out.append("\ndef boards() -> Rope:\n  " + rope_literal(members) + "\n\n")
        setexpr = "fill_rope(boards(), X{})"
        qtype = "List<+List<Nat>>"
        qlit = "[" + ",\n   ".join(lst(q) for q in queries) + "]"
        sizeexpr = "size(t)"
    elif kind == "str":
        out.append(trie_code())
        out.append(STR_CODE)
        out.append('\ndef boards() -> String:\n  "' + "".join("".join(str(v) for v in b) for b in members) + '"\n\n')
        setexpr = "fill_str(boards(), X{})"
        qtype = "List<+List<Nat>>"
        qlit = "[" + ",\n   ".join(lst(q) for q in queries) + "]"
        sizeexpr = "size(t)"
    elif kind == "bucket":
        code = bucket_code()
        cut = code.index("def mem(")
        out.append(code[:cut] + "def set() -> T:\n  " + bucket_literal(members) + "\n\n" + code[cut:])
        setexpr = "set()"
        qtype = "List<+List<Nat>>"
        qlit = "[" + ",\n   ".join(lst(q) for q in queries) + "]"
        sizeexpr = "size(t)"
    elif kind == "trie":
        out.append(trie_code())
        out.append("\ndef set() -> T:\n  " + trie_literal(members) + "\n\n")
        setexpr = "set()"
        qtype = "List<+List<Nat>>"
        qlit = "[" + ",\n   ".join(lst(q) for q in queries) + "]"
        sizeexpr = "size(t)"
    elif kind == "bst":
        out.append(BST_CODE)
        out.append("\ndef set() -> T:\n  " + bst_literal(members) + "\n\n")
        setexpr = "set()"
        qtype = "List<H>"
        qlit = "[" + ",\n   ".join(hrec(q) for q in queries) + "]"
        sizeexpr = "size(t)"
    elif kind == "bs":
        out.append(BS_CODE)
        out.append("\ndef boards() -> List<+List<Nat>>:\n  [" + ",\n   ".join(lst(b) for b in members) + "]\n\n")
        setexpr = "fill(boards(), S.empty())"
        qtype = "List<+List<Nat>>"
        qlit = "[" + ",\n   ".join(lst(q) for q in queries) + "]"
        sizeexpr = "S.size(t)"
    nuniq = len(set(members))
    setlit = {"fold": lambda: "[" + ",\n   ".join(lst(b) for b in members) + "]",
              "trie": lambda: trie_literal(members), "bst": lambda: bst_literal(members),
              "rope": lambda: rope_literal(members),
              "str": lambda: "".join("".join(str(v) for v in b) for b in members),
              "bucket": lambda: bucket_literal(members),
              "bs": lambda: "[" + ",\n   ".join(lst(b) for b in members) + "]"}[kind]()
    print("set literal bytes", len(setlit), "per board %.1f" % (len(setlit) / n))
    out.append(f"def queries() -> +{qtype}:\n  {qlit}\n\n")
    out.append(f"""def both(+t: {'S.BoardSet' if kind == 'bs' else 'T'}) -> Bool:
  Bool.and({"True{}" if os.environ.get("NOSIZE") else f"Nat.is_eq({sizeexpr}, {nat_expr(nuniq)})"}, Nat.is_eq(rounds({r}n, queries(), t, 0n), {nat_expr(hits)}))

# N = {n} sampled family boards ({nuniq} distinct), {Q} queries x {r} rounds, {hits} hits.
law set_check:
  {{both({setexpr}) == True{{}} : Bool}}
def set_check():
  {{==}}
""")
    name = f"set_{tag}.bend"
    with open(os.path.join(HERE, name), "w") as f:
        f.write("".join(out))
    print(name, os.path.getsize(os.path.join(HERE, name)), "bytes", nuniq, "distinct", hits, "hits")


if __name__ == "__main__":
    main()
