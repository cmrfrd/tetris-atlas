import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ../Tetris/FastPlay.bend as Fast
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC

# Placed column words for the model bridge (Proofs/Model.bend, fact 5).
#
# `M.put` lays a piece column of m cells with its lowest cell at row low
# on a column of height h <= low; the rows h .. low-1 become holes:
#
#   row   0 .. h-1      h .. low-1   low .. low+m-1   above
#   old   column bits   empty        empty            empty
#   cells               empty        piece            empty
#   put   column bits   holes        piece            empty
#
# so the placed word is the old word or the piece cells (`or_put`). The
# shift tables of `Fast.put` give exactly those cells (`tab_*`), and
# `model_put_same` joins them for every non-blank shape column.

# Bits of the rows low .. low+m-1, from row r up.
def rw(n: Nat, +r: Nat, +lo: Nat, +m: Nat) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p: WCon{Bool.and(Nat.is_le(lo, r), Nat.is_lt(r, Nat.add(lo, m))), rw(p, 1n+r, lo, m)}

def cons2(-n: Nat, -b1: Bool, -b2: Bool, -x: Word(n), -y: Word(n), eb: {b1 == b2 : Bool}, ex: {x == y : Word(n)}) ->
  {WCon{b1, x} == WCon{b2, y} : Word(1n+n)}:
  %eb : {WCon{b1, x} == WCon{_, y} : Word(1n+n)}
  %ex : {WCon{b1, x} == WCon{b1, _} : Word(1n+n)}
  {==}

def and_true(b: Bool) -> {Bool.and(b, True{}) == b : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def or_false(b: Bool) -> {Bool.or(b, False{}) == b : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

# One row of a placed column, with the hole bit M of the old column as a variable.
def q_bit(+r: Nat, +h: Nat, +low: Nat, +m: Nat, +hole: Bool, hl: {Nat.is_le(h, low) == True{} : Bool},
  hm: {Nat.is_le(h, r) == True{} : Bool} -> {hole == False{} : Bool}) ->
  {Bool.or(Bool.and(Nat.is_lt(r, h), Bool.not(hole)), Bool.and(Nat.is_le(low, r), Nat.is_lt(r, Nat.add(low, m))))
    == Bool.and(Nat.is_lt(r, Nat.add(low, m)), Bool.not(Bool.or(Bool.and(Nat.is_le(h, r), Nat.is_lt(r, low)), hole))) : Bool}:
  match r h low:
    case 0n 0n 0n:
      %Equal.sym(Bool, hole, False{}, hm({==})) :
        {Bool.or(Bool.and(False{}, Bool.not(_)), Bool.and(True{}, Nat.is_lt(0n, m))) == Bool.and(Nat.is_lt(0n, m), Bool.not(Bool.or(Bool.and(True{}, False{}), _))) : Bool}
      Equal.sym(Bool, Bool.and(Nat.is_lt(0n, m), True{}), Nat.is_lt(0n, m), and_true(Nat.is_lt(0n, m)))
    case 0n 0n 1n+l:
      %Equal.sym(Bool, hole, False{}, hm({==})) :
        {Bool.or(Bool.and(False{}, Bool.not(_)), False{}) == Bool.and(True{}, Bool.not(Bool.or(True{}, _))) : Bool}
      {==}
    case 0n 1n+g 0n: Empty.absurd({Bool.or(Bool.and(True{}, Bool.not(hole)), Bool.and(True{}, Nat.is_lt(0n, m))) == Bool.and(Nat.is_lt(0n, m), Bool.not(Bool.or(False{}, hole))) : Bool}, A.false_true(hl))
    case 0n 1n+g 1n+l: or_false(Bool.not(hole))
    case 1n+ +k 0n 0n:
      %Equal.sym(Bool, hole, False{}, hm({==})) :
        {Bool.or(False{}, Bool.and(True{}, Nat.is_lt(1n+k, m))) == Bool.and(Nat.is_lt(1n+k, m), Bool.not(Bool.or(False{}, _))) : Bool}
      Equal.sym(Bool, Bool.and(Nat.is_lt(1n+k, m), True{}), Nat.is_lt(1n+k, m), and_true(Nat.is_lt(1n+k, m)))
    case 1n+ +k 0n 1n+ +l:
      %Equal.sym(Bool, hole, False{}, hm({==})) :
        {Bool.or(False{}, Bool.and(Nat.is_le(l, k), Nat.is_lt(k, Nat.add(l, m)))) == Bool.and(Nat.is_lt(k, Nat.add(l, m)), Bool.not(Bool.or(Nat.is_lt(k, l), _))) : Bool}
      %MC.lt_zero(k) : {Bool.or(Bool.and(_, True{}), Bool.and(Nat.is_le(l, k), Nat.is_lt(k, Nat.add(l, m)))) == Bool.and(Nat.is_lt(k, Nat.add(l, m)), Bool.not(Bool.or(Nat.is_lt(k, l), False{}))) : Bool}
      %A.zero_le(k) : {Bool.or(Bool.and(Nat.is_lt(k, 0n), True{}), Bool.and(Nat.is_le(l, k), Nat.is_lt(k, Nat.add(l, m)))) == Bool.and(Nat.is_lt(k, Nat.add(l, m)), Bool.not(Bool.or(Bool.and(_, Nat.is_lt(k, l)), False{}))) : Bool}
      q_bit(k, 0n, l, m, False{}, A.zero_le(l), e => {==})
    case 1n+k 1n+g 0n: Empty.absurd({Bool.or(Bool.and(Nat.is_lt(1n+k, 1n+g), Bool.not(hole)), Bool.and(True{}, Nat.is_lt(1n+k, m))) == Bool.and(Nat.is_lt(1n+k, m), Bool.not(Bool.or(Bool.and(Nat.is_le(1n+g, 1n+k), False{}), hole))) : Bool}, A.false_true(hl))
    case 1n+k 1n+g 1n+l: q_bit(k, g, l, m, hole, hl, hm)

# Membership in the hole rows that a placement pushes.
def g_bit(+r: Nat, +h: Nat, +x: Nat, +hole: Bool, hx: {Nat.is_le(h, x) == True{} : Bool}) ->
  {Bool.or(Bool.and(Nat.is_le(1n+h, r), Nat.is_lt(r, 1n+x)), Bool.or(Nat.is_eq(r, h), hole))
    == Bool.or(Bool.and(Nat.is_le(h, r), Nat.is_lt(r, 1n+x)), hole) : Bool}:
  match r h x:
    case 0n 0n _: {==}
    case 0n 1n+g _: {==}
    case 1n+ +k 0n _:
      %Equal.sym(Bool, Nat.is_le(0n, k), True{}, A.zero_le(k)) : {Bool.or(Bool.and(_, Nat.is_lt(k, x)), hole) == Bool.or(Nat.is_lt(k, x), hole) : Bool}
      {==}
    case 1n+k 1n+g 0n: Empty.absurd({Bool.or(Bool.and(Nat.is_le(2n+g, 1n+k), Nat.is_lt(1n+k, 1n)), Bool.or(Nat.is_eq(1n+k, 1n+g), hole)) == Bool.or(Bool.and(Nat.is_le(1n+g, 1n+k), Nat.is_lt(1n+k, 1n)), hole) : Bool}, A.false_true(hx))
    case 1n+k 1n+g 1n+y: g_bit(k, g, y, hole, hx)

def le_lt_false(+h: Nat, +r: Nat) -> {Bool.and(Nat.is_le(h, r), Nat.is_lt(r, h)) == False{} : Bool}:
  match h r:
    case 0n 0n: {==}
    case 0n 1n+k: {==}
    case 1n+g 0n: {==}
    case 1n+g 1n+k: le_lt_false(g, k)

def le_add(p: Nat, +h: Nat) -> {Nat.is_le(h, Nat.add(p, h)) == True{} : Bool}:
  match p:
    case 0n: A.le_refl(h)
    case 1n+ +q: A.le_step(h, Nat.add(q, h), le_add(q, h))

def gap_mem(k: Nat, +h: Nat, +holes: +List<Nat>, +r: Nat) ->
  {M.member(r, M.gap(k, h, holes)) == Bool.or(Bool.and(Nat.is_le(h, r), Nat.is_lt(r, Nat.add(k, h))), M.member(r, holes)) : Bool}:
  match k:
    case 0n:
      %Equal.sym(Bool, Bool.and(Nat.is_le(h, r), Nat.is_lt(r, h)), False{}, le_lt_false(h, r)) :
        {M.member(r, holes) == Bool.or(_, M.member(r, holes)) : Bool}
      {==}
    case 1n+ +p:
      %Equal.sym(Bool, M.member(r, M.gap(p, 1n+h, Con{h, holes})), Bool.or(Bool.and(Nat.is_le(1n+h, r), Nat.is_lt(r, Nat.add(p, 1n+h))), M.member(r, Con{h, holes})), gap_mem(p, 1n+h, Con{h, holes}, r)) :
        {_ == Bool.or(Bool.and(Nat.is_le(h, r), Nat.is_lt(r, 1n+Nat.add(p, h))), M.member(r, holes)) : Bool}
      %Equal.sym(Nat, Nat.add(p, 1n+h), 1n+Nat.add(p, h), A.add_succ(p, h)) :
        {Bool.or(Bool.and(Nat.is_le(1n+h, r), Nat.is_lt(r, _)), M.member(r, Con{h, holes})) == Bool.or(Bool.and(Nat.is_le(h, r), Nat.is_lt(r, 1n+Nat.add(p, h))), M.member(r, holes)) : Bool}
      g_bit(r, h, Nat.add(p, h), M.member(r, holes), le_add(p, h))

def low_sum(+low: Nat, +h: Nat, hl: {Nat.is_le(h, low) == True{} : Bool}) -> {Nat.add(Nat.sub(low, h), h) == low : Nat}:
  %A.add_comm(h, Nat.sub(low, h)) : {_ == low : Nat}
  A.sub_partition(low, h, hl)

def le_pred(+h: Nat, +r: Nat, e: {Nat.is_le(h, r) == True{} : Bool}) -> {Nat.is_le(Nat.sub(h, 1n), r) == True{} : Bool}:
  A.le_trans(Nat.sub(h, 1n), h, r, A.sub_le(h, 1n), e)

# One row of `M.put`: the placed column's bit is the old bit or the piece cell.
def put_bit(+r: Nat, +h: Nat, +holes: +List<Nat>, +low: Nat, +m: Nat, +hl: {Nat.is_le(h, low) == True{} : Bool},
  +ok: {M.holes_ok(holes, Nat.sub(h, 1n)) == True{} : Bool}) ->
  {Bool.or(M.filled(r, M.Col{h, holes}), Bool.and(Nat.is_le(low, r), Nat.is_lt(r, Nat.add(low, m))))
    == M.filled(r, M.Col{Nat.add(m, low), M.gap(Nat.sub(low, h), h, holes)}) : Bool}:
  %A.add_comm(low, m) :
    {Bool.or(M.filled(r, M.Col{h, holes}), Bool.and(Nat.is_le(low, r), Nat.is_lt(r, Nat.add(low, m))))
      == Bool.and(Nat.is_lt(r, _), Bool.not(M.member(r, M.gap(Nat.sub(low, h), h, holes)))) : Bool}
  %Equal.sym(Bool, M.member(r, M.gap(Nat.sub(low, h), h, holes)), Bool.or(Bool.and(Nat.is_le(h, r), Nat.is_lt(r, Nat.add(Nat.sub(low, h), h))), M.member(r, holes)), gap_mem(Nat.sub(low, h), h, holes, r)) :
    {Bool.or(M.filled(r, M.Col{h, holes}), Bool.and(Nat.is_le(low, r), Nat.is_lt(r, Nat.add(low, m))))
      == Bool.and(Nat.is_lt(r, Nat.add(low, m)), Bool.not(_)) : Bool}
  %Equal.sym(Nat, Nat.add(Nat.sub(low, h), h), low, low_sum(low, h, hl)) :
    {Bool.or(M.filled(r, M.Col{h, holes}), Bool.and(Nat.is_le(low, r), Nat.is_lt(r, Nat.add(low, m))))
      == Bool.and(Nat.is_lt(r, Nat.add(low, m)), Bool.not(Bool.or(Bool.and(Nat.is_le(h, r), Nat.is_lt(r, _)), M.member(r, holes)))) : Bool}
  q_bit(r, h, low, m, M.member(r, holes), hl, e => MC.mem_above(holes, Nat.sub(h, 1n), r, ok, le_pred(h, r, e)))

def or_put(n: Nat, +r: Nat, +h: Nat, +holes: +List<Nat>, +low: Nat, +m: Nat, +hl: {Nat.is_le(h, low) == True{} : Bool},
  +ok: {M.holes_ok(holes, Nat.sub(h, 1n)) == True{} : Bool}) ->
  {Word.or(n, MC.cw(n, r, M.Col{h, holes}), rw(n, r, low, m)) == MC.cw(n, r, M.Col{Nat.add(m, low), M.gap(Nat.sub(low, h), h, holes)}) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      cons2(p, Bool.or(M.filled(r, M.Col{h, holes}), Bool.and(Nat.is_le(low, r), Nat.is_lt(r, Nat.add(low, m)))),
        M.filled(r, M.Col{Nat.add(m, low), M.gap(Nat.sub(low, h), h, holes)}),
        Word.or(p, MC.cw(p, 1n+r, M.Col{h, holes}), rw(p, 1n+r, low, m)),
        MC.cw(p, 1n+r, M.Col{Nat.add(m, low), M.gap(Nat.sub(low, h), h, holes)}),
        put_bit(r, h, holes, low, m, hl, ok), or_put(p, 1n+r, h, holes, low, m, hl, ok))

# ---------------------------------------------------------------------------
# Shift tables of `Fast.put`: the cells of a shape column dropped to row j.
# One case per row, written out by the ignored generator
# artifacts/w1/bridge/gen/gen_tab.py in the worker-1 worktree.

def tab_1000(j: Nat, le: {Nat.is_le(j, 31n) == True{} : Bool}) ->
  {Fast.p1000(Nat.sub(31n, j)) == U32{rw(32n, 0n, j, 1n)} : U32}:
  match j:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n: {==}
    case 31n: {==}
    case 32n+t: Empty.absurd({Fast.p1000(Nat.sub(31n, 32n+t)) == U32{rw(32n, 0n, 32n+t, 1n)} : U32}, A.false_true(le))

def tab_1100(j: Nat, le: {Nat.is_le(j, 30n) == True{} : Bool}) ->
  {Fast.p1100(Nat.sub(30n, j)) == U32{rw(32n, 0n, j, 2n)} : U32}:
  match j:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n: {==}
    case 31n+t: Empty.absurd({Fast.p1100(Nat.sub(30n, 31n+t)) == U32{rw(32n, 0n, 31n+t, 2n)} : U32}, A.false_true(le))

def tab_0100(j: Nat, le: {Nat.is_le(j, 30n) == True{} : Bool}) ->
  {Fast.p0100(Nat.sub(30n, j)) == U32{rw(32n, 0n, j, 1n)} : U32}:
  match j:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n: {==}
    case 31n+t: Empty.absurd({Fast.p0100(Nat.sub(30n, 31n+t)) == U32{rw(32n, 0n, 31n+t, 1n)} : U32}, A.false_true(le))

def tab_1111(j: Nat, le: {Nat.is_le(j, 28n) == True{} : Bool}) ->
  {Fast.p1111(Nat.sub(28n, j)) == U32{rw(32n, 0n, j, 4n)} : U32}:
  match j:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n+t: Empty.absurd({Fast.p1111(Nat.sub(28n, 29n+t)) == U32{rw(32n, 0n, 29n+t, 4n)} : U32}, A.false_true(le))

def tab_0110(j: Nat, le: {Nat.is_le(j, 29n) == True{} : Bool}) ->
  {Fast.p0110(Nat.sub(29n, j)) == U32{rw(32n, 0n, j, 2n)} : U32}:
  match j:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n+t: Empty.absurd({Fast.p0110(Nat.sub(29n, 30n+t)) == U32{rw(32n, 0n, 30n+t, 2n)} : U32}, A.false_true(le))

def tab_1110(j: Nat, le: {Nat.is_le(j, 29n) == True{} : Bool}) ->
  {Fast.p1110(Nat.sub(29n, j)) == U32{rw(32n, 0n, j, 3n)} : U32}:
  match j:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n+t: Empty.absurd({Fast.p1110(Nat.sub(29n, 30n+t)) == U32{rw(32n, 0n, 30n+t, 3n)} : U32}, A.false_true(le))

def tab_0010(j: Nat, le: {Nat.is_le(j, 29n) == True{} : Bool}) ->
  {Fast.p0010(Nat.sub(29n, j)) == U32{rw(32n, 0n, j, 1n)} : U32}:
  match j:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n+t: Empty.absurd({Fast.p0010(Nat.sub(29n, 30n+t)) == U32{rw(32n, 0n, 30n+t, 1n)} : U32}, A.false_true(le))

# The row of a shape column's lowest cell when the shift is 0, and its cell count.
def kK(kind: Fast.Col) -> Nat:
  match kind:
    case Fast.Blank{}: 0n
    case Fast.C1000{}: 31n
    case Fast.C1100{}: 30n
    case Fast.C0100{}: 30n
    case Fast.C1111{}: 28n
    case Fast.C0110{}: 29n
    case Fast.C1110{}: 29n
    case Fast.C0010{}: 29n

def kn(kind: Fast.Col) -> Nat:
  match kind:
    case Fast.Blank{}: 0n
    case Fast.C1000{}: 1n
    case Fast.C1100{}: 2n
    case Fast.C0100{}: 1n
    case Fast.C1111{}: 4n
    case Fast.C0110{}: 2n
    case Fast.C1110{}: 3n
    case Fast.C0010{}: 1n

def solid(kind: Fast.Col) -> Bool:
  match kind:
    case Fast.Blank{}: False{}
    case _: True{}

def put_from_tab(+h: Nat, +holes: +List<Nat>, +j: Nat, +m: Nat, +hl: {Nat.is_le(h, j) == True{} : Bool},
  +ok: {M.holes_ok(holes, Nat.sub(h, 1n)) == True{} : Bool}, -t: U32, e: {t == U32{rw(32n, 0n, j, m)} : U32}) ->
  {U32.or(MC.cu(M.Col{h, holes}), t) == MC.cu(M.Col{Nat.add(m, j), M.gap(Nat.sub(j, h), h, holes)}) : U32}:
  %Equal.sym(U32, t, U32{rw(32n, 0n, j, m)}, e) : {U32.or(MC.cu(M.Col{h, holes}), _) == MC.cu(M.Col{Nat.add(m, j), M.gap(Nat.sub(j, h), h, holes)}) : U32}
  Equal.cong(Word(32n), U32, w => U32{w}, Word.or(32n, MC.cw(32n, 0n, M.Col{h, holes}), rw(32n, 0n, j, m)),
    MC.cw(32n, 0n, M.Col{Nat.add(m, j), M.gap(Nat.sub(j, h), h, holes)}), or_put(32n, 0n, h, holes, j, m, hl, ok))

# ===========================================================================
# 1. Placed columns (fact 5)
# ===========================================================================

# Guarantees: dropping a non-blank shape column so its lowest cell lands at row j >= h on a column accepted by `holes_ok` gives the word of the column `M.put` builds, whose rows h .. j-1 become holes.
# Why it matters: fact 5 of the bridge; each placed word of `Fast.play` is the word of the model's placed column.
law model_put_same:
  for kind: Fast.Col
  for +h: Nat
  for +holes: +List<Nat>
  for +j: Nat
  for solid_kind: {solid(kind) == True{} : Bool}
  for +hl: {Nat.is_le(h, j) == True{} : Bool}
  for +ok: {M.holes_ok(holes, Nat.sub(h, 1n)) == True{} : Bool}
  for le: {Nat.is_le(j, kK(kind)) == True{} : Bool}
  {Fast.put(kind, MC.cu(M.Col{h, holes}), Nat.sub(kK(kind), j)) == MC.cu(M.Col{Nat.add(kn(kind), j), M.gap(Nat.sub(j, h), h, holes)}) : U32}

def model_put_same(kind, h, holes, j, solid_kind, hl, ok, le):
  match kind:
    case Fast.Blank{}: Empty.absurd({MC.cu(M.Col{h, holes}) == MC.cu(M.Col{j, M.gap(Nat.sub(j, h), h, holes)}) : U32}, A.false_true(solid_kind))
    case Fast.C1000{}: put_from_tab(h, holes, j, 1n, hl, ok, Fast.p1000(Nat.sub(31n, j)), tab_1000(j, le))
    case Fast.C1100{}: put_from_tab(h, holes, j, 2n, hl, ok, Fast.p1100(Nat.sub(30n, j)), tab_1100(j, le))
    case Fast.C0100{}: put_from_tab(h, holes, j, 1n, hl, ok, Fast.p0100(Nat.sub(30n, j)), tab_0100(j, le))
    case Fast.C1111{}: put_from_tab(h, holes, j, 4n, hl, ok, Fast.p1111(Nat.sub(28n, j)), tab_1111(j, le))
    case Fast.C0110{}: put_from_tab(h, holes, j, 2n, hl, ok, Fast.p0110(Nat.sub(29n, j)), tab_0110(j, le))
    case Fast.C1110{}: put_from_tab(h, holes, j, 3n, hl, ok, Fast.p1110(Nat.sub(29n, j)), tab_1110(j, le))
    case Fast.C0010{}: put_from_tab(h, holes, j, 1n, hl, ok, Fast.p0010(Nat.sub(29n, j)), tab_0010(j, le))

def dist_from_height(-K: Nat, +bits: U32, +h: Nat, e: {Fast.height(bits) == h : Nat}) -> {Nat.sub(K, Fast.height(bits)) == Nat.sub(K, h) : Nat}:
  Equal.cong(Nat, Nat, v => Nat.sub(K, v), Fast.height(bits), h, e)

# ===========================================================================
# 2. Landing distance (fact 4, one column)
# ===========================================================================

# Guarantees: on a column accepted by `M.col_ok`, `Fast.dist` of a non-blank shape column is kK(kind) - h: the shift that would rest the shape column's lowest cell on the column top.
# Why it matters: fact 4 of the bridge, one column at a time; the drop shift of `Fast.play` is the least of these.
law model_dist_same:
  for kind: Fast.Col
  for +h: Nat
  for +holes: +List<Nat>
  for solid_kind: {solid(kind) == True{} : Bool}
  for +ok: {M.col_ok(M.Col{h, holes}) == True{} : Bool}
  {Fast.dist(kind, MC.cu(M.Col{h, holes})) == Nat.sub(kK(kind), h) : Nat}

def model_dist_same(kind, h, holes, solid_kind, ok):
  match kind:
    case Fast.Blank{}: Empty.absurd({32n == 0n : Nat}, A.false_true(solid_kind))
    case Fast.C1000{}: dist_from_height(31n, MC.cu(M.Col{h, holes}), h, MC.model_height_fast(h, holes, ok))
    case Fast.C1100{}: dist_from_height(30n, MC.cu(M.Col{h, holes}), h, MC.model_height_fast(h, holes, ok))
    case Fast.C0100{}: dist_from_height(30n, MC.cu(M.Col{h, holes}), h, MC.model_height_fast(h, holes, ok))
    case Fast.C1111{}: dist_from_height(28n, MC.cu(M.Col{h, holes}), h, MC.model_height_fast(h, holes, ok))
    case Fast.C0110{}: dist_from_height(29n, MC.cu(M.Col{h, holes}), h, MC.model_height_fast(h, holes, ok))
    case Fast.C1110{}: dist_from_height(29n, MC.cu(M.Col{h, holes}), h, MC.model_height_fast(h, holes, ok))
    case Fast.C0010{}: dist_from_height(29n, MC.cu(M.Col{h, holes}), h, MC.model_height_fast(h, holes, ok))
