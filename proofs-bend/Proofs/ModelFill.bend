import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC

# The row walk `M.fill` for the model bridge (Proofs/Model.bend, fact 6).
#
# `M.fill(cells, y, rows, 0)` walks the row list up y rows, then compares
# each row the piece covers with the piece's cells there. Row t is in its
# full list exactly when t is a piece row and the row's listed empties are
# at most the piece's cells in it (`fill_full`):
#
#   t          0 .. y-1      y .. y+n-1                      y+n ..
#   in full    never         rowat(rows, t) <= cell count    never
#
# where `rowat` reads the list (10 past its end), `pcf` gives the piece's
# cells per row and `inspan` the piece rows. Starting the walk one row up
# adds one to every reported row (`fill_shift`). On a board accepted by
# `M.normal`, the list holds each row's empties (`rows_at`).

def fullof(found: M.Fill) -> +List<Nat>:
  match found:
    case M.Fill{rows, full}: full

def incr(xs: +List<Nat>) -> +List<Nat>:
  match xs:
    case Nil{}: []
    case Con{x, rest}: Con{1n+x, incr(rest)}

def stepf(m: Nat, r: Nat, xs: +List<Nat>) -> +List<Nat>:
  match m:
    case 0n: Con{r, xs}
    case 1n+q: xs

# The listed empties of row t (10 past the list's end).
def rowat(rows: +List<Nat>, t: Nat) -> Nat:
  match rows t:
    case Nil{} _: 10n
    case Con{x, rest} 0n: x
    case Con{x, rest} 1n+u: rowat(rest, u)

def cellat(cells: +List<Nat>, t: Nat) -> Nat:
  match cells t:
    case Nil{} _: 0n
    case Con{c, more} 0n: c
    case Con{c, more} 1n+u: cellat(more, u)

def lenlt(cells: +List<Nat>, t: Nat) -> Bool:
  match cells t:
    case Nil{} _: False{}
    case Con{c, more} 0n: True{}
    case Con{c, more} 1n+u: lenlt(more, u)

# The piece's cells in row t when its lowest row is y.
def pcf(cells: +List<Nat>, y: Nat, t: Nat) -> Nat:
  match y t:
    case 0n _: cellat(cells, t)
    case 1n+p 0n: 0n
    case 1n+p 1n+u: pcf(cells, p, u)

# Row t is one of the piece's rows.
def inspan(cells: +List<Nat>, y: Nat, t: Nat) -> Bool:
  match y t:
    case 0n _: lenlt(cells, t)
    case 1n+p 0n: False{}
    case 1n+p 1n+u: inspan(cells, p, u)

# ---------------------------------------------------------------------------
# Steps of the walk.

def front_full(x: Nat, tail: M.Fill) -> {fullof(tail) == fullof(M.front(x, tail)) : +List<Nat>}:
  match tail:
    case M.Fill{rows, full}: {==}

def step_full(+m: Nat, r: Nat, tail: M.Fill) -> {stepf(m, r, fullof(tail)) == fullof(M.step(m, r, tail)) : +List<Nat>}:
  match m tail:
    case 0n M.Fill{rows, full}: {==}
    case 1n+q M.Fill{rows, full}: {==}

def stepf_incr(m: Nat, r: Nat, xs: +List<Nat>) -> {incr(stepf(m, r, xs)) == stepf(m, 1n+r, incr(xs)) : +List<Nat>}:
  match m:
    case 0n: {==}
    case 1n+q: {==}

def incr_cong(-xs: +List<Nat>, -ys: +List<Nat>, e: {xs == ys : +List<Nat>}) -> {incr(xs) == incr(ys) : +List<Nat>}:
  Equal.cong(+List<Nat>, +List<Nat>, l => incr(l), xs, ys, e)

# ===========================================================================
# 1. The walk one row up
# ===========================================================================

# Guarantees: starting the row walk at row r + 1 reports each full row one higher than starting it at row r, for every cell list, landing row and row list.
# Why it matters: the walk's full rows are read off one row at a time from row 0.
law fill_shift:
  for cells: +List<Nat>
  for y: Nat
  for rows: +List<Nat>
  for +r: Nat
  {fullof(M.fill(cells, y, rows, 1n+r)) == incr(fullof(M.fill(cells, y, rows, r))) : +List<Nat>}

def fill_shift(cells, y, rows, r):
  match cells y rows:
    case +cs 1n+ +p Nil{}:
      %front_full(10n, M.fill(cs, p, [], 2n+r)) : {_ == incr(fullof(M.front(10n, M.fill(cs, p, [], 1n+r)))) : +List<Nat>}
      %front_full(10n, M.fill(cs, p, [], 1n+r)) : {fullof(M.fill(cs, p, [], 2n+r)) == incr(_) : +List<Nat>}
      fill_shift(cs, p, [], 1n+r)
    case +cs 1n+ +p Con{+x, +rest}:
      %front_full(x, M.fill(cs, p, rest, 2n+r)) : {_ == incr(fullof(M.front(x, M.fill(cs, p, rest, 1n+r)))) : +List<Nat>}
      %front_full(x, M.fill(cs, p, rest, 1n+r)) : {fullof(M.fill(cs, p, rest, 2n+r)) == incr(_) : +List<Nat>}
      fill_shift(cs, p, rest, 1n+r)
    case Nil{} 0n rest: {==}
    case Con{+c, +more} 0n Nil{}:
      %step_full(Nat.sub(10n, c), 1n+r, M.fill(more, 0n, [], 2n+r)) : {_ == incr(fullof(M.step(Nat.sub(10n, c), r, M.fill(more, 0n, [], 1n+r)))) : +List<Nat>}
      %step_full(Nat.sub(10n, c), r, M.fill(more, 0n, [], 1n+r)) : {stepf(Nat.sub(10n, c), 1n+r, fullof(M.fill(more, 0n, [], 2n+r))) == incr(_) : +List<Nat>}
      %Equal.sym(+List<Nat>, fullof(M.fill(more, 0n, [], 2n+r)), incr(fullof(M.fill(more, 0n, [], 1n+r))), fill_shift(more, 0n, [], 1n+r)) : {stepf(Nat.sub(10n, c), 1n+r, _) == incr(stepf(Nat.sub(10n, c), r, fullof(M.fill(more, 0n, [], 1n+r)))) : +List<Nat>}
      Equal.sym(+List<Nat>, incr(stepf(Nat.sub(10n, c), r, fullof(M.fill(more, 0n, [], 1n+r)))), stepf(Nat.sub(10n, c), 1n+r, incr(fullof(M.fill(more, 0n, [], 1n+r)))),
        stepf_incr(Nat.sub(10n, c), r, fullof(M.fill(more, 0n, [], 1n+r))))
    case Con{+c, more} 0n Con{+x, +rest}:
      %step_full(Nat.sub(x, c), 1n+r, M.fill(more, 0n, rest, 2n+r)) : {_ == incr(fullof(M.step(Nat.sub(x, c), r, M.fill(more, 0n, rest, 1n+r)))) : +List<Nat>}
      %step_full(Nat.sub(x, c), r, M.fill(more, 0n, rest, 1n+r)) : {stepf(Nat.sub(x, c), 1n+r, fullof(M.fill(more, 0n, rest, 2n+r))) == incr(_) : +List<Nat>}
      %Equal.sym(+List<Nat>, fullof(M.fill(more, 0n, rest, 2n+r)), incr(fullof(M.fill(more, 0n, rest, 1n+r))), fill_shift(more, 0n, rest, 1n+r)) : {stepf(Nat.sub(x, c), 1n+r, _) == incr(stepf(Nat.sub(x, c), r, fullof(M.fill(more, 0n, rest, 1n+r)))) : +List<Nat>}
      Equal.sym(+List<Nat>, incr(stepf(Nat.sub(x, c), r, fullof(M.fill(more, 0n, rest, 1n+r)))), stepf(Nat.sub(x, c), 1n+r, incr(fullof(M.fill(more, 0n, rest, 1n+r)))),
        stepf_incr(Nat.sub(x, c), r, fullof(M.fill(more, 0n, rest, 1n+r))))

# ---------------------------------------------------------------------------
# Membership in the reported rows.

def mem_incr0(xs: +List<Nat>) -> {M.member(0n, incr(xs)) == False{} : Bool}:
  match xs:
    case Nil{}: {==}
    case Con{x, rest}: mem_incr0(rest)

def mem_incr(+u: Nat, xs: +List<Nat>) -> {M.member(1n+u, incr(xs)) == M.member(u, xs) : Bool}:
  match xs:
    case Nil{}: {==}
    case Con{+x, +rest}: Equal.cong(Bool, Bool, v => Bool.or(Nat.is_eq(u, x), v), M.member(1n+u, incr(rest)), M.member(u, rest), mem_incr(u, rest))

def mem_step0(+x: Nat, +c: Nat, +xs: +List<Nat>) -> {M.member(0n, stepf(Nat.sub(x, c), 0n, incr(xs))) == Nat.is_le(x, c) : Bool}:
  match x c:
    case 0n 0n: {==}
    case 0n 1n+k: {==}
    case 1n+p 0n: mem_incr0(xs)
    case 1n+p 1n+k: mem_step0(p, k, xs)

def mem_step(+m: Nat, +u: Nat, +xs: +List<Nat>) -> {M.member(1n+u, stepf(m, 0n, incr(xs))) == M.member(u, xs) : Bool}:
  match m:
    case 0n: mem_incr(u, xs)
    case 1n+q: mem_incr(u, xs)

def mem_incr_r(+u: Nat, +xs: +List<Nat>) -> {M.member(u, xs) == M.member(1n+u, incr(xs)) : Bool}:
  Equal.sym(Bool, M.member(1n+u, incr(xs)), M.member(u, xs), mem_incr(u, xs))

def mem_step_r(+m: Nat, +u: Nat, +xs: +List<Nat>) -> {M.member(u, xs) == M.member(1n+u, stepf(m, 0n, incr(xs))) : Bool}:
  Equal.sym(Bool, M.member(1n+u, stepf(m, 0n, incr(xs))), M.member(u, xs), mem_step(m, u, xs))

def fill_up(+cells: +List<Nat>, +y: Nat, +rows: +List<Nat>) -> {incr(fullof(M.fill(cells, y, rows, 0n))) == fullof(M.fill(cells, y, rows, 1n)) : +List<Nat>}:
  Equal.sym(+List<Nat>, fullof(M.fill(cells, y, rows, 1n)), incr(fullof(M.fill(cells, y, rows, 0n))), fill_shift(cells, y, rows, 0n))

# ===========================================================================
# 2. The full rows of the walk
# ===========================================================================

# Guarantees: row t is in the full list of `M.fill(cells, y, rows, 0)` exactly when it is a piece row and its listed empties are at most the piece's cells in it, for every cell list, landing row, row list and row.
# Why it matters: fact 6 of the bridge, the walk side; the mask `Fast.play` clears is read off this list.
law fill_full:
  for cells: +List<Nat>
  for y: Nat
  for rows: +List<Nat>
  for +t: Nat
  {M.member(t, fullof(M.fill(cells, y, rows, 0n))) == Bool.and(inspan(cells, y, t), Nat.is_le(rowat(rows, t), pcf(cells, y, t))) : Bool}

def fill_full(cells, y, rows, t):
  match cells y rows t:
    case +cs 1n+ +p Nil{} 0n:
      %front_full(10n, M.fill(cs, p, [], 1n)) : {M.member(0n, _) == False{} : Bool}
      %fill_up(cs, p, []) : {M.member(0n, _) == False{} : Bool}
      mem_incr0(fullof(M.fill(cs, p, [], 0n)))
    case +cs 1n+ +p Nil{} 1n+ +u:
      %front_full(10n, M.fill(cs, p, [], 1n)) : {M.member(1n+u, _) == Bool.and(inspan(cs, p, u), Nat.is_le(10n, pcf(cs, p, u))) : Bool}
      %fill_up(cs, p, []) : {M.member(1n+u, _) == Bool.and(inspan(cs, p, u), Nat.is_le(10n, pcf(cs, p, u))) : Bool}
      %mem_incr_r(u, fullof(M.fill(cs, p, [], 0n))) : {_ == Bool.and(inspan(cs, p, u), Nat.is_le(10n, pcf(cs, p, u))) : Bool}
      fill_full(cs, p, [], u)
    case +cs 1n+ +p Con{+x, +rest} 0n:
      %front_full(x, M.fill(cs, p, rest, 1n)) : {M.member(0n, _) == False{} : Bool}
      %fill_up(cs, p, rest) : {M.member(0n, _) == False{} : Bool}
      mem_incr0(fullof(M.fill(cs, p, rest, 0n)))
    case +cs 1n+ +p Con{+x, +rest} 1n+ +u:
      %front_full(x, M.fill(cs, p, rest, 1n)) : {M.member(1n+u, _) == Bool.and(inspan(cs, p, u), Nat.is_le(rowat(rest, u), pcf(cs, p, u))) : Bool}
      %fill_up(cs, p, rest) : {M.member(1n+u, _) == Bool.and(inspan(cs, p, u), Nat.is_le(rowat(rest, u), pcf(cs, p, u))) : Bool}
      %mem_incr_r(u, fullof(M.fill(cs, p, rest, 0n))) : {_ == Bool.and(inspan(cs, p, u), Nat.is_le(rowat(rest, u), pcf(cs, p, u))) : Bool}
      fill_full(cs, p, rest, u)
    case Nil{} 0n rest _: {==}
    case Con{+c, +more} 0n Nil{} 0n:
      %step_full(Nat.sub(10n, c), 0n, M.fill(more, 0n, [], 1n)) : {M.member(0n, _) == Nat.is_le(10n, c) : Bool}
      %fill_up(more, 0n, []) : {M.member(0n, stepf(Nat.sub(10n, c), 0n, _)) == Nat.is_le(10n, c) : Bool}
      mem_step0(10n, c, fullof(M.fill(more, 0n, [], 0n)))
    case Con{+c, +more} 0n Nil{} 1n+ +u:
      %step_full(Nat.sub(10n, c), 0n, M.fill(more, 0n, [], 1n)) : {M.member(1n+u, _) == Bool.and(lenlt(more, u), Nat.is_le(10n, cellat(more, u))) : Bool}
      %fill_up(more, 0n, []) : {M.member(1n+u, stepf(Nat.sub(10n, c), 0n, _)) == Bool.and(lenlt(more, u), Nat.is_le(10n, cellat(more, u))) : Bool}
      %mem_step_r(Nat.sub(10n, c), u, fullof(M.fill(more, 0n, [], 0n))) : {_ == Bool.and(lenlt(more, u), Nat.is_le(10n, cellat(more, u))) : Bool}
      fill_full(more, 0n, [], u)
    case Con{+c, +more} 0n Con{+x, +rest} 0n:
      %step_full(Nat.sub(x, c), 0n, M.fill(more, 0n, rest, 1n)) : {M.member(0n, _) == Nat.is_le(x, c) : Bool}
      %fill_up(more, 0n, rest) : {M.member(0n, stepf(Nat.sub(x, c), 0n, _)) == Nat.is_le(x, c) : Bool}
      mem_step0(x, c, fullof(M.fill(more, 0n, rest, 0n)))
    case Con{+c, +more} 0n Con{+x, +rest} 1n+ +u:
      %step_full(Nat.sub(x, c), 0n, M.fill(more, 0n, rest, 1n)) : {M.member(1n+u, _) == Bool.and(lenlt(more, u), Nat.is_le(rowat(rest, u), cellat(more, u))) : Bool}
      %fill_up(more, 0n, rest) : {M.member(1n+u, stepf(Nat.sub(x, c), 0n, _)) == Bool.and(lenlt(more, u), Nat.is_le(rowat(rest, u), cellat(more, u))) : Bool}
      %mem_step_r(Nat.sub(x, c), u, fullof(M.fill(more, 0n, rest, 0n))) : {_ == Bool.and(lenlt(more, u), Nat.is_le(rowat(rest, u), cellat(more, u))) : Bool}
      fill_full(more, 0n, rest, u)

# ---------------------------------------------------------------------------
# Rows and piece cells outside and inside the piece's span.

def cellat_out(cells: +List<Nat>, +t: Nat, e: {lenlt(cells, t) == False{} : Bool}) -> {cellat(cells, t) == 0n : Nat}:
  match cells t:
    case Nil{} _: {==}
    case Con{c, more} 0n: Empty.absurd({c == 0n : Nat}, A.false_true(Equal.sym(Bool, True{}, False{}, e)))
    case Con{c, more} 1n+u: cellat_out(more, u, e)

# Guarantees: off the piece's rows the piece has no cells, for every cell list, landing row and row.
# Why it matters: a row outside the piece is full after the drop only if it was full before.
law pcf_out:
  for cells: +List<Nat>
  for y: Nat
  for +t: Nat
  for e: {inspan(cells, y, t) == False{} : Bool}
  {pcf(cells, y, t) == 0n : Nat}

def pcf_out(cells, y, t, e):
  match y t:
    case 0n _: cellat_out(cells, t, e)
    case 1n+p 0n: {==}
    case 1n+p 1n+u: pcf_out(cells, p, u, e)

def len_lt(cells: +List<Nat>, +t: Nat, e: {lenlt(cells, t) == True{} : Bool}) -> {Nat.is_lt(t, M.count(cells)) == True{} : Bool}:
  match cells t:
    case Nil{} _: Empty.absurd({Nat.is_lt(t, 0n) == True{} : Bool}, A.false_true(e))
    case Con{c, more} 0n: {==}
    case Con{c, more} 1n+u: len_lt(more, u, e)

# Guarantees: a piece row lies below the landing row plus the number of the piece's rows.
# Why it matters: piece rows stay inside the 24 rows the row list of `M.normal` describes.
law span_lt:
  for +cells: +List<Nat>
  for y: Nat
  for +t: Nat
  for e: {inspan(cells, y, t) == True{} : Bool}
  {Nat.is_lt(t, Nat.add(y, M.count(cells))) == True{} : Bool}

def span_lt(cells, y, t, e):
  match y t:
    case 0n _: len_lt(cells, t, e)
    case 1n+p 0n: Empty.absurd({Nat.is_lt(0n, Nat.add(1n+p, M.count(cells))) == True{} : Bool}, A.false_true(e))
    case 1n+p 1n+u: span_lt(cells, p, u, e)

def lt0_absurd(+t: Nat, lt: {Nat.is_lt(t, 0n) == True{} : Bool}) -> Empty:
  A.false_true(Equal.trans(Bool, False{}, Nat.is_lt(t, 0n), True{}, Equal.sym(Bool, Nat.is_lt(t, 0n), False{}, MC.lt_zero(t)), lt))

def empties_at(+r: Nat, +board: M.Board, +u: Nat, -n: Nat, e: {n == M.empties(Nat.add(u, 1n+r), board) : Nat}) ->
  {n == M.empties(Nat.add(1n+u, r), board) : Nat}:
  %A.add_succ(u, r) : {n == M.empties(_, board) : Nat}
  e

# Guarantees: a row list accepted by `M.rows_ok(n, rows, board, r)` lists at position t < n the empties of row t + r.
# Why it matters: the row walk reads exactly the board's empties on the rows the piece covers.
law rows_at:
  for n: Nat
  for rows: +List<Nat>
  for +board: M.Board
  for +r: Nat
  for +t: Nat
  for ok: {M.rows_ok(n, rows, board, r) == True{} : Bool}
  for lt: {Nat.is_lt(t, n) == True{} : Bool}
  {rowat(rows, t) == M.empties(Nat.add(t, r), board) : Nat}

def rows_at(n, rows, board, r, t, ok, lt):
  match n rows t:
    case 0n rs u: Empty.absurd({rowat(rs, u) == M.empties(Nat.add(u, r), board) : Nat}, lt0_absurd(u, lt))
    case 1n+ +p Nil{} 0n:
      Equal.sym(Nat, M.empties(r, board), 10n, MC.nat_eq(M.empties(r, board), 10n,
        MC.and_l(Nat.is_eq(M.empties(r, board), 10n), M.rows_ok(p, [], board, 1n+r), ok)))
    case 1n+ +p Nil{} 1n+ +u:
      empties_at(r, board, u, 10n, rows_at(p, [], board, 1n+r, u, MC.and_r(Nat.is_eq(M.empties(r, board), 10n), M.rows_ok(p, [], board, 1n+r), ok), lt))
    case 1n+ +p Con{+x, +rest} 0n:
      Equal.sym(Nat, M.empties(r, board), x, MC.nat_eq(M.empties(r, board), x,
        MC.and_l(Nat.is_eq(M.empties(r, board), x), M.rows_ok(p, rest, board, 1n+r), ok)))
    case 1n+ +p Con{+x, +rest} 1n+ +u:
      empties_at(r, board, u, rowat(rest, u), rows_at(p, rest, board, 1n+r, u, MC.and_r(Nat.is_eq(M.empties(r, board), x), M.rows_ok(p, rest, board, 1n+r), ok), lt))

def not_true(+x: Bool, e: {Bool.not(x) == True{} : Bool}) -> {x == False{} : Bool}:
  match x:
    case True{}: Empty.absurd({True{} == False{} : Bool}, A.false_true(e))
    case False{}: {==}

def no_full_at(d: Nat, +board: M.Board, +t: Nat, ok: {M.no_full(board, Nat.add(d, 1n+t)) == True{} : Bool}) -> {M.full(t, board) == False{} : Bool}:
  match d:
    case 0n: not_true(M.full(t, board), MC.and_l(Bool.not(M.full(t, board)), M.no_full(board, t), ok))
    case 1n+ +q: no_full_at(q, board, t, MC.and_r(Bool.not(M.full(Nat.add(q, 1n+t), board)), M.no_full(board, Nat.add(q, 1n+t)), ok))

def nf_tr(+board: M.Board, -m: Nat, -n: Nat, e: {n == m : Nat}, ok: {M.no_full(board, n) == True{} : Bool}) -> {M.no_full(board, m) == True{} : Bool}:
  %e : {M.no_full(board, _) == True{} : Bool}
  ok

def no_full_lt(+board: M.Board, +t: Nat, ok: {M.no_full(board, 20n) == True{} : Bool}, lt: {Nat.is_lt(t, 20n) == True{} : Bool}) -> {M.full(t, board) == False{} : Bool}:
  +le = A.lt_succ_le(t, 20n, lt)
  +eq = Equal.trans(Nat, Nat.add(Nat.sub(20n, 1n+t), 1n+t), Nat.add(1n+t, Nat.sub(20n, 1n+t)), 20n, A.add_comm(Nat.sub(20n, 1n+t), 1n+t), A.sub_partition(20n, 1n+t, le))
  no_full_at(Nat.sub(20n, 1n+t), board, t, nf_tr(board, Nat.add(Nat.sub(20n, 1n+t), 1n+t), 20n, Equal.sym(Nat, Nat.add(Nat.sub(20n, 1n+t), 1n+t), 20n, eq), ok))
