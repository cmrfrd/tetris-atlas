import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC
import ./ModelClear.bend as MCl
import ./ModelFill.bend as MF

# The row list after a move, for the invariant a model replay keeps
# (Proofs/ModelGood.bend).
#
# `M.fill(cells, y, rows, 0)` walks the old row list and returns the new
# list without its full rows. Read with the clear's row map `ups`
# (Proofs/ModelClear.bend), the new list holds at position i the old
# listed empties of row ups(R, i) less the piece's cells there, R being
# the full rows the walk reports (`fill_rows`):
#
#   old list  [3, 1, 2, 7]      piece cells  [0, 1, 2, 0]   (y = 1)
#   new rows   3  0  0  7       R = [1, 2]
#   new list  [3, 7]            position 1 -> ups(R, 1) = 3 -> 7 - 0
#
# The walk keeps the list length up to the piece's top, less one entry per
# full row (`fill_count`), and keeps every entry positive when the old
# entries were (`nzl_fill`). Two builders turn row-by-row facts into the
# row-list and no-full-row tests of `M.normal` (`rows_ok_build`,
# `no_full_build`).

def rowsof(found: M.Fill) -> +List<Nat>:
  match found:
    case M.Fill{rows, full}: rows

# Row t of the board after the drop, read off the old list: its empties less the piece's cells.
def vrow(cells: +List<Nat>, y: Nat, rows: +List<Nat>, +t: Nat) -> Nat:
  Nat.sub(MF.rowat(rows, t), MF.pcf(cells, y, t))

def pos(x: Nat) -> Bool:
  match x:
    case 0n: False{}
    case 1n+p: True{}

# Every entry of the list is positive: no listed row is full.
def nzl(rows: +List<Nat>) -> Bool:
  match rows:
    case Nil{}: True{}
    case Con{x, rest}: Bool.and(pos(x), nzl(rest))

# ---------------------------------------------------------------------------
# Steps of the walk.

def front_rows(+x: Nat, tail: M.Fill) -> {rowsof(M.front(x, tail)) == Con{x, rowsof(tail)} : +List<Nat>}:
  match tail:
    case M.Fill{rows, full}: {==}

def step_zero_rows(r: Nat, tail: M.Fill) -> {rowsof(M.step(0n, r, tail)) == rowsof(tail) : +List<Nat>}:
  match tail:
    case M.Fill{rows, full}: {==}

def step_pos_rows(+q: Nat, r: Nat, tail: M.Fill) -> {rowsof(M.step(1n+q, r, tail)) == Con{1n+q, rowsof(tail)} : +List<Nat>}:
  match tail:
    case M.Fill{rows, full}: {==}

# ---------------------------------------------------------------------------
# The clear's row map on shifted lists.

def ups_incr0(R: +List<Nat>) -> {MCl.ups(MF.incr(R), 0n) == 0n : Nat}:
  match R:
    case Nil{}: {==}
    case Con{x, rest}: {==}

def pick_succ(b: Bool, +u: Nat, +v: Nat) -> {Bool.pick(Nat, b, 1n+u, 1n+v) == 1n+Bool.pick(Nat, b, u, v) : Nat}:
  match b:
    case True{}: {==}
    case False{}: {==}

def ups_incr(R: +List<Nat>, +u: Nat) -> {MCl.ups(MF.incr(R), 1n+u) == 1n+MCl.ups(R, u) : Nat}:
  match R:
    case Nil{}: {==}
    case Con{+x, +rest}:
      %Equal.sym(Nat, MCl.ups(MF.incr(rest), 1n+(1n+u)), 1n+MCl.ups(rest, 1n+u), ups_incr(rest, 1n+u)) :
        {Bool.pick(Nat, Nat.is_lt(u, x), 1n+u, _) == 1n+Bool.pick(Nat, Nat.is_lt(u, x), u, MCl.ups(rest, 1n+u)) : Nat}
      pick_succ(Nat.is_lt(u, x), u, MCl.ups(rest, 1n+u))

def lt_zero(+i: Nat) -> {Nat.is_lt(i, 0n) == False{} : Bool}:
  match i:
    case 0n: {==}
    case 1n+p: {==}

def ups_zero(X: +List<Nat>, +i: Nat) -> {MCl.ups(Con{0n, X}, i) == MCl.ups(X, 1n+i) : Nat}:
  %Equal.sym(Bool, Nat.is_lt(i, 0n), False{}, lt_zero(i)) : {Bool.pick(Nat, _, i, MCl.ups(X, 1n+i)) == MCl.ups(X, 1n+i) : Nat}
  {==}

# ---------------------------------------------------------------------------
# The rows of the walk.

# A step of the walk on the old row x of a covered row with c piece cells.
def fr_e(+m: Nat, +x: Nat, +c: Nat, +more: +List<Nat>, +rest: +List<Nat>, +r: Nat, +i: Nat, em: {Nat.sub(x, c) == m : Nat},
  ih: @+j: Nat -> {MF.rowat(rowsof(M.fill(more, 0n, rest, 1n+r)), j) == vrow(more, 0n, rest, MCl.ups(MF.fullof(M.fill(more, 0n, rest, 0n)), j)) : Nat}) ->
  {MF.rowat(rowsof(M.step(m, r, M.fill(more, 0n, rest, 1n+r))), i) == vrow(Con{c, more}, 0n, Con{x, rest}, MCl.ups(MF.stepf(m, 0n, MF.incr(MF.fullof(M.fill(more, 0n, rest, 0n)))), i)) : Nat}:
  match m i:
    case 0n +j:
      %Equal.sym(+List<Nat>, rowsof(M.step(0n, r, M.fill(more, 0n, rest, 1n+r))), rowsof(M.fill(more, 0n, rest, 1n+r)), step_zero_rows(r, M.fill(more, 0n, rest, 1n+r))) :
        {MF.rowat(_, j) == vrow(Con{c, more}, 0n, Con{x, rest}, MCl.ups(Con{0n, MF.incr(MF.fullof(M.fill(more, 0n, rest, 0n)))}, j)) : Nat}
      %Equal.sym(Nat, MCl.ups(Con{0n, MF.incr(MF.fullof(M.fill(more, 0n, rest, 0n)))}, j), MCl.ups(MF.incr(MF.fullof(M.fill(more, 0n, rest, 0n))), 1n+j), ups_zero(MF.incr(MF.fullof(M.fill(more, 0n, rest, 0n))), j)) :
        {MF.rowat(rowsof(M.fill(more, 0n, rest, 1n+r)), j) == vrow(Con{c, more}, 0n, Con{x, rest}, _) : Nat}
      %Equal.sym(Nat, MCl.ups(MF.incr(MF.fullof(M.fill(more, 0n, rest, 0n))), 1n+j), 1n+MCl.ups(MF.fullof(M.fill(more, 0n, rest, 0n)), j), ups_incr(MF.fullof(M.fill(more, 0n, rest, 0n)), j)) :
        {MF.rowat(rowsof(M.fill(more, 0n, rest, 1n+r)), j) == vrow(Con{c, more}, 0n, Con{x, rest}, _) : Nat}
      ih(j)
    case 1n+ +q 0n:
      %Equal.sym(+List<Nat>, rowsof(M.step(1n+q, r, M.fill(more, 0n, rest, 1n+r))), Con{1n+q, rowsof(M.fill(more, 0n, rest, 1n+r))}, step_pos_rows(q, r, M.fill(more, 0n, rest, 1n+r))) :
        {MF.rowat(_, 0n) == vrow(Con{c, more}, 0n, Con{x, rest}, MCl.ups(MF.incr(MF.fullof(M.fill(more, 0n, rest, 0n))), 0n)) : Nat}
      %Equal.sym(Nat, MCl.ups(MF.incr(MF.fullof(M.fill(more, 0n, rest, 0n))), 0n), 0n, ups_incr0(MF.fullof(M.fill(more, 0n, rest, 0n)))) :
        {1n+q == vrow(Con{c, more}, 0n, Con{x, rest}, _) : Nat}
      Equal.sym(Nat, Nat.sub(x, c), 1n+q, em)
    case 1n+ +q 1n+ +u:
      %Equal.sym(+List<Nat>, rowsof(M.step(1n+q, r, M.fill(more, 0n, rest, 1n+r))), Con{1n+q, rowsof(M.fill(more, 0n, rest, 1n+r))}, step_pos_rows(q, r, M.fill(more, 0n, rest, 1n+r))) :
        {MF.rowat(_, 1n+u) == vrow(Con{c, more}, 0n, Con{x, rest}, MCl.ups(MF.incr(MF.fullof(M.fill(more, 0n, rest, 0n))), 1n+u)) : Nat}
      %Equal.sym(Nat, MCl.ups(MF.incr(MF.fullof(M.fill(more, 0n, rest, 0n))), 1n+u), 1n+MCl.ups(MF.fullof(M.fill(more, 0n, rest, 0n)), u), ups_incr(MF.fullof(M.fill(more, 0n, rest, 0n)), u)) :
        {MF.rowat(rowsof(M.fill(more, 0n, rest, 1n+r)), u) == vrow(Con{c, more}, 0n, Con{x, rest}, _) : Nat}
      ih(u)

# The same step above the old list's end, where the old row is empty.
def fr_d(+m: Nat, +c: Nat, +more: +List<Nat>, +r: Nat, +i: Nat, em: {Nat.sub(10n, c) == m : Nat},
  ih: @+j: Nat -> {MF.rowat(rowsof(M.fill(more, 0n, [], 1n+r)), j) == vrow(more, 0n, [], MCl.ups(MF.fullof(M.fill(more, 0n, [], 0n)), j)) : Nat}) ->
  {MF.rowat(rowsof(M.step(m, r, M.fill(more, 0n, [], 1n+r))), i) == vrow(Con{c, more}, 0n, [], MCl.ups(MF.stepf(m, 0n, MF.incr(MF.fullof(M.fill(more, 0n, [], 0n)))), i)) : Nat}:
  match m i:
    case 0n +j:
      %Equal.sym(+List<Nat>, rowsof(M.step(0n, r, M.fill(more, 0n, [], 1n+r))), rowsof(M.fill(more, 0n, [], 1n+r)), step_zero_rows(r, M.fill(more, 0n, [], 1n+r))) :
        {MF.rowat(_, j) == vrow(Con{c, more}, 0n, [], MCl.ups(Con{0n, MF.incr(MF.fullof(M.fill(more, 0n, [], 0n)))}, j)) : Nat}
      %Equal.sym(Nat, MCl.ups(Con{0n, MF.incr(MF.fullof(M.fill(more, 0n, [], 0n)))}, j), MCl.ups(MF.incr(MF.fullof(M.fill(more, 0n, [], 0n))), 1n+j), ups_zero(MF.incr(MF.fullof(M.fill(more, 0n, [], 0n))), j)) :
        {MF.rowat(rowsof(M.fill(more, 0n, [], 1n+r)), j) == vrow(Con{c, more}, 0n, [], _) : Nat}
      %Equal.sym(Nat, MCl.ups(MF.incr(MF.fullof(M.fill(more, 0n, [], 0n))), 1n+j), 1n+MCl.ups(MF.fullof(M.fill(more, 0n, [], 0n)), j), ups_incr(MF.fullof(M.fill(more, 0n, [], 0n)), j)) :
        {MF.rowat(rowsof(M.fill(more, 0n, [], 1n+r)), j) == vrow(Con{c, more}, 0n, [], _) : Nat}
      ih(j)
    case 1n+ +q 0n:
      %Equal.sym(+List<Nat>, rowsof(M.step(1n+q, r, M.fill(more, 0n, [], 1n+r))), Con{1n+q, rowsof(M.fill(more, 0n, [], 1n+r))}, step_pos_rows(q, r, M.fill(more, 0n, [], 1n+r))) :
        {MF.rowat(_, 0n) == vrow(Con{c, more}, 0n, [], MCl.ups(MF.incr(MF.fullof(M.fill(more, 0n, [], 0n))), 0n)) : Nat}
      %Equal.sym(Nat, MCl.ups(MF.incr(MF.fullof(M.fill(more, 0n, [], 0n))), 0n), 0n, ups_incr0(MF.fullof(M.fill(more, 0n, [], 0n)))) :
        {1n+q == vrow(Con{c, more}, 0n, [], _) : Nat}
      Equal.sym(Nat, Nat.sub(10n, c), 1n+q, em)
    case 1n+ +q 1n+ +u:
      %Equal.sym(+List<Nat>, rowsof(M.step(1n+q, r, M.fill(more, 0n, [], 1n+r))), Con{1n+q, rowsof(M.fill(more, 0n, [], 1n+r))}, step_pos_rows(q, r, M.fill(more, 0n, [], 1n+r))) :
        {MF.rowat(_, 1n+u) == vrow(Con{c, more}, 0n, [], MCl.ups(MF.incr(MF.fullof(M.fill(more, 0n, [], 0n))), 1n+u)) : Nat}
      %Equal.sym(Nat, MCl.ups(MF.incr(MF.fullof(M.fill(more, 0n, [], 0n))), 1n+u), 1n+MCl.ups(MF.fullof(M.fill(more, 0n, [], 0n)), u), ups_incr(MF.fullof(M.fill(more, 0n, [], 0n)), u)) :
        {MF.rowat(rowsof(M.fill(more, 0n, [], 1n+r)), u) == vrow(Con{c, more}, 0n, [], _) : Nat}
      ih(u)

# ===========================================================================
# 1. The rows of the walk
# ===========================================================================

# Guarantees: position i of the row list `M.fill(cells, y, rows, r)` returns is the old listed empties of row ups(R, i) less the piece's cells there, R being the full rows the walk reports from row 0, for every cell list, landing row, row list, start row and position.
# Why it matters: the new row list lists the rows the clear keeps, so it matches the cleared board row by row.
law fill_rows:
  for cells: +List<Nat>
  for y: Nat
  for rows: +List<Nat>
  for +r: Nat
  for +i: Nat
  {MF.rowat(rowsof(M.fill(cells, y, rows, r)), i) == vrow(cells, y, rows, MCl.ups(MF.fullof(M.fill(cells, y, rows, 0n)), i)) : Nat}

def fill_rows(cells, y, rows, r, i):
  match cells y rows i:
    case +cs 1n+ +p Nil{} 0n:
      %MF.front_full(10n, M.fill(cs, p, [], 1n)) :
        {MF.rowat(rowsof(M.front(10n, M.fill(cs, p, [], 1n+r))), 0n) == vrow(cs, 1n+p, [], MCl.ups(_, 0n)) : Nat}
      %Equal.sym(+List<Nat>, MF.fullof(M.fill(cs, p, [], 1n)), MF.incr(MF.fullof(M.fill(cs, p, [], 0n))), MF.fill_shift(cs, p, [], 0n)) :
        {MF.rowat(rowsof(M.front(10n, M.fill(cs, p, [], 1n+r))), 0n) == vrow(cs, 1n+p, [], MCl.ups(_, 0n)) : Nat}
      %Equal.sym(+List<Nat>, rowsof(M.front(10n, M.fill(cs, p, [], 1n+r))), Con{10n, rowsof(M.fill(cs, p, [], 1n+r))}, front_rows(10n, M.fill(cs, p, [], 1n+r))) :
        {MF.rowat(_, 0n) == vrow(cs, 1n+p, [], MCl.ups(MF.incr(MF.fullof(M.fill(cs, p, [], 0n))), 0n)) : Nat}
      %Equal.sym(Nat, MCl.ups(MF.incr(MF.fullof(M.fill(cs, p, [], 0n))), 0n), 0n, ups_incr0(MF.fullof(M.fill(cs, p, [], 0n)))) :
        {10n == vrow(cs, 1n+p, [], _) : Nat}
      {==}
    case +cs 1n+ +p Nil{} 1n+ +u:
      %MF.front_full(10n, M.fill(cs, p, [], 1n)) :
        {MF.rowat(rowsof(M.front(10n, M.fill(cs, p, [], 1n+r))), 1n+u) == vrow(cs, 1n+p, [], MCl.ups(_, 1n+u)) : Nat}
      %Equal.sym(+List<Nat>, MF.fullof(M.fill(cs, p, [], 1n)), MF.incr(MF.fullof(M.fill(cs, p, [], 0n))), MF.fill_shift(cs, p, [], 0n)) :
        {MF.rowat(rowsof(M.front(10n, M.fill(cs, p, [], 1n+r))), 1n+u) == vrow(cs, 1n+p, [], MCl.ups(_, 1n+u)) : Nat}
      %Equal.sym(+List<Nat>, rowsof(M.front(10n, M.fill(cs, p, [], 1n+r))), Con{10n, rowsof(M.fill(cs, p, [], 1n+r))}, front_rows(10n, M.fill(cs, p, [], 1n+r))) :
        {MF.rowat(_, 1n+u) == vrow(cs, 1n+p, [], MCl.ups(MF.incr(MF.fullof(M.fill(cs, p, [], 0n))), 1n+u)) : Nat}
      %Equal.sym(Nat, MCl.ups(MF.incr(MF.fullof(M.fill(cs, p, [], 0n))), 1n+u), 1n+MCl.ups(MF.fullof(M.fill(cs, p, [], 0n)), u), ups_incr(MF.fullof(M.fill(cs, p, [], 0n)), u)) :
        {MF.rowat(rowsof(M.fill(cs, p, [], 1n+r)), u) == vrow(cs, 1n+p, [], _) : Nat}
      fill_rows(cs, p, [], 1n+r, u)
    case +cs 1n+ +p Con{+x, +rest} 0n:
      %MF.front_full(x, M.fill(cs, p, rest, 1n)) :
        {MF.rowat(rowsof(M.front(x, M.fill(cs, p, rest, 1n+r))), 0n) == vrow(cs, 1n+p, Con{x, rest}, MCl.ups(_, 0n)) : Nat}
      %Equal.sym(+List<Nat>, MF.fullof(M.fill(cs, p, rest, 1n)), MF.incr(MF.fullof(M.fill(cs, p, rest, 0n))), MF.fill_shift(cs, p, rest, 0n)) :
        {MF.rowat(rowsof(M.front(x, M.fill(cs, p, rest, 1n+r))), 0n) == vrow(cs, 1n+p, Con{x, rest}, MCl.ups(_, 0n)) : Nat}
      %Equal.sym(+List<Nat>, rowsof(M.front(x, M.fill(cs, p, rest, 1n+r))), Con{x, rowsof(M.fill(cs, p, rest, 1n+r))}, front_rows(x, M.fill(cs, p, rest, 1n+r))) :
        {MF.rowat(_, 0n) == vrow(cs, 1n+p, Con{x, rest}, MCl.ups(MF.incr(MF.fullof(M.fill(cs, p, rest, 0n))), 0n)) : Nat}
      %Equal.sym(Nat, MCl.ups(MF.incr(MF.fullof(M.fill(cs, p, rest, 0n))), 0n), 0n, ups_incr0(MF.fullof(M.fill(cs, p, rest, 0n)))) :
        {x == vrow(cs, 1n+p, Con{x, rest}, _) : Nat}
      MCl.sub0(x)
    case +cs 1n+ +p Con{+x, +rest} 1n+ +u:
      %MF.front_full(x, M.fill(cs, p, rest, 1n)) :
        {MF.rowat(rowsof(M.front(x, M.fill(cs, p, rest, 1n+r))), 1n+u) == vrow(cs, 1n+p, Con{x, rest}, MCl.ups(_, 1n+u)) : Nat}
      %Equal.sym(+List<Nat>, MF.fullof(M.fill(cs, p, rest, 1n)), MF.incr(MF.fullof(M.fill(cs, p, rest, 0n))), MF.fill_shift(cs, p, rest, 0n)) :
        {MF.rowat(rowsof(M.front(x, M.fill(cs, p, rest, 1n+r))), 1n+u) == vrow(cs, 1n+p, Con{x, rest}, MCl.ups(_, 1n+u)) : Nat}
      %Equal.sym(+List<Nat>, rowsof(M.front(x, M.fill(cs, p, rest, 1n+r))), Con{x, rowsof(M.fill(cs, p, rest, 1n+r))}, front_rows(x, M.fill(cs, p, rest, 1n+r))) :
        {MF.rowat(_, 1n+u) == vrow(cs, 1n+p, Con{x, rest}, MCl.ups(MF.incr(MF.fullof(M.fill(cs, p, rest, 0n))), 1n+u)) : Nat}
      %Equal.sym(Nat, MCl.ups(MF.incr(MF.fullof(M.fill(cs, p, rest, 0n))), 1n+u), 1n+MCl.ups(MF.fullof(M.fill(cs, p, rest, 0n)), u), ups_incr(MF.fullof(M.fill(cs, p, rest, 0n)), u)) :
        {MF.rowat(rowsof(M.fill(cs, p, rest, 1n+r)), u) == vrow(cs, 1n+p, Con{x, rest}, _) : Nat}
      fill_rows(cs, p, rest, 1n+r, u)
    case Nil{} 0n +rest +j:
      MCl.sub0(MF.rowat(rest, j))
    case Con{+c, +more} 0n Nil{} +j:
      %MF.step_full(Nat.sub(10n, c), 0n, M.fill(more, 0n, [], 1n)) :
        {MF.rowat(rowsof(M.step(Nat.sub(10n, c), r, M.fill(more, 0n, [], 1n+r))), j) == vrow(Con{c, more}, 0n, [], MCl.ups(_, j)) : Nat}
      %Equal.sym(+List<Nat>, MF.fullof(M.fill(more, 0n, [], 1n)), MF.incr(MF.fullof(M.fill(more, 0n, [], 0n))), MF.fill_shift(more, 0n, [], 0n)) :
        {MF.rowat(rowsof(M.step(Nat.sub(10n, c), r, M.fill(more, 0n, [], 1n+r))), j) == vrow(Con{c, more}, 0n, [], MCl.ups(MF.stepf(Nat.sub(10n, c), 0n, _), j)) : Nat}
      fr_d(Nat.sub(10n, c), c, more, r, j, {==}, +j => fill_rows(more, 0n, [], 1n+r, j))
    case Con{+c, +more} 0n Con{+x, +rest} +j:
      %MF.step_full(Nat.sub(x, c), 0n, M.fill(more, 0n, rest, 1n)) :
        {MF.rowat(rowsof(M.step(Nat.sub(x, c), r, M.fill(more, 0n, rest, 1n+r))), j) == vrow(Con{c, more}, 0n, Con{x, rest}, MCl.ups(_, j)) : Nat}
      %Equal.sym(+List<Nat>, MF.fullof(M.fill(more, 0n, rest, 1n)), MF.incr(MF.fullof(M.fill(more, 0n, rest, 0n))), MF.fill_shift(more, 0n, rest, 0n)) :
        {MF.rowat(rowsof(M.step(Nat.sub(x, c), r, M.fill(more, 0n, rest, 1n+r))), j) == vrow(Con{c, more}, 0n, Con{x, rest}, MCl.ups(MF.stepf(Nat.sub(x, c), 0n, _), j)) : Nat}
      fr_e(Nat.sub(x, c), x, c, more, rest, r, j, {==}, +j => fill_rows(more, 0n, rest, 1n+r, j))

# ---------------------------------------------------------------------------
# Small facts.

def and_tt(-x: Bool, -z: Bool, ex: {x == True{} : Bool}, ez: {z == True{} : Bool}) -> {Bool.and(x, z) == True{} : Bool}:
  %Equal.sym(Bool, x, True{}, ex) : {Bool.and(_, z) == True{} : Bool}
  ez

def eq_refl(+x: Nat) -> {Nat.is_eq(x, x) == True{} : Bool}:
  match x:
    case 0n: {==}
    case 1n+p: eq_refl(p)

def max_zero(+k: Nat) -> {Nat.max(k, 0n) == k : Nat}:
  match k:
    case 0n: {==}
    case 1n+p: {==}

def le_add_r(+a: Nat, +b: Nat) -> {Nat.is_le(a, Nat.add(a, b)) == True{} : Bool}:
  match a:
    case 0n: A.zero_le(b)
    case 1n+p: le_add_r(p, b)

def succ_cong(-a: Nat, -b: Nat, e: {a == b : Nat}) -> {1n+a == 1n+b : Nat}:
  Equal.cong(Nat, Nat, v => 1n+v, a, b, e)

def front_count(+x: Nat, tail: M.Fill) ->
  {Nat.add(M.count(rowsof(M.front(x, tail))), M.count(MF.fullof(M.front(x, tail)))) == 1n+Nat.add(M.count(rowsof(tail)), M.count(MF.fullof(tail))) : Nat}:
  match tail:
    case M.Fill{rows, full}: {==}

def step_count(+m: Nat, +r: Nat, tail: M.Fill) ->
  {Nat.add(M.count(rowsof(M.step(m, r, tail))), M.count(MF.fullof(M.step(m, r, tail)))) == 1n+Nat.add(M.count(rowsof(tail)), M.count(MF.fullof(tail))) : Nat}:
  match m tail:
    case 0n M.Fill{+rows, +full}: A.add_succ(M.count(rows), M.count(full))
    case 1n+q M.Fill{rows, full}: {==}

def pos_le(+x: Nat, px: {pos(x) == True{} : Bool}) -> {Nat.is_le(x, 0n) == False{} : Bool}:
  match x:
    case 0n: Empty.absurd({Nat.is_le(0n, 0n) == False{} : Bool}, A.false_true(px))
    case 1n+p: {==}

def nz_front(+x: Nat, tail: M.Fill, px: {pos(x) == True{} : Bool}, ih: {nzl(rowsof(tail)) == True{} : Bool}) ->
  {nzl(rowsof(M.front(x, tail))) == True{} : Bool}:
  match tail:
    case M.Fill{rows, full}: and_tt(pos(x), nzl(rows), px, ih)

def nz_step(+m: Nat, r: Nat, tail: M.Fill, ih: {nzl(rowsof(tail)) == True{} : Bool}) ->
  {nzl(rowsof(M.step(m, r, tail))) == True{} : Bool}:
  match m tail:
    case 0n M.Fill{rows, full}: ih
    case 1n+q M.Fill{rows, full}: ih

# ===========================================================================
# 2. Length and entries of the walk's list
# ===========================================================================

# Guarantees: the row list `M.fill` returns and its full rows together have as many entries as the larger of the old list's length and the piece's top row y + (piece rows), for every cell list, landing row, row list and start row.
# Why it matters: a list of at most 24 entries stays at most 24 long after a piece whose top is at most row 24.
law fill_count:
  for cells: +List<Nat>
  for y: Nat
  for rows: +List<Nat>
  for +r: Nat
  {Nat.add(M.count(rowsof(M.fill(cells, y, rows, r))), M.count(MF.fullof(M.fill(cells, y, rows, r)))) == Nat.max(M.count(rows), Nat.add(y, M.count(cells))) : Nat}

def fill_count(cells, y, rows, r):
  match cells y rows:
    case +cs 1n+ +p Nil{}:
      Equal.trans(Nat, Nat.add(M.count(rowsof(M.front(10n, M.fill(cs, p, [], 1n+r)))), M.count(MF.fullof(M.front(10n, M.fill(cs, p, [], 1n+r))))),
        1n+Nat.add(M.count(rowsof(M.fill(cs, p, [], 1n+r))), M.count(MF.fullof(M.fill(cs, p, [], 1n+r)))),
        1n+Nat.add(p, M.count(cs)),
        front_count(10n, M.fill(cs, p, [], 1n+r)),
        succ_cong(Nat.add(M.count(rowsof(M.fill(cs, p, [], 1n+r))), M.count(MF.fullof(M.fill(cs, p, [], 1n+r)))), Nat.add(p, M.count(cs)), fill_count(cs, p, [], 1n+r)))
    case +cs 1n+ +p Con{+x, +rest}:
      Equal.trans(Nat, Nat.add(M.count(rowsof(M.front(x, M.fill(cs, p, rest, 1n+r)))), M.count(MF.fullof(M.front(x, M.fill(cs, p, rest, 1n+r))))),
        1n+Nat.add(M.count(rowsof(M.fill(cs, p, rest, 1n+r))), M.count(MF.fullof(M.fill(cs, p, rest, 1n+r)))),
        1n+Nat.max(M.count(rest), Nat.add(p, M.count(cs))),
        front_count(x, M.fill(cs, p, rest, 1n+r)),
        succ_cong(Nat.add(M.count(rowsof(M.fill(cs, p, rest, 1n+r))), M.count(MF.fullof(M.fill(cs, p, rest, 1n+r)))), Nat.max(M.count(rest), Nat.add(p, M.count(cs))), fill_count(cs, p, rest, 1n+r)))
    case Nil{} 0n +rest:
      Equal.trans(Nat, Nat.add(M.count(rest), 0n), M.count(rest), Nat.max(M.count(rest), 0n),
        A.add_zero(M.count(rest)), Equal.sym(Nat, Nat.max(M.count(rest), 0n), M.count(rest), max_zero(M.count(rest))))
    case Con{+c, +more} 0n Nil{}:
      Equal.trans(Nat, Nat.add(M.count(rowsof(M.step(Nat.sub(10n, c), r, M.fill(more, 0n, [], 1n+r)))), M.count(MF.fullof(M.step(Nat.sub(10n, c), r, M.fill(more, 0n, [], 1n+r))))),
        1n+Nat.add(M.count(rowsof(M.fill(more, 0n, [], 1n+r))), M.count(MF.fullof(M.fill(more, 0n, [], 1n+r)))),
        1n+M.count(more),
        step_count(Nat.sub(10n, c), r, M.fill(more, 0n, [], 1n+r)),
        succ_cong(Nat.add(M.count(rowsof(M.fill(more, 0n, [], 1n+r))), M.count(MF.fullof(M.fill(more, 0n, [], 1n+r)))), M.count(more), fill_count(more, 0n, [], 1n+r)))
    case Con{+c, +more} 0n Con{+x, +rest}:
      Equal.trans(Nat, Nat.add(M.count(rowsof(M.step(Nat.sub(x, c), r, M.fill(more, 0n, rest, 1n+r)))), M.count(MF.fullof(M.step(Nat.sub(x, c), r, M.fill(more, 0n, rest, 1n+r))))),
        1n+Nat.add(M.count(rowsof(M.fill(more, 0n, rest, 1n+r))), M.count(MF.fullof(M.fill(more, 0n, rest, 1n+r)))),
        1n+Nat.max(M.count(rest), M.count(more)),
        step_count(Nat.sub(x, c), r, M.fill(more, 0n, rest, 1n+r)),
        succ_cong(Nat.add(M.count(rowsof(M.fill(more, 0n, rest, 1n+r))), M.count(MF.fullof(M.fill(more, 0n, rest, 1n+r)))), Nat.max(M.count(rest), M.count(more)), fill_count(more, 0n, rest, 1n+r)))

# Guarantees: if every entry of the old row list is positive, so is every entry of the list `M.fill` returns, for every cell list, landing row and start row.
# Why it matters: the new list names no full row, which with the list matching the board means the board has none.
law nzl_fill:
  for cells: +List<Nat>
  for y: Nat
  for rows: +List<Nat>
  for +r: Nat
  for +nz: {nzl(rows) == True{} : Bool}
  {nzl(rowsof(M.fill(cells, y, rows, r))) == True{} : Bool}

def nzl_fill(cells, y, rows, r, nz):
  match cells y rows:
    case +cs 1n+ +p Nil{}:
      nz_front(10n, M.fill(cs, p, [], 1n+r), {==}, nzl_fill(cs, p, [], 1n+r, {==}))
    case +cs 1n+ +p Con{+x, +rest}:
      nz_front(x, M.fill(cs, p, rest, 1n+r), MC.and_l(pos(x), nzl(rest), nz), nzl_fill(cs, p, rest, 1n+r, MC.and_r(pos(x), nzl(rest), nz)))
    case Nil{} 0n rest: nz
    case Con{+c, +more} 0n Nil{}:
      nz_step(Nat.sub(10n, c), r, M.fill(more, 0n, [], 1n+r), nzl_fill(more, 0n, [], 1n+r, {==}))
    case Con{+c, +more} 0n Con{+x, +rest}:
      nz_step(Nat.sub(x, c), r, M.fill(more, 0n, rest, 1n+r), nzl_fill(more, 0n, rest, 1n+r, MC.and_r(pos(x), nzl(rest), nz)))

# Guarantees: a list whose entries are all positive lists no row with zero empties, at any position (10 past its end).
# Why it matters: a board matching such a list has no full row.
law nz_at:
  for rows: +List<Nat>
  for +t: Nat
  for +nz: {nzl(rows) == True{} : Bool}
  {Nat.is_le(MF.rowat(rows, t), 0n) == False{} : Bool}

def nz_at(rows, t, nz):
  match rows t:
    case Nil{} _: {==}
    case Con{+x, +rest} 0n: pos_le(x, MC.and_l(pos(x), nzl(rest), nz))
    case Con{+x, +rest} 1n+ +u: nz_at(rest, u, MC.and_r(pos(x), nzl(rest), nz))

# ===========================================================================
# 3. Building the tests of `M.normal`
# ===========================================================================

def is_eq_from(+e: Nat, +x: Nat, h: {x == e : Nat}) -> {Nat.is_eq(e, x) == True{} : Bool}:
  %h : {Nat.is_eq(_, x) == True{} : Bool}
  eq_refl(x)

def tailrows(rows: +List<Nat>) -> +List<Nat>:
  match rows:
    case Nil{}: []
    case Con{x, rest}: rest

# The list from position k on.
def dropn(k: Nat, rows: +List<Nat>) -> +List<Nat>:
  match k:
    case 0n: rows
    case 1n+p: tailrows(dropn(p, rows))

def rowat_tail(rows: +List<Nat>, +u: Nat) -> {MF.rowat(tailrows(rows), u) == MF.rowat(rows, 1n+u) : Nat}:
  match rows:
    case Nil{}: {==}
    case Con{x, rest}: {==}

# Guarantees: position u of the list from position k on is position k + u of the list.
# Why it matters: the row-list test can be built one position at a time.
law rowat_dropn:
  for k: Nat
  for +rows: +List<Nat>
  for +u: Nat
  {MF.rowat(dropn(k, rows), u) == MF.rowat(rows, Nat.add(k, u)) : Nat}

def rowat_dropn(k, rows, u):
  match k:
    case 0n: {==}
    case 1n+ +p:
      %A.add_succ(p, u) :
        {MF.rowat(tailrows(dropn(p, rows)), u) == MF.rowat(rows, _) : Nat}
      Equal.trans(Nat, MF.rowat(tailrows(dropn(p, rows)), u), MF.rowat(dropn(p, rows), 1n+u), MF.rowat(rows, Nat.add(p, 1n+u)),
        rowat_tail(dropn(p, rows), u), rowat_dropn(p, rows, 1n+u))

# Guarantees: a list whose first entry is the empties of row r, and whose tail passes the row-list test from row r + 1, passes it from row r.
# Why it matters: one step of building the row-list test of `M.normal`.
law rows_ok_step:
  for +p: Nat
  for rows: +List<Nat>
  for +board: M.Board
  for +r: Nat
  for e0: {MF.rowat(rows, 0n) == M.empties(r, board) : Nat}
  for ih: {M.rows_ok(p, tailrows(rows), board, 1n+r) == True{} : Bool}
  {M.rows_ok(1n+p, rows, board, r) == True{} : Bool}

def rows_ok_step(p, rows, board, r, e0, ih):
  match rows:
    case Nil{}:
      and_tt(Nat.is_eq(M.empties(r, board), 10n), M.rows_ok(p, [], board, 1n+r), is_eq_from(M.empties(r, board), 10n, e0), ih)
    case Con{+x, +rest}:
      and_tt(Nat.is_eq(M.empties(r, board), x), M.rows_ok(p, rest, board, 1n+r), is_eq_from(M.empties(r, board), x, e0), ih)

# Guarantees: a board whose row p is not full, and which has no full row below p, has no full row below p + 1.
# Why it matters: one step of building the no-full-row test of `M.normal`.
law no_full_step:
  for +board: M.Board
  for +p: Nat
  for fp: {M.full(p, board) == False{} : Bool}
  for ih: {M.no_full(board, p) == True{} : Bool}
  {M.no_full(board, 1n+p) == True{} : Bool}

def no_full_step(board, p, fp, ih):
  %Equal.sym(Bool, M.full(p, board), False{}, fp) : {Bool.and(Bool.not(_), M.no_full(board, p)) == True{} : Bool}
  ih
