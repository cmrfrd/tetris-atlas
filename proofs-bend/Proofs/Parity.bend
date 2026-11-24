import Base
import ../Tetris/Game.bend as G
import ../Rules/State.bend as R
import ../Rules/Cells.bend as C
import ../Rules/History.bend as H
import ../Rules/Arithmetic.bend as M
import ./GameHistory.bend as GameHistory
import ./Arithmetic.bend as A

def not_not(b: Bool) -> {Bool.not(Bool.not(b)) == b : Bool}:
  match b:
    case False{}: {==}
    case True{}: {==}

def xor_not(+a: Bool, +b: Bool) -> {Bool.not(Bool.xor(a, b)) == Bool.xor(Bool.not(a), b) : Bool}:
  match a:
    case False{}: {==}
    case True{}: not_not(b)

def add(+a: Nat, +b: Nat) -> {M.parity(Nat.add(a, b)) == Bool.xor(M.parity(a), M.parity(b)) : Bool}:
  match a:
    case 0n: {==}
    case 1n+p:
      Equal.trans(Bool, Bool.not(M.parity(Nat.add(p, b))), Bool.not(Bool.xor(M.parity(p), M.parity(b))), Bool.xor(Bool.not(M.parity(p)), M.parity(b)),
        Equal.cong(Bool, Bool, value => Bool.not(value), M.parity(Nat.add(p, b)), Bool.xor(M.parity(p), M.parity(b)), add(p, b)), xor_not(M.parity(p), M.parity(b)))

def translate_grid(+x: Nat, +y: Nat, +dx: Nat, +dy: Nat) ->
  {M.parity(Nat.add(Nat.add(x, dx), Nat.add(y, dy))) ==
    Bool.xor(M.parity(Nat.add(x, y)), M.parity(Nat.add(dx, dy))) : Bool}:
  %Equal.sym(Nat, Nat.add(Nat.add(x, dx), Nat.add(y, dy)),
    Nat.add(x, Nat.add(dx, Nat.add(y, dy))), A.add_assoc(x, dx, Nat.add(y, dy))) :
    {M.parity(_) == Bool.xor(M.parity(Nat.add(x, y)), M.parity(Nat.add(dx, dy))) : Bool}
  %Equal.sym(Nat, Nat.add(dx, Nat.add(y, dy)), Nat.add(y, Nat.add(dx, dy)), A.add_swap(dx, y, dy)) :
    {M.parity(Nat.add(x, _)) == Bool.xor(M.parity(Nat.add(x, y)), M.parity(Nat.add(dx, dy))) : Bool}
  %A.add_assoc(x, y, Nat.add(dx, dy)) :
    {M.parity(_) == Bool.xor(M.parity(Nat.add(x, y)), M.parity(Nat.add(dx, dy))) : Bool}
  add(Nat.add(x, y), Nat.add(dx, dy))

def mul_even(+n: Nat, +factor: Nat, +even: {M.parity(factor) == False{} : Bool}) -> {M.parity(Nat.mul(n, factor)) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      Equal.trans(Bool, M.parity(Nat.add(factor, Nat.mul(p, factor))), Bool.xor(M.parity(factor), M.parity(Nat.mul(p, factor))), False{},
        add(factor, Nat.mul(p, factor)),
        Equal.trans(Bool, Bool.xor(M.parity(factor), M.parity(Nat.mul(p, factor))), M.parity(Nat.mul(p, factor)), False{},
          Equal.cong(Bool, Bool, value => Bool.xor(value, M.parity(Nat.mul(p, factor))), M.parity(factor), False{}, even), mul_even(p, factor, even)))

def xor_false(b: Bool) -> {Bool.xor(b, False{}) == b : Bool}:
  match b:
    case False{}: {==}
    case True{}: {==}

def plus_even(+a: Nat, +b: Nat, even: {M.parity(b) == False{} : Bool}) -> {M.parity(Nat.add(a, b)) == M.parity(a) : Bool}:
  Equal.trans(Bool, M.parity(Nat.add(a, b)), Bool.xor(M.parity(a), M.parity(b)), M.parity(a), add(a, b),
    Equal.trans(Bool, Bool.xor(M.parity(a), M.parity(b)), Bool.xor(M.parity(a), False{}), M.parity(a),
      Equal.cong(Bool, Bool, value => Bool.xor(M.parity(a), value), M.parity(b), False{}, even), xor_false(M.parity(a))))

def from_balance(+end: Nat, +lines: Nat, +pieces: Nat,
  balance: {Nat.add(end, Nat.mul(lines, 10n)) == Nat.mul(pieces, 4n) : Nat}) -> {M.parity(end) == False{} : Bool}:
  Equal.trans(Bool, M.parity(end), M.parity(Nat.add(end, Nat.mul(lines, 10n))), False{},
    Equal.sym(Bool, M.parity(Nat.add(end, Nat.mul(lines, 10n))), M.parity(end), plus_even(end, Nat.mul(lines, 10n), mul_even(lines, 10n, {==}))),
    Equal.trans(Bool, M.parity(Nat.add(end, Nat.mul(lines, 10n))), M.parity(Nat.mul(pieces, 4n)), False{},
      Equal.cong(Nat, Bool, value => M.parity(value), Nat.add(end, Nat.mul(lines, 10n)), Nat.mul(pieces, 4n), balance), mul_even(pieces, 4n, {==})))

def unpack(+records: +List<H.PlayRecord>, +end: G.State,
  result: R.BoardValid(R.state_board(end)) &
    {Nat.add(C.total(R.state_board(end)), Nat.mul(H.cleared(records), 10n)) == Nat.mul(H.plays(records), 4n) : Nat}) ->
  {M.parity(C.total(R.state_board(end))) == False{} : Bool}:
  match result:
    case (valid, balance): from_balance(C.total(R.state_board(end)), H.cleared(records), H.plays(records), balance)

def new_game(+records: +List<H.PlayRecord>, +end: G.State, history: H.GameHistory(records, G.init(), end)) ->
  {M.parity(C.total(R.state_board(end))) == False{} : Bool}:
  unpack(records, end, GameHistory.result(records, G.init(), end, ({==}, {==}), history))
