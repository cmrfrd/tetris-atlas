import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/Cells.bend as C
import ../Tetris/History.bend as H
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

def add(+a: Nat, +b: Nat) -> {A.parity(Nat.add(a, b)) == Bool.xor(A.parity(a), A.parity(b)) : Bool}:
  match a:
    case 0n: {==}
    case 1n+p:
      Equal.trans(Bool, Bool.not(A.parity(Nat.add(p, b))), Bool.not(Bool.xor(A.parity(p), A.parity(b))), Bool.xor(Bool.not(A.parity(p)), A.parity(b)),
        Equal.cong(Bool, Bool, value => Bool.not(value), A.parity(Nat.add(p, b)), Bool.xor(A.parity(p), A.parity(b)), add(p, b)), xor_not(A.parity(p), A.parity(b)))

def translate_grid(+x: Nat, +y: Nat, +dx: Nat, +dy: Nat) ->
  {A.parity(Nat.add(Nat.add(x, dx), Nat.add(y, dy))) ==
    Bool.xor(A.parity(Nat.add(x, y)), A.parity(Nat.add(dx, dy))) : Bool}:
  %Equal.sym(Nat, Nat.add(Nat.add(x, dx), Nat.add(y, dy)),
    Nat.add(x, Nat.add(dx, Nat.add(y, dy))), A.add_assoc(x, dx, Nat.add(y, dy))) :
    {A.parity(_) == Bool.xor(A.parity(Nat.add(x, y)), A.parity(Nat.add(dx, dy))) : Bool}
  %Equal.sym(Nat, Nat.add(dx, Nat.add(y, dy)), Nat.add(y, Nat.add(dx, dy)), A.add_swap(dx, y, dy)) :
    {A.parity(Nat.add(x, _)) == Bool.xor(A.parity(Nat.add(x, y)), A.parity(Nat.add(dx, dy))) : Bool}
  %A.add_assoc(x, y, Nat.add(dx, dy)) :
    {A.parity(_) == Bool.xor(A.parity(Nat.add(x, y)), A.parity(Nat.add(dx, dy))) : Bool}
  add(Nat.add(x, y), Nat.add(dx, dy))

def mul_even(+n: Nat, +factor: Nat, +even: {A.parity(factor) == False{} : Bool}) -> {A.parity(Nat.mul(n, factor)) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      Equal.trans(Bool, A.parity(Nat.add(factor, Nat.mul(p, factor))), Bool.xor(A.parity(factor), A.parity(Nat.mul(p, factor))), False{},
        add(factor, Nat.mul(p, factor)),
        Equal.trans(Bool, Bool.xor(A.parity(factor), A.parity(Nat.mul(p, factor))), A.parity(Nat.mul(p, factor)), False{},
          Equal.cong(Bool, Bool, value => Bool.xor(value, A.parity(Nat.mul(p, factor))), A.parity(factor), False{}, even), mul_even(p, factor, even)))

def xor_false(b: Bool) -> {Bool.xor(b, False{}) == b : Bool}:
  match b:
    case False{}: {==}
    case True{}: {==}

def plus_even(+a: Nat, +b: Nat, even: {A.parity(b) == False{} : Bool}) -> {A.parity(Nat.add(a, b)) == A.parity(a) : Bool}:
  Equal.trans(Bool, A.parity(Nat.add(a, b)), Bool.xor(A.parity(a), A.parity(b)), A.parity(a), add(a, b),
    Equal.trans(Bool, Bool.xor(A.parity(a), A.parity(b)), Bool.xor(A.parity(a), False{}), A.parity(a),
      Equal.cong(Bool, Bool, value => Bool.xor(A.parity(a), value), A.parity(b), False{}, even), xor_false(A.parity(a))))

def from_balance(+end: Nat, +lines: Nat, +pieces: Nat,
  balance: {Nat.add(end, Nat.mul(lines, 10n)) == Nat.mul(pieces, 4n) : Nat}) -> {A.parity(end) == False{} : Bool}:
  Equal.trans(Bool, A.parity(end), A.parity(Nat.add(end, Nat.mul(lines, 10n))), False{},
    Equal.sym(Bool, A.parity(Nat.add(end, Nat.mul(lines, 10n))), A.parity(end), plus_even(end, Nat.mul(lines, 10n), mul_even(lines, 10n, {==}))),
    Equal.trans(Bool, A.parity(Nat.add(end, Nat.mul(lines, 10n))), A.parity(Nat.mul(pieces, 4n)), False{},
      Equal.cong(Nat, Bool, value => A.parity(value), Nat.add(end, Nat.mul(lines, 10n)), Nat.mul(pieces, 4n), balance), mul_even(pieces, 4n, {==})))

def unpack(+records: +List<H.PlayRecord>, +end: G.State,
  result: R.BoardValid(R.state_board(end)) &
    {Nat.add(C.total(R.state_board(end)), Nat.mul(H.cleared(records), 10n)) == Nat.mul(H.plays(records), 4n) : Nat}) ->
  {A.parity(C.total(R.state_board(end))) == False{} : Bool}:
  match result:
    case (valid, balance): from_balance(C.total(R.state_board(end)), H.cleared(records), H.plays(records), balance)

def new_game(+records: +List<H.PlayRecord>, +end: G.State, history: H.GameHistory(records, G.init(), end)) ->
  {A.parity(C.total(R.state_board(end))) == False{} : Bool}:
  unpack(records, end, GameHistory.result(records, G.init(), end, ({==}, {==}), history))
