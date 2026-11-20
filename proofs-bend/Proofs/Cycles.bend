import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C
import ../Rules/State.bend as R
import ../Rules/History.bend as H
import ../Rules/Arithmetic.bend as M
import ./GameHistory.bend as GameHistory
import ./Arithmetic.bend as A

def predecessor(n: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p: p

def cancel_left(+a: Nat, +b: Nat, +c: Nat, eq: {Nat.add(a, b) == Nat.add(a, c) : Nat}) -> {b == c : Nat}:
  match a:
    case 0n: eq
    case 1n+p:
      cancel_left(p, b, c, Equal.cong(Nat, Nat, value => predecessor(value), 1n+Nat.add(p, b), 1n+Nat.add(p, c), eq))

def mul_assoc(+a: Nat, +b: Nat, +c: Nat) -> {Nat.mul(Nat.mul(a, b), c) == Nat.mul(a, Nat.mul(b, c)) : Nat}:
  match a:
    case 0n: {==}
    case 1n+p:
      Equal.trans(Nat, Nat.mul(Nat.add(b, Nat.mul(p, b)), c), Nat.add(Nat.mul(b, c), Nat.mul(Nat.mul(p, b), c)),
        Nat.add(Nat.mul(b, c), Nat.mul(p, Nat.mul(b, c))), GameHistory.mul_add(b, Nat.mul(p, b), c),
        Equal.cong(Nat, Nat, value => Nat.add(Nat.mul(b, c), value), Nat.mul(Nat.mul(p, b), c), Nat.mul(p, Nat.mul(b, c)), mul_assoc(p, b, c)))

def cancel_cells(+before: Nat, +after: Nat, +lines: Nat, +pieces: Nat,
  same: {after == before : Nat}, balance: {Nat.add(after, Nat.mul(lines, 10n)) == Nat.add(before, Nat.mul(pieces, 4n)) : Nat}) ->
  {Nat.mul(lines, 10n) == Nat.mul(pieces, 4n) : Nat}:
  cancel_left(before, Nat.mul(lines, 10n), Nat.mul(pieces, 4n),
    Equal.trans(Nat, Nat.add(before, Nat.mul(lines, 10n)), Nat.add(after, Nat.mul(lines, 10n)), Nat.add(before, Nat.mul(pieces, 4n)),
      Equal.cong(Nat, Nat, value => Nat.add(value, Nat.mul(lines, 10n)), before, after, Equal.sym(Nat, after, before, same)), balance))

def ten_zero(n: Nat) -> {M.mod_five(Nat.mul(n, 10n)) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p: ten_zero(p)

def factor_coprime(+bags: Nat, zero: {M.mod_five(Nat.mul(bags, 28n)) == 0n : Nat}) -> {M.mod_five(bags) == 0n : Nat}:
  match bags:
    case 0n: {==}
    case 1n: Empty.absurd({M.mod_five(1n) == 0n : Nat}, A.false_true(Equal.cong(Nat, Bool, value => Nat.is_eq(value, 0n), 3n, 0n, zero)))
    case 2n: Empty.absurd({M.mod_five(2n) == 0n : Nat}, A.false_true(Equal.cong(Nat, Bool, value => Nat.is_eq(value, 0n), 1n, 0n, zero)))
    case 3n: Empty.absurd({M.mod_five(3n) == 0n : Nat}, A.false_true(Equal.cong(Nat, Bool, value => Nat.is_eq(value, 0n), 4n, 0n, zero)))
    case 4n: Empty.absurd({M.mod_five(4n) == 0n : Nat}, A.false_true(Equal.cong(Nat, Bool, value => Nat.is_eq(value, 0n), 2n, 0n, zero)))
    case 5n+p: factor_coprime(p, zero)

def bag_constraint(+lines: Nat, +bags: Nat, equation: {Nat.mul(lines, 10n) == Nat.mul(Nat.mul(bags, 7n), 4n) : Nat}) ->
  {M.mod_five(bags) == 0n : Nat}:
  factor_coprime(bags, Equal.trans(Nat, M.mod_five(Nat.mul(bags, 28n)), M.mod_five(Nat.mul(lines, 10n)), 0n,
    Equal.cong(Nat, Nat, value => M.mod_five(value), Nat.mul(bags, 28n), Nat.mul(lines, 10n),
      Equal.sym(Nat, Nat.mul(lines, 10n), Nat.mul(bags, 28n),
        Equal.trans(Nat, Nat.mul(lines, 10n), Nat.mul(Nat.mul(bags, 7n), 4n), Nat.mul(bags, 28n), equation, mul_assoc(bags, 7n, 4n)))), ten_zero(lines)))

def unpack(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State, +bags: Nat,
  same: {R.state_board(end) == R.state_board(start) : G.Board}, pieces: {H.plays(records) == Nat.mul(bags, 7n) : Nat},
  result: R.BoardValid(R.state_board(end)) &
    {Nat.add(C.total(R.state_board(end)), Nat.mul(H.cleared(records), 10n)) ==
      Nat.add(C.total(R.state_board(start)), Nat.mul(H.plays(records), 4n)) : Nat}) -> {M.mod_five(bags) == 0n : Nat}:
  match result:
    case (valid, balance):
      bag_constraint(H.cleared(records), bags,
        Equal.trans(Nat, Nat.mul(H.cleared(records), 10n), Nat.mul(H.plays(records), 4n), Nat.mul(Nat.mul(bags, 7n), 4n),
          cancel_cells(C.total(R.state_board(start)), C.total(R.state_board(end)), H.cleared(records), H.plays(records),
            Equal.cong(G.Board, Nat, value => C.total(value), R.state_board(end), R.state_board(start), same), balance),
          Equal.cong(Nat, Nat, value => Nat.mul(value, 4n), H.plays(records), Nat.mul(bags, 7n), pieces)))

def actual(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State, +bags: Nat,
  initial: R.BoardValid(R.state_board(start)), history: H.GameHistory(records, start, end),
  same: {R.state_board(end) == R.state_board(start) : G.Board}, pieces: {H.plays(records) == Nat.mul(bags, 7n) : Nat}) ->
  {M.mod_five(bags) == 0n : Nat}:
  unpack(records, start, end, bags, same, pieces, GameHistory.result(records, start, end, initial, history))
