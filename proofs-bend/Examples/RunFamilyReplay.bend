# Native checker for a family file written by RunFamilySearch prune.
#
#   family-replay FAMILY [BEAM [BUDGET [WIDTH [LIMIT]]]]
#
# FAMILY: one board per line as ten decimal column words (bit 0 is the
# floor); lines starting with '#' are ignored. BEAM bounds the proposal
# search only (0 = every placement, the default) and BUDGET bounds its memo
# misses per board. WIDTH boards are checked in parallel per batch. LIMIT,
# when given and nonzero, checks only that many boards (a smoke test): the
# family then counts as unconfirmed because some boards were not checked.
#
# For every board b the checker proposes a policy and then follows it
# through all 5040 draw orders of the next bag with Game.draw and
# Game.play, requiring every exhausted bag to land in the family. The same
# is done from Game.init(). It prints VERIFIED_CLOSED_FAMILY_WITH_ENTRY only
# when the family is nonempty, every board is confirmed and entry is
# confirmed. An unconfirmed board is not a loss.

import Base
import ../Tetris/Game.bend as G
import ../Tetris/FamilyReplay.bend as R

type Tally is Data:
  Tally{boards: Nat, confirmed: Nat, orders: Nat, nodes: Nat, misses: +List<G.Board>}

def join_u32(head: Maybe<&2, U32>, tail: Maybe<&2, +List<U32>>) -> Maybe<&2, +List<U32>>:
  match head tail:
    case Some{x} Some{xs}: Some{Con{x, xs}}
    case _ _: None{}

def u32s(fields: +List<String>) -> Maybe<&2, +List<U32>>:
  match fields:
    case Nil{}: Some{[]}
    case Con{field, rest}: join_u32(U32.read(field), u32s(rest))

def board_of(values: Maybe<&2, +List<U32>>) -> Maybe<&2, G.Board>:
  match values:
    case Some{[a, b, c, d, e, f, g, h, i, j]}: Some{G.Board{a, b, c, d, e, f, g, h, i, j}}
    case _: None{}

def take_board(parsed: Maybe<&2, G.Board>, +line: String, tree: R.Tree) -> IO(R.Tree):
  match parsed:
    case Some{+board}: IO.pure(R.Tree, R.add(tree, board))
    case None{}: IO.die(R.Tree, 2, "unreadable family row: " ++ line)

def row_if(skip: Bool, +line: String, tree: R.Tree) -> IO(R.Tree):
  match skip:
    case True{}: IO.pure(R.Tree, tree)
    case False{}: take_board(board_of(u32s(String.split(String.trim(line), ' '))), line, tree)

def row(+line: String, tree: R.Tree) -> IO(R.Tree):
  row_if(Bool.or(String.is_empty(String.trim(line)), String.starts_with(line, "#")), line, tree)

def ended(eof: Bool, file: File, +line: String, tree: R.Tree, next: File -> R.Tree -> IO(R.Tree)) -> IO(R.Tree):
  match eof:
    case True{}:
      do IO<R.Tree>:
        Unit <- File.close(file)
        return tree
    case False{}:
      do IO<R.Tree>:
        grown : R.Tree <- row(line, tree)
        next(file, grown)

def line_read(result: File & Result<&1, &1, U32 & String, String>, tree: R.Tree,
  next: File -> R.Tree -> IO(R.Tree)) -> IO(R.Tree):
  (file, contents) = result
  do IO<R.Tree>:
    +line : String <- IO.pass(String, contents)
    ended(String.is_empty(line), file, line, tree, next)

def read_rows(fuel: Nat, file: File, tree: R.Tree) -> IO(R.Tree):
  match fuel:
    case 0n: IO.die(R.Tree, 2, "family file has too many rows")
    case 1n+more:
      do IO<R.Tree>:
        result : File & Result<&1, &1, U32 & String, String> <- File.read_line(file, 1024)
        line_read(result, tree, f => t => read_rows(more, f, t))

def load(path: String) -> IO(R.Tree):
  do IO<R.Tree>:
    file : File <- IO.try(File, File.open(path, "r"))
    read_rows(Nat.mul(Nat.mul(1000n, 1000n), 64n), file, R.Leaf{})

def board_text(board: G.Board) -> String:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  String.join([U32.show(a), U32.show(b), U32.show(c), U32.show(d), U32.show(e),
    U32.show(f), U32.show(g), U32.show(h), U32.show(i), U32.show(j)], " ")

def bit(value: Bool) -> Nat:
  match value:
    case True{}: 1n
    case False{}: 0n

def missed(ok: Bool, board: G.Board, misses: +List<G.Board>) -> +List<G.Board>:
  match ok:
    case True{}: misses
    case False{}: Con{board, misses}

def counted(tally: Tally, +board: G.Board, check: R.Check) -> Tally:
  Tally{boards, confirmed, orders, nodes, misses} = tally
  R.Check{proposed, +replayed, +more, +used} = check
  +ok = R.confirmed(R.Check{proposed, replayed, more, used})
  Tally{1n+boards, Nat.add(confirmed, bit(ok)), Nat.add(orders, U32.to_nat(more)), Nat.add(nodes, U32.to_nat(used)),
    missed(ok, board, misses)}

def count_all(boards: +List<G.Board>, checks: +List<R.Check>, tally: Tally) -> Tally:
  match boards checks:
    case Con{board, rest} Con{check, more}: count_all(rest, more, counted(tally, board, check))
    case _ _: tally

def tally_text(tally: Tally) -> String:
  Tally{+boards, +confirmed, orders, nodes, misses} = tally
  "boards=" ++ Nat.show(boards) ++ " confirmed=" ++ Nat.show(confirmed) ++ " unconfirmed=" ++
    Nat.show(Nat.sub(boards, confirmed)) ++ " orders=" ++ Nat.show(orders) ++ " proposal_nodes=" ++ Nat.show(nodes)

def batch(+family: R.Tree, +beam: Nat, +budget: U32, +width: Nat, +boards: +List<G.Board>, tally: Tally) -> Tally:
  +now = List.take(&2, G.Board, boards, width)
  count_all(now, R.check_all(family, beam, budget, now), tally)

def sweep(fuel: Nat, +family: R.Tree, +beam: Nat, +budget: U32, +width: Nat, +boards: +List<G.Board>,
  +tally: Tally) -> IO(Tally):
  match fuel boards:
    case _ Nil{}: IO.pure(Tally, tally)
    case 0n _: IO.pure(Tally, tally)
    case 1n+more _:
      +next = batch(family, beam, budget, width, boards, tally)
      do IO<Tally>:
        IO.print_err("progress " ++ tally_text(next))
        sweep(more, family, beam, budget, width, List.drop(&2, G.Board, boards, width), next)

def show_misses(fuel: Nat, misses: +List<G.Board>) -> IO(Unit):
  match fuel misses:
    case 0n _: IO.pure(Unit, Unit{})
    case _ Nil{}: IO.pure(Unit, Unit{})
    case 1n+more Con{board, rest}:
      do IO<Unit>:
        IO.print("UNCONFIRMED " ++ board_text(board))
        show_misses(more, rest)

def yes(value: Bool) -> String:
  match value:
    case True{}: "CONFIRMED"
    case False{}: "UNCONFIRMED"

def final_text(ok: Bool, +boards: Nat) -> String:
  match ok:
    case True{}: "VERIFIED_CLOSED_FAMILY_WITH_ENTRY size=" ++ Nat.show(boards)
    case False{}: "NOT_VERIFIED size=" ++ Nat.show(boards)

def verdict(+size: Nat, +tally: Tally, entry: R.Check) -> IO(Unit):
  Tally{+boards, +confirmed, orders, nodes, misses} = tally
  R.Check{proposed, replayed, +eorders, enodes} = entry
  +entered = R.confirmed(R.Check{proposed, replayed, eorders, enodes})
  +closed = Bool.and(Nat.is_lt(0n, size), Bool.and(Nat.is_eq(boards, size), Nat.is_eq(boards, confirmed)))
  do IO<Unit>:
    show_misses(5n, misses)
    IO.print("REPLAY " ++ tally_text(tally))
    IO.print("REPLAY closed=" ++ yes(closed) ++ " entry=" ++ yes(entered) ++ " entry_orders=" ++ U32.show(eorders))
    IO.print(final_text(Bool.and(closed, entered), size))

def limited(limit: Nat, +boards: +List<G.Board>) -> +List<G.Board>:
  match limit:
    case 0n: boards
    case 1n+more: List.take(&2, G.Board, boards, 1n+more)

def replay(path: String, +beam: Nat, +budget: U32, +width: Nat, limit: Nat) -> IO(Unit):
  do IO<Unit>:
    +family : R.Tree <- load(path)
    +boards : +List<G.Board> = limited(limit, R.boards(family, []))
    IO.print_err("Bend family replay boards=" ++ Nat.show(R.size(family)) ++ " beam=" ++ Nat.show(beam) ++
      " budget=" ++ U32.show(budget) ++ " width=" ++ Nat.show(width))
    tally : Tally <- sweep(1n+List.length(&2, G.Board, boards), family, beam, budget, width, boards, Tally{0n, 0n, 0n, 0n, []})
    verdict(R.size(family), tally, R.entry(family, beam, budget))

def parsed(path: String, beam: Maybe<&2, Nat>, budget: Maybe<&2, U32>, width: Maybe<&2, Nat>, limit: Maybe<&2, Nat>) -> IO(Unit):
  match beam budget width limit:
    case Some{b} Some{g} Some{1n+w} Some{l}: replay(path, b, g, 1n+w, l)
    case _ _ _ _: IO.die(Unit, 2, "expected numeric BEAM, BUDGET, LIMIT and positive WIDTH")

def dispatch(args: +List<String>) -> IO(Unit):
  match args:
    case [exe, path]: parsed(path, Some{0n}, Some{4000000}, Some{3n}, Some{0n})
    case [exe, path, beam]: parsed(path, Nat.read(beam), Some{4000000}, Some{3n}, Some{0n})
    case [exe, path, beam, budget]: parsed(path, Nat.read(beam), U32.read(budget), Some{3n}, Some{0n})
    case [exe, path, beam, budget, width]: parsed(path, Nat.read(beam), U32.read(budget), Nat.read(width), Some{0n})
    case [exe, path, beam, budget, width, limit]:
      parsed(path, Nat.read(beam), U32.read(budget), Nat.read(width), Nat.read(limit))
    case _: IO.die(Unit, 2, "usage: family-replay FAMILY [BEAM [BUDGET [WIDTH [LIMIT]]]]")

def copy(args: List<String>) -> +List<String>:
  match args:
    case Nil{}: []
    case Con{head, tail}: Con{head, copy(tail)}

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(copy(args))
