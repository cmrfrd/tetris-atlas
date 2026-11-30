import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./RunCodecRoofCount.bend as Check

def key() -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, 85n}

def sample(last: U32) -> Game.Board:
  Game.Board{824278, 607309, 210933, 142843, 547125, 275546, 313213, 621688, 392811, last}

def bits(rows: Nat, +column: U32, tail: +List<Bool>) -> +List<Bool>:
  match rows:
    case 0n: tail
    case 1n++k: Con{Cells.cell(column, k), bits(k, column, tail)}

def flatten(columns: +List<U32>) -> +List<Bool>:
  match columns:
    case Nil{}: []
    case Con{head, tail}: bits(20n, head, flatten(tail))

def front(columns: Nat, last: U32) -> +List<Bool>:
  List.take(&2, Bool, flatten(Cells.columns(sample(last))), Nat.mul(20n, columns))

def show(receipt: Upper.Receipt) -> String:
  match receipt:
    case Upper.Exact{mass}: Digits.show(mass)
    case Upper.Deferred{}: "deferred"
    case Upper.Unsupported{}: "unsupported"

def eligible(+last: U32, +cap: Nat) -> Bool:
  +board = sample(last)
  Bool.and(U32.is_le(65536, last), Bool.and(Catalog.accepts_stats(10n, cap, Catalog.measure(Cells.columns(board))), Roof.excluded(board)))

# A direct full-board comparison for a prefix of nine complete columns.
def tally(left: Nat, +remaining: Nat, total: Nat) -> Nat:
  match left:
    case 0n: total
    case 1n++k:
      +column = U32.from_nat(Nat.add(remaining, k))
      tally(k, remaining, Check.add_if(eligible(column, 85n), total))

def compare(+zero: Nat, +one: Nat) -> IO(Unit):
  +nine = front(9n, 89983)
  +zero_prefix = List.take(&2, Bool, flatten(Cells.columns(sample(89983))), 181n)
  +one_prefix = List.take(&2, Bool, flatten(Cells.columns(sample(614271))), 181n)
  do IO<Unit>:
    Check.check("nine_columns", show(Upper.count(key(), nine, 240n)), Nat.show(Nat.add(zero, one)))
    Check.check("prefix_zero", show(Upper.count(key(), zero_prefix, 112n)), Nat.show(zero))
    Check.check("prefix_one", show(Upper.count(key(), one_prefix, 128n)), Nat.show(one))
    Check.check("full_word", show(Upper.count(key(), front(10n, 89983), 1n)), "1")
    Check.check("short_column", show(Upper.count(key(), front(10n, 0), 0n)), "0")
    Check.check("budget", show(Upper.count(key(), nine, 239n)), "deferred")
    Check.check("root_budget", show(Upper.count(key(), [], 1000000n)), "deferred")

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{_, Con{"eight", Nil{}}}:
      IO.print(show(Upper.count(key(), front(8n, 89983), 57600n)))
    case Con{_, Con{"direct", Nil{}}}:
      compare(tally(458752n, 65536n, 0n), tally(524288n, 524288n, 0n))
    case _:
      compare(155289n, 168313n)

def main() -> IO(Unit):
  IO.bind(List<String>, Unit, IO.args(), args => dispatch(args))
