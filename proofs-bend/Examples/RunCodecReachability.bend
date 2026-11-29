import Base
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweepWide.bend as Wide
import ../Tetris/CodecMemo.bend as Memo
import ../Tetris/CodecReachability.bend as Reach
import ../Tetris/Equality.bend as E
import ../Tetris/Game.bend as G
import ./RunCodecMemo.bend as Probe
import ./CodecArithmetic.bend as Compare
import ./CodecReachability.bend as Control

def board(columns: +List<U32>) -> Maybe<&2, G.Board>:
  match columns:
    case [j, i, h, g, f, e, d, c, b, a]: Some{G.Board{a, b, c, d, e, f, g, h, i, j}}
    case _: None{}

def word_board(word: Word(40n)) -> Maybe<&2, G.Board>:
  board(Catalog.columns(10n, 4n, C.collect(40n, [], word)))

def decode_board(result: Maybe<&2, Word(40n)>) -> Maybe<&2, G.Board>:
  match result:
    case None{}: None{}
    case Some{word}: word_board(word)

def missing(full_parent: Bool) -> String:
  match full_parent:
    case True{}: "no-parent-cap4"
    case False{}: "no-parent-cap20"

def category(target: G.Board, capped_parent: Bool) -> String:
  match capped_parent:
    case True{}: "parent-found"
    case False{}: missing(Reach.scan(20n, target, G.pieces()))

def classify(+target: G.Board, empty: Bool) -> String:
  match empty:
    case True{}: "empty"
    case False{}: category(target, Reach.scan(4n, target, G.pieces()))

def row(+id: Nat, decoded: Maybe<&2, G.Board>) -> IO(Unit):
  match decoded:
    case None{}: IO.die(Unit, 1, "Invalid sample ID or board geometry")
    case Some{+target}:
      IO.print(String.concat([Nat.show(id), ",", classify(target, E.board_same(target, G.empty()))]))

# Highest multiple of the capacity below 2^32. Reject the excess to avoid modulo bias.
def take_sample(count: Nat, +table: C.Table<40n>, +word: U32, accepted: Bool, next: Nat -> IO(Unit)) -> IO(Unit):
  match accepted:
    case False{}: next(count)
    case True{}:
      +id = Nat.mod(U32.to_nat(word), 396487310n)
      do IO<Unit>:
        row(id, decode_board(C.select(40n, table, id)))
        next(Nat.sub(count, 1n))

def sample(fuel: Nat, +count: Nat, +table: C.Table<40n>) -> IO(Unit):
  match fuel count:
    case _ 0n: IO.pure(Unit, Unit{})
    case 0n _: IO.die(Unit, 1, "Sample draw budget exhausted")
    case 1n+left 1n++rest:
      do IO<Unit>:
        +word : U32 <- IO.try(U32, IO.random_u32())
        take_sample(1n+rest, table, word, U32.is_lt(word, 3964873100), n => sample(left, n, table))

def start(+table: C.Table<40n>, count: Nat, capacity_ok: Bool) -> IO(Unit):
  match capacity_ok:
    case False{}: IO.die(Unit, 1, "Unexpected codec capacity")
    case True{}:
      do IO<Unit>:
        IO.print("id,result")
        sample(8192n, count, table)

def measure(+table: C.Table<40n>, count: Nat) -> IO(Unit):
  start(table, count, Nat.is_eq(C.count(40n, table), 396487310n))

def control_word() -> Word(40n):
  separated = {WCon{True{}, WCon{False{}, WCon{False{}, WCon{True{}, Word.zero(28n)}}}} : Word(32n)}
  gap = {WCon{False{}, WCon{False{}, WCon{False{}, WCon{False{}, separated}}}} : Word(36n)}
  WCon{True{}, WCon{True{}, WCon{True{}, WCon{True{}, gap}}}}

def control_result(cap4: Bool, cap20: Bool, positive: Bool, id: Maybe<&2, Nat>) -> IO(Unit):
  match cap4 cap20 positive id:
    case False{} True{} True{} Some{rank}:
      IO.print(String.append("four-row exclusion control ID ", Nat.show(rank)))
    case _ _ _ _: IO.die(Unit, 1, "Reachability controls failed")

def control_board(+target: G.Board, correct: Bool) -> IO(Unit):
  match correct:
    case False{}: IO.die(Unit, 1, "Codec column order disagrees with the control")
    case True{}:
      control_result(Reach.scan(4n, target, G.pieces()), Reach.scan(20n, target, G.pieces()),
        Reach.scan(4n, G.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, G.pieces()),
        C.rank(40n, Memo.build(Probe.fixture(2n)), control_word()))

def controls(decoded: Maybe<&2, G.Board>) -> IO(Unit):
  match decoded:
    case None{}: IO.die(Unit, 1, "Invalid control geometry")
    case Some{+target}: control_board(target, E.board_same(target, Control.gapped_target()))

def record_full_id(id: Digits.Number, decoded: Bool, parent: Bool) -> IO(Unit):
  match decoded parent:
    case True{} False{}:
      IO.print(String.append("full-height predecessor exclusion control ID ", Digits.show(id)))
    case _ _: IO.die(Unit, 1, "Full-height control failed")

def full_id(plan: Wide.Codec<Control.full_key()>, ranked: Maybe<&2, Digits.Number>) -> IO(Unit):
  match ranked:
    case None{}: IO.die(Unit, 1, "Full-height control is missing from the codec")
    case Some{+id}:
      record_full_id(id, Compare.same_word(200n, Some{Control.full_word()}, Wide.decode(Control.full_key(), plan, id)),
        Reach.scan(20n, Control.full_target(), G.pieces()))

def full_control(plan: Maybe<&2, Wide.Codec<Control.full_key()>>) -> IO(Unit):
  match plan:
    case None{}: IO.die(Unit, 1, "Full-height control codec did not compile")
    case Some{+prepared}: full_id(prepared, Wide.encode(Control.full_key(), prepared, Control.full_word()))

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{"full-control", rest}}: full_control(Wide.compile(Control.full_key()))
    case Con{exe, Con{"controls", rest}}: controls(word_board(control_word()))
    case Con{exe, Con{"smoke", rest}}: measure(Memo.build(Probe.fixture(2n)), 64n)
    case _: measure(Memo.build(Probe.fixture(2n)), 4096n)

def main() -> IO(Unit):
  IO.bind(List<String>, Unit, IO.args(), args => dispatch(args))
