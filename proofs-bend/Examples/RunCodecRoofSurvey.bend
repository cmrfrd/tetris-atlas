# Deterministic survey of 20-row structural catalogs near a bit-width threshold.
# The roof comparison is an experiment. Predecessor absence for a whole roof
# class still requires a proof that changing its lower rows preserves the scan.
import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecReachability.bend as Reach
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRowSweepWide.bend as Wide
import ../Tetris/Game.bend as Game
import ../Tetris/Occupancy.bend as Occupancy
import ../Tetris/Placement.bend as Placement

type Counts is Data:
  Counts{admitted: Nat, no_parent: Nat, tall: Nat, tall_no_parent: Nat, changed: Nat, excluded: Nat, false_exclusions: Nat}

def next_seed(+seed: U32) -> U32:
  +left = U32.xor(seed, U32.shln(seed, 13n))
  +right = U32.xor(left, U32.shrn(left, 17n))
  U32.xor(right, U32.shln(right, 5n))

def draw(+seed: U32) -> Game.Board & U32:
  +a = next_seed(seed)
  +b = next_seed(a)
  +c = next_seed(b)
  +d = next_seed(c)
  +e = next_seed(d)
  +f = next_seed(e)
  +g = next_seed(f)
  +h = next_seed(g)
  +i = next_seed(h)
  +j = next_seed(i)
  (Placement.mask_board(Game.Board{a, b, c, d, e, f, g, h, i, j}, 1048575), j)

def tall_columns(columns: +List<U32>) -> Bool:
  match columns:
    case Nil{}: True{}
    case Con{head, rest}: Bool.and(U32.is_ne(U32.shrn(head, 15n), 0), tall_columns(rest))

def roof(board: Game.Board) -> Game.Board:
  +top = Placement.mask_board(board, U32.not(2047))
  Placement.or_board(top, Game.Board{2047, 0, 0, 0, 0, 0, 0, 0, 0, 0})

def flag(bit: Bool) -> Nat:
  match bit:
    case False{}: 0n
    case True{}: 1n

def different(a: Bool, b: Bool) -> Bool:
  match a b:
    case False{} False{}: False{}
    case True{} True{}: False{}
    case _ _: True{}

def update(+board: Game.Board, +miss: Bool, tall: Bool, counts: Counts) -> Counts:
  match tall counts:
    case False{} Counts{seen, absent, high, missed_high, changed, excluded, false_exclusions}:
      +reject = Roof.excluded(board)
      Counts{1n+seen, Nat.add(absent, flag(miss)), high, missed_high, changed,
        Nat.add(excluded, flag(reject)), Nat.add(false_exclusions, flag(Bool.and(reject, Bool.not(miss))))}
    case True{} Counts{seen, absent, high, missed_high, changed, excluded, false_exclusions}:
      +reject = Roof.excluded(board)
      changed_roof = different(miss, Bool.not(Reach.scan(20n, roof(board), Game.pieces())))
      Counts{1n+seen, Nat.add(absent, flag(miss)), 1n+high, Nat.add(missed_high, flag(miss)), Nat.add(changed, flag(changed_roof)),
        Nat.add(excluded, flag(reject)), Nat.add(false_exclusions, flag(Bool.and(reject, Bool.not(miss))))}

def measure(+board: Game.Board, admitted: Bool, counts: Counts) -> Counts:
  match admitted:
    case False{}: counts
    case True{}: update(board, Bool.not(Reach.scan(20n, board, Game.pieces())), tall_columns(Cells.columns(board)), counts)

def scan_draw(+holes: Nat, counts: Counts, draw: Game.Board & U32, next: U32 -> Counts -> Counts) -> Counts:
  (+board, seed) = draw
  next(seed, measure(board, Bool.and(U32.is_ne(Occupancy.rows(board), 0),
    Catalog.accepts_stats(10n, holes, Catalog.measure(Cells.columns(board)))), counts))

def scan(left: Nat, +seed: U32, +holes: Nat, counts: Counts) -> Counts:
  match left:
    case 0n: counts
    case 1n+k: scan_draw(holes, counts, draw(seed), s => c => scan(k, s, holes, c))

def emit(holes: Nat, capacity: Digits.Number, counts: Counts) -> IO(Unit):
  match counts:
    case Counts{seen, absent, high, missed_high, changed, excluded, 0n}:
      IO.print(String.concat([Nat.show(holes), ",", Digits.show(capacity), ",", Nat.show(seen), ",", Nat.show(absent),
        ",", Nat.show(high), ",", Nat.show(missed_high), ",", Nat.show(changed), ",", Nat.show(excluded), ",0"]))
    case Counts{seen, absent, high, missed_high, changed, excluded, 1n+k}:
      IO.die(Unit, 1, "Local filter rejected a board with a replayable predecessor")

def run(+holes: Nat, seed: U32, plan: Maybe<&2, Wide.Codec<Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, holes}>>) -> IO(Unit):
  match plan:
    case None{}: IO.die(Unit, 1, "invalid key")
    case Some{compiled}:
      emit(holes, Wide.capacity(Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, holes}, compiled),
        scan(1024n, seed, holes, Counts{0n, 0n, 0n, 0n, 0n, 0n, 0n}))

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print("holes,capacity,admitted,no_parent,all_columns_height_16,tall_no_parent,roof_result_changed,local_exclusions,false_exclusions")
    run(85n, 1407677004, Wide.compile(Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, 85n}))
    run(90n, 1407677005, Wide.compile(Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, 90n}))
