import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/Invariant.bend as Inv
import ./BoundaryFamily.bend as Family
import ./Invariant.bend as Filter
import ./ReturnBranches.bend as Branches
import ./Policy.bend as Logic
import ./Arithmetic.bend as A

# 08. Online policies and entry
#
# Constructive alternative for any candidate predicate. A negative result
# only rules out this particular one-bag target.
def FailedReturn(~mem: G.Board -> Bool) -> Type:
  Exists(G.Board, b => {mem(b) == True{} : Bool} &
    {F.wins(~F.every_move, ~mem, 7n, G.State{b, 0}) == False{} : Bool})

def contradiction(+bit: Bool, failed: {bit == False{} : Bool}, won: {bit == True{} : Bool}) -> Empty:
  A.false_true(Equal.trans(Bool, False{}, bit, True{}, Equal.sym(Bool, bit, False{}, failed), won))

def reject(~inv: G.Board -> Bool, step: Inv.Step(~F.every_move, ~inv), bad: FailedReturn(~inv)) -> Empty:
  (+board, good, failed) = bad
  contradiction(F.wins(~F.every_move, ~inv, 7n, G.State{board, 0}), failed, step(board, good))

def Checked(~mem: G.Board -> Bool, +boards: +List<G.Board>) -> Type:
  Or({F.closed(~F.every_move, ~mem, boards) == True{} : Bool}, FailedReturn(~mem))

def check_head(~mem: G.Board -> Bool, +b: G.Board, +rest: +List<G.Board>, +in_family: Bool,
  accepted: {mem(b) == in_family : Bool}, +ok: Bool,
  result: {F.wins(~F.every_move, ~mem, 7n, G.State{b, 0}) == ok : Bool},
  closed: {F.closed(~F.every_move, ~mem, rest) == True{} : Bool}) ->
  Checked(~mem, Inv.keep_if(in_family, b, rest)):
  match in_family ok:
    case False{} _: Inl{closed}
    case True{} False{}: Inr{(b, accepted, result)}
    case True{} True{}:
      Inl{Logic.and_intro(F.wins(~F.every_move, ~mem, 7n, G.State{b, 0}),
        F.closed(~F.every_move, ~mem, rest), result, closed)}

def prepend(~mem: G.Board -> Bool, +b: G.Board, +rest: +List<G.Board>, tail: Checked(~mem, rest)) ->
  Checked(~mem, Inv.keep_if(mem(b), b, rest)):
  match tail:
    case Inl{closed}: check_head(~mem, b, rest, mem(b), {==}, F.wins(~F.every_move, ~mem, 7n, G.State{b, 0}), {==}, closed)
    case Inr{bad}: Inr{bad}

def classify(~mem: G.Board -> Bool, +boards: +List<G.Board>) ->
  Checked(~mem, Inv.keep(~mem, boards)):
  match boards:
    case Nil{}: Inl{{==}}
    case Con{+b, +rest}:
      prepend(~mem, b, Inv.keep(~mem, rest), classify(~mem, rest))

# Keep the universe as ordinary data until after the split. Neither
# checking the law nor specializing it to a predicate traverses the list.
def finish(~mem: G.Board -> Bool, +all: +List<G.Board>,
  complete: {all == Inv.all_boards(Inv.wrap(Inv.words(32n))) : +List<G.Board>},
  entry: {F.wins(~F.every_move, ~mem, 7n, G.init()) == True{} : Bool},
  checked: Checked(~mem, Inv.keep(~mem, all))) -> Or(Branches.InfinitePlay(), FailedReturn(~mem)):
  match checked:
    case Inl{closed}:
      Inl{Family.from_cover(~F.every_move, ~mem, ~Filter.Filtered(~mem), ~Filter.filtered_cover(~mem),
        Inv.keep(~mem, all), (all, complete, {==}), closed, entry)}
    case Inr{bad}: Inr{bad}

# Guarantees: an online first bag into a test gives infinite play or a passing board that cannot return in one bag.
# Why it matters: the negative branch is a finite obstruction to this candidate even if other targets could work.
law infinite_play_or_failed_return:
  for ~mem: G.Board -> Bool
  for entry: {F.wins(~F.every_move, ~mem, 7n, G.init()) == True{} : Bool}
  Or(Branches.InfinitePlay(), FailedReturn(~mem))
def infinite_play_or_failed_return(mem, entry):
  finish(~mem, Inv.all_boards(Inv.wrap(Inv.words(32n))), {==}, entry,
    classify(~mem, Inv.all_boards(Inv.wrap(Inv.words(32n)))))

# The refutation is an ordinary function argument. Its input includes
# the exact board, admission equation and failed search equation.
def exclude(~mem: G.Board -> Bool, result: Or(Branches.InfinitePlay(), FailedReturn(~mem)),
  refute: FailedReturn(~mem) -> Empty) -> Branches.InfinitePlay():
  match result:
    case Inl{yes}: yes
    case Inr{bad}: Empty.absurd(Branches.InfinitePlay(), refute(bad))

# Guarantees: proving there is no failed return suffices after a successful opening.
# Why it matters: a certificate can rule out each bad boundary without producing a second opening.
law no_failed_return_plays_forever:
  for ~mem: G.Board -> Bool
  for entry: {F.wins(~F.every_move, ~mem, 7n, G.init()) == True{} : Bool}
  for refute: FailedReturn(~mem) -> Empty
  Branches.InfinitePlay()
def no_failed_return_plays_forever(mem, entry, refute):
  exclude(~mem, infinite_play_or_failed_return(~mem, entry), refute)
