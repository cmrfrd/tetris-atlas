# Native entry for the bounded renewal experiment. Pass a structural search
# budget as the first argument; the eight-bag cap stays fixed in ReturnSearch.
# The only positive output requires the independent Bend acceptance check.

import Base
import ./Tetris/ReturnSearch.bend as Search
import ./Tetris/ReturnRounds.bend as Rounds
import ./Tetris/Game.bend as G
import ./Tetris/Return.bend as R

def parsed(value: Maybe<&2, Nat>) -> Nat:
  match value:
    case None{}: 0n
    case Some{fuel}: fuel

def argument(args: List<String>) -> Nat:
  match args:
    case Con{program, Con{raw, rest}}: parsed(Nat.read(raw))
    case _: 0n

def candidate_text(roots: +List<Search.RootWitness>, valid: Bool) -> String:
  match valid:
    case True{}: "CHECKED_RETURN_CANDIDATE roots=" ++ Nat.show(List.length(&2, Search.RootWitness, roots))
    case False{}: "UNKNOWN: candidate failed independent acceptance"

def result_text(result: Search.Closure) -> String:
  match result:
    case Search.Unknown{}: "UNKNOWN: bounded search did not close the return family"
    case Search.Candidate{+roots}:
      candidate_text(roots, Search.verified(Search.Candidate{roots}))

def report_round(+index: Nat, +round: Nat, +root: Rounds.Root) -> IO(Unit):
  do IO<Unit>:
    tick : Nat <- IO.now()
    IO.print_err("progress root=" ++ Nat.show(index) ++ " batch=" ++ Nat.show(round) ++
      " tick_ms=" ++ Nat.show(tick) ++ " first_placements_tried=" ++ Nat.show(Rounds.total_tried(root)) ++
      " queued_first_placements=" ++ Nat.show(Rounds.total_pending(root)) ++ Rounds.branch_status(root))

def drive_rounds(limit: Nat, +index: Nat, +round: Nat, +root: Rounds.Root,
  answer: Maybe<&2, Search.Answer>) -> IO(Search.Answer):
  match limit answer:
    case _ Some{result}: IO.pure(Search.Answer, result)
    case 0n None{}: IO.pure(Search.Answer, Search.Missing{})
    case 1n+more None{}:
      do IO<Search.Answer>:
        +next : Rounds.Root = Rounds.batch(4n, root)
        report_round(index, 1n+round, next)
        result : Search.Answer <- drive_rounds(more, index, 1n+round, next, Rounds.answer(next))
        return result

def search_root(fuel: Nat, +index: Nat, board: G.Board) -> IO(Search.Answer):
  +root = Rounds.start(fuel, G.State{board, 0})
  do IO<Search.Answer>:
    report_round(index, 0n, root)
    # Each unfinished batch processes at least one first placement or closes.
    result : Search.Answer <- drive_rounds(1n+Rounds.total_pending(root), index, 0n, root, Rounds.answer(root))
    return result

type AfterRoot is Data:
  Stop{result: Search.Closure}
  ContinueRoots{found: Search.Discovery, done: +List<Search.RootWitness>}

def checked_root(+board: G.Board, +tree: R.ReturnTree, found: Search.Discovery,
  done: +List<Search.RootWitness>, accepted: Bool) -> AfterRoot:
  match accepted:
    case False{}: Stop{Search.Unknown{}}
    case True{}:
      ContinueRoots{Search.leaves(tree, G.State{board, 0}, found),
        Con{Search.RootWitness{board, tree}, done}}

def keep_root(+board: G.Board, answer: Search.Answer, found: Search.Discovery,
  done: +List<Search.RootWitness>) -> AfterRoot:
  match answer:
    case Search.Tree{+tree}:
      checked_root(board, tree, found, done, Search.accept(tree, G.State{board, 0}))
    case _: Stop{Search.Unknown{}}

def drive_roots(limit: Nat, +fuel: Nat, +solved: Nat, action: AfterRoot) -> IO(Search.Closure):
  match limit action:
    case _ Stop{result}: IO.pure(Search.Closure, result)
    case _ ContinueRoots{Search.Discovery{known, Nil{}}, done}: IO.pure(Search.Closure, Search.Candidate{done})
    case 0n _: IO.pure(Search.Closure, Search.Unknown{})
    case 1n+more ContinueRoots{Search.Discovery{known, Con{+board, +pending}}, done}:
      do IO<Search.Closure>:
        IO.print_err("progress root=" ++ Nat.show(1n+solved) ++ " solved_roots=" ++ Nat.show(solved) ++
          " pending_roots=" ++ Nat.show(1n+List.length(&2, G.Board, pending)) ++
          " root_height=" ++ Nat.show(R.board_height(board)))
        outcome : Search.Answer <- search_root(fuel, 1n+solved, board)
        result : Search.Closure <- drive_roots(more, fuel, 1n+solved,
          keep_root(board, outcome, Search.Discovery{known, pending}, done))
        return result

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    +fuel : Nat = argument(args)
    IO.print_err("Bend return search: height<=6, target<=1, bags<=8, work=" ++ Nat.show(fuel))
    result : Search.Closure <- drive_roots(1365n, fuel, 0n,
      ContinueRoots{Search.Discovery{[G.empty()], [G.empty()]}, []})
    IO.print(result_text(result))
