# Native entry for the bounded renewal experiment. Pass a structural search
# budget as the first argument; the eight-bag cap stays fixed in ReturnSearch.
# The only positive output requires the independent Bend acceptance check.

import Base
import ./Tetris/ReturnSearch.bend as Search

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

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    +fuel : Nat = argument(args)
    IO.print("Bend return search: height<=6, target<=1, bags<=8, work=" ++ Nat.show(fuel))
    result : Search.Closure = Search.start(fuel)
    IO.print(result_text(result))
