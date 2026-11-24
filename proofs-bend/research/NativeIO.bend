# Runtime argument/JSON helpers. This file is outside every proof closure.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ./NativeSearch.bend as S

type Params is Data:
  Params{emit: Bool, state: G.State, depth: Nat, height: Nat, budget: Nat}

def read_cons(head: Maybe<&2, Nat>, tail: Maybe<&2, +List<Nat>>) -> Maybe<&2, +List<Nat>>:
  match head tail:
    case Some{head} Some{tail}: Some{Con{head, tail}}
    case _ _: None{}

def numbers(args: List<String>) -> Maybe<&2, +List<Nat>>:
  match args:
    case Nil{}: Some{[]}
    case Con{head, tail}: read_cons(Nat.read(head), numbers(tail))

def keep(params: Params, valid: Bool) -> Maybe<&2, Params>:
  match valid:
    case False{}: None{}
    case True{}: Some{params}

def max_word(values: +List<Nat>) -> Nat:
  match values:
    case Nil{}: 0n
    case Con{head, tail}: Nat.max(head, max_word(tail))

def configure(emit: Bool, values: +List<Nat>) -> Maybe<&2, Params>:
  match values:
    case [ +depth, +height, +budget, +bag, +a, +b, +c, +d, +e, +f, +g, +h, +i, +j ]:
      +state = {G.State{G.Board{U32.from_nat(a), U32.from_nat(b), U32.from_nat(c), U32.from_nat(d), U32.from_nat(e),
        U32.from_nat(f), U32.from_nat(g), U32.from_nat(h), U32.from_nat(i), U32.from_nat(j)}, U32.from_nat(bag)} : G.State}
      keep(Params{emit, state, depth, height, budget},
        Bool.and(Nat.is_le(depth, 70n), Bool.and(Nat.is_le(height, 20n),
          Bool.and(Nat.is_lt(0n, budget), Bool.and(Nat.is_le(budget, 4294967295n),
            Bool.and(Nat.is_le(bag, 127n), Bool.and(Nat.is_le(max_word([a, b, c, d, e, f, g, h, i, j]), 4294967295n), P.node_valid(state))))))))
    case _: None{}

def parsed(mode: String, values: Maybe<&2, +List<Nat>>) -> Maybe<&2, Params>:
  match mode values:
    case "solve" Some{values}: configure(False{}, values)
    case "emit" Some{values}: configure(True{}, values)
    case _ _: None{}

def arguments(args: List<String>) -> Maybe<&2, Params>:
  match args:
    case Con{program, Con{mode, tail}}: parsed(mode, numbers(tail))
    case _: None{}

def status(verdict: S.Verdict) -> String:
  match verdict:
    case S.SearchWon{}: "WIN"
    case S.SearchLost{}: "LOSE"
    case S.SearchUnknown{}: "UNKNOWN"
    case S.SearchBad{}: "ERROR"

def move_text(move: Nat) -> String:
  match move:
    case 40n: "-1"
    case _: Nat.show(move)

def moves_tail(moves: +List<Nat>) -> String:
  match moves:
    case Nil{}: "]"
    case Con{head, tail}: "," ++ move_text(head) ++ moves_tail(tail)

def moves(moves: +List<Nat>) -> String:
  match moves:
    case Nil{}: "[]"
    case Con{head, tail}: "[" ++ move_text(head) ++ moves_tail(tail)

def state_text(state: G.State) -> String:
  G.State{G.Board{a, b, c, d, e, f, g, h, i, j}, remaining} = state
  "[" ++ U32.show(a) ++ "," ++ U32.show(b) ++ "," ++ U32.show(c) ++ "," ++ U32.show(d) ++ "," ++ U32.show(e) ++ "," ++
    U32.show(f) ++ "," ++ U32.show(g) ++ "," ++ U32.show(h) ++ "," ++ U32.show(i) ++ "," ++ U32.show(j) ++ "," ++ U32.show(remaining) ++ "]"

def summary(solution: S.Solution) -> String:
  S.Solution{verdict, chosen, left, work, transitions} = solution
  "{\"status\":\"" ++ status(verdict) ++ "\",\"left\":" ++ Nat.show(left) ++ ",\"work\":" ++ Nat.show(work) ++
    ",\"transitions\":" ++ Nat.show(transitions) ++ ",\"moves\":" ++ moves(chosen) ++ "}"
