import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A

# Expand lazy membership as Boolean disjunction when combining proofs.
def lazy_or(+flag: Bool, rest: Unit -> Bool) -> {List.any.if(rest, flag) == Bool.or(flag, rest(Unit{})) : Bool}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def or_same(+a: Bool, +b: Bool, +p: Bool, +q: Bool, left: {a == p : Bool}, right: {b == q : Bool}) ->
  {Bool.or(a, b) == Bool.or(p, q) : Bool}:
  Equal.trans(Bool, Bool.or(a, b), Bool.or(p, b), Bool.or(p, q),
    Equal.cong(Bool, Bool, bit => Bool.or(bit, b), a, p, left),
    Equal.cong(Bool, Bool, bit => Bool.or(p, bit), b, q, right))

def any_same(+a: Bool, +b: Bool, -next: Unit -> Bool, -other: Unit -> Bool, left: {a == b : Bool},
  right: {next(Unit{}) == other(Unit{}) : Bool}) -> {List.any.if(next, a) == List.any.if(other, b) : Bool}:
  match a b:
    case True{} True{}: {==}
    case False{} False{}: right
    case False{} True{}: Empty.absurd({next(Unit{}) == True{} : Bool}, A.false_true(left))
    case True{} False{}: Empty.absurd({True{} == other(Unit{}) : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, left)))

def or_assoc(+a: Bool, +b: Bool, c: Bool) -> {Bool.or(a, Bool.or(b, c)) == Bool.or(Bool.or(a, b), c) : Bool}:
  match a b:
    case False{} _: {==}
    case True{} _: {==}

def append_scan(+window: Game.Window4, +left: +List<Game.Shape>, +right: +List<Game.Shape>) ->
  {Frontier.possible(window, List.append(&2, Game.Shape, left, right)) == Bool.or(Frontier.possible(window, left), Frontier.possible(window, right)) : Bool}:
  match left:
    case Nil{}: {==}
    case Con{+head, +tail}:
      +flag = Roof.candidate(window, head)
      +rest = Frontier.possible(window, tail)
      +other = Frontier.possible(window, right)
      +both = Frontier.possible(window, List.append(&2, Game.Shape, tail, right))
      Equal.trans(Bool, List.any.if(unit => both, flag), Bool.or(flag, Bool.or(rest, other)),
        Bool.or(List.any.if(unit => rest, flag), other),
        Equal.trans(Bool, List.any.if(unit => both, flag), Bool.or(flag, both), Bool.or(flag, Bool.or(rest, other)),
          lazy_or(flag, unit => both), Equal.cong(Bool, Bool, bit => Bool.or(flag, bit), both, Bool.or(rest, other), append_scan(window, tail, right))),
        Equal.trans(Bool, Bool.or(flag, Bool.or(rest, other)), Bool.or(Bool.or(flag, rest), other),
          Bool.or(List.any.if(unit => rest, flag), other), or_assoc(flag, rest, other),
          Equal.cong(Bool, Bool, bit => Bool.or(bit, other), Bool.or(flag, rest), List.any.if(unit => rest, flag),
            Equal.sym(Bool, List.any.if(unit => rest, flag), Bool.or(flag, rest), lazy_or(flag, unit => rest)))))
