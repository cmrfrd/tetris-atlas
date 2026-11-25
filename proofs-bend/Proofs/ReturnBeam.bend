import Base
import ../Tetris/Game.bend as G
import ../Tetris/ReturnSearch.bend as S

def zero_bound(+width: Nat) -> {Nat.is_le(0n, width) == True{} : Bool}:
  match width:
    case 0n: {==}
    case 1n+rest: {==}

def take_bound(+width: Nat, +beam: +List<S.RankedPlacement>) ->
  {Nat.is_le(List.length(&2, S.RankedPlacement, List.take(&2, S.RankedPlacement, beam, width)), width) == True{} : Bool}:
  match width beam:
    case 0n Nil{}: {==}
    case 0n Con{head, tail}: {==}
    case 1n+room Nil{}: {==}
    case 1n+room Con{head, tail}: take_bound(room, tail)

def insertion_branch(+room: Nat, +candidate: S.RankedPlacement, +head: S.RankedPlacement,
  +tail: +List<S.RankedPlacement>, first: Bool,
  recurse: Unit -> {Nat.is_le(List.length(&2, S.RankedPlacement,
    S.insert_rank(room, candidate, tail)), room) == True{} : Bool}) ->
  {Nat.is_le(List.length(&2, S.RankedPlacement, S.rank_branch(first,
    unit => Con{candidate, List.take(&2, S.RankedPlacement, Con{head, tail}, room)},
    unit => Con{head, S.insert_rank(room, candidate, tail)})), 1n+room) == True{} : Bool}:
  match first:
    case True{}: take_bound(room, Con{head, tail})
    case False{}: recurse(Unit{})

def insert_bound(+width: Nat, +candidate: S.RankedPlacement, +beam: +List<S.RankedPlacement>) ->
  {Nat.is_le(List.length(&2, S.RankedPlacement, S.insert_rank(width, candidate, beam)), width) == True{} : Bool}:
  match width beam:
    case 0n _: {==}
    case 1n+room Nil{}: zero_bound(room)
    case 1n+ +room Con{+head, +tail}:
      insertion_branch(room, candidate, head, tail, S.before(candidate, head),
        unit => insert_bound(room, candidate, tail))

def ranked_bound(+width: Nat, +choices: +List<S.Placement>, +beam: +List<S.RankedPlacement>,
  bounded: {Nat.is_le(List.length(&2, S.RankedPlacement, beam), width) == True{} : Bool}) ->
  {Nat.is_le(List.length(&2, S.RankedPlacement, S.rank_placements(width, choices, beam)), width) == True{} : Bool}:
  match choices:
    case Nil{}: bounded
    case Con{+head, tail}:
      ranked_bound(width, tail, S.insert_rank(width, S.rank(head), beam),
        insert_bound(width, S.rank(head), beam))

def unrank_length(+beam: +List<S.RankedPlacement>) ->
  {List.length(&2, S.Placement, S.unrank(beam)) == List.length(&2, S.RankedPlacement, beam) : Nat}:
  match beam:
    case Nil{}: {==}
    case Con{S.Rank{placement, cost}, +tail}:
      Equal.cong(Nat, Nat, length => 1n+length,
        List.length(&2, S.Placement, S.unrank(tail)), List.length(&2, S.RankedPlacement, tail),
        unrank_length(tail))

def bounded(+room: Nat, +turn: G.Turn, +piece: G.Piece) ->
  {Nat.is_le(List.length(&2, S.Placement, S.search_placements(1n+room, turn, piece)), 1n+room) == True{} : Bool}:
  +choices = S.unique_placements(turn, piece)
  +beam = S.rank_placements(1n+room, choices, [])
  %Equal.sym(Nat, List.length(&2, S.Placement, S.unrank(beam)),
    List.length(&2, S.RankedPlacement, beam), unrank_length(beam)) : {Nat.is_le(_, 1n+room) == True{} : Bool}
  ranked_bound(1n+room, choices, [], zero_bound(1n+room))

def draw_join(+o: S.Answer, +i: S.Answer, +s: S.Answer, +z: S.Answer,
  +t: S.Answer, +l: S.Answer, +j: S.Answer) ->
  {S.assemble_draws(unit => o, unit => i, unit => s, unit => z,
    unit => t, unit => l, unit => j) == S.assemble(o, i, s, z, t, l, j) : S.Answer}:
  match o i s z t l j:
    case S.Missing{} _ _ _ _ _ _: {==}
    case S.Tree{ot} _ _ _ _ _ _: {==}
    case S.Edge{oe} S.Missing{} _ _ _ _ _: {==}
    case S.Edge{oe} S.Tree{it} _ _ _ _ _: {==}
    case S.Edge{oe} S.Edge{ie} S.Missing{} _ _ _ _: {==}
    case S.Edge{oe} S.Edge{ie} S.Tree{st} _ _ _ _: {==}
    case S.Edge{oe} S.Edge{ie} S.Edge{se} S.Missing{} _ _ _: {==}
    case S.Edge{oe} S.Edge{ie} S.Edge{se} S.Tree{zt} _ _ _: {==}
    case S.Edge{oe} S.Edge{ie} S.Edge{se} S.Edge{ze} S.Missing{} _ _: {==}
    case S.Edge{oe} S.Edge{ie} S.Edge{se} S.Edge{ze} S.Tree{tt} _ _: {==}
    case S.Edge{oe} S.Edge{ie} S.Edge{se} S.Edge{ze} S.Edge{te} S.Missing{} _: {==}
    case S.Edge{oe} S.Edge{ie} S.Edge{se} S.Edge{ze} S.Edge{te} S.Tree{lt} _: {==}
    case S.Edge{oe} S.Edge{ie} S.Edge{se} S.Edge{ze} S.Edge{te} S.Edge{le} S.Missing{}: {==}
    case S.Edge{oe} S.Edge{ie} S.Edge{se} S.Edge{ze} S.Edge{te} S.Edge{le} S.Tree{jt}: {==}
    case S.Edge{oe} S.Edge{ie} S.Edge{se} S.Edge{ze} S.Edge{te} S.Edge{le} S.Edge{je}: {==}

def ranked_gaps_bound(+width: Nat, +choices: +List<S.Placement>, +beam: +List<S.RankedPlacement>,
  bounded: {Nat.is_le(List.length(&2, S.RankedPlacement, beam), width) == True{} : Bool}) ->
  {Nat.is_le(List.length(&2, S.RankedPlacement, S.rank_gaps(width, choices, beam)), width) == True{} : Bool}:
  match choices:
    case Nil{}: bounded
    case Con{+head, rest}:
      +rank = S.gap_rank(head)
      ranked_gaps_bound(width, rest, S.insert_rank(width, rank, beam), insert_bound(width, rank, beam))

def unrank_bound(+width: Nat, +beam: +List<S.RankedPlacement>,
  bounded: {Nat.is_le(List.length(&2, S.RankedPlacement, beam), width) == True{} : Bool}) ->
  {Nat.is_le(List.length(&2, S.Placement, S.unrank(beam)), width) == True{} : Bool}:
  %Equal.sym(Nat, List.length(&2, S.Placement, S.unrank(beam)),
    List.length(&2, S.RankedPlacement, beam), unrank_length(beam)) : {Nat.is_le(_, width) == True{} : Bool}
  bounded

def ordinary_bound(+room: Nat, +choices: +List<S.Placement>) ->
  {Nat.is_le(List.length(&2, S.Placement, S.select(1n+room, choices)), 1n+room) == True{} : Bool}:
  unrank_bound(1n+room, S.rank_placements(1n+room, choices, []),
    ranked_bound(1n+room, choices, [], zero_bound(1n+room)))

def gap_bound(+room: Nat, +choices: +List<S.Placement>) ->
  {Nat.is_le(List.length(&2, S.Placement, S.unrank(S.rank_gaps(1n+room, choices, []))), 1n+room) == True{} : Bool}:
  unrank_bound(1n+room, S.rank_gaps(1n+room, choices, []),
    ranked_gaps_bound(1n+room, choices, [], zero_bound(1n+room)))

def goal_bound(+left: Nat, +room: Nat, +choices: +List<S.Placement>) ->
  {Nat.is_le(List.length(&2, S.Placement, S.select_at(left, 1n+room, choices)), 1n+room) == True{} : Bool}:
  match left:
    case 0n: ordinary_bound(room, choices)
    case 1n: ordinary_bound(room, choices)
    case 2n: gap_bound(room, choices)
    case 3n: gap_bound(room, choices)
    case 4n: gap_bound(room, choices)
    case 5n: gap_bound(room, choices)
    case 6n: gap_bound(room, choices)
    case 7n+more: ordinary_bound(room, choices)

def goal_unrestricted(+left: Nat, +choices: +List<S.Placement>) ->
  {S.select_at(left, 0n, choices) == choices : +List<S.Placement>}:
  match left:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n+more: {==}
