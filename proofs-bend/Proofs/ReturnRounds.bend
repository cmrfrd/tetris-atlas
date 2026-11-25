import Base
import ../Tetris/Game.bend as G
import ../Tetris/ReturnSearch.bend as S
import ../Tetris/ReturnRounds.bend as R

def remaining(lane: R.Lane) -> S.Answer:
  match lane:
    case R.Active{fuel, choices, tried}: S.solve(fuel, S.Moves{choices, S.placement_cap()})
    case R.LaneDone{answer, tried}: answer

def after_equiv(+fuel: Nat, +choices: +List<S.Placement>, +answer: S.Answer, +tried: Nat) ->
  {remaining(R.after_move(answer, fuel, choices, tried)) ==
    S.solve(1n+fuel, S.Fallback{choices, answer, S.placement_cap()}) : S.Answer}:
  match answer:
    case S.Missing{}: {==}
    case S.Tree{tree}: {==}
    case S.Edge{edge}: {==}

def batch_equiv(+steps: Nat, +lane: R.Lane) ->
  {remaining(R.lane_batch(steps, lane)) == remaining(lane) : S.Answer}:
  match steps lane:
    case 0n _: {==}
    case 1n+more R.LaneDone{answer, tried}: {==}
    case 1n+more R.Active{0n, choices, tried}: {==}
    case 1n+more R.Active{1n, Nil{}, tried}: {==}
    case 1n+more R.Active{1n, Con{S.Placement{move, state, lines}, rest}, tried}: {==}
    case 1n+more R.Active{2n+fuel, Nil{}, tried}: {==}
    case 1n+ +more R.Active{2n+ +fuel, Con{S.Placement{+move, +state, lines}, +rest}, +tried}:
      +picked = S.solve(1n+fuel, S.Wrap{move, state,
        S.solve(1n+fuel, S.Node{state, True{}, Nat.sub(S.placement_cap(), 1n)})})
      +next = R.after_move(picked, fuel, rest, 1n+tried)
      Equal.trans(S.Answer, remaining(R.lane_batch(more, next)), remaining(next),
        S.solve(1n+fuel, S.Fallback{rest, picked, S.placement_cap()}),
        batch_equiv(more, next), after_equiv(fuel, rest, picked, 1n+tried))

def draw_equiv(+fuel: Nat, +piece: G.Piece, +draw: Maybe<&2, G.Turn>) ->
  {remaining(R.lane_draw(fuel, piece, draw)) ==
    S.solve(1n+fuel, S.Drawn{piece, draw, S.placement_cap()}) : S.Answer}:
  match draw:
    case None{}: {==}
    case Some{turn}: {==}

def start_equiv(+fuel: Nat, +piece: G.Piece, +state: G.State) ->
  {remaining(R.lane(piece, 1n+fuel, state)) ==
    S.solve(fuel, S.Drawn{piece, G.draw(state, piece), S.placement_cap()}) : S.Answer}:
  match fuel:
    case 0n: {==}
    case 1n+more: draw_equiv(more, piece, G.draw(state, piece))
