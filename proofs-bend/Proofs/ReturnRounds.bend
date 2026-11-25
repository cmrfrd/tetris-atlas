import Base
import ../Tetris/Game.bend as G
import ../Tetris/ReturnSearch.bend as S
import ../Tetris/ReturnRounds.bend as R

def remaining(beam: Nat, lane: R.Lane) -> S.Answer:
  match lane:
    case R.Active{fuel, choices, tried}: S.solve(fuel, beam, S.Moves{choices, S.placement_cap()})
    case R.LaneDone{answer, tried}: answer

def after_equiv(+fuel: Nat, +beam: Nat, +choices: +List<S.Placement>, +answer: S.Answer, +tried: Nat) ->
  {remaining(beam, R.after_move(answer, fuel, choices, tried)) ==
    S.solve(1n+fuel, beam, S.Fallback{choices, answer, S.placement_cap()}) : S.Answer}:
  match answer:
    case S.Missing{}: {==}
    case S.Tree{tree}: {==}
    case S.Edge{edge}: {==}

def batch_equiv(+steps: Nat, +beam: Nat, +lane: R.Lane) ->
  {remaining(beam, R.lane_batch(steps, beam, lane)) == remaining(beam, lane) : S.Answer}:
  match steps lane:
    case 0n _: {==}
    case 1n+more R.LaneDone{answer, tried}: {==}
    case 1n+more R.Active{0n, choices, tried}: {==}
    case 1n+more R.Active{1n, Nil{}, tried}: {==}
    case 1n+more R.Active{1n, Con{S.Placement{move, state, lines}, rest}, tried}: {==}
    case 1n+more R.Active{2n+fuel, Nil{}, tried}: {==}
    case 1n+ +more R.Active{2n+ +fuel, Con{S.Placement{+move, +state, lines}, +rest}, +tried}:
      +picked = S.solve(1n+fuel, beam, S.Wrap{move, state,
        S.solve(1n+fuel, beam, S.Node{state, True{}, Nat.sub(S.placement_cap(), 1n)})})
      +next = R.after_move(picked, fuel, rest, 1n+tried)
      Equal.trans(S.Answer, remaining(beam, R.lane_batch(more, beam, next)), remaining(beam, next),
        S.solve(1n+fuel, beam, S.Fallback{rest, picked, S.placement_cap()}),
        batch_equiv(more, beam, next), after_equiv(fuel, beam, rest, picked, 1n+tried))

def draw_equiv(+fuel: Nat, +beam: Nat, +piece: G.Piece, +draw: Maybe<&2, G.Turn>) ->
  {remaining(beam, R.lane_draw(fuel, beam, piece, draw)) ==
    S.solve(1n+fuel, beam, S.Drawn{piece, draw, S.placement_cap()}) : S.Answer}:
  match draw:
    case None{}: {==}
    case Some{turn}: {==}

def start_equiv(+fuel: Nat, +beam: Nat, +piece: G.Piece, +state: G.State) ->
  {remaining(beam, R.lane(piece, 1n+fuel, beam, state)) ==
    S.solve(fuel, beam, S.Drawn{piece, G.draw(state, piece), S.placement_cap()}) : S.Answer}:
  match fuel:
    case 0n: {==}
    case 1n+more: draw_equiv(more, beam, piece, G.draw(state, piece))

# Parallel lets only change when the seven pure lane computations run.
def serial_batch(+steps: Nat, +beam: Nat, root: R.Root) -> R.Root:
  R.Root{o, i, s, z, t, l, j} = root
  R.Root{R.lane_batch(steps, beam, o), R.lane_batch(steps, beam, i),
    R.lane_batch(steps, beam, s), R.lane_batch(steps, beam, z),
    R.lane_batch(steps, beam, t), R.lane_batch(steps, beam, l),
    R.lane_batch(steps, beam, j)}

def batch_serial(+steps: Nat, +beam: Nat, +root: R.Root) ->
  {R.batch(steps, beam, root) == serial_batch(steps, beam, root) : R.Root}:
  match root:
    case R.Root{o, i, s, z, t, l, j}: {==}
