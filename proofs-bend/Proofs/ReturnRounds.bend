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

def finish_split(+fuel: Nat, +beam: Nat, +tail: +List<S.Placement>, +tried: Nat, +second: S.Answer) ->
  {R.join_prefix(R.after_move(second, 2n+fuel, tail, 2n+tried),
     R.lane_batch(2n, beam, R.Active{2n+fuel, tail, 2n+tried})) ==
   R.lane_batch(2n, beam, R.after_move(second, 2n+fuel, tail, 2n+tried)) : R.Lane}:
  match second:
    case S.Missing{}: {==}
    case S.Tree{tree}: {==}
    case S.Edge{edge}: {==}

def split_after_first(+fuel: Nat, +beam: Nat, +second: S.Placement,
  +tail: +List<S.Placement>, +tried: Nat, +first: S.Answer) ->
  {R.join_prefix(R.lane_batch(1n, beam, R.after_move(first, 4n+fuel, Con{second, tail}, 1n+tried)),
     R.lane_batch(2n, beam, R.Active{2n+fuel, tail, 2n+tried})) ==
   R.lane_batch(3n, beam, R.after_move(first, 4n+fuel, Con{second, tail}, 1n+tried)) : R.Lane}:
  match second first:
    case S.Placement{move, +state, lines} S.Missing{}:
      finish_split(fuel, beam, tail, tried, S.solve(3n+fuel, beam, S.Wrap{move, state,
        S.solve(3n+fuel, beam, S.Node{state, True{}, Nat.sub(S.placement_cap(), 1n)})}))
    case S.Placement{move, +state, lines} S.Tree{tree}:
      finish_split(fuel, beam, tail, tried, S.solve(3n+fuel, beam, S.Wrap{move, state,
        S.solve(3n+fuel, beam, S.Node{state, True{}, Nat.sub(S.placement_cap(), 1n)})}))
    case _ S.Edge{edge}: {==}

def split_exact(+beam: Nat, +lane: R.Lane) ->
  {R.split_four(beam, lane) == R.lane_batch(4n, beam, lane) : R.Lane}:
  match lane:
    case R.Active{6n+ +fuel, Con{S.Placement{move, +state, lines}, Con{second, Con{third, rest}}}, tried}:
      split_after_first(fuel, beam, second, Con{third, rest}, tried,
        S.solve(5n+fuel, beam, S.Wrap{move, state,
          S.solve(5n+fuel, beam, S.Node{state, True{}, Nat.sub(S.placement_cap(), 1n)})}))
    case R.Active{6n+fuel, Con{first, Con{second, Nil{}}}, tried}: {==}
    case R.Active{6n+fuel, Con{first, Nil{}}, tried}: {==}
    case R.Active{6n+fuel, Nil{}, tried}: {==}
    case R.Active{0n, choices, tried}: {==}
    case R.Active{1n, choices, tried}: {==}
    case R.Active{2n, choices, tried}: {==}
    case R.Active{3n, choices, tried}: {==}
    case R.Active{4n, choices, tried}: {==}
    case R.Active{5n, choices, tried}: {==}
    case R.LaneDone{answer, tried}: {==}

def selected_exact(split: Bool, +steps: Nat, +beam: Nat, +lane: R.Lane) ->
  {R.select_t(split, steps, beam, lane) == R.lane_batch(steps, beam, lane) : R.Lane}:
  match split steps:
    case False{} _: {==}
    case True{} 0n: {==}
    case True{} 1n: {==}
    case True{} 2n: {==}
    case True{} 3n: {==}
    case True{} 4n: split_exact(beam, lane)
    case True{} 5n+more: {==}

def batch_serial(+split: Bool, +steps: Nat, +beam: Nat, +root: R.Root) ->
  {R.batch(split, steps, beam, root) == serial_batch(steps, beam, root) : R.Root}:
  match root:
    case R.Root{o, i, s, z, +t, l, j}:
      Equal.cong(R.Lane, R.Root, next =>
        R.Root{R.lane_batch(steps, beam, o), R.lane_batch(steps, beam, i),
          R.lane_batch(steps, beam, s), R.lane_batch(steps, beam, z), next,
          R.lane_batch(steps, beam, l), R.lane_batch(steps, beam, j)},
        R.select_t(split, steps, beam, t), R.lane_batch(steps, beam, t),
        selected_exact(split, steps, beam, t))
