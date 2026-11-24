import Base
import ../Tetris/Game.bend as Game
import ../Rules/Reflection.bend as Reflection
import ../Rules/ReflectionPolicy.bend as Policy
import ../Rules/Policy.bend as Atlas
import ../Rules/Placement.bend as Placement
import ./Reflection.bend as Spatial
import ./ReflectionBag.bend as Bag
import ./ReflectionGame.bend as ReflectedGame
import ./ReflectionPlacement.bend as PlacementProof
import ./GameHistory.bend as History
import ./Arithmetic.bend as Arithmetic
import ./Policy.bend as AtlasProof
import ./Equality.bend as Equality

def turn_involution(value: Game.Turn) -> {Reflection.turn(Reflection.turn(value)) == value : Game.Turn}:
  match value:
    case Game.Turn{+board, +remaining, +current}:
      %Equal.sym(Game.Board, Reflection.board(Reflection.board(board)), board, Spatial.board_involution(board)) :
        {Game.Turn{_, Reflection.mask(Reflection.mask(remaining)), Reflection.piece(Reflection.piece(current))}
          == Game.Turn{board, remaining, current} : Game.Turn}
      %Equal.sym(U32, Reflection.mask(Reflection.mask(remaining)), remaining, Bag.mask_involution(remaining)) :
        {Game.Turn{board, _, Reflection.piece(Reflection.piece(current))} == Game.Turn{board, remaining, current} : Game.Turn}
      %Equal.sym(Game.Piece, Reflection.piece(Reflection.piece(current)), current, Bag.piece_involution(current)) :
        {Game.Turn{board, remaining, _} == Game.Turn{board, remaining, current} : Game.Turn}
      {==}

def drawn_involution(value: Maybe<&2, Game.Turn>) ->
  {Reflection.drawn(Reflection.drawn(value)) == value : Maybe<&2, Game.Turn>}:
  match value:
    case None{}: {==}
    case Some{+turn}:
      Equal.cong(Game.Turn, Maybe<&2, Game.Turn>, t => Some{t},
        Reflection.turn(Reflection.turn(turn)), turn, turn_involution(turn))

def physical_draw(+state: Game.State, +piece: Game.Piece, +proxy: Game.Turn,
  mirrored: {Game.draw(Reflection.state(state), Reflection.piece(piece)) == Some{proxy} : Maybe<&2, Game.Turn>}) ->
  {Game.draw(state, piece) == Some{Reflection.turn(proxy)} : Maybe<&2, Game.Turn>}:
  +actual = Game.draw(state, piece)
  +changed = Reflection.drawn(actual)
  same = Equal.trans(Maybe<&2, Game.Turn>, changed, Game.draw(Reflection.state(state), Reflection.piece(piece)), Some{proxy},
    Bag.draw(state, piece), mirrored)
  Equal.trans(Maybe<&2, Game.Turn>, actual, Reflection.drawn(changed), Some{Reflection.turn(proxy)},
    Equal.sym(Maybe<&2, Game.Turn>, Reflection.drawn(changed), actual, drawn_involution(actual)),
    Equal.cong(Maybe<&2, Game.Turn>, Maybe<&2, Game.Turn>, draw => Reflection.drawn(draw), changed, Some{proxy}, same))

def fit_flag(board: Game.Board, remaining: U32, shape: Game.Shape, column: Nat,
  flag: Bool, +next: Game.State, +lines: Nat,
  played: {Game.play_if(board, remaining, shape, column, flag) == Game.Played{next, lines} : Game.Outcome}) ->
  {flag == True{} : Bool}:
  match flag:
    case True{}: {==}
    case False{}:
      Empty.absurd({False{} == True{} : Bool}, Arithmetic.false_true(
        Equal.cong(Game.Outcome, Bool, outcome => History.played(outcome), Game.Invalid{}, Game.Played{next, lines}, played)))

def played_shape(board: Game.Board, remaining: U32, +shape: Game.Shape, +column: Nat, next: Game.State, lines: Nat,
  played: {Game.play_shape(board, remaining, shape, column) == Game.Played{next, lines} : Game.Outcome}) ->
  PlacementProof.Fits(shape, column):
  match shape:
    case Game.Shape{a, b, c, d, +width}:
      fit_flag(board, remaining, Game.Shape{a, b, c, d, width}, column,
        Nat.is_le(column, Nat.sub(10n, width)), next, lines, played)

def played_fit(turn: Game.Turn, +rotation: Game.Rotation, +column: Nat, next: Game.State, lines: Nat,
  played: {Game.play(turn, rotation, column) == Game.Played{next, lines} : Game.Outcome}) ->
  PlacementProof.Fits(Game.shape(ReflectedGame.current(turn), rotation), column):
  match turn:
    case Game.Turn{board, remaining, current}:
      played_shape(board, remaining, Game.shape(current, rotation), column, next, lines, played)

def played_state(next: Game.State, lines: Nat) ->
  {Reflection.outcome(Game.Played{next, lines}) == Game.Played{Reflection.state(next), lines} : Game.Outcome}:
  match next:
    case Game.State{board, remaining}: {==}

def reflected_play(+proxy: Game.Turn, +choice: Atlas.AtlasMove, +next: Game.State, +lines: Nat,
  +played: {Atlas.play_move(proxy, choice) == Game.Played{next, lines} : Game.Outcome}) ->
  {Atlas.play_move(Reflection.turn(proxy), Policy.move(proxy, choice)) ==
    Game.Played{Reflection.state(next), lines} : Game.Outcome}:
  match proxy choice:
    case Game.Turn{+board, +remaining, +piece} Atlas.AtlasMove{+rotation, +column}:
      +turn : Game.Turn = Game.Turn{board, remaining, piece}
      %ReflectedGame.play(turn, rotation, column, played_fit(turn, rotation, column, next, lines, played)) :
        {_ == Game.Played{Reflection.state(next), lines} : Game.Outcome}
      %Equal.sym(Game.Outcome, Game.play(turn, rotation, column), Game.Played{next, lines}, played) :
        {Reflection.outcome(_) == Game.Played{Reflection.state(next), lines} : Game.Outcome}
      played_state(next, lines)

def from_proxy(+state: Game.State, +piece: Game.Piece, +proxy: Game.Turn, +choice: Atlas.AtlasMove, +next: Game.State, +lines: Nat,
  drawn: {Game.draw(Reflection.state(state), Reflection.piece(piece)) == Some{proxy} : Maybe<&2, Game.Turn>},
  played: {Atlas.play_move(proxy, choice) == Game.Played{next, lines} : Game.Outcome}) ->
  {Policy.replay(state, piece, choice) == Some{Game.Played{Reflection.state(next), lines}} : Maybe<&2, Game.Outcome>}:
  %Equal.sym(Maybe<&2, Game.Turn>, Game.draw(state, piece), Some{Reflection.turn(proxy)}, physical_draw(state, piece, proxy, drawn)) :
    {Policy.on_draw(choice, _) == Some{Game.Played{Reflection.state(next), lines}} : Maybe<&2, Game.Outcome>}
  %Equal.sym(Game.Turn, Reflection.turn(Reflection.turn(proxy)), proxy, turn_involution(proxy)) :
    {Some{Atlas.play_move(Reflection.turn(proxy), Policy.move(_, choice))} ==
      Some{Game.Played{Reflection.state(next), lines}} : Maybe<&2, Game.Outcome>}
  Equal.cong(Game.Outcome, Maybe<&2, Game.Outcome>, value => Some{value},
    Atlas.play_move(Reflection.turn(proxy), Policy.move(proxy, choice)), Game.Played{Reflection.state(next), lines},
    reflected_play(proxy, choice, next, lines, played))

def same_orbit(+state: Game.State, +representatives: +List<Game.State>) ->
  {Policy.orbit_member(state, representatives) == Policy.orbit_member(Reflection.state(state), representatives) : Bool}:
  %Equal.sym(Game.State, Reflection.state(Reflection.state(state)), state, ReflectedGame.state_involution(state)) :
    {Policy.orbit_member(state, representatives) ==
      Bool.or(Atlas.member(Reflection.state(state), representatives), Atlas.member(_, representatives)) : Bool}
  Spatial.or_comm(Atlas.member(state, representatives), Atlas.member(Reflection.state(state), representatives))

def orbit_reply(+representatives: +List<Game.State>, +state: Game.State, +piece: Game.Piece, +proxy: Game.Turn,
  +choice: Atlas.AtlasMove, +next: Game.State, +lines: Nat,
  drawn: {Game.draw(Reflection.state(state), Reflection.piece(piece)) == Some{proxy} : Maybe<&2, Game.Turn>},
  played: {Atlas.play_move(proxy, choice) == Game.Played{next, lines} : Game.Outcome},
  member: {Policy.orbit_member(next, representatives) == True{} : Bool}) ->
  Policy.OrbitStep(representatives, Policy.replay(state, piece, choice)):
  %Equal.sym(Maybe<&2, Game.Outcome>, Policy.replay(state, piece, choice),
    Some{Game.Played{Reflection.state(next), lines}}, from_proxy(state, piece, proxy, choice, next, lines, drawn, played)) :
    Policy.OrbitStep(representatives, _)
  %same_orbit(next, representatives) : {_ == True{} : Bool}
  member

def direct_outcome(+representatives: +List<Game.State>, +outcome: Game.Outcome,
  checked: {Policy.good_outcome(representatives, outcome) == True{} : Bool}) ->
  Policy.OrbitContinuation(representatives, Some{outcome}):
  match outcome:
    case Game.Played{next, lines}: checked
    case Game.Invalid{}: Arithmetic.false_true(checked)
    case Game.TopOut{}: Arithmetic.false_true(checked)

def direct_draw(+policy: +List<Atlas.AtlasRule>, +representatives: +List<Game.State>,
  +drawn: Maybe<&2, Game.Turn>, checked: {Policy.good_draw(policy, representatives, drawn) == True{} : Bool}) ->
  Policy.OrbitContinuation(representatives, Policy.orient(policy, drawn, True{})):
  match drawn:
    case None{}: Unit{}
    case Some{turn}: direct_outcome(representatives, Atlas.respond(policy, turn), checked)

def mirror_outcome(+representatives: +List<Game.State>, +actual: Game.Turn, +choice: Atlas.AtlasMove,
  +outcome: Game.Outcome,
  played: {Atlas.play_move(Reflection.turn(actual), choice) == outcome : Game.Outcome},
  checked: {Policy.good_outcome(representatives, outcome) == True{} : Bool}) ->
  Policy.OrbitContinuation(representatives, Policy.on_draw(choice, Some{actual})):
  match outcome:
    case Game.Invalid{}: Empty.absurd(Policy.OrbitContinuation(representatives, Policy.on_draw(choice, Some{actual})), Arithmetic.false_true(checked))
    case Game.TopOut{}: Empty.absurd(Policy.OrbitContinuation(representatives, Policy.on_draw(choice, Some{actual})), Arithmetic.false_true(checked))
    case Game.Played{+next, +lines}:
      +proxy = Reflection.turn(actual)
      %turn_involution(actual) :
        Policy.OrbitContinuation(representatives, Some{Atlas.play_move(_, Policy.move(proxy, choice))})
      %Equal.sym(Game.Outcome, Atlas.play_move(Reflection.turn(proxy), Policy.move(proxy, choice)),
        Game.Played{Reflection.state(next), lines}, reflected_play(proxy, choice, next, lines, played)) :
        Policy.OrbitContinuation(representatives, Some{_})
      %same_orbit(next, representatives) : {_ == True{} : Bool}
      checked

def mirror_draw(+policy: +List<Atlas.AtlasRule>, +representatives: +List<Game.State>,
  +drawn: Maybe<&2, Game.Turn>,
  checked: {Policy.good_draw(policy, representatives, Reflection.drawn(drawn)) == True{} : Bool}) ->
  Policy.OrbitContinuation(representatives, Policy.orient(policy, drawn, False{})):
  match drawn:
    case None{}: Unit{}
    case Some{+turn}:
      +proxy = Reflection.turn(turn)
      mirror_outcome(representatives, turn, Atlas.choose(policy, proxy), Atlas.respond(policy, proxy), {==}, checked)

def PieceMember(+piece: Game.Piece, pieces: +List<Game.Piece>) -> Data:
  match pieces:
    case Nil{}: Empty
    case Con{head, rest}: Either<&2, &2, {piece == head : Game.Piece}, PieceMember(piece, rest)>

def piece_member(piece: Game.Piece) -> PieceMember(piece, Policy.pieces()):
  match piece:
    case Game.O{}: Inl{{==}}
    case Game.I{}: Inr{Inl{{==}}}
    case Game.S{}: Inr{Inr{Inl{{==}}}}
    case Game.Z{}: Inr{Inr{Inr{Inl{{==}}}}}
    case Game.T{}: Inr{Inr{Inr{Inr{Inl{{==}}}}}}
    case Game.L{}: Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}
    case Game.J{}: Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}

def draw_checked(+todo: +List<Game.Piece>, +policy: +List<Atlas.AtlasRule>,
  +representatives: +List<Game.State>, +state: Game.State, +piece: Game.Piece,
  checked: {Policy.check_draws(todo, policy, representatives, state) == True{} : Bool},
  membership: PieceMember(piece, todo)) ->
  {Policy.good_draw(policy, representatives, Game.draw(state, piece)) == True{} : Bool}:
  match todo:
    case Nil{}: Empty.absurd({Policy.good_draw(policy, representatives, Game.draw(state, piece)) == True{} : Bool}, membership)
    case Con{+head, +rest}:
      match membership:
        case Inl{same}:
          %Equal.sym(Game.Piece, piece, head, same) :
            {Policy.good_draw(policy, representatives, Game.draw(state, _)) == True{} : Bool}
          Equality.and_left(Policy.good_draw(policy, representatives, Game.draw(state, head)), Policy.check_draws(rest, policy, representatives, state), checked)
        case Inr{tail}:
          draw_checked(rest, policy, representatives, state, piece, Equality.and_right(Policy.good_draw(policy, representatives, Game.draw(state, head)), Policy.check_draws(rest, policy, representatives, state), checked), tail)

def entry_checked(+todo: +List<Game.State>, +policy: +List<Atlas.AtlasRule>,
  +representatives: +List<Game.State>, +state: Game.State,
  checked: {Policy.check_entries(todo, policy, representatives) == True{} : Bool},
  membership: Atlas.Member(state, todo)) ->
  {Policy.check_draws(Policy.pieces(), policy, representatives, state) == True{} : Bool}:
  match todo:
    case Nil{}: Empty.absurd({Policy.check_draws(Policy.pieces(), policy, representatives, state) == True{} : Bool}, membership)
    case Con{+head, +rest}:
      match membership:
        case Inl{same}:
          %Equal.sym(Game.State, state, head, same) :
            {Policy.check_draws(Policy.pieces(), policy, representatives, _) == True{} : Bool}
          Equality.and_left(Policy.check_draws(Policy.pieces(), policy, representatives, head), Policy.check_entries(rest, policy, representatives), checked)
        case Inr{tail}:
          entry_checked(rest, policy, representatives, state, Equality.and_right(Policy.check_draws(Policy.pieces(), policy, representatives, head), Policy.check_entries(rest, policy, representatives), checked), tail)

def check_piece(+policy: +List<Atlas.AtlasRule>, +representatives: +List<Game.State>, +local: +List<Game.State>,
  +state: Game.State, +piece: Game.Piece,
  checked: {Policy.check_entries(local, policy, representatives) == True{} : Bool},
  member: {Atlas.member(state, local) == True{} : Bool}) ->
  {Policy.good_draw(policy, representatives, Game.draw(state, piece)) == True{} : Bool}:
  draw_checked(Policy.pieces(), policy, representatives, state, piece,
    entry_checked(local, policy, representatives, state, checked, AtlasProof.member_sound(local, state, member)),
    piece_member(piece))

def advance_with(+policy: +List<Atlas.AtlasRule>, +representatives: +List<Game.State>, +local: +List<Game.State>,
  +state: Game.State, +piece: Game.Piece, direct: Bool,
  checked: {Policy.check_entries(local, policy, representatives) == True{} : Bool},
  aligned: {Atlas.member(state, local) == direct : Bool},
  member: {Bool.or(direct, Atlas.member(Reflection.state(state), local)) == True{} : Bool}) ->
  Policy.OrbitContinuation(representatives, Policy.orient(policy, Game.draw(state, piece), direct)):
  match direct:
    case True{}:
      direct_draw(policy, representatives, Game.draw(state, piece), check_piece(policy, representatives, local, state, piece, checked, aligned))
    case False{}:
      +drawn = Game.draw(state, piece)
      mirror_draw(policy, representatives, drawn,
        Equal.trans(Bool, Policy.good_draw(policy, representatives, Reflection.drawn(drawn)),
          Policy.good_draw(policy, representatives, Game.draw(Reflection.state(state), Reflection.piece(piece))), True{},
          Equal.cong(Maybe<&2, Game.Turn>, Bool, d => Policy.good_draw(policy, representatives, d),
            Reflection.drawn(drawn), Game.draw(Reflection.state(state), Reflection.piece(piece)), Bag.draw(state, piece)),
          check_piece(policy, representatives, local, Reflection.state(state), Reflection.piece(piece), checked, member)))

def advance_closed(+policy: +List<Atlas.AtlasRule>, +representatives: +List<Game.State>,
  +state: Game.State, +piece: Game.Piece,
  closed: {Policy.closed(policy, representatives) == True{} : Bool},
  member: {Policy.orbit_member(state, representatives) == True{} : Bool}) ->
  Policy.OrbitContinuation(representatives, Policy.advance(policy, representatives, state, piece)):
  advance_with(policy, representatives, representatives, state, piece, Atlas.member(state, representatives), closed, {==}, member)

def resume_closed(+representatives: +List<Game.State>, step: Maybe<&2, Game.Outcome>,
  continuation: Game.State -> Bool,
  next_ok: @state: Game.State -> {Policy.orbit_member(state, representatives) == True{} : Bool} -> {continuation(state) == True{} : Bool},
  checked: Policy.OrbitContinuation(representatives, step)) ->
  {Atlas.resume(continuation, step) == True{} : Bool}:
  match step:
    case None{}: {==}
    case Some{Game.Played{state, lines}}: next_ok(state, checked)
    case Some{Game.TopOut{}}: Empty.absurd({False{} == True{} : Bool}, checked)
    case Some{Game.Invalid{}}: Empty.absurd({False{} == True{} : Bool}, checked)

def run_closed(+todo: +List<Game.Piece>, +policy: +List<Atlas.AtlasRule>,
  +representatives: +List<Game.State>, +state: Game.State,
  +closed: {Policy.closed(policy, representatives) == True{} : Bool},
  member: {Policy.orbit_member(state, representatives) == True{} : Bool}) ->
  {Policy.run(todo, policy, representatives)(state) == True{} : Bool}:
  match todo:
    case Nil{}: {==}
    case Con{+piece, +rest}:
      resume_closed(representatives, Policy.advance(policy, representatives, state, piece),
        Policy.run(rest, policy, representatives),
        next => in_orbit => run_closed(rest, policy, representatives, next, closed, in_orbit), advance_closed(policy, representatives, state, piece, closed, member))
