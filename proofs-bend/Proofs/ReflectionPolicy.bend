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
