import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/PolicyShards.bend as Shards
import ../Tetris/Reflection.bend as Reflection
import ../Tetris/ReflectionPolicy.bend as Reflected
import ./Arithmetic.bend as Arithmetic
import ./Equality.bend as Equality
import ./Policy.bend as PolicyProof
import ./ReflectionPolicy.bend as ReflectedProof

def join(+local: +List<Game.State>, +policy: +List<Policy.AtlasRule>,
  +rest: +List<Shards.Shard>, +representatives: +List<Game.State>,
  head: {Reflected.check_entries(local, policy, representatives) == True{} : Bool},
  tail: {Shards.check_shards(rest, representatives) == True{} : Bool}) ->
  {Shards.check_shards(Con{Shards.Shard{local, policy}, rest}, representatives) == True{} : Bool}:
  PolicyProof.and_intro(Reflected.check_entries(local, policy, representatives),
    Shards.check_shards(rest, representatives), head, tail)

def covered_member(+todo: +List<Game.State>, +shards: +List<Shards.Shard>, +state: Game.State,
  checked: {Shards.check_coverage(todo, shards) == True{} : Bool},
  member: Policy.Member(state, todo)) -> {Shards.covered(shards, state) == True{} : Bool}:
  match todo:
    case Nil{}: Empty.absurd({Shards.covered(shards, state) == True{} : Bool}, member)
    case Con{+head, +rest}:
      match member:
        case Inl{same}:
          %Equal.sym(Game.State, state, head, same) : {Shards.covered(shards, _) == True{} : Bool}
          Equality.and_left(Shards.covered(shards, head), Shards.check_coverage(rest, shards), checked)
        case Inr{later}:
          covered_member(rest, shards, state,
            Equality.and_right(Shards.covered(shards, head), Shards.check_coverage(rest, shards), checked), later)

def coverage_reflect(+shards: +List<Shards.Shard>, +state: Game.State) ->
  {Shards.covered(shards, state) == Shards.covered(shards, Reflection.state(state)) : Bool}:
  match shards:
    case Nil{}: {==}
    case Con{Shards.Shard{+local, policy}, +rest}:
      %ReflectedProof.same_orbit(state, local) :
        {Bool.or(Reflected.orbit_member(state, local), Shards.covered(rest, state)) ==
          Bool.or(_, Shards.covered(rest, Reflection.state(state))) : Bool}
      %coverage_reflect(rest, state) :
        {Bool.or(Reflected.orbit_member(state, local), Shards.covered(rest, state)) ==
          Bool.or(Reflected.orbit_member(state, local), _) : Bool}
      {==}

def covered_orbit_with(+shards: +List<Shards.Shard>, +representatives: +List<Game.State>,
  +state: Game.State, direct: Bool, checked: {Shards.check_coverage(representatives, shards) == True{} : Bool},
  aligned: {Policy.member(state, representatives) == direct : Bool},
  member: {Bool.or(direct, Policy.member(Reflection.state(state), representatives)) == True{} : Bool}) ->
  {Shards.covered(shards, state) == True{} : Bool}:
  match direct:
    case True{}:
      covered_member(representatives, shards, state, checked, PolicyProof.member_sound(representatives, state, aligned))
    case False{}:
      %Equal.sym(Bool, Shards.covered(shards, state), Shards.covered(shards, Reflection.state(state)),
        coverage_reflect(shards, state)) : {_ == True{} : Bool}
      covered_member(representatives, shards, Reflection.state(state), checked,
        PolicyProof.member_sound(representatives, Reflection.state(state), member))

def select_safe(+local: +List<Game.State>, +policy: +List<Policy.AtlasRule>,
  +rest: +List<Shards.Shard>, +representatives: +List<Game.State>, +state: Game.State, +piece: Game.Piece, hit: Bool,
  aligned: {Reflected.orbit_member(state, local) == hit : Bool},
  checked: {Shards.check_shards(Con{Shards.Shard{local, policy}, rest}, representatives) == True{} : Bool},
  covered: {Bool.or(hit, Shards.covered(rest, state)) == True{} : Bool},
  later: {Shards.check_shards(rest, representatives) == True{} : Bool} ->
    {Shards.covered(rest, state) == True{} : Bool} ->
    Reflected.OrbitContinuation(representatives, Shards.advance(rest, state, piece))) ->
  Reflected.OrbitContinuation(representatives, Shards.select(hit, policy, Policy.member(state, local),
    state, piece, unit => Shards.advance(rest, state, piece))):
  match hit:
    case True{}:
      ReflectedProof.advance_with(policy, representatives, local, state, piece, Policy.member(state, local),
        Equality.and_left(Reflected.check_entries(local, policy, representatives), Shards.check_shards(rest, representatives), checked),
        {==}, aligned)
    case False{}:
      later(Equality.and_right(Reflected.check_entries(local, policy, representatives), Shards.check_shards(rest, representatives), checked), covered)

def advance_covered(+shards: +List<Shards.Shard>, +representatives: +List<Game.State>, +state: Game.State,
  +piece: Game.Piece, checked: {Shards.check_shards(shards, representatives) == True{} : Bool},
  covered: {Shards.covered(shards, state) == True{} : Bool}) ->
  Reflected.OrbitContinuation(representatives, Shards.advance(shards, state, piece)):
  match shards:
    case Nil{}:
      Empty.absurd(Reflected.OrbitContinuation(representatives, Shards.advance([], state, piece)), Arithmetic.false_true(covered))
    case Con{Shards.Shard{+local, +policy}, +rest}:
      select_safe(local, policy, rest, representatives, state, piece, Reflected.orbit_member(state, local),
        {==}, checked, covered, tail_ok => tail_contains => advance_covered(rest, representatives, state, piece, tail_ok, tail_contains))

def advance_closed(+shards: +List<Shards.Shard>, +representatives: +List<Game.State>, +state: Game.State, +piece: Game.Piece,
  +checked: {Shards.closed(shards, representatives) == True{} : Bool},
  member: {Reflected.orbit_member(state, representatives) == True{} : Bool}) ->
  Reflected.OrbitContinuation(representatives, Shards.advance(shards, state, piece)):
  +coverage = Shards.check_coverage(representatives, shards)
  +local = Shards.check_shards(shards, representatives)
  advance_covered(shards, representatives, state, piece, Equality.and_right(coverage, local, checked),
    covered_orbit_with(shards, representatives, state, Policy.member(state, representatives),
      Equality.and_left(coverage, local, checked), {==}, member))

def run_closed(+todo: +List<Game.Piece>, +shards: +List<Shards.Shard>, +representatives: +List<Game.State>,
  +state: Game.State, +checked: {Shards.closed(shards, representatives) == True{} : Bool},
  member: {Reflected.orbit_member(state, representatives) == True{} : Bool}) ->
  {Shards.run(todo, shards)(state) == True{} : Bool}:
  match todo:
    case Nil{}: {==}
    case Con{+piece, +rest}:
      ReflectedProof.resume_closed(representatives, Shards.advance(shards, state, piece), Shards.run(rest, shards),
        next => in_orbit => run_closed(rest, shards, representatives, next, checked, in_orbit),
        advance_closed(shards, representatives, state, piece, checked, member))

def orient_presence(policy: +List<Policy.AtlasRule>, +drawn: Maybe<&2, Game.Turn>, direct: Bool) ->
  {Shards.has_step(Reflected.orient(policy, drawn, direct)) == Shards.has_draw(drawn) : Bool}:
  match drawn direct:
    case None{} _: {==}
    case Some{turn} True{}: {==}
    case Some{turn} False{}: {==}

def select_presence(policy: +List<Policy.AtlasRule>, direct: Bool, +state: Game.State, +piece: Game.Piece,
  hit: Bool, otherwise: Unit -> Maybe<&2, Game.Outcome>,
  later: {Shards.has_step(otherwise(Unit{})) == Shards.has_draw(Game.draw(state, piece)) : Bool}) ->
  {Shards.has_step(Shards.select(hit, policy, direct, state, piece, otherwise)) ==
    Shards.has_draw(Game.draw(state, piece)) : Bool}:
  match hit:
    case True{}: orient_presence(policy, Game.draw(state, piece), direct)
    case False{}: later

def advance_presence(+shards: +List<Shards.Shard>, +state: Game.State, +piece: Game.Piece) ->
  {Shards.has_step(Shards.advance(shards, state, piece)) == Shards.has_draw(Game.draw(state, piece)) : Bool}:
  match shards:
    case Nil{}: orient_presence([], Game.draw(state, piece), True{})
    case Con{Shards.Shard{+local, policy}, +rest}:
      select_presence(policy, Policy.member(state, local), state, piece, Reflected.orbit_member(state, local),
        unit => Shards.advance(rest, state, piece), advance_presence(rest, state, piece))
