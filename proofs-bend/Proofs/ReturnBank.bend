import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Equality.bend as Exact
import ../Tetris/Policy.bend as Policy
import ../Tetris/Return.bend as Return
import ../Tetris/ReturnBank.bend as Bank
import ../Tetris/ReturnDag.bend as Dag
import ./Arithmetic.bend as Arithmetic
import ./Equality.bend as Equality
import ./Policy.bend as PolicyProof
import ./Return.bend as ReturnProof

def lookup_head(+state: Game.State, +key: Game.State, +tree: Return.ReturnTree, +rest: +List<Bank.Row>,
  +goal: Return.ReturnTarget, same: Bool,
  aligned: {Exact.state_same(state, key) == same : Bool},
  head: {Bank.check_row(tree, goal, key) == True{} : Bool},
  onward: Unit -> {Bank.check_row(Bank.lookup(rest, state), goal, state) == True{} : Bool}) ->
  {Bank.check_row(Bank.choose(same, tree, unit => Bank.lookup(rest, state)), goal, state) == True{} : Bool}:
  match same:
    case True{}:
      %Equal.sym(Game.State, state, key, Equality.state_sound(state, key, aligned)) :
        {Bank.check_row(tree, goal, _) == True{} : Bool}
      head
    case False{}: onward(Unit{})

def lookup_checked(+rows: +List<Bank.Row>, +goal: Return.ReturnTarget, +state: Game.State,
  +checked: {Bank.check(rows, goal) == True{} : Bool}, member: Policy.Member(state, Bank.starts(rows))) ->
  {Bank.check_row(Bank.lookup(rows, state), goal, state) == True{} : Bool}:
  match rows:
    case Nil{}: Empty.absurd({Bank.check_row(Bank.lookup([], state), goal, state) == True{} : Bool}, member)
    case Con{Bank.Row{+key, +tree}, +rest}:
      match member:
        case Inl{+same}:
          %Equal.sym(Bool, Exact.state_same(state, key), True{}, Equality.state_complete(state, key, same)) :
            {Bank.check_row(Bank.choose(_, tree, unit => Bank.lookup(rest, state)), goal, state) == True{} : Bool}
          %Equal.sym(Game.State, state, key, same) : {Bank.check_row(tree, goal, _) == True{} : Bool}
          Equality.and_left(Bank.check_row(tree, goal, key), Bank.check(rest, goal), checked)
        case Inr{later}:
          lookup_head(state, key, tree, rest, goal, Exact.state_same(state, key), {==},
            Equality.and_left(Bank.check_row(tree, goal, key), Bank.check(rest, goal), checked),
            unit => lookup_checked(rest, goal, state,
              Equality.and_right(Bank.check_row(tree, goal, key), Bank.check(rest, goal), checked), later))

def ready_valid(+rows: +List<Bank.Row>, +tree: Return.ReturnTree, +state: Game.State,
  +closed: {Bank.closed(rows) == True{} : Bool}, meaning: Return.Meaning(tree, Return.Atlas{Bank.starts(rows)}, state)) ->
  {Dag.nonempty(Bank.ready(rows, tree, state)) == True{} : Bool} &
  Return.Meaning(Bank.ready(rows, tree, state), Return.Atlas{Bank.starts(rows)}, state):
  match tree:
    case Return.Finish{}:
      (admitted, member) = meaning
      +goal : Return.ReturnTarget = Return.Atlas{Bank.starts(rows)}
      +active = Bank.lookup(rows, state)
      +checked = lookup_checked(rows, goal, state, closed, PolicyProof.member_sound(Bank.starts(rows), state, member))
      (Equality.and_left(Dag.nonempty(active), Return.check(active, goal, state), checked),
        ReturnProof.sound(active, goal, state, Equality.and_right(Dag.nonempty(active), Return.check(active, goal, state), checked)))
    case Return.Respond{o, i, s, z, t, l, j}: ({==}, meaning)

def outcome_valid(+child: Return.ReturnTree, +goal: Return.ReturnTarget, +expected: Game.State, +actual: Game.Outcome,
  meaning: Return.OutcomeMeaning(Return.Meaning(child, goal, expected), expected, actual)) ->
  Bank.Continues(Bank.outcome(actual, child), goal):
  match actual:
    case Game.Invalid{}: meaning
    case Game.TopOut{}: meaning
    case Game.Played{+state, lines}:
      (same, next) = meaning
      %Equal.sym(Game.State, state, expected, same) : Return.Meaning(child, goal, _)
      next

def reply_valid(+move: Policy.AtlasMove, +expected: Game.State, +child: Return.ReturnTree,
  +drawn: Maybe<&2, Game.Turn>, +goal: Return.ReturnTarget,
  meaning: Return.EdgeMeaning(Return.Meaning(child, goal, expected), move, expected, drawn)) ->
  Bank.Continues(Bank.reply(Return.ReturnEdge{move, expected, child}, drawn), goal):
  match drawn:
    case None{}: Unit{}
    case Some{turn}: outcome_valid(child, goal, expected, Policy.play_move(turn, move), meaning)


def advance_valid(+tree: Return.ReturnTree, +state: Game.State, +piece: Game.Piece, +goal: Return.ReturnTarget,
  nonempty: {Dag.nonempty(tree) == True{} : Bool}, meaning: Return.Meaning(tree, goal, state)) ->
  Bank.Continues(Bank.advance(tree, state, piece), goal):
  match tree piece:
    case Return.Finish{} _: Arithmetic.false_true(nonempty)
    case Return.Respond{Return.ReturnEdge{m, n, c}, i, s, z, t, l, j} Game.O{}:
      (admitted, step, unused1, unused2, unused3, unused4, unused5, unused6) = meaning
      reply_valid(m, n, c, Game.draw(state, piece), goal, step)
    case Return.Respond{o, Return.ReturnEdge{m, n, c}, s, z, t, l, j} Game.I{}:
      (admitted, unused0, step, unused2, unused3, unused4, unused5, unused6) = meaning
      reply_valid(m, n, c, Game.draw(state, piece), goal, step)
    case Return.Respond{o, i, Return.ReturnEdge{m, n, c}, z, t, l, j} Game.S{}:
      (admitted, unused0, unused1, step, unused3, unused4, unused5, unused6) = meaning
      reply_valid(m, n, c, Game.draw(state, piece), goal, step)
    case Return.Respond{o, i, s, Return.ReturnEdge{m, n, c}, t, l, j} Game.Z{}:
      (admitted, unused0, unused1, unused2, step, unused4, unused5, unused6) = meaning
      reply_valid(m, n, c, Game.draw(state, piece), goal, step)
    case Return.Respond{o, i, s, z, Return.ReturnEdge{m, n, c}, l, j} Game.T{}:
      (admitted, unused0, unused1, unused2, unused3, step, unused5, unused6) = meaning
      reply_valid(m, n, c, Game.draw(state, piece), goal, step)
    case Return.Respond{o, i, s, z, t, Return.ReturnEdge{m, n, c}, j} Game.L{}:
      (admitted, unused0, unused1, unused2, unused3, unused4, step, unused6) = meaning
      reply_valid(m, n, c, Game.draw(state, piece), goal, step)
    case Return.Respond{o, i, s, z, t, l, Return.ReturnEdge{m, n, c}} Game.J{}:
      (admitted, unused0, unused1, unused2, unused3, unused4, unused5, step) = meaning
      reply_valid(m, n, c, Game.draw(state, piece), goal, step)

def resume_valid(+step: Bank.Step, +goal: Return.ReturnTarget, later: Return.ReturnTree -> Game.State -> Bool,
  checked: Bank.Continues(step, goal),
  onward: @tree: Return.ReturnTree -> @state: Game.State -> Return.Meaning(tree, goal, state) ->
    {later(tree)(state) == True{} : Bool}) -> {Bank.resume(step, later) == True{} : Bool}:
  match step:
    case Bank.Unavailable{}: {==}
    case Bank.Failed{}: Empty.absurd({False{} == True{} : Bool}, checked)
    case Bank.Continue{state, tree}: onward(tree, state, checked)

def run_ready(+tree: Return.ReturnTree, +goal: Return.ReturnTarget, +state: Game.State, +piece: Game.Piece,
  later: Return.ReturnTree -> Game.State -> Bool,
  ready: {Dag.nonempty(tree) == True{} : Bool} & Return.Meaning(tree, goal, state),
  onward: @next: Return.ReturnTree -> @successor: Game.State -> Return.Meaning(next, goal, successor) ->
    {later(next)(successor) == True{} : Bool}) ->
  {Bank.resume(Bank.advance(tree, state, piece), later) == True{} : Bool}:
  (nonempty, valid) = ready
  resume_valid(Bank.advance(tree, state, piece), goal, later,
    advance_valid(tree, state, piece, goal, nonempty, valid), onward)

def run_meaning(+pieces: +List<Game.Piece>, +rows: +List<Bank.Row>, +tree: Return.ReturnTree, +state: Game.State,
  +closed: {Bank.closed(rows) == True{} : Bool}, meaning: Return.Meaning(tree, Return.Atlas{Bank.starts(rows)}, state)) ->
  {Bank.run(pieces, rows, tree)(state) == True{} : Bool}:
  match pieces:
    case Nil{}: {==}
    case Con{+piece, +rest}:
      run_ready(Bank.ready(rows, tree, state), Return.Atlas{Bank.starts(rows)}, state, piece,
        next => Bank.run(rest, rows, next), ready_valid(rows, tree, state, closed, meaning),
        next => successor => checked => run_meaning(rest, rows, next, successor, closed, checked))

def run_closed(+pieces: +List<Game.Piece>, +rows: +List<Bank.Row>, +tree: Return.ReturnTree, +state: Game.State,
  closed: {Bank.closed(rows) == True{} : Bool}, entry: {Return.check(tree, Return.Atlas{Bank.starts(rows)}, state) == True{} : Bool}) ->
  {Bank.run(pieces, rows, tree)(state) == True{} : Bool}:
  run_meaning(pieces, rows, tree, state, closed, ReturnProof.sound(tree, Return.Atlas{Bank.starts(rows)}, state, entry))
