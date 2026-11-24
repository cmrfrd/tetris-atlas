import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Equality.bend as Exact
import ../Tetris/Policy.bend as Policy
import ../Tetris/Return.bend as Return
import ../Tetris/ReturnCursor.bend as Cursor
import ../Tetris/ReturnDag.bend as Dag
import ../Tetris/ReturnGraphBank.bend as Bank
import ./Equality.bend as Equality
import ./Policy.bend as PolicyProof
import ./ReturnCursor.bend as CursorProof

def present(+found: Maybe<&2, Cursor.Cursor>, +state: Game.State, +goal: Return.ReturnTarget, depth: Nat,
  selected: Cursor.Selected(found, goal, state, depth)) -> Bank.Ready(found, state, goal):
  match found:
    case None{}: selected
    case Some{cursor}:
      (valid, actual, rank) = selected
      (valid, actual)

def open_ready(+graph: +List<Dag.DagNode>, +goal: Return.ReturnTarget, +root: Nat, +state: Game.State, +depth: Nat,
  checked: {Dag.accepts(graph, goal, root, state, depth) == True{} : Bool}) ->
  Bank.Ready(Cursor.find(graph, root), state, goal):
  present(Cursor.find(graph, root), state, goal, depth, CursorProof.open_checked(graph, goal, root, state, depth, checked))

def find_valid(+graph: +List<Dag.DagNode>, +rest: +List<Bank.Program>, +goal: Return.ReturnTarget,
  +state: Game.State, +key: Game.State, +root: Nat, +depth: Nat, same: Bool,
  compared: {Exact.state_same(state, key) == same : Bool},
  checked: {Dag.accepts(graph, goal, root, key, depth) == True{} : Bool},
  later: Unit -> Bank.Ready(Bank.lookup(rest, state), state, goal)) ->
  Bank.Ready(Bank.find_key(same, unit => Cursor.find(graph, root), unit => Bank.lookup(rest, state)), state, goal):
  match same:
    case False{}: later(Unit{})
    case True{}:
      %Equal.sym(Game.State, state, key, Equality.state_sound(state, key, compared)) :
        Bank.Ready(Cursor.find(graph, root), _, goal)
      open_ready(graph, goal, root, key, depth, checked)

def lookup_checked(+bank: +List<Bank.Program>, +goal: Return.ReturnTarget, +state: Game.State,
  +checked: {Bank.check(bank, goal) == True{} : Bool}, member: Policy.Member(state, Bank.starts(bank))) ->
  Bank.Ready(Bank.lookup(bank, state), state, goal):
  match bank:
    case Nil{}: Empty.absurd(Bank.Ready(Bank.lookup([], state), state, goal), member)
    case Con{Bank.Program{+key, +graph, +root, +depth}, +rest}:
      match member:
        case Inl{+same}:
          %Equal.sym(Bool, Exact.state_same(state, key), True{}, Equality.state_complete(state, key, same)) :
            Bank.Ready(Bank.find_key(_, unit => Cursor.find(graph, root), unit => Bank.lookup(rest, state)), state, goal)
          %Equal.sym(Game.State, state, key, same) : Bank.Ready(Cursor.find(graph, root), _, goal)
          open_ready(graph, goal, root, key, depth,
            Equality.and_left(Dag.accepts(graph, goal, root, key, depth), Bank.check(rest, goal), checked))
        case Inr{later}:
          find_valid(graph, rest, goal, state, key, root, depth, Exact.state_same(state, key), {==},
            Equality.and_left(Dag.accepts(graph, goal, root, key, depth), Bank.check(rest, goal), checked),
            unit => lookup_checked(rest, goal, state,
              Equality.and_right(Dag.accepts(graph, goal, root, key, depth), Bank.check(rest, goal), checked), later))

def restart(+bank: +List<Bank.Program>, +state: Game.State,
  closed: {Bank.closed(bank) == True{} : Bool},
  checked: {Return.check(Return.Finish{}, Return.Atlas{Bank.starts(bank)}, state) == True{} : Bool}) ->
  Bank.Ready(Bank.lookup(bank, state), state, Return.Atlas{Bank.starts(bank)}):
  lookup_checked(bank, Return.Atlas{Bank.starts(bank)}, state, closed,
    PolicyProof.member_sound(Bank.starts(bank), state,
      Equality.and_right(Policy.node_valid(state), Policy.member(state, Bank.starts(bank)), checked)))

def resume_checked(+step: Cursor.Step, +bank: +List<Bank.Program>, +depth: Nat, later: Maybe<&2, Cursor.Cursor> -> Bool,
  closed: {Bank.closed(bank) == True{} : Bool}, checked: Cursor.Good(step, Return.Atlas{Bank.starts(bank)}, depth),
  onward: @found: Maybe<&2, Cursor.Cursor> -> @state: Game.State -> Bank.Ready(found, state, Return.Atlas{Bank.starts(bank)}) ->
    {later(found) == True{} : Bool}) -> {Bank.resume(step, bank, later) == True{} : Bool}:
  match step:
    case Cursor.Unavailable{}: {==}
    case Cursor.Failed{}: Empty.absurd({False{} == True{} : Bool}, checked)
    case Cursor.Reached{+state}:
      (last, target) = checked
      onward(Bank.lookup(bank, state), state, restart(bank, state, closed, target))
    case Cursor.Advanced{+state, +cursor}:
      (valid, actual, rank) = checked
      onward(Some{cursor}, state, (valid, actual))

def run_ready(+pieces: +List<Game.Piece>, +bank: +List<Bank.Program>, +found: Maybe<&2, Cursor.Cursor>, +state: Game.State,
  +closed: {Bank.closed(bank) == True{} : Bool}, ready: Bank.Ready(found, state, Return.Atlas{Bank.starts(bank)})) ->
  {Bank.run(pieces, bank, found) == True{} : Bool}:
  match pieces found:
    case Nil{} _: {==}
    case Con{piece, rest} None{}: Empty.absurd({False{} == True{} : Bool}, ready)
    case Con{+piece, +rest} Some{+cursor}:
      (valid, physical) = ready
      resume_checked(Cursor.advance(cursor, piece), bank, Dag.rank(Cursor.node(cursor)), next => Bank.run(rest, bank, next),
        closed, CursorProof.advance_valid(cursor, piece, Return.Atlas{Bank.starts(bank)}, valid),
        next => next_state => accepted => run_ready(rest, bank, next, next_state, closed, accepted))

def run_closed(+pieces: +List<Game.Piece>, +bank: +List<Bank.Program>, +graph: +List<Dag.DagNode>, +root: Nat,
  +depth: Nat, +state: Game.State, closed: {Bank.closed(bank) == True{} : Bool},
  entry: {Dag.accepts(graph, Return.Atlas{Bank.starts(bank)}, root, state, depth) == True{} : Bool}) ->
  {Bank.run(pieces, bank, Cursor.find(graph, root)) == True{} : Bool}:
  run_ready(pieces, bank, Cursor.find(graph, root), state, closed,
    open_ready(graph, Return.Atlas{Bank.starts(bank)}, root, state, depth, entry))
