import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Return.bend as Return
import ../Tetris/ReturnCursor.bend as Cursor
import ../Tetris/ReturnDag.bend as Dag
import ../Tetris/ReturnGraphBank.bend as Bank
import ../Tetris/SharedReturnGraph.bend as Shared
import ./Equality.bend as Equality
import ./Policy.bend as PolicyProof
import ./ReturnCursor.bend as CursorProof
import ./ReturnGraphBank.bend as BankProof

def same_starts(+roots: +List<Shared.Root>, +graph: +List<Dag.DagNode>) ->
  {Bank.starts(Shared.attach(roots, graph)) == Shared.starts(roots) : +List<Game.State>}:
  match roots:
    case Nil{}: {==}
    case Con{Shared.Root{+state, id, depth}, +rest}:
      Equal.cong(+List<Game.State>, +List<Game.State>, tail => Con{state, tail},
        Bank.starts(Shared.attach(rest, graph)), Shared.starts(rest), same_starts(rest, graph))

def root_checked(+graph: +List<Dag.DagNode>, +goal: Return.ReturnTarget, +state: Game.State, +id: Nat, +depth: Nat,
  all: {Dag.check(graph, goal) == True{} : Bool},
  root: {Dag.root_matches(state, depth, Cursor.as_node(Cursor.find(graph, id))) == True{} : Bool}) ->
  {Dag.accepts(graph, goal, id, state, depth) == True{} : Bool}:
  +cursor = Cursor.as_node(Cursor.find(graph, id))
  +node = Dag.lookup(id, graph)
  +agreed = CursorProof.agrees(graph, id)
  +match_cursor = Dag.root_matches(state, depth, cursor)
  +match_node = Dag.root_matches(state, depth, node)
  PolicyProof.and_intro(Dag.check(graph, goal), match_node, all,
    Equal.trans(Bool, match_node, match_cursor, True{},
      Equal.cong(Maybe<&2, Dag.DagNode>, Bool, found => Dag.root_matches(state, depth, found),
        node, cursor, Equal.sym(Maybe<&2, Dag.DagNode>, cursor, node, agreed)), root))

def attach_checked(+roots: +List<Shared.Root>, +graph: +List<Dag.DagNode>, +goal: Return.ReturnTarget,
  +all: {Dag.check(graph, goal) == True{} : Bool},
  +checked: {Shared.check_roots(roots, graph) == True{} : Bool}) ->
  {Bank.check(Shared.attach(roots, graph), goal) == True{} : Bool}:
  match roots:
    case Nil{}: {==}
    case Con{Shared.Root{+state, +id, +depth}, +rest}:
      +root = Dag.root_matches(state, depth, Cursor.as_node(Cursor.find(graph, id)))
      +rest_ok = Shared.check_roots(rest, graph)
      PolicyProof.and_intro(Dag.accepts(graph, goal, id, state, depth), Bank.check(Shared.attach(rest, graph), goal),
        root_checked(graph, goal, state, id, depth, all, Equality.and_left(root, rest_ok, checked)),
        attach_checked(rest, graph, goal, all, Equality.and_right(root, rest_ok, checked)))

def closed_checked(+roots: +List<Shared.Root>, +graph: +List<Dag.DagNode>,
  +closed: {Shared.closed(graph, roots) == True{} : Bool}) ->
  {Bank.closed(Shared.attach(roots, graph)) == True{} : Bool}:
  %Equal.sym(+List<Game.State>, Bank.starts(Shared.attach(roots, graph)), Shared.starts(roots), same_starts(roots, graph)) :
    {Bank.check(Shared.attach(roots, graph), Return.Atlas{_}) == True{} : Bool}
  +goal : Return.ReturnTarget = Return.Atlas{Shared.starts(roots)}
  +table = Dag.check(graph, goal)
  +root = Shared.check_roots(roots, graph)
  attach_checked(roots, graph, goal, Equality.and_left(table, root, closed), Equality.and_right(table, root, closed))

def run_new_game(+pieces: +List<Game.Piece>, +roots: +List<Shared.Root>, +graph: +List<Dag.DagNode>,
  +entry: +List<Dag.DagNode>, +id: Nat, +depth: Nat,
  closed: {Shared.closed(graph, roots) == True{} : Bool},
  accepted: {Dag.accepts(entry, Return.Atlas{Shared.starts(roots)}, id, Game.init(), depth) == True{} : Bool}) ->
  {Bank.run(pieces, Shared.attach(roots, graph), Cursor.find(entry, id)) == True{} : Bool}:
  +bank = Shared.attach(roots, graph)
  +from = Shared.starts(roots)
  +to = Bank.starts(bank)
  +matches = Equal.cong(+List<Game.State>, Bool, states => Dag.accepts(entry, Return.Atlas{states}, id, Game.init(), depth),
    to, from, same_starts(roots, graph))
  BankProof.run_closed(pieces, bank, entry, id, depth, Game.init(), closed_checked(roots, graph, closed),
    Equal.trans(Bool, Dag.accepts(entry, Return.Atlas{to}, id, Game.init(), depth),
      Dag.accepts(entry, Return.Atlas{from}, id, Game.init(), depth), True{}, matches, accepted))

def prefix_join(+count: Nat, +rows: +List<Dag.DagNode>, +goal: Return.ReturnTarget,
  +prefix: {Shared.check_prefix(count, rows, goal) == True{} : Bool},
  tail: {Dag.check(Shared.suffix(count, rows), goal) == True{} : Bool}) ->
  {Dag.check(rows, goal) == True{} : Bool}:
  match count rows:
    case 0n _: tail
    case 1n+p Nil{}: {==}
    case 1n+ +p Con{+row, +older}:
      +head = Dag.local(row, older, goal)
      +rest = Shared.check_prefix(p, older, goal)
      PolicyProof.and_intro(head, Dag.check(older, goal),
        Equality.and_left(head, rest, prefix),
        prefix_join(p, older, goal, Equality.and_right(head, rest, prefix), tail))
