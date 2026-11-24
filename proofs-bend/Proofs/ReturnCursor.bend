import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Equality.bend as Exact
import ../Tetris/Policy.bend as Policy
import ../Tetris/Return.bend as Return
import ../Tetris/ReturnDag.bend as Dag
import ../Tetris/ReturnCursor.bend as Cursor
import ./Arithmetic.bend as Arithmetic
import ./Equality.bend as Equality
import ./ReturnDag.bend as DagProof

def agrees_choice(same: Bool, +row: Dag.DagNode, older: +List<Dag.DagNode>, +found: Maybe<&2, Cursor.Cursor>,
  +lookup: Maybe<&2, Dag.DagNode>, agreed: {Cursor.as_node(found) == lookup : Maybe<&2, Dag.DagNode>}) ->
  {Cursor.as_node(Cursor.choose(same, Cursor.Cursor{row, older}, unit => found)) ==
    Dag.choose(same, row, lookup) : Maybe<&2, Dag.DagNode>}:
  match same:
    case True{}: {==}
    case False{}: agreed

def agrees(+rows: +List<Dag.DagNode>, +id: Nat) ->
  {Cursor.as_node(Cursor.find(rows, id)) == Dag.lookup(id, rows) : Maybe<&2, Dag.DagNode>}:
  match rows:
    case Nil{}: {==}
    case Con{+row, +rest}:
      agrees_choice(Nat.is_eq(id, Dag.identity(row)), row, rest, Cursor.find(rest, id), Dag.lookup(id, rest), agrees(rest, id))

def FoundValid(found: Maybe<&2, Cursor.Cursor>, +goal: Return.ReturnTarget) -> Type:
  match found:
    case None{}: Unit
    case Some{cursor}: {Cursor.valid(cursor, goal) == True{} : Bool}

def choose_valid(same: Bool, +cursor: Cursor.Cursor, +goal: Return.ReturnTarget,
  +rest: Maybe<&2, Cursor.Cursor>, current: {Cursor.valid(cursor, goal) == True{} : Bool},
  later: FoundValid(rest, goal)) -> FoundValid(Cursor.choose(same, cursor, unit => rest), goal):
  match same:
    case True{}: current
    case False{}: later

def found_valid(+rows: +List<Dag.DagNode>, +id: Nat, +goal: Return.ReturnTarget,
  +checked: {Dag.check(rows, goal) == True{} : Bool}) -> FoundValid(Cursor.find(rows, id), goal):
  match rows:
    case Nil{}: Unit{}
    case Con{+row, +rest}:
      choose_valid(Nat.is_eq(id, Dag.identity(row)), Cursor.Cursor{row, rest}, goal, Cursor.find(rest, id),
        checked, found_valid(rest, id, goal, Equality.and_right(Dag.local(row, rest, goal), Dag.check(rest, goal), checked)))

def root_valid(+found: Maybe<&2, Cursor.Cursor>, +goal: Return.ReturnTarget, +state: Game.State, +depth: Nat,
  +match_root: {Dag.root_matches(state, depth, Cursor.as_node(found)) == True{} : Bool},
  valid: FoundValid(found, goal)) -> Cursor.Selected(found, goal, state, depth):
  match found:
    case None{}: Arithmetic.false_true(match_root)
    case Some{+cursor}:
      +node = Cursor.node(cursor)
      +board = Exact.state_same(state, Dag.origin(node))
      +rank = Nat.is_eq(depth, Dag.rank(node))
      (valid,
        Equal.sym(Game.State, state, Dag.origin(node), Equality.state_sound(state, Dag.origin(node), Equality.and_left(board, rank, match_root))),
        Equal.sym(Nat, depth, Dag.rank(node), DagProof.nat_sound(depth, Dag.rank(node), Equality.and_right(board, rank, match_root))))

def open_checked(+rows: +List<Dag.DagNode>, +goal: Return.ReturnTarget, +id: Nat, +state: Game.State, +depth: Nat,
  +checked: {Dag.accepts(rows, goal, id, state, depth) == True{} : Bool}) ->
  Cursor.Selected(Cursor.find(rows, id), goal, state, depth):
  +all = Dag.check(rows, goal)
  +root = Dag.root_matches(state, depth, Dag.lookup(id, rows))
  root_valid(Cursor.find(rows, id), goal, state, depth,
    Equal.trans(Bool, Dag.root_matches(state, depth, Cursor.as_node(Cursor.find(rows, id))), root, True{},
      Equal.cong(Maybe<&2, Dag.DagNode>, Bool, found => Dag.root_matches(state, depth, found),
        Cursor.as_node(Cursor.find(rows, id)), Dag.lookup(id, rows), agrees(rows, id)), Equality.and_right(all, root, checked)),
    found_valid(rows, id, goal, Equality.and_left(all, root, checked)))

def linked_valid(+found: Maybe<&2, Cursor.Cursor>, +state: Game.State, +goal: Return.ReturnTarget, +depth: Nat,
  +checked: {Dag.referenced(Cursor.previous(depth), state, Cursor.as_node(found)) == True{} : Bool},
  valid: FoundValid(found, goal)) -> Cursor.Good(Cursor.linked(found, state), goal, depth):
  match found:
    case None{}: Arithmetic.false_true(checked)
    case Some{+cursor}:
      +node = Cursor.node(cursor)
      +rank = Nat.is_eq(Dag.rank(node), Cursor.previous(depth))
      +board = Exact.state_same(Dag.origin(node), state)
      (valid,
        Equality.state_sound(Dag.origin(node), state, Equality.and_right(rank, board, checked)),
        DagProof.nat_sound(Dag.rank(node), Cursor.previous(depth), Equality.and_left(rank, board, checked)))

def resume_valid(+depth: Nat, +ref: Nat, +state: Game.State, +older: +List<Dag.DagNode>, +goal: Return.ReturnTarget,
  checked: {Dag.continuation(depth, ref, state, older, goal) == True{} : Bool},
  all: {Dag.check(older, goal) == True{} : Bool}) -> Cursor.Good(Cursor.resume(older, ref, state), goal, depth):
  match depth ref:
    case 1n 0n: ({==}, checked)
    case 0n _: Empty.absurd(Cursor.Good(Cursor.resume(older, ref, state), goal, 0n), Arithmetic.false_true(checked))
    case 1n 1n+p: Empty.absurd(Cursor.Good(Cursor.resume(older, 1n+p, state), goal, 1n), Arithmetic.false_true(checked))
    case 1n+1n+d 0n: Empty.absurd(Cursor.Good(Cursor.resume(older, 0n, state), goal, 1n+1n+d), Arithmetic.false_true(checked))
    case 1n+1n+ +d 1n+ +p:
      +found = Cursor.find(older, 1n+p)
      linked_valid(found, state, goal, 1n+1n+d,
        Equal.trans(Bool, Dag.referenced(1n+d, state, Cursor.as_node(found)),
          Dag.referenced(1n+d, state, Dag.lookup(1n+p, older)), True{},
          Equal.cong(Maybe<&2, Dag.DagNode>, Bool, pick => Dag.referenced(1n+d, state, pick),
            Cursor.as_node(found), Dag.lookup(1n+p, older), agrees(older, 1n+p)), checked),
        found_valid(older, 1n+p, goal, all))

def after_valid(+actual: Game.Outcome, +depth: Nat, +ref: Nat, +older: +List<Dag.DagNode>, +goal: Return.ReturnTarget,
  checked: {Dag.outcome(depth, ref, older, goal, actual) == True{} : Bool},
  all: {Dag.check(older, goal) == True{} : Bool}) -> Cursor.Good(Cursor.after(older, ref, actual), goal, depth):
  match actual:
    case Game.Invalid{}: Arithmetic.false_true(checked)
    case Game.TopOut{}: Arithmetic.false_true(checked)
    case Game.Played{state, lines}: resume_valid(depth, ref, state, older, goal, checked, all)

def reply_valid(+edge: Dag.DagEdge, +drawn: Maybe<&2, Game.Turn>, +depth: Nat, +older: +List<Dag.DagNode>, +goal: Return.ReturnTarget,
  checked: {Dag.edge(depth, edge, older, goal, drawn) == True{} : Bool},
  all: {Dag.check(older, goal) == True{} : Bool}) -> Cursor.Good(Cursor.reply(older, edge, drawn), goal, depth):
  match edge drawn:
    case _ None{}: Unit{}
    case Dag.DagEdge{+code, +ref} Some{+turn}:
      +actual = Policy.play_move(turn, Dag.move(code))
      after_valid(actual, depth, ref, older, goal, Equality.and_right(Nat.is_lt(code, 40n),
        Dag.outcome(depth, ref, older, goal, actual), checked), all)

def among(piece: Game.Piece, +o: Dag.DagEdge, +i: Dag.DagEdge, +s: Dag.DagEdge, +z: Dag.DagEdge, +t: Dag.DagEdge, +l: Dag.DagEdge, +j: Dag.DagEdge,
  +state: Game.State, +depth: Nat, +older: +List<Dag.DagNode>, +goal: Return.ReturnTarget,
    c0: {Dag.edge(depth, o, older, goal, Game.draw(state, Game.O{})) == True{} : Bool},
    c1: {Dag.edge(depth, i, older, goal, Game.draw(state, Game.I{})) == True{} : Bool},
    c2: {Dag.edge(depth, s, older, goal, Game.draw(state, Game.S{})) == True{} : Bool},
    c3: {Dag.edge(depth, z, older, goal, Game.draw(state, Game.Z{})) == True{} : Bool},
    c4: {Dag.edge(depth, t, older, goal, Game.draw(state, Game.T{})) == True{} : Bool},
    c5: {Dag.edge(depth, l, older, goal, Game.draw(state, Game.L{})) == True{} : Bool},
    c6: {Dag.edge(depth, j, older, goal, Game.draw(state, Game.J{})) == True{} : Bool}) ->
  {Dag.edge(depth, Cursor.select(piece, o, i, s, z, t, l, j), older, goal, Game.draw(state, piece)) == True{} : Bool}:
  match piece:
    case Game.O{}: c0
    case Game.I{}: c1
    case Game.S{}: c2
    case Game.Z{}: c3
    case Game.T{}: c4
    case Game.L{}: c5
    case Game.J{}: c6

def selected_valid(+piece: Game.Piece, +o: Dag.DagEdge, +i: Dag.DagEdge, +s: Dag.DagEdge, +z: Dag.DagEdge, +t: Dag.DagEdge, +l: Dag.DagEdge, +j: Dag.DagEdge,
  +state: Game.State, +depth: Nat, +older: +List<Dag.DagNode>, +goal: Return.ReturnTarget,
  +checked: {Return.all(
    Dag.edge(depth, o, older, goal, Game.draw(state, Game.O{})),
    Dag.edge(depth, i, older, goal, Game.draw(state, Game.I{})),
    Dag.edge(depth, s, older, goal, Game.draw(state, Game.S{})),
    Dag.edge(depth, z, older, goal, Game.draw(state, Game.Z{})),
    Dag.edge(depth, t, older, goal, Game.draw(state, Game.T{})),
    Dag.edge(depth, l, older, goal, Game.draw(state, Game.L{})),
    Dag.edge(depth, j, older, goal, Game.draw(state, Game.J{}))) == True{} : Bool}) ->
  {Dag.edge(depth, Cursor.select(piece, o, i, s, z, t, l, j), older, goal, Game.draw(state, piece)) == True{} : Bool}:
  +b0 = Dag.edge(depth, o, older, goal, Game.draw(state, Game.O{}))
  +b1 = Dag.edge(depth, i, older, goal, Game.draw(state, Game.I{}))
  +b2 = Dag.edge(depth, s, older, goal, Game.draw(state, Game.S{}))
  +b3 = Dag.edge(depth, z, older, goal, Game.draw(state, Game.Z{}))
  +b4 = Dag.edge(depth, t, older, goal, Game.draw(state, Game.T{}))
  +b5 = Dag.edge(depth, l, older, goal, Game.draw(state, Game.L{}))
  +b6 = Dag.edge(depth, j, older, goal, Game.draw(state, Game.J{}))
  +tail1 = Bool.and(b1, Bool.and(b2, Bool.and(b3, Bool.and(b4, Bool.and(b5, b6)))))
  +tail2 = Bool.and(b2, Bool.and(b3, Bool.and(b4, Bool.and(b5, b6))))
  +tail3 = Bool.and(b3, Bool.and(b4, Bool.and(b5, b6)))
  +tail4 = Bool.and(b4, Bool.and(b5, b6))
  +tail5 = Bool.and(b5, b6)
  +tail6 = b6
  e0 = Equality.and_left(b0, tail1, checked)
  +r0 = Equality.and_right(b0, tail1, checked)
  e1 = Equality.and_left(b1, tail2, r0)
  +r1 = Equality.and_right(b1, tail2, r0)
  e2 = Equality.and_left(b2, tail3, r1)
  +r2 = Equality.and_right(b2, tail3, r1)
  e3 = Equality.and_left(b3, tail4, r2)
  +r3 = Equality.and_right(b3, tail4, r2)
  e4 = Equality.and_left(b4, tail5, r3)
  +r4 = Equality.and_right(b4, tail5, r3)
  e5 = Equality.and_left(b5, tail6, r4)
  +r5 = Equality.and_right(b5, tail6, r4)
  among(piece, o, i, s, z, t, l, j, state, depth, older, goal, e0, e1, e2, e3, e4, e5, r5)

def advance_valid(+cursor: Cursor.Cursor, +piece: Game.Piece, +goal: Return.ReturnTarget,
  +checked: {Cursor.valid(cursor, goal) == True{} : Bool}) ->
  Cursor.Good(Cursor.advance(cursor, piece), goal, Dag.rank(Cursor.node(cursor))):
  match cursor:
    case Cursor.Cursor{Dag.DagNode{+id, +depth, +state, +o, +i, +s, +z, +t, +l, +j}, +older}:
      +row : Dag.DagNode = Dag.DagNode{id, depth, state, o, i, s, z, t, l, j}
      +all = Dag.check(older, goal)
      +verified = Equality.and_left(Dag.local(row, older, goal), all, checked)
      +replies = Return.all(
        Dag.edge(depth, o, older, goal, Game.draw(state, Game.O{})),
        Dag.edge(depth, i, older, goal, Game.draw(state, Game.I{})),
        Dag.edge(depth, s, older, goal, Game.draw(state, Game.S{})),
        Dag.edge(depth, z, older, goal, Game.draw(state, Game.Z{})),
        Dag.edge(depth, t, older, goal, Game.draw(state, Game.T{})),
        Dag.edge(depth, l, older, goal, Game.draw(state, Game.L{})),
        Dag.edge(depth, j, older, goal, Game.draw(state, Game.J{})))
      +rank = Nat.is_lt(0n, depth)
      +admitted = Policy.node_valid(state)
      +ranked = Equality.and_right(Dag.ordered(id, older), Bool.and(rank, Bool.and(admitted, replies)), verified)
      +well_formed = Equality.and_right(rank, Bool.and(admitted, replies), ranked)
      reply_valid(Cursor.select(piece, o, i, s, z, t, l, j), Game.draw(state, piece), depth, older, goal,
        selected_valid(piece, o, i, s, z, t, l, j, state, depth, older, goal,
          Equality.and_right(admitted, replies, well_formed)),
        Equality.and_right(Dag.local(row, older, goal), all, checked))
