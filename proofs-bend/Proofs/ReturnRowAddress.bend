import Base
import ../Tetris/Game.bend as Game
import ../Rules/Policy.bend as Policy
import ../Rules/Return.bend as Return
import ../Rules/ReturnCursor.bend as Cursor
import ../Rules/ReturnDag.bend as Dag
import ../Rules/ReturnRowAddress.bend as Row
import ./Arithmetic.bend as Arithmetic
import ./Equality.bend as Equality
import ./ReturnDag.bend as DagProof

def HeadId(rows: +List<Dag.DagNode>) -> Type:
  match rows:
    case Nil{}: Unit
    case Con{head, older}: {Dag.identity(head) == 1n+Row.length(older) : Nat}

def succ(n: Nat) -> Nat:
  1n+n

def next_id(+id: Nat, +older: +List<Dag.DagNode>, ordered: {Dag.ordered(id, older) == True{} : Bool},
  previous: HeadId(older)) -> {id == 1n+Row.length(older) : Nat}:
  match id older:
    case 0n _: Empty.absurd({0n == 1n+Row.length(older) : Nat}, Arithmetic.false_true(ordered))
    case 1n+ +p Nil{}: Equal.cong(Nat, Nat, n => 1n+n, p, 0n, DagProof.nat_sound(p, 0n, ordered))
    case 1n+ +p Con{+head, +rest}:
      +old = Dag.identity(head)
      +length = succ(Row.length(rest))
      Equal.cong(Nat, Nat, n => 1n+n, p, length,
        Equal.trans(Nat, p, old, length, DagProof.nat_sound(p, old, ordered), previous))

def ordered_of(+row: Dag.DagNode, +older: +List<Dag.DagNode>, +goal: Return.ReturnTarget,
  checked: {Dag.local(row, older, goal) == True{} : Bool}) ->
  {Dag.ordered(Dag.identity(row), older) == True{} : Bool}:
  match row:
    case Dag.DagNode{+id, +depth, +state, o, i, s, z, t, l, j}:
      Equality.and_left(Dag.ordered(id, older), Bool.and(Nat.is_lt(0n, depth), Bool.and(Policy.node_valid(state),
        Return.all(Dag.edge(depth, o, older, goal, Game.draw(state, Game.O{})),
          Dag.edge(depth, i, older, goal, Game.draw(state, Game.I{})),
          Dag.edge(depth, s, older, goal, Game.draw(state, Game.S{})),
          Dag.edge(depth, z, older, goal, Game.draw(state, Game.Z{})),
          Dag.edge(depth, t, older, goal, Game.draw(state, Game.T{})),
          Dag.edge(depth, l, older, goal, Game.draw(state, Game.L{})),
          Dag.edge(depth, j, older, goal, Game.draw(state, Game.J{}))))), checked)

def head_id(+rows: +List<Dag.DagNode>, +goal: Return.ReturnTarget,
  +checked: {Dag.check(rows, goal) == True{} : Bool}) -> HeadId(rows):
  match rows:
    case Nil{}: Unit{}
    case Con{+row, +older}:
      +local = Dag.local(row, older, goal)
      +suffix = Dag.check(older, goal)
      next_id(Dag.identity(row), older, ordered_of(row, older, goal, Equality.and_left(local, suffix, checked)),
        head_id(older, goal, Equality.and_right(local, suffix, checked)))

def eq_refl(+id: Nat) -> {Nat.is_eq(id, id) == True{} : Bool}:
  match id:
    case 0n: {==}
    case 1n+p: eq_refl(p)

def smaller_different(+id: Nat, +skip: Nat) -> {Nat.is_eq(id, 1n+Nat.add(skip, id)) == False{} : Bool}:
  match id:
    case 0n: {==}
    case 1n+ +p:
      %Equal.sym(Nat, Nat.add(skip, 1n+p), 1n+Nat.add(skip, p), Arithmetic.add_succ(skip, p)) :
        {Nat.is_eq(1n+p, 1n+_) == False{} : Bool}
      smaller_different(p, skip)

def pred(n: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p: p

def positional(+skip: Nat, +rows: +List<Dag.DagNode>, +id: Nat, +goal: Return.ReturnTarget,
  +checked: {Dag.check(rows, goal) == True{} : Bool}, +sized: {Row.length(rows) == Nat.add(skip, 1n+id) : Nat}) ->
  {Cursor.find(rows, 1n+id) == Row.at(skip, rows) : Maybe<&2, Cursor.Cursor>}:
  match skip rows:
    case _ Nil{}: {==}
    case 0n Con{+head, +older}:
      +key = Dag.identity(head)
      +count = succ(Row.length(older))
      +known = Equal.trans(Nat, key, count, 1n+id, head_id(Con{head, older}, goal, checked), sized)
      %Equal.sym(Nat, key, 1n+id, known) :
        {Cursor.choose(Nat.is_eq(1n+id, _), Cursor.Cursor{head, older}, unit => Cursor.find(older, 1n+id)) ==
          Some{Cursor.Cursor{head, older}} : Maybe<&2, Cursor.Cursor>}
      %Equal.sym(Bool, Nat.is_eq(1n+id, 1n+id), True{}, eq_refl(1n+id)) :
        {Cursor.choose(_, Cursor.Cursor{head, older}, unit => Cursor.find(older, 1n+id)) ==
          Some{Cursor.Cursor{head, older}} : Maybe<&2, Cursor.Cursor>}
      {==}
    case 1n+ +p Con{+head, +older}:
      +key = Dag.identity(head)
      +count = succ(Row.length(older))
      +target = succ(Nat.add(p, 1n+id))
      +known = Equal.trans(Nat, key, count, target, head_id(Con{head, older}, goal, checked), sized)
      %Equal.sym(Nat, key, target, known) :
        {Cursor.choose(Nat.is_eq(1n+id, _), Cursor.Cursor{head, older}, unit => Cursor.find(older, 1n+id)) ==
          Row.at(p, older) : Maybe<&2, Cursor.Cursor>}
      %Equal.sym(Bool, Nat.is_eq(1n+id, target), False{}, smaller_different(1n+id, p)) :
        {Cursor.choose(_, Cursor.Cursor{head, older}, unit => Cursor.find(older, 1n+id)) ==
          Row.at(p, older) : Maybe<&2, Cursor.Cursor>}
      positional(p, older, id, goal, Equality.and_right(Dag.local(head, older, goal), Dag.check(older, goal), checked),
        Equal.cong(Nat, Nat, n => pred(n), count, target, sized))

def sub_zero(+n: Nat) -> {Nat.sub(n, 0n) == n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p: {==}

def subtract_added(+skip: Nat, +id: Nat) -> {Nat.sub(Nat.add(skip, id), id) == skip : Nat}:
  match id:
    case 0n:
      %Equal.sym(Nat, Nat.add(skip, 0n), skip, Arithmetic.add_zero(skip)) : {Nat.sub(_, 0n) == skip : Nat}
      sub_zero(skip)
    case 1n+ +p:
      %Equal.sym(Nat, Nat.add(skip, 1n+p), 1n+Nat.add(skip, p), Arithmetic.add_succ(skip, p)) :
        {Nat.sub(_, 1n+p) == skip : Nat}
      subtract_added(skip, p)

def address(+skip: Nat, +rows: +List<Dag.DagNode>, +id: Nat, +goal: Return.ReturnTarget,
  checked: {Dag.check(rows, goal) == True{} : Bool}, +sized: {Row.length(rows) == Nat.add(skip, 1n+id) : Nat}) ->
  {Cursor.find(rows, 1n+id) == Row.at(Nat.sub(Row.length(rows), 1n+id), rows) : Maybe<&2, Cursor.Cursor>}:
  %Equal.sym(Nat, Row.length(rows), Nat.add(skip, 1n+id), sized) :
    {Cursor.find(rows, 1n+id) == Row.at(Nat.sub(_, 1n+id), rows) : Maybe<&2, Cursor.Cursor>}
  %Equal.sym(Nat, Nat.sub(Nat.add(skip, 1n+id), 1n+id), skip, subtract_added(skip, 1n+id)) :
    {Cursor.find(rows, 1n+id) == Row.at(_, rows) : Maybe<&2, Cursor.Cursor>}
  positional(skip, rows, id, goal, checked, sized)
