import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ./Equality.bend as Equality
import ./Arithmetic.bend as A
import ./FullClear.bend as FullClear
import ./Bag.bend as Bag

def outcome_sound(+nodes: +List<G.State>, +outcome: G.Outcome, checked: {P.good_outcome(nodes, outcome) == True{} : Bool}) -> P.GoodOutcome(nodes, outcome):
  match outcome:
    case G.Invalid{}: A.false_true(checked)
    case G.TopOut{}: A.false_true(checked)
    case G.Played{state, lines}: checked

def outcome_complete(+nodes: +List<G.State>, +outcome: G.Outcome, good: P.GoodOutcome(nodes, outcome)) -> {P.good_outcome(nodes, outcome) == True{} : Bool}:
  match outcome:
    case G.Invalid{}: Empty.absurd({False{} == True{} : Bool}, good)
    case G.TopOut{}: Empty.absurd({False{} == True{} : Bool}, good)
    case G.Played{state, lines}: good

def draw_sound(+policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +drawn: Maybe<&2, G.Turn>, checked: {P.good_draw(policy, nodes, drawn) == True{} : Bool}) -> P.GoodDraw(policy, nodes, drawn):
  match drawn:
    case None{}: Unit{}
    case Some{turn}: outcome_sound(nodes, P.respond(policy, turn), checked)

def draw_complete(+policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +drawn: Maybe<&2, G.Turn>, good: P.GoodDraw(policy, nodes, drawn)) -> {P.good_draw(policy, nodes, drawn) == True{} : Bool}:
  match drawn:
    case None{}: {==}
    case Some{turn}: outcome_complete(nodes, P.respond(policy, turn), good)

def and_intro(+a: Bool, +b: Bool, left: {a == True{} : Bool}, right: {b == True{} : Bool}) -> {Bool.and(a, b) == True{} : Bool}:
  Equal.trans(Bool, Bool.and(a, b), b, True{}, Equal.cong(Bool, Bool, value => Bool.and(value, b), a, True{}, left), right)

def local_sound(+policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +state: G.State,
  +checked: {P.predecessor(policy, nodes, state) == True{} : Bool}) -> P.Local(policy, nodes, state):
  +e0 = Equality.and_left(P.good_draw(policy, nodes, G.draw(state, G.O{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.I{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.S{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{})))))), checked)
  +r0 = Equality.and_right(P.good_draw(policy, nodes, G.draw(state, G.O{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.I{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.S{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{})))))), checked)
  +e1 = Equality.and_left(P.good_draw(policy, nodes, G.draw(state, G.I{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.S{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{}))))), r0)
  +r1 = Equality.and_right(P.good_draw(policy, nodes, G.draw(state, G.I{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.S{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{}))))), r0)
  +e2 = Equality.and_left(P.good_draw(policy, nodes, G.draw(state, G.S{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{})))), r1)
  +r2 = Equality.and_right(P.good_draw(policy, nodes, G.draw(state, G.S{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{})))), r1)
  +e3 = Equality.and_left(P.good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{}))), r2)
  +r3 = Equality.and_right(P.good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{}))), r2)
  +e4 = Equality.and_left(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{})), r3)
  +r4 = Equality.and_right(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{})), r3)
  +e5 = Equality.and_left(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{}), r4)
  +r5 = Equality.and_right(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{}), r4)
  +e6 = Equality.and_left(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{}, r5)
  (draw_sound(policy, nodes, G.draw(state, G.O{}), e0), draw_sound(policy, nodes, G.draw(state, G.I{}), e1), draw_sound(policy, nodes, G.draw(state, G.S{}), e2), draw_sound(policy, nodes, G.draw(state, G.Z{}), e3), draw_sound(policy, nodes, G.draw(state, G.T{}), e4), draw_sound(policy, nodes, G.draw(state, G.L{}), e5), draw_sound(policy, nodes, G.draw(state, G.J{}), e6))

def local_complete(+policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +state: G.State, local: P.Local(policy, nodes, state)) ->
  {P.predecessor(policy, nodes, state) == True{} : Bool}:
  match local:
    case (a, b, c, d, e, f, g):
      and_intro(P.good_draw(policy, nodes, G.draw(state, G.O{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.I{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.S{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{})))))), draw_complete(policy, nodes, G.draw(state, G.O{}), a), and_intro(P.good_draw(policy, nodes, G.draw(state, G.I{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.S{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{}))))), draw_complete(policy, nodes, G.draw(state, G.I{}), b), and_intro(P.good_draw(policy, nodes, G.draw(state, G.S{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{})))), draw_complete(policy, nodes, G.draw(state, G.S{}), c), and_intro(P.good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{}))), draw_complete(policy, nodes, G.draw(state, G.Z{}), d), and_intro(P.good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{})), draw_complete(policy, nodes, G.draw(state, G.T{}), e), and_intro(P.good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{}), draw_complete(policy, nodes, G.draw(state, G.L{}), f), and_intro(P.good_draw(policy, nodes, G.draw(state, G.J{})), True{}, draw_complete(policy, nodes, G.draw(state, G.J{}), g), {==})))))))

def pick(+policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +state: G.State, +piece: G.Piece, local: P.Local(policy, nodes, state)) ->
  P.GoodDraw(policy, nodes, G.draw(state, piece)):
  match piece:
    case G.O{}:
      (a, b, c, d, e, f, g) = local
      a
    case G.I{}:
      (a, b, c, d, e, f, g) = local
      b
    case G.S{}:
      (a, b, c, d, e, f, g) = local
      c
    case G.Z{}:
      (a, b, c, d, e, f, g) = local
      d
    case G.T{}:
      (a, b, c, d, e, f, g) = local
      e
    case G.L{}:
      (a, b, c, d, e, f, g) = local
      f
    case G.J{}:
      (a, b, c, d, e, f, g) = local
      g

def member_choose(+state: G.State, +head: G.State, +tail: +List<G.State>, same: Bool,
  aligned: {E.state_same(state, head) == same : Bool}, checked: {P.member_next(same, unit => P.member(state, tail)) == True{} : Bool},
  recurse: {P.member(state, tail) == True{} : Bool} -> P.Member(state, tail)) -> P.Member(state, Con{head, tail}):
  match same:
    case True{}: Inl{Equality.state_sound(state, head, aligned)}
    case False{}: Inr{recurse(checked)}

def member_sound(+nodes: +List<G.State>, +state: G.State, checked: {P.member(state, nodes) == True{} : Bool}) -> P.Member(state, nodes):
  match nodes:
    case Nil{}: A.false_true(checked)
    case Con{+head, +tail}:
      member_choose(state, head, tail, E.state_same(state, head), {==}, checked, later => member_sound(tail, state, later))

def member_from_tail(same: Bool, otherwise: Unit -> Bool, found: {otherwise(Unit{}) == True{} : Bool}) ->
  {P.member_next(same, otherwise) == True{} : Bool}:
  match same:
    case True{}: {==}
    case False{}: found

def member_complete(+nodes: +List<G.State>, +state: G.State, found: P.Member(state, nodes)) ->
  {P.member(state, nodes) == True{} : Bool}:
  match nodes:
    case Nil{}: Empty.absurd({False{} == True{} : Bool}, found)
    case Con{+head, +tail}:
      match found:
        case Inl{equal}:
          %Equal.sym(Bool, E.state_same(state, head), True{}, Equality.state_complete(state, head, equal)) :
            {P.member_next(_, unit => P.member(state, tail)) == True{} : Bool}
          {==}
        case Inr{later}:
          member_from_tail(E.state_same(state, head), unit => P.member(state, tail), member_complete(tail, state, later))

def choose_first(+turn: G.Turn, +key: G.Turn, +move: P.AtlasMove, +tail: +List<P.AtlasRule>,
  same: {P.turn_same(turn, key) == True{} : Bool}) ->
  {P.choose(Con{P.AtlasRule{key, move}, tail}, turn) == move : P.AtlasMove}:
  %Equal.sym(Bool, P.turn_same(turn, key), True{}, same) :
    {P.choose_if(move, unit => P.choose(tail, turn), _) == move : P.AtlasMove}
  {==}

def entries_sound(+todo: +List<G.State>, +policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +state: G.State,
  checked: {P.check_entries(policy, nodes, todo) == True{} : Bool}, membership: P.Member(state, todo)) ->
  {P.entry_check(policy, nodes, state) == True{} : Bool}:
  match todo:
    case Nil{}: Empty.absurd({P.entry_check(policy, nodes, state) == True{} : Bool}, membership)
    case Con{+head, +tail}:
      match membership:
        case Inl{same}:
          %Equal.sym(G.State, state, head, same) : {P.entry_check(policy, nodes, _) == True{} : Bool}
          Equality.and_left(P.entry_check(policy, nodes, head), P.check_entries(policy, nodes, tail), checked)
        case Inr{later}:
          entries_sound(tail, policy, nodes, state, Equality.and_right(P.entry_check(policy, nodes, head), P.check_entries(policy, nodes, tail), checked), later)

def closed_piece(+policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +state: G.State, +piece: G.Piece,
  checked: {P.closed_check(policy, nodes) == True{} : Bool}, membership: {P.member(state, nodes) == True{} : Bool}) ->
  P.GoodDraw(policy, nodes, G.draw(state, piece)):
  pick(policy, nodes, state, piece, local_sound(policy, nodes, state,
    Equality.and_right(P.node_valid(state), P.predecessor(policy, nodes, state),
      entries_sound(nodes, policy, nodes, state, checked, member_sound(nodes, state, membership)))))

def advance_good_draw(+policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +drawn: Maybe<&2, G.Turn>, good: P.GoodDraw(policy, nodes, drawn)) ->
  P.StepGood(nodes, P.advance_draw(policy, drawn)):
  match drawn:
    case None{}: Unit{}
    case Some{turn}: good

def advance_good(+policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +state: G.State, +piece: G.Piece,
  checked: {P.closed_check(policy, nodes) == True{} : Bool}, membership: {P.member(state, nodes) == True{} : Bool}) ->
  P.StepGood(nodes, P.advance(policy, state, piece)):
  advance_good_draw(policy, nodes, G.draw(state, piece), closed_piece(policy, nodes, state, piece, checked, membership))

def resume_sound(+tail: +List<G.Piece>, +policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +step: Maybe<&2, G.Outcome>,
  good: P.StepGood(nodes, step),
  child: @next: G.State -> {P.member(next, nodes) == True{} : Bool} -> {P.run(tail, policy)(next) == True{} : Bool}) ->
  {P.resume(P.run(tail, policy), step) == True{} : Bool}:
  match step:
    case None{}: {==}
    case Some{G.Invalid{}}: Empty.absurd({False{} == True{} : Bool}, good)
    case Some{G.TopOut{}}: Empty.absurd({False{} == True{} : Bool}, good)
    case Some{G.Played{next, lines}}: child(next, good)

def safe(+pieces: +List<G.Piece>, +policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +state: G.State,
  +checked: {P.closed_check(policy, nodes) == True{} : Bool}, membership: {P.member(state, nodes) == True{} : Bool}) ->
  {P.run(pieces, policy)(state) == True{} : Bool}:
  match pieces:
    case Nil{}: {==}
    case Con{+piece, +tail}:
      resume_sound(tail, policy, nodes, P.advance(policy, state, piece), advance_good(policy, nodes, state, piece, checked, membership),
        next => included => safe(tail, policy, nodes, next, checked, included))

def not_true(+bit: Bool, proof: {Bool.not(bit) == True{} : Bool}) -> {bit == False{} : Bool}:
  match bit:
    case False{}: {==}
    case True{}: Empty.absurd({True{} == False{} : Bool}, A.false_true(proof))

def node_valid_sound(+state: G.State, +checked: {P.node_valid(state) == True{} : Bool}) -> P.Admitted(state):
  match state:
    case G.State{+board, +bag}:
      +clean = Equality.and_left(U32.is_zero(G.full_rows(board)), Bool.and(Bool.not(G.is_lost(board)), U32.is_zero(U32.shrn(bag, 7n))), checked)
      +rest = Equality.and_right(U32.is_zero(G.full_rows(board)), Bool.and(Bool.not(G.is_lost(board)), U32.is_zero(U32.shrn(bag, 7n))), checked)
      ((FullClear.zero_true(G.full_rows(board), clean),
        not_true(G.is_lost(board), Equality.and_left(Bool.not(G.is_lost(board)), U32.is_zero(U32.shrn(bag, 7n)), rest))),
       FullClear.zero_true(U32.shrn(bag, 7n), Equality.and_right(Bool.not(G.is_lost(board)), U32.is_zero(U32.shrn(bag, 7n)), rest)))

def closed_admitted(+policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +state: G.State,
  checked: {P.closed_check(policy, nodes) == True{} : Bool}, membership: {P.member(state, nodes) == True{} : Bool}) -> P.Admitted(state):
  node_valid_sound(state, Equality.and_left(P.node_valid(state), P.predecessor(policy, nodes, state),
    entries_sound(nodes, policy, nodes, state, checked, member_sound(nodes, state, membership))))

def turn_sound(+left: G.Turn, +right: G.Turn, +same: {P.turn_same(left,right) == True{} : Bool}) ->
  {left == right : G.Turn}:
  match left right:
    case G.Turn{+a,+am,+ap} G.Turn{+b,+bm,+bp}:
      +boards = E.board_same(a,b)
      +bags = E.column_same(am,bm)
      +pieces = E.column_same(G.piece_mask(ap),G.piece_mask(bp))
      +state = Equality.and_left(Bool.and(boards,bags),pieces,same)
      %Equality.board_sound(a,b,Equality.and_left(boards,bags,state)) :
        {G.Turn{a,am,ap} == G.Turn{_,bm,bp} : G.Turn}
      %Equality.column_sound(am,bm,Equality.and_right(boards,bags,state)) :
        {G.Turn{a,am,ap} == G.Turn{a,_,bp} : G.Turn}
      %Bag.mask_injective(ap,bp,Equality.column_sound(G.piece_mask(ap),G.piece_mask(bp),
        Equality.and_right(Bool.and(boards,bags),pieces,same))) :
        {G.Turn{a,am,ap} == G.Turn{a,am,_} : G.Turn}
      {==}
