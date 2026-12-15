import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ../Tetris/Mirror.bend as M
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryStates.bend as B
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/LayeredFamily.bend as L
import ../Tetris/MirrorLayers.bend as ML
import ./Arithmetic.bend as A
import ./Equality.bend as Equality
import ./Policy.bend as Logic
import ./BoardSet.bend as BoardLaws
import ./BoundaryFamily.bend as Family
import ./FamilyEntry.bend as Entry
import ./LayeredFamily.bend as Layered
import ./EveryMove.bend as Every
import ./Mirror.bend as Laws
import ./MirrorFamily.bend as MF
import ./ReturnBranches.bend as Branches

# 08. Online policies and entry
#
# A layered family needs one board of each left-right mirror pair. Under
# F.every_move a state wins exactly the bags its mirror wins, so the
# mirror images of the listed boards are closed for free.
#
#   wins(every_move, d, s) ── winning move m at turn t ──────────────┐
#                                                                    │ play_mirror:
#   M.move(m) plays at M.turn(t) and reaches M.state(next) <─────────┤ mirrored play
#                                                                    │ played_is_candidate:
#   Any chain over candidates() is True at M.move(m) <───────────────┘ listed
#
#   wins_every_move_mirror   a win under F.every_move transfers to the mirror state
#   side_invariant           ML.either_side cannot tell a board from its mirror
#   sides_cover              the family test covers the listed boards and their mirrors
#   closed_mirror            mirror images of a closed list are closed
#   mirrored_layers_play_forever   handoffs of the listed layers give infinite play
#
# Every step works on abstract states and turns and joins equations with
# Equal.trans and Equal.cong; no equation between F.wins terms is computed.

# A played outcome mirrors to the mirrored successor with the same line count.
def played_mirror(next: G.State, +lines: Nat) ->
  {M.outcome(G.Played{next, lines}) == G.Played{M.state(next), lines} : G.Outcome}:
  match next:
    case G.State{board, remaining}: {==}

# The mirrored move plays on the mirrored turn and reaches the mirrored successor.
def mirror_played(+turn: G.Turn, +move: P.AtlasMove, +next: G.State, +lines: Nat,
  played: {P.play_move(turn, move) == G.Played{next, lines} : G.Outcome}) ->
  {P.play_move(M.turn(turn), M.move(M.current(turn), move)) == G.Played{M.state(next), lines} : G.Outcome}:
  Equal.trans(G.Outcome, P.play_move(M.turn(turn), M.move(M.current(turn), move)), M.outcome(G.Played{next, lines}),
    G.Played{M.state(next), lines},
    Equal.trans(G.Outcome, P.play_move(M.turn(turn), M.move(M.current(turn), move)), M.outcome(P.play_move(turn, move)),
      M.outcome(G.Played{next, lines}),
      Laws.play_mirror(turn, move),
      Equal.cong(G.Outcome, G.Outcome, outcome => M.outcome(outcome), P.play_move(turn, move), G.Played{next, lines}, played)),
    played_mirror(next, lines))

# The induction hypothesis: every successor won under F.every_move has a winning mirror.
def Lift(~mem: G.Board -> Bool, +depth: Nat) -> Type:
  @+next: G.State -> {F.wins(~F.every_move, ~mem, depth, next) == True{} : Bool} ->
    {F.wins(~F.every_move, ~mem, depth, M.state(next)) == True{} : Bool}

# The winning move's mirror is listed at the mirrored turn and its successor transfers.
def hit_mirror(~mem: G.Board -> Bool, +depth: Nat, +turn: G.Turn,
  hit: Family.Hit(~F.every_move, ~mem, depth, turn), recurse: Lift(~mem, depth)) ->
  {F.evaluate(~F.every_move, ~mem, depth, F.reply_goal(F.every_move(M.turn(turn)), M.turn(turn))) == True{} : Bool}:
  (+move, +next, +lines, played, won) = hit
  +mirrored = mirror_played(turn, move, next, lines, played)
  +choice = M.move(M.current(turn), move)
  Every.any_member(~F.every_move, ~mem, depth, M.turn(turn), F.every_move(M.turn(turn)), choice,
    Every.played_is_candidate(M.turn(turn), choice, M.state(next), lines, mirrored),
    Every.branch_won(~F.every_move, ~mem, depth, M.turn(turn), choice, M.state(next), lines, mirrored,
      recurse(next, won)))

# One draw: a won reply transfers to the mirrored draw.
def draw_mirror_lift(~mem: G.Board -> Bool, +depth: Nat, drawn: Maybe<&2, G.Turn>,
  holds: {F.evaluate(~F.every_move, ~mem, depth, F.draw_goal(~F.every_move, drawn)) == True{} : Bool},
  recurse: Lift(~mem, depth)) ->
  {F.evaluate(~F.every_move, ~mem, depth, F.draw_goal(~F.every_move, M.drawn(drawn))) == True{} : Bool}:
  match drawn:
    case None{}: Every.known_true(~F.every_move, ~mem, depth)
    case Some{+turn}:
      hit_mirror(~mem, depth, turn, Family.pick(~F.every_move, ~mem, depth, turn, F.every_move(turn), holds), recurse)

# Drawing the mirrored piece from the mirrored state is the mirror of the draw.
def piece_lift(~mem: G.Board -> Bool, +depth: Nat, +state: G.State, +piece: G.Piece,
  holds: {F.evaluate(~F.every_move, ~mem, depth, F.draw_goal(~F.every_move, G.draw(state, piece))) == True{} : Bool},
  recurse: Lift(~mem, depth)) ->
  {F.evaluate(~F.every_move, ~mem, depth, F.draw_goal(~F.every_move, G.draw(M.state(state), M.piece(piece)))) == True{} : Bool}:
  Equal.trans(Bool,
    F.evaluate(~F.every_move, ~mem, depth, F.draw_goal(~F.every_move, G.draw(M.state(state), M.piece(piece)))),
    F.evaluate(~F.every_move, ~mem, depth, F.draw_goal(~F.every_move, M.drawn(G.draw(state, piece)))),
    True{},
    Equal.cong(Maybe<&2, G.Turn>, Bool, drawn => F.evaluate(~F.every_move, ~mem, depth, F.draw_goal(~F.every_move, drawn)),
      G.draw(M.state(state), M.piece(piece)), M.drawn(G.draw(state, piece)), Laws.draw_mirror(state, piece)),
    draw_mirror_lift(~mem, depth, G.draw(state, piece), holds, recurse))

# Induction on depth; each level rebuilds the seven mirrored draws, S with Z and L with J.
def wins_mirror_lift(~mem: G.Board -> Bool, ~invariant: MF.Invariant(~mem), depth: Nat, +state: G.State,
  +won: {F.wins(~F.every_move, ~mem, depth, state) == True{} : Bool}) ->
  {F.wins(~F.every_move, ~mem, depth, M.state(state)) == True{} : Bool}:
  match depth:
    case 0n:
      Equal.trans(Bool, F.landing(~mem, M.state(state)), F.landing(~mem, state), True{},
        MF.landing(~mem, ~invariant, state), won)
    case 1n+ +n:
      +go = F.draw_goal(~F.every_move, G.draw(state, G.O{}))
      +gi = F.draw_goal(~F.every_move, G.draw(state, G.I{}))
      +gs = F.draw_goal(~F.every_move, G.draw(state, G.S{}))
      +gz = F.draw_goal(~F.every_move, G.draw(state, G.Z{}))
      +gt = F.draw_goal(~F.every_move, G.draw(state, G.T{}))
      +gl = F.draw_goal(~F.every_move, G.draw(state, G.L{}))
      +gj = F.draw_goal(~F.every_move, G.draw(state, G.J{}))
      +mirrored = M.state(state)
      +ho = F.draw_goal(~F.every_move, G.draw(mirrored, G.O{}))
      +hi = F.draw_goal(~F.every_move, G.draw(mirrored, G.I{}))
      +hs = F.draw_goal(~F.every_move, G.draw(mirrored, G.S{}))
      +hz = F.draw_goal(~F.every_move, G.draw(mirrored, G.Z{}))
      +ht = F.draw_goal(~F.every_move, G.draw(mirrored, G.T{}))
      +hl = F.draw_goal(~F.every_move, G.draw(mirrored, G.L{}))
      +hj = F.draw_goal(~F.every_move, G.draw(mirrored, G.J{}))
      +valid = Family.both_left(P.node_valid(state), unit => F.evaluate(~F.every_move, ~mem, n, F.expand(~F.every_move, state)), won)
      +body = Family.both_right(P.node_valid(state), unit => F.evaluate(~F.every_move, ~mem, n, F.expand(~F.every_move, state)), won)
      +r1 = Family.all_right(~F.every_move, ~mem, n, go, F.All{gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}}, body)
      +r2 = Family.all_right(~F.every_move, ~mem, n, gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}, r1)
      +r3 = Family.all_right(~F.every_move, ~mem, n, gs, F.All{gz, F.All{gt, F.All{gl, gj}}}, r2)
      +r4 = Family.all_right(~F.every_move, ~mem, n, gz, F.All{gt, F.All{gl, gj}}, r3)
      +r5 = Family.all_right(~F.every_move, ~mem, n, gt, F.All{gl, gj}, r4)
      +r6 = Family.all_right(~F.every_move, ~mem, n, gl, gj, r5)
      +wo = piece_lift(~mem, n, state, G.O{},
        Family.all_left(~F.every_move, ~mem, n, go, F.All{gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}}, body),
        +next => w => wins_mirror_lift(~mem, ~invariant, n, next, w))
      +wi = piece_lift(~mem, n, state, G.I{},
        Family.all_left(~F.every_move, ~mem, n, gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}, r1),
        +next => w => wins_mirror_lift(~mem, ~invariant, n, next, w))
      +ws = piece_lift(~mem, n, state, G.S{},
        Family.all_left(~F.every_move, ~mem, n, gs, F.All{gz, F.All{gt, F.All{gl, gj}}}, r2),
        +next => w => wins_mirror_lift(~mem, ~invariant, n, next, w))
      +wz = piece_lift(~mem, n, state, G.Z{},
        Family.all_left(~F.every_move, ~mem, n, gz, F.All{gt, F.All{gl, gj}}, r3),
        +next => w => wins_mirror_lift(~mem, ~invariant, n, next, w))
      +wt = piece_lift(~mem, n, state, G.T{},
        Family.all_left(~F.every_move, ~mem, n, gt, F.All{gl, gj}, r4),
        +next => w => wins_mirror_lift(~mem, ~invariant, n, next, w))
      +wl = piece_lift(~mem, n, state, G.L{},
        Family.all_left(~F.every_move, ~mem, n, gl, gj, r5),
        +next => w => wins_mirror_lift(~mem, ~invariant, n, next, w))
      +wj = piece_lift(~mem, n, state, G.J{}, r6,
        +next => w => wins_mirror_lift(~mem, ~invariant, n, next, w))
      Layered.both_intro(P.node_valid(mirrored), unit => F.evaluate(~F.every_move, ~mem, n, F.expand(~F.every_move, mirrored)),
        Equal.trans(Bool, P.node_valid(mirrored), P.node_valid(state), True{}, Laws.valid_mirror(state), valid),
        Layered.all_intro(~F.every_move, ~mem, n, ho, F.All{hi, F.All{hs, F.All{hz, F.All{ht, F.All{hl, hj}}}}}, wo,
          Layered.all_intro(~F.every_move, ~mem, n, hi, F.All{hs, F.All{hz, F.All{ht, F.All{hl, hj}}}}, wi,
            Layered.all_intro(~F.every_move, ~mem, n, hs, F.All{hz, F.All{ht, F.All{hl, hj}}}, wz,
              Layered.all_intro(~F.every_move, ~mem, n, hz, F.All{ht, F.All{hl, hj}}, ws,
                Layered.all_intro(~F.every_move, ~mem, n, ht, F.All{hl, hj}, wt,
                  Layered.all_intro(~F.every_move, ~mem, n, hl, hj, wj, wl)))))))

# Guarantees: with every rotation at every column as candidates and a family test that cannot tell a board from its mirror, a state that wins `depth` levels has a mirror image that wins them too.
# Why it matters: a family needs one checked board per mirror pair; the mirror images win their bags with the mirrored moves.
law wins_every_move_mirror:
  for ~mem: G.Board -> Bool
  for ~invariant: MF.Invariant(~mem)
  for +depth: Nat
  for +state: G.State
  for won: {F.wins(~F.every_move, ~mem, depth, state) == True{} : Bool}
  {F.wins(~F.every_move, ~mem, depth, M.state(state)) == True{} : Bool}
def wins_every_move_mirror(mem, invariant, depth, state, won):
  wins_mirror_lift(~mem, ~invariant, depth, state, won)

# A boundary state mirrors to the boundary state of the mirrored board.
def boundary_mirror(+board: G.Board) -> {M.state(G.State{board, 0}) == G.State{M.board(board), 0} : G.State}:
  {==}

# Guarantees: if every listed board wins one whole bag under F.every_move with a mirror-blind family test, so does the mirror image of every listed board.
# Why it matters: the mirror halves of a family are closed without a check of their own.
law closed_mirror:
  for ~mem: G.Board -> Bool
  for ~invariant: MF.Invariant(~mem)
  for boards: +List<G.Board>
  for +closed: {F.closed(~F.every_move, ~mem, boards) == True{} : Bool}
  {F.closed(~F.every_move, ~mem, ML.mirror_boards(boards)) == True{} : Bool}
def closed_mirror(mem, invariant, boards, closed):
  match boards:
    case Nil{}: {==}
    case Con{+board, +rest}:
      +won = wins_every_move_mirror(~mem, ~invariant, 7n, G.State{board, 0},
        Equality.and_left(F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}), F.closed(~F.every_move, ~mem, rest), closed))
      Logic.and_intro(F.wins(~F.every_move, ~mem, 7n, G.State{M.board(board), 0}),
        F.closed(~F.every_move, ~mem, ML.mirror_boards(rest)),
        Equal.trans(Bool, F.wins(~F.every_move, ~mem, 7n, G.State{M.board(board), 0}),
          F.wins(~F.every_move, ~mem, 7n, M.state(G.State{board, 0})), True{},
          Equal.cong(G.State, Bool, value => F.wins(~F.every_move, ~mem, 7n, value),
            G.State{M.board(board), 0}, M.state(G.State{board, 0}),
            Equal.sym(G.State, M.state(G.State{board, 0}), G.State{M.board(board), 0}, boundary_mirror(board))),
          won),
        closed_mirror(~mem, ~invariant, rest,
          Equality.and_right(F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}), F.closed(~F.every_move, ~mem, rest), closed)))

# 2. Families listed up to the mirror

def either_comm(x: Bool, y: Bool) -> {F.either(x, unit => y) == F.either(y, unit => x) : Bool}:
  match x y:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# Guarantees: a board passes the either-side test exactly when its mirror image does.
# Why it matters: the either-side test is the mirror-blind family test that `wins_every_move_mirror` needs.
law side_invariant:
  for +layers: +List<Boards.BoardSet>
  for +board: G.Board
  {ML.either_side(layers, M.board(board)) == ML.either_side(layers, board) : Bool}
def side_invariant(layers, board):
  Equal.trans(Bool, ML.either_side(layers, M.board(board)),
    F.either(L.any_has(layers, M.board(board)), unit => L.any_has(layers, board)),
    ML.either_side(layers, board),
    Equal.cong(G.Board, Bool, value => F.either(L.any_has(layers, M.board(board)), unit => L.any_has(layers, value)),
      M.board(M.board(board)), board, Laws.board_involution(board)),
    either_comm(L.any_has(layers, M.board(board)), L.any_has(layers, board)))

def mirror_member(boards: +List<G.Board>, +board: G.Board, found: E.Member(G.Board, board, boards)) ->
  E.Member(G.Board, M.board(board), ML.mirror_boards(boards)):
  match boards:
    case Nil{}: Empty.absurd(E.Member(G.Board, M.board(board), []), found)
    case Con{+head, +tail}:
      match found:
        case Inl{equal}: Inl{Equal.cong(G.Board, G.Board, value => M.board(value), board, head, equal)}
        case Inr{later}: Inr{mirror_member(tail, board, later)}

# A board whose mirror is listed is listed among the mirror images.
def unmirror_member(+boards: +List<G.Board>, +board: G.Board, found: E.Member(G.Board, M.board(board), boards)) ->
  E.Member(G.Board, board, ML.mirror_boards(boards)):
  %Laws.board_involution(board) : E.Member(G.Board, _, ML.mirror_boards(boards))
  mirror_member(boards, M.board(board), found)

def side_member(+layers: +List<Boards.BoardSet>, +board: G.Board,
  split: Or({L.any_has(layers, board) == True{} : Bool}, {L.any_has(layers, M.board(board)) == True{} : Bool})) ->
  E.Member(G.Board, board, ML.all_boards(layers)):
  match split:
    case Inl{hit}:
      Layered.join_left(L.all_boards(layers), ML.mirror_boards(L.all_boards(layers)), board,
        Layered.any_has_member(layers, board, hit))
    case Inr{hit}:
      Layered.join_right(L.all_boards(layers), ML.mirror_boards(L.all_boards(layers)), board,
        unmirror_member(L.all_boards(layers), board, Layered.any_has_member(layers, M.board(board), hit)))

# Guarantees: a board that passes the either-side test has its exhausted-bag state in the boundary list of all layers' boards followed by their mirror images.
# Why it matters: the either-side test covers the mirrored family's board list, as the family reduction requires.
law sides_cover:
  for +layers: +List<Boards.BoardSet>
  for +board: G.Board
  for found: {ML.either_side(layers, board) == True{} : Bool}
  {P.member(G.State{board, 0}, B.boundary_states(ML.all_boards(layers))) == True{} : Bool}
def sides_cover(layers, board, found):
  Logic.member_complete(B.boundary_states(ML.all_boards(layers)), G.State{board, 0},
    BoardLaws.boundary_member(ML.all_boards(layers), board,
      side_member(layers, board,
        Family.either_cases(L.any_has(layers, board), unit => L.any_has(layers, M.board(board)), found))))

# Guarantees: if every layer hands off to a board that passes the either-side test, every board of every layer wins one whole bag into that test.
# Why it matters: closure of the listed half of a mirrored family is checked one layer at a time.
law handoffs_closed:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~all: +List<Boards.BoardSet>
  for layers: +List<Boards.BoardSet>
  for +handed: {ML.handoffs(~cands, ~all, layers) == True{} : Bool}
  {F.closed(~cands, ~(board => ML.either_side(all, board)), L.all_boards(layers)) == True{} : Bool}
def handoffs_closed(cands, all, layers, handed):
  match layers:
    case Nil{}: {==}
    case Con{+layer, +rest}:
      Layered.closed_append(~cands, ~(board => ML.either_side(all, board)), Boards.boards(layer), L.all_boards(rest),
        Equality.and_left(L.handoff(~cands, ~(board => ML.either_side(all, board)), layer), ML.handoffs(~cands, ~all, rest), handed),
        handoffs_closed(~cands, ~all, rest,
          Equality.and_right(L.handoff(~cands, ~(board => ML.either_side(all, board)), layer), ML.handoffs(~cands, ~all, rest), handed)))

# Guarantees: a proven either-side handoff of the head layer and proven either-side handoffs of the remaining layers give the handoffs of the whole list.
# Why it matters: each layer's handoff can be proven in its own lemma and joined here.
law handoffs_cons:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~all: +List<Boards.BoardSet>
  for +layer: Boards.BoardSet
  for +rest: +List<Boards.BoardSet>
  for head: {L.handoff(~cands, ~(board => ML.either_side(all, board)), layer) == True{} : Bool}
  for tail: {ML.handoffs(~cands, ~all, rest) == True{} : Bool}
  {ML.handoffs(~cands, ~all, Con{layer, rest}) == True{} : Bool}
def handoffs_cons(cands, all, layer, rest, head, tail):
  Logic.and_intro(L.handoff(~cands, ~(board => ML.either_side(all, board)), layer), ML.handoffs(~cands, ~all, rest), head, tail)

# Guarantees: a handoff whose landing test is membership in one named layer, where that layer is one of the listed layers, is a handoff into the either-side test of the list.
# Why it matters: a link proven into the next layer with a strategy table becomes a premise of `mirrored_layers_play_forever`.
law handoff_widen:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~all: +List<Boards.BoardSet>
  for ~target: Boards.BoardSet
  for ~inside: E.Member(Boards.BoardSet, target, all)
  for from: Boards.BoardSet
  for handed: {L.handoff(~cands, ~(board => Boards.has(target, board)), from) == True{} : Bool}
  {L.handoff(~cands, ~(board => ML.either_side(all, board)), from) == True{} : Bool}
def handoff_widen(cands, all, target, inside, from, handed):
  Layered.closed_mono(~cands, ~(board => Boards.has(target, board)), ~(board => ML.either_side(all, board)),
    ~(+board => found => Layered.either_left(L.any_has(all, board), unit => L.any_has(all, M.board(board)),
      Layered.layer_has(all, target, inside, board, found))),
    Boards.boards(from), handed)

# A board that the one-layer list holds is held by that layer.
def single_split(+target: Boards.BoardSet, +board: G.Board,
  split: Or({Boards.has(target, board) == True{} : Bool}, {L.any_has([], board) == True{} : Bool})) ->
  {Boards.has(target, board) == True{} : Bool}:
  match split:
    case Inl{hit}: hit
    case Inr{none}: Empty.absurd({Boards.has(target, board) == True{} : Bool}, A.false_true(none))

def single_has(+target: Boards.BoardSet, +board: G.Board,
  found: {L.any_has([target], board) == True{} : Bool}) -> {Boards.has(target, board) == True{} : Bool}:
  single_split(target, board, Family.either_cases(Boards.has(target, board), unit => L.any_has([], board), found))

def side_split(+all: +List<Boards.BoardSet>, +target: Boards.BoardSet, inside: E.Member(Boards.BoardSet, target, all),
  +board: G.Board,
  split: Or({L.any_has([target], board) == True{} : Bool}, {L.any_has([target], M.board(board)) == True{} : Bool})) ->
  {ML.either_side(all, board) == True{} : Bool}:
  match split:
    case Inl{hit}:
      Layered.either_left(L.any_has(all, board), unit => L.any_has(all, M.board(board)),
        Layered.layer_has(all, target, inside, board, single_has(target, board, hit)))
    case Inr{hit}:
      Layered.either_right(L.any_has(all, board), unit => L.any_has(all, M.board(board)),
        Layered.layer_has(all, target, inside, M.board(board), single_has(target, M.board(board), hit)))

# The either-side test of one named layer implies the either-side test of a list holding it.
def side_widen(+all: +List<Boards.BoardSet>, +target: Boards.BoardSet, inside: E.Member(Boards.BoardSet, target, all),
  +board: G.Board, found: {ML.either_side([target], board) == True{} : Bool}) ->
  {ML.either_side(all, board) == True{} : Bool}:
  side_split(all, target, inside, board,
    Family.either_cases(L.any_has([target], board), unit => L.any_has([target], M.board(board)), found))

# Guarantees: a handoff whose landing test is the either-side test of one named layer, where that layer is one of the listed layers, is a handoff into the either-side test of the list.
# Why it matters: a link proven onto the next layer up to mirror becomes a premise of `mirrored_layers_play_forever`.
law handoff_widen_side:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~all: +List<Boards.BoardSet>
  for ~target: Boards.BoardSet
  for ~inside: E.Member(Boards.BoardSet, target, all)
  for from: Boards.BoardSet
  for handed: {L.handoff(~cands, ~(board => ML.either_side([target], board)), from) == True{} : Bool}
  {L.handoff(~cands, ~(board => ML.either_side(all, board)), from) == True{} : Bool}
def handoff_widen_side(cands, all, target, inside, from, handed):
  Layered.closed_mono(~cands, ~(board => ML.either_side([target], board)), ~(board => ML.either_side(all, board)),
    ~(+board => found => side_widen(all, target, inside, board, found)),
    Boards.boards(from), handed)

# `sides_cover` with the board list written as the join it unfolds to, on abstract layers.
def sides_cover_joined(+layers: +List<Boards.BoardSet>, +board: G.Board,
  found: {ML.either_side(layers, board) == True{} : Bool}) ->
  {P.member(G.State{board, 0}, B.boundary_states(L.join(L.all_boards(layers), ML.mirror_boards(L.all_boards(layers))))) == True{} : Bool}:
  sides_cover(layers, board, found)

# Share the actual closure proof between the bank and the stationary
# selector. Keep the joined list explicit. Unfolding a closed win while
# converting between two spellings of the list can run a full bag search.
def mirrored_closure(~layers: +List<Boards.BoardSet>,
  handed: {ML.handoffs(~F.every_move, ~layers, layers) == True{} : Bool}) ->
  {F.closed(~F.every_move, ~(b => ML.either_side(layers, b)),
    L.join(L.all_boards(layers), ML.mirror_boards(L.all_boards(layers)))) == True{} : Bool}:
  +listed = handoffs_closed(~F.every_move, ~layers, layers, handed)
  Layered.closed_append(~F.every_move, ~(b => ML.either_side(layers, b)),
    L.all_boards(layers), ML.mirror_boards(L.all_boards(layers)), listed,
    closed_mirror(~(b => ML.either_side(layers, b)), ~(+b => side_invariant(layers, b)), L.all_boards(layers), listed))

# Guarantees: if the first layer holds the empty board and every layer hands off, under every rotation at every column, to a board that some layer holds or whose mirror image some layer holds, one bank and entry survive every finite legal draw sequence from the new game.
# Why it matters: a layered family lists one board of each mirror pair, which halves every layer and every strategy table of the open theorem.
law mirrored_layers_play_forever:
  for ~first: Boards.BoardSet
  for ~later: +List<Boards.BoardSet>
  for handed: {ML.handoffs(~F.every_move, ~Con{Boards.insert(first, G.empty()), later},
    Con{Boards.insert(first, G.empty()), later}) == True{} : Bool}
  Branches.InfinitePlay()
def mirrored_layers_play_forever(first, later, handed):
  +closed = mirrored_closure(~Con{Boards.insert(first, G.empty()), later}, handed)
  Family.boundary_family_plays_forever(~F.every_move,
    ~(board => ML.either_side(Con{Boards.insert(first, G.empty()), later}, board)),
    ~L.join(L.all_boards(Con{Boards.insert(first, G.empty()), later}), ML.mirror_boards(L.all_boards(Con{Boards.insert(first, G.empty()), later}))),
    ~(+board => found => sides_cover_joined(Con{Boards.insert(first, G.empty()), later}, board, found)),
    closed,
    Entry.entry_from_boundary(~F.every_move, ~(board => ML.either_side(Con{Boards.insert(first, G.empty()), later}, board)),
      Entry.closed_member_wins(~F.every_move, ~(board => ML.either_side(Con{Boards.insert(first, G.empty()), later}, board)),
        L.join(L.all_boards(Con{Boards.insert(first, G.empty()), later}), ML.mirror_boards(L.all_boards(Con{Boards.insert(first, G.empty()), later}))), G.empty(), closed,
        Layered.join_left(L.all_boards(Con{Boards.insert(first, G.empty()), later}),
          ML.mirror_boards(L.all_boards(Con{Boards.insert(first, G.empty()), later})), G.empty(),
          Layered.join_left(Boards.boards(Boards.insert(first, G.empty())), L.all_boards(later), G.empty(),
            BoardLaws.has_member(Boards.insert(first, G.empty()), G.empty(), BoardLaws.insert_has(first, G.empty())))))))

# A closed instance of the handoff widening, into a one-layer list holding
# the empty board. It changes no law: `--verdict` reads each `~` hypothesis of
# a law as a constant of its type and needs one closed argument tuple that
# inhabits it, which a bend2 instance in the book supplies. The layer is not
# empty, so `Boards.has` stays stuck on an abstract board: with an empty
# layer the instance reduces to an absurd branch whose rewrite the kernel
# translation cannot type.
def start_inside() -> E.Member(Boards.BoardSet, Boards.insert(Boards.Vacant{}, G.empty()), [Boards.insert(Boards.Vacant{}, G.empty())]):
  Inl{{==}}

def one_layer_instance(from: Boards.BoardSet,
  handed: {L.handoff(~F.every_move, ~(board => Boards.has(Boards.insert(Boards.Vacant{}, G.empty()), board)), from) == True{} : Bool}) ->
  {L.handoff(~F.every_move, ~(board => ML.either_side([Boards.insert(Boards.Vacant{}, G.empty())], board)), from) == True{} : Bool}:
  handoff_widen(~F.every_move, ~[Boards.insert(Boards.Vacant{}, G.empty())], ~Boards.insert(Boards.Vacant{}, G.empty()),
    ~start_inside(), from, handed)

# The two widening laws require their own instance in the kernel translator.
def one_side_instance(from: Boards.BoardSet,
  handed: {L.handoff(~F.every_move, ~(b => ML.either_side([Boards.insert(Boards.Vacant{}, G.empty())], b)), from) == True{} : Bool}) ->
  {L.handoff(~F.every_move, ~(b => ML.either_side([Boards.insert(Boards.Vacant{}, G.empty())], b)), from) == True{} : Bool}:
  handoff_widen_side(~F.every_move, ~[Boards.insert(Boards.Vacant{}, G.empty())], ~Boards.insert(Boards.Vacant{}, G.empty()),
    ~start_inside(), from, handed)
