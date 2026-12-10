import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ../Tetris/Predecessor.bend as C
import ../Tetris/BoundaryFamily.bend as F
import ./Arithmetic.bend as A
import ./Equality.bend as Equality
import ./Policy.bend as Logic
import ./Predecessor.bend as Catalog
import ./BoundaryFamily.bend as Family
import ./LayeredFamily.bend as Layered

# 08. Online policies and entry
#
# A bag won with any candidate function is won with every rotation at
# every column, so lemmas proven with different strategy tables combine
# under the one candidate function `F.every_move`.
#
#   played_is_candidate   a move that plays is listed by C.candidates()
#   wins_wider            a win transfers to any candidate function that
#                         lists every move that plays
#   wins_every_move       the same with F.every_move
#   closed_every_move     the same for every board of a closed list
#
#   wins(~cands, d, s) ──── pick the winning candidate m ────┐
#                                                            │ play(m) = Played{next}
#   wins(~every_move, d-1, next) <── induction on depth ─────┤
#                                                            │ m in candidates()
#   Any chain over candidates() is True at the member m <────┘
#
# Every step works on abstract turns and states: no equation between
# F.wins terms is computed, so the laws stay cheap when the candidate
# lists are concrete.

# A played outcome is the only one that carries a successor.
def is_played(outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Invalid{}: False{}
    case G.TopOut{}: False{}
    case G.Played{state, lines}: True{}

def shape_width(shape: G.Shape) -> Nat:
  G.Shape{a, b, c, d, width} = shape
  width

def fit_flag(board: G.Board, remaining: U32, shape: G.Shape, column: Nat,
  flag: Bool, +next: G.State, +lines: Nat,
  played: {G.play_if(board, remaining, shape, column, flag) == G.Played{next, lines} : G.Outcome}) ->
  {flag == True{} : Bool}:
  match flag:
    case True{}: {==}
    case False{}:
      Empty.absurd({False{} == True{} : Bool}, A.false_true(
        Equal.cong(G.Outcome, Bool, outcome => is_played(outcome), G.Invalid{}, G.Played{next, lines}, played)))

# A shape that plays fits: its column is at most 10 - width.
def shape_fits(board: G.Board, remaining: U32, +shape: G.Shape, +column: Nat, next: G.State, lines: Nat,
  played: {G.play_shape(board, remaining, shape, column) == G.Played{next, lines} : G.Outcome}) ->
  {Nat.is_le(column, Nat.sub(10n, shape_width(shape))) == True{} : Bool}:
  match shape:
    case G.Shape{a, b, c, d, +width}:
      fit_flag(board, remaining, G.Shape{a, b, c, d, width}, column,
        Nat.is_le(column, Nat.sub(10n, width)), next, lines, played)

# Every shape is at least one column wide, so a fitting column is at most 9.
def column_bound(+piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  fits: {Nat.is_le(column, Nat.sub(10n, shape_width(G.shape(piece, rotation)))) == True{} : Bool}) ->
  {Nat.is_le(column, 9n) == True{} : Bool}:
  match piece rotation:
    case G.O{} G.R0{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.O{} G.R90{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.O{} G.R180{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.O{} G.R270{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.I{} G.R0{}: A.le_trans(column, 6n, 9n, fits, {==})
    case G.I{} G.R90{}: fits
    case G.I{} G.R180{}: A.le_trans(column, 6n, 9n, fits, {==})
    case G.I{} G.R270{}: fits
    case G.S{} G.R0{}: A.le_trans(column, 7n, 9n, fits, {==})
    case G.S{} G.R90{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.S{} G.R180{}: A.le_trans(column, 7n, 9n, fits, {==})
    case G.S{} G.R270{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.Z{} G.R0{}: A.le_trans(column, 7n, 9n, fits, {==})
    case G.Z{} G.R90{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.Z{} G.R180{}: A.le_trans(column, 7n, 9n, fits, {==})
    case G.Z{} G.R270{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.T{} G.R0{}: A.le_trans(column, 7n, 9n, fits, {==})
    case G.T{} G.R90{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.T{} G.R180{}: A.le_trans(column, 7n, 9n, fits, {==})
    case G.T{} G.R270{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.L{} G.R0{}: A.le_trans(column, 7n, 9n, fits, {==})
    case G.L{} G.R90{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.L{} G.R180{}: A.le_trans(column, 7n, 9n, fits, {==})
    case G.L{} G.R270{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.J{} G.R0{}: A.le_trans(column, 7n, 9n, fits, {==})
    case G.J{} G.R90{}: A.le_trans(column, 8n, 9n, fits, {==})
    case G.J{} G.R180{}: A.le_trans(column, 7n, 9n, fits, {==})
    case G.J{} G.R270{}: A.le_trans(column, 8n, 9n, fits, {==})

# Guarantees: a move whose play succeeds, from any turn, is literally one of the forty moves of C.candidates(), with the same rotation and column.
# Why it matters: the every-rotation-every-column list misses no move that plays, so it can replace any other candidate function.
law played_is_candidate:
  for +turn: G.Turn
  for +move: P.AtlasMove
  for next: G.State
  for lines: Nat
  for played: {P.play_move(turn, move) == G.Played{next, lines} : G.Outcome}
  E.Member(P.AtlasMove, move, C.candidates())
def played_is_candidate(turn, move, next, lines, played):
  match turn move:
    case G.Turn{board, remaining, +current} P.AtlasMove{+rotation, +column}:
      Catalog.catalog_contains(rotation, column,
        column_bound(current, rotation, column,
          shape_fits(board, remaining, G.shape(current, rotation), column, next, lines, played)))

# Any chains

# A played move's branch owes exactly the win of its successor.
def branch_won(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat,
  +turn: G.Turn, +move: P.AtlasMove, +next: G.State, +lines: Nat,
  played: {P.play_move(turn, move) == G.Played{next, lines} : G.Outcome},
  won: {F.wins(~cands, ~mem, depth, next) == True{} : Bool}) ->
  {F.evaluate(~cands, ~mem, depth, F.outcome_goal(P.play_move(turn, move))) == True{} : Bool}:
  Equal.trans(Bool, F.evaluate(~cands, ~mem, depth, F.outcome_goal(P.play_move(turn, move))),
    F.wins(~cands, ~mem, depth, next), True{},
    Equal.cong(G.Outcome, Bool, outcome => F.evaluate(~cands, ~mem, depth, F.outcome_goal(outcome)),
      P.play_move(turn, move), G.Played{next, lines}, played),
    won)

# An Any chain over a list holds when the branch of some listed member holds.
def any_member(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +turn: G.Turn,
  moves: +List<P.AtlasMove>, +move: P.AtlasMove,
  found: E.Member(P.AtlasMove, move, moves),
  hit: {F.evaluate(~cands, ~mem, depth, F.outcome_goal(P.play_move(turn, move))) == True{} : Bool}) ->
  {F.evaluate(~cands, ~mem, depth, F.reply_goal(moves, turn)) == True{} : Bool}:
  match moves:
    case Nil{}:
      Empty.absurd({F.evaluate(~cands, ~mem, depth, F.reply_goal([], turn)) == True{} : Bool}, found)
    case Con{+head, +rest}:
      match found:
        case Inl{same}:
          Layered.any_intro_left(~cands, ~mem, depth, F.outcome_goal(P.play_move(turn, head)), F.reply_goal(rest, turn),
            Equal.trans(Bool, F.evaluate(~cands, ~mem, depth, F.outcome_goal(P.play_move(turn, head))),
              F.evaluate(~cands, ~mem, depth, F.outcome_goal(P.play_move(turn, move))), True{},
              Equal.cong(P.AtlasMove, Bool, m => F.evaluate(~cands, ~mem, depth, F.outcome_goal(P.play_move(turn, m))),
                head, move, Equal.sym(P.AtlasMove, move, head, same)),
              hit))
        case Inr{later}:
          Layered.any_intro_right(~cands, ~mem, depth, F.outcome_goal(P.play_move(turn, head)), F.reply_goal(rest, turn),
            any_member(~cands, ~mem, depth, turn, rest, move, later, hit))

# Transfer between candidate functions

# Every move that plays is listed by `wide` at its turn.
def Lists(~wide: G.Turn -> +List<P.AtlasMove>) -> Type:
  @+turn: G.Turn -> @+move: P.AtlasMove -> @+next: G.State -> @+lines: Nat ->
    {P.play_move(turn, move) == G.Played{next, lines} : G.Outcome} -> E.Member(P.AtlasMove, move, wide(turn))

# The induction hypothesis: every successor won under `cands` is won under `wide`.
def Lift(~cands: G.Turn -> +List<P.AtlasMove>, ~wide: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool,
  +depth: Nat) -> Type:
  @+next: G.State -> {F.wins(~cands, ~mem, depth, next) == True{} : Bool} ->
    {F.wins(~wide, ~mem, depth, next) == True{} : Bool}

def known_true(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat) ->
  {F.evaluate(~cands, ~mem, depth, F.Known{True{}}) == True{} : Bool}:
  match depth:
    case 0n: {==}
    case 1n+n: {==}

# The winning narrow candidate is listed by `wide`, and its successor transfers.
def hit_lift(~cands: G.Turn -> +List<P.AtlasMove>, ~wide: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool,
  ~lists: Lists(~wide), +depth: Nat, +turn: G.Turn, hit: Family.Hit(~cands, ~mem, depth, turn),
  recurse: Lift(~cands, ~wide, ~mem, depth)) ->
  {F.evaluate(~wide, ~mem, depth, F.reply_goal(wide(turn), turn)) == True{} : Bool}:
  (+move, +next, +lines, +played, won) = hit
  any_member(~wide, ~mem, depth, turn, wide(turn), move, lists(turn, move, next, lines, played),
    branch_won(~wide, ~mem, depth, turn, move, next, lines, played, recurse(next, won)))

# One draw: the winning narrow candidate is listed by `wide`, and its successor transfers.
def draw_lift(~cands: G.Turn -> +List<P.AtlasMove>, ~wide: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool,
  ~lists: Lists(~wide), +depth: Nat, drawn: Maybe<&2, G.Turn>,
  holds: {F.evaluate(~cands, ~mem, depth, F.draw_goal(~cands, drawn)) == True{} : Bool},
  recurse: Lift(~cands, ~wide, ~mem, depth)) ->
  {F.evaluate(~wide, ~mem, depth, F.draw_goal(~wide, drawn)) == True{} : Bool}:
  match drawn:
    case None{}: known_true(~wide, ~mem, depth)
    case Some{+turn}:
      hit_lift(~cands, ~wide, ~mem, ~lists, depth, turn, Family.pick(~cands, ~mem, depth, turn, cands(turn), holds), recurse)

# Induction on depth; each level rebuilds the seven draws under `wide`.
def wins_lift(~cands: G.Turn -> +List<P.AtlasMove>, ~wide: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool,
  ~lists: Lists(~wide), depth: Nat, +state: G.State,
  +won: {F.wins(~cands, ~mem, depth, state) == True{} : Bool}) ->
  {F.wins(~wide, ~mem, depth, state) == True{} : Bool}:
  match depth:
    case 0n: won
    case 1n+ +n:
      +go = F.draw_goal(~cands, G.draw(state, G.O{}))
      +gi = F.draw_goal(~cands, G.draw(state, G.I{}))
      +gs = F.draw_goal(~cands, G.draw(state, G.S{}))
      +gz = F.draw_goal(~cands, G.draw(state, G.Z{}))
      +gt = F.draw_goal(~cands, G.draw(state, G.T{}))
      +gl = F.draw_goal(~cands, G.draw(state, G.L{}))
      +gj = F.draw_goal(~cands, G.draw(state, G.J{}))
      +ho = F.draw_goal(~wide, G.draw(state, G.O{}))
      +hi = F.draw_goal(~wide, G.draw(state, G.I{}))
      +hs = F.draw_goal(~wide, G.draw(state, G.S{}))
      +hz = F.draw_goal(~wide, G.draw(state, G.Z{}))
      +ht = F.draw_goal(~wide, G.draw(state, G.T{}))
      +hl = F.draw_goal(~wide, G.draw(state, G.L{}))
      +hj = F.draw_goal(~wide, G.draw(state, G.J{}))
      +valid = Family.both_left(P.node_valid(state), unit => F.evaluate(~cands, ~mem, n, F.expand(~cands, state)), won)
      +body = Family.both_right(P.node_valid(state), unit => F.evaluate(~cands, ~mem, n, F.expand(~cands, state)), won)
      +r1 = Family.all_right(~cands, ~mem, n, go, F.All{gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}}, body)
      +r2 = Family.all_right(~cands, ~mem, n, gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}, r1)
      +r3 = Family.all_right(~cands, ~mem, n, gs, F.All{gz, F.All{gt, F.All{gl, gj}}}, r2)
      +r4 = Family.all_right(~cands, ~mem, n, gz, F.All{gt, F.All{gl, gj}}, r3)
      +r5 = Family.all_right(~cands, ~mem, n, gt, F.All{gl, gj}, r4)
      +r6 = Family.all_right(~cands, ~mem, n, gl, gj, r5)
      +wo = draw_lift(~cands, ~wide, ~mem, ~lists, n, G.draw(state, G.O{}),
        Family.all_left(~cands, ~mem, n, go, F.All{gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}}, body),
        +next => w => wins_lift(~cands, ~wide, ~mem, ~lists, n, next, w))
      +wi = draw_lift(~cands, ~wide, ~mem, ~lists, n, G.draw(state, G.I{}),
        Family.all_left(~cands, ~mem, n, gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}, r1),
        +next => w => wins_lift(~cands, ~wide, ~mem, ~lists, n, next, w))
      +ws = draw_lift(~cands, ~wide, ~mem, ~lists, n, G.draw(state, G.S{}),
        Family.all_left(~cands, ~mem, n, gs, F.All{gz, F.All{gt, F.All{gl, gj}}}, r2),
        +next => w => wins_lift(~cands, ~wide, ~mem, ~lists, n, next, w))
      +wz = draw_lift(~cands, ~wide, ~mem, ~lists, n, G.draw(state, G.Z{}),
        Family.all_left(~cands, ~mem, n, gz, F.All{gt, F.All{gl, gj}}, r3),
        +next => w => wins_lift(~cands, ~wide, ~mem, ~lists, n, next, w))
      +wt = draw_lift(~cands, ~wide, ~mem, ~lists, n, G.draw(state, G.T{}),
        Family.all_left(~cands, ~mem, n, gt, F.All{gl, gj}, r4),
        +next => w => wins_lift(~cands, ~wide, ~mem, ~lists, n, next, w))
      +wl = draw_lift(~cands, ~wide, ~mem, ~lists, n, G.draw(state, G.L{}),
        Family.all_left(~cands, ~mem, n, gl, gj, r5),
        +next => w => wins_lift(~cands, ~wide, ~mem, ~lists, n, next, w))
      +wj = draw_lift(~cands, ~wide, ~mem, ~lists, n, G.draw(state, G.J{}), r6,
        +next => w => wins_lift(~cands, ~wide, ~mem, ~lists, n, next, w))
      Layered.both_intro(P.node_valid(state), unit => F.evaluate(~wide, ~mem, n, F.expand(~wide, state)), valid,
        Layered.all_intro(~wide, ~mem, n, ho, F.All{hi, F.All{hs, F.All{hz, F.All{ht, F.All{hl, hj}}}}}, wo,
          Layered.all_intro(~wide, ~mem, n, hi, F.All{hs, F.All{hz, F.All{ht, F.All{hl, hj}}}}, wi,
            Layered.all_intro(~wide, ~mem, n, hs, F.All{hz, F.All{ht, F.All{hl, hj}}}, ws,
              Layered.all_intro(~wide, ~mem, n, hz, F.All{ht, F.All{hl, hj}}, wz,
                Layered.all_intro(~wide, ~mem, n, ht, F.All{hl, hj}, wt,
                  Layered.all_intro(~wide, ~mem, n, hl, hj, wl, wj)))))))

# Guarantees: a state that wins `depth` levels under candidates `cands` also wins them under any candidate function `wide` that lists every move that plays, with the same landing test.
# Why it matters: the candidate function only limits which moves are tried; a complete list never loses a win.
law wins_wider:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~wide: G.Turn -> +List<P.AtlasMove>
  for ~mem: G.Board -> Bool
  for ~lists: Lists(~wide)
  for +depth: Nat
  for +state: G.State
  for won: {F.wins(~cands, ~mem, depth, state) == True{} : Bool}
  {F.wins(~wide, ~mem, depth, state) == True{} : Bool}
def wins_wider(cands, wide, mem, lists, depth, state, won):
  wins_lift(~cands, ~wide, ~mem, ~lists, depth, state, won)

def every_lists(+turn: G.Turn, +move: P.AtlasMove, +next: G.State, +lines: Nat,
  played: {P.play_move(turn, move) == G.Played{next, lines} : G.Outcome}) ->
  E.Member(P.AtlasMove, move, F.every_move(turn)):
  played_is_candidate(turn, move, next, lines, played)

# Guarantees: a state that wins `depth` levels under any candidate function wins them under F.every_move, every rotation at every column 0..9, with the same landing test.
# Why it matters: lemmas proven with different strategy tables combine under the one candidate function the frontier uses.
law wins_every_move:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~mem: G.Board -> Bool
  for +depth: Nat
  for +state: G.State
  for won: {F.wins(~cands, ~mem, depth, state) == True{} : Bool}
  {F.wins(~F.every_move, ~mem, depth, state) == True{} : Bool}
def wins_every_move(cands, mem, depth, state, won):
  wins_lift(~cands, ~F.every_move, ~mem, ~every_lists, depth, state, won)

# Guarantees: if every listed board wins one whole bag under any candidate function, every listed board wins one whole bag under F.every_move with the same landing test.
# Why it matters: a closed family checked with a strategy table is a closed family under the frontier's candidates.
law closed_every_move:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~mem: G.Board -> Bool
  for boards: +List<G.Board>
  for +closed: {F.closed(~cands, ~mem, boards) == True{} : Bool}
  {F.closed(~F.every_move, ~mem, boards) == True{} : Bool}
def closed_every_move(cands, mem, boards, closed):
  match boards:
    case Nil{}: {==}
    case Con{+board, +rest}:
      Logic.and_intro(F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}), F.closed(~F.every_move, ~mem, rest),
        wins_every_move(~cands, ~mem, 7n, G.State{board, 0},
          Equality.and_left(F.wins(~cands, ~mem, 7n, G.State{board, 0}), F.closed(~cands, ~mem, rest), closed)),
        closed_every_move(~cands, ~mem, rest,
          Equality.and_right(F.wins(~cands, ~mem, 7n, G.State{board, 0}), F.closed(~cands, ~mem, rest), closed)))

# A closed instance of the candidate widening, from no candidates to F.every_move.
# It changes no law: `--verdict` reads each `~` hypothesis of a law as a
# constant of its type and needs one closed argument tuple that inhabits it,
# which a bend2 instance in the book supplies. It instantiates `wins_wider`,
# `wins_lift`, `draw_lift` and `hit_lift`.
def every_move_instance(+depth: Nat, +state: G.State,
  won: {F.wins(~(turn => []), ~(board => False{}), depth, state) == True{} : Bool}) ->
  {F.wins(~F.every_move, ~(board => False{}), depth, state) == True{} : Bool}:
  wins_wider(~(turn => []), ~F.every_move, ~(board => False{}), ~every_lists, depth, state, won)
