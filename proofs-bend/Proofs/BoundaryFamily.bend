import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R
import ../Tetris/ReturnBank.bend as Bank
import ../Tetris/ReturnDag.bend as Dag
import ../Tetris/BoundaryStates.bend as B
import ../Tetris/BoundaryFamily.bend as F
import ./Arithmetic.bend as A
import ./Equality.bend as Equality
import ./Policy.bend as Logic
import ./ReturnBranches.bend as Branches

# 1. Computed boundary families

# Unfolding the short-circuit connectives.
def both_left(first: Bool, rest: Unit -> Bool, holds: {F.both(first, rest) == True{} : Bool}) ->
  {first == True{} : Bool}:
  match first:
    case True{}: {==}
    case False{}: Empty.absurd({False{} == True{} : Bool}, A.false_true(holds))

def both_right(first: Bool, rest: Unit -> Bool, holds: {F.both(first, rest) == True{} : Bool}) ->
  {rest(Unit{}) == True{} : Bool}:
  match first:
    case True{}: holds
    case False{}: Empty.absurd({rest(Unit{}) == True{} : Bool}, A.false_true(holds))

def either_cases(first: Bool, rest: Unit -> Bool, holds: {F.either(first, rest) == True{} : Bool}) ->
  Or({first == True{} : Bool}, {rest(Unit{}) == True{} : Bool}):
  match first:
    case True{}: Inl{{==}}
    case False{}: Inr{holds}

# The evaluator matches depth first, so each unfolding splits on depth.
def known_false(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat,
  holds: {F.evaluate(~cands, ~mem, depth, F.Known{False{}}) == True{} : Bool}) -> Empty:
  match depth:
    case 0n: A.false_true(holds)
    case 1n+n: A.false_true(holds)

def all_left(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +left: F.Goal, +right: F.Goal,
  holds: {F.evaluate(~cands, ~mem, depth, F.All{left, right}) == True{} : Bool}) ->
  {F.evaluate(~cands, ~mem, depth, left) == True{} : Bool}:
  match depth:
    case 0n:
      both_left(F.evaluate(~cands, ~mem, 0n, left), unit => F.evaluate(~cands, ~mem, 0n, right), holds)
    case 1n+ +n:
      both_left(F.evaluate(~cands, ~mem, 1n+n, left), unit => F.evaluate(~cands, ~mem, 1n+n, right), holds)

def all_right(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +left: F.Goal, +right: F.Goal,
  holds: {F.evaluate(~cands, ~mem, depth, F.All{left, right}) == True{} : Bool}) ->
  {F.evaluate(~cands, ~mem, depth, right) == True{} : Bool}:
  match depth:
    case 0n:
      both_right(F.evaluate(~cands, ~mem, 0n, left), unit => F.evaluate(~cands, ~mem, 0n, right), holds)
    case 1n+ +n:
      both_right(F.evaluate(~cands, ~mem, 1n+n, left), unit => F.evaluate(~cands, ~mem, 1n+n, right), holds)

def any_cases(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +left: F.Goal, +right: F.Goal,
  holds: {F.evaluate(~cands, ~mem, depth, F.Any{left, right}) == True{} : Bool}) ->
  Or({F.evaluate(~cands, ~mem, depth, left) == True{} : Bool}, {F.evaluate(~cands, ~mem, depth, right) == True{} : Bool}):
  match depth:
    case 0n:
      either_cases(F.evaluate(~cands, ~mem, 0n, left), unit => F.evaluate(~cands, ~mem, 0n, right), holds)
    case 1n+ +n:
      either_cases(F.evaluate(~cands, ~mem, 1n+n, left), unit => F.evaluate(~cands, ~mem, 1n+n, right), holds)

# A winning candidate: its play succeeds and its successor wins the rest.
def Hit(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +turn: G.Turn) -> Type:
  Exists(P.AtlasMove, move => Exists(G.State, next => Exists(Nat, lines =>
    {P.play_move(turn, move) == G.Played{next, lines} : G.Outcome} &
    {F.wins(~cands, ~mem, depth, next) == True{} : Bool})))

def outcome_hit(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +turn: G.Turn,
  +move: P.AtlasMove, +outcome: G.Outcome,
  played: {P.play_move(turn, move) == outcome : G.Outcome},
  holds: {F.evaluate(~cands, ~mem, depth, F.outcome_goal(outcome)) == True{} : Bool}) ->
  Hit(~cands, ~mem, depth, turn):
  match outcome:
    case G.Invalid{}: Empty.absurd(Hit(~cands, ~mem, depth, turn), known_false(~cands, ~mem, depth, holds))
    case G.TopOut{}: Empty.absurd(Hit(~cands, ~mem, depth, turn), known_false(~cands, ~mem, depth, holds))
    case G.Played{+next, +lines}: (move, next, lines, played, holds)

def pick_head(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +turn: G.Turn,
  +move: P.AtlasMove, +rest: +List<P.AtlasMove>,
  split: Or({F.evaluate(~cands, ~mem, depth, F.outcome_goal(P.play_move(turn, move))) == True{} : Bool},
    {F.evaluate(~cands, ~mem, depth, F.reply_goal(rest, turn)) == True{} : Bool}),
  onward: {F.evaluate(~cands, ~mem, depth, F.reply_goal(rest, turn)) == True{} : Bool} -> Hit(~cands, ~mem, depth, turn)) ->
  Hit(~cands, ~mem, depth, turn):
  match split:
    case Inl{first}: outcome_hit(~cands, ~mem, depth, turn, move, P.play_move(turn, move), {==}, first)
    case Inr{later}: onward(later)

# The first candidate whose subgame wins.
def pick(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +turn: G.Turn,
  moves: +List<P.AtlasMove>,
  holds: {F.evaluate(~cands, ~mem, depth, F.reply_goal(moves, turn)) == True{} : Bool}) ->
  Hit(~cands, ~mem, depth, turn):
  match moves:
    case Nil{}: Empty.absurd(Hit(~cands, ~mem, depth, turn), known_false(~cands, ~mem, depth, holds))
    case Con{+move, +rest}:
      pick_head(~cands, ~mem, depth, turn, move, rest,
        any_cases(~cands, ~mem, depth, F.outcome_goal(P.play_move(turn, move)), F.reply_goal(rest, turn), holds),
        later => pick(~cands, ~mem, depth, turn, rest, later))

# A successor that wins the rest of the bag has a checked return tree.
def Onward(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +boards: +List<G.Board>, +depth: Nat) -> Type:
  @+next: G.State -> {F.wins(~cands, ~mem, depth, next) == True{} : Bool} ->
    Exists(R.ReturnTree, tree => {R.check(tree, F.family(boards), next) == True{} : Bool})

def unavailable(+state: G.State, +goal: R.ReturnTarget, +piece: G.Piece,
  +move: P.AtlasMove, +next: G.State, +child: R.ReturnTree,
  absent: {G.draw(state, piece) == None{} : Maybe<&2, G.Turn>}) ->
  {Branches.checked(goal, G.draw(state, piece), R.ReturnEdge{move, next, child}) == True{} : Bool}:
  %Equal.sym(Maybe<&2, G.Turn>, G.draw(state, piece), None{}, absent) :
    {Branches.checked(goal, _, R.ReturnEdge{move, next, child}) == True{} : Bool}
  {==}

def reply_hit(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +boards: +List<G.Board>,
  +depth: Nat, +state: G.State, +piece: G.Piece, +turn: G.Turn,
  drawn: {G.draw(state, piece) == Some{turn} : Maybe<&2, G.Turn>},
  hit: Hit(~cands, ~mem, depth, turn), recurse: Onward(~cands, ~mem, boards, depth)) ->
  Branches.Reply(state, F.family(boards), piece):
  (+move, +next, +lines, played, won) = hit
  Branches.continue_after_play(state, F.family(boards), piece, turn, move, next, lines, drawn, played,
    recurse(next, won))

def reply(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +boards: +List<G.Board>,
  +depth: Nat, +state: G.State, +piece: G.Piece, +drawn: Maybe<&2, G.Turn>,
  aligned: {G.draw(state, piece) == drawn : Maybe<&2, G.Turn>},
  holds: {F.evaluate(~cands, ~mem, depth, F.draw_goal(~cands, drawn)) == True{} : Bool},
  recurse: Onward(~cands, ~mem, boards, depth)) ->
  Branches.Reply(state, F.family(boards), piece):
  match drawn:
    case None{}:
      (R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, G.init(), R.Finish{}},
        unavailable(state, F.family(boards), piece, P.AtlasMove{G.R0{}, 0n}, G.init(), R.Finish{}, aligned))
    case Some{+turn}:
      reply_hit(~cands, ~mem, boards, depth, state, piece, turn, aligned,
        pick(~cands, ~mem, depth, turn, cands(turn), holds), recurse)

# Every board the family test accepts has its exhausted-bag state listed.
def CoversAt(~mem: G.Board -> Bool, +boards: +List<G.Board>) -> Type:
  @+board: G.Board -> {mem(board) == True{} : Bool} ->
    {P.member(G.State{board, 0}, B.boundary_states(boards)) == True{} : Bool}

# A list may be too large to normalize at a template argument. The
# extractor passes the list as ordinary data with reusable evidence.
# Only the landing case needs to turn that evidence into membership.
def settle(~mem: G.Board -> Bool, ~Evidence: +List<G.Board> -> Data,
  ~cover: @+boards: +List<G.Board> -> Evidence(boards) -> CoversAt(~mem, boards),
  +boards: +List<G.Board>, +proof: Evidence(boards),
  +board: G.Board, +remaining: U32,
  +holds: {F.settled(~mem, G.State{board, remaining}) == True{} : Bool}) ->
  {P.member(G.State{board, remaining}, B.boundary_states(boards)) == True{} : Bool}:
  +zero = Equality.column_sound(remaining, 0, Equality.and_left(U32.is_zero(remaining), mem(board), holds))
  %Equal.sym(U32, remaining, 0, zero) : {P.member(G.State{board, _}, B.boundary_states(boards)) == True{} : Bool}
  cover(boards, proof)(board, Equality.and_right(U32.is_zero(remaining), mem(board), holds))

# A depth-zero win is an accepted leaf of the family target.
def landing_reaches(~mem: G.Board -> Bool, ~Evidence: +List<G.Board> -> Data,
  ~cover: @+boards: +List<G.Board> -> Evidence(boards) -> CoversAt(~mem, boards),
  +boards: +List<G.Board>, +proof: Evidence(boards),
  +state: G.State, +holds: {F.landing(~mem, state) == True{} : Bool}) ->
  {R.check(R.Finish{}, F.family(boards), state) == True{} : Bool}:
  match state:
    case G.State{+board, +remaining}:
      Logic.and_intro(P.node_valid(G.State{board, remaining}), P.member(G.State{board, remaining}, B.boundary_states(boards)),
        Equality.and_left(P.node_valid(G.State{board, remaining}), F.settled(~mem, G.State{board, remaining}), holds),
        settle(~mem, ~Evidence, ~cover, boards, proof, board, remaining,
          Equality.and_right(P.node_valid(G.State{board, remaining}), F.settled(~mem, G.State{board, remaining}), holds)))

# A positive-depth win gives one checked reply for each of the seven pieces.
def responses(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +boards: +List<G.Board>,
  +depth: Nat, +state: G.State, +holds: {F.wins(~cands, ~mem, 1n+depth, state) == True{} : Bool},
  ro: Onward(~cands, ~mem, boards, depth), ri: Onward(~cands, ~mem, boards, depth),
  rs: Onward(~cands, ~mem, boards, depth), rz: Onward(~cands, ~mem, boards, depth),
  rt: Onward(~cands, ~mem, boards, depth), rl: Onward(~cands, ~mem, boards, depth),
  rj: Onward(~cands, ~mem, boards, depth)) ->
  Branches.Responses(state, F.family(boards)):
  +go = F.draw_goal(~cands, G.draw(state, G.O{}))
  +gi = F.draw_goal(~cands, G.draw(state, G.I{}))
  +gs = F.draw_goal(~cands, G.draw(state, G.S{}))
  +gz = F.draw_goal(~cands, G.draw(state, G.Z{}))
  +gt = F.draw_goal(~cands, G.draw(state, G.T{}))
  +gl = F.draw_goal(~cands, G.draw(state, G.L{}))
  +gj = F.draw_goal(~cands, G.draw(state, G.J{}))
  +valid = both_left(P.node_valid(state), unit => F.evaluate(~cands, ~mem, depth, F.expand(~cands, state)), holds)
  +body = both_right(P.node_valid(state), unit => F.evaluate(~cands, ~mem, depth, F.expand(~cands, state)), holds)
  +r1 = all_right(~cands, ~mem, depth, go, F.All{gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}}, body)
  +r2 = all_right(~cands, ~mem, depth, gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}, r1)
  +r3 = all_right(~cands, ~mem, depth, gs, F.All{gz, F.All{gt, F.All{gl, gj}}}, r2)
  +r4 = all_right(~cands, ~mem, depth, gz, F.All{gt, F.All{gl, gj}}, r3)
  +r5 = all_right(~cands, ~mem, depth, gt, F.All{gl, gj}, r4)
  +r6 = all_right(~cands, ~mem, depth, gl, gj, r5)
  (valid,
   reply(~cands, ~mem, boards, depth, state, G.O{}, G.draw(state, G.O{}), {==},
     all_left(~cands, ~mem, depth, go, F.All{gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}}, body), ro),
   reply(~cands, ~mem, boards, depth, state, G.I{}, G.draw(state, G.I{}), {==},
     all_left(~cands, ~mem, depth, gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}, r1), ri),
   reply(~cands, ~mem, boards, depth, state, G.S{}, G.draw(state, G.S{}), {==},
     all_left(~cands, ~mem, depth, gs, F.All{gz, F.All{gt, F.All{gl, gj}}}, r2), rs),
   reply(~cands, ~mem, boards, depth, state, G.Z{}, G.draw(state, G.Z{}), {==},
     all_left(~cands, ~mem, depth, gz, F.All{gt, F.All{gl, gj}}, r3), rz),
   reply(~cands, ~mem, boards, depth, state, G.T{}, G.draw(state, G.T{}), {==},
     all_left(~cands, ~mem, depth, gt, F.All{gl, gj}, r4), rt),
   reply(~cands, ~mem, boards, depth, state, G.L{}, G.draw(state, G.L{}), {==},
     all_left(~cands, ~mem, depth, gl, gj, r5), rl),
   reply(~cands, ~mem, boards, depth, state, G.J{}, G.draw(state, G.J{}), {==}, r6, rj))

# A bank row must play at least once. Keep this extra fact on every
# positive-depth result, then forget it for a child or the initial tree.
# This lets both kinds of caller share one seven-reply recursion.
def Witness(+boards: +List<G.Board>, depth: Nat, +state: G.State) -> Type:
  match depth:
    case 0n: Exists(R.ReturnTree, tree => {R.check(tree, F.family(boards), state) == True{} : Bool})
    case 1n+n: Exists(R.ReturnTree, tree => {Bank.check_row(tree, F.family(boards), state) == True{} : Bool})

def to_check(+goal: R.ReturnTarget, +state: G.State,
  first: Exists(R.ReturnTree, tree => {Bank.check_row(tree, goal, state) == True{} : Bool})) ->
  Exists(R.ReturnTree, tree => {R.check(tree, goal, state) == True{} : Bool}):
  (+tree, row) = first
  (tree, Equality.and_right(Dag.nonempty(tree), R.check(tree, goal, state), row))

def child(+boards: +List<G.Board>, +depth: Nat, +state: G.State, witness: Witness(boards, depth, state)) ->
  Exists(R.ReturnTree, tree => {R.check(tree, F.family(boards), state) == True{} : Bool}):
  match depth:
    case 0n: witness
    case 1n+n: to_check(F.family(boards), state, witness)

# Every win, at any depth, is a checked return tree into the family.
# The tree plays the first winning candidate for each draw.
def extract(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, ~Evidence: +List<G.Board> -> Data,
  ~cover: @+boards: +List<G.Board> -> Evidence(boards) -> CoversAt(~mem, boards),
  +boards: +List<G.Board>, +proof: Evidence(boards),
  +depth: Nat, +state: G.State,
  +holds: {F.wins(~cands, ~mem, depth, state) == True{} : Bool}) ->
  Witness(boards, depth, state):
  match depth:
    case 0n: (R.Finish{}, landing_reaches(~mem, ~Evidence, ~cover, boards, proof, state, holds))
    case 1n+ +n:
      Branches.renewal(state, F.family(boards),
        responses(~cands, ~mem, boards, n, state, holds,
          +next => won => child(boards, n, next, extract(~cands, ~mem, ~Evidence, ~cover, boards, proof, n, next, won)),
          +next => won => child(boards, n, next, extract(~cands, ~mem, ~Evidence, ~cover, boards, proof, n, next, won)),
          +next => won => child(boards, n, next, extract(~cands, ~mem, ~Evidence, ~cover, boards, proof, n, next, won)),
          +next => won => child(boards, n, next, extract(~cands, ~mem, ~Evidence, ~cover, boards, proof, n, next, won)),
          +next => won => child(boards, n, next, extract(~cands, ~mem, ~Evidence, ~cover, boards, proof, n, next, won)),
          +next => won => child(boards, n, next, extract(~cands, ~mem, ~Evidence, ~cover, boards, proof, n, next, won)),
          +next => won => child(boards, n, next, extract(~cands, ~mem, ~Evidence, ~cover, boards, proof, n, next, won))))

# One checked bank row per listed board, in list order.
def rows(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, ~Evidence: +List<G.Board> -> Data,
  ~cover: @+boards: +List<G.Board> -> Evidence(boards) -> CoversAt(~mem, boards),
  +boards: +List<G.Board>, +proof: Evidence(boards),
  todo: +List<G.Board>,
  +holds: {F.closed(~cands, ~mem, todo) == True{} : Bool}) ->
  Branches.CheckedRows(B.boundary_states(todo), F.family(boards)):
  match todo:
    case Nil{}: ([], {==}, {==})
    case Con{+board, +rest}:
      Branches.add_responses(G.State{board, 0}, B.boundary_states(rest), F.family(boards),
        extract(~cands, ~mem, ~Evidence, ~cover, boards, proof, 7n, G.State{board, 0},
          Equality.and_left(F.wins(~cands, ~mem, 7n, G.State{board, 0}), F.closed(~cands, ~mem, rest), holds)),
        rows(~cands, ~mem, ~Evidence, ~cover, boards, proof, rest,
          Equality.and_right(F.wins(~cands, ~mem, 7n, G.State{board, 0}), F.closed(~cands, ~mem, rest), holds)))

# A proof of coverage may be shared between each row and the entry.
# Keeping the dependent function type explicit here avoids evaluating
# the board list during conversion of a symbolic family.
def from_cover(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool,
  ~Evidence: +List<G.Board> -> Data,
  ~cover: @+boards: +List<G.Board> -> Evidence(boards) -> CoversAt(~mem, boards),
  +boards: +List<G.Board>, +proof: Evidence(boards),
  closed: {F.closed(~cands, ~mem, boards) == True{} : Bool},
  entry: {F.wins(~cands, ~mem, 7n, G.init()) == True{} : Bool}) -> Branches.InfinitePlay():
  Branches.repeat_bank(B.boundary_states(boards), rows(~cands, ~mem, ~Evidence, ~cover, boards, proof, boards, closed),
    to_check(F.family(boards), G.init(),
      extract(~cands, ~mem, ~Evidence, ~cover, boards, proof, 7n, G.init(), entry)))

# Existing callers supply a literal list. Equality with that list is
# enough evidence, so their public statements need no extra premise.
def Covers(~mem: G.Board -> Bool, ~boards: +List<G.Board>) -> Type:
  CoversAt(~mem, boards)

def cover_eq(~mem: G.Board -> Bool, ~boards: +List<G.Board>, ~covers: Covers(~mem, ~boards), +xs: +List<G.Board>,
  eq: {boards == xs : +List<G.Board>}) -> CoversAt(~mem, xs):
  %eq : CoversAt(~mem, _)
  covers

# Guarantees: if every listed boundary board wins one whole bag into the family, the family test only accepts listed boards, and the new game wins its first bag into the family, then one bank and entry survive every finite legal draw sequence.
# Why it matters: infinite play reduces to one decidable check over bag-boundary boards; the within-bag strategy is computed by the candidate order, not stored.
law boundary_family_plays_forever:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~mem: G.Board -> Bool
  for ~boards: +List<G.Board>
  for ~covers: Covers(~mem, ~boards)
  for closed: {F.closed(~cands, ~mem, boards) == True{} : Bool}
  for entry: {F.wins(~cands, ~mem, 7n, G.init()) == True{} : Bool}
  Branches.InfinitePlay()
def boundary_family_plays_forever(cands, mem, boards, covers, closed, entry):
  from_cover(~cands, ~mem, ~(xs => {boards == xs : +List<G.Board>}), ~cover_eq(~mem, ~boards, ~covers),
    boards, {==}, closed, entry)

# Guarantees: with every rotation at every column as candidates and exact list membership as the family test, a closed boundary list entered by the first bag yields infinite play.
# Why it matters: wiring a concrete family needs only the board list and two Boolean checks, with no covering premise.
law boundary_bank_plays_forever:
  for ~boards: +List<G.Board>
  for closed: {F.closed(~F.every_move, ~(board => F.listed(boards, board)), boards) == True{} : Bool}
  for entry: {F.wins(~F.every_move, ~(board => F.listed(boards, board)), 7n, G.init()) == True{} : Bool}
  Branches.InfinitePlay()
def boundary_bank_plays_forever(boards, closed, entry):
  boundary_family_plays_forever(~F.every_move, ~(board => F.listed(boards, board)), ~boards,
    ~(+board => found => found), closed, entry)

# A closed instance of the reduction, at the empty family. It changes no law:
# `--verdict` reads each `~` hypothesis of a law as a constant of its type and
# needs one closed argument tuple that inhabits it, which a bend2 instance in
# the book supplies. Every template on this file's path is instantiated here.
def empty_bank_instance(entry: {F.wins(~F.every_move, ~(board => F.listed([], board)), 7n, G.init()) == True{} : Bool}) ->
  Branches.InfinitePlay():
  boundary_bank_plays_forever(~[], {==}, entry)
