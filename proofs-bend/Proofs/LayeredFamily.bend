import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryStates.bend as B
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/LayeredFamily.bend as L
import ./Arithmetic.bend as A
import ./Equality.bend as Equality
import ./Policy.bend as Logic
import ./BoardSet.bend as BoardLaws
import ./BoundaryFamily.bend as Family
import ./FamilyEntry.bend as Entry
import ./ReturnBranches.bend as Branches

# 08. Online policies and entry
#
# A closed family is assembled from one-bag handoffs between layers.
#
#   wins_mono      a won bag stays won when the landing test accepts more
#   closed_mono    the same for every board of a list
#   closed_append  two closed lists join into one closed list
#
#   handoff(layer 0 -> layer 1)  ─ closed_mono ─┐
#   handoff(layer 1 -> family)   ───────────────┼─ closed_append ─> closed(family)
#                                               │
#   empty board in layer 0 ─ closed_member_wins, entry_from_boundary ─> entry
#
# Every step works on abstract states and Booleans: no equation between
# F.wins or F.closed terms is computed, so the laws stay cheap when the
# candidate list is concrete.

# Every board the narrow test accepts is accepted by the wide test.
def Implies(~narrow: G.Board -> Bool, ~wide: G.Board -> Bool) -> Type:
  @+board: G.Board -> {narrow(board) == True{} : Bool} -> {wide(board) == True{} : Bool}

# Introducing the short-circuit connectives.
def both_intro(first: Bool, rest: Unit -> Bool, left: {first == True{} : Bool},
  right: {rest(Unit{}) == True{} : Bool}) -> {F.both(first, rest) == True{} : Bool}:
  match first:
    case True{}: right
    case False{}: Empty.absurd({False{} == True{} : Bool}, A.false_true(left))

def either_left(first: Bool, rest: Unit -> Bool, left: {first == True{} : Bool}) ->
  {F.either(first, rest) == True{} : Bool}:
  match first:
    case True{}: {==}
    case False{}: Empty.absurd({rest(Unit{}) == True{} : Bool}, A.false_true(left))

def either_right(first: Bool, rest: Unit -> Bool, right: {rest(Unit{}) == True{} : Bool}) ->
  {F.either(first, rest) == True{} : Bool}:
  match first:
    case True{}: {==}
    case False{}: right

# The evaluator matches depth first, so each introduction splits on depth.
def all_intro(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +left: F.Goal, +right: F.Goal,
  won_left: {F.evaluate(~cands, ~mem, depth, left) == True{} : Bool},
  won_right: {F.evaluate(~cands, ~mem, depth, right) == True{} : Bool}) ->
  {F.evaluate(~cands, ~mem, depth, F.All{left, right}) == True{} : Bool}:
  match depth:
    case 0n:
      both_intro(F.evaluate(~cands, ~mem, 0n, left), unit => F.evaluate(~cands, ~mem, 0n, right), won_left, won_right)
    case 1n+ +n:
      both_intro(F.evaluate(~cands, ~mem, 1n+n, left), unit => F.evaluate(~cands, ~mem, 1n+n, right), won_left, won_right)

def any_intro_left(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +left: F.Goal, +right: F.Goal,
  won: {F.evaluate(~cands, ~mem, depth, left) == True{} : Bool}) ->
  {F.evaluate(~cands, ~mem, depth, F.Any{left, right}) == True{} : Bool}:
  match depth:
    case 0n:
      either_left(F.evaluate(~cands, ~mem, 0n, left), unit => F.evaluate(~cands, ~mem, 0n, right), won)
    case 1n+ +n:
      either_left(F.evaluate(~cands, ~mem, 1n+n, left), unit => F.evaluate(~cands, ~mem, 1n+n, right), won)

def any_intro_right(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +left: F.Goal, +right: F.Goal,
  won: {F.evaluate(~cands, ~mem, depth, right) == True{} : Bool}) ->
  {F.evaluate(~cands, ~mem, depth, F.Any{left, right}) == True{} : Bool}:
  match depth:
    case 0n:
      either_right(F.evaluate(~cands, ~mem, 0n, left), unit => F.evaluate(~cands, ~mem, 0n, right), won)
    case 1n+ +n:
      either_right(F.evaluate(~cands, ~mem, 1n+n, left), unit => F.evaluate(~cands, ~mem, 1n+n, right), won)

# A known leaf does not read the landing test.
def known_mono(~cands: G.Turn -> +List<P.AtlasMove>, ~narrow: G.Board -> Bool, ~wide: G.Board -> Bool,
  +depth: Nat, +bit: Bool, won: {F.evaluate(~cands, ~narrow, depth, F.Known{bit}) == True{} : Bool}) ->
  {F.evaluate(~cands, ~wide, depth, F.Known{bit}) == True{} : Bool}:
  match depth:
    case 0n: won
    case 1n+n: won

# A landed leaf keeps its validity and its exhausted bag; only the board test changes.
def landing_mono(~narrow: G.Board -> Bool, ~wide: G.Board -> Bool, ~Evidence: Data, ~implies: Evidence -> Implies(~narrow, ~wide), +proof: Evidence,
  +state: G.State, +won: {F.landing(~narrow, state) == True{} : Bool}) ->
  {F.landing(~wide, state) == True{} : Bool}:
  match state:
    case G.State{+board, +remaining}:
      +settled = Equality.and_right(P.node_valid(G.State{board, remaining}), F.settled(~narrow, G.State{board, remaining}), won)
      Logic.and_intro(P.node_valid(G.State{board, remaining}), F.settled(~wide, G.State{board, remaining}),
        Equality.and_left(P.node_valid(G.State{board, remaining}), F.settled(~narrow, G.State{board, remaining}), won),
        Logic.and_intro(U32.is_zero(remaining), wide(board),
          Equality.and_left(U32.is_zero(remaining), narrow(board), settled),
          implies(proof)(board, Equality.and_right(U32.is_zero(remaining), narrow(board), settled))))

def any_mono(~cands: G.Turn -> +List<P.AtlasMove>, ~narrow: G.Board -> Bool, ~wide: G.Board -> Bool,
  +depth: Nat, +left: F.Goal, +right: F.Goal,
  split: Or({F.evaluate(~cands, ~narrow, depth, left) == True{} : Bool}, {F.evaluate(~cands, ~narrow, depth, right) == True{} : Bool}),
  on_left: {F.evaluate(~cands, ~narrow, depth, left) == True{} : Bool} -> {F.evaluate(~cands, ~wide, depth, left) == True{} : Bool},
  on_right: {F.evaluate(~cands, ~narrow, depth, right) == True{} : Bool} -> {F.evaluate(~cands, ~wide, depth, right) == True{} : Bool}) ->
  {F.evaluate(~cands, ~wide, depth, F.Any{left, right}) == True{} : Bool}:
  match split:
    case Inl{hit}: any_intro_left(~cands, ~wide, depth, left, right, on_left(hit))
    case Inr{hit}: any_intro_right(~cands, ~wide, depth, left, right, on_right(hit))

# Structural walk over the goal; a positive-depth node descends one level.
def evaluate_mono(~cands: G.Turn -> +List<P.AtlasMove>, ~narrow: G.Board -> Bool, ~wide: G.Board -> Bool,
  ~Evidence: Data, ~implies: Evidence -> Implies(~narrow, ~wide), +proof: Evidence, +depth: Nat, goal: F.Goal,
  +won: {F.evaluate(~cands, ~narrow, depth, goal) == True{} : Bool}) ->
  {F.evaluate(~cands, ~wide, depth, goal) == True{} : Bool}:
  match depth goal:
    case +n F.Known{+bit}: known_mono(~cands, ~narrow, ~wide, n, bit, won)
    case 0n F.Node{+state}: landing_mono(~narrow, ~wide, ~Evidence, ~implies, proof, state, won)
    case 1n+ +n F.Node{+state}:
      both_intro(P.node_valid(state), unit => F.evaluate(~cands, ~wide, n, F.expand(~cands, state)),
        Family.both_left(P.node_valid(state), unit => F.evaluate(~cands, ~narrow, n, F.expand(~cands, state)), won),
        evaluate_mono(~cands, ~narrow, ~wide, ~Evidence, ~implies, proof, n, F.expand(~cands, state),
          Family.both_right(P.node_valid(state), unit => F.evaluate(~cands, ~narrow, n, F.expand(~cands, state)), won)))
    case +n F.All{+left, +right}:
      all_intro(~cands, ~wide, n, left, right,
        evaluate_mono(~cands, ~narrow, ~wide, ~Evidence, ~implies, proof, n, left, Family.all_left(~cands, ~narrow, n, left, right, won)),
        evaluate_mono(~cands, ~narrow, ~wide, ~Evidence, ~implies, proof, n, right, Family.all_right(~cands, ~narrow, n, left, right, won)))
    case +n F.Any{+left, +right}:
      any_mono(~cands, ~narrow, ~wide, n, left, right,
        Family.any_cases(~cands, ~narrow, n, left, right, won),
        hit => evaluate_mono(~cands, ~narrow, ~wide, ~Evidence, ~implies, proof, n, left, hit),
        hit => evaluate_mono(~cands, ~narrow, ~wide, ~Evidence, ~implies, proof, n, right, hit))

# Guarantees: a state that wins `depth` levels with landing test `narrow` also wins them with any landing test `wide` that accepts every board `narrow` accepts.
# Why it matters: a handoff proven into one layer counts as a handoff into any larger family.
law wins_mono:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~narrow: G.Board -> Bool
  for ~wide: G.Board -> Bool
  for ~implies: Implies(~narrow, ~wide)
  for +depth: Nat
  for +state: G.State
  for won: {F.wins(~cands, ~narrow, depth, state) == True{} : Bool}
  {F.wins(~cands, ~wide, depth, state) == True{} : Bool}
def wins_mono(cands, narrow, wide, implies, depth, state, won):
  evaluate_mono(~cands, ~narrow, ~wide, ~Unit, ~(unit => implies), Unit{}, depth, F.Node{state}, won)

# Carry a reusable witness through the induction. For instance it can
# be the result of a coverage check on a table supplied by a caller.
def widen(~cands: G.Turn -> +List<P.AtlasMove>, ~narrow: G.Board -> Bool, ~wide: G.Board -> Bool,
  ~Evidence: Data, ~implies: Evidence -> Implies(~narrow, ~wide), +proof: Evidence, boards: +List<G.Board>,
  +closed: {F.closed(~cands, ~narrow, boards) == True{} : Bool}) ->
  {F.closed(~cands, ~wide, boards) == True{} : Bool}:
  match boards:
    case Nil{}: {==}
    case Con{+board, +rest}:
      Logic.and_intro(F.wins(~cands, ~wide, 7n, G.State{board, 0}), F.closed(~cands, ~wide, rest),
        evaluate_mono(~cands, ~narrow, ~wide, ~Evidence, ~implies, proof, 7n, F.Node{G.State{board, 0}},
          Equality.and_left(F.wins(~cands, ~narrow, 7n, G.State{board, 0}), F.closed(~cands, ~narrow, rest), closed)),
        widen(~cands, ~narrow, ~wide, ~Evidence, ~implies, proof, rest,
          Equality.and_right(F.wins(~cands, ~narrow, 7n, G.State{board, 0}), F.closed(~cands, ~narrow, rest), closed)))

# Guarantees: if every listed board wins one whole bag into `narrow`, every listed board wins one whole bag into any `wide` that accepts every board `narrow` accepts.
# Why it matters: a handoff into the next layer lifts to a handoff into the whole family.
law closed_mono:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~narrow: G.Board -> Bool
  for ~wide: G.Board -> Bool
  for ~implies: Implies(~narrow, ~wide)
  for boards: +List<G.Board>
  for +closed: {F.closed(~cands, ~narrow, boards) == True{} : Bool}
  {F.closed(~cands, ~wide, boards) == True{} : Bool}
def closed_mono(cands, narrow, wide, implies, boards, closed):
  widen(~cands, ~narrow, ~wide, ~Unit, ~(unit => implies), Unit{}, boards, closed)

# Guarantees: two board lists closed under the same candidates and the same landing test join into one closed list.
# Why it matters: per-layer closure checks add up to the closure of the whole family.
law closed_append:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~mem: G.Board -> Bool
  for xs: +List<G.Board>
  for +ys: +List<G.Board>
  for +left: {F.closed(~cands, ~mem, xs) == True{} : Bool}
  for right: {F.closed(~cands, ~mem, ys) == True{} : Bool}
  {F.closed(~cands, ~mem, L.join(xs, ys)) == True{} : Bool}
def closed_append(cands, mem, xs, ys, left, right):
  match xs:
    case Nil{}: right
    case Con{+board, +rest}:
      Logic.and_intro(F.wins(~cands, ~mem, 7n, G.State{board, 0}), F.closed(~cands, ~mem, L.join(rest, ys)),
        Equality.and_left(F.wins(~cands, ~mem, 7n, G.State{board, 0}), F.closed(~cands, ~mem, rest), left),
        closed_append(~cands, ~mem, rest, ys,
          Equality.and_right(F.wins(~cands, ~mem, 7n, G.State{board, 0}), F.closed(~cands, ~mem, rest), left), right))

# Layer membership

def join_left(xs: +List<G.Board>, +ys: +List<G.Board>, +board: G.Board, found: E.Member(G.Board, board, xs)) ->
  E.Member(G.Board, board, L.join(xs, ys)):
  match xs:
    case Nil{}: Empty.absurd(E.Member(G.Board, board, ys), found)
    case Con{+head, +tail}:
      match found:
        case Inl{equal}: Inl{equal}
        case Inr{later}: Inr{join_left(tail, ys, board, later)}

def join_right(xs: +List<G.Board>, +ys: +List<G.Board>, +board: G.Board, found: E.Member(G.Board, board, ys)) ->
  E.Member(G.Board, board, L.join(xs, ys)):
  match xs:
    case Nil{}: found
    case Con{+head, +tail}: Inr{join_right(tail, ys, board, found)}

def layer_split(+layer: Boards.BoardSet, +rest: +List<Boards.BoardSet>, +board: G.Board,
  split: Or({Boards.has(layer, board) == True{} : Bool}, {L.any_has(rest, board) == True{} : Bool}),
  onward: {L.any_has(rest, board) == True{} : Bool} -> E.Member(G.Board, board, L.all_boards(rest))) ->
  E.Member(G.Board, board, L.all_boards(Con{layer, rest})):
  match split:
    case Inl{hit}:
      join_left(Boards.boards(layer), L.all_boards(rest), board, BoardLaws.has_member(layer, board, hit))
    case Inr{later}: join_right(Boards.boards(layer), L.all_boards(rest), board, onward(later))

# A board some layer holds is listed among the boards of all layers.
def any_has_member(layers: +List<Boards.BoardSet>, +board: G.Board,
  found: {L.any_has(layers, board) == True{} : Bool}) -> E.Member(G.Board, board, L.all_boards(layers)):
  match layers:
    case Nil{}: A.false_true(found)
    case Con{+layer, +rest}:
      layer_split(layer, rest, board,
        Family.either_cases(Boards.has(layer, board), unit => L.any_has(rest, board), found),
        later => any_has_member(rest, board, later))

# Guarantees: if a layer is one of the listed layers and holds a board, some listed layer holds that board.
# Why it matters: it is the implication `closed_mono` needs to lift a handoff into one layer to a handoff into the family.
law layer_has:
  for +layers: +List<Boards.BoardSet>
  for +layer: Boards.BoardSet
  for inside: E.Member(Boards.BoardSet, layer, layers)
  for +board: G.Board
  for found: {Boards.has(layer, board) == True{} : Bool}
  {L.any_has(layers, board) == True{} : Bool}
def layer_has(layers, layer, inside, board, found):
  match layers:
    case Nil{}: Empty.absurd({False{} == True{} : Bool}, inside)
    case Con{+head, +tail}:
      match inside:
        case Inl{equal}:
          either_left(Boards.has(head, board), unit => L.any_has(tail, board),
            Equal.trans(Bool, Boards.has(head, board), Boards.has(layer, board), True{},
              Equal.cong(Boards.BoardSet, Bool, set => Boards.has(set, board), head, layer,
                Equal.sym(Boards.BoardSet, layer, head, equal)),
              found))
        case Inr{later}:
          either_right(Boards.has(head, board), unit => L.any_has(tail, board),
            layer_has(tail, layer, later, board, found))

# Guarantees: a board that some layer holds has its exhausted-bag state in the boundary list of all layers' boards.
# Why it matters: the layered family test covers its board list, as the family reduction requires.
law layers_cover:
  for +layers: +List<Boards.BoardSet>
  for +board: G.Board
  for found: {L.any_has(layers, board) == True{} : Bool}
  {P.member(G.State{board, 0}, B.boundary_states(L.all_boards(layers))) == True{} : Bool}
def layers_cover(layers, board, found):
  Logic.member_complete(B.boundary_states(L.all_boards(layers)), G.State{board, 0},
    BoardLaws.boundary_member(L.all_boards(layers), board, any_has_member(layers, board, found)))

# Guarantees: if every layer hands off into the family of all layers, the boards of all layers are closed under that family.
# Why it matters: closure of a layered family is checked one layer at a time.
law handoffs_closed:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~all: +List<Boards.BoardSet>
  for layers: +List<Boards.BoardSet>
  for +handed: {L.handoffs(~cands, ~all, layers) == True{} : Bool}
  {F.closed(~cands, ~(board => L.any_has(all, board)), L.all_boards(layers)) == True{} : Bool}
def handoffs_closed(cands, all, layers, handed):
  match layers:
    case Nil{}: {==}
    case Con{+layer, +rest}:
      closed_append(~cands, ~(board => L.any_has(all, board)), Boards.boards(layer), L.all_boards(rest),
        Equality.and_left(L.handoff(~cands, ~(board => L.any_has(all, board)), layer), L.handoffs(~cands, ~all, rest), handed),
        handoffs_closed(~cands, ~all, rest,
          Equality.and_right(L.handoff(~cands, ~(board => L.any_has(all, board)), layer), L.handoffs(~cands, ~all, rest), handed)))

# Guarantees: a proven handoff of the head layer into the family and proven handoffs of the remaining layers give the handoffs of the whole list.
# Why it matters: each layer's handoff can be proven in its own lemma and joined here.
law handoffs_cons:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~all: +List<Boards.BoardSet>
  for +layer: Boards.BoardSet
  for +rest: +List<Boards.BoardSet>
  for head: {L.handoff(~cands, ~(board => L.any_has(all, board)), layer) == True{} : Bool}
  for tail: {L.handoffs(~cands, ~all, rest) == True{} : Bool}
  {L.handoffs(~cands, ~all, Con{layer, rest}) == True{} : Bool}
def handoffs_cons(cands, all, layer, rest, head, tail):
  Logic.and_intro(L.handoff(~cands, ~(board => L.any_has(all, board)), layer), L.handoffs(~cands, ~all, rest), head, tail)

# Guarantees: if the first layer holds the empty board and every layer hands off into the family of all layers, one bank and entry survive every finite legal draw sequence from the new game.
# Why it matters: the open family obligation splits into one handoff lemma per layer, with no covering, entry or height premise.
law layered_family_plays_forever:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~first: Boards.BoardSet
  for ~later: +List<Boards.BoardSet>
  for handed: {L.handoffs(~cands, ~Con{Boards.insert(first, G.empty()), later},
    Con{Boards.insert(first, G.empty()), later}) == True{} : Bool}
  Branches.InfinitePlay()
def layered_family_plays_forever(cands, first, later, handed):
  +closed = handoffs_closed(~cands, ~Con{Boards.insert(first, G.empty()), later},
    Con{Boards.insert(first, G.empty()), later}, handed)
  Family.boundary_family_plays_forever(~cands,
    ~(board => L.any_has(Con{Boards.insert(first, G.empty()), later}, board)),
    ~L.all_boards(Con{Boards.insert(first, G.empty()), later}),
    ~(+board => found => layers_cover(Con{Boards.insert(first, G.empty()), later}, board, found)),
    closed,
    Entry.entry_from_boundary(~cands, ~(board => L.any_has(Con{Boards.insert(first, G.empty()), later}, board)),
      Entry.closed_member_wins(~cands, ~(board => L.any_has(Con{Boards.insert(first, G.empty()), later}, board)),
        L.all_boards(Con{Boards.insert(first, G.empty()), later}), G.empty(), closed,
        join_left(Boards.boards(Boards.insert(first, G.empty())), L.all_boards(later), G.empty(),
          BoardLaws.has_member(Boards.insert(first, G.empty()), G.empty(),
            BoardLaws.insert_has(first, G.empty()))))))

# Guarantees: if the first layer, holding the empty board, hands off into the second layer, and the second layer hands off into either layer, one bank and entry survive every finite legal draw sequence from the new game.
# Why it matters: the two links are separate premises, so each can be proven in its own lemma with its own landing test.
law two_layer_family_plays_forever:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~first: Boards.BoardSet
  for ~second: Boards.BoardSet
  for step: {L.handoff(~cands, ~(board => Boards.has(second, board)), Boards.insert(first, G.empty())) == True{} : Bool}
  for fold: {L.handoff(~cands, ~(board => L.any_has([Boards.insert(first, G.empty()), second], board)), second) == True{} : Bool}
  Branches.InfinitePlay()
def two_layer_family_plays_forever(cands, first, second, step, fold):
  layered_family_plays_forever(~cands, ~first, ~[second],
    handoffs_cons(~cands, ~[Boards.insert(first, G.empty()), second], Boards.insert(first, G.empty()), [second],
      closed_mono(~cands, ~(board => Boards.has(second, board)),
        ~(board => L.any_has([Boards.insert(first, G.empty()), second], board)),
        ~(+board => found => layer_has([Boards.insert(first, G.empty()), second], second, Inr{Inl{{==}}}, board, found)),
        Boards.boards(Boards.insert(first, G.empty())), step),
      handoffs_cons(~cands, ~[Boards.insert(first, G.empty()), second], second, [], fold, {==})))

# A closed instance of the landing-test widening, at one test widened to itself.
# It changes no law: `--verdict` reads each `~` hypothesis of a law as a
# constant of its type and needs one closed argument tuple that inhabits it,
# which these two instances supply for the list and the single-state laws.
def same_test_instance() -> {F.closed(~F.every_move, ~(board => False{}), []) == True{} : Bool}:
  closed_mono(~F.every_move, ~(board => False{}), ~(board => False{}), ~(+board => found => found), [], {==})

def same_win_instance(+n: Nat, +state: G.State, won: {F.wins(~F.every_move, ~(board => False{}), n, state) == True{} : Bool}) ->
  {F.wins(~F.every_move, ~(board => False{}), n, state) == True{} : Bool}:
  wins_mono(~F.every_move, ~(board => False{}), ~(board => False{}), ~(+board => found => found), n, state, won)
