import Base
import ../Tetris/Game.bend as G
import ../Tetris/Equality.bend as E
import ../Tetris/Policy.bend as P
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/LayeredFamily.bend as L
import ../Tetris/FastPlay.bend as Fast
import ../Tetris/WidthCert.bend as W
import ./Arithmetic.bend as A
import ./Equality.bend as Equality
import ./Policy.bend as Logic
import ./FastPlay.bend as FastPlay
import ./LayeredFamily.bend as Layered
import ./EveryMove.bend as Every

# 08. Online policies and entry
#
# A width certificate (Tetris/WidthCert.bend) that passes `W.check` wins
# every bag it stores against every order, under `F.every_move`. Soundness
# holds for every certificate value, however it was built: a successor is
# accepted only when it equals, mask and board, a node of a leaf that the
# check covered, and that node owes one placement fewer.
#
#   W.check ──> every node of every leaf: valid, and each piece of its bag
#               plays (Fast.play = G.play) onto node `slot` of the next leaf
#                         │
#   induction on the placements owed (`core`): a checked node owing n wins n
#                         │ the played move is one of C.candidates()
#                         v                    (`played_is_candidate`)
#   F.wins(~F.every_move, ~mem, n, State{board, mask})
#
# No candidate function is built from the certificate: each draw is won by
# the listed move as a member of every rotation at every column
# (`Every.any_member`), so the conclusion is already in the frontier's
# candidates and the certificate is an ordinary argument, not a template
# parameter. Every step works on abstract states: no equation between
# F.wins terms is computed.

# Small facts

def same_sound(a: Nat, b: Nat, holds: {W.same(a, b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+q: Empty.absurd({0n == 1n+q : Nat}, A.false_true(holds))
    case 1n+p 0n: Empty.absurd({1n+p == 0n : Nat}, A.false_true(holds))
    case 1n+ +p 1n+ +q:
      %same_sound(p, q, holds) : {1n+p == 1n+_ : Nat}
      {==}

def state_eq(+b1: G.Board, +b2: G.Board, +m1: U32, +m2: U32, eb: {b1 == b2 : G.Board}, em: {m1 == m2 : U32}) ->
  {G.State{b1, m1} == G.State{b2, m2} : G.State}:
  Equal.trans(G.State, G.State{b1, m1}, G.State{b2, m1}, G.State{b2, m2},
    Equal.cong(G.Board, G.State, x => G.State{x, m1}, b1, b2, eb),
    Equal.cong(U32, G.State, y => G.State{b2, y}, m1, m2, em))

# A win carries over along a state equality.
def win_at(~mem: G.Board -> Bool, +n: Nat, +a: G.State, +b: G.State, eq: {a == b : G.State},
  won: {F.wins(~F.every_move, ~mem, n, b) == True{} : Bool}) ->
  {F.wins(~F.every_move, ~mem, n, a) == True{} : Bool}:
  Equal.trans(Bool, F.wins(~F.every_move, ~mem, n, a), F.wins(~F.every_move, ~mem, n, b), True{},
    Equal.cong(G.State, Bool, s => F.wins(~F.every_move, ~mem, n, s), a, b, eq), won)

def count_at(+mask: U32, +leaf: U32, +n: Nat, eq: {mask == leaf : U32}, owes: {W.count(mask) == n : Nat}) ->
  {W.count(leaf) == n : Nat}:
  Equal.trans(Nat, W.count(leaf), W.count(mask), n,
    Equal.cong(U32, Nat, x => W.count(x), leaf, mask, Equal.sym(U32, mask, leaf, eq)), owes)

# The induction hypothesis: every checked node owing `n` placements wins them.
def Hyp(~mem: G.Board -> Bool, +cert: W.Cert, +n: Nat) -> Type:
  @+mask: U32 -> @+node: W.Node -> {W.check_node(~mem, cert, mask, node) == True{} : Bool} ->
    {W.count(mask) == n : Nat} -> {F.wins(~F.every_move, ~mem, n, G.State{W.node_board(node), mask}) == True{} : Bool}

# A positive lookup reaches a checked node

def slot_win_w(~mem: G.Board -> Bool, +cert: W.Cert, +n: Nat, nodes: W.Nodes, k: Nat, w: Word(k),
  +board: G.Board, +mask: U32, +leaf: U32,
  at: {W.at_slot_w(nodes, k, w, board) == True{} : Bool},
  all: {W.check_nodes(~mem, cert, leaf, nodes) == True{} : Bool},
  +same_mask: {mask == leaf : U32}, owes: {W.count(leaf) == n : Nat}, hyp: Hyp(~mem, cert, n)) ->
  {F.wins(~F.every_move, ~mem, n, G.State{board, mask}) == True{} : Bool}:
  match nodes:
    case W.Bare{}: Empty.absurd({F.wins(~F.every_move, ~mem, n, G.State{board, mask}) == True{} : Bool}, A.false_true(at))
    case W.Tip{+node}:
      win_at(~mem, n, G.State{board, mask}, G.State{W.node_board(node), leaf},
        state_eq(board, W.node_board(node), mask, leaf, Equality.board_sound(board, W.node_board(node), at), same_mask),
        hyp(leaf, node, all, owes))
    case W.Pair{+low, +high}:
      match k:
        case 0n: Empty.absurd({F.wins(~F.every_move, ~mem, n, G.State{board, mask}) == True{} : Bool}, A.false_true(at))
        case 1n+p:
          match w:
            case WCon{True{}, t}:
              slot_win_w(~mem, cert, n, high, p, t, board, mask, leaf, at,
                Equality.and_right(W.check_nodes(~mem, cert, leaf, low), W.check_nodes(~mem, cert, leaf, high), all),
                same_mask, owes, hyp)
            case WCon{False{}, t}:
              slot_win_w(~mem, cert, n, low, p, t, board, mask, leaf, at,
                Equality.and_left(W.check_nodes(~mem, cert, leaf, low), W.check_nodes(~mem, cert, leaf, high), all),
                same_mask, owes, hyp)

def slot_win(~mem: G.Board -> Bool, +cert: W.Cert, +n: Nat, nodes: W.Nodes, slot: U32,
  +board: G.Board, +mask: U32, +leaf: U32,
  at: {W.at_slot(nodes, slot, board) == True{} : Bool},
  all: {W.check_nodes(~mem, cert, leaf, nodes) == True{} : Bool},
  +same_mask: {mask == leaf : U32}, owes: {W.count(leaf) == n : Nat}, hyp: Hyp(~mem, cert, n)) ->
  {F.wins(~F.every_move, ~mem, n, G.State{board, mask}) == True{} : Bool}:
  match slot:
    case U32{w}: slot_win_w(~mem, cert, n, nodes, 32n, w, board, mask, leaf, at, all, same_mask, owes, hyp)

# Search a pair: the low side if it holds the board, else the high side.
def seek_pick(~mem: G.Board -> Bool, +cert: W.Cert, +n: Nat, +low: W.Nodes, +high: W.Nodes,
  +board: G.Board, +mask: U32, +leaf: U32, hit: Bool,
  +aligned: {W.seek(low, board) == hit : Bool},
  found: {P.member_next(hit, unit => W.seek(high, board)) == True{} : Bool},
  +all: {Bool.and(W.check_nodes(~mem, cert, leaf, low), W.check_nodes(~mem, cert, leaf, high)) == True{} : Bool},
  hyp: Hyp(~mem, cert, n),
  go_low: {W.seek(low, board) == True{} : Bool} -> {W.check_nodes(~mem, cert, leaf, low) == True{} : Bool} ->
    Hyp(~mem, cert, n) -> {F.wins(~F.every_move, ~mem, n, G.State{board, mask}) == True{} : Bool},
  go_high: {W.seek(high, board) == True{} : Bool} -> {W.check_nodes(~mem, cert, leaf, high) == True{} : Bool} ->
    Hyp(~mem, cert, n) -> {F.wins(~F.every_move, ~mem, n, G.State{board, mask}) == True{} : Bool}) ->
  {F.wins(~F.every_move, ~mem, n, G.State{board, mask}) == True{} : Bool}:
  match hit:
    case True{}:
      go_low(aligned, Equality.and_left(W.check_nodes(~mem, cert, leaf, low), W.check_nodes(~mem, cert, leaf, high), all), hyp)
    case False{}:
      go_high(found, Equality.and_right(W.check_nodes(~mem, cert, leaf, low), W.check_nodes(~mem, cert, leaf, high), all), hyp)

def seek_win(~mem: G.Board -> Bool, +cert: W.Cert, +n: Nat, nodes: W.Nodes,
  +board: G.Board, +mask: U32, +leaf: U32,
  found: {W.seek(nodes, board) == True{} : Bool},
  all: {W.check_nodes(~mem, cert, leaf, nodes) == True{} : Bool},
  +same_mask: {mask == leaf : U32}, +owes: {W.count(leaf) == n : Nat}, hyp: Hyp(~mem, cert, n)) ->
  {F.wins(~F.every_move, ~mem, n, G.State{board, mask}) == True{} : Bool}:
  match nodes:
    case W.Bare{}: Empty.absurd({F.wins(~F.every_move, ~mem, n, G.State{board, mask}) == True{} : Bool}, A.false_true(found))
    case W.Tip{+node}:
      win_at(~mem, n, G.State{board, mask}, G.State{W.node_board(node), leaf},
        state_eq(board, W.node_board(node), mask, leaf, Equality.board_sound(board, W.node_board(node), found), same_mask),
        hyp(leaf, node, all, owes))
    case W.Pair{+low, +high}:
      seek_pick(~mem, cert, n, low, high, board, mask, leaf, W.seek(low, board), {==}, found, all, hyp,
        later => more => h => seek_win(~mem, cert, n, low, board, mask, leaf, later, more, same_mask, owes, h),
        later => more => h => seek_win(~mem, cert, n, high, board, mask, leaf, later, more, same_mask, owes, h))

def lands_win(~mem: G.Board -> Bool, +cert: W.Cert, +left: Nat, part: W.Cert, n: Nat, w: Word(n),
  +slot: U32, +board: G.Board, +mask: U32,
  +found: {W.lands_w(part, n, w, slot, board, mask) == True{} : Bool},
  all: {W.check_in(~mem, cert, part) == True{} : Bool},
  +owes: {W.count(mask) == left : Nat}, hyp: Hyp(~mem, cert, left)) ->
  {F.wins(~F.every_move, ~mem, left, G.State{board, mask}) == True{} : Bool}:
  match part:
    case W.Vacant{}: Empty.absurd({F.wins(~F.every_move, ~mem, left, G.State{board, mask}) == True{} : Bool}, A.false_true(found))
    case W.Leaf{+leaf, +nodes}:
      +eq = Equality.column_sound(mask, leaf,
        Equality.and_left(E.column_same(mask, leaf), W.at_slot(nodes, slot, board), found))
      slot_win(~mem, cert, left, nodes, slot, board, mask, leaf,
        Equality.and_right(E.column_same(mask, leaf), W.at_slot(nodes, slot, board), found), all,
        eq, count_at(mask, leaf, left, eq, owes), hyp)
    case W.Split{+off, +on}:
      match n:
        case 0n: Empty.absurd({F.wins(~F.every_move, ~mem, left, G.State{board, mask}) == True{} : Bool}, A.false_true(found))
        case 1n+p:
          match w:
            case WCon{True{}, t}:
              lands_win(~mem, cert, left, on, p, t, slot, board, mask, found,
                Equality.and_right(W.check_in(~mem, cert, off), W.check_in(~mem, cert, on), all), owes, hyp)
            case WCon{False{}, t}:
              lands_win(~mem, cert, left, off, p, t, slot, board, mask, found,
                Equality.and_left(W.check_in(~mem, cert, off), W.check_in(~mem, cert, on), all), owes, hyp)

def has_win(~mem: G.Board -> Bool, +cert: W.Cert, +left: Nat, part: W.Cert, n: Nat, w: Word(n),
  +board: G.Board, +mask: U32,
  +found: {W.has_w(part, n, w, board, mask) == True{} : Bool},
  all: {W.check_in(~mem, cert, part) == True{} : Bool},
  +owes: {W.count(mask) == left : Nat}, hyp: Hyp(~mem, cert, left)) ->
  {F.wins(~F.every_move, ~mem, left, G.State{board, mask}) == True{} : Bool}:
  match part:
    case W.Vacant{}: Empty.absurd({F.wins(~F.every_move, ~mem, left, G.State{board, mask}) == True{} : Bool}, A.false_true(found))
    case W.Leaf{+leaf, +nodes}:
      +eq = Equality.column_sound(mask, leaf,
        Equality.and_left(E.column_same(mask, leaf), W.seek(nodes, board), found))
      seek_win(~mem, cert, left, nodes, board, mask, leaf,
        Equality.and_right(E.column_same(mask, leaf), W.seek(nodes, board), found), all,
        eq, count_at(mask, leaf, left, eq, owes), hyp)
    case W.Split{+off, +on}:
      match n:
        case 0n: Empty.absurd({F.wins(~F.every_move, ~mem, left, G.State{board, mask}) == True{} : Bool}, A.false_true(found))
        case 1n+p:
          match w:
            case WCon{True{}, t}:
              has_win(~mem, cert, left, on, p, t, board, mask, found,
                Equality.and_right(W.check_in(~mem, cert, off), W.check_in(~mem, cert, on), all), owes, hyp)
            case WCon{False{}, t}:
              has_win(~mem, cert, left, off, p, t, board, mask, found,
                Equality.and_left(W.check_in(~mem, cert, off), W.check_in(~mem, cert, on), all), owes, hyp)

def lands_at_win(~mem: G.Board -> Bool, +cert: W.Cert, +left: Nat, bits: U32, +slot: U32, +board: G.Board, +mask: U32,
  found: {W.lands_at(bits, cert, slot, board, mask) == True{} : Bool},
  checked: {W.check(~mem, cert) == True{} : Bool},
  owes: {W.count(mask) == left : Nat}, hyp: Hyp(~mem, cert, left)) ->
  {F.wins(~F.every_move, ~mem, left, G.State{board, mask}) == True{} : Bool}:
  match bits:
    case U32{w}: lands_win(~mem, cert, left, cert, 32n, w, slot, board, mask, found, checked, owes, hyp)

def has_at_win(~mem: G.Board -> Bool, +cert: W.Cert, +left: Nat, bits: U32, +board: G.Board, +mask: U32,
  found: {W.has_at(bits, cert, board, mask) == True{} : Bool},
  checked: {W.check(~mem, cert) == True{} : Bool},
  owes: {W.count(mask) == left : Nat}, hyp: Hyp(~mem, cert, left)) ->
  {F.wins(~F.every_move, ~mem, left, G.State{board, mask}) == True{} : Bool}:
  match bits:
    case U32{w}: has_win(~mem, cert, left, cert, 32n, w, board, mask, found, checked, owes, hyp)

# An accepted successor wins the placements it owes.
def follow_win(~mem: G.Board -> Bool, +cert: W.Cert, +left: Nat, +slot: U32, next: G.State,
  +ok: {W.follow(cert, left, slot, next) == True{} : Bool},
  checked: {W.check(~mem, cert) == True{} : Bool}, hyp: Hyp(~mem, cert, left)) ->
  {F.wins(~F.every_move, ~mem, left, next) == True{} : Bool}:
  match next:
    case G.State{+board, +mask}:
      lands_at_win(~mem, cert, left, mask, slot, board, mask,
        Equality.and_right(W.same(W.count(mask), left), W.lands(cert, slot, G.State{board, mask}), ok), checked,
        same_sound(W.count(mask), left, Equality.and_left(W.same(W.count(mask), left), W.lands(cert, slot, G.State{board, mask}), ok)),
        hyp)

# One draw is won by the listed move
#
# The listed move is a member of C.candidates() (`played_is_candidate`), so
# the Any chain of `F.every_move` holds at it (`any_member`).

def played_win(~mem: G.Board -> Bool, +cert: W.Cert, +left: Nat, +turn: G.Turn, +move: P.AtlasMove, +slot: U32,
  outcome: G.Outcome, +same: {P.play_move(turn, move) == outcome : G.Outcome},
  ok: {W.outcome_ok(cert, left, slot, outcome) == True{} : Bool},
  checked: {W.check(~mem, cert) == True{} : Bool}, hyp: Hyp(~mem, cert, left)) ->
  {F.evaluate(~F.every_move, ~mem, left, F.reply_goal(F.every_move(turn), turn)) == True{} : Bool}:
  match outcome:
    case G.Invalid{}:
      Empty.absurd({F.evaluate(~F.every_move, ~mem, left, F.reply_goal(F.every_move(turn), turn)) == True{} : Bool}, A.false_true(ok))
    case G.TopOut{}:
      Empty.absurd({F.evaluate(~F.every_move, ~mem, left, F.reply_goal(F.every_move(turn), turn)) == True{} : Bool}, A.false_true(ok))
    case G.Played{+next, +lines}:
      Every.any_member(~F.every_move, ~mem, left, turn, F.every_move(turn), move,
        Every.played_is_candidate(turn, move, next, lines, same),
        Every.branch_won(~F.every_move, ~mem, left, turn, move, next, lines, same,
          follow_win(~mem, cert, left, slot, next, ok, checked, hyp)))

def play_fast_same(turn: G.Turn, move: P.AtlasMove) -> {W.play_fast(turn, move) == P.play_move(turn, move) : G.Outcome}:
  match move:
    case P.AtlasMove{rotation, column}: FastPlay.fast_play_same(turn, rotation, column)

def played_ok(+cert: W.Cert, +left: Nat, +slot: U32, +turn: G.Turn, +move: P.AtlasMove,
  ok: {W.outcome_ok(cert, left, slot, W.play_fast(turn, move)) == True{} : Bool}) ->
  {W.outcome_ok(cert, left, slot, P.play_move(turn, move)) == True{} : Bool}:
  %play_fast_same(turn, move) : {W.outcome_ok(cert, left, slot, _) == True{} : Bool}
  ok

# The check plays with `Fast.play`; its verdict carries over to `G.play`.
def arm_win(~mem: G.Board -> Bool, +cert: W.Cert, +left: Nat, +arm: W.Arm, +turn: G.Turn,
  ok: {W.arm_ok(cert, left, arm, turn) == True{} : Bool},
  checked: {W.check(~mem, cert) == True{} : Bool}, hyp: Hyp(~mem, cert, left)) ->
  {F.evaluate(~F.every_move, ~mem, left, F.reply_goal(F.every_move(turn), turn)) == True{} : Bool}:
  +move = W.arm_move(arm)
  +slot = W.arm_slot(arm)
  played_win(~mem, cert, left, turn, move, slot, P.play_move(turn, move), {==},
    played_ok(cert, left, slot, turn, move, ok), checked, hyp)

def drawn_win(~mem: G.Board -> Bool, +cert: W.Cert, +left: Nat, +node: W.Node, drawn: Maybe<&2, G.Turn>,
  ok: {W.draw_ok(cert, left, node, drawn) == True{} : Bool},
  checked: {W.check(~mem, cert) == True{} : Bool}, hyp: Hyp(~mem, cert, left)) ->
  {F.evaluate(~F.every_move, ~mem, left, F.draw_goal(~F.every_move, drawn)) == True{} : Bool}:
  match drawn:
    case None{}: Every.known_true(~F.every_move, ~mem, left)
    case Some{+turn}: arm_win(~mem, cert, left, W.arm(W.turn_piece(turn), node), turn, ok, checked, hyp)

def took(+cert: W.Cert, +left: Nat, +node: W.Node, +board: G.Board, +mask: U32, +piece: G.Piece,
  ok: {W.draw_ok(cert, left, node, Fast.draw(board, G.refill(mask, U32.is_zero(mask)), piece)) == True{} : Bool}) ->
  {W.draw_ok(cert, left, node, G.draw(G.State{board, mask}, piece)) == True{} : Bool}:
  %FastPlay.draw_same(board, mask, piece) : {W.draw_ok(cert, left, node, _) == True{} : Bool}
  ok

# The check draws by bits (`Fast.draw`); `draw_same` carries its verdict to `G.draw`.
def draw_win(~mem: G.Board -> Bool, +cert: W.Cert, +left: Nat, +node: W.Node, +board: G.Board, +mask: U32,
  +piece: G.Piece,
  ok: {W.draw_ok(cert, left, node, Fast.draw(board, G.refill(mask, U32.is_zero(mask)), piece)) == True{} : Bool},
  checked: {W.check(~mem, cert) == True{} : Bool}, hyp: Hyp(~mem, cert, left)) ->
  {F.evaluate(~F.every_move, ~mem, left, F.draw_goal(~F.every_move, G.draw(G.State{board, mask}, piece))) == True{} : Bool}:
  drawn_win(~mem, cert, left, node, G.draw(G.State{board, mask}, piece), took(cert, left, node, board, mask, piece, ok), checked, hyp)


# One checked node wins the placements it owes

# The check tests validity by bits (`Fast.valid`); `valid_same` carries it to `P.node_valid`.
def valid_win(+state: G.State, ok: {Fast.valid(state) == True{} : Bool}) -> {P.node_valid(state) == True{} : Bool}:
  %FastPlay.valid_same(state) : {_ == True{} : Bool}
  ok

# A node owing nothing is a landing, which is a win of no placements.
def landed_win(~mem: G.Board -> Bool, +state: G.State, ok: {W.landed(~mem, state) == True{} : Bool}) ->
  {F.wins(~F.every_move, ~mem, 0n, state) == True{} : Bool}:
  %FastPlay.valid_same(state) : {Bool.and(_, F.settled(~mem, state)) == True{} : Bool}
  ok

def retag(~mem: G.Board -> Bool, +cert: W.Cert, +mask: U32, +node: W.Node, +depth: Nat,
  eq: {W.count(mask) == depth : Nat},
  holds: {W.check_node(~mem, cert, mask, node) == True{} : Bool}) ->
  {W.owed_ok(~mem, cert, depth, mask, node) == True{} : Bool}:
  %eq : {W.owed_ok(~mem, cert, _, mask, node) == True{} : Bool}
  holds

def step_at(~mem: G.Board -> Bool, +cert: W.Cert, +left: Nat, +node: W.Node, +board: G.Board, +mask: U32,
  +ok: {Bool.and(Fast.valid(G.State{board, mask}), W.answers(cert, left, node, board, G.refill(mask, U32.is_zero(mask)))) == True{} : Bool},
  +checked: {W.check(~mem, cert) == True{} : Bool},
  ho: Hyp(~mem, cert, left), hi: Hyp(~mem, cert, left), hs: Hyp(~mem, cert, left), hz: Hyp(~mem, cert, left),
  ht: Hyp(~mem, cert, left), hl: Hyp(~mem, cert, left), hj: Hyp(~mem, cert, left)) ->
  {F.wins(~F.every_move, ~mem, 1n+left, G.State{board, mask}) == True{} : Bool}:
  +full = G.refill(mask, U32.is_zero(mask))
  +co = W.draw_ok(cert, left, node, Fast.draw(board, full, G.O{}))
  +ci = W.draw_ok(cert, left, node, Fast.draw(board, full, G.I{}))
  +cs = W.draw_ok(cert, left, node, Fast.draw(board, full, G.S{}))
  +cz = W.draw_ok(cert, left, node, Fast.draw(board, full, G.Z{}))
  +ct = W.draw_ok(cert, left, node, Fast.draw(board, full, G.T{}))
  +cl = W.draw_ok(cert, left, node, Fast.draw(board, full, G.L{}))
  +cj = W.draw_ok(cert, left, node, Fast.draw(board, full, G.J{}))
  +go = F.draw_goal(~F.every_move, G.draw(G.State{board, mask}, G.O{}))
  +gi = F.draw_goal(~F.every_move, G.draw(G.State{board, mask}, G.I{}))
  +gs = F.draw_goal(~F.every_move, G.draw(G.State{board, mask}, G.S{}))
  +gz = F.draw_goal(~F.every_move, G.draw(G.State{board, mask}, G.Z{}))
  +gt = F.draw_goal(~F.every_move, G.draw(G.State{board, mask}, G.T{}))
  +gl = F.draw_goal(~F.every_move, G.draw(G.State{board, mask}, G.L{}))
  +gj = F.draw_goal(~F.every_move, G.draw(G.State{board, mask}, G.J{}))
  +all = Equality.and_right(Fast.valid(G.State{board, mask}), W.answers(cert, left, node, board, full), ok)
  +d1 = Equality.and_right(co, Bool.and(ci, Bool.and(cs, Bool.and(cz, Bool.and(ct, Bool.and(cl, cj))))), all)
  +d2 = Equality.and_right(ci, Bool.and(cs, Bool.and(cz, Bool.and(ct, Bool.and(cl, cj)))), d1)
  +d3 = Equality.and_right(cs, Bool.and(cz, Bool.and(ct, Bool.and(cl, cj))), d2)
  +d4 = Equality.and_right(cz, Bool.and(ct, Bool.and(cl, cj)), d3)
  +d5 = Equality.and_right(ct, Bool.and(cl, cj), d4)
  +d6 = Equality.and_right(cl, cj, d5)
  +wo = draw_win(~mem, cert, left, node, board, mask, G.O{},
    Equality.and_left(co, Bool.and(ci, Bool.and(cs, Bool.and(cz, Bool.and(ct, Bool.and(cl, cj))))), all), checked, ho)
  +wi = draw_win(~mem, cert, left, node, board, mask, G.I{},
    Equality.and_left(ci, Bool.and(cs, Bool.and(cz, Bool.and(ct, Bool.and(cl, cj)))), d1), checked, hi)
  +ws = draw_win(~mem, cert, left, node, board, mask, G.S{},
    Equality.and_left(cs, Bool.and(cz, Bool.and(ct, Bool.and(cl, cj))), d2), checked, hs)
  +wz = draw_win(~mem, cert, left, node, board, mask, G.Z{},
    Equality.and_left(cz, Bool.and(ct, Bool.and(cl, cj)), d3), checked, hz)
  +wt = draw_win(~mem, cert, left, node, board, mask, G.T{},
    Equality.and_left(ct, Bool.and(cl, cj), d4), checked, ht)
  +wl = draw_win(~mem, cert, left, node, board, mask, G.L{},
    Equality.and_left(cl, cj, d5), checked, hl)
  +wj = draw_win(~mem, cert, left, node, board, mask, G.J{}, d6, checked, hj)
  Layered.both_intro(P.node_valid(G.State{board, mask}),
    unit => F.evaluate(~F.every_move, ~mem, left, F.expand(~F.every_move, G.State{board, mask})),
    valid_win(G.State{board, mask}, Equality.and_left(Fast.valid(G.State{board, mask}), W.answers(cert, left, node, board, full), ok)),
    Layered.all_intro(~F.every_move, ~mem, left, go, F.All{gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}}, wo,
      Layered.all_intro(~F.every_move, ~mem, left, gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}, wi,
        Layered.all_intro(~F.every_move, ~mem, left, gs, F.All{gz, F.All{gt, F.All{gl, gj}}}, ws,
          Layered.all_intro(~F.every_move, ~mem, left, gz, F.All{gt, F.All{gl, gj}}, wz,
            Layered.all_intro(~F.every_move, ~mem, left, gt, F.All{gl, gj}, wt,
              Layered.all_intro(~F.every_move, ~mem, left, gl, gj, wl, wj)))))))

# Induction on the placements owed: every checked node owing `depth` wins `depth`.
def core(~mem: G.Board -> Bool, +cert: W.Cert, depth: Nat, +checked: {W.check(~mem, cert) == True{} : Bool}) ->
  Hyp(~mem, cert, depth):
  match depth:
    case 0n:
      +mask => +node => ok => owes =>
        landed_win(~mem, G.State{W.node_board(node), mask}, retag(~mem, cert, mask, node, 0n, owes, ok))
    case 1n+ +left:
      +mask => +node => ok => owes =>
        step_at(~mem, cert, left, node, W.node_board(node), mask, retag(~mem, cert, mask, node, 1n+left, owes, ok), checked,
          core(~mem, cert, left, checked), core(~mem, cert, left, checked), core(~mem, cert, left, checked),
          core(~mem, cert, left, checked), core(~mem, cert, left, checked), core(~mem, cert, left, checked),
          core(~mem, cert, left, checked))

# A full bag ahead is the same decision as an exhausted one: the draw refills.
def refill_zero(~mem: G.Board -> Bool, depth: Nat, +board: G.Board) ->
  {F.wins(~F.every_move, ~mem, depth, G.State{board, 127}) == True{} : Bool} ->
  {F.wins(~F.every_move, ~mem, depth, G.State{board, 0}) == True{} : Bool}:
  match depth:
    case 0n:
      won => Empty.absurd({F.wins(~F.every_move, ~mem, 0n, G.State{board, 0}) == True{} : Bool},
        A.false_true(Equality.and_right(P.node_valid(G.State{board, 127}), F.settled(~mem, G.State{board, 127}), won)))
    case 1n+n: won => won

# Public laws

# Guarantees: if a width certificate passes its check, every state that is a node of the leaf of its own bag mask, and owes `depth` placements by that mask, wins `depth` levels under every rotation at every column.
# Why it matters: one play and one board comparison per stored move, with no hash and no trie, certify a whole bag tree under the frontier's candidates.
law width_wins:
  for ~mem: G.Board -> Bool
  for +cert: W.Cert
  for +checked: {W.check(~mem, cert) == True{} : Bool}
  for +depth: Nat
  for +board: G.Board
  for +mask: U32
  for found: {W.has(cert, G.State{board, mask}) == True{} : Bool}
  for owes: {W.count(mask) == depth : Nat}
  {F.wins(~F.every_move, ~mem, depth, G.State{board, mask}) == True{} : Bool}

def width_wins(mem, cert, checked, depth, board, mask, found, owes):
  has_at_win(~mem, cert, depth, mask, board, mask, found, checked, owes, core(~mem, cert, depth, checked))

def closed_from(~mem: G.Board -> Bool, +cert: W.Cert, boards: +List<G.Board>,
  +checked: {W.check(~mem, cert) == True{} : Bool},
  +rooted: {W.roots(cert, boards) == True{} : Bool}) ->
  {F.closed(~F.every_move, ~mem, boards) == True{} : Bool}:
  match boards:
    case Nil{}: {==}
    case Con{+board, +rest}:
      Logic.and_intro(F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}), F.closed(~F.every_move, ~mem, rest),
        refill_zero(~mem, 7n, board,
          width_wins(~mem, cert, checked, 7n, board, 127,
            Equality.and_left(W.has(cert, G.State{board, 127}), W.roots(cert, rest), rooted), {==})),
        closed_from(~mem, cert, rest, checked,
          Equality.and_right(W.has(cert, G.State{board, 127}), W.roots(cert, rest), rooted)))

# Guarantees: if a width certificate passes its check and holds every listed board in its full-bag leaf, every listed board, with an exhausted bag, wins one whole bag against every order under every rotation at every column, landing in the family `mem`.
# Why it matters: this is the `closed` premise of a family or a layer handoff from one flat check whose cost is one play per stored move; certificates for different boards combine with `closed_append` since they share the candidates.
law width_closed:
  for ~mem: G.Board -> Bool
  for +cert: W.Cert
  for +boards: +List<G.Board>
  for +checked: {W.check(~mem, cert) == True{} : Bool}
  for rooted: {W.roots(cert, boards) == True{} : Bool}
  {F.closed(~F.every_move, ~mem, boards) == True{} : Bool}

def width_closed(mem, cert, boards, checked, rooted):
  closed_from(~mem, cert, boards, checked, rooted)

# Guarantees: if a width certificate passes its check into `into` and holds every board of a layer in its full-bag leaf, that layer hands off into `into` under every rotation at every column.
# Why it matters: a chain link is proven by one width certificate in the form the layered chain consumes (`L.handoff`).
law width_handoff:
  for ~into: G.Board -> Bool
  for from: Boards.BoardSet
  for +cert: W.Cert
  for +checked: {W.check(~into, cert) == True{} : Bool}
  for rooted: {W.roots(cert, Boards.boards(from)) == True{} : Bool}
  {L.handoff(~F.every_move, ~into, from) == True{} : Bool}

def width_handoff(into, from, cert, checked, rooted):
  closed_from(~into, cert, Boards.boards(from), checked, rooted)

# A closed instance of the width reduction, at the empty certificate and
# family. It changes no law: `--verdict` reads each `~` hypothesis of a law
# as a constant of its type and needs one closed argument tuple that
# inhabits it, which a bend2 instance in the book supplies. It instantiates
# `width_closed`.
def empty_width_instance(+checked: {W.check(~(board => False{}), W.Vacant{}) == True{} : Bool},
  rooted: {W.roots(W.Vacant{}, []) == True{} : Bool}) ->
  {F.closed(~F.every_move, ~(board => False{}), []) == True{} : Bool}:
  width_closed(~(board => False{}), W.Vacant{}, [], checked, rooted)
