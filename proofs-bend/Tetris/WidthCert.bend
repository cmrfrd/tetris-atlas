import Base
import ./Game.bend as G
import ./Equality.bend as E
import ./Policy.bend as P
import ./BoundaryFamily.bend as F
import ./FastPlay.bend as Fast

# A width certificate: a within-bag strategy stored by bag mask, with each
# move naming the node its successor must equal. No hash and no trie of
# states: a successor is found by walking seven mask bits, then the slot
# word's bits through the leaf's balanced tree of nodes, and is compared
# once with `E.board_same`.
#
#   Cert ── mask bits 0..6 ──> Leaf{mask, Pair{Pair{Tip, Tip}, Tip}}
#                                                    │
#   Node{board, one Arm per piece}                   │ slot bits, lowest first
#   Arm{move, slot} ── Fast.play ──> next ───────────┴─> the tip there, in the
#                                                        leaf of next's mask:
#                                                        same mask, same board
#
# A leaf holds the boards reachable once the pieces missing from its mask
# have been played: mask 127 holds the roots, mask 0 the end boards. A node
# owing count(mask) = 1 + n placements must be valid and answer every piece
# still in its mask with a move that plays onto the named node of a leaf
# owing n. A node owing nothing must be a landing: exhausted bag, valid,
# and in the family `mem`. End boards are tested once each, however many
# orders reach them. The shape of the trees, the masks stored in leaves and
# the slots are untrusted: every successor is compared with the leaf's
# stored mask and the board at its slot. No height or hole cap appears.
#
# Measured cost: about 3.5 to 4 ms of checker CPU per
# stored move, against 8 to 11 ms for Tetris/StrategyTable.bend; the
# remaining cost is mostly `Fast.play` itself.

# The reply to one piece: the move, and the path of the successor's node in
# the leaf of the bag left, as a word read from its lowest bit (1 = the high
# side of a pair). Absent pieces carry any arm; the check never plays it.
type Arm is Data:
  Arm{move: P.AtlasMove, slot: U32}

type Node is Data:
  Node{board: G.Board, o: Arm, i: Arm, s: Arm, z: Arm, t: Arm, l: Arm, j: Arm}

type Nodes is Data:
  Bare{}
  Tip{node: Node}
  Pair{low: Nodes, high: Nodes}

type Cert is Data:
  Vacant{}
  Leaf{mask: U32, nodes: Nodes}
  Split{off: Cert, on: Cert}

def node_board(node: Node) -> G.Board:
  Node{board, o, i, s, z, t, l, j} = node
  board

def arm_move(arm: Arm) -> P.AtlasMove:
  Arm{move, slot} = arm
  move

def arm_slot(arm: Arm) -> U32:
  Arm{move, slot} = arm
  slot

def turn_piece(turn: G.Turn) -> G.Piece:
  G.Turn{board, remaining, current} = turn
  current

def state_mask(state: G.State) -> U32:
  G.State{board, remaining} = state
  remaining

def arm(piece: G.Piece, node: Node) -> Arm:
  match piece node:
    case G.O{} Node{board, o, i, s, z, t, l, j}: o
    case G.I{} Node{board, o, i, s, z, t, l, j}: i
    case G.S{} Node{board, o, i, s, z, t, l, j}: s
    case G.Z{} Node{board, o, i, s, z, t, l, j}: z
    case G.T{} Node{board, o, i, s, z, t, l, j}: t
    case G.L{} Node{board, o, i, s, z, t, l, j}: l
    case G.J{} Node{board, o, i, s, z, t, l, j}: j

# Placements owed: the number of set bits among the seven piece bits.
def count_bit(b: Bool, n: Nat) -> Nat:
  match b:
    case True{}: 1n+n
    case False{}: n

def count_w(k: Nat, n: Nat, w: Word(n)) -> Nat:
  match k:
    case 0n: 0n
    case 1n+kp:
      match n:
        case 0n: 0n
        case 1n+p:
          match w:
            case WCon{b, t}: count_bit(b, count_w(kp, p, t))

def count(mask: U32) -> Nat:
  match mask:
    case U32{w}: count_w(7n, 32n, w)

def same(a: Nat, b: Nat) -> Bool:
  match a b:
    case 0n 0n: True{}
    case 1n+p 1n+q: same(p, q)
    case _ _: False{}

# Lookups
#
# A walk reads the mask word's bits, lowest first: bit k picks the side of a
# split at depth k. A leaf ends the walk wherever it stands.

# The node at the path read from the slot word has this board: bit k picks
# the side of a pair at depth k, and a tip ends the path wherever it stands.
def at_slot_w(nodes: Nodes, n: Nat, w: Word(n), +board: G.Board) -> Bool:
  match nodes:
    case Bare{}: False{}
    case Tip{node}: E.board_same(board, node_board(node))
    case Pair{low, high}:
      match n:
        case 0n: False{}
        case 1n+p:
          match w:
            case WCon{True{}, t}: at_slot_w(high, p, t, board)
            case WCon{False{}, t}: at_slot_w(low, p, t, board)

def at_slot(nodes: Nodes, slot: U32, +board: G.Board) -> Bool:
  match slot:
    case U32{w}: at_slot_w(nodes, 32n, w, board)

# Some node of the tree has this board.
def seek(nodes: Nodes, +board: G.Board) -> Bool:
  match nodes:
    case Bare{}: False{}
    case Tip{node}: E.board_same(board, node_board(node))
    case Pair{low, high}: P.member_next(seek(low, board), unit => seek(high, board))

def lands_w(cert: Cert, n: Nat, w: Word(n), +slot: U32, +board: G.Board, +mask: U32) -> Bool:
  match cert:
    case Vacant{}: False{}
    case Leaf{leaf, nodes}: Bool.and(E.column_same(mask, leaf), at_slot(nodes, slot, board))
    case Split{off, on}:
      match n:
        case 0n: False{}
        case 1n+p:
          match w:
            case WCon{True{}, t}: lands_w(on, p, t, slot, board, mask)
            case WCon{False{}, t}: lands_w(off, p, t, slot, board, mask)

def lands_at(bits: U32, cert: Cert, +slot: U32, +board: G.Board, +mask: U32) -> Bool:
  match bits:
    case U32{w}: lands_w(cert, 32n, w, slot, board, mask)

# The state is node `slot` of the leaf of its mask.
def lands(cert: Cert, +slot: U32, state: G.State) -> Bool:
  G.State{+board, +mask} = state
  lands_at(mask, cert, slot, board, mask)

def has_w(cert: Cert, n: Nat, w: Word(n), +board: G.Board, +mask: U32) -> Bool:
  match cert:
    case Vacant{}: False{}
    case Leaf{leaf, nodes}: Bool.and(E.column_same(mask, leaf), seek(nodes, board))
    case Split{off, on}:
      match n:
        case 0n: False{}
        case 1n+p:
          match w:
            case WCon{True{}, t}: has_w(on, p, t, board, mask)
            case WCon{False{}, t}: has_w(off, p, t, board, mask)

def has_at(bits: U32, cert: Cert, +board: G.Board, +mask: U32) -> Bool:
  match bits:
    case U32{w}: has_w(cert, 32n, w, board, mask)

# The state is some node of the leaf of its mask.
def has(cert: Cert, state: G.State) -> Bool:
  G.State{+board, +mask} = state
  has_at(mask, cert, board, mask)

# Every listed board is a node of the full-bag leaf (mask 127).
def roots(+cert: Cert, boards: +List<G.Board>) -> Bool:
  match boards:
    case Nil{}: True{}
    case Con{board, rest}: Bool.and(has(cert, G.State{board, 127}), roots(cert, rest))

# The check

# A successor owes `left` placements and is node `slot` of its leaf.
def follow(+cert: Cert, +left: Nat, +slot: U32, +next: G.State) -> Bool:
  Bool.and(same(count(state_mask(next)), left), lands(cert, slot, next))

def outcome_ok(+cert: Cert, +left: Nat, +slot: U32, outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Played{+next, lines}: follow(cert, left, slot, next)
    case _: False{}

def play_fast(turn: G.Turn, move: P.AtlasMove) -> G.Outcome:
  match move:
    case P.AtlasMove{rotation, column}: Fast.play(turn, rotation, column)

def arm_ok(+cert: Cert, +left: Nat, +arm: Arm, +turn: G.Turn) -> Bool:
  outcome_ok(cert, left, arm_slot(arm), play_fast(turn, arm_move(arm)))

def draw_ok(+cert: Cert, +left: Nat, +node: Node, drawn: Maybe<&2, G.Turn>) -> Bool:
  match drawn:
    case None{}: True{}
    case Some{+turn}: arm_ok(cert, left, arm(turn_piece(turn), node), turn)

# The seven draws read the node's refilled mask bit by bit (`Fast.draw`).
def answers(+cert: Cert, +left: Nat, +node: Node, +board: G.Board, +full: U32) -> Bool:
  Bool.and(draw_ok(cert, left, node, Fast.draw(board, full, G.O{})),
    Bool.and(draw_ok(cert, left, node, Fast.draw(board, full, G.I{})),
      Bool.and(draw_ok(cert, left, node, Fast.draw(board, full, G.S{})),
        Bool.and(draw_ok(cert, left, node, Fast.draw(board, full, G.Z{})),
          Bool.and(draw_ok(cert, left, node, Fast.draw(board, full, G.T{})),
            Bool.and(draw_ok(cert, left, node, Fast.draw(board, full, G.L{})),
              draw_ok(cert, left, node, Fast.draw(board, full, G.J{}))))))))

# `F.landing` with the bit-level validity test.
def landed(~mem: G.Board -> Bool, +state: G.State) -> Bool:
  Bool.and(Fast.valid(state), F.settled(~mem, state))

# A node owing nothing is a landing (`F.landing` with `Fast.valid`); a node
# owing 1 + left is valid and answers every piece of its bag.
def owed_ok(~mem: G.Board -> Bool, +cert: Cert, debt: Nat, +mask: U32, +node: Node) -> Bool:
  match debt:
    case 0n: landed(~mem, G.State{node_board(node), mask})
    case 1n+ +left:
      Bool.and(Fast.valid(G.State{node_board(node), mask}),
        answers(cert, left, node, node_board(node), G.refill(mask, U32.is_zero(mask))))

def check_node(~mem: G.Board -> Bool, +cert: Cert, +mask: U32, +node: Node) -> Bool:
  owed_ok(~mem, cert, count(mask), mask, node)

def check_nodes(~mem: G.Board -> Bool, +cert: Cert, +mask: U32, nodes: Nodes) -> Bool:
  match nodes:
    case Bare{}: True{}
    case Tip{+node}: check_node(~mem, cert, mask, node)
    case Pair{low, high}: Bool.and(check_nodes(~mem, cert, mask, low), check_nodes(~mem, cert, mask, high))

def check_in(~mem: G.Board -> Bool, +cert: Cert, part: Cert) -> Bool:
  match part:
    case Vacant{}: True{}
    case Leaf{+mask, nodes}: check_nodes(~mem, cert, mask, nodes)
    case Split{off, on}: Bool.and(check_in(~mem, cert, off), check_in(~mem, cert, on))

# Every node of every leaf, checked against the whole certificate.
def check(~mem: G.Board -> Bool, +cert: Cert) -> Bool:
  check_in(~mem, cert, cert)
