import Base
import ./Game.bend as G
import ./Equality.bend as E
import ./Policy.bend as P
import ./BoardSet.bend as S
import ./BoundaryFamily.bend as F
import ./FastPlay.bend as Fast

# A stored within-bag strategy: one chosen move per decision state and piece.
#
# A key is a decision state, a board and the bag mask before the draw. An
# exhausted mask 0 and the refilled mask 127 are the same decision, so keys
# are normalized by `key` (0 becomes 127). The table is a binary trie over a
# 32-bit hash of the key, as in BoardSet; every lookup ends in an exact state
# comparison, so the hash affects speed only.
#
#   turn ── turn_key ──> State{board, remaining | piece} ── hash ──> trie path
#                                                                 └─ Entry{key, Reply}
#
# `check` visits every stored key once, finds its stored reply once, and,
# for each piece still in its bag, plays the selected move with one
# `Fast.play`, which equals `G.play` on every input (Proofs/FastPlay.bend). The successor must be a stored key owing one piece fewer,
# or, when the bag is exhausted, a valid family board. No height or hole
# cap appears.

type Reply is Data:
  Reply{o: P.AtlasMove, i: P.AtlasMove, s: P.AtlasMove, z: P.AtlasMove,
        t: P.AtlasMove, l: P.AtlasMove, j: P.AtlasMove}

type Entry is Data:
  Entry{state: G.State, reply: Reply}

type Table is Data:
  Vacant{}
  Bucket{entries: +List<Entry>}
  Fork{zero: Table, one: Table}

# Keys and hashing

def key(state: G.State) -> G.State:
  G.State{board, +remaining} = state
  G.State{board, G.refill(remaining, U32.is_zero(remaining))}

# The decision state a drawn turn came from (the mask before the draw).
def turn_key(turn: G.Turn) -> G.State:
  G.Turn{board, remaining, current} = turn
  G.State{board, U32.or(remaining, G.piece_mask(current))}

def turn_piece(turn: G.Turn) -> G.Piece:
  G.Turn{board, remaining, current} = turn
  current

# A cheap hash: no multiplication, since the checker evaluates U32 words bit
# by bit. Each step is h * 8 + (h xor column), computed in one pass over the
# bits with a ripple carry; the odd factor keeps every column in the low bits
# the trie reads first, and the final fold brings the high bits down.
#
#   bit i of the step = h[i-3] + (h[i] xor column[i]) + carry
#                       └ d3 ┘   └──── hb xor cb ───┘

def fold_con(-p: Nat, s: Bool & Bool, rest: Bool -> Word(p)) -> Word(1n+p):
  (sum, carry) = s
  WCon{sum, rest(carry)}

# d1, d2, d3 hold the previous three bits of h.
def fold_go(n: Nat, hw: Word(n), cw: Word(n), d1: Bool, d2: Bool, d3: Bool, carry: Bool) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match hw cw:
        case WCon{+hb, ht} WCon{cb, ct}:
          fold_con(p, Bool.full_add(d3, Bool.xor(hb, cb), carry), k => fold_go(p, ht, ct, hb, d1, d2, k))

def fold(h: U32, column: U32) -> U32:
  match h column:
    case U32{hw} U32{cw}: U32{fold_go(32n, hw, cw, False{}, False{}, False{}, False{})}

def high_half(w: Word(32n)) -> U32:
  match w:
    case WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WCon{b6, WCon{b7, WCon{b8, WCon{b9, WCon{b10, WCon{b11, WCon{b12, WCon{b13, WCon{b14, WCon{b15, WCon{b16, WCon{b17, WCon{b18, WCon{b19, WCon{b20, WCon{b21, WCon{b22, WCon{b23, WCon{b24, WCon{b25, WCon{b26, WCon{b27, WCon{b28, WCon{b29, WCon{b30, WCon{b31, WNil{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}:
      U32{WCon{b16, WCon{b17, WCon{b18, WCon{b19, WCon{b20, WCon{b21, WCon{b22, WCon{b23, WCon{b24, WCon{b25, WCon{b26, WCon{b27, WCon{b28, WCon{b29, WCon{b30, WCon{b31, Word.zero(16n)}}}}}}}}}}}}}}}}}

# U32.shrn(x, 16n) in one step.
def shr16(x: U32) -> U32:
  match x:
    case U32{w}: high_half(w)

def hash(state: G.State) -> U32:
  G.State{board, remaining} = state
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  +x = fold(fold(fold(fold(fold(fold(fold(fold(fold(fold(fold(0, a), b), c), d), e), f), g), h), i), j), remaining)
  U32.xor(x, shr16(x))

def entry_key(entry: Entry) -> G.State:
  Entry{state, reply} = entry
  state

def select(piece: G.Piece, reply: Reply) -> P.AtlasMove:
  match piece reply:
    case G.O{} Reply{o, i, s, z, t, l, j}: o
    case G.I{} Reply{o, i, s, z, t, l, j}: i
    case G.S{} Reply{o, i, s, z, t, l, j}: s
    case G.Z{} Reply{o, i, s, z, t, l, j}: z
    case G.T{} Reply{o, i, s, z, t, l, j}: t
    case G.L{} Reply{o, i, s, z, t, l, j}: l
    case G.J{} Reply{o, i, s, z, t, l, j}: j

# Membership
#
# A lookup walks the trie on the hash word's bits, lowest first: bit k picks
# the side of a fork at depth k. Past the 32 bits a fork is followed on its
# zero side, as insertion stores it.

def entry_is(+state: G.State, entry: Entry) -> Bool:
  Entry{key, reply} = entry
  E.state_same(state, key)

def bucket_has(+state: G.State, bucket: +List<Entry>) -> Bool:
  match bucket:
    case Nil{}: False{}
    case Con{head, tail}: P.member_next(entry_is(state, head), unit => bucket_has(state, tail))

def has_zero(set: Table, +state: G.State) -> Bool:
  match set:
    case Vacant{}: False{}
    case Bucket{bucket}: bucket_has(state, bucket)
    case Fork{zero, one}: has_zero(zero, state)

def has_w(set: Table, n: Nat, w: Word(n), +state: G.State) -> Bool:
  match set:
    case Vacant{}: False{}
    case Bucket{bucket}: bucket_has(state, bucket)
    case Fork{zero, one}:
      match n:
        case 0n: has_zero(zero, state)
        case 1n+p:
          match w:
            case WCon{True{}, t}: has_w(one, p, t, state)
            case WCon{False{}, t}: has_w(zero, p, t, state)

def has_hash(h: U32, set: Table, +state: G.State) -> Bool:
  match h:
    case U32{w}: has_w(set, 32n, w, state)

def has_key(set: Table, +state: G.State) -> Bool:
  has_hash(hash(state), set, state)

# Is the decision state (after normalization) stored?
def has(set: Table, state: G.State) -> Bool:
  has_key(set, key(state))

# Move lookup: the reply of the first entry stored under a key, found once
# per decision state and shared by all seven pieces.

def hit_find(same: Bool, reply: Reply, rest: Unit -> Maybe<&2, Reply>) -> Maybe<&2, Reply>:
  match same:
    case True{}: Some{reply}
    case False{}: rest(Unit{})

def entry_find(+state: G.State, entry: Entry, rest: Unit -> Maybe<&2, Reply>) -> Maybe<&2, Reply>:
  Entry{key, reply} = entry
  hit_find(E.state_same(state, key), reply, rest)

def bucket_find(+state: G.State, bucket: +List<Entry>) -> Maybe<&2, Reply>:
  match bucket:
    case Nil{}: None{}
    case Con{head, tail}: entry_find(state, head, unit => bucket_find(state, tail))

def find_zero(set: Table, +state: G.State) -> Maybe<&2, Reply>:
  match set:
    case Vacant{}: None{}
    case Bucket{bucket}: bucket_find(state, bucket)
    case Fork{zero, one}: find_zero(zero, state)

def find_w(set: Table, n: Nat, w: Word(n), +state: G.State) -> Maybe<&2, Reply>:
  match set:
    case Vacant{}: None{}
    case Bucket{bucket}: bucket_find(state, bucket)
    case Fork{zero, one}:
      match n:
        case 0n: find_zero(zero, state)
        case 1n+p:
          match w:
            case WCon{True{}, t}: find_w(one, p, t, state)
            case WCon{False{}, t}: find_w(zero, p, t, state)

def find_hash(h: U32, set: Table, +state: G.State) -> Maybe<&2, Reply>:
  match h:
    case U32{w}: find_w(set, 32n, w, state)

# The reply stored for an exact key, if any.
def find(set: Table, +state: G.State) -> Maybe<&2, Reply>:
  find_hash(hash(state), set, state)

def pick(found: Maybe<&2, Reply>, piece: G.Piece) -> +List<P.AtlasMove>:
  match found:
    case None{}: []
    case Some{reply}: [select(piece, reply)]

# The singleton list of the stored move for this turn, or [] when absent.
def lookup(set: Table, +turn: G.Turn) -> +List<P.AtlasMove>:
  pick(find(set, turn_key(turn)), turn_piece(turn))

def moves(+set: Table) -> G.Turn -> +List<P.AtlasMove>:
  turn => lookup(set, turn)

# Insertion (first entry for a key wins)

def split(fuel: Nat, old_bit: Bool, new_bit: Bool, +mask: U32, +old_hash: U32, +new_hash: U32,
  +old: Entry, +new: Entry) -> Table:
  match fuel old_bit new_bit:
    case 0n _ _: Bucket{[old, new]}
    case 1n+p False{} False{}:
      +next = U32.shl(mask)
      Fork{split(p, S.bit(old_hash, next), S.bit(new_hash, next), next, old_hash, new_hash, old, new), Vacant{}}
    case 1n+p True{} True{}:
      +next = U32.shl(mask)
      Fork{Vacant{}, split(p, S.bit(old_hash, next), S.bit(new_hash, next), next, old_hash, new_hash, old, new)}
    case 1n+p False{} True{}: Fork{Bucket{[old]}, Bucket{[new]}}
    case 1n+p True{} False{}: Fork{Bucket{[new]}, Bucket{[old]}}

def spill_one(rest: +List<Entry>, +old: Entry, here: Bool, +mask: U32, +h: U32, +entry: Entry) -> Table:
  match rest:
    case Nil{}:
      +old_hash = hash(entry_key(old))
      split(32n, S.bit(old_hash, mask), here, mask, old_hash, h, old, entry)
    case Con{head, tail}: Bucket{Con{old, Con{head, List.append(&2, Entry, tail, [entry])}}}

def spill(bucket: +List<Entry>, here: Bool, +mask: U32, +h: U32, +entry: Entry) -> Table:
  match bucket:
    case Nil{}: Bucket{[entry]}
    case Con{old, rest}: spill_one(rest, old, here, mask, h, entry)

def settle(present: Bool, bucket: +List<Entry>, here: Bool, +mask: U32, +h: U32, +entry: Entry) -> Table:
  match present:
    case True{}: Bucket{bucket}
    case False{}: spill(bucket, here, mask, h, entry)

def insert_at(set: Table, here: Bool, +mask: U32, +h: U32, +entry: Entry) -> Table:
  match set here:
    case Vacant{} _: Bucket{[entry]}
    case Bucket{+bucket} _: settle(bucket_has(entry_key(entry), bucket), bucket, here, mask, h, entry)
    case Fork{zero, one} False{}:
      +next = U32.shl(mask)
      Fork{insert_at(zero, S.bit(h, next), next, h, entry), one}
    case Fork{zero, one} True{}:
      +next = U32.shl(mask)
      Fork{zero, insert_at(one, S.bit(h, next), next, h, entry)}

def normalize(entry: Entry) -> Entry:
  Entry{state, reply} = entry
  Entry{key(state), reply}

def insert(set: Table, entry: Entry) -> Table:
  +stored = normalize(entry)
  +h = hash(entry_key(stored))
  insert_at(set, S.bit(h, 1), 1, h, stored)

def fill(list: +List<Entry>, set: Table) -> Table:
  match list:
    case Nil{}: set
    case Con{entry, rest}: fill(rest, insert(set, entry))

def from_list(list: +List<Entry>) -> Table:
  fill(list, Vacant{})

# Every stored entry, zero side first, in front of `rest`.
def entries_onto(set: Table, rest: +List<Entry>) -> +List<Entry>:
  match set:
    case Vacant{}: rest
    case Bucket{bucket}: List.append(&2, Entry, bucket, rest)
    case Fork{zero, one}: entries_onto(zero, entries_onto(one, rest))

def entries(set: Table) -> +List<Entry>:
  entries_onto(set, [])

def size(set: Table) -> Nat:
  List.length(&2, Entry, entries(set))

# Pieces owed

def count_bit(b: Bool, n: Nat) -> Nat:
  match b:
    case True{}: 1n+n
    case False{}: n

# The number of set bits among the low k bits of a word.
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

# Placements still owed before this decision state's bag is exhausted; 7 at a boundary.
def owed(state: G.State) -> Nat:
  G.State{board, +remaining} = state
  count(G.refill(remaining, U32.is_zero(remaining)))

def same(a: Nat, b: Nat) -> Bool:
  match a b:
    case 0n 0n: True{}
    case 1n+p 1n+q: same(p, q)
    case _ _: False{}

def none_owed(n: Nat) -> Bool:
  match n:
    case 0n: True{}
    case 1n+p: False{}

def exhausted(state: G.State) -> Bool:
  G.State{board, remaining} = state
  U32.is_zero(remaining)

# The check

# A successor with an exhausted bag must be the last placement and a family
# landing; any other successor must be a stored key owing `left` placements.
def follow(~mem: G.Board -> Bool, +table: Table, +left: Nat, ended: Bool, +next: G.State) -> Bool:
  match ended:
    case True{}: Bool.and(none_owed(left), F.landing(~mem, next))
    case False{}: Bool.and(has(table, next), same(owed(key(next)), left))

def outcome_ok(~mem: G.Board -> Bool, +table: Table, +left: Nat, outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Played{+next, lines}: follow(~mem, table, left, exhausted(next), next)
    case _: False{}

# `P.play_move` with the faster play.
def play_fast(turn: G.Turn, move: P.AtlasMove) -> G.Outcome:
  match move:
    case P.AtlasMove{rotation, column}: Fast.play(turn, rotation, column)

def reply_ok(~mem: G.Board -> Bool, +table: Table, +left: Nat, moves: +List<P.AtlasMove>, +turn: G.Turn) -> Bool:
  match moves:
    case Nil{}: False{}
    case Con{move, rest}: outcome_ok(~mem, table, left, play_fast(turn, move))

# `found` is the reply stored for the state the piece is drawn from.
def draw_ok(~mem: G.Board -> Bool, +table: Table, +left: Nat, +found: Maybe<&2, Reply>, drawn: Maybe<&2, G.Turn>) -> Bool:
  match drawn:
    case None{}: True{}
    case Some{+turn}: reply_ok(~mem, table, left, pick(found, turn_piece(turn)), turn)

# The seven draws read the state's refilled bag mask bit by bit (`Fast.draw`).
def answers(~mem: G.Board -> Bool, +table: Table, +left: Nat, +board: G.Board, +mask: U32, +found: Maybe<&2, Reply>) -> Bool:
  Bool.and(draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.O{})),
    Bool.and(draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.I{})),
      Bool.and(draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.S{})),
        Bool.and(draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.Z{})),
          Bool.and(draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.T{})),
            Bool.and(draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.L{})),
              draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.J{}))))))))

def answers_at(~mem: G.Board -> Bool, +table: Table, +left: Nat, state: G.State, +found: Maybe<&2, Reply>) -> Bool:
  G.State{board, +remaining} = state
  answers(~mem, table, left, board, G.refill(remaining, U32.is_zero(remaining)), found)

# One move lookup per state: every piece reads the same found reply.
def owed_ok(~mem: G.Board -> Bool, +table: Table, debt: Nat, +state: G.State) -> Bool:
  match debt:
    case 0n: False{}
    case 1n+ +left: answers_at(~mem, table, left, state, find(table, key(state)))

# One stored key: valid (`Fast.valid`, equal to `P.node_valid`), and every available piece is answered.
def check_state(~mem: G.Board -> Bool, +table: Table, +state: G.State) -> Bool:
  Bool.and(Fast.valid(state), owed_ok(~mem, table, owed(state), state))

def check_entries(~mem: G.Board -> Bool, +table: Table, list: +List<Entry>) -> Bool:
  match list:
    case Nil{}: True{}
    case Con{entry, rest}: Bool.and(check_state(~mem, table, entry_key(entry)), check_entries(~mem, table, rest))

def check(~mem: G.Board -> Bool, +table: Table) -> Bool:
  check_entries(~mem, table, entries(table))

# Every listed board, with an exhausted bag, is a stored decision state.
def roots(+table: Table, boards: +List<G.Board>) -> Bool:
  match boards:
    case Nil{}: True{}
    case Con{board, rest}: Bool.and(has(table, G.State{board, 0}), roots(table, rest))
