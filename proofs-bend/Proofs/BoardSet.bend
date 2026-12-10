import Base
import ../Tetris/Game.bend as G
import ../Tetris/Equality.bend as E
import ../Tetris/Policy.bend as P
import ../Tetris/BoardSet.bend as S
import ../Tetris/BoundaryStates.bend as B
import ./Equality.bend as Equality
import ./Policy.bend as Policy
import ./Arithmetic.bend as A

# 08. Online policies and entry
#
# The trie lookup `S.has` is tied to linear list membership of the stored
# boards. Soundness holds for every BoardSet value, however it was built:
# a positive lookup always ends in an exact ten-column comparison against a
# board that `S.boards` lists. Insertion laws also hold for every value.

# Bucket scans

def bucket_choose(+board: G.Board, +head: G.Board, +tail: +List<G.Board>, same: Bool,
  aligned: {E.board_same(board, head) == same : Bool},
  checked: {P.member_next(same, unit => S.bucket_has(board, tail)) == True{} : Bool},
  recurse: {S.bucket_has(board, tail) == True{} : Bool} -> E.Member(G.Board, board, tail)) ->
  E.Member(G.Board, board, Con{head, tail}):
  match same:
    case True{}: Inl{Equality.board_sound(board, head, aligned)}
    case False{}: Inr{recurse(checked)}

def bucket_sound(+bucket: +List<G.Board>, +board: G.Board,
  checked: {S.bucket_has(board, bucket) == True{} : Bool}) -> E.Member(G.Board, board, bucket):
  match bucket:
    case Nil{}: A.false_true(checked)
    case Con{+head, +tail}:
      bucket_choose(board, head, tail, E.board_same(board, head), {==}, checked,
        later => bucket_sound(tail, board, later))

def bucket_head(+board: G.Board, +tail: +List<G.Board>) ->
  {S.bucket_has(board, Con{board, tail}) == True{} : Bool}:
  %Equal.sym(Bool, E.board_same(board, board), True{}, Equality.board_refl(board)) :
    {P.member_next(_, unit => S.bucket_has(board, tail)) == True{} : Bool}
  {==}

def bucket_tail(+board: G.Board, +head: G.Board, +tail: +List<G.Board>,
  found: {S.bucket_has(board, tail) == True{} : Bool}) ->
  {S.bucket_has(board, Con{head, tail}) == True{} : Bool}:
  Policy.member_from_tail(E.board_same(board, head), unit => S.bucket_has(board, tail), found)

# Listing every stored board

def bucket_onto_found(+bucket: +List<G.Board>, +rest: +List<G.Board>, +board: G.Board,
  found: E.Member(G.Board, board, bucket)) -> E.Member(G.Board, board, S.bucket_onto(bucket, rest)):
  match bucket:
    case Nil{}: Empty.absurd(E.Member(G.Board, board, rest), found)
    case Con{+head, +tail}:
      match found:
        case Inl{equal}: Inl{equal}
        case Inr{later}: Inr{bucket_onto_found(tail, rest, board, later)}

def bucket_onto_keeps(+bucket: +List<G.Board>, +rest: +List<G.Board>, +board: G.Board,
  found: E.Member(G.Board, board, rest)) -> E.Member(G.Board, board, S.bucket_onto(bucket, rest)):
  match bucket:
    case Nil{}: found
    case Con{+head, +tail}: Inr{bucket_onto_keeps(tail, rest, board, found)}

def onto_keeps(+set: S.BoardSet, +rest: +List<G.Board>, +board: G.Board,
  found: E.Member(G.Board, board, rest)) -> E.Member(G.Board, board, S.boards_onto(set, rest)):
  match set:
    case S.Vacant{}: found
    case S.Bucket{+bucket}: bucket_onto_keeps(bucket, rest, board, found)
    case S.Fork{+zero, +one}:
      onto_keeps(zero, S.boards_onto(one, rest), board, onto_keeps(one, rest, board, found))

# A positive lookup at any position reaches a listed board.
def has_at_sound(+set: S.BoardSet, +here: Bool, +mask: U32, +h: U32, +board: G.Board, +rest: +List<G.Board>,
  checked: {S.has_at(set, here, mask, h, board) == True{} : Bool}) ->
  E.Member(G.Board, board, S.boards_onto(set, rest)):
  match set here:
    case S.Vacant{} _: Empty.absurd(E.Member(G.Board, board, rest), A.false_true(checked))
    case S.Bucket{+bucket} _: bucket_onto_found(bucket, rest, board, bucket_sound(bucket, board, checked))
    case S.Fork{+zero, +one} False{}:
      has_at_sound(zero, S.bit(h, U32.shl(mask)), U32.shl(mask), h, board, S.boards_onto(one, rest), checked)
    case S.Fork{+zero, +one} True{}:
      onto_keeps(zero, S.boards_onto(one, rest), board,
        has_at_sound(one, S.bit(h, U32.shl(mask)), U32.shl(mask), h, board, rest, checked))

def boundary_member(+boards: +List<G.Board>, +board: G.Board, found: E.Member(G.Board, board, boards)) ->
  P.Member(G.State{board, 0}, B.boundary_states(boards)):
  match boards:
    case Nil{}: Empty.absurd(P.Member(G.State{board, 0}, []), found)
    case Con{+head, +tail}:
      match found:
        case Inl{equal}: Inl{Equal.cong(G.Board, G.State, value => G.State{value, 0}, board, head, equal)}
        case Inr{later}: Inr{boundary_member(tail, board, later)}

# Splitting a one-board bucket keeps both boards on their own paths

def split_new(+fuel: Nat, +old_bit: Bool, +new_bit: Bool, +mask: U32, +old_hash: U32, +new_hash: U32,
  +old: G.Board, +new: G.Board) ->
  {S.has_at(S.split(fuel, old_bit, new_bit, mask, old_hash, new_hash, old, new), new_bit, mask, new_hash, new) == True{} : Bool}:
  match fuel old_bit new_bit:
    case 0n _ _: bucket_head(new, [old])
    case 1n+p False{} False{}:
      split_new(p, S.bit(old_hash, U32.shl(mask)), S.bit(new_hash, U32.shl(mask)), U32.shl(mask), old_hash, new_hash, old, new)
    case 1n+p True{} True{}:
      split_new(p, S.bit(old_hash, U32.shl(mask)), S.bit(new_hash, U32.shl(mask)), U32.shl(mask), old_hash, new_hash, old, new)
    case 1n+p False{} True{}: bucket_head(new, [])
    case 1n+p True{} False{}: bucket_head(new, [])

def split_old(+fuel: Nat, +old_bit: Bool, +new_bit: Bool, +mask: U32, +old_hash: U32, +new_hash: U32,
  +old: G.Board, +new: G.Board) ->
  {S.has_at(S.split(fuel, old_bit, new_bit, mask, old_hash, new_hash, old, new), old_bit, mask, old_hash, old) == True{} : Bool}:
  match fuel old_bit new_bit:
    case 0n _ _: bucket_tail(old, new, [old], bucket_head(old, []))
    case 1n+p False{} False{}:
      split_old(p, S.bit(old_hash, U32.shl(mask)), S.bit(new_hash, U32.shl(mask)), U32.shl(mask), old_hash, new_hash, old, new)
    case 1n+p True{} True{}:
      split_old(p, S.bit(old_hash, U32.shl(mask)), S.bit(new_hash, U32.shl(mask)), U32.shl(mask), old_hash, new_hash, old, new)
    case 1n+p False{} True{}: bucket_head(old, [])
    case 1n+p True{} False{}: bucket_head(old, [])

# The inserted board is found

def spill_one_has(+rest: +List<G.Board>, +old: G.Board, +here: Bool, +mask: U32, +h: U32, +board: G.Board) ->
  {S.has_at(S.spill_one(rest, old, here, mask, h, board), here, mask, h, board) == True{} : Bool}:
  match rest:
    case Nil{}: split_new(32n, S.bit(S.hash(old), mask), here, mask, S.hash(old), h, old, board)
    case Con{+head, +tail}: bucket_head(board, Con{old, Con{head, tail}})

def spill_has(+bucket: +List<G.Board>, +here: Bool, +mask: U32, +h: U32, +board: G.Board) ->
  {S.has_at(S.spill(bucket, here, mask, h, board), here, mask, h, board) == True{} : Bool}:
  match bucket:
    case Nil{}: bucket_head(board, [])
    case Con{+old, +rest}: spill_one_has(rest, old, here, mask, h, board)

def settle_has(present: Bool, +bucket: +List<G.Board>, +here: Bool, +mask: U32, +h: U32, +board: G.Board,
  aligned: {S.bucket_has(board, bucket) == present : Bool}) ->
  {S.has_at(S.settle(present, bucket, here, mask, h, board), here, mask, h, board) == True{} : Bool}:
  match present:
    case True{}: aligned
    case False{}: spill_has(bucket, here, mask, h, board)

def insert_has_at(+set: S.BoardSet, +here: Bool, +mask: U32, +h: U32, +board: G.Board) ->
  {S.has_at(S.insert_at(set, here, mask, h, board), here, mask, h, board) == True{} : Bool}:
  match set here:
    case S.Vacant{} _: bucket_head(board, [])
    case S.Bucket{+bucket} _: settle_has(S.bucket_has(board, bucket), bucket, here, mask, h, board, {==})
    case S.Fork{+zero, +one} False{}:
      insert_has_at(zero, S.bit(h, U32.shl(mask)), U32.shl(mask), h, board)
    case S.Fork{+zero, +one} True{}:
      insert_has_at(one, S.bit(h, U32.shl(mask)), U32.shl(mask), h, board)

# Inserting keeps every board that was already found

def single_keeps(same: Bool, +old: G.Board, +here: Bool, +mask: U32, +h: U32, +board: G.Board, +other: G.Board,
  aligned: {E.board_same(other, old) == same : Bool},
  found: {P.member_next(same, unit => S.bucket_has(other, [])) == True{} : Bool}) ->
  {S.has_at(S.split(32n, S.bit(S.hash(old), mask), here, mask, S.hash(old), h, old, board),
    S.bit(S.hash(other), mask), mask, S.hash(other), other) == True{} : Bool}:
  match same:
    case False{}:
      Empty.absurd({S.has_at(S.split(32n, S.bit(S.hash(old), mask), here, mask, S.hash(old), h, old, board),
        S.bit(S.hash(other), mask), mask, S.hash(other), other) == True{} : Bool}, A.false_true(found))
    case True{}:
      +equal = Equality.board_sound(other, old, aligned)
      %Equal.sym(G.Board, other, old, equal) :
        {S.has_at(S.split(32n, S.bit(S.hash(old), mask), here, mask, S.hash(old), h, old, board),
          S.bit(S.hash(_), mask), mask, S.hash(_), _) == True{} : Bool}
      split_old(32n, S.bit(S.hash(old), mask), here, mask, S.hash(old), h, old, board)

def spill_one_keeps(+rest: +List<G.Board>, +old: G.Board, +here: Bool, +mask: U32, +h: U32, +board: G.Board,
  +other: G.Board, found: {S.bucket_has(other, Con{old, rest}) == True{} : Bool}) ->
  {S.has_at(S.spill_one(rest, old, here, mask, h, board), S.bit(S.hash(other), mask), mask, S.hash(other), other) == True{} : Bool}:
  match rest:
    case Nil{}: single_keeps(E.board_same(other, old), old, here, mask, h, board, other, {==}, found)
    case Con{+head, +tail}: bucket_tail(other, board, Con{old, Con{head, tail}}, found)

def spill_keeps(+bucket: +List<G.Board>, +here: Bool, +mask: U32, +h: U32, +board: G.Board, +other: G.Board,
  found: {S.bucket_has(other, bucket) == True{} : Bool}) ->
  {S.has_at(S.spill(bucket, here, mask, h, board), S.bit(S.hash(other), mask), mask, S.hash(other), other) == True{} : Bool}:
  match bucket:
    case Nil{}:
      Empty.absurd({S.has_at(S.Bucket{[board]}, S.bit(S.hash(other), mask), mask, S.hash(other), other) == True{} : Bool},
        A.false_true(found))
    case Con{+old, +rest}: spill_one_keeps(rest, old, here, mask, h, board, other, found)

def settle_keeps(present: Bool, +bucket: +List<G.Board>, +here: Bool, +mask: U32, +h: U32, +board: G.Board,
  +other: G.Board, found: {S.bucket_has(other, bucket) == True{} : Bool}) ->
  {S.has_at(S.settle(present, bucket, here, mask, h, board), S.bit(S.hash(other), mask), mask, S.hash(other), other) == True{} : Bool}:
  match present:
    case True{}: found
    case False{}: spill_keeps(bucket, here, mask, h, board, other, found)

def fork_keeps(look: Bool, here: Bool, +zero: S.BoardSet, +one: S.BoardSet, +mask: U32, +h: U32,
  +board: G.Board, +other: G.Board,
  zero_keeps: {S.has_at(zero, S.bit(S.hash(other), U32.shl(mask)), U32.shl(mask), S.hash(other), other) == True{} : Bool} ->
    {S.has_at(S.insert_at(zero, S.bit(h, U32.shl(mask)), U32.shl(mask), h, board),
      S.bit(S.hash(other), U32.shl(mask)), U32.shl(mask), S.hash(other), other) == True{} : Bool},
  one_keeps: {S.has_at(one, S.bit(S.hash(other), U32.shl(mask)), U32.shl(mask), S.hash(other), other) == True{} : Bool} ->
    {S.has_at(S.insert_at(one, S.bit(h, U32.shl(mask)), U32.shl(mask), h, board),
      S.bit(S.hash(other), U32.shl(mask)), U32.shl(mask), S.hash(other), other) == True{} : Bool},
  found: {S.has_at(S.Fork{zero, one}, look, mask, S.hash(other), other) == True{} : Bool}) ->
  {S.has_at(S.insert_at(S.Fork{zero, one}, here, mask, h, board), look, mask, S.hash(other), other) == True{} : Bool}:
  match look here:
    case False{} False{}: zero_keeps(found)
    case False{} True{}: found
    case True{} False{}: found
    case True{} True{}: one_keeps(found)

def insert_keeps_at(+set: S.BoardSet, +here: Bool, +mask: U32, +h: U32, +board: G.Board, +other: G.Board,
  found: {S.has_at(set, S.bit(S.hash(other), mask), mask, S.hash(other), other) == True{} : Bool}) ->
  {S.has_at(S.insert_at(set, here, mask, h, board), S.bit(S.hash(other), mask), mask, S.hash(other), other) == True{} : Bool}:
  match set:
    case S.Vacant{}:
      Empty.absurd({S.has_at(S.insert_at(S.Vacant{}, here, mask, h, board), S.bit(S.hash(other), mask), mask, S.hash(other), other) == True{} : Bool},
        A.false_true(found))
    case S.Bucket{+bucket}:
      settle_keeps(S.bucket_has(board, bucket), bucket, here, mask, h, board, other, found)
    case S.Fork{+zero, +one}:
      fork_keeps(S.bit(S.hash(other), mask), here, zero, one, mask, h, board, other,
        seen => insert_keeps_at(zero, S.bit(h, U32.shl(mask)), U32.shl(mask), h, board, other, seen),
        seen => insert_keeps_at(one, S.bit(h, U32.shl(mask)), U32.shl(mask), h, board, other, seen),
        found)

# Public laws

# Guarantees: a positive board-set lookup implies that the exhausted-bag state of that board is in the linear boundary list of the stored boards.
# Why it matters: a closed-family law that takes `covers` for a Boolean board test can use the fast trie lookup in place of the linear scan.
law has_sound:
  for +set: S.BoardSet
  for +board: G.Board
  for found: {S.has(set, board) == True{} : Bool}
  {P.member(G.State{board, 0}, B.boundary_states(S.boards(set))) == True{} : Bool}

def has_sound(set, board, found):
  Policy.member_complete(B.boundary_states(S.boards(set)), G.State{board, 0},
    boundary_member(S.boards(set), board,
      has_at_sound(set, S.bit(S.hash(board), 1), 1, S.hash(board), board, [], found)))

# Guarantees: a positive board-set lookup names a board that `S.boards` lists exactly.
# Why it matters: board-level consumers get list membership without passing through states.
law has_member:
  for +set: S.BoardSet
  for +board: G.Board
  for found: {S.has(set, board) == True{} : Bool}
  E.Member(G.Board, board, S.boards(set))

def has_member(set, board, found):
  has_at_sound(set, S.bit(S.hash(board), 1), 1, S.hash(board), board, [], found)

# Guarantees: every board is found right after it is inserted, into any board set.
# Why it matters: building a family by insertion makes each inserted board a lookup hit.
law insert_has:
  for +set: S.BoardSet
  for +board: G.Board
  {S.has(S.insert(set, board), board) == True{} : Bool}

def insert_has(set, board):
  insert_has_at(set, S.bit(S.hash(board), 1), 1, S.hash(board), board)

# Guarantees: inserting a board into any board set keeps every board that was already found.
# Why it matters: lookup hits survive later insertions, so a family can be built one board at a time.
law insert_keeps:
  for +set: S.BoardSet
  for +board: G.Board
  for +other: G.Board
  for found: {S.has(set, other) == True{} : Bool}
  {S.has(S.insert(set, board), other) == True{} : Bool}

def insert_keeps(set, board, other, found):
  insert_keeps_at(set, S.bit(S.hash(board), 1), 1, S.hash(board), board, other, found)

def fill_keeps(+list: +List<G.Board>, +set: S.BoardSet, +other: G.Board,
  found: {S.has(set, other) == True{} : Bool}) -> {S.has(S.fill(list, set), other) == True{} : Bool}:
  match list:
    case Nil{}: found
    case Con{+board, +rest}: fill_keeps(rest, S.insert(set, board), other, insert_keeps(set, board, other, found))

def fill_has(+list: +List<G.Board>, +set: S.BoardSet, +board: G.Board,
  found: E.Member(G.Board, board, list)) -> {S.has(S.fill(list, set), board) == True{} : Bool}:
  match list:
    case Nil{}: Empty.absurd({S.has(set, board) == True{} : Bool}, found)
    case Con{+head, +rest}:
      match found:
        case Inl{equal}:
          %Equal.sym(G.Board, board, head, equal) : {S.has(S.fill(rest, S.insert(set, head)), _) == True{} : Bool}
          fill_keeps(rest, S.insert(set, head), head, insert_has(set, head))
        case Inr{later}: fill_has(rest, S.insert(set, head), board, later)

# Guarantees: every board of a list is found in the board set built from that list.
# Why it matters: a family listed once and loaded with `from_list` loses no member.
law from_list_has:
  for +list: +List<G.Board>
  for +board: G.Board
  for found: E.Member(G.Board, board, list)
  {S.has(S.from_list(list), board) == True{} : Bool}

def from_list_has(list, board, found):
  fill_has(list, S.Vacant{}, board, found)
