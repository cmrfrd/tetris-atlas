import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ../Tetris/BoundaryStates.bend as B
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/Invariant.bend as Inv
import ./BoardUniverse.bend as Universe
import ./Arithmetic.bend as A
import ./Policy.bend as Logic
import ./BoundaryFamily.bend as Family
import ./FamilyEntry.bend as Entry
import ./ReturnBranches.bend as Branches

# 08. Online policies and entry
#
# A Boolean board test that holds at the empty board and is preserved by one
# bag gives infinite play. The family list that `boundary_family_plays_forever`
# needs is `keep(inv, all_boards(wrap(words(32n))))`, every board that
# passes, as a term:
#
#   board ∈ all_boards(...)        by induction on bits and on columns
#   inv(board) ──> board ∈ keep    by induction on an abstract list
#   step ──> closed(keep(xs))      by induction on an abstract list xs
#   step(empty, start) ──> entry   via entry_from_boundary
#
# Every lemma about the enumeration is stated for abstract words, abstract
# lists or abstract boards, and is only applied to the closed enumeration as
# an argument. Each statement spells the enumeration the same way, so the
# checker matches the two sides without unfolding a def; a match that needs
# an unfolding walks the 2^320 entries and overflows. The proven kernel
# (`--verdict`) normalises every `~` argument, so it cannot take the family
# list `~boards` of the final law; the lemmas before it pass the kernel.

# The finite universe proof is shared with the FirstLossSeries policy compiler.
law board_listed:
  for +board: G.Board
  E.Member(G.Board, board, Inv.all_boards(Inv.wrap(Inv.words(32n))))
def board_listed(board):
  Universe.board_listed(board)

# 3. Filtering by the invariant.

def keep_if_keep(bit: Bool, +head: G.Board, +rest: +List<G.Board>, +board: G.Board,
  found: E.Member(G.Board, board, rest)) -> E.Member(G.Board, board, Inv.keep_if(bit, head, rest)):
  match bit:
    case True{}: Inr{found}
    case False{}: found

def keep_if_hit(bit: Bool, +head: G.Board, +rest: +List<G.Board>, +board: G.Board,
  same: {board == head : G.Board}, on: {bit == True{} : Bool}) -> E.Member(G.Board, board, Inv.keep_if(bit, head, rest)):
  match bit:
    case True{}: Inl{same}
    case False{}: Empty.absurd(E.Member(G.Board, board, rest), A.false_true(on))

def passes(~inv: G.Board -> Bool, +board: G.Board, +head: G.Board, same: {board == head : G.Board},
  good: {inv(board) == True{} : Bool}) -> {inv(head) == True{} : Bool}:
  %same : {inv(_) == True{} : Bool}
  good

# Guarantees: a board that passes the test and is in a list is in the list filtered by the test.
# Why it matters: membership in the filtered enumeration follows from membership in the enumeration, for any test.
law keep_covers:
  for ~inv: G.Board -> Bool
  for boards: +List<G.Board>
  for +board: G.Board
  for good: {inv(board) == True{} : Bool}
  for found: E.Member(G.Board, board, boards)
  E.Member(G.Board, board, Inv.keep(~inv, boards))
def keep_covers(inv, boards, board, good, found):
  match boards:
    case Nil{}: Empty.absurd(E.Member(G.Board, board, []), found)
    case Con{+head, +tail}:
      match found:
        case Inl{+same}:
          keep_if_hit(inv(head), head, Inv.keep(~inv, tail), board, same, passes(~inv, board, head, same, good))
        case Inr{later}:
          keep_if_keep(inv(head), head, Inv.keep(~inv, tail), board, keep_covers(~inv, tail, board, good, later))

# Stated with `P.Member`, the form `member_complete` reads, so applying it to
# the enumeration needs no unfolding of either name.
def states_hit(boards: +List<G.Board>, +board: G.Board, found: E.Member(G.Board, board, boards)) ->
  P.Member(G.State{board, 0}, B.boundary_states(boards)):
  match boards:
    case Nil{}: Empty.absurd(P.Member(G.State{board, 0}, []), found)
    case Con{+head, +tail}:
      match found:
        case Inl{same}: Inl{Equal.cong(G.Board, G.State, value => G.State{value, 0}, board, head, same)}
        case Inr{later}: Inr{states_hit(tail, board, later)}

# Guarantees: the filtered enumeration covers its test: a board that passes has its exhausted-bag state in the boundary list.
# Why it matters: this is the covering premise of `boundary_family_plays_forever`, with no list to check.
law invariant_covers:
  for ~inv: G.Board -> Bool
  for +board: G.Board
  for good: {inv(board) == True{} : Bool}
  {P.member(G.State{board, 0}, B.boundary_states(Inv.keep(~inv, Inv.all_boards(Inv.wrap(Inv.words(32n)))))) == True{} : Bool}
def invariant_covers(inv, board, good):
  Logic.member_complete(B.boundary_states(Inv.keep(~inv, Inv.all_boards(Inv.wrap(Inv.words(32n))))), G.State{board, 0},
    states_hit(Inv.keep(~inv, Inv.all_boards(Inv.wrap(Inv.words(32n)))), board,
      keep_covers(~inv, Inv.all_boards(Inv.wrap(Inv.words(32n))), board, good, board_listed(board))))

# 4. Closure and infinite play.

def closed_keep_if(~cands: G.Turn -> +List<P.AtlasMove>, ~inv: G.Board -> Bool, bit: Bool,
  +board: G.Board, +rest: +List<G.Board>, holds: {inv(board) == bit : Bool},
  won: {inv(board) == True{} : Bool} -> {F.wins(~cands, ~inv, 7n, G.State{board, 0}) == True{} : Bool},
  closed: {F.closed(~cands, ~inv, rest) == True{} : Bool}) ->
  {F.closed(~cands, ~inv, Inv.keep_if(bit, board, rest)) == True{} : Bool}:
  match bit:
    case True{}:
      Logic.and_intro(F.wins(~cands, ~inv, 7n, G.State{board, 0}), F.closed(~cands, ~inv, rest), won(holds), closed)
    case False{}: closed

# Guarantees: if every board that passes the test wins one whole bag into the test, then every list filtered by the test is closed.
# Why it matters: closure of the invariant's family is proven by induction over an arbitrary list, never by evaluating the enumeration.
law closed_keep:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~inv: G.Board -> Bool
  for ~step: Inv.Step(~cands, ~inv)
  for boards: +List<G.Board>
  {F.closed(~cands, ~inv, Inv.keep(~inv, boards)) == True{} : Bool}
def closed_keep(cands, inv, step, boards):
  match boards:
    case Nil{}: {==}
    case Con{+board, +rest}:
      closed_keep_if(~cands, ~inv, inv(board), board, Inv.keep(~inv, rest), {==},
        good => step(board, good), closed_keep(~cands, ~inv, ~step, rest))

# Guarantees: a Boolean board test that holds at the empty board, and from which every passing board wins one whole bag against every order into passing boards, yields one bank and entry that survive every finite legal draw sequence from the new game.
# Why it matters: the open theorem can be discharged by a described class of boards and a general proof that it is closed, with no list of boards to enumerate or check.
law invariant_plays_forever:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~inv: G.Board -> Bool
  for ~step: Inv.Step(~cands, ~inv)
  for start: {inv(G.empty()) == True{} : Bool}
  Branches.InfinitePlay()
def invariant_plays_forever(cands, inv, step, start):
  Family.boundary_family_plays_forever(~cands, ~inv, ~Inv.keep(~inv, Inv.all_boards(Inv.wrap(Inv.words(32n)))),
    ~(+board => good => invariant_covers(~inv, board, good)),
    closed_keep(~cands, ~inv, ~step, Inv.all_boards(Inv.wrap(Inv.words(32n)))),
    Entry.entry_from_boundary(~cands, ~inv, step(G.empty(), start)))
