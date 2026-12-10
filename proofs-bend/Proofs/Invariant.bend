import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ../Tetris/BoundaryStates.bend as B
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/Invariant.bend as Inv
import ./WordEquality.bend as WordEq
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

# 1. Every word is listed.

def prefix_hit(-n: Nat, ws: +List<Word(n)>, +bit: Bool, +rest: +List<Word(1n+n)>, +word: Word(n),
  found: E.Member(Word(n), word, ws)) -> E.Member(Word(1n+n), WCon{bit, word}, Inv.prefix(n, ws, bit, rest)):
  match ws:
    case Nil{}: Empty.absurd(E.Member(Word(1n+n), WCon{bit, word}, rest), found)
    case Con{+head, +tail}:
      match found:
        case Inl{same}: Inl{WordEq.cons(n, bit, word, head, same)}
        case Inr{later}: Inr{prefix_hit(n, tail, bit, rest, word, later)}

def prefix_keep(-n: Nat, ws: +List<Word(n)>, +bit: Bool, +rest: +List<Word(1n+n)>, +word: Word(1n+n),
  found: E.Member(Word(1n+n), word, rest)) -> E.Member(Word(1n+n), word, Inv.prefix(n, ws, bit, rest)):
  match ws:
    case Nil{}: found
    case Con{+head, +tail}: Inr{prefix_keep(n, tail, bit, rest, word, found)}

def word_listed(+n: Nat, +word: Word(n)) -> E.Member(Word(n), word, Inv.words(n)):
  match n:
    case 0n:
      match word:
        case WNil{}: Inl{{==}}
    case 1n+ +p:
      match word:
        case WCon{False{}, +tail}:
          prefix_hit(p, Inv.words(p), False{}, Inv.prefix(p, Inv.words(p), True{}, []), tail, word_listed(p, tail))
        case WCon{True{}, +tail}:
          prefix_keep(p, Inv.words(p), False{}, Inv.prefix(p, Inv.words(p), True{}, []), WCon{True{}, tail},
            prefix_hit(p, Inv.words(p), True{}, [], tail, word_listed(p, tail)))

def wrap_hit(ws: +List<Word(32n)>, +word: Word(32n), found: E.Member(Word(32n), word, ws)) ->
  E.Member(U32, U32{word}, Inv.wrap(ws)):
  match ws:
    case Nil{}: Empty.absurd(E.Member(U32, U32{word}, []), found)
    case Con{+head, +tail}:
      match found:
        case Inl{same}: Inl{WordEq.u32(word, head, same)}
        case Inr{later}: Inr{wrap_hit(tail, word, later)}

def column_listed(+column: U32) -> E.Member(U32, column, Inv.wrap(Inv.words(32n))):
  match column:
    case U32{+bits}: wrap_hit(Inv.words(32n), bits, word_listed(32n, bits))

# 2. Every board is listed.

def extend_hit(us: +List<U32>, +v: +List<U32>, +rest: +List<+List<U32>>, +x: U32, +w: +List<U32>,
  same: {w == v : +List<U32>}, found: E.Member(U32, x, us)) ->
  E.Member(+List<U32>, Con{x, w}, Inv.extend(us, v, rest)):
  match us:
    case Nil{}: Empty.absurd(E.Member(+List<U32>, Con{x, w}, rest), found)
    case Con{+head, +tail}:
      match found:
        case Inl{equal}:
          Inl{Equal.trans(+List<U32>, Con{x, w}, Con{head, w}, Con{head, v},
            Equal.cong(U32, +List<U32>, y => Con{y, w}, x, head, equal),
            Equal.cong(+List<U32>, +List<U32>, z => Con{head, z}, w, v, same))}
        case Inr{later}: Inr{extend_hit(tail, v, rest, x, w, same, later)}

def extend_keep(us: +List<U32>, +v: +List<U32>, +rest: +List<+List<U32>>, +y: +List<U32>,
  found: E.Member(+List<U32>, y, rest)) -> E.Member(+List<U32>, y, Inv.extend(us, v, rest)):
  match us:
    case Nil{}: found
    case Con{+head, +tail}: Inr{extend_keep(tail, v, rest, y, found)}

def extend_all_hit(vs: +List<+List<U32>>, +us: +List<U32>, +rest: +List<+List<U32>>, +x: U32, +w: +List<U32>,
  inw: E.Member(+List<U32>, w, vs), inx: E.Member(U32, x, us)) ->
  E.Member(+List<U32>, Con{x, w}, Inv.extend_all(vs, us, rest)):
  match vs:
    case Nil{}: Empty.absurd(E.Member(+List<U32>, Con{x, w}, rest), inw)
    case Con{+head, +tail}:
      match inw:
        case Inl{same}: extend_hit(us, head, Inv.extend_all(tail, us, rest), x, w, same, inx)
        case Inr{later}:
          extend_keep(us, head, Inv.extend_all(tail, us, rest), Con{x, w},
            extend_all_hit(tail, us, rest, x, w, later, inx))

# A length-k list whose entries are all in `us`.
def Fits(k: Nat, v: +List<U32>, +us: +List<U32>) -> Type:
  match k v:
    case 0n Nil{}: Unit
    case 0n Con{u, t}: Empty
    case 1n+p Nil{}: Empty
    case 1n+p Con{u, t}: E.Member(U32, u, us) & Fits(p, t, us)

def vectors_hit(k: Nat, +us: +List<U32>, +v: +List<U32>, fits: Fits(k, v, us)) ->
  E.Member(+List<U32>, v, Inv.vectors(k, us)):
  match k v:
    case 0n Nil{}: Inl{{==}}
    case 0n Con{+u, +t}: Empty.absurd(E.Member(+List<U32>, Con{u, t}, [[]]), fits)
    case 1n+ +p Nil{}: Empty.absurd(E.Member(+List<U32>, [], Inv.extend_all(Inv.vectors(p, us), us, [])), fits)
    case 1n+ +p Con{+u, +t}:
      (inu, rest) = fits
      extend_all_hit(Inv.vectors(p, us), us, [], u, t, vectors_hit(p, us, t, rest), inu)

def board_hit(vs: +List<+List<U32>>, +v: +List<U32>, +board: G.Board, same: {board == Inv.to_board(v) : G.Board},
  found: E.Member(+List<U32>, v, vs)) -> E.Member(G.Board, board, Inv.map_board(vs)):
  match vs:
    case Nil{}: Empty.absurd(E.Member(G.Board, board, []), found)
    case Con{+head, +tail}:
      match found:
        case Inl{equal}:
          Inl{Equal.trans(G.Board, board, Inv.to_board(v), Inv.to_board(head), same,
            Equal.cong(+List<U32>, G.Board, z => Inv.to_board(z), v, head, equal))}
        case Inr{later}: Inr{board_hit(tail, v, board, same, later)}

def boards_hit(+us: +List<U32>, +a: U32, +b: U32, +c: U32, +d: U32, +e: U32, +f: U32, +g: U32, +h: U32, +i: U32, +j: U32,
  ma: E.Member(U32, a, us), mb: E.Member(U32, b, us), mc: E.Member(U32, c, us), md: E.Member(U32, d, us),
  me: E.Member(U32, e, us), mf: E.Member(U32, f, us), mg: E.Member(U32, g, us), mh: E.Member(U32, h, us),
  mi: E.Member(U32, i, us), mj: E.Member(U32, j, us)) ->
  E.Member(G.Board, G.Board{a, b, c, d, e, f, g, h, i, j}, Inv.all_boards(us)):
  board_hit(Inv.vectors(10n, us), [a, b, c, d, e, f, g, h, i, j], G.Board{a, b, c, d, e, f, g, h, i, j}, {==},
    vectors_hit(10n, us, [a, b, c, d, e, f, g, h, i, j],
      (ma, (mb, (mc, (md, (me, (mf, (mg, (mh, (mi, (mj, Unit{}))))))))))))

# Guarantees: every board, whatever its ten column words, is an entry of the enumeration `Inv.all_boards(Inv.wrap(Inv.words(32n)))`.
# Why it matters: a family given by a Boolean test can use the enumeration, filtered by the test, as its board list without ever evaluating it.
law board_listed:
  for +board: G.Board
  E.Member(G.Board, board, Inv.all_boards(Inv.wrap(Inv.words(32n))))
def board_listed(board):
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      boards_hit(Inv.wrap(Inv.words(32n)), a, b, c, d, e, f, g, h, i, j,
        column_listed(a), column_listed(b), column_listed(c), column_listed(d), column_listed(e),
        column_listed(f), column_listed(g), column_listed(h), column_listed(i), column_listed(j))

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
