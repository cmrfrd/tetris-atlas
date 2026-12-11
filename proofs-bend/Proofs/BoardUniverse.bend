import Base
import ../Tetris/Game.bend as G
import ../Tetris/Equality.bend as E
import ../Tetris/Invariant.bend as Inv
import ./WordEquality.bend as WordEq

# Finite enumeration of raw board representations. Keep word and vector
# lists abstract throughout induction. Only the final membership statements
# specialize to the 32-bit columns and the canonical ten-column board.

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
