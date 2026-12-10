import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./BoundaryFamily.bend as F

# A Boolean board invariant as a closed family, with no board list to check.
#
# `boundary_family_plays_forever` needs its family as a list. Here that list
# is a term that is never evaluated: every board, filtered by the invariant.
#
#   words(n)       every n-bit word, the all-zero word first
#   wrap(ws)       U32{word} for each word of `ws`
#   vectors(k, us) every length-k list over `us`
#   all_boards(us) Board{a, .., j} for every [a, .., j] in vectors(10, us)
#   keep(inv, bs)  the boards of `bs` that pass `inv`, in order
#
#   every board:   all_boards(wrap(words(32n)))      2^320 entries
#
# The checker compares two terms first without unfolding any def, then by
# walking both. A walk through the enumeration never ends, so every statement
# spells the enumeration exactly as above, with no shorter name, and every
# lemma about it is proven on abstract words and lists.

# Every n-bit word with head `bit`, one per word of `ws`, before `rest`.
def prefix(-n: Nat, ws: +List<Word(n)>, +bit: Bool, rest: +List<Word(1n+n)>) -> +List<Word(1n+n)>:
  match ws:
    case Nil{}: rest
    case Con{word, tail}: Con{WCon{bit, word}, prefix(n, tail, bit, rest)}

def words(n: Nat) -> +List<Word(n)>:
  match n:
    case 0n: [WNil{}]
    case 1n+ +p: prefix(p, words(p), False{}, prefix(p, words(p), True{}, []))

def wrap(ws: +List<Word(32n)>) -> +List<U32>:
  match ws:
    case Nil{}: []
    case Con{word, tail}: Con{U32{word}, wrap(tail)}

# `v` extended at its front by each entry of `us`, before `rest`.
def extend(us: +List<U32>, +v: +List<U32>, rest: +List<+List<U32>>) -> +List<+List<U32>>:
  match us:
    case Nil{}: rest
    case Con{u, tail}: Con{Con{u, v}, extend(tail, v, rest)}

def extend_all(vs: +List<+List<U32>>, +us: +List<U32>, rest: +List<+List<U32>>) -> +List<+List<U32>>:
  match vs:
    case Nil{}: rest
    case Con{v, tail}: extend(us, v, extend_all(tail, us, rest))

def vectors(k: Nat, +us: +List<U32>) -> +List<+List<U32>>:
  match k:
    case 0n: [[]]
    case 1n+p: extend_all(vectors(p, us), us, [])

def to_board(v: +List<U32>) -> G.Board:
  match v:
    case Con{a, Con{b, Con{c, Con{d, Con{e, Con{f, Con{g, Con{h, Con{i, Con{j, rest}}}}}}}}}}:
      G.Board{a, b, c, d, e, f, g, h, i, j}
    case _: G.empty()

def map_board(vs: +List<+List<U32>>) -> +List<G.Board>:
  match vs:
    case Nil{}: []
    case Con{v, tail}: Con{to_board(v), map_board(tail)}

# Every board whose ten columns are entries of `columns`. The enumeration of
# every board is all_boards(wrap(words(32n))).
def all_boards(columns: +List<U32>) -> +List<G.Board>:
  map_board(vectors(10n, columns))

def keep_if(bit: Bool, +board: G.Board, rest: +List<G.Board>) -> +List<G.Board>:
  match bit:
    case True{}: Con{board, rest}
    case False{}: rest

def keep(~inv: G.Board -> Bool, boards: +List<G.Board>) -> +List<G.Board>:
  match boards:
    case Nil{}: []
    case Con{+board, rest}: keep_if(inv(board), board, keep(~inv, rest))

# Preserved by one bag: every board that passes wins a whole bag, against
# every order of the pieces, into boards that pass.
def Step(~cands: G.Turn -> +List<P.AtlasMove>, ~inv: G.Board -> Bool) -> Type:
  @+board: G.Board -> {inv(board) == True{} : Bool} ->
    {F.wins(~cands, ~inv, 7n, G.State{board, 0}) == True{} : Bool}
