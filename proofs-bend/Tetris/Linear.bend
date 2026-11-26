# Affine scores on the 200 physical board bits. The current piece and post-draw
# bag mask select a score vector in Predecessor.actions order.
import Base
import ./Game.bend as G
import ./Cells.bend as Cells
import ./Policy.bend as P
import ./Predecessor.bend as C
import ./Value.bend as V

type Term is Data:
  Term{column: Nat, row: Nat, occupied: Bool, weight: Nat}

type Affine is Data:
  Affine{bias: Nat, terms: +List<Term>}

type Context is Data:
  Context{piece: G.Piece, remaining: U32, forms: +List<Affine>}

type Rated is Data:
  Rated{move: P.AtlasMove, score: Nat}

type Certificate is Data:
  Certificate{contexts: +List<Context>, keys: V.Keys()}

def first_word(window: G.Window4) -> U32:
  G.Window4{first, second, third, fourth} = window
  first

def playable_cell(word: U32, row: Nat, playable: Bool) -> Bool:
  match playable:
    case True{}: Cells.cell(word, row)
    case False{}: False{}

def occupancy(board: G.Board, column: Nat, +row: Nat) -> Bool:
  playable_cell(first_word(G.read_window(column, board)), row, Nat.is_lt(row, G.rows()))

def contribution(expected: Bool, bit: Bool, weight: Nat) -> Nat:
  match expected bit:
    case False{} False{}: weight
    case False{} True{}: 0n
    case True{} False{}: 0n
    case True{} True{}: weight

def dot(+board: G.Board, terms: +List<Term>) -> Nat:
  match terms:
    case Nil{}: 0n
    case Con{Term{column, row, occupied, weight}, rest}:
      Nat.add(contribution(occupied, occupancy(board, column, row), weight), dot(board, rest))

def score(board: G.Board, form: Affine) -> Nat:
  Affine{bias, terms} = form
  Nat.add(bias, dot(board, terms))

def scored(form: Maybe<&2, Affine>, board: G.Board) -> Nat:
  match form:
    case None{}: 0n
    case Some{weights}: score(board, weights)

def rate(moves: +List<P.AtlasMove>, +board: G.Board, forms: +List<Affine>) -> +List<Rated>:
  match moves:
    case Nil{}: Nil{}
    case Con{move, rest}:
      +rows = forms
      Rated{move, scored(List.head(&2, Affine, rows), board)} <>
        rate(rest, board, List.tail(&2, Affine, rows))

def first_or_other(first: Rated, other: Rated, keep_first: Bool) -> Rated:
  match keep_first:
    case True{}: first
    case False{}: other

def points(rated: Rated) -> Nat:
  Rated{move, value} = rated
  value

def compare(+first: Rated, +other: Rated) -> Rated:
  first_or_other(first, other, Nat.is_le(points(other), points(first)))

def pick_tail(first: Rated, tail: Maybe<&2, Rated>) -> Rated:
  match tail:
    case None{}: first
    case Some{other}: compare(first, other)

def argmax(rated: +List<Rated>) -> Maybe<&2, Rated>:
  match rated:
    case Nil{}: None{}
    case Con{first, rest}: Some{pick_tail(first, argmax(rest))}

def prefer_forms(forms: +List<Affine>, next: Unit -> +List<Affine>, exact: Bool) -> +List<Affine>:
  match exact:
    case True{}: forms
    case False{}: next(Unit{})

def find_forms(contexts: +List<Context>, +piece: G.Piece, +remaining: U32) -> +List<Affine>:
  match contexts:
    case Nil{}: Nil{}
    case Con{Context{current, mask, forms}, rest}:
      prefer_forms(forms, unit => find_forms(rest, piece, remaining),
        Bool.and(U32.is_eq(G.piece_mask(current), G.piece_mask(piece)), U32.is_eq(mask, remaining)))

def move_from_rank(result: Maybe<&2, Rated>) -> P.AtlasMove:
  match result:
    case None{}: P.AtlasMove{G.R0{}, 10n}
    case Some{Rated{move, points}}: move

def choose(contexts: +List<Context>, turn: G.Turn) -> P.AtlasMove:
  G.Turn{board, +remaining, +piece} = turn
  move_from_rank(argmax(rate(C.actions(piece), board, find_forms(contexts, piece, remaining))))

def keys(cert: Certificate) -> V.Keys():
  Certificate{contexts, support} = cert
  support

def choose_cert(cert: Certificate, turn: G.Turn) -> P.AtlasMove:
  Certificate{contexts, support} = cert
  choose(contexts, turn)

def key_score(cert: Certificate, turn: G.Turn) -> Nat:
  V.score_keys(keys(cert), turn)

def keeps(cert: Certificate, turn: G.Turn) -> Bool:
  +model = cert
  +visible = turn
  Nat.is_le(1n, V.rating(~Certificate, ~key_score, model, 1n, P.play_move(visible, choose_cert(model, visible))))

def closed(+cert: Certificate) -> Bool:
  V.check_keys(~Certificate, ~keeps, cert, keys(cert))

def points_or_zero(rated: Maybe<&2, Rated>) -> Nat:
  match rated:
    case None{}: 0n
    case Some{result}: points(result)

def maximum(rated: +List<Rated>) -> Nat:
  match rated:
    case Nil{}: 0n
    case Con{first, rest}: Nat.max(points(first), maximum(rest))
