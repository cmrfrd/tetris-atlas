import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Reflection.bend as Reflection
import ../Tetris/Placement.bend as Placement
import ./Arithmetic.bend as Arithmetic
import ./Merge.bend as Merge
import ./Sprite.bend as Sprite
import ./Reflection.bend as ReflectionProof

def min_comm(+a: Nat, +b: Nat) -> {Nat.min(a, b) == Nat.min(b, a) : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+q: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+q:
      Equal.cong(Nat, Nat, n => 1n+n, Nat.min(p, q), Nat.min(q, p), min_comm(p, q))

def min_assoc(+a: Nat, +b: Nat, +c: Nat) ->
  {Nat.min(Nat.min(a, b), c) == Nat.min(a, Nat.min(b, c)) : Nat}:
  match a b c:
    case 0n _ _: {==}
    case 1n+p 0n _: {==}
    case 1n+p 1n+q 0n:
      Equal.trans(Nat, Nat.min(Nat.min(1n+p, 1n+q), 0n), 0n, Nat.min(1n+p, Nat.min(1n+q, 0n)),
        {==}, {==})
    case 1n+p 1n+q 1n+r:
      Equal.cong(Nat, Nat, n => 1n+n, Nat.min(Nat.min(p, q), r), Nat.min(p, Nat.min(q, r)), min_assoc(p, q, r))

def min_middle(+a: Nat, +b: Nat, +c: Nat) ->
  {Nat.min(Nat.min(a, b), c) == Nat.min(Nat.min(c, b), a) : Nat}:
  %Equal.sym(Nat, Nat.min(Nat.min(c, b), a), Nat.min(c, Nat.min(b, a)), min_assoc(c, b, a)) :
    {Nat.min(Nat.min(a, b), c) == _ : Nat}
  %min_comm(a, b) : {Nat.min(Nat.min(a, b), c) == Nat.min(c, _) : Nat}
  min_comm(Nat.min(a, b), c)

def min_exchange(+a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {Nat.min(Nat.min(a, b), Nat.min(c, d))
    == Nat.min(Nat.min(c, b), Nat.min(a, d)) : Nat}:
  %min_assoc(Nat.min(a, b), c, d) :
    {_ == Nat.min(Nat.min(c, b), Nat.min(a, d)) : Nat}
  %min_assoc(Nat.min(c, b), a, d) :
    {Nat.min(Nat.min(Nat.min(a, b), c), d) == _ : Nat}
  Equal.cong(Nat, Nat, n => Nat.min(n, d), Nat.min(Nat.min(a, b), c), Nat.min(Nat.min(c, b), a),
    min_middle(a, b, c))

def min_reverse(+a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {Nat.min(Nat.min(a, b), Nat.min(c, d))
    == Nat.min(Nat.min(d, c), Nat.min(b, a)) : Nat}:
  %min_comm(c, d) : {Nat.min(Nat.min(a, b), Nat.min(c, d)) == Nat.min(_, Nat.min(b, a)) : Nat}
  %min_comm(a, b) : {Nat.min(Nat.min(a, b), Nat.min(c, d)) == Nat.min(Nat.min(c, d), _) : Nat}
  min_comm(Nat.min(a, b), Nat.min(c, d))

def Fits(+shape: Game.Shape, +x: Nat) -> Data:
  {Nat.is_le(x, Nat.sub(10n, Placement.shape_width(shape))) == True{} : Bool}

def ShiftMirror(+board: Game.Board, +shape: Game.Shape, +x: Nat) -> Type:
  {Placement.landing_shift(Game.read_window(x, board), shape) ==
    Placement.landing_shift(
      Game.read_window(Reflection.column(Placement.shape_width(shape), x), Reflection.board(board)),
      Reflection.shape(shape)) : Nat}

def SpriteMirror(+shape: Game.Shape, +x: Nat, +shift: Nat) -> Type:
  {Reflection.board(Placement.sprite_board(shape, x, shift)) ==
    Placement.sprite_board(Reflection.shape(shape), Reflection.column(Placement.shape_width(shape), x), shift) : Game.Board}

def shifted(word: U32, shift: Nat) -> U32:
  U32.shrn(Game.packed_cells(word), shift)

def sprite_columns_1(+p: U32, +x: Nat, valid: {Nat.is_le(x, 9n) == True{} : Bool}) ->
  {Reflection.board(Game.put_window(x, Game.empty(), Game.Window4{p, 0, 0, 0})) ==
    Game.put_window(Reflection.column(1n, x), Game.empty(), Game.Window4{p, 0, 0, 0}) : Game.Board}:
  match x:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n+outside:
      Empty.absurd({
        Reflection.board(Game.put_window(10n+outside, Game.empty(), Game.Window4{p, 0, 0, 0})) ==
        Game.put_window(Reflection.column(1n, 10n+outside), Game.empty(), Game.Window4{p, 0, 0, 0}) : Game.Board},
        Arithmetic.false_true(valid))

def sprite_1(+p: U32, +x: Nat, +shift: Nat, valid: Fits(Game.Shape{p, 0, 0, 0, 1n}, x)) ->
  SpriteMirror(Game.Shape{p, 0, 0, 0, 1n}, x, shift):
  %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) :
    {Reflection.board(Game.put_window(x, Game.empty(), Game.Window4{shifted(p, shift), _, _, _})) ==
      Game.put_window(Reflection.column(1n, x), Game.empty(), Game.Window4{shifted(p, shift), _, _, _}) : Game.Board}
  sprite_columns_1(shifted(p, shift), x, valid)

def shift_1(+board: Game.Board, +p: U32, +x: Nat, valid: Fits(Game.Shape{p, 0, 0, 0, 1n}, x)) ->
  ShiftMirror(board, Game.Shape{p, 0, 0, 0, 1n}, x):
  match board:
    case Game.Board{a, b, c, d, e, f, g, h, i, j}:
      match x:
        case 0n: {==}
        case 1n: {==}
        case 2n: {==}
        case 3n: {==}
        case 4n: {==}
        case 5n: {==}
        case 6n: {==}
        case 7n: {==}
        case 8n: {==}
        case 9n: {==}
        case 10n+outside:
          Empty.absurd(ShiftMirror(Game.Board{a, b, c, d, e, f, g, h, i, j}, Game.Shape{p, 0, 0, 0, 1n}, 10n+outside), Arithmetic.false_true(valid))

def sprite_columns_2(+p: U32, +q: U32, +x: Nat, valid: {Nat.is_le(x, 8n) == True{} : Bool}) ->
  {Reflection.board(Game.put_window(x, Game.empty(), Game.Window4{p, q, 0, 0})) ==
    Game.put_window(Reflection.column(2n, x), Game.empty(), Game.Window4{q, p, 0, 0}) : Game.Board}:
  match x:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n+outside:
      Empty.absurd({
        Reflection.board(Game.put_window(9n+outside, Game.empty(), Game.Window4{p, q, 0, 0})) ==
        Game.put_window(Reflection.column(2n, 9n+outside), Game.empty(), Game.Window4{q, p, 0, 0}) : Game.Board},
        Arithmetic.false_true(valid))

def sprite_2(+p: U32, +q: U32, +x: Nat, +shift: Nat, valid: Fits(Game.Shape{p, q, 0, 0, 2n}, x)) ->
  SpriteMirror(Game.Shape{p, q, 0, 0, 2n}, x, shift):
  %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) :
    {Reflection.board(Game.put_window(x, Game.empty(), Game.Window4{shifted(p, shift), shifted(q, shift), _, _})) ==
      Game.put_window(Reflection.column(2n, x), Game.empty(), Game.Window4{shifted(q, shift), shifted(p, shift), _, _}) : Game.Board}
  sprite_columns_2(shifted(p, shift), shifted(q, shift), x, valid)

def shift_2(+board: Game.Board, +p: U32, +q: U32, +x: Nat, valid: Fits(Game.Shape{p, q, 0, 0, 2n}, x)) ->
  ShiftMirror(board, Game.Shape{p, q, 0, 0, 2n}, x):
  match board:
    case Game.Board{a, b, c, d, e, f, g, h, i, j}:
      match x:
        case 0n: Equal.cong(Nat, Nat, n => Nat.min(n, 32n), Nat.min(Game.distance(p, a), Game.distance(q, b)), Nat.min(Game.distance(q, b), Game.distance(p, a)), min_comm(Game.distance(p, a), Game.distance(q, b)))
        case 1n: Equal.cong(Nat, Nat, n => Nat.min(n, 32n), Nat.min(Game.distance(p, b), Game.distance(q, c)), Nat.min(Game.distance(q, c), Game.distance(p, b)), min_comm(Game.distance(p, b), Game.distance(q, c)))
        case 2n: Equal.cong(Nat, Nat, n => Nat.min(n, 32n), Nat.min(Game.distance(p, c), Game.distance(q, d)), Nat.min(Game.distance(q, d), Game.distance(p, c)), min_comm(Game.distance(p, c), Game.distance(q, d)))
        case 3n: Equal.cong(Nat, Nat, n => Nat.min(n, 32n), Nat.min(Game.distance(p, d), Game.distance(q, e)), Nat.min(Game.distance(q, e), Game.distance(p, d)), min_comm(Game.distance(p, d), Game.distance(q, e)))
        case 4n: Equal.cong(Nat, Nat, n => Nat.min(n, 32n), Nat.min(Game.distance(p, e), Game.distance(q, f)), Nat.min(Game.distance(q, f), Game.distance(p, e)), min_comm(Game.distance(p, e), Game.distance(q, f)))
        case 5n: Equal.cong(Nat, Nat, n => Nat.min(n, 32n), Nat.min(Game.distance(p, f), Game.distance(q, g)), Nat.min(Game.distance(q, g), Game.distance(p, f)), min_comm(Game.distance(p, f), Game.distance(q, g)))
        case 6n: Equal.cong(Nat, Nat, n => Nat.min(n, 32n), Nat.min(Game.distance(p, g), Game.distance(q, h)), Nat.min(Game.distance(q, h), Game.distance(p, g)), min_comm(Game.distance(p, g), Game.distance(q, h)))
        case 7n: Equal.cong(Nat, Nat, n => Nat.min(n, 32n), Nat.min(Game.distance(p, h), Game.distance(q, i)), Nat.min(Game.distance(q, i), Game.distance(p, h)), min_comm(Game.distance(p, h), Game.distance(q, i)))
        case 8n: Equal.cong(Nat, Nat, n => Nat.min(n, 32n), Nat.min(Game.distance(p, i), Game.distance(q, j)), Nat.min(Game.distance(q, j), Game.distance(p, i)), min_comm(Game.distance(p, i), Game.distance(q, j)))
        case 9n+outside:
          Empty.absurd(ShiftMirror(Game.Board{a, b, c, d, e, f, g, h, i, j}, Game.Shape{p, q, 0, 0, 2n}, 9n+outside), Arithmetic.false_true(valid))

def sprite_columns_3(+p: U32, +q: U32, +r: U32, +x: Nat, valid: {Nat.is_le(x, 7n) == True{} : Bool}) ->
  {Reflection.board(Game.put_window(x, Game.empty(), Game.Window4{p, q, r, 0})) ==
    Game.put_window(Reflection.column(3n, x), Game.empty(), Game.Window4{r, q, p, 0}) : Game.Board}:
  match x:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n+outside:
      Empty.absurd({
        Reflection.board(Game.put_window(8n+outside, Game.empty(), Game.Window4{p, q, r, 0})) ==
        Game.put_window(Reflection.column(3n, 8n+outside), Game.empty(), Game.Window4{r, q, p, 0}) : Game.Board},
        Arithmetic.false_true(valid))

def sprite_3(+p: U32, +q: U32, +r: U32, +x: Nat, +shift: Nat, valid: Fits(Game.Shape{p, q, r, 0, 3n}, x)) ->
  SpriteMirror(Game.Shape{p, q, r, 0, 3n}, x, shift):
  %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) :
    {Reflection.board(Game.put_window(x, Game.empty(), Game.Window4{shifted(p, shift), shifted(q, shift), shifted(r, shift), _})) ==
      Game.put_window(Reflection.column(3n, x), Game.empty(), Game.Window4{shifted(r, shift), shifted(q, shift), shifted(p, shift), _}) : Game.Board}
  sprite_columns_3(shifted(p, shift), shifted(q, shift), shifted(r, shift), x, valid)

def shift_3(+board: Game.Board, +p: U32, +q: U32, +r: U32, +x: Nat, valid: Fits(Game.Shape{p, q, r, 0, 3n}, x)) ->
  ShiftMirror(board, Game.Shape{p, q, r, 0, 3n}, x):
  match board:
    case Game.Board{a, b, c, d, e, f, g, h, i, j}:
      match x:
        case 0n: min_exchange(Game.distance(p, a), Game.distance(q, b), Game.distance(r, c), 32n)
        case 1n: min_exchange(Game.distance(p, b), Game.distance(q, c), Game.distance(r, d), 32n)
        case 2n: min_exchange(Game.distance(p, c), Game.distance(q, d), Game.distance(r, e), 32n)
        case 3n: min_exchange(Game.distance(p, d), Game.distance(q, e), Game.distance(r, f), 32n)
        case 4n: min_exchange(Game.distance(p, e), Game.distance(q, f), Game.distance(r, g), 32n)
        case 5n: min_exchange(Game.distance(p, f), Game.distance(q, g), Game.distance(r, h), 32n)
        case 6n: min_exchange(Game.distance(p, g), Game.distance(q, h), Game.distance(r, i), 32n)
        case 7n: min_exchange(Game.distance(p, h), Game.distance(q, i), Game.distance(r, j), 32n)
        case 8n+outside:
          Empty.absurd(ShiftMirror(Game.Board{a, b, c, d, e, f, g, h, i, j}, Game.Shape{p, q, r, 0, 3n}, 8n+outside), Arithmetic.false_true(valid))

def sprite_columns_4(+p: U32, +q: U32, +r: U32, +s: U32, +x: Nat, valid: {Nat.is_le(x, 6n) == True{} : Bool}) ->
  {Reflection.board(Game.put_window(x, Game.empty(), Game.Window4{p, q, r, s})) ==
    Game.put_window(Reflection.column(4n, x), Game.empty(), Game.Window4{s, r, q, p}) : Game.Board}:
  match x:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n+outside:
      Empty.absurd({
        Reflection.board(Game.put_window(7n+outside, Game.empty(), Game.Window4{p, q, r, s})) ==
        Game.put_window(Reflection.column(4n, 7n+outside), Game.empty(), Game.Window4{s, r, q, p}) : Game.Board},
        Arithmetic.false_true(valid))

def sprite_4(+p: U32, +q: U32, +r: U32, +s: U32, +x: Nat, +shift: Nat, valid: Fits(Game.Shape{p, q, r, s, 4n}, x)) ->
  SpriteMirror(Game.Shape{p, q, r, s, 4n}, x, shift):
  sprite_columns_4(shifted(p, shift), shifted(q, shift), shifted(r, shift), shifted(s, shift), x, valid)

def shift_4(+board: Game.Board, +p: U32, +q: U32, +r: U32, +s: U32, +x: Nat, valid: Fits(Game.Shape{p, q, r, s, 4n}, x)) ->
  ShiftMirror(board, Game.Shape{p, q, r, s, 4n}, x):
  match board:
    case Game.Board{a, b, c, d, e, f, g, h, i, j}:
      match x:
        case 0n: min_reverse(Game.distance(p, a), Game.distance(q, b), Game.distance(r, c), Game.distance(s, d))
        case 1n: min_reverse(Game.distance(p, b), Game.distance(q, c), Game.distance(r, d), Game.distance(s, e))
        case 2n: min_reverse(Game.distance(p, c), Game.distance(q, d), Game.distance(r, e), Game.distance(s, f))
        case 3n: min_reverse(Game.distance(p, d), Game.distance(q, e), Game.distance(r, f), Game.distance(s, g))
        case 4n: min_reverse(Game.distance(p, e), Game.distance(q, f), Game.distance(r, g), Game.distance(s, h))
        case 5n: min_reverse(Game.distance(p, f), Game.distance(q, g), Game.distance(r, h), Game.distance(s, i))
        case 6n: min_reverse(Game.distance(p, g), Game.distance(q, h), Game.distance(r, i), Game.distance(s, j))
        case 7n+outside:
          Empty.absurd(ShiftMirror(Game.Board{a, b, c, d, e, f, g, h, i, j}, Game.Shape{p, q, r, s, 4n}, 7n+outside), Arithmetic.false_true(valid))

def reflect_union(left: Game.Board, right: Game.Board) ->
  {Reflection.board(Placement.or_board(left, right)) ==
    Placement.or_board(Reflection.board(left), Reflection.board(right)) : Game.Board}:
  match left right:
    case Game.Board{a, b, c, d, e, f, g, h, i, j} Game.Board{p, q, r, s, t, u, v, w, x, y}: {==}

def MergeMirror(+board: Game.Board, +shape: Game.Shape, +x: Nat) -> Type:
  {Reflection.board(Game.merge(board, shape, x)) ==
    Game.merge(Reflection.board(board), Reflection.shape(shape),
      Reflection.column(Placement.shape_width(shape), x)) : Game.Board}

def merge_aligned(+board: Game.Board, +shape: Game.Shape, +x: Nat,
  equal_shift: ShiftMirror(board, shape, x),
  equal_sprite: SpriteMirror(shape, x, Placement.landing_shift(Game.read_window(x, board), shape))) ->
  MergeMirror(board, shape, x):
  +mirrored = Reflection.board(board)
  +other = Reflection.shape(shape)
  +right = Reflection.column(Placement.shape_width(shape), x)
  +shift = Placement.landing_shift(Game.read_window(x, board), shape)
  +other_shift = Placement.landing_shift(Game.read_window(right, mirrored), other)
  +sprite = Placement.sprite_board(shape, x, shift)
  %Equal.sym(Game.Board, Game.merge(board, shape, x), Placement.or_board(board, sprite), Merge.actual(board, shape, x)) :
    {Reflection.board(_) == Game.merge(mirrored, other, right) : Game.Board}
  %Equal.sym(Game.Board, Game.merge(mirrored, other, right),
    Placement.or_board(mirrored, Placement.sprite_board(other, right, other_shift)), Merge.actual(mirrored, other, right)) :
    {Reflection.board(Placement.or_board(board, sprite)) == _ : Game.Board}
  %Equal.sym(Game.Board, Reflection.board(Placement.or_board(board, sprite)),
    Placement.or_board(mirrored, Reflection.board(sprite)), reflect_union(board, sprite)) :
    {_ == Placement.or_board(mirrored, Placement.sprite_board(other, right, other_shift)) : Game.Board}
  %Equal.sym(Game.Board, Reflection.board(sprite), Placement.sprite_board(other, right, shift), equal_sprite) :
    {Placement.or_board(mirrored, _) == Placement.or_board(mirrored, Placement.sprite_board(other, right, other_shift)) : Game.Board}
  %equal_shift :
    {Placement.or_board(mirrored, Placement.sprite_board(other, right, shift)) ==
      Placement.or_board(mirrored, Placement.sprite_board(other, right, _)) : Game.Board}
  {==}

def merge_1(+board: Game.Board, +p: U32, +x: Nat, +valid: Fits(Game.Shape{p, 0, 0, 0, 1n}, x)) ->
  MergeMirror(board, Game.Shape{p, 0, 0, 0, 1n}, x):
  +shift = Placement.landing_shift(Game.read_window(x, board), Game.Shape{p, 0, 0, 0, 1n})
  merge_aligned(board, Game.Shape{p, 0, 0, 0, 1n}, x, shift_1(board, p, x, valid), sprite_1(p, x, shift, valid))

def merge_2(+board: Game.Board, +p: U32, +q: U32, +x: Nat, +valid: Fits(Game.Shape{p, q, 0, 0, 2n}, x)) ->
  MergeMirror(board, Game.Shape{p, q, 0, 0, 2n}, x):
  +shift = Placement.landing_shift(Game.read_window(x, board), Game.Shape{p, q, 0, 0, 2n})
  merge_aligned(board, Game.Shape{p, q, 0, 0, 2n}, x, shift_2(board, p, q, x, valid), sprite_2(p, q, x, shift, valid))

def merge_3(+board: Game.Board, +p: U32, +q: U32, +r: U32, +x: Nat, +valid: Fits(Game.Shape{p, q, r, 0, 3n}, x)) ->
  MergeMirror(board, Game.Shape{p, q, r, 0, 3n}, x):
  +shift = Placement.landing_shift(Game.read_window(x, board), Game.Shape{p, q, r, 0, 3n})
  merge_aligned(board, Game.Shape{p, q, r, 0, 3n}, x, shift_3(board, p, q, r, x, valid), sprite_3(p, q, r, x, shift, valid))

def merge_4(+board: Game.Board, +p: U32, +q: U32, +r: U32, +s: U32, +x: Nat, +valid: Fits(Game.Shape{p, q, r, s, 4n}, x)) ->
  MergeMirror(board, Game.Shape{p, q, r, s, 4n}, x):
  +shift = Placement.landing_shift(Game.read_window(x, board), Game.Shape{p, q, r, s, 4n})
  merge_aligned(board, Game.Shape{p, q, r, s, 4n}, x, shift_4(board, p, q, r, s, x, valid), sprite_4(p, q, r, s, x, shift, valid))

def canonical(+board: Game.Board, +piece: Game.Piece, +rotation: Game.Rotation, +x: Nat,
  valid: Fits(Game.shape(piece, rotation), x)) -> MergeMirror(board, Game.shape(piece, rotation), x):
  match piece rotation:
    case Game.O{} Game.R0{}: merge_2(board, Game.col_1100(), Game.col_1100(), x, valid)
    case Game.O{} Game.R90{}: merge_2(board, Game.col_1100(), Game.col_1100(), x, valid)
    case Game.O{} Game.R180{}: merge_2(board, Game.col_1100(), Game.col_1100(), x, valid)
    case Game.O{} Game.R270{}: merge_2(board, Game.col_1100(), Game.col_1100(), x, valid)
    case Game.I{} Game.R0{}: merge_4(board, Game.col_1000(), Game.col_1000(), Game.col_1000(), Game.col_1000(), x, valid)
    case Game.I{} Game.R90{}: merge_1(board, Game.col_1111(), x, valid)
    case Game.I{} Game.R180{}: merge_4(board, Game.col_1000(), Game.col_1000(), Game.col_1000(), Game.col_1000(), x, valid)
    case Game.I{} Game.R270{}: merge_1(board, Game.col_1111(), x, valid)
    case Game.S{} Game.R0{}: merge_3(board, Game.col_0100(), Game.col_1100(), Game.col_1000(), x, valid)
    case Game.S{} Game.R90{}: merge_2(board, Game.col_1100(), Game.col_0110(), x, valid)
    case Game.S{} Game.R180{}: merge_3(board, Game.col_0100(), Game.col_1100(), Game.col_1000(), x, valid)
    case Game.S{} Game.R270{}: merge_2(board, Game.col_1100(), Game.col_0110(), x, valid)
    case Game.Z{} Game.R0{}: merge_3(board, Game.col_1000(), Game.col_1100(), Game.col_0100(), x, valid)
    case Game.Z{} Game.R90{}: merge_2(board, Game.col_0110(), Game.col_1100(), x, valid)
    case Game.Z{} Game.R180{}: merge_3(board, Game.col_1000(), Game.col_1100(), Game.col_0100(), x, valid)
    case Game.Z{} Game.R270{}: merge_2(board, Game.col_0110(), Game.col_1100(), x, valid)
    case Game.T{} Game.R0{}: merge_3(board, Game.col_1000(), Game.col_1100(), Game.col_1000(), x, valid)
    case Game.T{} Game.R90{}: merge_2(board, Game.col_0100(), Game.col_1110(), x, valid)
    case Game.T{} Game.R180{}: merge_3(board, Game.col_0100(), Game.col_1100(), Game.col_0100(), x, valid)
    case Game.T{} Game.R270{}: merge_2(board, Game.col_1110(), Game.col_0100(), x, valid)
    case Game.L{} Game.R0{}: merge_3(board, Game.col_0100(), Game.col_0100(), Game.col_1100(), x, valid)
    case Game.L{} Game.R90{}: merge_2(board, Game.col_1110(), Game.col_0010(), x, valid)
    case Game.L{} Game.R180{}: merge_3(board, Game.col_1100(), Game.col_1000(), Game.col_1000(), x, valid)
    case Game.L{} Game.R270{}: merge_2(board, Game.col_1000(), Game.col_1110(), x, valid)
    case Game.J{} Game.R0{}: merge_3(board, Game.col_1100(), Game.col_0100(), Game.col_0100(), x, valid)
    case Game.J{} Game.R90{}: merge_2(board, Game.col_0010(), Game.col_1110(), x, valid)
    case Game.J{} Game.R180{}: merge_3(board, Game.col_1000(), Game.col_1000(), Game.col_1100(), x, valid)
    case Game.J{} Game.R270{}: merge_2(board, Game.col_1110(), Game.col_1000(), x, valid)

def legal_play(+board: Game.Board, +remaining: U32, +shape: Game.Shape, +x: Nat, valid: Fits(shape, x)) ->
  {Game.play_shape(board, remaining, shape, x) == Game.play_if(board, remaining, shape, x, True{}) : Game.Outcome}:
  match shape:
    case Game.Shape{a, b, c, d, width}:
      %Equal.sym(Bool, Nat.is_le(x, Nat.sub(10n, width)), True{}, valid) :
        {Game.play_if(board, remaining, Game.Shape{a, b, c, d, width}, x, _) ==
          Game.play_if(board, remaining, Game.Shape{a, b, c, d, width}, x, True{}) : Game.Outcome}
      {==}

def finish_flag(+board: Game.Board, remaining: U32, count: Nat, lost: Bool) ->
  {Reflection.placement_outcome(Game.finish_if(board, remaining, count, lost)) ==
    Game.finish_if(Reflection.board(board), remaining, count, lost) : Game.Outcome}:
  match lost:
    case False{}: {==}
    case True{}: {==}

def finish(+remaining: U32, result: Game.Board & Nat) ->
  {Reflection.placement_outcome(Game.finish(remaining, result)) ==
    Game.finish(remaining, Reflection.cleared(result)) : Game.Outcome}:
  match result:
    case (+board, +count):
      %ReflectionProof.loss(board) :
        {Reflection.placement_outcome(Game.finish_if(board, remaining, count, Game.is_lost(board))) ==
          Game.finish_if(Reflection.board(board), remaining, count, _) : Game.Outcome}
      finish_flag(board, remaining, count, Game.is_lost(board))

def clearing(+board: Game.Board) -> Game.Board & Nat:
  +mask = Game.full_rows(board)
  Game.clear(4n, mask, board, 0n, U32.is_zero(mask))

def drop_after_merge(+board: Game.Board, +remaining: U32) ->
  {Reflection.placement_outcome(Game.finish(remaining, clearing(board))) ==
    Game.finish(remaining, clearing(Reflection.board(board))) : Game.Outcome}:
  %Equal.sym(Game.Outcome, Reflection.placement_outcome(Game.finish(remaining, clearing(board))),
    Game.finish(remaining, Reflection.cleared(clearing(board))), finish(remaining, clearing(board))) :
    {_ == Game.finish(remaining, clearing(Reflection.board(board))) : Game.Outcome}
  Equal.cong(Game.Board & Nat, Game.Outcome, value => Game.finish(remaining, value),
    Reflection.cleared(clearing(board)), clearing(Reflection.board(board)), ReflectionProof.clear_full(4n, board))

def mirror_fits(+shape: Game.Shape, +x: Nat) ->
  Fits(Reflection.shape(shape), Reflection.column(Placement.shape_width(shape), x)):
  match shape:
    case Game.Shape{a, b, c, d, 1n}: Arithmetic.sub_le(9n, x)
    case Game.Shape{a, b, c, d, 2n}: Arithmetic.sub_le(8n, x)
    case Game.Shape{a, b, c, d, 3n}: Arithmetic.sub_le(7n, x)
    case Game.Shape{a, b, c, d, 4n}: Arithmetic.sub_le(6n, x)
    case Game.Shape{a, b, c, d, 0n}: Arithmetic.sub_le(10n, x)
    case Game.Shape{a, b, c, d, 5n+rest}: Arithmetic.sub_le(Nat.sub(10n, 5n+rest), x)

def play(+board: Game.Board, +remaining: U32, +piece: Game.Piece, +rotation: Game.Rotation, +x: Nat,
  +valid: Fits(Game.shape(piece, rotation), x)) ->
  {Reflection.placement_outcome(Game.play(Game.Turn{board, remaining, piece}, rotation, x)) ==
    Game.play(Game.Turn{Reflection.board(board), remaining, Reflection.piece(piece)},
      Reflection.rotation(piece, rotation), Reflection.column(Placement.shape_width(Game.shape(piece, rotation)), x)) : Game.Outcome}:
  +shape = Game.shape(piece, rotation)
  +mirrored = Reflection.board(board)
  +other = Reflection.shape(shape)
  +right = Reflection.column(Placement.shape_width(shape), x)
  %ReflectionProof.shape(piece, rotation) :
    {Reflection.placement_outcome(Game.play_shape(board, remaining, shape, x)) ==
      Game.play_shape(mirrored, remaining, _, right) : Game.Outcome}
  %Equal.sym(Game.Outcome, Game.play_shape(board, remaining, shape, x), Game.play_if(board, remaining, shape, x, True{}),
    legal_play(board, remaining, shape, x, valid)) :
    {Reflection.placement_outcome(_) == Game.play_shape(mirrored, remaining, other, right) : Game.Outcome}
  %Equal.sym(Game.Outcome, Game.play_shape(mirrored, remaining, other, right), Game.play_if(mirrored, remaining, other, right, True{}),
    legal_play(mirrored, remaining, other, right, mirror_fits(shape, x))) :
    {Reflection.placement_outcome(Game.play_if(board, remaining, shape, x, True{})) == _ : Game.Outcome}
  %canonical(board, piece, rotation, x, valid) :
    {Reflection.placement_outcome(Game.finish(remaining, clearing(Game.merge(board, shape, x)))) ==
      Game.finish(remaining, clearing(_)) : Game.Outcome}
  drop_after_merge(Game.merge(board, shape, x), remaining)
