import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ./Arithmetic.bend as A
import ./Sprite.bend as Sprite

def sparse_count(+column: Nat, +window: G.Window4, fits: P.FitsWindow(column, window)) ->
  {C.total(G.put_window(column, G.empty(), window)) == C.window_total(window) : Nat}:
  match column window:
    case 0n G.Window4{a, b, c, d}: {==}
    case 1n G.Window4{a, b, c, d}: {==}
    case 2n G.Window4{a, b, c, d}: {==}
    case 3n G.Window4{a, b, c, d}: {==}
    case 4n G.Window4{a, b, c, d}: {==}
    case 5n G.Window4{a, b, c, d}: {==}
    case 6n G.Window4{a, b, c, d}: {==}
    case 7n G.Window4{+a, +b, +c, +d}:
      %Equal.sym(U32, d, 0, fits) : {C.total(G.put_window(7n, G.empty(), G.Window4{a, b, c, _})) == C.window_total(G.Window4{a, b, c, _}) : Nat}
      {==}
    case 8n G.Window4{+a, +b, +c, +d}:
      (ec, ed) = fits
      %Equal.sym(U32, c, 0, ec) : {C.total(G.put_window(8n, G.empty(), G.Window4{a, b, _, d})) == C.window_total(G.Window4{a, b, _, d}) : Nat}
      %Equal.sym(U32, d, 0, ed) : {C.total(G.put_window(8n, G.empty(), G.Window4{a, b, 0, _})) == C.window_total(G.Window4{a, b, 0, _}) : Nat}
      {==}
    case 9n G.Window4{+a, +b, +c, +d}:
      (eb, ec, ed) = fits
      %Equal.sym(U32, b, 0, eb) : {C.total(G.put_window(9n, G.empty(), G.Window4{a, _, c, d})) == C.window_total(G.Window4{a, _, c, d}) : Nat}
      %Equal.sym(U32, c, 0, ec) : {C.total(G.put_window(9n, G.empty(), G.Window4{a, 0, _, d})) == C.window_total(G.Window4{a, 0, _, d}) : Nat}
      %Equal.sym(U32, d, 0, ed) : {C.total(G.put_window(9n, G.empty(), G.Window4{a, 0, 0, _})) == C.window_total(G.Window4{a, 0, 0, _}) : Nat}
      {==}
    case 10n+p G.Window4{+a, +b, +c, +d}:
      (ea, eb, ec, ed) = fits
      %Equal.sym(U32, a, 0, ea) : {C.total(G.put_window(10n+p, G.empty(), G.Window4{_, b, c, d})) == C.window_total(G.Window4{_, b, c, d}) : Nat}
      %Equal.sym(U32, b, 0, eb) : {C.total(G.put_window(10n+p, G.empty(), G.Window4{0, _, c, d})) == C.window_total(G.Window4{0, _, c, d}) : Nat}
      %Equal.sym(U32, c, 0, ec) : {C.total(G.put_window(10n+p, G.empty(), G.Window4{0, 0, _, d})) == C.window_total(G.Window4{0, 0, _, d}) : Nat}
      %Equal.sym(U32, d, 0, ed) : {C.total(G.put_window(10n+p, G.empty(), G.Window4{0, 0, 0, _})) == C.window_total(G.Window4{0, 0, 0, _}) : Nat}
      {==}

def fits1(+column: Nat, +a: U32, valid: {Nat.is_le(column, 9n) == True{} : Bool}) -> P.FitsWindow(column, G.Window4{a, 0, 0, 0}):
  match column:
    case 0n: Unit{}
    case 1n: Unit{}
    case 2n: Unit{}
    case 3n: Unit{}
    case 4n: Unit{}
    case 5n: Unit{}
    case 6n: Unit{}
    case 7n: {==}
    case 8n: ({==}, {==})
    case 9n: ({==}, {==}, {==})
    case 10n+p: Empty.absurd(P.FitsWindow(10n+p, G.Window4{a, 0, 0, 0}), A.false_true(valid))

def fits2(+column: Nat, +a: U32, +b: U32, valid: {Nat.is_le(column, 8n) == True{} : Bool}) -> P.FitsWindow(column, G.Window4{a, b, 0, 0}):
  match column:
    case 0n: Unit{}
    case 1n: Unit{}
    case 2n: Unit{}
    case 3n: Unit{}
    case 4n: Unit{}
    case 5n: Unit{}
    case 6n: Unit{}
    case 7n: {==}
    case 8n: ({==}, {==})
    case 9n+p: Empty.absurd(P.FitsWindow(9n+p, G.Window4{a, b, 0, 0}), A.false_true(valid))

def fits3(+column: Nat, +a: U32, +b: U32, +c: U32, valid: {Nat.is_le(column, 7n) == True{} : Bool}) -> P.FitsWindow(column, G.Window4{a, b, c, 0}):
  match column:
    case 0n: Unit{}
    case 1n: Unit{}
    case 2n: Unit{}
    case 3n: Unit{}
    case 4n: Unit{}
    case 5n: Unit{}
    case 6n: Unit{}
    case 7n: {==}
    case 8n+p: Empty.absurd(P.FitsWindow(8n+p, G.Window4{a, b, c, 0}), A.false_true(valid))

def fits4(+column: Nat, +a: U32, +b: U32, +c: U32, +d: U32, valid: {Nat.is_le(column, 6n) == True{} : Bool}) -> P.FitsWindow(column, G.Window4{a, b, c, d}):
  match column:
    case 0n: Unit{}
    case 1n: Unit{}
    case 2n: Unit{}
    case 3n: Unit{}
    case 4n: Unit{}
    case 5n: Unit{}
    case 6n: Unit{}
    case 7n+p: Empty.absurd(P.FitsWindow(7n+p, G.Window4{a, b, c, d}), A.false_true(valid))

def canonical_fit(+piece: G.Piece, +rotation: G.Rotation, +column: Nat, +shift: Nat,
  valid: {Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(piece, rotation)))) == True{} : Bool}) ->
  P.FitsWindow(column, P.sprite_window(G.shape(piece, rotation), shift)):
  match piece rotation:
    case G.O{} _:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), 0, _})
      fits2(column, U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), valid)
    case G.I{} G.R0{}:
      fits4(column, U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), valid)
    case G.I{} G.R90{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1111()), shift), _, U32.shrn(0, shift), U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1111()), shift), 0, _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1111()), shift), 0, 0, _})
      fits1(column, U32.shrn(G.packed_cells(G.col_1111()), shift), valid)
    case G.I{} G.R180{}:
      fits4(column, U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), valid)
    case G.I{} G.R270{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1111()), shift), _, U32.shrn(0, shift), U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1111()), shift), 0, _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1111()), shift), 0, 0, _})
      fits1(column, U32.shrn(G.packed_cells(G.col_1111()), shift), valid)
    case G.S{} G.R0{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), _})
      fits3(column, U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), valid)
    case G.S{} G.R90{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0110()), shift), _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0110()), shift), 0, _})
      fits2(column, U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0110()), shift), valid)
    case G.S{} G.R180{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), _})
      fits3(column, U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), valid)
    case G.S{} G.R270{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0110()), shift), _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0110()), shift), 0, _})
      fits2(column, U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0110()), shift), valid)
    case G.Z{} G.R0{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), _})
      fits3(column, U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), valid)
    case G.Z{} G.R90{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_0110()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_0110()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), 0, _})
      fits2(column, U32.shrn(G.packed_cells(G.col_0110()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), valid)
    case G.Z{} G.R180{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), _})
      fits3(column, U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), valid)
    case G.Z{} G.R270{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_0110()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_0110()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), 0, _})
      fits2(column, U32.shrn(G.packed_cells(G.col_0110()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), valid)
    case G.T{} G.R0{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), _})
      fits3(column, U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), valid)
    case G.T{} G.R90{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_1110()), shift), _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_1110()), shift), 0, _})
      fits2(column, U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_1110()), shift), valid)
    case G.T{} G.R180{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), _})
      fits3(column, U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), valid)
    case G.T{} G.R270{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1110()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1110()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), 0, _})
      fits2(column, U32.shrn(G.packed_cells(G.col_1110()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), valid)
    case G.L{} G.R0{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), _})
      fits3(column, U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), valid)
    case G.L{} G.R90{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1110()), shift), U32.shrn(G.packed_cells(G.col_0010()), shift), _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1110()), shift), U32.shrn(G.packed_cells(G.col_0010()), shift), 0, _})
      fits2(column, U32.shrn(G.packed_cells(G.col_1110()), shift), U32.shrn(G.packed_cells(G.col_0010()), shift), valid)
    case G.L{} G.R180{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), _})
      fits3(column, U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), valid)
    case G.L{} G.R270{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1110()), shift), _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1110()), shift), 0, _})
      fits2(column, U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1110()), shift), valid)
    case G.J{} G.R0{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), _})
      fits3(column, U32.shrn(G.packed_cells(G.col_1100()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), U32.shrn(G.packed_cells(G.col_0100()), shift), valid)
    case G.J{} G.R90{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_0010()), shift), U32.shrn(G.packed_cells(G.col_1110()), shift), _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_0010()), shift), U32.shrn(G.packed_cells(G.col_1110()), shift), 0, _})
      fits2(column, U32.shrn(G.packed_cells(G.col_0010()), shift), U32.shrn(G.packed_cells(G.col_1110()), shift), valid)
    case G.J{} G.R180{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), _})
      fits3(column, U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), U32.shrn(G.packed_cells(G.col_1100()), shift), valid)
    case G.J{} G.R270{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1110()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), _, U32.shrn(0, shift)})
      %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : P.FitsWindow(column, G.Window4{U32.shrn(G.packed_cells(G.col_1110()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), 0, _})
      fits2(column, U32.shrn(G.packed_cells(G.col_1110()), shift), U32.shrn(G.packed_cells(G.col_1000()), shift), valid)

def actual(+window: G.Window4, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  valid: {Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(piece, rotation)))) == True{} : Bool}) ->
  {C.total(P.sprite_board(G.shape(piece, rotation), column, P.landing_shift(window, G.shape(piece, rotation)))) == 4n : Nat}:
  %Equal.sym(Nat, C.total(P.sprite_board(G.shape(piece, rotation), column, P.landing_shift(window, G.shape(piece, rotation)))),
    C.window_total(P.sprite_window(G.shape(piece, rotation), P.landing_shift(window, G.shape(piece, rotation)))),
    sparse_count(column, P.sprite_window(G.shape(piece, rotation), P.landing_shift(window, G.shape(piece, rotation))),
      canonical_fit(piece, rotation, column, P.landing_shift(window, G.shape(piece, rotation)), valid))) : {_ == 4n : Nat}
  Sprite.actual(window, piece, rotation)
