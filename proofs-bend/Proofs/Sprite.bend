import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ./Arithmetic.bend as A
import ./Shift.bend as Shift

def zero_shift(n: Nat) -> {U32.shrn(0, n) == 0 : U32}:
  match n:
    case 0n: {==}
    case 1n+p:
      %zero_shift(p) : {U32.shr(U32.shrn(0, p)) == U32.shr(_) : U32}
      {==}

def zero_count(+shift: Nat) -> {C.column_count(U32.shrn(0, shift)) == 0n : Nat}:
  %Equal.sym(U32, U32.shrn(0, shift), 0, zero_shift(shift)) : {C.column_count(_) == 0n : Nat}
  {==}

def cells_1000(+shift: Nat, valid: {Nat.is_le(shift, 31n) == True{} : Bool}) -> {C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)) == 1n : Nat}:
  match shift:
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
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n: {==}
    case 31n: {==}
    case 32n+p:
      Empty.absurd({C.column_count(U32.shrn(G.packed_cells(G.col_1000()), 32n+p)) == 1n : Nat}, A.false_true(valid))

def cells_1100(+shift: Nat, valid: {Nat.is_le(shift, 30n) == True{} : Bool}) -> {C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)) == 2n : Nat}:
  match shift:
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
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n: {==}
    case 31n+p:
      Empty.absurd({C.column_count(U32.shrn(G.packed_cells(G.col_1100()), 31n+p)) == 2n : Nat}, A.false_true(valid))

def cells_0100(+shift: Nat, valid: {Nat.is_le(shift, 30n) == True{} : Bool}) -> {C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)) == 1n : Nat}:
  match shift:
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
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n: {==}
    case 31n+p:
      Empty.absurd({C.column_count(U32.shrn(G.packed_cells(G.col_0100()), 31n+p)) == 1n : Nat}, A.false_true(valid))

def cells_1111(+shift: Nat, valid: {Nat.is_le(shift, 28n) == True{} : Bool}) -> {C.column_count(U32.shrn(G.packed_cells(G.col_1111()), shift)) == 4n : Nat}:
  match shift:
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
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n+p:
      Empty.absurd({C.column_count(U32.shrn(G.packed_cells(G.col_1111()), 29n+p)) == 4n : Nat}, A.false_true(valid))

def cells_0110(+shift: Nat, valid: {Nat.is_le(shift, 29n) == True{} : Bool}) -> {C.column_count(U32.shrn(G.packed_cells(G.col_0110()), shift)) == 2n : Nat}:
  match shift:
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
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n+p:
      Empty.absurd({C.column_count(U32.shrn(G.packed_cells(G.col_0110()), 30n+p)) == 2n : Nat}, A.false_true(valid))

def cells_1110(+shift: Nat, valid: {Nat.is_le(shift, 29n) == True{} : Bool}) -> {C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)) == 3n : Nat}:
  match shift:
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
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n+p:
      Empty.absurd({C.column_count(U32.shrn(G.packed_cells(G.col_1110()), 30n+p)) == 3n : Nat}, A.false_true(valid))

def cells_0010(+shift: Nat, valid: {Nat.is_le(shift, 29n) == True{} : Bool}) -> {C.column_count(U32.shrn(G.packed_cells(G.col_0010()), shift)) == 1n : Nat}:
  match shift:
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
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n+p:
      Empty.absurd({C.column_count(U32.shrn(G.packed_cells(G.col_0010()), 30n+p)) == 1n : Nat}, A.false_true(valid))

def count_window(+piece: G.Piece, +rotation: G.Rotation, +shift: Nat,
  +valid: {Nat.is_le(shift, P.empty_shift(G.shape(piece, rotation))) == True{} : Bool}) ->
  {C.window_total(P.sprite_window(G.shape(piece, rotation), shift)) == 4n : Nat}:
  match piece rotation:
    case G.O{} _:
      +shape = {G.Shape{G.col_1100(), G.col_1100(), 0, 0, 2n} : G.Shape}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(2n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.I{} G.R0{}:
      +shape = {G.Shape{G.col_1000(), G.col_1000(), G.col_1000(), G.col_1000(), 4n} : G.Shape}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(1n, Nat.add(1n, Nat.add(1n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, Nat.add(1n, Nat.add(1n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, Nat.add(1n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.I{} G.R90{}:
      +shape = {G.Shape{G.col_1111(), 0, 0, 0, 1n} : G.Shape}
      %cells_1111(shift, A.le_trans(shift, P.empty_shift(shape), 28n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(0n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1111()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1111()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1111()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.I{} G.R180{}:
      +shape = {G.Shape{G.col_1000(), G.col_1000(), G.col_1000(), G.col_1000(), 4n} : G.Shape}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(1n, Nat.add(1n, Nat.add(1n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, Nat.add(1n, Nat.add(1n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, Nat.add(1n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.I{} G.R270{}:
      +shape = {G.Shape{G.col_1111(), 0, 0, 0, 1n} : G.Shape}
      %cells_1111(shift, A.le_trans(shift, P.empty_shift(shape), 28n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(0n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1111()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1111()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1111()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.S{} G.R0{}:
      +shape = {G.Shape{G.col_0100(), G.col_1100(), G.col_1000(), 0, 3n} : G.Shape}
      %cells_0100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(2n, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(_, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.S{} G.R90{}:
      +shape = {G.Shape{G.col_1100(), G.col_0110(), 0, 0, 2n} : G.Shape}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(2n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %cells_0110(shift, A.le_trans(shift, P.empty_shift(shape), 29n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0110()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.S{} G.R180{}:
      +shape = {G.Shape{G.col_0100(), G.col_1100(), G.col_1000(), 0, 3n} : G.Shape}
      %cells_0100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(2n, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(_, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.S{} G.R270{}:
      +shape = {G.Shape{G.col_1100(), G.col_0110(), 0, 0, 2n} : G.Shape}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(2n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %cells_0110(shift, A.le_trans(shift, P.empty_shift(shape), 29n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0110()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.Z{} G.R0{}:
      +shape = {G.Shape{G.col_1000(), G.col_1100(), G.col_0100(), 0, 3n} : G.Shape}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(2n, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_0100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.Z{} G.R90{}:
      +shape = {G.Shape{G.col_0110(), G.col_1100(), 0, 0, 2n} : G.Shape}
      %cells_0110(shift, A.le_trans(shift, P.empty_shift(shape), 29n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(2n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0110()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.Z{} G.R180{}:
      +shape = {G.Shape{G.col_1000(), G.col_1100(), G.col_0100(), 0, 3n} : G.Shape}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(2n, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_0100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.Z{} G.R270{}:
      +shape = {G.Shape{G.col_0110(), G.col_1100(), 0, 0, 2n} : G.Shape}
      %cells_0110(shift, A.le_trans(shift, P.empty_shift(shape), 29n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(2n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0110()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.T{} G.R0{}:
      +shape = {G.Shape{G.col_1000(), G.col_1100(), G.col_1000(), 0, 3n} : G.Shape}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(2n, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.T{} G.R90{}:
      +shape = {G.Shape{G.col_0100(), G.col_1110(), 0, 0, 2n} : G.Shape}
      %cells_0100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(3n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %cells_1110(shift, A.le_trans(shift, P.empty_shift(shape), 29n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.T{} G.R180{}:
      +shape = {G.Shape{G.col_0100(), G.col_1100(), G.col_0100(), 0, 3n} : G.Shape}
      %cells_0100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(2n, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(_, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_0100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.T{} G.R270{}:
      +shape = {G.Shape{G.col_1110(), G.col_0100(), 0, 0, 2n} : G.Shape}
      %cells_1110(shift, A.le_trans(shift, P.empty_shift(shape), 29n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(1n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %cells_0100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.L{} G.R0{}:
      +shape = {G.Shape{G.col_0100(), G.col_0100(), G.col_1100(), 0, 3n} : G.Shape}
      %cells_0100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(1n, Nat.add(2n, Nat.add(0n, 0n)))) : Nat}
      %cells_0100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(_, Nat.add(2n, Nat.add(0n, 0n)))) : Nat}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.L{} G.R90{}:
      +shape = {G.Shape{G.col_1110(), G.col_0010(), 0, 0, 2n} : G.Shape}
      %cells_1110(shift, A.le_trans(shift, P.empty_shift(shape), 29n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(1n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %cells_0010(shift, A.le_trans(shift, P.empty_shift(shape), 29n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0010()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0010()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.L{} G.R180{}:
      +shape = {G.Shape{G.col_1100(), G.col_1000(), G.col_1000(), 0, 3n} : G.Shape}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(1n, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.L{} G.R270{}:
      +shape = {G.Shape{G.col_1000(), G.col_1110(), 0, 0, 2n} : G.Shape}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(3n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %cells_1110(shift, A.le_trans(shift, P.empty_shift(shape), 29n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.J{} G.R0{}:
      +shape = {G.Shape{G.col_1100(), G.col_0100(), G.col_0100(), 0, 3n} : G.Shape}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(1n, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_0100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, Nat.add(1n, Nat.add(0n, 0n)))) : Nat}
      %cells_0100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0100()), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.J{} G.R90{}:
      +shape = {G.Shape{G.col_0010(), G.col_1110(), 0, 0, 2n} : G.Shape}
      %cells_0010(shift, A.le_trans(shift, P.empty_shift(shape), 29n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(3n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %cells_1110(shift, A.le_trans(shift, P.empty_shift(shape), 29n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0010()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0010()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_0010()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.J{} G.R180{}:
      +shape = {G.Shape{G.col_1000(), G.col_1000(), G.col_1100(), 0, 3n} : G.Shape}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(1n, Nat.add(2n, Nat.add(0n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, Nat.add(2n, Nat.add(0n, 0n)))) : Nat}
      %cells_1100(shift, A.le_trans(shift, P.empty_shift(shape), 30n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1100()), shift)), Nat.add(_, 0n)))) : Nat}
      {==}
    case G.J{} G.R270{}:
      +shape = {G.Shape{G.col_1110(), G.col_1000(), 0, 0, 2n} : G.Shape}
      %cells_1110(shift, A.le_trans(shift, P.empty_shift(shape), 29n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(_, Nat.add(1n, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %cells_1000(shift, A.le_trans(shift, P.empty_shift(shape), 31n, valid, {==})) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(_, Nat.add(0n, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(_, Nat.add(0n, 0n)))) : Nat}
      %zero_count(shift) :
        {C.window_total(P.sprite_window(shape, shift)) == Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1110()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(G.col_1000()), shift)), Nat.add(C.column_count(U32.shrn(G.packed_cells(0), shift)), Nat.add(_, 0n)))) : Nat}
      {==}

def actual(+window: G.Window4, +piece: G.Piece, +rotation: G.Rotation) ->
  {C.window_total(P.sprite_window(G.shape(piece, rotation), P.landing_shift(window, G.shape(piece, rotation)))) == 4n : Nat}:
  +shape = G.shape(piece, rotation)
  count_window(piece, rotation, P.landing_shift(window, shape), Shift.upper(window, shape))
