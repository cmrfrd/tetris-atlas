import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C
import ../Rules/Placement.bend as P
import ./Support.bend as Support
import ./Separation.bend as Separation
import ./Arithmetic.bend as A
import ./Sprite.bend as Sprite
import ./BagCount.bend as BagCount
import ./Limits.bend as Limits

def and_zero(+old: U32) -> {U32.and(old, 0) == 0 : U32}:
  match old:
    case U32{word}:
      Equal.cong(Word(32n), U32, result => U32{result}, Word.and(32n, word, Word.zero(32n)), Word.zero(32n), BagCount.and_zero(32n, word))

def zero(+old: U32, +shift: Nat) -> {U32.and(old, U32.shrn(0, shift)) == 0 : U32}:
  %Equal.sym(U32, U32.shrn(0, shift), 0, Sprite.zero_shift(shift)) : {U32.and(old, _) == 0 : U32}
  and_zero(old)

def scalar(+top: Nat, +old: U32, +sprite: U32, +shift: Nat,
  height: {Nat.is_le(G.height(old), 20n) == True{} : Bool}, top_bound: {Nat.is_le(20n, top) == True{} : Bool},
  distance: {Nat.is_le(shift, Nat.sub(top, G.height(old))) == True{} : Bool},
  above: {U32.and(sprite, U32{C.low_mask(32n, Nat.sub(top, shift))}) == 0 : U32}) -> {U32.and(old, sprite) == 0 : U32}:
  Separation.column(old, sprite, U32{C.low_mask(32n, Nat.sub(top, shift))},
    Support.column(old, Nat.sub(top, shift), Support.inverted(G.height(old), top, shift,
      A.le_trans(G.height(old), 20n, top, height, top_bound), distance)), above)

def col_1000(+shift: Nat, +old: U32, height: {Nat.is_le(G.height(old), 20n) == True{} : Bool}, distance: {Nat.is_le(shift, G.distance(G.col_1000(), old)) == True{} : Bool}) ->
  {U32.and(old, U32.shrn(G.packed_cells(G.col_1000()), shift)) == 0 : U32}:
  match shift:
    case 0n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 0n), 0n, height, {==}, distance, {==})
    case 1n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 1n), 1n, height, {==}, distance, {==})
    case 2n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 2n), 2n, height, {==}, distance, {==})
    case 3n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 3n), 3n, height, {==}, distance, {==})
    case 4n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 4n), 4n, height, {==}, distance, {==})
    case 5n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 5n), 5n, height, {==}, distance, {==})
    case 6n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 6n), 6n, height, {==}, distance, {==})
    case 7n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 7n), 7n, height, {==}, distance, {==})
    case 8n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 8n), 8n, height, {==}, distance, {==})
    case 9n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 9n), 9n, height, {==}, distance, {==})
    case 10n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 10n), 10n, height, {==}, distance, {==})
    case 11n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 11n), 11n, height, {==}, distance, {==})
    case 12n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 12n), 12n, height, {==}, distance, {==})
    case 13n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 13n), 13n, height, {==}, distance, {==})
    case 14n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 14n), 14n, height, {==}, distance, {==})
    case 15n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 15n), 15n, height, {==}, distance, {==})
    case 16n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 16n), 16n, height, {==}, distance, {==})
    case 17n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 17n), 17n, height, {==}, distance, {==})
    case 18n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 18n), 18n, height, {==}, distance, {==})
    case 19n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 19n), 19n, height, {==}, distance, {==})
    case 20n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 20n), 20n, height, {==}, distance, {==})
    case 21n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 21n), 21n, height, {==}, distance, {==})
    case 22n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 22n), 22n, height, {==}, distance, {==})
    case 23n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 23n), 23n, height, {==}, distance, {==})
    case 24n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 24n), 24n, height, {==}, distance, {==})
    case 25n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 25n), 25n, height, {==}, distance, {==})
    case 26n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 26n), 26n, height, {==}, distance, {==})
    case 27n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 27n), 27n, height, {==}, distance, {==})
    case 28n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 28n), 28n, height, {==}, distance, {==})
    case 29n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 29n), 29n, height, {==}, distance, {==})
    case 30n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 30n), 30n, height, {==}, distance, {==})
    case 31n: scalar(31n, old, U32.shrn(G.packed_cells(G.col_1000()), 31n), 31n, height, {==}, distance, {==})
    case 32n+p:
      Empty.absurd({U32.and(old, U32.shrn(G.packed_cells(G.col_1000()), 32n+p)) == 0 : U32},
        A.false_true(A.le_trans(32n+p, G.distance(G.col_1000(), old), 31n, distance, A.sub_le(31n, G.height(old)))))

def col_1100(+shift: Nat, +old: U32, height: {Nat.is_le(G.height(old), 20n) == True{} : Bool}, distance: {Nat.is_le(shift, G.distance(G.col_1100(), old)) == True{} : Bool}) ->
  {U32.and(old, U32.shrn(G.packed_cells(G.col_1100()), shift)) == 0 : U32}:
  match shift:
    case 0n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 0n), 0n, height, {==}, distance, {==})
    case 1n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 1n), 1n, height, {==}, distance, {==})
    case 2n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 2n), 2n, height, {==}, distance, {==})
    case 3n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 3n), 3n, height, {==}, distance, {==})
    case 4n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 4n), 4n, height, {==}, distance, {==})
    case 5n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 5n), 5n, height, {==}, distance, {==})
    case 6n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 6n), 6n, height, {==}, distance, {==})
    case 7n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 7n), 7n, height, {==}, distance, {==})
    case 8n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 8n), 8n, height, {==}, distance, {==})
    case 9n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 9n), 9n, height, {==}, distance, {==})
    case 10n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 10n), 10n, height, {==}, distance, {==})
    case 11n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 11n), 11n, height, {==}, distance, {==})
    case 12n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 12n), 12n, height, {==}, distance, {==})
    case 13n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 13n), 13n, height, {==}, distance, {==})
    case 14n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 14n), 14n, height, {==}, distance, {==})
    case 15n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 15n), 15n, height, {==}, distance, {==})
    case 16n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 16n), 16n, height, {==}, distance, {==})
    case 17n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 17n), 17n, height, {==}, distance, {==})
    case 18n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 18n), 18n, height, {==}, distance, {==})
    case 19n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 19n), 19n, height, {==}, distance, {==})
    case 20n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 20n), 20n, height, {==}, distance, {==})
    case 21n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 21n), 21n, height, {==}, distance, {==})
    case 22n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 22n), 22n, height, {==}, distance, {==})
    case 23n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 23n), 23n, height, {==}, distance, {==})
    case 24n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 24n), 24n, height, {==}, distance, {==})
    case 25n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 25n), 25n, height, {==}, distance, {==})
    case 26n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 26n), 26n, height, {==}, distance, {==})
    case 27n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 27n), 27n, height, {==}, distance, {==})
    case 28n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 28n), 28n, height, {==}, distance, {==})
    case 29n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 29n), 29n, height, {==}, distance, {==})
    case 30n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_1100()), 30n), 30n, height, {==}, distance, {==})
    case 31n+p:
      Empty.absurd({U32.and(old, U32.shrn(G.packed_cells(G.col_1100()), 31n+p)) == 0 : U32},
        A.false_true(A.le_trans(31n+p, G.distance(G.col_1100(), old), 30n, distance, A.sub_le(30n, G.height(old)))))

def col_0100(+shift: Nat, +old: U32, height: {Nat.is_le(G.height(old), 20n) == True{} : Bool}, distance: {Nat.is_le(shift, G.distance(G.col_0100(), old)) == True{} : Bool}) ->
  {U32.and(old, U32.shrn(G.packed_cells(G.col_0100()), shift)) == 0 : U32}:
  match shift:
    case 0n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 0n), 0n, height, {==}, distance, {==})
    case 1n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 1n), 1n, height, {==}, distance, {==})
    case 2n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 2n), 2n, height, {==}, distance, {==})
    case 3n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 3n), 3n, height, {==}, distance, {==})
    case 4n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 4n), 4n, height, {==}, distance, {==})
    case 5n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 5n), 5n, height, {==}, distance, {==})
    case 6n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 6n), 6n, height, {==}, distance, {==})
    case 7n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 7n), 7n, height, {==}, distance, {==})
    case 8n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 8n), 8n, height, {==}, distance, {==})
    case 9n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 9n), 9n, height, {==}, distance, {==})
    case 10n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 10n), 10n, height, {==}, distance, {==})
    case 11n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 11n), 11n, height, {==}, distance, {==})
    case 12n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 12n), 12n, height, {==}, distance, {==})
    case 13n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 13n), 13n, height, {==}, distance, {==})
    case 14n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 14n), 14n, height, {==}, distance, {==})
    case 15n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 15n), 15n, height, {==}, distance, {==})
    case 16n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 16n), 16n, height, {==}, distance, {==})
    case 17n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 17n), 17n, height, {==}, distance, {==})
    case 18n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 18n), 18n, height, {==}, distance, {==})
    case 19n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 19n), 19n, height, {==}, distance, {==})
    case 20n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 20n), 20n, height, {==}, distance, {==})
    case 21n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 21n), 21n, height, {==}, distance, {==})
    case 22n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 22n), 22n, height, {==}, distance, {==})
    case 23n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 23n), 23n, height, {==}, distance, {==})
    case 24n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 24n), 24n, height, {==}, distance, {==})
    case 25n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 25n), 25n, height, {==}, distance, {==})
    case 26n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 26n), 26n, height, {==}, distance, {==})
    case 27n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 27n), 27n, height, {==}, distance, {==})
    case 28n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 28n), 28n, height, {==}, distance, {==})
    case 29n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 29n), 29n, height, {==}, distance, {==})
    case 30n: scalar(30n, old, U32.shrn(G.packed_cells(G.col_0100()), 30n), 30n, height, {==}, distance, {==})
    case 31n+p:
      Empty.absurd({U32.and(old, U32.shrn(G.packed_cells(G.col_0100()), 31n+p)) == 0 : U32},
        A.false_true(A.le_trans(31n+p, G.distance(G.col_0100(), old), 30n, distance, A.sub_le(30n, G.height(old)))))

def col_1111(+shift: Nat, +old: U32, height: {Nat.is_le(G.height(old), 20n) == True{} : Bool}, distance: {Nat.is_le(shift, G.distance(G.col_1111(), old)) == True{} : Bool}) ->
  {U32.and(old, U32.shrn(G.packed_cells(G.col_1111()), shift)) == 0 : U32}:
  match shift:
    case 0n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 0n), 0n, height, {==}, distance, {==})
    case 1n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 1n), 1n, height, {==}, distance, {==})
    case 2n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 2n), 2n, height, {==}, distance, {==})
    case 3n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 3n), 3n, height, {==}, distance, {==})
    case 4n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 4n), 4n, height, {==}, distance, {==})
    case 5n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 5n), 5n, height, {==}, distance, {==})
    case 6n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 6n), 6n, height, {==}, distance, {==})
    case 7n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 7n), 7n, height, {==}, distance, {==})
    case 8n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 8n), 8n, height, {==}, distance, {==})
    case 9n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 9n), 9n, height, {==}, distance, {==})
    case 10n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 10n), 10n, height, {==}, distance, {==})
    case 11n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 11n), 11n, height, {==}, distance, {==})
    case 12n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 12n), 12n, height, {==}, distance, {==})
    case 13n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 13n), 13n, height, {==}, distance, {==})
    case 14n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 14n), 14n, height, {==}, distance, {==})
    case 15n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 15n), 15n, height, {==}, distance, {==})
    case 16n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 16n), 16n, height, {==}, distance, {==})
    case 17n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 17n), 17n, height, {==}, distance, {==})
    case 18n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 18n), 18n, height, {==}, distance, {==})
    case 19n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 19n), 19n, height, {==}, distance, {==})
    case 20n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 20n), 20n, height, {==}, distance, {==})
    case 21n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 21n), 21n, height, {==}, distance, {==})
    case 22n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 22n), 22n, height, {==}, distance, {==})
    case 23n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 23n), 23n, height, {==}, distance, {==})
    case 24n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 24n), 24n, height, {==}, distance, {==})
    case 25n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 25n), 25n, height, {==}, distance, {==})
    case 26n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 26n), 26n, height, {==}, distance, {==})
    case 27n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 27n), 27n, height, {==}, distance, {==})
    case 28n: scalar(28n, old, U32.shrn(G.packed_cells(G.col_1111()), 28n), 28n, height, {==}, distance, {==})
    case 29n+p:
      Empty.absurd({U32.and(old, U32.shrn(G.packed_cells(G.col_1111()), 29n+p)) == 0 : U32},
        A.false_true(A.le_trans(29n+p, G.distance(G.col_1111(), old), 28n, distance, A.sub_le(28n, G.height(old)))))

def col_0110(+shift: Nat, +old: U32, height: {Nat.is_le(G.height(old), 20n) == True{} : Bool}, distance: {Nat.is_le(shift, G.distance(G.col_0110(), old)) == True{} : Bool}) ->
  {U32.and(old, U32.shrn(G.packed_cells(G.col_0110()), shift)) == 0 : U32}:
  match shift:
    case 0n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 0n), 0n, height, {==}, distance, {==})
    case 1n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 1n), 1n, height, {==}, distance, {==})
    case 2n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 2n), 2n, height, {==}, distance, {==})
    case 3n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 3n), 3n, height, {==}, distance, {==})
    case 4n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 4n), 4n, height, {==}, distance, {==})
    case 5n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 5n), 5n, height, {==}, distance, {==})
    case 6n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 6n), 6n, height, {==}, distance, {==})
    case 7n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 7n), 7n, height, {==}, distance, {==})
    case 8n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 8n), 8n, height, {==}, distance, {==})
    case 9n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 9n), 9n, height, {==}, distance, {==})
    case 10n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 10n), 10n, height, {==}, distance, {==})
    case 11n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 11n), 11n, height, {==}, distance, {==})
    case 12n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 12n), 12n, height, {==}, distance, {==})
    case 13n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 13n), 13n, height, {==}, distance, {==})
    case 14n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 14n), 14n, height, {==}, distance, {==})
    case 15n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 15n), 15n, height, {==}, distance, {==})
    case 16n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 16n), 16n, height, {==}, distance, {==})
    case 17n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 17n), 17n, height, {==}, distance, {==})
    case 18n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 18n), 18n, height, {==}, distance, {==})
    case 19n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 19n), 19n, height, {==}, distance, {==})
    case 20n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 20n), 20n, height, {==}, distance, {==})
    case 21n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 21n), 21n, height, {==}, distance, {==})
    case 22n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 22n), 22n, height, {==}, distance, {==})
    case 23n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 23n), 23n, height, {==}, distance, {==})
    case 24n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 24n), 24n, height, {==}, distance, {==})
    case 25n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 25n), 25n, height, {==}, distance, {==})
    case 26n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 26n), 26n, height, {==}, distance, {==})
    case 27n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 27n), 27n, height, {==}, distance, {==})
    case 28n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 28n), 28n, height, {==}, distance, {==})
    case 29n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0110()), 29n), 29n, height, {==}, distance, {==})
    case 30n+p:
      Empty.absurd({U32.and(old, U32.shrn(G.packed_cells(G.col_0110()), 30n+p)) == 0 : U32},
        A.false_true(A.le_trans(30n+p, G.distance(G.col_0110(), old), 29n, distance, A.sub_le(29n, G.height(old)))))

def col_1110(+shift: Nat, +old: U32, height: {Nat.is_le(G.height(old), 20n) == True{} : Bool}, distance: {Nat.is_le(shift, G.distance(G.col_1110(), old)) == True{} : Bool}) ->
  {U32.and(old, U32.shrn(G.packed_cells(G.col_1110()), shift)) == 0 : U32}:
  match shift:
    case 0n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 0n), 0n, height, {==}, distance, {==})
    case 1n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 1n), 1n, height, {==}, distance, {==})
    case 2n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 2n), 2n, height, {==}, distance, {==})
    case 3n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 3n), 3n, height, {==}, distance, {==})
    case 4n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 4n), 4n, height, {==}, distance, {==})
    case 5n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 5n), 5n, height, {==}, distance, {==})
    case 6n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 6n), 6n, height, {==}, distance, {==})
    case 7n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 7n), 7n, height, {==}, distance, {==})
    case 8n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 8n), 8n, height, {==}, distance, {==})
    case 9n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 9n), 9n, height, {==}, distance, {==})
    case 10n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 10n), 10n, height, {==}, distance, {==})
    case 11n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 11n), 11n, height, {==}, distance, {==})
    case 12n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 12n), 12n, height, {==}, distance, {==})
    case 13n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 13n), 13n, height, {==}, distance, {==})
    case 14n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 14n), 14n, height, {==}, distance, {==})
    case 15n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 15n), 15n, height, {==}, distance, {==})
    case 16n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 16n), 16n, height, {==}, distance, {==})
    case 17n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 17n), 17n, height, {==}, distance, {==})
    case 18n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 18n), 18n, height, {==}, distance, {==})
    case 19n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 19n), 19n, height, {==}, distance, {==})
    case 20n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 20n), 20n, height, {==}, distance, {==})
    case 21n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 21n), 21n, height, {==}, distance, {==})
    case 22n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 22n), 22n, height, {==}, distance, {==})
    case 23n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 23n), 23n, height, {==}, distance, {==})
    case 24n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 24n), 24n, height, {==}, distance, {==})
    case 25n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 25n), 25n, height, {==}, distance, {==})
    case 26n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 26n), 26n, height, {==}, distance, {==})
    case 27n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 27n), 27n, height, {==}, distance, {==})
    case 28n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 28n), 28n, height, {==}, distance, {==})
    case 29n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_1110()), 29n), 29n, height, {==}, distance, {==})
    case 30n+p:
      Empty.absurd({U32.and(old, U32.shrn(G.packed_cells(G.col_1110()), 30n+p)) == 0 : U32},
        A.false_true(A.le_trans(30n+p, G.distance(G.col_1110(), old), 29n, distance, A.sub_le(29n, G.height(old)))))

def col_0010(+shift: Nat, +old: U32, height: {Nat.is_le(G.height(old), 20n) == True{} : Bool}, distance: {Nat.is_le(shift, G.distance(G.col_0010(), old)) == True{} : Bool}) ->
  {U32.and(old, U32.shrn(G.packed_cells(G.col_0010()), shift)) == 0 : U32}:
  match shift:
    case 0n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 0n), 0n, height, {==}, distance, {==})
    case 1n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 1n), 1n, height, {==}, distance, {==})
    case 2n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 2n), 2n, height, {==}, distance, {==})
    case 3n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 3n), 3n, height, {==}, distance, {==})
    case 4n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 4n), 4n, height, {==}, distance, {==})
    case 5n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 5n), 5n, height, {==}, distance, {==})
    case 6n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 6n), 6n, height, {==}, distance, {==})
    case 7n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 7n), 7n, height, {==}, distance, {==})
    case 8n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 8n), 8n, height, {==}, distance, {==})
    case 9n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 9n), 9n, height, {==}, distance, {==})
    case 10n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 10n), 10n, height, {==}, distance, {==})
    case 11n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 11n), 11n, height, {==}, distance, {==})
    case 12n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 12n), 12n, height, {==}, distance, {==})
    case 13n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 13n), 13n, height, {==}, distance, {==})
    case 14n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 14n), 14n, height, {==}, distance, {==})
    case 15n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 15n), 15n, height, {==}, distance, {==})
    case 16n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 16n), 16n, height, {==}, distance, {==})
    case 17n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 17n), 17n, height, {==}, distance, {==})
    case 18n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 18n), 18n, height, {==}, distance, {==})
    case 19n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 19n), 19n, height, {==}, distance, {==})
    case 20n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 20n), 20n, height, {==}, distance, {==})
    case 21n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 21n), 21n, height, {==}, distance, {==})
    case 22n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 22n), 22n, height, {==}, distance, {==})
    case 23n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 23n), 23n, height, {==}, distance, {==})
    case 24n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 24n), 24n, height, {==}, distance, {==})
    case 25n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 25n), 25n, height, {==}, distance, {==})
    case 26n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 26n), 26n, height, {==}, distance, {==})
    case 27n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 27n), 27n, height, {==}, distance, {==})
    case 28n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 28n), 28n, height, {==}, distance, {==})
    case 29n: scalar(29n, old, U32.shrn(G.packed_cells(G.col_0010()), 29n), 29n, height, {==}, distance, {==})
    case 30n+p:
      Empty.absurd({U32.and(old, U32.shrn(G.packed_cells(G.col_0010()), 30n+p)) == 0 : U32},
        A.false_true(A.le_trans(30n+p, G.distance(G.col_0010(), old), 29n, distance, A.sub_le(29n, G.height(old)))))

def window(+window: G.Window4, +piece: G.Piece, +rotation: G.Rotation, heights: P.WindowHeights(window)) ->
  P.WindowDisjoint(window, P.sprite_window(G.shape(piece, rotation), P.landing_shift(window, G.shape(piece, rotation)))):
  match window piece rotation:
    case G.Window4{+a, +b, +c, +d} G.O{} _:
      (ha, hb, hc, hd) = heights
      (col_1100(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1100(), a), A.min_le_l(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1100(), a), G.distance(G.col_1100(), b)))),
       col_1100(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1100(), b), A.min_le_l(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1100(), a), G.distance(G.col_1100(), b)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.I{} G.R0{}:
      (ha, hb, hc, hd) = heights
      (col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), G.distance(G.col_1000(), a), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), A.min_le_l(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), G.distance(G.col_1000(), b), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), A.min_le_r(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), c, hc, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d)), G.distance(G.col_1000(), c), A.min_le_r(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), A.min_le_l(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), d, hd, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d)), G.distance(G.col_1000(), d), A.min_le_r(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), A.min_le_r(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d)))))
    case G.Window4{+a, +b, +c, +d} G.I{} G.R90{}:
      (ha, hb, hc, hd) = heights
      (col_1111(Nat.min(Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), G.distance(G.col_1111(), a), A.min_le_l(Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1111(), a), G.distance(0, b)))),
       zero(b, Nat.min(Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), Nat.min(G.distance(0, c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.I{} G.R180{}:
      (ha, hb, hc, hd) = heights
      (col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), G.distance(G.col_1000(), a), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), A.min_le_l(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), G.distance(G.col_1000(), b), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), A.min_le_r(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), c, hc, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d)), G.distance(G.col_1000(), c), A.min_le_r(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), A.min_le_l(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), d, hd, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d)), G.distance(G.col_1000(), d), A.min_le_r(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d))), A.min_le_r(G.distance(G.col_1000(), c), G.distance(G.col_1000(), d)))))
    case G.Window4{+a, +b, +c, +d} G.I{} G.R270{}:
      (ha, hb, hc, hd) = heights
      (col_1111(Nat.min(Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), G.distance(G.col_1111(), a), A.min_le_l(Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1111(), a), G.distance(0, b)))),
       zero(b, Nat.min(Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1111(), a), G.distance(0, b)), Nat.min(G.distance(0, c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.S{} G.R0{}:
      (ha, hb, hc, hd) = heights
      (col_0100(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), G.distance(G.col_0100(), a), A.min_le_l(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)))),
       col_1100(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1100(), b), A.min_le_l(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), A.min_le_r(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), c, hc, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d)), G.distance(G.col_1000(), c), A.min_le_r(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1000(), c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.S{} G.R90{}:
      (ha, hb, hc, hd) = heights
      (col_1100(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), G.distance(G.col_1100(), a), A.min_le_l(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)))),
       col_0110(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), G.distance(G.col_0110(), b), A.min_le_l(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.S{} G.R180{}:
      (ha, hb, hc, hd) = heights
      (col_0100(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), G.distance(G.col_0100(), a), A.min_le_l(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)))),
       col_1100(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1100(), b), A.min_le_l(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), A.min_le_r(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), c, hc, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d)), G.distance(G.col_1000(), c), A.min_le_r(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1000(), c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.S{} G.R270{}:
      (ha, hb, hc, hd) = heights
      (col_1100(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), G.distance(G.col_1100(), a), A.min_le_l(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)))),
       col_0110(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), G.distance(G.col_0110(), b), A.min_le_l(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0110(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.Z{} G.R0{}:
      (ha, hb, hc, hd) = heights
      (col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1000(), a), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)))),
       col_1100(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1100(), b), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)))),
       col_0100(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), c, hc, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d)), G.distance(G.col_0100(), c), A.min_le_r(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_0100(), c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.Z{} G.R90{}:
      (ha, hb, hc, hd) = heights
      (col_0110(Nat.min(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), G.distance(G.col_0110(), a), A.min_le_l(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)))),
       col_1100(Nat.min(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1100(), b), A.min_le_l(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_r(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.Z{} G.R180{}:
      (ha, hb, hc, hd) = heights
      (col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1000(), a), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)))),
       col_1100(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1100(), b), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)))),
       col_0100(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), c, hc, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d)), G.distance(G.col_0100(), c), A.min_le_r(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_0100(), c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.Z{} G.R270{}:
      (ha, hb, hc, hd) = heights
      (col_0110(Nat.min(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), G.distance(G.col_0110(), a), A.min_le_l(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)))),
       col_1100(Nat.min(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1100(), b), A.min_le_l(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_r(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_0110(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.T{} G.R0{}:
      (ha, hb, hc, hd) = heights
      (col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1000(), a), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)))),
       col_1100(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1100(), b), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), c, hc, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d)), G.distance(G.col_1000(), c), A.min_le_r(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1000(), c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.T{} G.R90{}:
      (ha, hb, hc, hd) = heights
      (col_0100(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1110(), b)), G.distance(G.col_0100(), a), A.min_le_l(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_0100(), a), G.distance(G.col_1110(), b)))),
       col_1110(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1110(), b)), G.distance(G.col_1110(), b), A.min_le_l(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_r(G.distance(G.col_0100(), a), G.distance(G.col_1110(), b)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.T{} G.R180{}:
      (ha, hb, hc, hd) = heights
      (col_0100(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), G.distance(G.col_0100(), a), A.min_le_l(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)))),
       col_1100(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), G.distance(G.col_1100(), b), A.min_le_l(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), A.min_le_r(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)))),
       col_0100(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), c, hc, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d)), G.distance(G.col_0100(), c), A.min_le_r(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_0100(), c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_1100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.T{} G.R270{}:
      (ha, hb, hc, hd) = heights
      (col_1110(Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0100(), b)), G.distance(G.col_1110(), a), A.min_le_l(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1110(), a), G.distance(G.col_0100(), b)))),
       col_0100(Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0100(), b)), G.distance(G.col_0100(), b), A.min_le_l(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1110(), a), G.distance(G.col_0100(), b)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.L{} G.R0{}:
      (ha, hb, hc, hd) = heights
      (col_0100(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)), G.distance(G.col_0100(), a), A.min_le_l(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)))),
       col_0100(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)), G.distance(G.col_0100(), b), A.min_le_l(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), A.min_le_r(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)))),
       col_1100(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), c, hc, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d)), G.distance(G.col_1100(), c), A.min_le_r(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1100(), c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_0100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.L{} G.R90{}:
      (ha, hb, hc, hd) = heights
      (col_1110(Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0010(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0010(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0010(), b)), G.distance(G.col_1110(), a), A.min_le_l(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0010(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1110(), a), G.distance(G.col_0010(), b)))),
       col_0010(Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0010(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0010(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0010(), b)), G.distance(G.col_0010(), b), A.min_le_l(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0010(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1110(), a), G.distance(G.col_0010(), b)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0010(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_0010(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.L{} G.R180{}:
      (ha, hb, hc, hd) = heights
      (col_1100(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)), G.distance(G.col_1100(), a), A.min_le_l(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)), G.distance(G.col_1000(), b), A.min_le_l(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), c, hc, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d)), G.distance(G.col_1000(), c), A.min_le_r(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1000(), c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1000(), c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.L{} G.R270{}:
      (ha, hb, hc, hd) = heights
      (col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1110(), b)), G.distance(G.col_1000(), a), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1000(), a), G.distance(G.col_1110(), b)))),
       col_1110(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1110(), b)), G.distance(G.col_1110(), b), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1000(), a), G.distance(G.col_1110(), b)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.J{} G.R0{}:
      (ha, hb, hc, hd) = heights
      (col_1100(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)), G.distance(G.col_1100(), a), A.min_le_l(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)))),
       col_0100(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)), G.distance(G.col_0100(), b), A.min_le_l(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)))),
       col_0100(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), c, hc, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d)), G.distance(G.col_0100(), c), A.min_le_r(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_0100(), c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1100(), a), G.distance(G.col_0100(), b)), Nat.min(G.distance(G.col_0100(), c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.J{} G.R90{}:
      (ha, hb, hc, hd) = heights
      (col_0010(Nat.min(Nat.min(G.distance(G.col_0010(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0010(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_0010(), a), G.distance(G.col_1110(), b)), G.distance(G.col_0010(), a), A.min_le_l(Nat.min(G.distance(G.col_0010(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_0010(), a), G.distance(G.col_1110(), b)))),
       col_1110(Nat.min(Nat.min(G.distance(G.col_0010(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_0010(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_0010(), a), G.distance(G.col_1110(), b)), G.distance(G.col_1110(), b), A.min_le_l(Nat.min(G.distance(G.col_0010(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_r(G.distance(G.col_0010(), a), G.distance(G.col_1110(), b)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_0010(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_0010(), a), G.distance(G.col_1110(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.J{} G.R180{}:
      (ha, hb, hc, hd) = heights
      (col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), G.distance(G.col_1000(), a), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), G.distance(G.col_1000(), b), A.min_le_l(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)))),
       col_1100(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), c, hc, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d)), G.distance(G.col_1100(), c), A.min_le_r(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1100(), c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1000(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(G.col_1100(), c), G.distance(0, d)))))
    case G.Window4{+a, +b, +c, +d} G.J{} G.R270{}:
      (ha, hb, hc, hd) = heights
      (col_1110(Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), a, ha, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_1000(), b)), G.distance(G.col_1110(), a), A.min_le_l(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_l(G.distance(G.col_1110(), a), G.distance(G.col_1000(), b)))),
       col_1000(Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), b, hb, A.le_trans(Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_1000(), b)), G.distance(G.col_1000(), b), A.min_le_l(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(0, c), G.distance(0, d))), A.min_le_r(G.distance(G.col_1110(), a), G.distance(G.col_1000(), b)))),
       zero(c, Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))),
       zero(d, Nat.min(Nat.min(G.distance(G.col_1110(), a), G.distance(G.col_1000(), b)), Nat.min(G.distance(0, c), G.distance(0, d)))))

def insert(+column: Nat, +board: G.Board, +sprite: G.Window4,
  disjoint: P.WindowDisjoint(G.read_window(column, board), sprite)) ->
  P.BoardDisjoint(board, G.put_window(column, G.empty(), sprite)):
  match column board sprite:
    case 0n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Window4{p, q, r, s}:
      (da, db, dc, dd) = disjoint
      (da, db, dc, dd, and_zero(e), and_zero(f), and_zero(g), and_zero(h), and_zero(i), and_zero(j))
    case 1n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Window4{p, q, r, s}:
      (da, db, dc, dd) = disjoint
      (and_zero(a), da, db, dc, dd, and_zero(f), and_zero(g), and_zero(h), and_zero(i), and_zero(j))
    case 2n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Window4{p, q, r, s}:
      (da, db, dc, dd) = disjoint
      (and_zero(a), and_zero(b), da, db, dc, dd, and_zero(g), and_zero(h), and_zero(i), and_zero(j))
    case 3n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Window4{p, q, r, s}:
      (da, db, dc, dd) = disjoint
      (and_zero(a), and_zero(b), and_zero(c), da, db, dc, dd, and_zero(h), and_zero(i), and_zero(j))
    case 4n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Window4{p, q, r, s}:
      (da, db, dc, dd) = disjoint
      (and_zero(a), and_zero(b), and_zero(c), and_zero(d), da, db, dc, dd, and_zero(i), and_zero(j))
    case 5n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Window4{p, q, r, s}:
      (da, db, dc, dd) = disjoint
      (and_zero(a), and_zero(b), and_zero(c), and_zero(d), and_zero(e), da, db, dc, dd, and_zero(j))
    case 6n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Window4{p, q, r, s}:
      (da, db, dc, dd) = disjoint
      (and_zero(a), and_zero(b), and_zero(c), and_zero(d), and_zero(e), and_zero(f), da, db, dc, dd)
    case 7n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Window4{p, q, r, s}:
      (da, db, dc, dd) = disjoint
      (and_zero(a), and_zero(b), and_zero(c), and_zero(d), and_zero(e), and_zero(f), and_zero(g), da, db, dc)
    case 8n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Window4{p, q, r, s}:
      (da, db, dc, dd) = disjoint
      (and_zero(a), and_zero(b), and_zero(c), and_zero(d), and_zero(e), and_zero(f), and_zero(g), and_zero(h), da, db)
    case 9n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Window4{p, q, r, s}:
      (da, db, dc, dd) = disjoint
      (and_zero(a), and_zero(b), and_zero(c), and_zero(d), and_zero(e), and_zero(f), and_zero(g), and_zero(h), and_zero(i), da)
    case 10n+k G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Window4{p, q, r, s}:
      (and_zero(a), and_zero(b), and_zero(c), and_zero(d), and_zero(e), and_zero(f), and_zero(g), and_zero(h), and_zero(i), and_zero(j))

def actual(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  live: {G.is_lost(board) == False{} : Bool}) ->
  P.BoardDisjoint(board, P.sprite_board(G.shape(piece, rotation), column,
    P.landing_shift(G.read_window(column, board), G.shape(piece, rotation)))):
  insert(column, board, P.sprite_window(G.shape(piece, rotation), P.landing_shift(G.read_window(column, board), G.shape(piece, rotation))),
    window(G.read_window(column, board), piece, rotation, Limits.window_of_live(column, board, live)))
