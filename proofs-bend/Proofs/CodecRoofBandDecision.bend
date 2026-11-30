import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofBand.bend as Band
import ./CodecRoofBandLaws.bend as Laws
import ./CodecRoofProfile.bend as Slice
import ./CodecRoofProfileLaws.bend as SliceLaws

def eq_nat_sound(+a: Nat, +b: Nat, equal: {Nat.is_eq(a, b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({0n == 1n+k : Nat}, A.false_true(equal))
    case 1n+k 0n: Empty.absurd({1n+k == 0n : Nat}, A.false_true(equal))
    case 1n+k 1n+j: Equal.cong(Nat, Nat, n => 1n+n, k, j, eq_nat_sound(k, j, equal))

def slice_at(+left: U32, +right: U32, +cut: Nat, +other: Nat,
  +exact: {cut == other : Nat}, upper: {U32.shrn(left, cut) == U32.shrn(right, cut) : U32}) ->
  {U32.shrn(left, other) == U32.shrn(right, other) : U32}:
  Equal.trans(U32, U32.shrn(left, other), U32.shrn(left, cut), U32.shrn(right, other),
    Equal.cong(Nat, U32, c => U32.shrn(left, c), other, cut, Equal.sym(Nat, cut, other, exact)),
    Equal.trans(U32, U32.shrn(left, cut), U32.shrn(right, cut), U32.shrn(right, other), upper,
      Equal.cong(Nat, U32, c => U32.shrn(right, c), cut, other, exact)))

def cut_matches(+left: U32, +right: U32, +sprite: U32,
  same: {Game.height(left) == Game.height(sprite) : Nat},
  upper: {U32.shrn(left, Laws.cut(left)) == U32.shrn(right, Laws.cut(left)) : U32}) ->
  {U32.shrn(left, Laws.cut(sprite)) == U32.shrn(right, Laws.cut(sprite)) : U32}:
  slice_at(left, right, Laws.cut(left), Laws.cut(sprite),
    Equal.cong(Nat, Nat, h => Nat.sub(h, 5n), Game.height(left), Game.height(sprite), same), upper)

def kept_fit(+left: U32, +right: U32, +raw: U32, +shift: Nat,
  height: {Game.height(left) == Game.height(right) : Nat},
  aligned: {Game.height(left) == Game.height(Laws.landed(raw, shift)) : Nat},
  upper: {U32.shrn(left, Laws.cut(left)) == U32.shrn(right, Laws.cut(left)) : U32},
  band: Band.Band(raw, shift, Laws.cut(Laws.landed(raw, shift)))) ->
  {Roof.lane_ok(left, Laws.landed(raw, shift)) == Roof.lane_ok(right, Laws.landed(raw, shift)) : Bool}:
  (bottom, _) = band
  +sprite = Laws.landed(raw, shift)
  SliceLaws.codec_roof_fit_above_cut(left, right, sprite, Laws.cut(sprite), height, cut_matches(left, right, sprite, aligned, upper), bottom)

def eq_height_right(+left: Nat, +right: Nat, +sprite: Nat, +flag: Bool,
  heights: {left == right : Nat}, observed: {Nat.is_eq(left, sprite) == flag : Bool}) ->
  {Nat.is_eq(right, sprite) == flag : Bool}:
  Equal.trans(Bool, Nat.is_eq(right, sprite), Nat.is_eq(left, sprite), flag,
    Equal.cong(Nat, Bool, h => Nat.is_eq(h, sprite), right, left, Equal.sym(Nat, left, right, heights)), observed)

def failed_fit(+column: U32, +sprite: U32, absent: {Nat.is_eq(Game.height(column), Game.height(sprite)) == False{} : Bool}) ->
  {Roof.lane_ok(column, sprite) == Bool.or(U32.is_zero(sprite), False{}) : Bool}:
  Equal.cong(Bool, Bool, flag => Bool.or(U32.is_zero(sprite), Bool.and(flag, U32.is_eq(U32.and(column, sprite), sprite))),
    Nat.is_eq(Game.height(column), Game.height(sprite)), False{}, absent)

def branch_fit(+left: U32, +right: U32, +raw: U32, +shift: Nat, +flag: Bool,
  +height: {Game.height(left) == Game.height(right) : Nat},
  +exact: {Nat.is_eq(Game.height(left), Game.height(Laws.landed(raw, shift))) == flag : Bool},
  upper: {U32.shrn(left, Laws.cut(left)) == U32.shrn(right, Laws.cut(left)) : U32}) ->
  {Roof.lane_ok(left, Laws.landed(raw, shift)) == Roof.lane_ok(right, Laws.landed(raw, shift)) : Bool}:
  match flag:
    case True{}: kept_fit(left, right, raw, shift, height, eq_nat_sound(Game.height(left), Game.height(Laws.landed(raw, shift)), exact),
      upper, Laws.codec_roof_five_cell_band(raw, shift))
    case False{}:
      +sprite = Laws.landed(raw, shift)
      Equal.trans(Bool, Roof.lane_ok(left, sprite), Bool.or(U32.is_zero(sprite), False{}), Roof.lane_ok(right, sprite),
        failed_fit(left, sprite, exact),
        Equal.sym(Bool, Roof.lane_ok(right, sprite), Bool.or(U32.is_zero(sprite), False{}),
          failed_fit(right, sprite, eq_height_right(Game.height(left), Game.height(right), Game.height(sprite), False{}, height, exact))))

def Laws.codec_roof_five_cell_fit(left, right, raw, shift, height, upper):
  branch_fit(left, right, raw, shift, Nat.is_eq(Game.height(left), Game.height(Laws.landed(raw, shift))), height, {==}, upper)

def cmp_add_left(+offset: Nat, +a: Nat, +b: Nat) ->
  {Nat.cmp(Nat.add(offset, a), Nat.add(offset, b)) == Nat.cmp(a, b) : Cmp}:
  match offset:
    case 0n: {==}
    case 1n+k: cmp_add_left(k, a, b)

def lt_add_positive(+start: Nat, +more: Nat, positive: {Nat.is_lt(0n, more) == True{} : Bool}) ->
  {Nat.is_lt(start, Nat.add(start, more)) == True{} : Bool}:
  match start:
    case 0n: positive
    case 1n+k: lt_add_positive(k, more, positive)

def remainder(+a: Nat, +b: Nat) -> {Nat.sub(Nat.add(a, b), a) == b : Nat}:
  Equal.trans(Nat, Nat.sub(Nat.add(a, b), a), Nat.sub(Nat.add(b, a), a), b,
    Equal.cong(Nat, Nat, n => Nat.sub(n, a), Nat.add(a, b), Nat.add(b, a), A.add_comm(a, b)), A.subtract_added(b, a))

def cmp_distance_sub(+base: Nat, +shift: Nat, +height: Nat,
  positive: {Nat.is_lt(0n, shift) == True{} : Bool}, fit: {Nat.is_le(shift, base) == True{} : Bool}) ->
  {Nat.cmp(Nat.sub(base, height), shift) == Nat.cmp(Nat.sub(base, shift), height) : Cmp}:
  +contact = Nat.sub(base, shift)
  +trace = Nat.add(height, shift)
  +read_left = Nat.cmp(Nat.sub(base, height), shift)
  +mid = Nat.cmp(base, trace)
  +reduced = Nat.cmp(Nat.sub(base, height), Nat.sub(trace, height))
  +other = Nat.cmp(Nat.add(shift, contact), Nat.add(shift, height))
  Equal.trans(Cmp, read_left, mid, Nat.cmp(contact, height),
    Equal.sym(Cmp, mid, read_left,
      Equal.trans(Cmp, mid, reduced, read_left, Slice.compare_upper(height, base, trace, lt_add_positive(height, shift, positive)),
        Equal.cong(Nat, Cmp, d => Nat.cmp(Nat.sub(base, height), d), Nat.sub(trace, height), shift, remainder(height, shift)))),
    Equal.trans(Cmp, mid, other, Nat.cmp(contact, height),
      Equal.trans(Cmp, mid, Nat.cmp(base, Nat.add(shift, height)), other,
        Equal.cong(Nat, Cmp, h => Nat.cmp(base, h), trace, Nat.add(shift, height), A.add_comm(height, shift)),
        Equal.cong(Nat, Cmp, b => Nat.cmp(b, Nat.add(shift, height)), base, Nat.add(shift, contact),
          Equal.sym(Nat, Nat.add(shift, contact), base, A.sub_partition(base, shift, fit)))),
      cmp_add_left(shift, contact, height)))

def reverse(value: Cmp) -> Cmp:
  match value:
    case LT{}: GT{}
    case EQ{}: EQ{}
    case GT{}: LT{}

def cmp_reverse(+a: Nat, +b: Nat) -> {Nat.cmp(a, b) == reverse(Nat.cmp(b, a)) : Cmp}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: {==}
    case 1n+k 0n: {==}
    case 1n+k 1n+j: cmp_reverse(k, j)

def distance_cmp(+raw: U32, +shift: Nat, +column: U32, active: {U32.is_zero(raw) == False{} : Bool},
  positive: {Nat.is_lt(0n, shift) == True{} : Bool}, fit: {Nat.is_le(shift, 28n+Game.bottom(raw)) == True{} : Bool}) ->
  {Nat.cmp(Game.distance(raw, column), shift) == reverse(Nat.cmp(Game.height(column), Laws.contact(raw, shift))) : Cmp}:
  +base : Nat = 28n+Game.bottom(raw)
  +height = Game.height(column)
  +distance = Nat.sub(base, height)
  +contact = Laws.contact(raw, shift)
  Equal.trans(Cmp, Nat.cmp(Game.distance(raw, column), shift), Nat.cmp(distance, shift), reverse(Nat.cmp(height, contact)),
    Equal.cong(Bool, Cmp, flag => Nat.cmp(Game.distance_if(raw, column, flag), shift), U32.is_zero(raw), False{}, active),
    Equal.trans(Cmp, Nat.cmp(distance, shift), Nat.cmp(contact, height), reverse(Nat.cmp(height, contact)),
      cmp_distance_sub(base, shift, height, positive, fit), cmp_reverse(contact, height)))

def compare_on_side(+raw: U32, +shift: Nat, +left: U32, +right: U32,
  +active: {U32.is_zero(raw) == False{} : Bool}, +positive: {Nat.is_lt(0n, shift) == True{} : Bool},
  +fits: {Nat.is_le(shift, 28n+Game.bottom(raw)) == True{} : Bool},
  upper: {U32.shrn(left, Laws.cut(Laws.landed(raw, shift))) == U32.shrn(right, Laws.cut(Laws.landed(raw, shift))) : U32},
  cut: Either<&2, &2, {Laws.cut(Laws.landed(raw, shift)) == 0n : Nat},
    {Nat.is_lt(Laws.cut(Laws.landed(raw, shift)), Laws.contact(raw, shift)) == True{} : Bool}>) ->
  {Nat.cmp(Game.distance(raw, U32.and(left, U32.not(Laws.landed(raw, shift)))), shift) ==
    Nat.cmp(Game.distance(raw, U32.and(right, U32.not(Laws.landed(raw, shift)))), shift) : Cmp}:
  match cut:
    case Inl{zero}:
      +sprite = Laws.landed(raw, shift)
      Equal.cong(U32, Cmp, col => Nat.cmp(Game.distance(raw, U32.and(col, U32.not(sprite))), shift), left, right,
        slice_at(left, right, Laws.cut(sprite), 0n, zero, upper))
    case Inr{above}:
      +sprite = Laws.landed(raw, shift)
      +a = U32.and(left, U32.not(sprite))
      +b = U32.and(right, U32.not(sprite))
      +da = Nat.cmp(Game.distance(raw, a), shift)
      +db = Nat.cmp(Game.distance(raw, b), shift)
      +ca = Nat.cmp(Game.height(a), Laws.contact(raw, shift))
      +cb = Nat.cmp(Game.height(b), Laws.contact(raw, shift))
      Equal.trans(Cmp, da, reverse(ca), db, distance_cmp(raw, shift, a, active, positive, fits),
        Equal.trans(Cmp, reverse(ca), reverse(cb), db, Equal.cong(Cmp, Cmp, n => reverse(n), ca, cb,
          SliceLaws.codec_roof_contact_above_cut(left, right, sprite, Laws.cut(sprite), Laws.contact(raw, shift), upper, above)),
          Equal.sym(Cmp, db, reverse(cb), distance_cmp(raw, shift, b, active, positive, fits))))

def erased_cmp(+raw: U32, +shift: Nat, +left: U32, +right: U32,
  +active: {U32.is_zero(raw) == False{} : Bool}, +positive: {Nat.is_lt(0n, shift) == True{} : Bool},
  +fits: {Nat.is_le(shift, 28n+Game.bottom(raw)) == True{} : Bool},
  upper: {U32.shrn(left, Laws.cut(Laws.landed(raw, shift))) == U32.shrn(right, Laws.cut(Laws.landed(raw, shift))) : U32},
  band: Band.Band(raw, shift, Laws.cut(Laws.landed(raw, shift)))) ->
  {Nat.cmp(Game.distance(raw, U32.and(left, U32.not(Laws.landed(raw, shift)))), shift) ==
    Nat.cmp(Game.distance(raw, U32.and(right, U32.not(Laws.landed(raw, shift)))), shift) : Cmp}:
  (_, split) = band
  compare_on_side(raw, shift, left, right, active, positive, fits, upper, split)

def Laws.codec_roof_five_cell_distance(left, right, raw, shift, positive, active, fits, height, upper):
  erased_cmp(raw, shift, left, right, active, positive, fits,
    cut_matches(left, right, Laws.landed(raw, shift), height, upper), Laws.codec_roof_five_cell_band(raw, shift))
