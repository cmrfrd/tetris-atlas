import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ../Tetris/Placement.bend as Place
import ./Arithmetic.bend as A
import ./CodecRoofBandLaws.bend as Band
import ./CodecRoofBandDecision.bend as Decision
import ./CodecRoofWindowLaws.bend as Laws
import ./Equality.bend as Eq
import ./Height.bend as Height

type Lane<-raw: U32> is Data:
  Unused{zero: {raw == 0 : U32}}
  Used{active: {U32.is_zero(raw) == False{} : Bool},
    bound: {Nat.is_le(29n+Game.bottom(raw), Game.height(Game.packed_cells(raw))) == True{} : Bool}}

def Lanes(shape: Game.Shape) -> Type:
  Game.Shape{a, b, c, d, width} = shape
  Lane<a> & Lane<b> & Lane<c> & Lane<d>

def canonical(+piece: Game.Piece, +rotation: Game.Rotation) -> Lanes(Game.shape(piece, rotation)):
  match piece rotation:
    case Game.O{} _: (Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}}, Unused{{==}})
    case Game.I{} Game.R0{}: (Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}})
    case Game.I{} Game.R90{}: (Used{{==}, {==}}, Unused{{==}}, Unused{{==}}, Unused{{==}})
    case Game.I{} Game.R180{}: (Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}})
    case Game.I{} Game.R270{}: (Used{{==}, {==}}, Unused{{==}}, Unused{{==}}, Unused{{==}})
    case Game.S{} Game.R0{}: (Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}})
    case Game.S{} Game.R90{}: (Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}}, Unused{{==}})
    case Game.S{} Game.R180{}: (Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}})
    case Game.S{} Game.R270{}: (Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}}, Unused{{==}})
    case Game.Z{} Game.R0{}: (Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}})
    case Game.Z{} Game.R90{}: (Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}}, Unused{{==}})
    case Game.Z{} Game.R180{}: (Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}})
    case Game.Z{} Game.R270{}: (Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}}, Unused{{==}})
    case Game.T{} Game.R0{}: (Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}})
    case Game.T{} Game.R90{}: (Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}}, Unused{{==}})
    case Game.T{} Game.R180{}: (Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}})
    case Game.T{} Game.R270{}: (Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}}, Unused{{==}})
    case Game.L{} Game.R0{}: (Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}})
    case Game.L{} Game.R90{}: (Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}}, Unused{{==}})
    case Game.L{} Game.R180{}: (Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}})
    case Game.L{} Game.R270{}: (Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}}, Unused{{==}})
    case Game.J{} Game.R0{}: (Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}})
    case Game.J{} Game.R90{}: (Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}}, Unused{{==}})
    case Game.J{} Game.R180{}: (Used{{==}, {==}}, Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}})
    case Game.J{} Game.R270{}: (Used{{==}, {==}}, Used{{==}, {==}}, Unused{{==}}, Unused{{==}})

def head_height(+piece: Game.Piece, +rotation: Game.Rotation) ->
  {Nat.is_le(21n, Game.height(Roof.left_raw(Game.shape(piece, rotation)))) == True{} : Bool}:
  match piece rotation:
    case Game.O{} _: {==}
    case Game.I{} Game.R0{}: {==}
    case Game.I{} Game.R90{}: {==}
    case Game.I{} Game.R180{}: {==}
    case Game.I{} Game.R270{}: {==}
    case Game.S{} Game.R0{}: {==}
    case Game.S{} Game.R90{}: {==}
    case Game.S{} Game.R180{}: {==}
    case Game.S{} Game.R270{}: {==}
    case Game.Z{} Game.R0{}: {==}
    case Game.Z{} Game.R90{}: {==}
    case Game.Z{} Game.R180{}: {==}
    case Game.Z{} Game.R270{}: {==}
    case Game.T{} Game.R0{}: {==}
    case Game.T{} Game.R90{}: {==}
    case Game.T{} Game.R180{}: {==}
    case Game.T{} Game.R270{}: {==}
    case Game.L{} Game.R0{}: {==}
    case Game.L{} Game.R90{}: {==}
    case Game.L{} Game.R180{}: {==}
    case Game.L{} Game.R270{}: {==}
    case Game.J{} Game.R0{}: {==}
    case Game.J{} Game.R90{}: {==}
    case Game.J{} Game.R180{}: {==}
    case Game.J{} Game.R270{}: {==}

def fit_lane(+left: U32, +right: U32, +raw: U32, +shift: Nat, same: Laws.ColumnSame<left, right>) ->
  {Roof.lane_ok(left, Band.landed(raw, shift)) == Roof.lane_ok(right, Band.landed(raw, shift)) : Bool}:
  Laws.Same{height, upper} = same
  Band.codec_roof_five_cell_fit(left, right, raw, shift, height, upper)

def lane_nonzero(+column: U32, zero: Bool, detects: {U32.is_zero(column) == zero : Bool},
  positive: {Nat.is_lt(0n, Game.height_if(column, zero)) == True{} : Bool}) ->
  {U32.is_zero(column) == False{} : Bool}:
  match zero:
    case True{}: Empty.absurd({U32.is_zero(column) == False{} : Bool}, A.false_true(positive))
    case False{}: detects

def active_distance(+raw: U32, +at: U32, active: {U32.is_zero(raw) == False{} : Bool}) ->
  {Game.distance(raw, at) == Nat.sub(28n+Game.bottom(raw), Game.height(at)) : Nat}:
  Equal.cong(Bool, Nat, on => Game.distance_if(raw, at, on), U32.is_zero(raw), False{}, active)

def landed_nonzero(+raw: U32, +shift: Nat,
  within: {Nat.is_le(shift, 28n+Game.bottom(raw)) == True{} : Bool},
  bound: {Nat.is_le(29n+Game.bottom(raw), Game.height(Game.packed_cells(raw))) == True{} : Bool}) ->
  {U32.is_zero(Band.landed(raw, shift)) == False{} : Bool}:
  +height = Game.height(Game.packed_cells(raw))
  +shifted = Band.landed(raw, shift)
  +before = Nat.sub(height, shift)
  +positive = A.positive_difference(height, shift, A.le_trans(1n+shift, 29n+Game.bottom(raw), height, within, bound))
  +actual = Equal.trans(Bool, Nat.is_lt(0n, Game.height(shifted)), Nat.is_lt(0n, before), True{},
    Equal.cong(Nat, Bool, h => Nat.is_lt(0n, h), Game.height(shifted), before, Height.shrn(shift, Game.packed_cells(raw))), positive)
  lane_nonzero(shifted, U32.is_zero(shifted), {==}, actual)

def fit_height(+child: U32, +sprite: U32, used: {U32.is_zero(sprite) == False{} : Bool},
  fits: {Roof.lane_ok(child, sprite) == True{} : Bool}) -> {Game.height(child) == Game.height(sprite) : Nat}:
  +a = Nat.is_eq(Game.height(child), Game.height(sprite))
  +b = U32.is_eq(U32.and(child, sprite), sprite)
  +yes = Equal.trans(Bool, Bool.and(a, b), Roof.lane_ok(child, sprite), True{},
    Equal.sym(Bool, Roof.lane_ok(child, sprite), Bool.and(a, b),
      Equal.cong(Bool, Bool, zero => Bool.or(zero, Bool.and(a, b)), U32.is_zero(sprite), False{}, used)), fits)
  Decision.eq_nat_sound(Game.height(child), Game.height(sprite), Eq.and_left(a, b, yes))

def cmp_lane(+left: U32, +right: U32, +raw: U32, +shift: Nat,
  +positive: {Nat.is_lt(0n, shift) == True{} : Bool},
  limit: {Nat.is_le(shift, Game.distance(raw, 0)) == True{} : Bool}, lane: Lane<raw>,
  same: Laws.ColumnSame<left, right>, fits: {Roof.lane_ok(left, Band.landed(raw, shift)) == True{} : Bool}) ->
  {Nat.cmp(Game.distance(raw, U32.and(left, U32.not(Band.landed(raw, shift)))), shift) ==
    Nat.cmp(Game.distance(raw, U32.and(right, U32.not(Band.landed(raw, shift)))), shift) : Cmp}:
  match lane:
    case Unused{+zero}:
      +a = Nat.cmp(Game.distance(raw, U32.and(left, U32.not(Band.landed(raw, shift)))), shift)
      +b = Nat.cmp(Game.distance(raw, U32.and(right, U32.not(Band.landed(raw, shift)))), shift)
      +between = Nat.cmp(32n, shift)
      Equal.trans(Cmp, a, between, b,
        Equal.cong(U32, Cmp, component => Nat.cmp(Game.distance(component, U32.and(left, U32.not(Band.landed(component, shift)))), shift),
          raw, 0, zero),
        Equal.sym(Cmp, b, between,
          Equal.cong(U32, Cmp, component => Nat.cmp(Game.distance(component, U32.and(right, U32.not(Band.landed(component, shift)))), shift),
            raw, 0, zero)))
    case Used{+active, bound}:
      Laws.Same{_, upper} = same
      +base : Nat = 28n+Game.bottom(raw)
      +within = A.le_right(shift, Game.distance(raw, 0), base, active_distance(raw, 0, active), limit)
      Band.codec_roof_five_cell_distance(left, right, raw, shift, positive, active, within,
        fit_height(left, Band.landed(raw, shift), landed_nonzero(raw, shift, within, bound), fits), upper)

def cap_eq(b: Cmp) -> Cmp:
  match b:
    case LT{}: LT{}
    case _: EQ{}

def min_cmp(a: Cmp, b: Cmp) -> Cmp:
  match a:
    case LT{}: LT{}
    case EQ{}: cap_eq(b)
    case GT{}: b

def min_cmp_at_lt(+a: Cmp) -> {LT{} == min_cmp(a, LT{}) : Cmp}:
  match a:
    case LT{}: {==}
    case EQ{}: {==}
    case GT{}: {==}

def cmp_min(+shift: Nat, +a: Nat, +b: Nat) ->
  {Nat.cmp(Nat.min(a, b), shift) == min_cmp(Nat.cmp(a, shift), Nat.cmp(b, shift)) : Cmp}:
  match shift a b:
    case 0n 0n 0n: {==}
    case 0n 0n 1n+k: {==}
    case 0n 1n+k 0n: {==}
    case 0n 1n+a 1n+b: {==}
    case 1n+k 0n b: {==}
    case 1n+k 1n+a 0n: min_cmp_at_lt(Nat.cmp(a, k))
    case 1n+k 1n+a 1n+b: cmp_min(k, a, b)

def and_same(+a: Bool, +b: Bool, +c: Bool, +d: Bool, ac: {a == c : Bool}, bd: {b == d : Bool}) ->
  {Bool.and(a, b) == Bool.and(c, d) : Bool}:
  Equal.trans(Bool, Bool.and(a, b), Bool.and(c, b), Bool.and(c, d),
    Equal.cong(Bool, Bool, x => Bool.and(x, b), a, c, ac), Equal.cong(Bool, Bool, x => Bool.and(c, x), b, d, bd))

def join_cmp(+a: Cmp, +b: Cmp, +c: Cmp, +d: Cmp, ac: {a == c : Cmp}, bd: {b == d : Cmp}) ->
  {min_cmp(a, b) == min_cmp(c, d) : Cmp}:
  Equal.trans(Cmp, min_cmp(a, b), min_cmp(c, b), min_cmp(c, d),
    Equal.cong(Cmp, Cmp, x => min_cmp(x, b), a, c, ac), Equal.cong(Cmp, Cmp, x => min_cmp(c, x), b, d, bd))

def cmp_min_same(+shift: Nat, +a: Nat, +b: Nat, +c: Nat, +d: Nat,
  left: {Nat.cmp(a, shift) == Nat.cmp(c, shift) : Cmp}, right: {Nat.cmp(b, shift) == Nat.cmp(d, shift) : Cmp}) ->
  {Nat.cmp(Nat.min(a, b), shift) == Nat.cmp(Nat.min(c, d), shift) : Cmp}:
  +l = Nat.cmp(Nat.min(a, b), shift)
  +r = Nat.cmp(Nat.min(c, d), shift)
  +p = min_cmp(Nat.cmp(a, shift), Nat.cmp(b, shift))
  +q = min_cmp(Nat.cmp(c, shift), Nat.cmp(d, shift))
  Equal.trans(Cmp, l, p, r, cmp_min(shift, a, b),
    Equal.trans(Cmp, p, q, r, join_cmp(Nat.cmp(a, shift), Nat.cmp(b, shift), Nat.cmp(c, shift), Nat.cmp(d, shift), left, right),
      Equal.sym(Cmp, r, q, cmp_min(shift, c, d))))

def min_four(+a: Nat, +b: Nat, +c: Nat, +d: Nat) -> Nat:
  Nat.min(Nat.min(a, b), Nat.min(c, d))

def cmp_four_same(+shift: Nat, +a: Nat, +b: Nat, +c: Nat, +d: Nat, +p: Nat, +q: Nat, +r: Nat, +s: Nat,
  first: {Nat.cmp(a, shift) == Nat.cmp(p, shift) : Cmp}, second: {Nat.cmp(b, shift) == Nat.cmp(q, shift) : Cmp},
  third: {Nat.cmp(c, shift) == Nat.cmp(r, shift) : Cmp}, fourth: {Nat.cmp(d, shift) == Nat.cmp(s, shift) : Cmp}) ->
  {Nat.cmp(min_four(a, b, c, d), shift) == Nat.cmp(min_four(p, q, r, s), shift) : Cmp}:
  cmp_min_same(shift, Nat.min(a, b), Nat.min(c, d), Nat.min(p, q), Nat.min(r, s),
    cmp_min_same(shift, a, b, p, q, first, second), cmp_min_same(shift, c, d, r, s, third, fourth))

def same_root(+shift: Nat, +left: Nat, +right: Nat,
  agree: {Nat.cmp(left, shift) == Nat.cmp(right, shift) : Cmp}) ->
  {Nat.is_eq(shift, left) == Nat.is_eq(shift, right) : Bool}:
  +a = Nat.cmp(left, shift)
  +b = Nat.cmp(right, shift)
  +l = Nat.is_eq(shift, left)
  +r = Nat.is_eq(shift, right)
  Equal.trans(Bool, l, Cmp.is_eq(Decision.reverse(a)), r,
    Equal.cong(Cmp, Bool, c => Cmp.is_eq(c), Nat.cmp(shift, left), Decision.reverse(a), Decision.cmp_reverse(shift, left)),
    Equal.trans(Bool, Cmp.is_eq(Decision.reverse(a)), Cmp.is_eq(Decision.reverse(b)), r,
      Equal.cong(Cmp, Bool, c => Cmp.is_eq(Decision.reverse(c)), a, b, agree),
      Equal.sym(Bool, r, Cmp.is_eq(Decision.reverse(b)),
        Equal.cong(Cmp, Bool, c => Cmp.is_eq(c), Nat.cmp(shift, right), Decision.reverse(b), Decision.cmp_reverse(shift, right)))))

def prior_distance(+raw: U32, +shift: Nat, child: U32) -> Nat:
  Game.distance(raw, U32.and(child, U32.not(Band.landed(raw, shift))))

def fits_below(+shift: Nat, +a: Nat, +b: Nat, +c: Nat, +d: Nat,
  +fits: {Nat.is_le(shift, min_four(a, b, c, d)) == True{} : Bool}) ->
  {Nat.is_le(shift, a) == True{} : Bool} & {Nat.is_le(shift, b) == True{} : Bool} &
    {Nat.is_le(shift, c) == True{} : Bool} & {Nat.is_le(shift, d) == True{} : Bool}:
  +ab = Nat.min(a, b)
  +cd = Nat.min(c, d)
  +m = min_four(a, b, c, d)
  +l = A.le_trans(shift, m, ab, fits, A.min_le_l(ab, cd))
  +r = A.le_trans(shift, m, cd, fits, A.min_le_r(ab, cd))
  (A.le_trans(shift, ab, a, l, A.min_le_l(a, b)), A.le_trans(shift, ab, b, l, A.min_le_r(a, b)),
    A.le_trans(shift, cd, c, r, A.min_le_l(c, d)), A.le_trans(shift, cd, d, r, A.min_le_r(c, d)))

def FitsFour(+a: Bool, +b: Bool, +c: Bool, +d: Bool) -> Type:
  {a == True{} : Bool} & {b == True{} : Bool} & {c == True{} : Bool} & {d == True{} : Bool}

def known_four(+a: Bool, +b: Bool, +c: Bool, +d: Bool,
  +checked: {Bool.and(a, Bool.and(b, Bool.and(c, d))) == True{} : Bool}) -> FitsFour(a, b, c, d):
  +after_a = Eq.and_right(a, Bool.and(b, Bool.and(c, d)), checked)
  +after_b = Eq.and_right(b, Bool.and(c, d), after_a)
  (Eq.and_left(a, Bool.and(b, Bool.and(c, d)), checked), Eq.and_left(b, Bool.and(c, d), after_a),
    Eq.and_left(c, d, after_b), Eq.and_right(c, d, after_b))

def contact_from_parts(+a: U32, +b: U32, +c: U32, +d: U32, +p: U32, +q: U32, +v: U32, +w: U32,
  +x: U32, +y: U32, +z: U32, +t: U32, +shift: Nat, +positive: {Nat.is_lt(0n, shift) == True{} : Bool},
  ax: Lane<x>, by: Lane<y>, cz: Lane<z>, dt: Lane<t>,
  ap: Laws.ColumnSame<a, p>, bq: Laws.ColumnSame<b, q>, cv: Laws.ColumnSame<c, v>, dw: Laws.ColumnSame<d, w>,
  matches: FitsFour(Roof.lane_ok(a, Band.landed(x, shift)), Roof.lane_ok(b, Band.landed(y, shift)),
    Roof.lane_ok(c, Band.landed(z, shift)), Roof.lane_ok(d, Band.landed(t, shift))),
  limits: {Nat.is_le(shift, Game.distance(x, 0)) == True{} : Bool} & {Nat.is_le(shift, Game.distance(y, 0)) == True{} : Bool} &
    {Nat.is_le(shift, Game.distance(z, 0)) == True{} : Bool} & {Nat.is_le(shift, Game.distance(t, 0)) == True{} : Bool}) ->
  {Nat.is_eq(shift, min_four(prior_distance(x, shift, a), prior_distance(y, shift, b), prior_distance(z, shift, c), prior_distance(t, shift, d))) ==
   Nat.is_eq(shift, min_four(prior_distance(x, shift, p), prior_distance(y, shift, q), prior_distance(z, shift, v), prior_distance(t, shift, w))) : Bool}:
  (fa, fb, fc, fd) = matches
  (la, lb, lc, ld) = limits
  +aa = prior_distance(x, shift, a)
  +bb = prior_distance(y, shift, b)
  +cc = prior_distance(z, shift, c)
  +dd = prior_distance(t, shift, d)
  +pp = prior_distance(x, shift, p)
  +qq = prior_distance(y, shift, q)
  +vv = prior_distance(z, shift, v)
  +ww = prior_distance(t, shift, w)
  same_root(shift, min_four(aa, bb, cc, dd), min_four(pp, qq, vv, ww),
    cmp_four_same(shift, aa, bb, cc, dd, pp, qq, vv, ww,
      cmp_lane(a, p, x, shift, positive, la, ax, ap, fa), cmp_lane(b, q, y, shift, positive, lb, by, bq, fb),
      cmp_lane(c, v, z, shift, positive, lc, cz, cv, fc), cmp_lane(d, w, t, shift, positive, ld, dt, dw, fd)))

def adjusted_contact(+l: Game.Window4, +r: Game.Window4, +shape: Game.Shape, +shift: Nat,
  +positive: {Nat.is_lt(0n, shift) == True{} : Bool},
  upper: {Nat.is_le(shift, Place.empty_shift(shape)) == True{} : Bool},
  geometry: Lanes(shape), same: Laws.WindowSame<l, r>,
  window: {Roof.window_ok(l, Place.sprite_window(shape, shift)) == True{} : Bool}) ->
  {Nat.is_eq(shift, Place.landing_shift(Roof.erase_window(l, Place.sprite_window(shape, shift)), shape)) ==
   Nat.is_eq(shift, Place.landing_shift(Roof.erase_window(r, Place.sprite_window(shape, shift)), shape)) : Bool}:
  match l r shape:
    case Game.Window4{+a, +b, +c, +d} Game.Window4{+p, +q, +v, +w} Game.Shape{+x, +y, +z, +t, width}:
      (ax, by, cz, dt) = geometry
      Laws.SameWindow{ap, bq, cv, dw} = same
      +sp = Band.landed(x, shift)
      +sq = Band.landed(y, shift)
      +sr = Band.landed(z, shift)
      +ss = Band.landed(t, shift)
      +fa = Roof.lane_ok(a, sp)
      +fb = Roof.lane_ok(b, sq)
      +fc = Roof.lane_ok(c, sr)
      +fd = Roof.lane_ok(d, ss)
      matches = known_four(fa, fb, fc, fd, window)
      limits = fits_below(shift, Game.distance(x, 0), Game.distance(y, 0), Game.distance(z, 0), Game.distance(t, 0), upper)
      contact_from_parts(a, b, c, d, p, q, v, w, x, y, z, t, shift, positive, ax, by, cz, dt, ap, bq, cv, dw, matches, limits)

def choose_gate(+flag: Bool, +a: Bool, +b: Bool, yes: {flag == True{} : Bool} -> {a == b : Bool}) ->
  {Bool.and(flag, a) == Bool.and(flag, b) : Bool}:
  match flag:
    case False{}: {==}
    case True{}: yes({==})

def gate_pair(+lf: Bool, +rf: Bool, +l: Bool, +r: Bool, +seen: Bool,
  +exact: {lf == seen : Bool}, related: {lf == rf : Bool},
  contact: {lf == True{} : Bool} -> {l == r : Bool}) ->
  {Bool.and(lf, l) == Bool.and(rf, r) : Bool}:
  +right = Equal.trans(Bool, rf, lf, seen, Equal.sym(Bool, lf, rf, related), exact)
  Equal.trans(Bool, Bool.and(lf, l), Bool.and(seen, l), Bool.and(rf, r),
    Equal.cong(Bool, Bool, flag => Bool.and(flag, l), lf, seen, exact),
    Equal.trans(Bool, Bool.and(seen, l), Bool.and(seen, r), Bool.and(rf, r),
      choose_gate(seen, l, r, eq => contact(Equal.trans(Bool, lf, seen, True{}, exact, eq))),
      Equal.cong(Bool, Bool, flag => Bool.and(flag, r), seen, rf, Equal.sym(Bool, rf, seen, right))))

def window_fit(+a: U32, +b: U32, +c: U32, +d: U32, +p: U32, +q: U32, +v: U32, +w: U32,
  +x: U32, +y: U32, +z: U32, +t: U32,
  ap: {Roof.lane_ok(a, x) == Roof.lane_ok(p, x) : Bool}, bq: {Roof.lane_ok(b, y) == Roof.lane_ok(q, y) : Bool},
  cv: {Roof.lane_ok(c, z) == Roof.lane_ok(v, z) : Bool}, dw: {Roof.lane_ok(d, t) == Roof.lane_ok(w, t) : Bool}) ->
  {Roof.window_ok(Game.Window4{a,b,c,d}, Game.Window4{x,y,z,t}) ==
    Roof.window_ok(Game.Window4{p,q,v,w}, Game.Window4{x,y,z,t}) : Bool}:
  +aa = Roof.lane_ok(a, x)
  +bb = Roof.lane_ok(b, y)
  +cc = Roof.lane_ok(c, z)
  +dd = Roof.lane_ok(d, t)
  +pp = Roof.lane_ok(p, x)
  +qq = Roof.lane_ok(q, y)
  +vv = Roof.lane_ok(v, z)
  +ww = Roof.lane_ok(w, t)
  and_same(aa, Bool.and(bb, Bool.and(cc, dd)), pp, Bool.and(qq, Bool.and(vv, ww)), ap,
    and_same(bb, Bool.and(cc, dd), qq, Bool.and(vv, ww), bq, and_same(cc, dd, vv, ww, cv, dw)))

def shift_body(+l: Game.Window4, +r: Game.Window4, +shape: Game.Shape, +shift: Nat,
  +positive: {Nat.is_lt(0n, shift) == True{} : Bool},
  upper: {Nat.is_le(shift, Place.empty_shift(shape)) == True{} : Bool}, geometry: Lanes(shape), same: Laws.WindowSame<l, r>) ->
  {Bool.and(Roof.window_ok(l, Place.sprite_window(shape, shift)),
    Nat.is_eq(shift, Place.landing_shift(Roof.erase_window(l, Place.sprite_window(shape, shift)), shape))) ==
   Bool.and(Roof.window_ok(r, Place.sprite_window(shape, shift)),
    Nat.is_eq(shift, Place.landing_shift(Roof.erase_window(r, Place.sprite_window(shape, shift)), shape))) : Bool}:
  match l r shape:
    case Game.Window4{+a, +b, +c, +d} Game.Window4{+p, +q, +v, +w} Game.Shape{+x, +y, +z, +t, +width}:
      Laws.SameWindow{+ap, +bq, +cv, +dw} = same
      +sprite = Place.sprite_window(shape, shift)
      +lf = Roof.window_ok(l, sprite)
      +rf = Roof.window_ok(r, sprite)
      +ll = Nat.is_eq(shift, Place.landing_shift(Roof.erase_window(l, sprite), shape))
      +rr = Nat.is_eq(shift, Place.landing_shift(Roof.erase_window(r, sprite), shape))
      gate_pair(lf, rf, ll, rr, lf, {==},
        window_fit(a, b, c, d, p, q, v, w, Band.landed(x, shift), Band.landed(y, shift), Band.landed(z, shift), Band.landed(t, shift),
          fit_lane(a, p, x, shift, ap), fit_lane(b, q, y, shift, bq), fit_lane(c, v, z, shift, cv), fit_lane(d, w, t, shift, dw)),
        fits => adjusted_contact(l, r, shape, shift, positive, upper, geometry, Laws.SameWindow{ap, bq, cv, dw}, fits))

def same_shift(+l: Game.Window4, +r: Game.Window4, +shape: Game.Shape, +shift: Nat,
  +positive: {Nat.is_lt(0n, shift) == True{} : Bool}, geometry: Lanes(shape), same: Laws.WindowSame<l, r>) ->
  {Roof.at_shift(l, shape, shift) == Roof.at_shift(r, shape, shift) : Bool}:
  choose_gate(Nat.is_le(shift, Place.empty_shift(shape)),
    Bool.and(Roof.window_ok(l, Place.sprite_window(shape, shift)),
      Nat.is_eq(shift, Place.landing_shift(Roof.erase_window(l, Place.sprite_window(shape, shift)), shape))),
    Bool.and(Roof.window_ok(r, Place.sprite_window(shape, shift)),
      Nat.is_eq(shift, Place.landing_shift(Roof.erase_window(r, Place.sprite_window(shape, shift)), shape))),
    upper => shift_body(l, r, shape, shift, positive, upper, geometry, same))

def same_height(+left: U32, +right: U32, same: Laws.ColumnSame<left, right>) ->
  {Game.height(left) == Game.height(right) : Nat}:
  Laws.Same{height, upper} = same
  height

def same_anchor(+l: Game.Window4, +r: Game.Window4, +piece: Game.Piece, +rotation: Game.Rotation,
  within: {Nat.is_le(Game.height(Roof.left_lane(l)), 20n) == True{} : Bool},
  same: Laws.WindowSame<l, r>) ->
  {Roof.candidate(l, Game.shape(piece, rotation)) == Roof.candidate(r, Game.shape(piece, rotation)) : Bool}:
  match l r:
    case Game.Window4{+a, +b, +c, +d} Game.Window4{+p, +q, +v, +w}:
      Laws.SameWindow{+head, bq, cv, dw} = same
      +shape = Game.shape(piece, rotation)
      +height = Game.height(a)
      +target = Game.height(p)
      +max = Game.height(Roof.left_raw(shape))
      +shift = Nat.sub(max, height)
      +positive = A.positive_difference(max, height, A.le_trans(1n+height, 21n, max, within, head_height(piece, rotation)))
      +reduced = Bool.and(Nat.is_lt(0n, height), Roof.at_shift(r, shape, shift))
      Equal.trans(Bool, Roof.candidate(l, shape), reduced, Roof.candidate(r, shape),
        Equal.cong(Bool, Bool, ok => Bool.and(Nat.is_lt(0n, height), ok), Roof.at_shift(l, shape, shift), Roof.at_shift(r, shape, shift),
          same_shift(l, r, shape, shift, positive, canonical(piece, rotation), Laws.SameWindow{head, bq, cv, dw})),
        Equal.cong(Nat, Bool, h => Bool.and(Nat.is_lt(0n, h), Roof.at_shift(r, shape, Nat.sub(max, h))),
          height, target, same_height(a, p, head)))

def Laws.codec_roof_five_cell_candidate(left, right, piece, rotation, first, same):
  same_anchor(left, right, piece, rotation, first, same)
