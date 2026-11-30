import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as Game
import ../Tetris/Placement.bend as Place
import ../Tetris/Policy.bend as Move
import ../Tetris/Predecessor.bend as Actions
import ../Tetris/State.bend as State
import ./Arithmetic.bend as A
import ./CapPersistence.bend as Cut
import ./CodecReachability.bend as History
import ./CodecReachabilityLaws.bend as HistoryLaws
import ./CodecRoof.bend as Height
import ./CodecRoofLocalLaws.bend as Laws
import ./Collision.bend as Collision
import ./Equality.bend as Eq
import ./Height.bend as WordHeight
import ./Horizontal.bend as Horizontal
import ./InverseGrid.bend as Inverse
import ./LandedSupport.bend as Support
import ./Limits.bend as Limits
import ./OverflowAttribution.bend as Overflow
import ./ParentRestore.bend as Restore
import ./Policy.bend as Logic
import ./Predecessor.bend as Legal
import ./Shift.bend as Shift
import ./WordEquality.bend as WordEq

def eq_nat(+n: Nat) -> {Nat.is_eq(n, n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: eq_nat(k)

def contains_bits(+n: Nat, +old: Word(n), +lane: Word(n)) ->
  {Word.and(n, Word.or(n, old, lane), lane) == lane : Word(n)}:
  match n old lane:
    case 0n WNil{} WNil{}: {==}
    case 1n+k WCon{False{}, +tail} WCon{False{}, +rest}:
      WordEq.cons(k, False{}, Word.and(k, Word.or(k, tail, rest), rest), rest, contains_bits(k, tail, rest))
    case 1n+k WCon{False{}, +tail} WCon{True{}, +rest}:
      WordEq.cons(k, True{}, Word.and(k, Word.or(k, tail, rest), rest), rest, contains_bits(k, tail, rest))
    case 1n+k WCon{True{}, +tail} WCon{False{}, +rest}:
      WordEq.cons(k, False{}, Word.and(k, Word.or(k, tail, rest), rest), rest, contains_bits(k, tail, rest))
    case 1n+k WCon{True{}, +tail} WCon{True{}, +rest}:
      WordEq.cons(k, True{}, Word.and(k, Word.or(k, tail, rest), rest), rest, contains_bits(k, tail, rest))

def contains(+old: U32, +lane: U32) ->
  {U32.is_eq(U32.and(U32.or(old, lane), lane), lane) == True{} : Bool}:
  match old lane:
    case U32{+a} U32{+b}:
      Equal.trans(Bool, U32.is_eq(U32.and(U32.or(old, lane), lane), lane), U32.is_eq(lane, lane), True{},
        Equal.cong(U32, Bool, word => U32.is_eq(word, lane), U32.and(U32.or(old, lane), lane), lane,
          WordEq.u32(Word.and(32n, Word.or(32n, a, b), b), b, contains_bits(32n, a, b))), Eq.column_refl(lane))

def matching_lane(+old: U32, +lane: U32, +zero: Bool, +flag: {U32.is_zero(lane) == zero : Bool}, support: Support.ColumnSupport(old, lane)) ->
  {Roof.lane_ok(U32.or(old, lane), lane) == True{} : Bool}:
  match zero:
    case True{}:
      %Equal.sym(Bool, U32.is_zero(lane), True{}, flag) :
        {Bool.or(_, Bool.and(Nat.is_eq(Game.height(U32.or(old, lane)), Game.height(lane)),
          U32.is_eq(U32.and(U32.or(old, lane), lane), lane))) == True{} : Bool}
      {==}
    case False{}:
      %Equal.sym(Bool, U32.is_zero(lane), False{}, flag) :
        {Bool.or(_, Bool.and(Nat.is_eq(Game.height(U32.or(old, lane)), Game.height(lane)),
          U32.is_eq(U32.and(U32.or(old, lane), lane), lane))) == True{} : Bool}
      +same = Height.lane_height(old, lane, flag, support, Cut.cut(Game.height(lane), Game.height(old)))
      Logic.and_intro(Nat.is_eq(Game.height(U32.or(old, lane)), Game.height(lane)), U32.is_eq(U32.and(U32.or(old, lane), lane), lane),
        Equal.trans(Bool, Nat.is_eq(Game.height(U32.or(old, lane)), Game.height(lane)), Nat.is_eq(Game.height(lane), Game.height(lane)), True{},
          Equal.cong(Nat, Bool, h => Nat.is_eq(h, Game.height(lane)), Game.height(U32.or(old, lane)), Game.height(lane), same), eq_nat(Game.height(lane))),
        contains(old, lane))

def matching_window(+old: Game.Window4, +sprite: Game.Window4, support: Support.WindowSupport(old, sprite)) ->
  {Roof.window_ok(Place.or_window(old, sprite), sprite) == True{} : Bool}:
  match old sprite:
    case Game.Window4{+a, +b, +c, +d} Game.Window4{+p, +q, +r, +s}:
      (ap, bq, cr, ds) = support
      +m = Roof.lane_ok(U32.or(a, p), p)
      +n = Roof.lane_ok(U32.or(b, q), q)
      +o = Roof.lane_ok(U32.or(c, r), r)
      +t = Roof.lane_ok(U32.or(d, s), s)
      Logic.and_intro(m, Bool.and(n, Bool.and(o, t)), matching_lane(a, p, U32.is_zero(p), {==}, ap),
        Logic.and_intro(n, Bool.and(o, t), matching_lane(b, q, U32.is_zero(q), {==}, bq),
          Logic.and_intro(o, t, matching_lane(c, r, U32.is_zero(r), {==}, cr), matching_lane(d, s, U32.is_zero(s), {==}, ds))))

def erase_union(+old: Game.Window4, +sprite: Game.Window4, disjoint: Place.WindowDisjoint(old, sprite)) ->
  {Roof.erase_window(Place.or_window(old, sprite), sprite) == old : Game.Window4}:
  match old sprite:
    case Game.Window4{+a, +b, +c, +d} Game.Window4{+p, +q, +r, +s}:
      (ap, bq, cr, ds) = disjoint
      %Equal.sym(U32, U32.and(U32.or(a, p), U32.not(p)), a, Restore.column(a, p, ap)) :
        {Game.Window4{_, U32.and(U32.or(b, q), U32.not(q)), U32.and(U32.or(c, r), U32.not(r)), U32.and(U32.or(d, s), U32.not(s))} == Game.Window4{a, b, c, d} : Game.Window4}
      %Equal.sym(U32, U32.and(U32.or(b, q), U32.not(q)), b, Restore.column(b, q, bq)) :
        {Game.Window4{a, _, U32.and(U32.or(c, r), U32.not(r)), U32.and(U32.or(d, s), U32.not(s))} == Game.Window4{a, b, c, d} : Game.Window4}
      %Equal.sym(U32, U32.and(U32.or(c, r), U32.not(r)), c, Restore.column(c, r, cr)) :
        {Game.Window4{a, b, _, U32.and(U32.or(d, s), U32.not(s))} == Game.Window4{a, b, c, d} : Game.Window4}
      %Equal.sym(U32, U32.and(U32.or(d, s), U32.not(s)), d, Restore.column(d, s, ds)) :
        {Game.Window4{a, b, c, _} == Game.Window4{a, b, c, d} : Game.Window4}
      {==}

def at_actual_shift(+old: Game.Window4, +shape: Game.Shape,
  support: Support.WindowSupport(old, Place.sprite_window(shape, Place.landing_shift(old, shape))),
  disjoint: Place.WindowDisjoint(old, Place.sprite_window(shape, Place.landing_shift(old, shape)))) ->
  {Roof.at_shift(Place.or_window(old, Place.sprite_window(shape, Place.landing_shift(old, shape))),
    shape, Place.landing_shift(old, shape)) == True{} : Bool}:
  +shift = Place.landing_shift(old, shape)
  +sprite = Place.sprite_window(shape, shift)
  +child = Place.or_window(old, sprite)
  +rec = Roof.erase_window(child, sprite)
  +fits = Nat.is_le(shift, Place.empty_shift(shape))
  +matches = Roof.window_ok(child, sprite)
  +contact = Nat.is_eq(shift, Place.landing_shift(rec, shape))
  Logic.and_intro(fits, Bool.and(matches, contact), Shift.upper(old, shape),
    Logic.and_intro(matches, contact, matching_window(old, sprite, support),
      Equal.trans(Bool, contact, Nat.is_eq(shift, shift), True{},
        Equal.cong(Game.Window4, Bool, window => Nat.is_eq(shift, Place.landing_shift(window, shape)), rec, old,
          erase_union(old, sprite, disjoint)), eq_nat(shift))))

def head_window(+shape: Game.Shape, +shift: Nat) ->
  {Roof.left_lane(Place.sprite_window(shape, shift)) == U32.shrn(Roof.left_raw(shape), shift) : U32}:
  match shape:
    case Game.Shape{a, b, c, d, w}: {==}

def anchor_limit(+piece: Game.Piece, +rotation: Game.Rotation) ->
  {Nat.is_le(1n+Place.empty_shift(Game.shape(piece, rotation)), Game.height(Roof.left_raw(Game.shape(piece, rotation)))) == True{} : Bool}:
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

def add_back(+height: Nat, +shift: Nat, within: {Nat.is_le(shift, height) == True{} : Bool}) ->
  {Nat.add(shift, Nat.sub(height, shift)) == height : Nat}:
  match height shift:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({Nat.add(1n+k, 0n) == 0n : Nat}, A.false_true(within))
    case 1n+k 0n: {==}
    case 1n+k 1n+j:
      Equal.cong(Nat, Nat, n => 1n+n, Nat.add(j, Nat.sub(k, j)), k, add_back(k, j, within))

def shift_recovery(+height: Nat, +shift: Nat, within: {Nat.is_le(shift, height) == True{} : Bool}) ->
  {Nat.sub(height, Nat.sub(height, shift)) == shift : Nat}:
  +left = Nat.sub(height, shift)
  %add_back(height, shift, within) : {Nat.sub(_, left) == shift : Nat}
  A.subtract_added(shift, left)

def positive_difference(+height: Nat, +shift: Nat, within: {Nat.is_le(1n+shift, height) == True{} : Bool}) ->
  {Nat.is_lt(0n, Nat.sub(height, shift)) == True{} : Bool}:
  match height shift:
    case 0n _: within
    case 1n+k 0n: {==}
    case 1n+k 1n+j: positive_difference(k, j, within)

def left_union(+old: Game.Window4, +sprite: Game.Window4) ->
  {Roof.left_lane(Place.or_window(old, sprite)) == U32.or(Roof.left_lane(old), Roof.left_lane(sprite)) : U32}:
  match old sprite:
    case Game.Window4{a, b, c, d} Game.Window4{p, q, r, s}: {==}

def left_support(+old: Game.Window4, +sprite: Game.Window4, support: Support.WindowSupport(old, sprite)) ->
  Support.ColumnSupport(Roof.left_lane(old), Roof.left_lane(sprite)):
  match old sprite:
    case Game.Window4{a, b, c, d} Game.Window4{p, q, r, s}:
      (left, _, _, _) = support
      left

def height_nonzero(+column: U32, zero: Bool, exact: {U32.is_zero(column) == zero : Bool},
  positive: {Nat.is_lt(0n, Game.height_if(column, zero)) == True{} : Bool}) ->
  {U32.is_zero(column) == False{} : Bool}:
  match zero:
    case False{}: exact
    case True{}: Empty.absurd({U32.is_zero(column) == False{} : Bool}, A.false_true(positive))

def anchor_height(+old: Game.Window4, +sprite: Game.Window4,
  positive: {Nat.is_lt(0n, Game.height(Roof.left_lane(sprite))) == True{} : Bool},
  support: Support.WindowSupport(old, sprite)) ->
  {Game.height(Roof.left_lane(Place.or_window(old, sprite))) == Game.height(Roof.left_lane(sprite)) : Nat}:
  +prior = Roof.left_lane(old)
  +landed = Roof.left_lane(sprite)
  +joined = U32.or(prior, landed)
  Equal.trans(Nat, Game.height(Roof.left_lane(Place.or_window(old, sprite))), Game.height(joined), Game.height(landed),
    Equal.cong(U32, Nat, column => Game.height(column), Roof.left_lane(Place.or_window(old, sprite)), joined, left_union(old, sprite)),
    Height.lane_height(prior, landed, height_nonzero(landed, U32.is_zero(landed), {==}, positive),
      left_support(old, sprite, support), Cut.cut(Game.height(landed), Game.height(prior))))

def actual_candidate(+old: Game.Window4, +piece: Game.Piece, +rotation: Game.Rotation,
  anchor_heights: Place.WindowHeights(old), fit_heights: Place.WindowHeights(old), contact_heights: Place.WindowHeights(old)) ->
  {Roof.candidate(Place.or_window(old, Place.sprite_window(Game.shape(piece, rotation), Place.landing_shift(old, Game.shape(piece, rotation)))),
    Game.shape(piece, rotation)) == True{} : Bool}:
  +shape = Game.shape(piece, rotation)
  +shift = Place.landing_shift(old, shape)
  +sprite = Place.sprite_window(shape, shift)
  +child = Place.or_window(old, sprite)
  +raw = Roof.left_raw(shape)
  +raw_height = Game.height(raw)
  +landed = Roof.left_lane(sprite)
  +height = Game.height(Roof.left_lane(child))
  +exact = Equal.trans(Nat, Game.height(landed), Game.height(U32.shrn(raw, shift)), Nat.sub(raw_height, shift),
    Equal.cong(U32, Nat, c => Game.height(c), landed, U32.shrn(raw, shift), head_window(shape, shift)), WordHeight.shrn(shift, raw))
  +limit = Place.empty_shift(shape)
  +within = A.le_trans(1n+shift, 1n+limit, raw_height, Shift.upper(old, shape), anchor_limit(piece, rotation))
  +positive = positive_difference(raw_height, shift, within)
  +sprite_positive = Equal.trans(Bool, Nat.is_lt(0n, Game.height(landed)), Nat.is_lt(0n, Nat.sub(raw_height, shift)), True{},
    Equal.cong(Nat, Bool, h => Nat.is_lt(0n, h), Game.height(landed), Nat.sub(raw_height, shift), exact), positive)
  +matched = Equal.trans(Nat, height, Game.height(landed), Nat.sub(raw_height, shift),
    anchor_height(old, sprite, sprite_positive, Support.window(old, shape, Support.canonical_encoding(piece, rotation), anchor_heights)), exact)
  +infer = Equal.trans(Nat, Nat.sub(raw_height, height), Nat.sub(raw_height, Nat.sub(raw_height, shift)), shift,
    Equal.cong(Nat, Nat, h => Nat.sub(raw_height, h), height, Nat.sub(raw_height, shift), matched),
    shift_recovery(raw_height, shift, A.le_trans(shift, 1n+shift, raw_height, A.le_step(shift, shift, A.le_refl(shift)), within)))
  Logic.and_intro(Nat.is_lt(0n, height), Roof.at_shift(child, shape, Nat.sub(raw_height, height)),
    Equal.trans(Bool, Nat.is_lt(0n, height), Nat.is_lt(0n, Nat.sub(raw_height, shift)), True{},
      Equal.cong(Nat, Bool, h => Nat.is_lt(0n, h), height, Nat.sub(raw_height, shift), matched), positive),
    Equal.trans(Bool, Roof.at_shift(child, shape, Nat.sub(raw_height, height)), Roof.at_shift(child, shape, shift), True{},
      Equal.cong(Nat, Bool, d => Roof.at_shift(child, shape, d), Nat.sub(raw_height, height), shift, infer),
      at_actual_shift(old, shape, Support.window(old, shape, Support.canonical_encoding(piece, rotation), fit_heights),
        Collision.window(old, piece, rotation, contact_heights))))

def read_or(+origin: Nat, +left: Game.Board, +right: Game.Board) ->
  {Game.read_window(origin, Place.or_board(left, right)) ==
    Place.or_window(Game.read_window(origin, left), Game.read_window(origin, right)) : Game.Window4}:
  match origin left right:
    case 0n Game.Board{a, b, c, d, e, f, g, h, i, j} Game.Board{p, q, r, s, t, u, v, w, x, y}: {==}
    case 1n Game.Board{a, b, c, d, e, f, g, h, i, j} Game.Board{p, q, r, s, t, u, v, w, x, y}: {==}
    case 2n Game.Board{a, b, c, d, e, f, g, h, i, j} Game.Board{p, q, r, s, t, u, v, w, x, y}: {==}
    case 3n Game.Board{a, b, c, d, e, f, g, h, i, j} Game.Board{p, q, r, s, t, u, v, w, x, y}: {==}
    case 4n Game.Board{a, b, c, d, e, f, g, h, i, j} Game.Board{p, q, r, s, t, u, v, w, x, y}: {==}
    case 5n Game.Board{a, b, c, d, e, f, g, h, i, j} Game.Board{p, q, r, s, t, u, v, w, x, y}: {==}
    case 6n Game.Board{a, b, c, d, e, f, g, h, i, j} Game.Board{p, q, r, s, t, u, v, w, x, y}: {==}
    case 7n Game.Board{a, b, c, d, e, f, g, h, i, j} Game.Board{p, q, r, s, t, u, v, w, x, y}: {==}
    case 8n Game.Board{a, b, c, d, e, f, g, h, i, j} Game.Board{p, q, r, s, t, u, v, w, x, y}: {==}
    case 9n Game.Board{a, b, c, d, e, f, g, h, i, j} Game.Board{p, q, r, s, t, u, v, w, x, y}: {==}
    case 10n+k Game.Board{a, b, c, d, e, f, g, h, i, j} Game.Board{p, q, r, s, t, u, v, w, x, y}: {==}

def read_sprite(+origin: Nat, +sprite: Game.Window4, fits: Place.FitsWindow(origin, sprite)) ->
  {Game.read_window(origin, Game.put_window(origin, Game.empty(), sprite)) == sprite : Game.Window4}:
  match origin sprite:
    case 0n Game.Window4{a, b, c, d}: {==}
    case 1n Game.Window4{a, b, c, d}: {==}
    case 2n Game.Window4{a, b, c, d}: {==}
    case 3n Game.Window4{a, b, c, d}: {==}
    case 4n Game.Window4{a, b, c, d}: {==}
    case 5n Game.Window4{a, b, c, d}: {==}
    case 6n Game.Window4{a, b, c, d}: {==}
    case 7n Game.Window4{+a, +b, +c, +d}:
      %Equal.sym(U32, d, 0, fits) : {Game.read_window(7n, Game.put_window(7n, Game.empty(), Game.Window4{a, b, c, _})) == Game.Window4{a, b, c, _} : Game.Window4}
      {==}
    case 8n Game.Window4{+a, +b, +c, +d}:
      (clip_c, clip_d) = fits
      %Equal.sym(U32, c, 0, clip_c) : {Game.read_window(8n, Game.put_window(8n, Game.empty(), Game.Window4{a, b, _, d})) == Game.Window4{a, b, _, d} : Game.Window4}
      %Equal.sym(U32, d, 0, clip_d) : {Game.read_window(8n, Game.put_window(8n, Game.empty(), Game.Window4{a, b, 0, _})) == Game.Window4{a, b, 0, _} : Game.Window4}
      {==}
    case 9n Game.Window4{+a, +b, +c, +d}:
      (clip_b, clip_c, clip_d) = fits
      %Equal.sym(U32, b, 0, clip_b) : {Game.read_window(9n, Game.put_window(9n, Game.empty(), Game.Window4{a, _, c, d})) == Game.Window4{a, _, c, d} : Game.Window4}
      %Equal.sym(U32, c, 0, clip_c) : {Game.read_window(9n, Game.put_window(9n, Game.empty(), Game.Window4{a, 0, _, d})) == Game.Window4{a, 0, _, d} : Game.Window4}
      %Equal.sym(U32, d, 0, clip_d) : {Game.read_window(9n, Game.put_window(9n, Game.empty(), Game.Window4{a, 0, 0, _})) == Game.Window4{a, 0, 0, _} : Game.Window4}
      {==}
    case 10n+k Game.Window4{+a, +b, +c, +d}:
      (clip_a, clip_b, clip_c, clip_d) = fits
      %Equal.sym(U32, a, 0, clip_a) : {Game.read_window(10n+k, Game.put_window(10n+k, Game.empty(), Game.Window4{_, b, c, d})) == Game.Window4{_, b, c, d} : Game.Window4}
      %Equal.sym(U32, b, 0, clip_b) : {Game.read_window(10n+k, Game.put_window(10n+k, Game.empty(), Game.Window4{0, _, c, d})) == Game.Window4{0, _, c, d} : Game.Window4}
      %Equal.sym(U32, c, 0, clip_c) : {Game.read_window(10n+k, Game.put_window(10n+k, Game.empty(), Game.Window4{0, 0, _, d})) == Game.Window4{0, 0, _, d} : Game.Window4}
      %Equal.sym(U32, d, 0, clip_d) : {Game.read_window(10n+k, Game.put_window(10n+k, Game.empty(), Game.Window4{0, 0, 0, _})) == Game.Window4{0, 0, 0, _} : Game.Window4}
      {==}

def placed_window(+parent: Game.Board, +origin: Nat, +sprite: Game.Window4, fits: Place.FitsWindow(origin, sprite)) ->
  {Game.read_window(origin, Place.or_board(parent, Game.put_window(origin, Game.empty(), sprite))) ==
    Place.or_window(Game.read_window(origin, parent), sprite) : Game.Window4}:
  +placed = Game.put_window(origin, Game.empty(), sprite)
  +old = Game.read_window(origin, parent)
  +landed = Game.read_window(origin, placed)
  Equal.trans(Game.Window4, Game.read_window(origin, Place.or_board(parent, placed)),
    Place.or_window(old, landed), Place.or_window(old, sprite), read_or(origin, parent, placed),
    Equal.cong(Game.Window4, Game.Window4, lane => Place.or_window(old, lane), landed, sprite, read_sprite(origin, sprite, fits)))

def zero_outcome(+parent: Game.State, +piece: Game.Piece, +rotation: Game.Rotation, +origin: Nat, +next: Game.State, +lines: Nat,
  +normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32},
  +live: {Game.is_lost(State.state_board(parent)) == False{} : Bool},
  +played: {State.play_draw(Game.draw(parent, piece), rotation, origin) == Game.Played{next, lines} : Game.Outcome},
  gap: {Roof.gapped(State.state_board(next)) == True{} : Bool}) ->
  {State.play_draw(Game.draw(parent, piece), rotation, origin) == Game.Played{next, 0n} : Game.Outcome}:
  +flag = Cells.row_at_most_one_run(Cells.row_observation(State.state_board(next), 19n))
  Equal.trans(Game.Outcome, State.play_draw(Game.draw(parent, piece), rotation, origin), Game.Played{next, lines},
    Game.Played{next, 0n}, played, Equal.cong(Nat, Game.Outcome, count => Game.Played{next, count}, lines, 0n,
      Overflow.successful_draw_row_19_gap_implies_zero_lines(parent, piece, rotation, origin, next, lines,
        live, normalized, played, Logic.not_true(flag, gap))))

def at_successor(+parent: Game.State, +piece: Game.Piece, +rotation: Game.Rotation, +origin: Nat, +next: Game.State,
  +fits: {Nat.is_le(origin, Nat.sub(10n, Place.shape_width(Game.shape(piece, rotation)))) == True{} : Bool},
  +normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32},
  +live: {Game.is_lost(State.state_board(parent)) == False{} : Bool},
  +zero: {State.play_draw(Game.draw(parent, piece), rotation, origin) == Game.Played{next, 0n} : Game.Outcome}) ->
  {Roof.candidate(Game.read_window(origin, State.state_board(next)), Game.shape(piece, rotation)) == True{} : Bool}:
  +board = State.state_board(parent)
  +child = State.state_board(next)
  +old = Game.read_window(origin, board)
  +shape = Game.shape(piece, rotation)
  +shift = Place.landing_shift(old, shape)
  +sprite = Place.sprite_window(shape, shift)
  +placed = Place.or_board(board, Place.sprite(board, shape, origin))
  +expected = Place.or_window(old, sprite)
  +exact = Equal.trans(Game.Window4, Game.read_window(origin, child), Game.read_window(origin, placed), expected,
    Equal.cong(Game.Board, Game.Window4, state => Game.read_window(origin, state), child, placed,
      Inverse.successful_zero_clear_union(parent, piece, rotation, origin, next, normalized, zero)),
    placed_window(board, origin, sprite, Horizontal.canonical_fit(piece, rotation, origin, shift, fits)))
  Equal.trans(Bool, Roof.candidate(Game.read_window(origin, child), shape), Roof.candidate(expected, shape), True{},
    Equal.cong(Game.Window4, Bool, window => Roof.candidate(window, shape), Game.read_window(origin, child), expected, exact),
    actual_candidate(old, piece, rotation, Limits.window_of_live(origin, board, live),
      Limits.window_of_live(origin, board, live), Limits.window_of_live(origin, board, live)))

def found(+board: Game.Board, +piece: Game.Piece, +move: Move.AtlasMove,
  in_actions: Actions.ActionMember(move, Actions.actions(piece)),
  accepted: {Roof.at_move(Roof.Query{board, piece}, move) == True{} : Bool}) ->
  {Roof.possible(board) == True{} : Bool}:
  History.any_member(~Game.Piece, ~Game.Board, ~Roof.at_piece, board, piece, Game.pieces(),
    History.all_pieces(piece), History.any_member(~Move.AtlasMove, ~Roof.Query, ~Roof.at_move,
      Roof.Query{board, piece}, move, Actions.actions(piece), in_actions, accepted))

def Laws.codec_roof_local_complete(parent, piece, rotation, origin, next, lines, normalized, live, played, gap):
  +child = State.state_board(next)
  +canonical = Actions.representative_rotation(piece, rotation)
  +window = Game.read_window(origin, child)
  +shape = Game.shape(piece, rotation)
  +rep_shape = Game.shape(piece, canonical)
  +fits = Inverse.successful_draw_fits(parent, piece, rotation, origin, next, lines, played)
  +zero = zero_outcome(parent, piece, rotation, origin, next, lines, normalized, live, played, gap)
  found(child, piece, Move.AtlasMove{canonical, origin}, Legal.actions_complete(piece, rotation, origin, fits),
    Equal.trans(Bool, Roof.candidate(window, rep_shape), Roof.candidate(window, shape), True{},
      Equal.cong(Game.Shape, Bool, model => Roof.candidate(window, model), rep_shape, shape, Legal.representative_shape(piece, rotation)),
      at_successor(parent, piece, rotation, origin, next, fits, normalized, live, zero)))

def impossible_arrival(+parent: Game.State, +piece: Game.Piece, +rotation: Game.Rotation, +origin: Nat, +next: Game.State, +lines: Nat,
  +normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32},
  +live: {Game.is_lost(State.state_board(parent)) == False{} : Bool},
  played: {State.play_draw(Game.draw(parent, piece), rotation, origin) == Game.Played{next, lines} : Game.Outcome},
  +excluded: {Roof.excluded(State.state_board(next)) == True{} : Bool}) -> Empty:
  +board = State.state_board(next)
  +gap = Roof.gapped(board)
  +eligible = Roof.possible(board)
  History.deny(eligible, Logic.not_true(eligible, Eq.and_right(gap, Bool.not(eligible), excluded)),
    Laws.codec_roof_local_complete(parent, piece, rotation, origin, next, lines, normalized, live, played,
      Eq.and_left(gap, Bool.not(eligible), excluded)))

def closed() -> HistoryLaws.BackwardClosed(~(board => Roof.excluded(board))):
  parent => piece => rotation => origin => next => lines => normalized => live => bag => packed => played => member =>
    Empty.absurd({Roof.excluded(State.state_board(parent)) == True{} : Bool},
      impossible_arrival(parent, piece, rotation, origin, next, lines, normalized, live, played, member))

def Laws.codec_roof_local_unreachable(records, end, history):
  HistoryLaws.codec_game_history_avoids_closed_family(~(board => Roof.excluded(board)), ~closed(), records, end, {==}, history)
