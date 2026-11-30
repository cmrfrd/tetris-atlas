import Base
import ../Tetris/CodecArithmetic.bend as Arithmetic
import ../Tetris/CodecHoleFree.bend as HoleFree
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./CodecCapGap.bend as GapProofs
import ./CodecCapGapLaws.bend as GapLaws
import ./CodecCapPrefixLaws.bend as Laws
import ./CodecQuery.bend as Query

def exhausted_columns(rows: Nat, +hole: Nat, roles: Gap.Roles, odd: Bool, need_empty: Bool) ->
  {Prefix.weighted(hole, Prefix.Suffix{0n, roles, odd, need_empty}) ==
    Codec.size(Prefix.accept(Prefix.Cursor{rows, hole, Prefix.Boundary{Prefix.Suffix{0n, roles, odd, need_empty}}})) : Nat}:
  match roles odd need_empty:
    case Gap.NeedBoth{} _ _: {==}
    case Gap.NeedSolid{_} _ _: {==}
    case Gap.NeedGap{_} _ _: {==}
    case Gap.Rejected{} _ _: {==}
    case Gap.Complete{} False{} False{}: {==}
    case Gap.Complete{} False{} True{}: {==}
    case Gap.Complete{} True{} False{}: {==}
    case Gap.Complete{} True{} True{}: {==}

def Laws.codec_cap_prefix_terminal_exact(cursor, done):
  match cursor:
    case Prefix.Cursor{rows, hole, Prefix.Boundary{Prefix.Suffix{0n, roles, odd, need_empty}}}:
      exhausted_columns(rows, hole, roles, odd, need_empty)
    case Prefix.Cursor{_, _, Prefix.Dead{}}: {==}
    case Prefix.Cursor{_, _, Prefix.Boundary{Prefix.Suffix{1n+_, _, _, _}}}:
      Empty.absurd({Prefix.mass(cursor) == Codec.size(Prefix.accept(cursor)) : Nat}, A.false_true(done))
    case Prefix.Cursor{_, _, Prefix.OpenOrdinary{_, _}}:
      Empty.absurd({Prefix.mass(cursor) == Codec.size(Prefix.accept(cursor)) : Nat}, A.false_true(done))
    case Prefix.Cursor{_, _, Prefix.FilledOrdinary{_, _}}:
      Empty.absurd({Prefix.mass(cursor) == Codec.size(Prefix.accept(cursor)) : Nat}, A.false_true(done))
    case Prefix.Cursor{_, _, Prefix.Cap{_, _}}:
      Empty.absurd({Prefix.mass(cursor) == Codec.size(Prefix.accept(cursor)) : Nat}, A.false_true(done))

def cap_close_weight(+hole: Nat, +prefix: Gap.FixedCapPrefix, +suffix: Prefix.Suffix) ->
  {Prefix.cap_mass(hole, prefix, suffix) == Prefix.scan_mass(hole, Prefix.cap_or_close(prefix, suffix)) : Nat}:
  match prefix suffix:
    case Gap.Above{_} _: {==}
    case Gap.Solid{1n+_} _: {==}
    case Gap.Gapped{1n+_, _} _: {==}
    case Gap.CapDead{} Prefix.Suffix{_, _, _, _}: {==}
    case Gap.Solid{0n} Prefix.Suffix{_, _, _, _}: {==}
    case Gap.Gapped{0n, False{}} Prefix.Suffix{columns, +roles, +odd, +need_empty}:
      GapLaws.codec_cap_gap_fixed_y_cap_gapped_terminal_exact(hole, False{},
        Prefix.weighted(hole, Prefix.Suffix{columns, Gap.solid_column(roles), odd, need_empty}),
        Prefix.weighted(hole, Prefix.Suffix{columns, Gap.gap_column(roles), odd, need_empty}))
    case Gap.Gapped{0n, True{}} Prefix.Suffix{+columns, +roles, +odd, +need_empty}:
      GapLaws.codec_cap_gap_fixed_y_cap_gapped_terminal_exact(hole, True{},
        Prefix.weighted(hole, Prefix.Suffix{columns, Gap.solid_column(roles), odd, need_empty}),
        Prefix.weighted(hole, Prefix.Suffix{columns, Gap.gap_column(roles), odd, need_empty}))

def Laws.codec_cap_prefix_cap_partition(rows, hole, prefix, suffix, readable):
  match suffix:
    case Prefix.Suffix{+columns, +roles, +odd, +need_empty}:
      +solid = Prefix.weighted(hole, Prefix.Suffix{columns, Gap.solid_column(roles), odd, need_empty})
      +gap = Prefix.weighted(hole, Prefix.Suffix{columns, Gap.gap_column(roles), odd, need_empty})
      +zero = Gap.fixed_y_cap_step(hole, prefix, False{})
      +one = Gap.fixed_y_cap_step(hole, prefix, True{})
      +z = Prefix.cap_mass(hole, zero, suffix)
      +o = Prefix.cap_mass(hole, one, suffix)
      +zc = Prefix.scan_mass(hole, Prefix.cap_or_close(zero, suffix))
      +oc = Prefix.scan_mass(hole, Prefix.cap_or_close(one, suffix))
      Equal.trans(Nat, Prefix.cap_mass(hole, prefix, suffix), Nat.add(z, o), Nat.add(zc, oc),
        GapLaws.codec_cap_gap_fixed_y_cap_bit_split_exact(hole, prefix, solid, gap, readable),
        Query.sum_exact(z, o, zc, oc, cap_close_weight(hole, zero, suffix),
          cap_close_weight(hole, one, suffix)))

def minimum_is_right(+a: Nat, +b: Nat, le: {Nat.is_le(b, a) == True{} : Bool}) ->
  {Nat.min(a, b) == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({Nat.min(a, b) == b : Nat}, A.false_true(le))
    case 1n+k 0n: {==}
    case 1n+k 1n+j:
      %minimum_is_right(k, j, le) : {1n+Nat.min(k, j) == 1n+_ : Nat}
      {==}

def Laws.codec_cap_prefix_boundary_partition(rows, hole, fits, columns, roles, odd, need_empty):
  match rows:
    case 0n: Empty.absurd(Laws.Partition(rows, hole, Prefix.Boundary{Prefix.Suffix{1n+columns, roles, odd, need_empty}}), A.false_true(fits))
    case 1n: Empty.absurd(Laws.Partition(rows, hole, Prefix.Boundary{Prefix.Suffix{1n+columns, roles, odd, need_empty}}), A.false_true(fits))
    case 2n+upper:
      +suffix : Prefix.Suffix = Prefix.Suffix{1n+columns, roles, odd, need_empty}
      +above = Nat.sub(upper, hole)
      +rest : Prefix.Suffix = Prefix.Suffix{columns, roles, odd, need_empty}
      +open = Gap.open_column_weight(hole, hole, hole, columns, roles, odd, need_empty)
      +cap = Prefix.cap_mass(hole, Gap.Above{above}, rest)
      +clamped = Prefix.open_mass(hole, 1n+upper, rest)
      +open_exact = Equal.cong(Nat, Nat,
        cap_height => Gap.open_column_weight(cap_height, hole, hole, columns, roles, odd, need_empty),
        Nat.min(1n+upper, hole), hole, minimum_is_right(1n+upper, hole, A.le_step(hole, upper, fits)))
      Equal.trans(Nat, Prefix.weighted(hole, suffix), Nat.add(open, cap), Nat.add(clamped, cap),
        GapLaws.codec_cap_gap_fixed_y_top_bit_partition_exact(hole, above, columns, roles, odd, need_empty),
        Query.sum_exact(open, cap, clamped, cap, Equal.sym(Nat, clamped, open, open_exact), {==}))

def scaled_empty_height(+hole: Nat, +ordinary: Nat, caps: Nat, +odd: Bool, +need_empty: Bool) ->
  {Gap.open_role_weight(0n, hole, ordinary, caps, odd, need_empty) ==
    Gap.weighted_height_count(hole, caps, ordinary, odd, False{}) : Nat}:
  match caps:
    case 0n: {==}
    case 1n+c: {==}

def open_zero_height(+hole: Nat, +suffix: Prefix.Suffix) ->
  {Prefix.open_mass(hole, 0n, suffix) == Prefix.scan_mass(hole, Prefix.close_empty(suffix)) : Nat}:
  match suffix:
    case Prefix.Suffix{+columns, +roles, +odd, +need_empty}:
      match columns roles:
        case 0n Gap.NeedBoth{}: {==}
        case 1n Gap.NeedBoth{}: {==}
        case 2n+ordinary Gap.NeedBoth{}:
          scaled_empty_height(hole, ordinary, Gap.column_count(columns, roles, hole), odd, need_empty)
        case 0n Gap.NeedSolid{_}: {==}
        case 1n+ordinary Gap.NeedSolid{_}:
          scaled_empty_height(hole, ordinary, Gap.column_count(columns, Gap.NeedSolid{False{}}, hole), odd, need_empty)
        case 0n Gap.NeedGap{_}: {==}
        case 1n+ordinary Gap.NeedGap{_}:
          scaled_empty_height(hole, ordinary, Gap.column_count(columns, Gap.NeedGap{False{}}, hole), odd, need_empty)
        case _ Gap.Complete{}:
          scaled_empty_height(hole, columns, 1n, odd, need_empty)
        case _ Gap.Rejected{}: {==}

def open_close_weight(+hole: Nat, remaining: Nat, +suffix: Prefix.Suffix) ->
  {Prefix.open_mass(hole, remaining, suffix) ==
    Prefix.scan_mass(hole, Prefix.open_or_empty(remaining, suffix)) : Nat}:
  match remaining:
    case 0n: open_zero_height(hole, suffix)
    case 1n+r: {==}

def forced_close_weight(+hole: Nat, remaining: Nat, +suffix: Prefix.Suffix) ->
  {Prefix.weighted(hole, suffix) ==
    Prefix.scan_mass(hole, Prefix.filled_or_close(remaining, suffix)) : Nat}:
  match remaining:
    case 0n: {==}
    case 1n+r: {==}

def scaled_positive_split(+r: Nat, +hole: Nat, +ordinary: Nat, caps: Nat,
  +odd: Bool, +need_empty: Bool, +bounded: {Nat.is_le(1n+r, hole) == True{} : Bool}) ->
  {Gap.open_role_weight(1n+r, hole, ordinary, caps, odd, need_empty) ==
    Nat.add(Gap.open_role_weight(r, hole, ordinary, caps, odd, need_empty),
      Gap.weighted_height_count(hole, caps, ordinary, HoleFree.flip(odd, Arithmetic.odd_rows(1n+r)),
        need_empty)) : Nat}:
  match caps:
    case 0n: {==}
    case 1n+c:
      GapLaws.codec_cap_gap_height_prefix_bit_split_exact(r, hole, bounded, ordinary, caps, odd, need_empty)

def open_height_splits(+r: Nat, +hole: Nat, +columns: Nat, +roles: Gap.Roles,
  +odd: Bool, +need_empty: Bool, +bounded: {Nat.is_le(1n+r, hole) == True{} : Bool}) ->
  {Gap.open_column_weight(1n+r, hole, hole, columns, roles, odd, need_empty) ==
    Nat.add(Gap.open_column_weight(r, hole, hole, columns, roles, odd, need_empty),
      Prefix.weighted(hole, Prefix.Suffix{columns, Gap.empty_column(roles),
        HoleFree.flip(odd, Arithmetic.odd_rows(1n+r)), need_empty})) : Nat}:
  match columns roles:
    case 0n Gap.NeedBoth{}: {==}
    case 1n Gap.NeedBoth{}: {==}
    case 2n+ordinary Gap.NeedBoth{}:
      scaled_positive_split(r, hole, ordinary, Gap.column_count(columns, roles, hole), odd, need_empty, bounded)
    case 0n Gap.NeedSolid{_}: {==}
    case 1n+ordinary Gap.NeedSolid{_}:
      scaled_positive_split(r, hole, ordinary, Gap.column_count(columns, Gap.NeedSolid{False{}}, hole),
        odd, need_empty, bounded)
    case 0n Gap.NeedGap{_}: {==}
    case 1n+ordinary Gap.NeedGap{_}:
      scaled_positive_split(r, hole, ordinary, Gap.column_count(columns, Gap.NeedGap{False{}}, hole),
        odd, need_empty, bounded)
    case _ Gap.Complete{}:
      scaled_positive_split(r, hole, columns, 1n, odd, need_empty, bounded)
    case _ Gap.Rejected{}: {==}

def minimum_is_left(+a: Nat, +b: Nat, le: {Nat.is_le(a, b) == True{} : Bool}) ->
  {Nat.min(a, b) == a : Nat}:
  match a b:
    case 0n _: {==}
    case 1n+k 0n: Empty.absurd({Nat.min(a, b) == a : Nat}, A.false_true(le))
    case 1n+k 1n+j:
      %minimum_is_left(k, j, le) : {1n+Nat.min(k, j) == 1n+_ : Nat}
      {==}

def above_height_bound(+remaining: Nat, +hole: Nat, too_high: {Nat.is_le(1n+remaining, hole) == False{} : Bool}) ->
  {Nat.is_le(hole, remaining) == True{} : Bool}:
  match remaining hole:
    case r 0n: A.zero_le(r)
    case 0n 1n+h:
      Empty.absurd({Nat.is_le(hole, remaining) == True{} : Bool},
        A.false_true(Equal.trans(Bool, False{}, Nat.is_le(0n, h), True{},
          Equal.sym(Bool, Nat.is_le(0n, h), False{}, too_high), A.zero_le(h))))
    case 1n+r 1n+h: above_height_bound(r, h, too_high)

def unclip_weight(+hole: Nat, +r: Nat, +height: Nat, +columns: Nat, +roles: Gap.Roles,
  +odd: Bool, +need: Bool, exact: {Nat.min(r, hole) == height : Nat}) ->
  {Prefix.open_mass(hole, r, Prefix.Suffix{columns, roles, odd, need}) ==
    Gap.open_column_weight(height, hole, hole, columns, roles, odd, need) : Nat}:
  Equal.cong(Nat, Nat, h => Gap.open_column_weight(h, hole, hole, columns, roles, odd, need),
    Nat.min(r, hole), height, exact)

def bounded_open_partition(+hole: Nat, +r: Nat, +suffix: Prefix.Suffix,
  +bounded: {Nat.is_le(1n+r, hole) == True{} : Bool}) ->
  {Prefix.open_mass(hole, 1n+r, suffix) ==
    Nat.add(Prefix.open_mass(hole, r, suffix),
      Prefix.scan_mass(hole, Prefix.fill_ordinary(r, suffix, True{}))) : Nat}:
  match suffix:
    case Prefix.Suffix{+columns, +roles, +odd, +need}:
      +toggle = HoleFree.flip(odd, Arithmetic.odd_rows(1n+r))
      +filled : Prefix.Suffix = Prefix.Suffix{columns, Gap.empty_column(roles), toggle, need}
      +left = Gap.open_column_weight(r, hole, hole, columns, roles, odd, need)
      +whole = Gap.open_column_weight(1n+r, hole, hole, columns, roles, odd, need)
      +right = Prefix.weighted(hole, filled)
      +actual_left = Prefix.open_mass(hole, r, suffix)
      +actual_right = Prefix.scan_mass(hole, Prefix.fill_ordinary(r, suffix, True{}))
      +left_exact = unclip_weight(hole, r, r, columns, roles, odd, need,
        minimum_is_left(r, hole, A.le_trans(r, 1n+r, hole, A.le_step(r, r, A.le_refl(r)), bounded)))
      Equal.trans(Nat, Prefix.open_mass(hole, 1n+r, suffix), whole, Nat.add(actual_left, actual_right),
        unclip_weight(hole, 1n+r, 1n+r, columns, roles, odd, need, minimum_is_left(1n+r, hole, bounded)),
        Equal.trans(Nat, whole, Nat.add(left, right), Nat.add(actual_left, actual_right),
          open_height_splits(r, hole, columns, roles, odd, need, bounded),
          Query.sum_exact(left, right, actual_left, actual_right,
            Equal.sym(Nat, actual_left, left, left_exact), forced_close_weight(hole, r, filled))))

def clipped_open_partition(+hole: Nat, +r: Nat, +suffix: Prefix.Suffix,
  too_high: {Nat.is_le(1n+r, hole) == False{} : Bool}) ->
  {Prefix.open_mass(hole, 1n+r, suffix) ==
    Nat.add(Prefix.open_mass(hole, r, suffix),
      Prefix.scan_mass(hole, Prefix.fill_ordinary(r, suffix, False{}))) : Nat}:
  match suffix:
    case Prefix.Suffix{+columns, +roles, +odd, +need}:
      +bound = above_height_bound(r, hole, too_high)
      +clamped = Gap.open_column_weight(hole, hole, hole, columns, roles, odd, need)
      +left = Prefix.open_mass(hole, r, suffix)
      Equal.trans(Nat, Prefix.open_mass(hole, 1n+r, suffix), clamped, Nat.add(left, 0n),
        unclip_weight(hole, 1n+r, hole, columns, roles, odd, need,
          minimum_is_right(1n+r, hole, A.le_step(hole, r, bound))),
        Equal.trans(Nat, clamped, left, Nat.add(left, 0n),
          Equal.sym(Nat, left, clamped,
            unclip_weight(hole, r, hole, columns, roles, odd, need, minimum_is_right(r, hole, bound))),
          Equal.sym(Nat, Nat.add(left, 0n), left, A.add_zero(left))))

def ordinary_partition_for(+hole: Nat, +r: Nat, +suffix: Prefix.Suffix, +fits: Bool,
  exact: {Nat.is_le(1n+r, hole) == fits : Bool}) ->
  {Prefix.open_mass(hole, 1n+r, suffix) ==
    Nat.add(Prefix.open_mass(hole, r, suffix), Prefix.scan_mass(hole, Prefix.fill_ordinary(r, suffix, fits))) : Nat}:
  match fits:
    case False{}: clipped_open_partition(hole, r, suffix, exact)
    case True{}: bounded_open_partition(hole, r, suffix, exact)

def Laws.codec_cap_prefix_ordinary_partition(rows, hole, remaining, suffix):
  +r = remaining
  +fits = Nat.is_le(1n+r, hole)
  +parent = Prefix.open_mass(hole, 1n+r, suffix)
  +left = Prefix.open_mass(hole, r, suffix)
  +closed = Prefix.scan_mass(hole, Prefix.open_or_empty(r, suffix))
  +right = Prefix.scan_mass(hole, Prefix.fill_ordinary(r, suffix, fits))
  Equal.trans(Nat, parent, Nat.add(left, right), Nat.add(closed, right),
    ordinary_partition_for(hole, r, suffix, fits, {==}),
    Query.sum_exact(left, right, closed, right, open_close_weight(hole, r, suffix), {==}))

def Laws.codec_cap_prefix_filled_partition(rows, hole, remaining, suffix):
  forced_close_weight(hole, remaining, suffix)
