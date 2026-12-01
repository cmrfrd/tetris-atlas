import Base
import ../Examples/RunCodecRowSweep.bend as Native
import ./Arithmetic.bend as N
import ./Bits.bend as Bits
import ./CodecBinomial.bend as BinomialProof
import ./CodecBinomialLaws.bend as Binomial
import ./CodecDigits.bend as Digits
import ./CodecFactorOrder.bend as Factor
import ./CodecPacked.bend as PackedOrder
import ./CodecPackedLaws.bend as Packed
import ./CodecQuery.bend as Query
import ./CodecWide.bend as Wide
import ./CodecRowSweepLaws.bend as Laws
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCounting.bend as Count
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecPacked.bend as Slots
import ../Tetris/CodecRowSweep.bend as Sweep

def group_limit(+suffix: Nat) -> Nat:
  1n+Nat.mul(suffix, 2n)

def table_group_limit(+suffix: Nat, +cap: Nat) -> Nat:
  Nat.add(cap, Nat.mul(group_limit(suffix), 1n+cap))

def positive_table_shape(+suffix: Nat, +cap: Nat, +modulus: Nat) ->
  {Sweep.size(Sweep.Limits{suffix, cap, modulus}) == Nat.mul(1n+table_group_limit(suffix, cap), modulus) : Nat}:
  +positive = {1n+group_limit(suffix) : Nat}
  Equal.sym(Nat, Nat.mul(Nat.mul(positive, 1n+cap), modulus), Nat.mul(positive, Nat.mul(1n+cap, modulus)),
    Wide.mul_assoc(positive, 1n+cap, modulus))

def decoded_group(+suffix: Nat, +cap: Nat, +modulus_tail: Nat, +holes: Nat, +residue: Nat, group: Nat & Nat,
  active_ok: {Nat.is_le(Nat.div.go(group), suffix) == True{} : Bool},
  hole_ok: {Nat.is_le(holes, cap) == True{} : Bool}, residue_ok: {Nat.is_le(residue, modulus_tail) == True{} : Bool}) ->
  Laws.decoded_bounds(suffix, cap, modulus_tail, Sweep.recover_group(holes, residue, group)):
  (active, first) = group
  (active_ok, (hole_ok, residue_ok))

def decoded_holes(+suffix: Nat, +cap: Nat, +modulus_tail: Nat, +residue: Nat, parts: Nat & Nat,
  group_ok: {Nat.is_le(Nat.div.go(parts), group_limit(suffix)) == True{} : Bool},
  hole_ok: {Nat.is_le(Nat.mod.go(parts), cap) == True{} : Bool}, residue_ok: {Nat.is_le(residue, modulus_tail) == True{} : Bool}) ->
  Laws.decoded_bounds(suffix, cap, modulus_tail, Sweep.recover_holes(residue, parts)):
  (+group, holes) = parts
  decoded_group(suffix, cap, modulus_tail, holes, residue, Nat.divmod(group, 2n),
    Digits.bounded_quotient(2n, suffix, group, Nat.divmod(group, 2n), Wide.division_exact(1n, group), group_ok), hole_ok, residue_ok)

def decoded_entry(+suffix: Nat, +cap: Nat, +modulus_tail: Nat, parts: Nat & Nat,
  base_ok: {Nat.is_le(Nat.div.go(parts), table_group_limit(suffix, cap)) == True{} : Bool},
  residue_ok: {Nat.is_le(Nat.mod.go(parts), modulus_tail) == True{} : Bool}) ->
  Laws.decoded_bounds(suffix, cap, modulus_tail, Sweep.recover(cap, parts)):
  (+base, residue) = parts
  decoded_holes(suffix, cap, modulus_tail, residue, Nat.divmod(base, 1n+cap),
    Digits.bounded_quotient(1n+cap, group_limit(suffix), base, Nat.divmod(base, 1n+cap), Wide.division_exact(cap, base), base_ok),
    Wide.division_remainder_fits(cap, base), residue_ok)

def Laws.codec_row_sweep_recovered_state_bounded(suffix, cap, modulus_tail, index, fits):
  +modulus = {1n+modulus_tail : Nat}
  +quota = table_group_limit(suffix, cap)
  within = N.le_right(1n+index, Sweep.size(Sweep.Limits{suffix, cap, modulus}), Nat.mul(1n+quota, modulus),
    positive_table_shape(suffix, cap, modulus), fits)
  decoded_entry(suffix, cap, modulus_tail, Nat.divmod(index, modulus),
    Digits.bounded_quotient(modulus, quota, index, Nat.divmod(index, modulus), Wide.division_exact(modulus_tail, index), within),
    Wide.division_remainder_fits(modulus_tail, index))

def flag_bounded(+first: Bool) -> {Nat.is_le(Free.flag(first), 1n) == True{} : Bool}:
  match first:
    case False{}: {==}
    case True{}: {==}

def read_flag(+active: Nat, first: Bool, holes: Nat, residue: Nat) ->
  {Sweep.recover_group(holes, residue, (active, Free.flag(first))) == Sweep.State{active, first, holes, residue} : Sweep.State}:
  match first:
    case False{}: {==}
    case True{}: {==}

def recover_slot_group(+active: Nat, +first: Bool, +holes: Nat, +residue: Nat) ->
  {Sweep.recover_group(holes, residue, Nat.divmod(Slots.join_links(2n, Free.flag(first), active), 2n)) ==
    Sweep.State{active, first, holes, residue} : Sweep.State}:
  +flag = Free.flag(first)
  +group = Slots.join_links(2n, flag, active)
  Equal.trans(Sweep.State, Sweep.recover_group(holes, residue, Nat.divmod(group, 2n)),
    Sweep.recover_group(holes, residue, (active, flag)), Sweep.State{active, first, holes, residue},
    Equal.cong(Nat & Nat, Sweep.State, parts => Sweep.recover_group(holes, residue, parts), Nat.divmod(group, 2n), (active, flag),
      Packed.codec_packed_links_exact(1n, flag, active, flag_bounded(first))), read_flag(active, first, holes, residue))

def recover_slot_holes(+cap: Nat, +active: Nat, +first: Bool, +holes: Nat, +residue: Nat,
  hole_ok: {Nat.is_le(holes, cap) == True{} : Bool}) ->
  {Sweep.recover_holes(residue, Nat.divmod(Slots.join_links(1n+cap, holes, Slots.join_links(2n, Free.flag(first), active)), 1n+cap)) ==
    Sweep.State{active, first, holes, residue} : Sweep.State}:
  +group = Slots.join_links(2n, Free.flag(first), active)
  +parts = Wide.join(1n+cap, group, holes)
  Equal.trans(Sweep.State, Sweep.recover_holes(residue, Nat.divmod(parts, 1n+cap)), Sweep.recover_holes(residue, (group, holes)),
    Sweep.State{active, first, holes, residue},
    Equal.cong(Nat & Nat, Sweep.State, pair => Sweep.recover_holes(residue, pair), Nat.divmod(parts, 1n+cap), (group, holes),
      Packed.codec_packed_links_exact(cap, holes, group, hole_ok)), recover_slot_group(active, first, holes, residue))

def Laws.codec_row_sweep_slot_roundtrip(suffix, cap, modulus_tail, active, first, holes, residue, hole_ok, residue_ok):
  +base = {1n+modulus_tail : Nat}
  +nested = Slots.join_links(1n+cap, holes, Slots.join_links(2n, Free.flag(first), active))
  +slot = Sweep.slot(Sweep.Limits{suffix, cap, base}, Sweep.State{active, first, holes, residue})
  Equal.trans(Sweep.State, Sweep.recover(cap, Nat.divmod(slot, base)), Sweep.recover(cap, (nested, residue)),
    Sweep.State{active, first, holes, residue},
    Equal.cong(Nat & Nat, Sweep.State, parts => Sweep.recover(cap, parts), Nat.divmod(slot, base), (nested, residue),
      Packed.codec_packed_links_exact(modulus_tail, residue, nested, residue_ok)),
    recover_slot_holes(cap, active, first, holes, residue, hole_ok))

def Laws.codec_row_sweep_slot_bounded(suffix, cap, modulus_tail, active, first, holes, residue, active_ok, hole_ok, residue_ok):
  +group_limit = group_limit(suffix)
  +table_limit = table_group_limit(suffix, cap)
  +group = Slots.join_links(2n, Free.flag(first), active)
  +nested = Slots.join_links(1n+cap, holes, group)
  +modulus = {1n+modulus_tail : Nat}
  +slot = Sweep.slot(Sweep.Limits{suffix, cap, modulus}, Sweep.State{active, first, holes, residue})
  +capacity = Sweep.size(Sweep.Limits{suffix, cap, modulus})
  +packed_capacity = Nat.mul(1n+table_limit, modulus)
  groups_fit = Digits.joined_bound(1n, suffix, Free.flag(first), active, flag_bounded(first), active_ok)
  base_fits = Digits.joined_bound(cap, group_limit, holes, group, hole_ok, groups_fit)
  N.le_right(1n+slot, packed_capacity, capacity,
    Equal.sym(Nat, capacity, packed_capacity, positive_table_shape(suffix, cap, modulus)),
    Digits.joined_bound(modulus_tail, table_limit, residue, nested, residue_ok, base_fits))

def digit_bit(+digit: Nat, fits: {Nat.is_le(digit, 1n) == True{} : Bool}) ->
  {Free.flag(Sweep.read_bit(digit)) == digit : Nat}:
  match digit:
    case 0n: {==}
    case 1n: {==}
    case 2n+k: Empty.absurd({Free.flag(Sweep.read_bit(2n+k)) == 2n+k : Nat}, N.false_true(fits))

def repack_group(+suffix: Nat, +cap: Nat, +modulus: Nat, +holes: Nat, +residue: Nat, pair: Nat & Nat,
  fits: {Nat.is_le(Nat.mod.go(pair), 1n) == True{} : Bool}) ->
  {Sweep.slot(Sweep.Limits{suffix, cap, modulus}, Sweep.recover_group(holes, residue, pair)) ==
    Slots.join_links(modulus, residue, Slots.join_links(1n+cap, holes, Wide.collapse(2n, pair))) : Nat}:
  (+active, +first) = pair
  Equal.cong(Nat, Nat, bit => Slots.join_links(modulus, residue, Slots.join_links(1n+cap, holes, Slots.join_links(2n, bit, active))),
    Free.flag(Sweep.read_bit(first)), first, digit_bit(first, fits))

def repack_holes(+suffix: Nat, +cap: Nat, +modulus: Nat, +residue: Nat, pair: Nat & Nat) ->
  {Sweep.slot(Sweep.Limits{suffix, cap, modulus}, Sweep.recover_holes(residue, pair)) ==
    Slots.join_links(modulus, residue, Wide.collapse(1n+cap, pair)) : Nat}:
  (+group, +holes) = pair
  +bound = {Sweep.Limits{suffix, cap, modulus} : Sweep.Bounds}
  +joined = Wide.collapse(2n, Nat.divmod(group, 2n))
  +pack = Slots.join_links(modulus, residue, Slots.join_links(1n+cap, holes, joined))
  Equal.trans(Nat, Sweep.slot(bound, Sweep.recover_holes(residue, (group, holes))), pack,
    Slots.join_links(modulus, residue, Slots.join_links(1n+cap, holes, group)),
    repack_group(suffix, cap, modulus, holes, residue, Nat.divmod(group, 2n), Wide.division_remainder_fits(1n, group)),
    Equal.cong(Nat, Nat, value => Slots.join_links(modulus, residue, Slots.join_links(1n+cap, holes, value)),
      joined, group, Wide.division_exact(1n, group)))

def repack_entry(+suffix: Nat, +cap: Nat, +modulus: Nat, pair: Nat & Nat) ->
  {Sweep.slot(Sweep.Limits{suffix, cap, modulus}, Sweep.recover(cap, pair)) == Wide.collapse(modulus, pair) : Nat}:
  (+base, +residue) = pair
  +bound = {Sweep.Limits{suffix, cap, modulus} : Sweep.Bounds}
  +joined = Wide.collapse(1n+cap, Nat.divmod(base, 1n+cap))
  Equal.trans(Nat, Sweep.slot(bound, Sweep.recover(cap, (base, residue))), Slots.join_links(modulus, residue, joined),
    Slots.join_links(modulus, residue, base), repack_holes(suffix, cap, modulus, residue, Nat.divmod(base, 1n+cap)),
    Equal.cong(Nat, Nat, value => Slots.join_links(modulus, residue, value), joined, base, Wide.division_exact(cap, base)))

def Laws.codec_row_sweep_repack_exact(suffix, cap, modulus_tail, index):
  +modulus = {1n+modulus_tail : Nat}
  Equal.trans(Nat, Sweep.slot(Sweep.Limits{suffix, cap, modulus}, Sweep.recover(cap, Nat.divmod(index, modulus))),
    Wide.collapse(modulus, Nat.divmod(index, modulus)), index,
    repack_entry(suffix, cap, modulus, Nat.divmod(index, modulus)), Wide.division_exact(modulus_tail, index))

def Laws.codec_row_sweep_address_exact(bounds, state, fits):
  Bits.u32_from_nat_exact(Sweep.slot(bounds, state), fits)

def double_sum(+value: Nat) -> {Nat.add(value, value) == Nat.double(value) : Nat}:
  match value:
    case 0n: {==}
    case 1n++k:
      Equal.trans(Nat, 1n+Nat.add(k, 1n+k), 2n+Nat.add(k, k), 2n+Nat.double(k),
        Equal.cong(Nat, Nat, n => 1n+n, Nat.add(k, 1n+k), 1n+Nat.add(k, k), N.add_succ(k, k)),
        Equal.cong(Nat, Nat, n => 2n+n, Nat.add(k, k), Nat.double(k), double_sum(k)))

def twice_scale(+value: Nat) -> {Nat.mul(2n, value) == Nat.double(value) : Nat}:
  Equal.trans(Nat, Nat.mul(2n, value), Nat.add(value, value), Nat.double(value),
    Equal.cong(Nat, Nat, n => Nat.add(value, n), Nat.add(value, 0n), value, N.add_zero(value)), double_sum(value))

def word_range_product(+left: Nat, +right: Nat) ->
  {Nat.mul(Bits.word_range(left), Bits.word_range(right)) == Bits.word_range(Nat.add(left, right)) : Nat}:
  match left:
    case 0n: N.add_zero(Bits.word_range(right))
    case 1n++k:
      +a = Bits.word_range(k)
      +b = Bits.word_range(right)
      +product = Nat.mul(a, b)
      +bits = Bits.word_range(Nat.add(k, right))
      Equal.trans(Nat, Nat.mul(Nat.double(a), b), Nat.mul(Nat.mul(2n, a), b), Nat.double(bits),
        Equal.cong(Nat, Nat, n => Nat.mul(n, b), Nat.double(a), Nat.mul(2n, a),
          Equal.sym(Nat, Nat.mul(2n, a), Nat.double(a), twice_scale(a))),
        Equal.trans(Nat, Nat.mul(Nat.mul(2n, a), b), Nat.mul(2n, product), Nat.double(bits), Wide.mul_assoc(2n, a, b),
          Equal.trans(Nat, Nat.mul(2n, product), Nat.double(product), Nat.double(bits), twice_scale(product),
            Equal.cong(Nat, Nat, Nat.double, product, bits, word_range_product(k, right)))))

def scale_bounds(+a: Nat, +b: Nat, +c: Nat, +d: Nat,
  a_ok: {Nat.is_le(a, c) == True{} : Bool}, b_ok: {Nat.is_le(b, d) == True{} : Bool}) ->
  {Nat.is_le(Nat.mul(a, b), Nat.mul(c, d)) == True{} : Bool}:
  N.le_trans(Nat.mul(a, b), Nat.mul(c, b), Nat.mul(c, d), PackedOrder.mul_right(a, c, b, a_ok), Wide.mul_fixed(c, b, d, b_ok))

def predecessor_rows(+rows: Nat, fits: {Nat.is_le(rows, 28n) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(rows, 1n), 27n) == True{} : Bool}:
  match rows:
    case 0n: {==}
    case 1n++k: N.le_left(k, Nat.sub(k, 0n), 27n, Equal.sym(Nat, Nat.sub(k, 0n), k, Factor.sub_zero(k)), fits)

def table_by_bits(+g: Nat, +h: Nat, +r: Nat, +suffix: Nat, +cap: Nat, +modulus: Nat,
  group_ok: {Nat.is_le(Sweep.groups(suffix), Bits.word_range(g)) == True{} : Bool},
  cap_ok: {Nat.is_le(1n+cap, Bits.word_range(h)) == True{} : Bool},
  modulus_ok: {Nat.is_le(modulus, Bits.word_range(r)) == True{} : Bool}) ->
  {Nat.is_le(Sweep.size(Sweep.Limits{suffix, cap, modulus}), Bits.word_range(Nat.add(g, Nat.add(h, r)))) == True{} : Bool}:
  +a = Bits.word_range(g)
  +b = Bits.word_range(h)
  +c = Bits.word_range(r)
  +tail = Nat.mul(b, c)
  +rest = Bits.word_range(Nat.add(h, r))
  +limit = Bits.word_range(Nat.add(g, Nat.add(h, r)))
  shape = Equal.trans(Nat, Nat.mul(a, tail), Nat.mul(a, rest), limit,
    Equal.cong(Nat, Nat, n => Nat.mul(a, n), tail, rest, word_range_product(h, r)),
    word_range_product(g, Nat.add(h, r)))
  N.le_right(Sweep.size(Sweep.Limits{suffix, cap, modulus}), Nat.mul(a, tail), limit, shape,
    scale_bounds(Sweep.groups(suffix), Nat.mul(1n+cap, modulus), a, tail, group_ok, scale_bounds(1n+cap, modulus, b, c, cap_ok, modulus_ok)))

def Laws.codec_row_sweep_tracked_table_bounded(rows, suffix, cap, modulus, rows_ok, suffix_ok, modulus_ok, tracked):
  +height = Nat.sub(rows, 1n)
  +width = {1n+suffix : Nat}
  +groups = Sweep.groups(suffix)
  +upper = Nat.mul(width, height)
  +a = Bits.word_range(5n)
  +b = Bits.word_range(9n)
  +width_ok = suffix_ok
  cap_ok = N.le_trans(1n+cap, upper, b, N.lt_succ_le(cap, upper, tracked),
    N.le_trans(upper, Nat.mul(14n, 27n), b, scale_bounds(width, height, 14n, 27n, width_ok, predecessor_rows(rows, rows_ok)), {==}))
  groups_ok = N.le_trans(groups, Nat.mul(14n, 2n), a, PackedOrder.mul_right(width, 14n, 2n, width_ok), {==})
  table_by_bits(5n, 9n, 2n, suffix, cap, modulus, groups_ok, cap_ok, modulus_ok)

def widen_range(+extra: Nat, +bits: Nat, +value: Nat, within: {Nat.is_le(value, Bits.word_range(bits)) == True{} : Bool}) ->
  {Nat.is_le(value, Bits.word_range(Nat.add(extra, bits))) == True{} : Bool}:
  match extra:
    case 0n: within
    case 1n++k:
      +smaller = Bits.word_range(Nat.add(k, bits))
      N.le_trans(value, smaller, Nat.double(smaller), widen_range(k, bits, value, within),
        N.le_right(smaller, Nat.add(smaller, smaller), Nat.double(smaller), double_sum(smaller), Wide.le_right_term(smaller, smaller)))

def bounded_native_slot(+bits: Nat, +padding: Nat, +native: Nat, +index: Nat, +size: Nat,
  width_ok: {Nat.add(padding, bits) == native : Nat},
  slot_ok: {Nat.is_le(1n+index, size) == True{} : Bool}, size_ok: {Nat.is_le(size, Bits.word_range(bits)) == True{} : Bool}) ->
  {Nat.is_le(1n+index, Bits.word_range(native)) == True{} : Bool}:
  +larger = Nat.add(padding, bits)
  N.le_right(1n+index, Bits.word_range(larger), Bits.word_range(native),
    Equal.cong(Nat, Nat, Bits.word_range, larger, native, width_ok),
    widen_range(padding, bits, 1n+index, N.le_trans(1n+index, size, Bits.word_range(bits), slot_ok, size_ok)))

def Laws.codec_row_sweep_tracked_address_exact(rows, suffix, cap, modulus_tail, active, first, holes, residue,
  rows_ok, suffix_ok, modulus_ok, tracked, active_ok, hole_ok, residue_ok):
  +limits = {Sweep.Limits{suffix, cap, 1n+modulus_tail} : Sweep.Bounds}
  +state = {Sweep.State{active, first, holes, residue} : Sweep.State}
  +index = Sweep.slot(limits, state)
  Laws.codec_row_sweep_address_exact(limits, state, bounded_native_slot(Nat.add(5n, Nat.add(9n, 2n)), 16n, 32n, index, Sweep.size(limits), {==},
    Laws.codec_row_sweep_slot_bounded(suffix, cap, modulus_tail, active, first, holes, residue, active_ok, hole_ok, residue_ok),
    Laws.codec_row_sweep_tracked_table_bounded(rows, suffix, cap, 1n+modulus_tail, rows_ok, suffix_ok, modulus_ok, tracked)))

def Laws.codec_row_sweep_finish_index_step(need, modulus, ordinal):
  +base = Nat.mul(ordinal, modulus)
  +old = Nat.add(base, need)
  +next = Nat.add(modulus, base)
  Equal.trans(Nat, Nat.add(old, modulus), Nat.add(base, Nat.add(need, modulus)), Nat.add(next, need),
    N.add_assoc(base, need, modulus),
    Equal.trans(Nat, Nat.add(base, Nat.add(need, modulus)), Nat.add(base, Nat.add(modulus, need)), Nat.add(next, need),
      Equal.cong(Nat, Nat, n => Nat.add(base, n), Nat.add(need, modulus), Nat.add(modulus, need), N.add_comm(need, modulus)),
      Equal.trans(Nat, Nat.add(base, Nat.add(modulus, need)), Nat.add(modulus, old), Nat.add(next, need),
        N.add_swap(base, modulus, need), Equal.sym(Nat, Nat.add(next, need), Nat.add(modulus, old), N.add_assoc(modulus, base, need)))))

def last_ordinal_exact(+suffix: Nat, +cap: Nat) -> {Laws.finish_last(suffix, cap) == table_group_limit(suffix, cap) : Nat}:
  Factor.sub_zero(table_group_limit(suffix, cap))

def Laws.codec_row_sweep_finish_index_bounded(suffix, cap, modulus_tail, need, ordinal, need_ok, ordinal_ok):
  +modulus = {1n+modulus_tail : Nat}
  +index = Laws.finish_index(need, modulus, ordinal)
  +limit = table_group_limit(suffix, cap)
  +size = Sweep.size(Sweep.Limits{suffix, cap, modulus})
  +product = Nat.mul(1n+limit, modulus)
  bounded = N.le_right(ordinal, Laws.finish_last(suffix, cap), limit, last_ordinal_exact(suffix, cap), ordinal_ok)
  (Packed.codec_packed_links_exact(modulus_tail, need, ordinal, need_ok),
    N.le_right(1n+index, product, size,
      Equal.sym(Nat, size, product, positive_table_shape(suffix, cap, modulus)),
      Digits.joined_bound(modulus_tail, limit, need, ordinal, need_ok, bounded)))

def repack_lane(+need: Nat, +modulus: Nat, pair: Nat & Nat, same: {Nat.mod.go(pair) == need : Nat}) ->
  {Laws.finish_index(need, modulus, Nat.div.go(pair)) == Wide.collapse(modulus, pair) : Nat}:
  (+ordinal, +residue) = pair
  Equal.cong(Nat, Nat, n => Laws.finish_index(n, modulus, ordinal), need, residue, Equal.sym(Nat, residue, need, same))

def Laws.codec_row_sweep_finish_index_complete(suffix, cap, modulus_tail, need, index, within, same_residue):
  +modulus = {1n+modulus_tail : Nat}
  +limit = table_group_limit(suffix, cap)
  +size = Sweep.size(Sweep.Limits{suffix, cap, modulus})
  +product = Nat.mul(1n+limit, modulus)
  +ordinal = Nat.div(index, modulus)
  +expected = Wide.collapse(modulus, Nat.divmod(index, modulus))
  digits_ok = N.le_right(1n+index, size, product, positive_table_shape(suffix, cap, modulus), within)
  (N.le_right(ordinal, limit, Laws.finish_last(suffix, cap),
    Equal.sym(Nat, Laws.finish_last(suffix, cap), limit, last_ordinal_exact(suffix, cap)),
    Digits.bounded_quotient(modulus, limit, index, Nat.divmod(index, modulus), Wide.division_exact(modulus_tail, index), digits_ok)),
    Equal.trans(Nat, Laws.finish_index(need, modulus, ordinal), expected, index,
      repack_lane(need, modulus, Nat.divmod(index, modulus), same_residue), Wide.division_exact(modulus_tail, index)))

def rejected_mass(n: Nat) -> {Board.count(n, Residual.rejected(n)) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n++k:
      +mass = Board.count(k, Residual.rejected(k))
      +rejected = rejected_mass(k)
      Query.sum_exact(mass, mass, 0n, 0n, rejected, rejected)

def attached_mass(+right: Nat, bit: Bool, +tail: Board.Table<right>) ->
  {Board.count(right, Laws.attach(bit, right, tail)) == Nat.mul(Board.size(bit), Board.count(right, tail)) : Nat}:
  match bit:
    case False{}: rejected_mass(right)
    case True{}: Equal.sym(Nat, Nat.add(Board.count(right, tail), 0n), Board.count(right, tail), N.add_zero(Board.count(right, tail)))

def paired_mass(~D: Data, ~step: Nat -> D -> Bool -> D, ~accept: D -> Bool,
  +left: Nat, +right: Nat, +state: D, +tail: Board.Table<right>) ->
  {Board.count(Nat.add(left, right), Laws.paired(~D, ~step, ~accept, left, right, state, tail)) ==
    Nat.mul(Board.count(left, Count.expand(~D, ~step, ~accept, left, state)), Board.count(right, tail)) : Nat}:
  match left:
    case 0n: attached_mass(right, accept(state), tail)
    case 1n++k:
      +length = Nat.add(k, right)
      +zero = step(k, state, False{})
      +one = step(k, state, True{})
      +choose_zero = Board.count(k, Count.expand(~D, ~step, ~accept, k, zero))
      +choose_one = Board.count(k, Count.expand(~D, ~step, ~accept, k, one))
      +rest = Board.count(right, tail)
      +more_zero = Board.count(length, Laws.paired(~D, ~step, ~accept, k, right, zero, tail))
      +more_one = Board.count(length, Laws.paired(~D, ~step, ~accept, k, right, one, tail))
      +split = Nat.add(Nat.mul(choose_zero, rest), Nat.mul(choose_one, rest))
      +together = Nat.mul(Nat.add(choose_zero, choose_one), rest)
      Equal.trans(Nat, Nat.add(more_zero, more_one), split, together,
        Query.sum_exact(more_zero, more_one, Nat.mul(choose_zero, rest), Nat.mul(choose_one, rest),
          paired_mass(~D, ~step, ~accept, k, right, zero, tail), paired_mass(~D, ~step, ~accept, k, right, one, tail)),
        Equal.sym(Nat, together, split, Wide.mul_left_sum(choose_zero, choose_one, rest)))

def Laws.codec_row_sweep_choose_exact(picked, spare):
  Equal.cong(Nat & Nat, Nat, Nat.div.go,
    Nat.divmod(Nat.mul(Binomial.choices(picked, 1n+spare), 1n+spare), 1n+picked),
    (Binomial.choices(1n+picked, spare), 0n), Binomial.codec_binomial_step_exact(picked, spare))

def Laws.codec_row_sweep_choice_walk_exact(steps, spare, picked, within):
  match steps spare:
    case 0n s:
      Equal.cong(Nat, Nat, n => Binomial.choices(picked, n), s, Nat.sub(s, 0n),
        Equal.sym(Nat, Nat.sub(s, 0n), s, Factor.sub_zero(s)))
    case 1n+n 0n:
      Empty.absurd({Binomial.choices(picked, 0n) == Binomial.choices(Nat.add(1n+n, picked), 0n) : Nat}, N.false_true(within))
    case 1n++n 1n++s:
      +old = Binomial.choices(picked, 1n+s)
      +new = Binomial.choices(1n+picked, s)
      +next = Factors.next_choose(old, 1n+s, picked)
      +a = Nat.add(n, 1n+picked)
      +b = {1n+Nat.add(n, picked) : Nat}
      +left = Nat.sub(s, n)
      Equal.trans(Nat, Laws.walk_weight(n, s, 1n+picked, next), Laws.walk_weight(n, s, 1n+picked, new),
        Binomial.choices(b, left),
        Equal.cong(Nat, Nat, w => Laws.walk_weight(n, s, 1n+picked, w), next, new, Laws.codec_row_sweep_choose_exact(picked, s)),
        Equal.trans(Nat, Laws.walk_weight(n, s, 1n+picked, new), Binomial.choices(a, left), Binomial.choices(b, left),
          Laws.codec_row_sweep_choice_walk_exact(n, s, 1n+picked, within),
          Equal.cong(Nat, Nat, k => Binomial.choices(k, left), a, b, N.add_succ(n, picked))))

def initial_walk_bounded(+steps: Nat, +width: Nat, +within: {Nat.is_le(steps, width) == True{} : Bool},
  width_ok: {Nat.is_le(width, 13n) == True{} : Bool}) ->
  {Nat.is_le(Laws.walk_weight(steps, width, 0n, 1n), 1716n) == True{} : Bool}:
  +count = Nat.add(steps, 0n)
  +spare = Nat.sub(width, steps)
  +weight = Binomial.choices(count, spare)
  total = Equal.trans(Nat, Nat.add(count, spare), Nat.add(steps, spare), width,
    Equal.cong(Nat, Nat, n => Nat.add(n, spare), count, steps, N.add_zero(steps)),
    Equal.trans(Nat, Nat.add(steps, spare), Nat.add(spare, steps), width, N.add_comm(steps, spare), BinomialProof.rebuild_spare(steps, width, within)))
  N.le_left(weight, Laws.walk_weight(steps, width, 0n, 1n), 1716n,
    Equal.sym(Nat, Laws.walk_weight(steps, width, 0n, 1n), weight, Laws.codec_row_sweep_choice_walk_exact(steps, width, 0n, within)),
    Binomial.codec_binomial_catalog_factor_bounded(count, spare,
      N.le_left(width, Nat.add(count, spare), 13n, Equal.sym(Nat, Nat.add(count, spare), width, total), width_ok)))

def Laws.codec_row_sweep_group_walk_weights_bounded(suffix, cap, active, first, holes, residue, opened, dropped,
  suffix_ok, active_ok, opened_ok, dropped_ok):
  +open_group = Nat.sub(suffix, active)
  +budget = Nat.sub(cap, holes)
  (initial_walk_bounded(opened, open_group, opened_ok, N.le_trans(open_group, suffix, 13n, N.sub_le(suffix, active), suffix_ok)),
    initial_walk_bounded(dropped, active, N.le_trans(dropped, Nat.min(active, budget), active, dropped_ok, N.min_le_l(active, budget)),
      N.le_trans(active, suffix, 13n, active_ok, suffix_ok)))

def Laws.codec_row_sweep_group_weight(old_zero, old_one, new_zero, new_one):
  +left = Nat.add(old_zero, old_one)
  +right = Nat.add(new_zero, new_one)
  +a = Board.count(left, Binomial.choice_table(left, old_zero))
  +b = Board.count(right, Binomial.choice_table(right, new_zero))
  +old = Binomial.choices(old_zero, old_one)
  +new = Binomial.choices(new_zero, new_one)
  Equal.trans(Nat, Board.count(Nat.add(left, right), Laws.row_words(old_zero, old_one, new_zero, new_one)),
    Nat.mul(a, b), Nat.mul(old, new),
    paired_mass(~Binomial.HoleChoice, ~Binomial.pick_step, ~Binomial.pick_done,
      left, right, Binomial.PickHoles{old_zero}, Binomial.choice_table(right, new_zero)),
    Equal.trans(Nat, Nat.mul(a, b), Nat.mul(old, b), Nat.mul(old, new),
      Equal.cong(Nat, Nat, x => Nat.mul(x, b), a, old, Binomial.codec_binomial_choice_count(old_zero, old_one)),
      Equal.cong(Nat, Nat, x => Nat.mul(old, x), b, new, Binomial.codec_binomial_choice_count(new_zero, new_one))))

def Laws.codec_row_sweep_empty_row(remaining, above, completed_full):
  match above completed_full:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def eq_refl(+n: Nat) -> {Nat.is_eq(n, n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: eq_refl(k)

def Laws.codec_row_sweep_full_row(remaining, above, completed_occupied):
  %Equal.sym(Bool, Nat.is_eq(remaining, remaining), True{}, eq_refl(remaining)) :
    {Bool.and(Bool.not(Bool.and(True{}, _)),
      Bool.or(Bool.or(completed_occupied, True{}), Bool.not(above))) == False{} : Bool}
  {==}

def fits_after_payment(+spent: Nat,+cap: Nat,+dropped: Nat,within: {Nat.is_le(spent,cap) == True{} : Bool}) ->
  {Nat.is_le(dropped,Nat.sub(cap,spent)) == Nat.is_le(Nat.add(spent,dropped),cap) : Bool}:
  match spent cap:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+s 0n:
      Empty.absurd({Nat.is_le(dropped,0n) == Nat.is_le(1n+Nat.add(s,dropped),0n) : Bool},N.false_true(within))
    case 1n+s 1n+c: fits_after_payment(s,c,dropped,within)

def Laws.codec_row_sweep_room_exact(cap,active,first,holes,residue,dropped,within):
  +budget = Nat.sub(cap,holes)
  +fits = Nat.is_le(dropped,active)
  Equal.trans(Bool,Nat.is_le(dropped,Nat.min(active,budget)),Bool.and(fits,Nat.is_le(dropped,budget)),
    Bool.and(fits,Nat.is_le(Nat.add(holes,dropped),cap)),N.min_threshold(dropped,active,budget),
    Equal.cong(Bool,Bool,allowed => Bool.and(fits,allowed),Nat.is_le(dropped,budget),Nat.is_le(Nat.add(holes,dropped),cap),
      fits_after_payment(holes,cap,dropped,within)))

def row_suffix_bound(+suffix: Nat,+active: Nat,+opened: Nat,active_ok: {Nat.is_le(active,suffix) == True{} : Bool},
  opened_ok: {Nat.is_le(opened,Nat.sub(suffix,active)) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(active,opened),suffix) == True{} : Bool}:
  N.le_right(Nat.add(active,opened),Nat.add(active,Nat.sub(suffix,active)),suffix,
    N.sub_partition(suffix,active,active_ok),N.add_left(active,opened,Nat.sub(suffix,active),opened_ok))

def occupancy_bound(+full: Nat,+tail: Nat,+extra: Nat,in_tail: {Nat.is_le(tail,full) == True{} : Bool},
  extra_ok: {Nat.is_le(extra,1n) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(tail,extra),1n+full) == True{} : Bool}:
  +larger = Nat.add(full,extra)
  +last = Nat.add(full,1n)
  +last_exact = Equal.trans(Nat,last,1n+Nat.add(full,0n),1n+full,N.add_succ(full,0n),
    Equal.cong(Nat,Nat,n => 1n+n,Nat.add(full,0n),full,N.add_zero(full)))
  N.le_right(Nat.add(tail,extra),last,1n+full,last_exact,
    N.le_trans(Nat.add(tail,extra),larger,last,N.add_right(tail,full,extra,in_tail),N.add_left(full,extra,1n,extra_ok)))

def Laws.codec_row_sweep_row_width(suffix,active,dropped,opened,fill_first,active_ok,opened_ok):
  +next = Nat.add(active,opened)
  +kept = Nat.sub(active,dropped)
  +at_most = row_suffix_bound(suffix,active,opened,active_ok,opened_ok)
  +total = Nat.add(kept,opened)
  (at_most,occupancy_bound(suffix,total,Free.flag(fill_first),
    N.le_trans(total,next,suffix,N.add_right(kept,active,opened,N.sub_le(active,dropped)),at_most),flag_bounded(fill_first)))

def Laws.codec_row_sweep_row_destination_bounded(suffix,cap,modulus_tail,next,first,fill_first,spent,occupied,residue,next_ok,affordable):
  +cells = Nat.add(residue,occupied)
  Laws.codec_row_sweep_slot_bounded(suffix,cap,modulus_tail,next,Bool.or(first,fill_first),spent,Nat.mod(cells,1n+modulus_tail),
    next_ok,affordable,Wide.division_remainder_fits(modulus_tail,cells))
