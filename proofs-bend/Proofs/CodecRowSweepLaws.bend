import Base
import ./Bits.bend as Bits
import ./CodecBinomialLaws.bend as Binomial
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecPacked.bend as Slots
import ../Tetris/CodecRowSweep.bend as Sweep

# 38. Row-sweep counting

def decoded_bounds(suffix: Nat, cap: Nat, modulus_tail: Nat, state: Sweep.State) -> Type:
  Sweep.State{active, first, holes, residue} = state
  {Nat.is_le(active, suffix) == True{} : Bool}
  & ({Nat.is_le(holes, cap) == True{} : Bool} & {Nat.is_le(residue, modulus_tail) == True{} : Bool})

# Guarantees: every in-range rolling-table index decodes to bounded column, hole, and residue coordinates.
# Why it matters: the grouped transfer needs the active column count to fit its remaining geometry.
law codec_row_sweep_recovered_state_bounded:
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +index: Nat
  for fits: {Nat.is_le(1n+index, Sweep.size(Sweep.Limits{suffix, cap, 1n+modulus_tail})) == True{} : Bool}
  decoded_bounds(suffix, cap, modulus_tail, Sweep.recover(cap, Nat.divmod(index, 1n+modulus_tail)))

# Guarantees: decomposing a packed natural slot recovers all four coordinates.
# Why it matters: two states with bounded hole and residue coordinates cannot collide under the natural layout.
law codec_row_sweep_slot_roundtrip:
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +active: Nat
  for +first: Bool
  for +holes: Nat
  for +residue: Nat
  for hole_ok: {Nat.is_le(holes, cap) == True{} : Bool}
  for residue_ok: {Nat.is_le(residue, modulus_tail) == True{} : Bool}
  {Sweep.recover(cap, Nat.divmod(Sweep.slot(Sweep.Limits{suffix, cap, 1n+modulus_tail}, Sweep.State{active, first, holes, residue}),
    1n+modulus_tail)) == Sweep.State{active, first, holes, residue} : Sweep.State}

# Guarantees: packing a bounded state yields a natural slot within the table's logical size.
# Why it matters: the proof isolates the remaining native representation obligation to the final U32 conversion.
law codec_row_sweep_slot_bounded:
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +active: Nat
  for +first: Bool
  for +holes: Nat
  for +residue: Nat
  for active_ok: {Nat.is_le(active, suffix) == True{} : Bool}
  for hole_ok: {Nat.is_le(holes, cap) == True{} : Bool}
  for residue_ok: {Nat.is_le(residue, modulus_tail) == True{} : Bool}
  {Nat.is_le(1n+Sweep.slot(Sweep.Limits{suffix, cap, 1n+modulus_tail}, Sweep.State{active, first, holes, residue}),
    Sweep.size(Sweep.Limits{suffix, cap, 1n+modulus_tail})) == True{} : Bool}

# Guarantees: recovering and repacking a natural index reproduces it exactly at a positive modulus.
# Why it matters: paired with the forward round trip, every logical slot corresponds to exactly one bounded state.
law codec_row_sweep_repack_exact:
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +index: Nat
  {Sweep.slot(Sweep.Limits{suffix, cap, 1n+modulus_tail}, Sweep.recover(cap, Nat.divmod(index, 1n+modulus_tail))) == index : Nat}

# Guarantees: reading a representable native table address gives its exact natural slot.
# Why it matters: the fixed-width conversion preserves the slot number whenever it fits.
law codec_row_sweep_address_exact:
  for +bounds: Sweep.Bounds
  for +state: Sweep.State
  for fits: {Nat.is_le(1n+Sweep.slot(bounds, state), Bits.word_range(32n)) == True{} : Bool}
  {U32.to_nat(Sweep.address(bounds, state)) == Sweep.slot(bounds, state) : Nat}

# Guarantees: the grouped table fits within a sixteen-bit index range at the catalog's height, width, and modulus bounds.
# Why it matters: an unrestricted hole cap bypasses this table, so the allocated index range is controlled by the geometry.
law codec_row_sweep_tracked_table_bounded:
  for +rows: Nat
  for +suffix: Nat
  for +cap: Nat
  for +modulus: Nat
  for rows_ok: {Nat.is_le(rows, 28n) == True{} : Bool}
  for suffix_ok: {Nat.is_le(suffix, 13n) == True{} : Bool}
  for modulus_ok: {Nat.is_le(modulus, 4n) == True{} : Bool}
  for tracked: {Sweep.tracks_holes(rows, suffix, cap) == True{} : Bool}
  {Nat.is_le(Sweep.size(Sweep.Limits{suffix, cap, modulus}), Bits.word_range(Nat.add(5n, Nat.add(9n, 2n)))) == True{} : Bool}

# Guarantees: the tracked table's native address preserves the exact slot for bounded states at catalog dimensions.
# Why it matters: the allocation bound and the state bound discharge the range premise of conversion together.
law codec_row_sweep_tracked_address_exact:
  for +rows: Nat
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +active: Nat
  for +first: Bool
  for +holes: Nat
  for +residue: Nat
  for rows_ok: {Nat.is_le(rows, 28n) == True{} : Bool}
  for suffix_ok: {Nat.is_le(suffix, 13n) == True{} : Bool}
  for modulus_ok: {Nat.is_le(modulus_tail, 3n) == True{} : Bool}
  for tracked: {Sweep.tracks_holes(rows, suffix, cap) == True{} : Bool}
  for active_ok: {Nat.is_le(active, suffix) == True{} : Bool}
  for hole_ok: {Nat.is_le(holes, cap) == True{} : Bool}
  for residue_ok: {Nat.is_le(residue, modulus_tail) == True{} : Bool}
  {U32.to_nat(Sweep.address(Sweep.Limits{suffix, cap, 1n+modulus_tail}, Sweep.State{active, first, holes, residue})) ==
    Sweep.slot(Sweep.Limits{suffix, cap, 1n+modulus_tail}, Sweep.State{active, first, holes, residue}) : Nat}

def walk_weight(steps: Nat, spare: Nat, +picked: Nat, weight: Nat) -> Nat:
  match steps spare:
    case 0n _: weight
    case 1n+k 0n: weight
    case 1n+k 1n++s: walk_weight(k, s, 1n+picked, Factors.next_choose(weight, 1n+s, picked))

# Guarantees: following the two grouped loops' coefficient recurrence advances the exact Pascal weight at each reachable selection size.
# Why it matters: the inner loop consumes all spare columns, and the outer loop consumes a cap-limited subset of the same steps.
law codec_row_sweep_choice_walk_exact:
  for +steps: Nat
  for +spare: Nat
  for +picked: Nat
  for within: {Nat.is_le(steps, spare) == True{} : Bool}
  {walk_weight(steps, spare, picked, Binomial.choices(picked, spare)) ==
    Binomial.choices(Nat.add(steps, picked), Nat.sub(spare, steps)) : Nat}

# Guarantees: both grouped loops' coefficient walks stay within the direct multiplier's binomial factor limit at the catalog width.
# Why it matters: active columns and still-unstarted columns split the same bounded pool of untouched columns.
law codec_row_sweep_group_walk_weights_bounded:
  for +suffix: Nat
  for +cap: Nat
  for +active: Nat
  for +first: Bool
  for +holes: Nat
  for +residue: Nat
  for +opened: Nat
  for +dropped: Nat
  for +suffix_ok: {Nat.is_le(suffix, 13n) == True{} : Bool}
  for active_ok: {Nat.is_le(active, suffix) == True{} : Bool}
  for opened_ok: {Nat.is_le(opened, Nat.sub(suffix, active)) == True{} : Bool}
  for dropped_ok: {Nat.is_le(dropped, Sweep.room(cap, Sweep.State{active, first, holes, residue})) == True{} : Bool}
  {Nat.is_le(walk_weight(opened, Nat.sub(suffix, active), 0n, 1n), 1716n) == True{} : Bool}
  & {Nat.is_le(walk_weight(dropped, active, 0n, 1n), 1716n) == True{} : Bool}

def finish_index(need: Nat, modulus: Nat, ordinal: Nat) -> Nat:
  Slots.join_links(modulus, need, ordinal)

def finish_last(suffix: Nat, cap: Nat) -> Nat:
  Nat.sub(Nat.mul(Sweep.groups(suffix), 1n+cap), 1n)

# Guarantees: the final tally starts at the requested residue and each stride advances by one ordinal.
# Why it matters: the executable tally's initial index and stride describe one arithmetic progression.
law codec_row_sweep_finish_index_step:
  for +need: Nat
  for +modulus: Nat
  for +ordinal: Nat
  {Nat.add(finish_index(need, modulus, ordinal), modulus) == finish_index(need, modulus, 1n+ordinal) : Nat}

# Guarantees: every selected ordinal reads an in-range slot with exactly the requested residue.
# Why it matters: the final tally traverses a single residue lane of the logical table.
law codec_row_sweep_finish_index_bounded:
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +need: Nat
  for +ordinal: Nat
  for +need_ok: {Nat.is_le(need, modulus_tail) == True{} : Bool}
  for ordinal_ok: {Nat.is_le(ordinal, finish_last(suffix, cap)) == True{} : Bool}
  {Nat.divmod(finish_index(need, 1n+modulus_tail, ordinal), 1n+modulus_tail) == (ordinal, need) : Nat & Nat}
  & {Nat.is_le(1n+finish_index(need, 1n+modulus_tail, ordinal),
    Sweep.size(Sweep.Limits{suffix, cap, 1n+modulus_tail})) == True{} : Bool}

# Guarantees: every in-range slot of the requested residue occurs in the final tally progression.
# Why it matters: the selected lane covers all and only the logical slots with that residue.
law codec_row_sweep_finish_index_complete:
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +need: Nat
  for +index: Nat
  for within: {Nat.is_le(1n+index, Sweep.size(Sweep.Limits{suffix, cap, 1n+modulus_tail})) == True{} : Bool}
  for same_residue: {Nat.mod(index, 1n+modulus_tail) == need : Nat}
  {Nat.is_le(Nat.div(index, 1n+modulus_tail), finish_last(suffix, cap)) == True{} : Bool}
  & {finish_index(need, 1n+modulus_tail, Nat.div(index, 1n+modulus_tail)) == index : Nat}

def attach(allowed: Bool, +width: Nat, right: Board.Table<width>) -> Board.Table<width>:
  match allowed:
    case False{}: Residual.rejected(width)
    case True{}: right

def paired(~D: Data, ~step: Nat -> D -> Bool -> D, ~accept: D -> Bool,
  +left: Nat, +right: Nat, +state: D, +tail: Board.Table<right>) -> Board.Table<Nat.add(left, right)>:
  match left:
    case 0n: attach(accept(state), right, tail)
    case 1n+k:
      Board.fork(Nat.add(k, right),
        paired(~D, ~step, ~accept, k, right, step(k, state, False{}), tail),
        paired(~D, ~step, ~accept, k, right, step(k, state, True{}), tail))

def row_words(+old_zero: Nat, +old_one: Nat, +new_zero: Nat, +new_one: Nat) ->
  Board.Table<Nat.add(Nat.add(old_zero, old_one), Nat.add(new_zero, new_one))>:
  +width = Nat.add(new_zero, new_one)
  paired(~Binomial.HoleChoice, ~Binomial.pick_step, ~Binomial.pick_done, Nat.add(old_zero, old_one),
    width, Binomial.PickHoles{old_zero}, Binomial.choice_table(width, new_zero))

# Guarantees: the column-subset loop advances to the next exact choice count.
# Why it matters: the row transfer reuses the checked algebraic recurrence from the column generator.
law codec_row_sweep_choose_exact:
  for +picked: Nat
  for +spare: Nat
  {Factors.next_choose(Binomial.choices(picked, 1n+spare), 1n+spare, picked) ==
    Binomial.choices(1n+picked, spare) : Nat}

# Guarantees: two disjoint groups of labelled columns have precisely the product number of row choices.
# Why it matters: a row transfer can carry one group count while preserving multiplicity.
law codec_row_sweep_group_weight:
  for +old_zero: Nat
  for +old_one: Nat
  for +new_zero: Nat
  for +new_one: Nat
  {Board.count(Nat.add(Nat.add(old_zero, old_one), Nat.add(new_zero, new_one)),
    row_words(old_zero, old_one, new_zero, new_one)) ==
    Nat.mul(Binomial.choices(old_zero, old_one), Binomial.choices(new_zero, new_one)) : Nat}

# Guarantees: a row with no cells anywhere is allowed exactly when all higher rows were empty.
# Why it matters: leading empty rows are possible and internal empty rows are forbidden.
law codec_row_sweep_empty_row:
  for +remaining: Nat
  for +above: Bool
  for +completed_full: Bool
  {Free.allows_row(1n+remaining, 0n, completed_full, False{}, above) == Bool.not(above) : Bool}

# Guarantees: a row with every column occupied is rejected.
# Why it matters: completed boards have already cleared every full row.
law codec_row_sweep_full_row:
  for +remaining: Nat
  for +above: Bool
  for +completed_occupied: Bool
  {Free.allows_row(1n+remaining, 1n+remaining, True{}, completed_occupied, above) == False{} : Bool}

# Guarantees: the hole loop includes exactly the numbers of dropped active cells that fit the active count and remaining budget.
# Why it matters: the cap can truncate the labelled row choices before the first-column decision.
law codec_row_sweep_room_exact:
  for +cap: Nat
  for +active: Nat
  for +first: Bool
  for +holes: Nat
  for +residue: Nat
  for +dropped: Nat
  for within: {Nat.is_le(holes,cap) == True{} : Bool}
  {Nat.is_le(dropped,Sweep.room(cap,Sweep.State{active,first,holes,residue})) ==
    Bool.and(Nat.is_le(dropped,active),Nat.is_le(Nat.add(holes,dropped),cap)) : Bool}

# Guarantees: each allowed number of newly opened columns preserves the active-count and row-population bounds.
# Why it matters: the grouped choices stay in range even when the distinguished first column is filled.
law codec_row_sweep_row_width:
  for +suffix: Nat
  for +active: Nat
  for +dropped: Nat
  for +opened: Nat
  for +fill_first: Bool
  for active_ok: {Nat.is_le(active,suffix) == True{} : Bool}
  for opened_ok: {Nat.is_le(opened,Nat.sub(suffix,active)) == True{} : Bool}
  {Nat.is_le(Nat.add(active,opened),suffix) == True{} : Bool}
  & {Nat.is_le(Nat.add(Nat.add(Nat.sub(active,dropped),opened),Free.flag(fill_first)),1n+suffix) == True{} : Bool}

# Guarantees: a row accepted by the hole guard produces a bounded destination with the exact recorded residue.
# Why it matters: the production transfer can use a unique logical slot for each admitted row group.
law codec_row_sweep_row_destination_bounded:
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +next: Nat
  for +first: Bool
  for +fill_first: Bool
  for +spent: Nat
  for +occupied: Nat
  for +residue: Nat
  for next_ok: {Nat.is_le(next,suffix) == True{} : Bool}
  for affordable: {Nat.is_le(spent,cap) == True{} : Bool}
  {Nat.is_le(1n+Sweep.slot(Sweep.Limits{suffix,cap,1n+modulus_tail},
    Sweep.State{next,Bool.or(first,fill_first),spent,Nat.mod(Nat.add(residue,occupied),1n+modulus_tail)}),
    Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})) == True{} : Bool}
