import Base
import ../Tetris/CodecRoofBandCount.bend as Band
import ./Arithmetic.bend as A
import ./CodecRoofBandBudgetLaws.bend as Laws

def sub_budget(+area: Nat, +removed: Nat, +cap: Nat) ->
  {Nat.is_le(Nat.sub(area, removed), cap) == Nat.is_le(area, Nat.add(removed, cap)) : Bool}:
  match area removed:
    case 0n removed:
      Equal.trans(Bool, Nat.is_le(0n, cap), True{}, Nat.is_le(0n, Nat.add(removed, cap)), A.zero_le(cap),
        Equal.sym(Bool, Nat.is_le(0n, Nat.add(removed, cap)), True{}, A.zero_le(Nat.add(removed, cap))))
    case 1n+a 0n: {==}
    case 1n+a 1n+r: sub_budget(a, r, cap)

def subtract_partition(+cells: Nat, +holes: Nat) -> {Nat.sub(Nat.add(cells, holes), cells) == holes : Nat}:
  Equal.trans(Nat, Nat.sub(Nat.add(cells, holes), cells), Nat.sub(Nat.add(holes, cells), cells), holes,
    Equal.cong(Nat, Nat, sum => Nat.sub(sum, cells), Nat.add(cells, holes), Nat.add(holes, cells), A.add_comm(cells, holes)),
    A.subtract_added(holes, cells))

def Laws.codec_roof_band_holes_add(upper_area, lower_area, upper_cells, lower_cells, upper, lower):
  +cells = Nat.add(upper_cells, lower_cells)
  +up = Nat.sub(upper_area, upper_cells)
  +down = Nat.sub(lower_area, lower_cells)
  +holes = Nat.add(up, down)
  +part_up = Nat.add(upper_cells, up)
  +part_down = Nat.add(lower_cells, down)
  +parts = Nat.add(part_up, part_down)
  +area = Nat.add(upper_area, lower_area)
  +both = Equal.trans(Nat, parts, Nat.add(upper_area, part_down), area,
    Equal.cong(Nat, Nat, u => Nat.add(u, part_down), part_up, upper_area, A.sub_partition(upper_area, upper_cells, upper)),
    Equal.cong(Nat, Nat, d => Nat.add(upper_area, d), part_down, lower_area, A.sub_partition(lower_area, lower_cells, lower)))
  +combined = Equal.trans(Nat, area, parts, Nat.add(cells, holes), Equal.sym(Nat, parts, area, both),
    A.regroup(upper_cells, up, lower_cells, down))
  Equal.trans(Nat, Nat.sub(area, cells), Nat.sub(Nat.add(cells, holes), cells), holes,
    Equal.cong(Nat, Nat, a => Nat.sub(a, cells), area, Nat.add(cells, holes), combined), subtract_partition(cells, holes))

def cap_debit(+upper: Nat, +lower: Nat, +cap: Nat) ->
  {Bool.and(Nat.is_le(upper, cap), Nat.is_le(lower, Nat.sub(cap, upper))) == Nat.is_le(Nat.add(upper, lower), cap) : Bool}:
  match upper cap:
    case 0n cap:
      Equal.trans(Bool, Bool.and(Nat.is_le(0n, cap), Nat.is_le(lower, Nat.sub(cap, 0n))), Nat.is_le(lower, Nat.sub(cap, 0n)), Nat.is_le(lower, cap),
        Equal.cong(Bool, Bool, fits => Bool.and(fits, Nat.is_le(lower, Nat.sub(cap, 0n))), Nat.is_le(0n, cap), True{}, A.zero_le(cap)),
        Equal.cong(Nat, Bool, limit => Nat.is_le(lower, limit), Nat.sub(cap, 0n), cap, A.sub_zero(cap)))
    case 1n+u 0n: {==}
    case 1n+u 1n+k: cap_debit(u, lower, k)

def conjunction(+a: Bool, +b: Bool, c: Bool) -> {Bool.and(a, Bool.and(b, c)) == Bool.and(Bool.and(a, b), c) : Bool}:
  match a b:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def cutoff_equiv(+area: Nat, +spent: Nat, +left: Nat) ->
  {Nat.is_le(Nat.sub(area, spent), left) == Nat.is_le(Nat.sub(area, left), spent) : Bool}:
  +from = Nat.is_le(Nat.sub(area, spent), left)
  +to = Nat.is_le(Nat.sub(area, left), spent)
  +s = Nat.add(spent, left)
  +t = Nat.add(left, spent)
  Equal.trans(Bool, from, Nat.is_le(area, s), to, sub_budget(area, spent, left),
    Equal.trans(Bool, Nat.is_le(area, s), Nat.is_le(area, t), to,
      Equal.cong(Nat, Bool, n => Nat.is_le(area, n), s, t, A.add_comm(spent, left)),
      Equal.sym(Bool, to, Nat.is_le(area, t), sub_budget(area, left, spent))))

def Laws.codec_roof_band_budget_exact(lower_area, upper_holes, lower_cells, upper_cells, cap, modulus):
  +remaining = Nat.sub(cap, upper_holes)
  +need = Band.required_lower(lower_area, cap, upper_holes)
  +holes = Nat.sub(lower_area, lower_cells)
  +fits = Nat.is_le(upper_holes, cap)
  +enough = Nat.is_le(need, lower_cells)
  +available = Nat.is_le(holes, remaining)
  +total = Nat.is_le(Nat.add(upper_holes, holes), cap)
  +residue = Nat.is_eq(Nat.mod(Nat.add(upper_cells, lower_cells), modulus), 0n)
  Equal.trans(Bool, Laws.split_accept(lower_area, upper_holes, lower_cells, upper_cells, cap, modulus),
    Bool.and(Bool.and(fits, enough), residue), Bool.and(total, residue), conjunction(fits, enough, residue),
    Equal.cong(Bool, Bool, yes => Bool.and(yes, residue), Bool.and(fits, enough), total,
      Equal.trans(Bool, Bool.and(fits, enough), Bool.and(fits, available), total,
        Equal.cong(Bool, Bool, yes => Bool.and(fits, yes), enough, available, cutoff_equiv(lower_area, remaining, lower_cells)),
        cap_debit(upper_holes, holes, cap))))
