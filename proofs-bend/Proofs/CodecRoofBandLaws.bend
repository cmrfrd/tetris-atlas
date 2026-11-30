import Base
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoof.bend as Roof

# 92. Five-cell cut for a packed lane

def landed(+raw: U32, shift: Nat) -> U32:
  U32.shrn(Game.packed_cells(raw), shift)

def cut(column: U32) -> Nat:
  Nat.sub(Game.height(column), 5n)

def contact(raw: U32, shift: Nat) -> Nat:
  Nat.sub(28n+Game.bottom(raw), shift)

# Guarantees: the top-five cut is at or below every bit in a landed lane, and a nonzero cut is strictly below the contact height.
# Why it matters: all canonical sprites use the same four-row packed band, so this bound applies to every piece and rotation.
law codec_roof_five_cell_band:
  for +raw: U32
  for +shift: Nat
  {Nat.is_le(cut(landed(raw, shift)), U32.ctz(landed(raw, shift))) == True{} : Bool}
    & Either<&2, &2, {cut(landed(raw, shift)) == 0n : Nat},
      {Nat.is_lt(cut(landed(raw, shift)), contact(raw, shift)) == True{} : Bool}>

# Guarantees: the actual lane-fit bit agrees for two columns of equal height with the same top five bits.
# Why it matters: a counted column symbol can forget deeper cells even when the proposed sprite fails the height check.
law codec_roof_five_cell_fit:
  for +left: U32
  for +right: U32
  for +raw: U32
  for +shift: Nat
  for height: {Game.height(left) == Game.height(right) : Nat}
  for upper: {U32.shrn(left, cut(left)) == U32.shrn(right, cut(left)) : U32}
  {Roof.lane_ok(left, landed(raw, shift)) == Roof.lane_ok(right, landed(raw, shift)) : Bool}

# Guarantees: after erasure, a positive shift has the same comparison with both columns' landing distances.
# Why it matters: the two candidate parent lanes agree on whether the shift collides, touches, or leaves a gap.
law codec_roof_five_cell_distance:
  for +left: U32
  for +right: U32
  for +raw: U32
  for +shift: Nat
  for +positive: {Nat.is_lt(0n, shift) == True{} : Bool}
  for active: {U32.is_zero(raw) == False{} : Bool}
  for fits: {Nat.is_le(shift, 28n+Game.bottom(raw)) == True{} : Bool}
  for height: {Game.height(left) == Game.height(landed(raw, shift)) : Nat}
  for upper: {U32.shrn(left, cut(left)) == U32.shrn(right, cut(left)) : U32}
  {Nat.cmp(Game.distance(raw, U32.and(left, U32.not(landed(raw, shift)))), shift) ==
    Nat.cmp(Game.distance(raw, U32.and(right, U32.not(landed(raw, shift)))), shift) : Cmp}
