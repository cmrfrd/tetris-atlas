import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game

# 91. Information retained by a column's upper rows

# Guarantees: replacing any cells below the cut leaves the fit decision unchanged when the sprite uses only the retained rows and the height is the same.
# Why it matters: testing that a sprite is present in the successor need only observe the band that contains it.
law codec_roof_fit_above_cut:
  for +left: U32
  for +right: U32
  for +sprite: U32
  for +cut: Nat
  for height: {Game.height(left) == Game.height(right) : Nat}
  for upper: {U32.shrn(left, cut) == U32.shrn(right, cut) : U32}
  for bottom: {Nat.is_le(cut, U32.ctz(sprite)) == True{} : Bool}
  {Roof.lane_ok(left, sprite) == Roof.lane_ok(right, sprite) : Bool}

# Guarantees: after removing a known sprite, the retained upper rows determine whether the remaining column reaches a contact height above the cut.
# Why it matters: a supporting cell in the retained band cannot depend on any deeper completion of that column.
law codec_roof_contact_above_cut:
  for +left: U32
  for +right: U32
  for +sprite: U32
  for +cut: Nat
  for +contact: Nat
  for upper: {U32.shrn(left, cut) == U32.shrn(right, cut) : U32}
  for +above: {Nat.is_lt(cut, contact) == True{} : Bool}
  {Nat.cmp(Game.height(U32.and(left, U32.not(sprite))), contact) ==
    Nat.cmp(Game.height(U32.and(right, U32.not(sprite))), contact) : Cmp}
