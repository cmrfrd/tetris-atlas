import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecDigitsLaws.bend as Numbers

# 100. Exact state equality and weighted roof merging

# Guarantees: a successful merge comparison makes the complete rolling cursors equal.
# Why it matters: hash collisions alone cannot authorize a join, and equal cursors have the same continuation for any fixed remaining schedule.
law codec_roof_merge_same_sound:
  for +left: Upper.Cursor
  for +right: Upper.Cursor
  for +yes: {Merge.same(left, right) == True{} : Bool}
  {left == right : Upper.Cursor}

def SameBand(+raw: U32, +candidate: U32) -> Type:
  +cut = Nat.sub(Game.height(raw), 5n)
  {Game.height(raw) == Game.height(candidate) : Nat} &
    {U32.shrn(raw, cut) == U32.shrn(candidate, cut) : U32}

# Guarantees: each selected geometry representative preserves the height and upper slice used by the roof laws.
# Why it matters: replacing geometric detail can create more merge opportunities while preserving placement checks.
law codec_roof_merge_representative_exact:
  for +raw: U32
  SameBand(raw, Merge.representative(raw))

def slot_value(+base: Nat, slot: Merge.Slot) -> Nat:
  match slot:
    case Merge.Open{}: 0n
    case Merge.Used{_, mass}: Numbers.value(base, mass)

# Guarantees: expanding a joined multiplicity gives the sum of expanding its two contributions separately.
# Why it matters: moving both histories to one exact cursor preserves the number of boards in any suffix class.
law codec_roof_merge_weight_exact:
  for +quota: Nat
  for +cursor: Upper.Cursor
  for +left: Digits.Number
  for +right: Digits.Number
  for +suffixes: Nat
  {Nat.mul(slot_value(1n+quota, Merge.combine_at(1n+quota, True{}, Merge.Used{cursor, left}, cursor, right)), suffixes) ==
    Nat.add(Nat.mul(Numbers.value(1n+quota, left), suffixes), Nat.mul(Numbers.value(1n+quota, right), suffixes)) : Nat}
