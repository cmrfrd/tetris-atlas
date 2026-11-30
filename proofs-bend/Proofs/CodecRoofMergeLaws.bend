import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game

# 100. Exact state equality and weighted roof merging

# Guarantees: a successful merge comparison makes the geometry keys equal.
# Why it matters: hash collisions alone cannot authorize a join, and the key preserves the geometry and row observations used by later stages.
law codec_roof_merge_same_sound:
  for +left: Merge.Key
  for +right: Merge.Key
  for +yes: {Merge.same(left, right) == True{} : Bool}
  {left == right : Merge.Key}

# Guarantees: forgetting the accumulated hole count and parity preserves the next placement window.
law codec_roof_merge_window_exact:
  for +before: Upper.Cursor
  for +column: U32
  {Upper.with_window(Merge.cursor(Merge.key(before)), column) == Upper.with_window(before, column) : Game.Window4}

# Guarantees: advancing the geometry alone preserves the projected successor of the full cursor.
law codec_roof_merge_column_exact:
  for +before: Upper.Cursor
  for +column: U32
  for +byte: Upper.Byte
  {Merge.key(Upper.with_column(Merge.cursor(Merge.key(before)), column, byte)) ==
    Merge.key(Upper.with_column(before, column, byte)) : Merge.Key}

def SameBand(+raw: U32, +candidate: U32) -> Type:
  +cut = Nat.sub(Game.height(raw), 5n)
  {Game.height(raw) == Game.height(candidate) : Nat} &
    {U32.shrn(raw, cut) == U32.shrn(candidate, cut) : U32}

# Guarantees: each selected geometry representative preserves the height and upper slice used by the roof laws.
# Why it matters: replacing geometric detail can create more merge opportunities while preserving placement checks.
law codec_roof_merge_representative_exact:
  for +raw: U32
  SameBand(raw, Merge.representative(raw))

def restore(key: Merge.Key, holes: Nat, cells: Nat) -> Upper.Cursor:
  Merge.Geometry{tail, runs, common, occupied} = key
  Upper.Cursor{tail, runs, common, occupied, holes, cells}

# Guarantees: a bin that passes its hole budget uses the same terminal decision as the full cursor.
law codec_roof_merge_terminal_exact:
  for +before: Upper.Cursor
  for +holes: Nat
  for +cells: Nat
  for +cap: Nat
  for +border: Frontier.Border
  for +fits: {Nat.is_le(holes, cap) == True{} : Bool}
  {Upper.terminal(Merge.cursor(Merge.key(before)), cap, border) ==
    Upper.terminal(restore(Merge.key(before), holes, cells), cap, border) : Bool}

# Guarantees: the parity lane selected by a column shift agrees with the full cursor's update.
law codec_roof_merge_parity_exact:
  for +added: Nat
  for +odd: Bool
  {Nat.is_eq(Nat.mod(Nat.add(Bool.pick(Nat, odd, 1n, 0n), added), 2n), 1n) ==
    Bool.xor(Nat.is_eq(Nat.mod(added, 2n), 1n), odd) : Bool}
