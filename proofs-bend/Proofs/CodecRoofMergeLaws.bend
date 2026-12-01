import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game

# 100. Geometry and parity through roof merging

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

# Guarantees: the row-summary-free key retains the exact placement window.
law codec_roof_relaxed_window_exact:
  for +before: Upper.Cursor
  for +column: U32
  {Upper.with_window(Merge.cursor(Merge.relaxed_key(before)),column) == Upper.with_window(before,column) : Game.Window4}

# Guarantees: the next relaxed key is independent of all previously accumulated row summaries.
law codec_roof_relaxed_step_exact:
  for +before: Upper.Cursor
  for +column: U32
  for +byte: Upper.Byte
  {Merge.relaxed_key(Upper.with_column(Merge.cursor(Merge.relaxed_key(before)),column,byte)) ==
    Merge.relaxed_key(Upper.with_column(before,column,byte)) : Merge.Key}

def roof_only(cursor: Upper.Cursor, border: Frontier.Border) -> Bool:
  Upper.Cursor{tail,runs,_,_,_,_} = cursor
  Bool.and(Frontier.separated(runs),Bool.not(Upper.at_wall(tail,border)))

# Guarantees: a relaxed terminal test still requires separated ceiling runs and no right-wall placement candidate.
# Why it matters: the relaxation only removes the upper-row structural checks from the geometry count.
law codec_roof_relaxed_terminal_exact:
  for +before: Upper.Cursor
  for +cap: Nat
  for +border: Frontier.Border
  {Upper.terminal(Merge.cursor(Merge.relaxed_key(before)),cap,border) == roof_only(before,border) : Bool}

# Guarantees: the relaxed transition gives the same next key to bytes with the same ceiling bit in one representative column.
# Why it matters: a group with equal hole and parity charges can share one geometric update.
law codec_roof_relaxed_same_ceiling_step:
  for +before: Upper.Cursor
  for +column: U32
  for +left: Upper.Byte
  for +right: Upper.Byte
  for same: {Cells.cell(Upper.physical(left),19n) == Cells.cell(Upper.physical(right),19n) : Bool}
  {Merge.relaxed_key(Upper.with_column(before,column,left)) ==
    Merge.relaxed_key(Upper.with_column(before,column,right)) : Merge.Key}
