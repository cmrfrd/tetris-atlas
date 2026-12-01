import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofMergeLaws.bend as Geometry
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Partition
import ./CodecRoofTerminalRowsLaws.bend as Terminal
import ./CodecRoofTraceRollLaws.bend as Roll
import ./CodecRoofUpperLaws.bend as Cursor

# 272. Mixed-row correction and canonical roof terminal eligibility

# Guarantees: the correction's mixed rows agree with the catalog's typed row-mask check on a packed grid.
# Why it matters: both counts use the same full and empty rows, independent of the order in which the rows are checked.
law codec_roof_mixed_rows_grid_exact:
  for +width: Nat
  for +height: Nat
  for +grid: Grid.Grid(width,height)
  for +native: {Nat.is_le(height,32n) == True{} : Bool}
  {Partition.mixed(height,Grid.native_columns(width,height,grid)) == Rows.columns(width,height,grid) : Bool}

# Guarantees: separated ceiling runs imply the eighth upper row contains an occupied cell and a gap.
# Why it matters: the row correction can omit the ceiling from its mixed-row constraints.
law codec_roof_separated_ceiling_mixed:
  for +word: +List<Upper.Byte>
  for +accepted: {Frontier.separated(Roll.runs(Cursor.append_word(word,Upper.initial()))) == True{} : Bool}
  {Partition.mixed_row(Upper.codes(word),7n) == True{} : Bool}

# Guarantees: the raw upper histogram's terminal check equals the correction's seven mixed rows together with the same roof and hole gates.
# Why it matters: the weighted corrected count and the canonical enumeration apply the same terminal decision to each packed word.
law codec_roof_correction_terminal_exact:
  for +others: Nat
  for +grid: Grid.Grid(1n+others,8n)
  for +word: +List<Upper.Byte>
  for +cap: Nat
  for +border: Frontier.Border
  for +matches: {Upper.codes(word) == Grid.native_columns(1n+others,8n,grid) : +List<U32>}
  {Upper.terminal(Cursor.append_word(word,Upper.initial()),cap,border) ==
    Bool.and(Partition.mixed(7n,Upper.codes(word)),Terminal.rest(Cursor.append_word(word,Upper.initial()),cap,border)) : Bool}

# Guarantees: one completed upper word contributes the same lower-layout weight to the corrected model and canonical terminal tally.
# Why it matters: a word over the hole cap has zero lower completions even when the relaxed geometry admits it.
law codec_roof_corrected_terminal_weight:
  for +others: Nat
  for +grid: Grid.Grid(1n+others,8n)
  for +word: +List<Upper.Byte>
  for +cap: Nat
  for +border: Frontier.Border
  for +model: Polynomial.Polynomial
  for +matches: {Upper.codes(word) == Grid.native_columns(1n+others,8n,grid) : +List<U32>}
  {Partition.count(7n,0,0,Relaxed.record(Geometry.roof_only(Cursor.append_word(word,Upper.initial()),border),Upper.codes(word),
    Relaxed.weight(Relaxed.Query{model,cap,border},Cursor.append_word(word,Upper.initial())),[])) ==
    Bool.pick(Nat,Upper.terminal(Cursor.append_word(word,Upper.initial()),cap,border),
      Relaxed.weight(Relaxed.Query{model,cap,border},Cursor.append_word(word,Upper.initial())),0n) : Nat}
