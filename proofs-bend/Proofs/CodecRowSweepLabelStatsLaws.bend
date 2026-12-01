import Base
import ../Tetris/Cells.bend as Cells
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRowSweepLabelsLaws.bend as Labels

# 326. Physical populations passed to the grouped row update

# Guarantees: the inactive population equals the suffix width less the active population.
# Why it matters: the grouped loop ranges over the number of physically available unstarted columns.
law codec_row_sweep_labelled_inactive:
  for +n: Nat
  for +mask: Word(n)
  {Nat.sub(n,Cells.count(n,mask)) == Binomial.holes_in(n,mask) : Nat}

# Guarantees: a row can drop cells only in started columns and open cells only in inactive columns.
# Why it matters: every physical row yields a group inside the production loop ranges.
law codec_row_sweep_labelled_bounds:
  for +n: Nat
  for +mask: Word(n)
  for +row: Word(n)
  {Nat.is_le(Labels.dropped(n,mask,row),Cells.count(n,mask)) == True{} : Bool}
  & {Nat.is_le(Labels.opened(n,mask,row),Nat.sub(n,Cells.count(n,mask))) == True{} : Bool}

# Guarantees: recording newly opened columns matches the physical union of the old mask and the placed row.
# Why it matters: each projected state carries the exact active count used by the following row.
law codec_row_sweep_labelled_next:
  for +n: Nat
  for +mask: Word(n)
  for +row: Word(n)
  {Cells.count(n,Word.or(n,mask,row)) == Nat.add(Cells.count(n,mask),Labels.opened(n,mask,row)) : Nat}

# Guarantees: the placed row's population is the kept active cells plus the opened cells.
# Why it matters: the row geometry guard and residue increment can read the grouped counts.
law codec_row_sweep_labelled_population:
  for +n: Nat
  for +mask: Word(n)
  for +row: Word(n)
  {Cells.count(n,row) == Nat.add(Nat.sub(Cells.count(n,mask),Labels.dropped(n,mask,row)),Labels.opened(n,mask,row)) : Nat}
