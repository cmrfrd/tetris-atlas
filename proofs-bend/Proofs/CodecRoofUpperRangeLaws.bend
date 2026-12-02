import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecRoofUpperOptionsLaws.bend as Options

# 433. Strict upper-byte intervals in a roof schedule

# Guarantees: filtering an option list preserves every copy of a code below the limit and removes every copy at or above it.
# Why it matters: the one-pass interval has exactly the same byte choices as the union of earlier upper prefixes.
law codec_roof_upper_range_copies:
  for +code: Nat
  for +limit: Nat
  for +choices: +List<Upper.Byte>
  {Options.copies(code,Range.below(limit,choices)) ==
    Bool.pick(Nat,Nat.is_lt(code,limit),Options.copies(code,choices),0n) : Nat}

def at(column: Nat,schedule: +List<+List<Upper.Byte>>) -> +List<Upper.Byte>:
  match column schedule:
    case _ Nil{}: []
    case 0n Con{head,_}: head
    case 1n+k Con{_,tail}: at(k,tail)

# Guarantees: a range restriction changes the options only at the selected column.
# Why it matters: every other column keeps its original prefix and row constraints.
law codec_roof_upper_range_selected_column:
  for +selected: Nat
  for +column: Nat
  for +limit: Nat
  for +schedule: +List<+List<Upper.Byte>>
  {at(column,Range.narrow(selected,limit,schedule)) ==
    Bool.pick(+List<Upper.Byte>,Nat.is_eq(column,selected),Range.below(limit,at(column,schedule)),at(column,schedule)) : +List<Upper.Byte>}
