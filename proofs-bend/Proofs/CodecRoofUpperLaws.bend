import Base
import ../Tetris/CodecRoofUpper.bend as Upper

# 98. Partitioning upper-word enumeration

# Guarantees: two consecutive disjoint groups of choices can thread their counts through the same array as a single joined group.
# Why it matters: prefix branches and independent shards can split the bounded enumeration without skipping a choice or changing its contribution.
law codec_roof_upper_choices_split:
  for +domain: +List<Upper.Byte>
  for +suffix: +List<+List<Upper.Byte>>
  for +first: +List<Upper.Byte>
  for +second: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +cap: Nat
  for counts: Array<Nat>
  {Upper.count_words(Con{domain, suffix}, List.append(&2, Upper.Byte, first, second), cursor, cap, counts) ==
    Upper.count_words(Con{domain, suffix}, second, cursor, cap, Upper.count_words(Con{domain, suffix}, first, cursor, cap, counts)) : Array<Nat>}
