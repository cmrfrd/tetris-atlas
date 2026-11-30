import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game

# 98. Partitioning upper-word enumeration

# Guarantees: two consecutive disjoint groups of choices can thread their counts through the same array as a single joined group.
# Why it matters: prefix branches and independent shards can split the bounded enumeration without skipping a choice or changing its contribution.
law codec_roof_upper_choices_split:
  for +domain: +List<Upper.Byte>
  for +shapes: +List<Game.Shape>
  for +suffix: +List<Upper.Stage>
  for +first: +List<Upper.Byte>
  for +second: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +cap: Nat
  for +border: Frontier.Border
  for counts: Array<Nat>
  {Upper.count_words(Con{Upper.Stage{domain, shapes}, suffix}, List.append(&2, Upper.Byte, first, second), cursor, cap, border, counts) ==
    Upper.count_words(Con{Upper.Stage{domain, shapes}, suffix}, second, cursor, cap, border, Upper.count_words(Con{Upper.Stage{domain, shapes}, suffix}, first, cursor, cap, border, counts)) : Array<Nat>}

# Guarantees: storing only the accumulated occupied-cell parity preserves the exact residue after every appended column.
# Why it matters: the rolling state and the lower-row query can use one bit for the upper occupancy total.
law codec_roof_upper_parity_step:
  for +prior: Nat
  for +added: Nat
  {Nat.mod(Nat.add(Nat.mod(prior, 2n), added), 2n) == Nat.mod(Nat.add(prior, added), 2n) : Nat}
