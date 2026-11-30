import Base
import ../Tetris/BoardCodec.bend as Codec

# 45. Dense codec exclusion

def removed(~D: Data, ~base: D -> +List<Bool> -> Bool, ~exclude: D -> +List<Bool> -> Bool,
  +n: Nat, context: D, prefix: +List<Bool>) -> Nat:
  Codec.count(n, Codec.build(~D, ~+d => +bits => Bool.and(base(d, bits), exclude(d, bits)), n, context, prefix))

def kept(~D: Data, ~base: D -> +List<Bool> -> Bool, ~exclude: D -> +List<Bool> -> Bool,
  +n: Nat, context: D, prefix: +List<Bool>) -> Nat:
  Codec.count(n, Codec.build(~D, ~+d => +bits => Bool.and(base(d, bits), Bool.not(exclude(d, bits))), n, context, prefix))

# Guarantees: the base count is exactly the sum of removed and retained valid completions at any prefix.
# Why it matters: a filter removes only its intersection with the admitted board language.
law codec_difference_partition:
  for ~D: Data
  for ~base: D -> +List<Bool> -> Bool
  for ~exclude: D -> +List<Bool> -> Bool
  for +n: Nat
  for +context: D
  for +prefix: +List<Bool>
  {Codec.count(n, Codec.build(~D, ~base, n, context, prefix)) ==
    Nat.add(removed(~D, ~base, ~exclude, n, context, prefix), kept(~D, ~base, ~exclude, n, context, prefix)) : Nat}

# Guarantees: subtracting the removed count produces the retained count in any branch.
# Why it matters: using this weight for rank and select preserves their dense ordering after filtering.
law codec_difference_subtract:
  for ~D: Data
  for ~base: D -> +List<Bool> -> Bool
  for ~exclude: D -> +List<Bool> -> Bool
  for +n: Nat
  for +context: D
  for +prefix: +List<Bool>
  {Nat.sub(Codec.count(n, Codec.build(~D, ~base, n, context, prefix)), removed(~D, ~base, ~exclude, n, context, prefix)) ==
    kept(~D, ~base, ~exclude, n, context, prefix) : Nat}
