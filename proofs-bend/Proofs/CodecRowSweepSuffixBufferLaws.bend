import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecPrefix.bend as Join
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecWordPopulationLaws.bend as Ref

# 370. Packed restoration and the reference prefix buffer

# Guarantees: collecting the assembled board gives exactly the catalog input obtained by appending the unread suffix to the reference prefix buffer.
# Why it matters: replay's packed completions and the reference tree's leaf tests receive identical bits in identical order.
law codec_row_sweep_restored_leaf_buffer:
  for +seen: Nat
  for +open: Nat
  for +suffix: Nat
  for +done: +List<Word(Nat.add(seen,open))>
  for +upper: Word(seen)
  for +lower: Word(open)
  for +rest: Word(Nat.mul(suffix,Nat.add(seen,open)))
  -rows = Nat.add(seen,open)
  -remaining = Nat.mul(suffix,rows)
  -whole = Live.prepend_columns(rows,suffix,done,Restored.word(seen,open,suffix,upper,lower,rest))
  -prefix = Ref.seen(Route.grow(Live.prefix_bits(rows,seen,done,upper),Ref.Root{}))
  {Codec.collect(Nat.mul(Live.columns(rows,suffix,done),rows),[],whole) ==
    Codec.collect(Nat.add(open,remaining),prefix,Join.join(open,remaining,lower,rest)) : +List<Bool>}
