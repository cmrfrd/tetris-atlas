import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecPacked.bend as Pack
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecRoofEmitLaws.bend as Emit

# 127. Exact terminal histogram readout

def parity(odd: Bool) -> Nat:
  Bool.pick(Nat,odd,1n,0n)

def at(+tree: U.Tree<Digits.Number>,+index: Nat) -> Digits.Number:
  U.viewed(Digits.Number,U.build(Digits.Number,tree),Update.extent(Digits.Number,U.build(Digits.Number,tree)),U32.from_nat(index))

def add_label(+holes: Nat,+odd: Bool,+value: Digits.Number,+more: +List<Band.Upper>) -> +List<Band.Upper>:
  Bool.pick(+List<Band.Upper>,Digits.is_zero(value),more,Con{Band.Upper{holes,parity(odd),value},more})

def add_bucket_pair(+tree: U.Tree<Digits.Number>,+holes: Nat,+more: +List<Band.Upper>) -> +List<Band.Upper>:
  add_label(holes,True{},at(tree,Emit.slot(holes,True{})),add_label(holes,False{},at(tree,Emit.slot(holes,False{})),more))

def paired_terms(count: Nat,+tree: U.Tree<Digits.Number>,+holes: Nat,+more: +List<Band.Upper>) -> +List<Band.Upper>:
  match count:
    case 0n: more
    case 1n++k: paired_terms(k,tree,1n+holes,add_bucket_pair(tree,holes,more))

def max_holes(cap: Nat) -> Nat:
  Nat.min(70n,cap)

def FinishView(-table: Array<Digits.Number>,+cap: Nat,+remaining: Nat,+peak: Merge.Sizes) -> Type:
  Sigma<&1,&1,U.Tree<Digits.Number>,view =>
    {U.build(Digits.Number,view) == table : Array<Digits.Number>} &
    {Merge.finish(Merge.Running{remaining,Merge.Last{table}},cap,peak) ==
      Merge.Closed{paired_terms(1n+max_holes(cap),view,0n,[]),remaining,peak} : Merge.Spectrum}>

def depth(cap: Nat) -> Nat:
  Pack.slot_depth(Upper.spectrum_slots(cap))

# Guarantees: the native finisher returns the ordered nonzero even/odd pairs for exactly the reserved hole labels.
# Why it matters: the lower-band sum consumes the weighted bins with their actual hole and parity labels.
law codec_roof_finish_pairs_exact:
  for table: Array<Digits.Number>
  for +cap: Nat
  for +remaining: Nat
  for +peak: Merge.Sizes
  FinishView(table,cap,remaining,peak)

# Guarantees: the native terminal histogram index converts and routes without aliasing for any admitted hole/parity pair.
# Why it matters: term extraction observes the same logical bins established by the weighted emitter.
law codec_roof_terminal_index_exact:
  for +cap: Nat
  for +holes: Nat
  for +odd: Bool
  for +geometric: {Nat.is_le(holes,70n) == True{} : Bool}
  for +capped: {Nat.is_le(holes,cap) == True{} : Bool}
  {U32.to_nat(U32.from_nat(Emit.slot(holes,odd))) == Emit.slot(holes,odd) : Nat} &
  {Addr.native_route(depth(cap),U32.from_nat(Emit.slot(holes,odd))) == Emit.slot(holes,odd) : Nat}
