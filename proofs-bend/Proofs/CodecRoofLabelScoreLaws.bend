import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofWeightedLaws.bend as Weighted
import ./CodecRoofLayerObservationLaws.bend as Observe

# 160. Geometry-key scores for one roof byte transfer

def Score(~C: Data) -> Type:
  @+context: C -> @+key: Merge.Key -> @+holes: Nat -> @+odd: Bool -> Nat

type AtKey<-C: Data> is Data:
  AtKey{context: C,key: Merge.Key}

def at_key(~C: Data,~score: Score(~C),+located: AtKey<C>,+holes: Nat,+odd: Bool) -> Nat:
  AtKey{context,key} = located
  score(context,key,holes,odd)

def measure(~C: Data,~mass: Digits.Number -> Nat,~score: Score(~C),
  +context: C,+key: Merge.Key,+bins: +List<Weights.Bin>) -> Nat:
  Weighted.weight(~AtKey<C>,~(_ => mass),~at_key(~C,~score),AtKey{context,key},bins)

def pullback(~C: Data,~mass: Digits.Number -> Nat,~score: Score(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+cap: Nat,+cursor: Upper.Cursor,+column: U32,+byte: Upper.Byte,bins: +List<Weights.Bin>) -> Nat:
  Upper.Byte{_,cost,cells} = byte
  +key = project(Upper.with_column(cursor,column,byte))
  Weighted.pullback(~AtKey<C>,~(_ => mass),~at_key(~C,~score),AtKey{context,key},cost,Nat.is_eq(Nat.mod(cells,2n),1n),cap,bins)

# Guarantees: observing a byte's successor spectrum gives its source spectrum weighted by the successor scores.
# Why it matters: a continuation count can be carried backward through the actual charge, parity flip and cap.
law codec_roof_byte_weight_pullback:
  for ~C: Data
  for ~mass: Digits.Number -> Nat
  for ~score: Score(~C)
  for ~project: Upper.Cursor -> Merge.Key
  for +context: C
  for +cap: Nat
  for +cursor: Upper.Cursor
  for +column: U32
  for +byte: Upper.Byte
  for +bins: +List<Weights.Bin>
  {Observe.shifted_amount(~C,~measure(~C,~mass,~score),~project,context,cap,cursor,column,byte,bins) ==
    pullback(~C,~mass,~score,~project,context,cap,cursor,column,byte,bins) : Nat}
