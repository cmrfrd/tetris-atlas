import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofWeightsLaws.bend as Weight
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofSpanInsertLaws.bend as Insert

# 137. Exact per-key totals after native roof insertion

type Label is Data:
  Label{key: Merge.Key,holes: Nat,odd: Bool}

def increment(~mass: Digits.Number -> Nat,+wanted: Merge.Key,+key: Merge.Key,+holes: Nat,+odd: Bool,
  bins: +List<Weights.Bin>) -> Nat:
  Bool.pick(Nat,Merge.same(wanted,key),Weight.total_mass(~(_ => mass),0n,holes,odd,bins),0n)

def selected(~mass: Digits.Number -> Nat,+label: Label,+key: Merge.Key,+bins: +List<Weights.Bin>) -> Nat:
  Label{wanted,holes,odd} = label
  increment(~mass,wanted,key,holes,odd,bins)

def Added(~mass: Digits.Number -> Nat,+wanted: Merge.Key,+holes: Nat,+odd: Bool,+amount: Nat,
  -before: Array<Merge.Slot>,result: Maybe<&1,Merge.Layer>) -> Data:
  Observe.Added(~Label,~selected(~mass),Label{wanted,holes,odd},amount,before,result)

# Guarantees: every successful native insertion adds exactly the supplied weight at its geometry key and label.
# Why it matters: separate histories may join in a slot while preserving their total multiplicity.
law codec_roof_insert_adds_mass:
  for ~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number
  for ~mass: Digits.Number -> Nat
  for ~base: Nat
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +wanted: Merge.Key
  for +key: Merge.Key
  for +holes: Nat
  for +odd: Bool
  for +depth: Nat
  for +incoming: +List<Weights.Bin>
  for +left: Nat
  for +at: U32
  for +allowance: Nat
  for before: Array<Merge.Slot>
  for +sizes: Merge.Sizes
  for +span: Merge.Span
  for fits: Insert.Fits(depth,at)
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  Added(~mass,wanted,holes,odd,increment(~mass,wanted,key,holes,odd,incoming),before,
    Merge.insert_with(~(a => b => Weights.merge_with(~each,a,b,base)),left,at,Merge.layout_limited(depth,allowance),key,incoming,
      Merge.Layer{before,sizes,span}))
