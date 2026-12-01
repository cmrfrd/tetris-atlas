import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecArrayUpdate.bend as View
import ./CodecArrayUpdateLaws.bend as ArrayModel
import ./CodecRoofLowerScatterLaws.bend as Scatter

# 187. Pointwise convolution through the native lower row layer

def coefficient(+tree: View.Tree<Digits.Number>,+index: Nat) -> Digits.Number:
  View.viewed(Digits.Number,View.build(Digits.Number,tree),ArrayModel.extent(Digits.Number,View.build(Digits.Number,tree)),U32.from_nat(index))

def count(~mass: Digits.Number -> Nat,+depth: Nat,+at: U32,left: Nat,+index: Nat,+source: View.Tree<Digits.Number>,
  +terms: +List<Count.Term>) -> Nat:
  match left:
    case 0n: 0n
    case 1n+k:
      Nat.add(Scatter.count(depth,at,index,mass(coefficient(source,index)),terms),
        count(~mass,depth,at,k,1n+index,source,terms))

def LayerView(~mass: Digits.Number -> Nat,+terms: +List<Count.Term>,+left: Nat,+index: Nat,
  +depth: Nat,+at: U32,+initial: Nat,-source: Array<Digits.Number>,-target: Array<Digits.Number>) -> Type:
  Sigma<&1,&1,View.Tree<Digits.Number>,tree =>
    ({View.build(Digits.Number,tree) == source : Array<Digits.Number>} &
      Scatter.Ready(~mass,depth,at,Nat.add(initial,count(~mass,depth,at,left,index,tree,terms)),Count.layer(left,index,terms,(source,target))))>

# Guarantees: the production row layer adds the sum of the weighted contributions of the scanned source slots to the observed destination.
# Why it matters: a row with several possible fillings transforms the actual coefficient table by a finite convolution.
law codec_roof_lower_layer_exact:
  for ~mass: Digits.Number -> Nat
  for ~sum: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for +terms: +List<Count.Term>
  for +left: Nat
  for +index: Nat
  for source: Array<Digits.Number>
  for target: Array<Digits.Number>
  for +depth: Nat
  for +at: U32
  for +initial: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for known: Scatter.Ready(~mass,depth,at,initial,target)
  LayerView(~mass,terms,left,index,depth,at,initial,source,target)
