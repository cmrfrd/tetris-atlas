import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofCount.bend as Count
import ./Bits.bend as Bits
import ./CodecArrayUpdate.bend as View
import ./CodecRoofLowerLayerLaws.bend as Layer
import ./CodecRoofLowerScatterLaws.bend as Scatter

# 188. Logical cell indices of weighted lower row choices

def Fits(+capacity: Nat,+index: Nat,terms: +List<Count.Term>) -> Data:
  match terms:
    case Nil{}: Unit
    case Con{Count.Term{_,0n},rest}: Fits(capacity,index,rest)
    case Con{Count.Term{cells,1n+_},rest}:
      Sigma<&2,&2,{Nat.is_le(1n+Nat.add(index,cells),capacity) == True{} : Bool},_ => Fits(capacity,index,rest)>

def term(+wanted: Nat,+index: Nat,+cells: Nat,weight: Nat,amount: Nat) -> Nat:
  Bool.pick(Nat,Nat.is_eq(Nat.add(index,cells),wanted),Nat.mul(weight,amount),0n)

def count(+wanted: Nat,+index: Nat,+amount: Nat,terms: +List<Count.Term>) -> Nat:
  match terms:
    case Nil{}: 0n
    case Con{Count.Term{cells,weight},rest}:
      Nat.add(term(wanted,index,cells,weight,amount),count(wanted,index,amount,rest))

# Guarantees: in-range row choices contribute only at the exact sum of source cells and row cells.
# Why it matters: there is no wraparound between logical occupied-cell coefficients when the address bounds hold.
law codec_roof_lower_scatter_unmasked:
  for ~mass: Digits.Number -> Nat
  for ~sum: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for +terms: +List<Count.Term>
  for +index: Nat
  for +amount: Digits.Number
  for table: Array<Digits.Number>
  for +depth: Nat
  for +wanted: Nat
  for +initial: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +inside: {Nat.is_le(1n+wanted,Bits.word_range(depth)) == True{} : Bool}
  for fits: Fits(Bits.word_range(depth),index,terms)
  for ready: Scatter.Ready(~mass,depth,U32.from_nat(wanted),initial,table)
  Scatter.Ready(~mass,depth,U32.from_nat(wanted),Nat.add(initial,count(wanted,index,mass(amount),terms)),Count.scatter(terms,index,amount,table))

def LiveFits(+capacity: Nat,+index: Nat,source: Nat,+terms: +List<Count.Term>) -> Data:
  match source:
    case 0n: Unit
    case 1n+k: Fits(capacity,index,terms)

def LayerFits(~mass: Digits.Number -> Nat,+capacity: Nat,left: Nat,+index: Nat,+source: View.Tree<Digits.Number>,+terms: +List<Count.Term>) -> Data:
  match left:
    case 0n: Unit
    case 1n+k:
      Sigma<&2,&2,LiveFits(capacity,index,mass(Layer.coefficient(source,index)),terms),_ =>
        LayerFits(~mass,capacity,k,1n+index,source,terms)>

def layer_count(~mass: Digits.Number -> Nat,+wanted: Nat,left: Nat,+index: Nat,+source: View.Tree<Digits.Number>,+terms: +List<Count.Term>) -> Nat:
  match left:
    case 0n: 0n
    case 1n+k:
      Nat.add(count(wanted,index,mass(Layer.coefficient(source,index)),terms),
        layer_count(~mass,wanted,k,1n+index,source,terms))

# Guarantees: with in-range writes from each nonzero source, the native layer evaluates the convolution at an ordinary cell index.
# Why it matters: zero-valued sources need no write bounds, so the usual support invariant suffices.
law codec_roof_lower_layer_unmasked:
  for ~mass: Digits.Number -> Nat
  for ~sum: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for +terms: +List<Count.Term>
  for +left: Nat
  for +index: Nat
  for +source: View.Tree<Digits.Number>
  for target: Array<Digits.Number>
  for +depth: Nat
  for +wanted: Nat
  for +initial: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +inside: {Nat.is_le(1n+wanted,Bits.word_range(depth)) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for fit: LayerFits(~mass,Bits.word_range(depth),left,index,source,terms)
  for ready: Scatter.Ready(~mass,depth,U32.from_nat(wanted),initial,target)
  Scatter.Ready(~mass,depth,U32.from_nat(wanted),Nat.add(initial,layer_count(~mass,wanted,left,index,source,terms)),
    Count.layer(left,index,terms,(View.build(Digits.Number,source),target)))

# Guarantees: all positive choices in an actual row factor fit whenever the source index plus the row width fits.
# Why it matters: sweeping a physical row only needs a bound on the support of the previous rows.
law codec_roof_lower_row_factor_fits:
  for +capacity: Nat
  for +index: Nat
  for +width: Nat
  for row: Count.Row
  for bound: {Nat.is_le(Nat.add(index,width),capacity) == True{} : Bool}
  Fits(capacity,index,Count.factor(width,row))

def SupportAt(+limit: Nat,+index: Nat,amount: Nat) -> Data:
  match amount:
    case 0n: Unit
    case 1n+k: {Nat.is_le(index,limit) == True{} : Bool}

def SourceSupport(~mass: Digits.Number -> Nat,+limit: Nat,left: Nat,+index: Nat,+source: View.Tree<Digits.Number>) -> Data:
  match left:
    case 0n: Unit
    case 1n+k:
      Sigma<&2,&2,SupportAt(limit,index,mass(Layer.coefficient(source,index))),_ =>
        SourceSupport(~mass,limit,k,1n+index,source)>

# Guarantees: a physical row fits the destination whenever the previous nonzero coefficients are supported through a compatible cell budget.
# Why it matters: the sweep only needs to maintain a support bound by rows processed to use ordinary cell indices.
law codec_roof_lower_layer_fits_from_support:
  for ~mass: Digits.Number -> Nat
  for +capacity: Nat
  for +limit: Nat
  for +left: Nat
  for +index: Nat
  for +source: View.Tree<Digits.Number>
  for +width: Nat
  for +row: Count.Row
  for +room: {Nat.is_le(Nat.add(limit,width),capacity) == True{} : Bool}
  for supported: SourceSupport(~mass,limit,left,index,source)
  LayerFits(~mass,capacity,left,index,source,Count.factor(width,row))
