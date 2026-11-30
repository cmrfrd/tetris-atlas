import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecArrayAddressLaws.bend as Addr
import ./Bits.bend as Bits

# 124. Exact reads after weighted roof emission

def slot(+holes: Nat, odd: Bool) -> Nat:
  match odd:
    case False{}: Nat.mul(holes,2n)
    case True{}: 1n+Nat.mul(holes,2n)

def Read(-table: Array<Digits.Number>,+at: U32,+value: Digits.Number) -> Data:
  {Array.get(Digits.Number,table,at) == (table,value) : Array<Digits.Number> & Digits.Number}

def Admitted(+depth: Nat,bins: +List<Weights.Bin>) -> Data:
  match bins:
    case Nil{}: Unit
    case Con{Weights.Bin{holes,_,_},more}:
      Sigma<&2,&2,{Nat.is_le(2n+Nat.mul(holes,2n),Bits.word_range(depth)) == True{} : Bool},_ => Admitted(depth,more)>

def update_at(~add: Digits.Number -> Digits.Number -> Digits.Number,
  +index: Nat,+read: U32,+old: Digits.Number,+value: Digits.Number) -> Digits.Number:
  Bool.pick(Digits.Number,Nat.is_eq(index,U32.to_nat(read)),add(old,value),old)

def expected_pair(~add: Digits.Number -> Digits.Number -> Digits.Number,
  +holes: Nat,+read: U32,+even: Digits.Number,+odd: Digits.Number,+old: Digits.Number) -> Digits.Number:
  +index = Nat.mul(holes,2n)
  update_at(~add,1n+index,read,update_at(~add,index,read,old,even),odd)

def value_after(~add: Digits.Number -> Digits.Number -> Digits.Number,+read: U32,
  bins: +List<Weights.Bin>,+initial: Digits.Number) -> Digits.Number:
  match bins:
    case Nil{}: initial
    case Con{Weights.Bin{holes,even,odd},more}:
      value_after(~add,read,more,expected_pair(~add,holes,read,even,odd,initial))

# Guarantees: an in-range read after the native weighted emission equals the ordered updates to its numeric bucket.
# Why it matters: sparse hole/parity spectra are accumulated into the native array without aliasing or losing coefficients.
law codec_roof_emit_read_exact:
  for ~add: Digits.Number -> Digits.Number -> Digits.Number
  for +bins: +List<Weights.Bin>
  for table: Array<Digits.Number>
  for +depth: Nat
  for +read: U32
  for +old: Digits.Number
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool}
  for admitted: Admitted(depth,bins)
  for shape: Addr.AtDepth(Digits.Number,depth,table)
  for known: Read(table,read,old)
  Read(Weights.emit_with(~add,bins,table),read,value_after(~add,read,bins,old))
