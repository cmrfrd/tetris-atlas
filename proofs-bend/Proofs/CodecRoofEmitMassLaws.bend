import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofSpanWrite.bend as Observe
import ./CodecRoofWeightsLaws.bend as Spectrum
import ./CodecDigitsLaws.bend as Number
import ./CodecArrayAddressLaws.bend as Addr
import ./Bits.bend as Bits

# 125. Additive mass of the emitted hole and parity bucket

def slot(+holes: Nat, odd: Bool) -> Nat:
  match odd:
    case False{}: Nat.mul(holes,2n)
    case True{}: 1n+Nat.mul(holes,2n)

def choose_contribution(~mass: Digits.Number -> Nat,
  +holes: Nat,+wanted: Nat,+odd: Bool,+even: Digits.Number,+uneven: Digits.Number) -> Nat:
  Bool.pick(Nat,Nat.is_eq(holes,wanted),mass(Bool.pick(Digits.Number,odd,uneven,even)),0n)

def mass_total(~mass: Digits.Number -> Nat,+wanted: Nat,+odd: Bool,bins: +List<Weights.Bin>) -> Nat:
  match bins:
    case Nil{}: 0n
    case Con{Weights.Bin{holes,even,uneven},rest}:
      Nat.add(choose_contribution(~mass,holes,wanted,odd,even,uneven),mass_total(~mass,wanted,odd,rest))

# Guarantees: after weighted emission an in-range bucket contains its old mass plus the total matching coefficient mass.
# Why it matters: distinct hole/parity pairs never alias and a bucket accounts for all matching sparse terms.
law codec_roof_emit_bucket_additive:
  for ~add: Digits.Number -> Digits.Number -> Digits.Number
  for ~mass: Digits.Number -> Nat
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +bins: +List<Weights.Bin>
  for table: Array<Digits.Number>
  for +depth: Nat
  for +read: U32
  for +wanted: Nat
  for +odd: Bool
  for +old: Digits.Number
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool}
  for exact: {U32.to_nat(read) == slot(wanted,odd) : Nat}
  for admitted: Emit.Admitted(depth,bins)
  for shape: Addr.AtDepth(Digits.Number,depth,table)
  for known: Emit.Read(table,read,old)

  {mass(Observe.value(Digits.Number,Array.get(Digits.Number,Weights.emit_with(~add,bins,table),read))) ==
    Nat.add(mass(old),mass_total(~mass,wanted,odd,bins)) : Nat}

# Guarantees: with native digit addition at a positive compile-time radix, the bucket gains exactly its reference spectrum coefficient.
# Why it matters: this connects the native histogram to the same coefficient totals used in the shift and merge proofs.
law codec_roof_emit_bucket_at_radix:
  for ~quota: Nat
  for +bins: +List<Weights.Bin>
  for table: Array<Digits.Number>
  for +depth: Nat
  for +read: U32
  for +wanted: Nat
  for +odd: Bool
  for +old: Digits.Number
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool}
  for exact: {U32.to_nat(read) == slot(wanted,odd) : Nat}
  for admitted: Emit.Admitted(depth,bins)
  for shape: Addr.AtDepth(Digits.Number,depth,table)
  for known: Emit.Read(table,read,old)

  {Number.value(1n+quota,Observe.value(Digits.Number,Array.get(Digits.Number,Weights.emit_with(~Digits.add_at(1n+quota),bins,table),read))) ==
    Nat.add(Number.value(1n+quota,old),Spectrum.total(1n+quota,wanted,odd,bins)) : Nat}
