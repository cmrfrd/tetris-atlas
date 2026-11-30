import Base
import ./CodecRoofSpanWrite.bend as Read
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofMerge.bend as Merge
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofTermsLaws.bend as Terms

# 165. Lookup in the native sparse roof spectrum

def matches(+holes: Nat,+odd: Bool,+found: Nat,+parity: Nat) -> Bool:
  Bool.and(Nat.is_eq(holes,found),Nat.is_eq(Terms.parity(odd),parity))

def lookup(+holes: Nat,+odd: Bool,terms: +List<Band.Upper>) -> Digits.Number:
  match terms:
    case Nil{}: Digits.NumberZero{}
    case Con{Band.Upper{found,parity,value},rest}:
      Bool.pick(Digits.Number,matches(holes,odd,found,parity),value,lookup(holes,odd,rest))

def observed(+holes: Nat,+odd: Bool,spectrum: Merge.Spectrum) -> Maybe<&2,Digits.Number>:
  match spectrum:
    case Merge.Cutoff{_,_}: None{}
    case Merge.Closed{terms,_,_}: Some{lookup(holes,odd,terms)}

# Guarantees: looking up an admitted sparse-spectrum term returns the exact digit read at its histogram position.
# Why it matters: omitted zero terms still have their correct value when counting a codec prefix.
law codec_roof_finished_bin_exact:
  for table: Array<Digits.Number>
  for +cap: Nat
  for +remaining: Nat
  for +peak: Merge.Sizes
  for +holes: Nat
  for +odd: Bool
  for +within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}
  {observed(holes,odd,Merge.finish(Merge.Running{remaining,Merge.Last{table}},cap,peak)) ==
    Some{Read.value(Digits.Number,Array.get(Digits.Number,table,U32.from_nat(Emit.slot(holes,odd))))} : Maybe<&2,Digits.Number>}

def BinMass(~mass: Digits.Number -> Nat,+holes: Nat,+odd: Bool,-amount: Nat,spectrum: Merge.Spectrum) -> Data:
  match spectrum:
    case Merge.Cutoff{_,_}: Unit
    case Merge.Closed{terms,_,_}: {mass(lookup(holes,odd,terms)) == amount : Nat}
