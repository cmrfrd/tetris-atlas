import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecRoofBandDigitsLaws.bend as Band

# 393. Normalized wide coefficients in the unrestricted scan

type Radix is Data:
  Radix{base: Nat, ceiling: Nat, exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
    bound: {ceiling == Nat.pow(2n,14n) : Nat}}

def Ready(radix: Radix,number: Digits.Number) -> Data:
  Radix{base,_,_,_} = radix
  Band.Normal(base,number)

def native_radix() -> Radix:
  Radix{Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Nat.pow(2n,14n),{==},{==}}

# Guarantees: each result of the wide unrestricted row scan at catalog width has normalized digits at the configured radix.
# Why it matters: numerical correctness can imply the public limb bound once the count is bounded.
law codec_free_row_native_normal:
  for +rows: Nat
  for +suffix: Nat
  for +modulus: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for +width: {Nat.is_le(suffix,13n) == True{} : Bool}
  Ready(native_radix(),
    Free.count(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,suffix,modulus,need,ones,zeros,common,occupied))
