import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecDigitsLaws.bend as Values
import ./CodecFreeDigitNormalLaws.bend as Normal

# 395. Exact values of the native unrestricted scan

def value(radix: Normal.Radix,number: Digits.Number) -> Nat:
  Normal.Radix{base,_,_,_} = radix
  Values.value(base,number)

# Guarantees: the unrestricted scan with the production digit operations represents exactly the natural-number scan.
# Why it matters: both wide and scalar structural weights have the same value under their shared row transfer.
law codec_free_row_native_value:
  for +rows: Nat
  for +suffix: Nat
  for +modulus: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  {value(Normal.native_radix(),
      Free.count(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,suffix,modulus,need,ones,zeros,common,occupied)) ==
    Free.count(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar,rows,suffix,modulus,need,ones,zeros,common,occupied) : Nat}
