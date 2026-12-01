import Base
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecWideSelectLaws.bend as Wide

# 274. Digit limits from binary count ceilings

# Guarantees: a normalized number below a radix power fits the corresponding number of digits.
# Why it matters: a separately checked arithmetic ceiling can establish the storage budget of the actual digits.
law codec_digits_fit_below_power:
  for +base: Nat
  for +limbs: Nat
  for +room: Nat
  for +number: Digits.Number
  for enough: {Nat.is_le(2n,base) == True{} : Bool}
  for normal: Sub.Valid(base,room,number)
  for below: {Nat.is_le(1n+Values.value(base,number),Nat.pow(base,limbs)) == True{} : Bool}
  Sub.Valid(base,limbs,number)

# Guarantees: the full-height masked roof count ceiling is strictly below the native eleven-limb capacity.
# Why it matters: the native row correction can budget its relaxed counts before restricting them to structural boards.
law codec_roof_native_leaf_power_limit:
  {Nat.is_le(1n+Nat.pow(2n,291n),Nat.pow(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n)) == True{} : Bool}

# Guarantees: a normalized native leaf count within the binary ceiling is an exact canonical weight for row correction.
# Why it matters: the leaf digit bound follows from its own population ceiling.
law codec_roof_native_leaf_digits_fit:
  for +room: Nat
  for +number: Digits.Number
  for +count: Nat
  for normal: Sub.Valid(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),room,number)
  for +exact: {Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),number) == count : Nat}
  for within: {Nat.is_le(count,Nat.pow(2n,291n)) == True{} : Bool}
  Wide.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,number,count)
