import Base
import ../Tetris/CodecDigits.bend as Digits
import ./CodecWideSelectLaws.bend as Wide

# 398. Bounded scalar lift into canonical wide weights

def LiftAt(+upper: Nat,+lower: Nat) -> Type:
  +base = Digits.radix_at(upper,lower)
  @+count: Nat -> @_:{Nat.is_le(1n+count,Nat.mul(base,base)) == True{} : Bool} ->
    Wide.Weight(base,11n,Digits.from_nat_at(base,count),count)

# Guarantees: lifting a scalar below the square of the factored radix returns its exact canonical weight.
# Why it matters: the quotient and remainder fit in two digits and satisfy the public allowance.
law codec_scalar_lift_factored_weight:
  for +upper: Nat
  for +lower: Nat
  LiftAt(upper,lower)

# Guarantees: the same bounded lift holds at the configured production factors.
# Why it matters: the proof specializes without reducing the full fixed radix.
law codec_scalar_lift_native_weight:
  LiftAt(Digits.upper_quota(),Digits.lower_quota())
