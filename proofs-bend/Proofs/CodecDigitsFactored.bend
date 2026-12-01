import Base
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigits.bend as Proof
import ./CodecDigitsLaws.bend as Numbers
import ./CodecDigitsFactoredLaws.bend as Laws

def Laws.codec_digits_add_factored_exact(upper,lower):
  left => right => Numbers.codec_digits_add_exact(Nat.add(lower,Nat.mul(upper,1n+lower)),left,right)

def Laws.codec_digits_add_at_fixed_radix():
  Laws.codec_digits_add_factored_exact(Digits.upper_quota(),Digits.lower_quota())

def Laws.codec_digits_lift_factored_exact(lower,upper):
  scalar => Numbers.codec_digits_lift_exact(Nat.add(lower,Nat.mul(upper,1n+lower)),scalar)

def Laws.codec_digits_lift_at_fixed_radix():
  Laws.codec_digits_lift_factored_exact(Digits.lower_quota(),Digits.upper_quota())
