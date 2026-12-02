import Base
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigits.bend as DigitProof
import ./CodecDigitsLaws.bend as Digits
import ./CodecScalarLiftLaws.bend as Laws
import ./CodecWideSelect.bend as WideProof
import ../Tetris/CodecDigits.bend as Native

def Laws.codec_scalar_lift_factored_weight(upper,lower):
  +count => small =>
    (Digits.codec_digits_lift_exact(DigitProof.combined_quota(lower,upper),count),
      Sub.scalar_valid(DigitProof.combined_quota(lower,upper),9n,count,small))

def Laws.codec_scalar_lift_native_weight():
  Laws.codec_scalar_lift_factored_weight(Native.upper_quota(),Native.lower_quota())
