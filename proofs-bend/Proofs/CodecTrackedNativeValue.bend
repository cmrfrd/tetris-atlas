import Base
import ../Tetris/CodecDigits.bend as Digits
import ./Arithmetic.bend as A
import ./CodecFreeDigitNormalLaws.bend as Normal
import ./CodecFreeDigitValue.bend as Native
import ./CodecFreeDigitValueLaws.bend as Value
import ./CodecRowSweepNativeTracked.bend as TrackedProof
import ./CodecRowSweepNativeTrackedLaws.bend as Tracked
import ./CodecTrackedNativeValueLaws.bend as Laws

def zero_value(+radix: Normal.Radix,+number: Digits.Number,zero: {Digits.is_zero(number) == True{} : Bool}) ->
  {Value.value(radix,number) == 0n : Nat}:
  match number:
    case Digits.NumberZero{}: Native.seed(radix,Digits.NumberZero{},0n,{==})
    case Digits.NumberDigit{low,high}:
      Empty.absurd({Value.value(radix,Digits.NumberDigit{low,high}) == 0n : Nat},A.false_true(zero))

def Laws.codec_row_sweep_native_tracked_catalog_value(radix,seen,bottom,suffix,playable,cap,done,upper,valid):
  Tracked.codec_row_sweep_native_tracked_reference(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,
    ~Digits.from_nat,~Normal.Radix,~Value.value,~Native.add_values(),~Native.scale_values(),~zero_value,
    radix,seen,bottom,suffix,playable,cap,done,upper,valid,
    Native.seed(radix,Digits.from_nat(0n),0n,{==}),Native.seed(radix,Digits.from_nat(1n),1n,{==}))
