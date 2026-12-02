import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecDigits.bend as Digits
import ./Arithmetic.bend as A
import ./CodecDigits.bend as DigitProof
import ./CodecDigitsLaws.bend as Values
import ./CodecHistogramIndex.bend as Index
import ./CodecRoofBandDigits.bend as Add
import ./CodecRowSweepTracked.bend as TrackedProof
import ./CodecRowSweepTrackedLaws.bend as Tracked
import ./CodecRowSweepTrackedArithmeticLaws.bend as Laws

def scalar_add(+a: Nat,+b: Nat) ->
  {Sweep.scalar(Sweep.scalar_add(a,b)) == Nat.add(Sweep.scalar(a),Sweep.scalar(b)) : Nat}:
  {==}

def scalar_scale(+factor: Nat,+a: Nat) ->
  {Sweep.scalar(Sweep.scalar_scale(factor,a)) == Nat.mul(factor,Sweep.scalar(a)) : Nat}:
  {==}

def scalar_zero(+mass: Nat,zero: {Sweep.scalar_zero(mass) == True{} : Bool}) -> {mass == 0n : Nat}:
  Index.exact_nat(mass,0n,zero)

def Laws.codec_row_sweep_tracked_scalar_exact(rows,suffix,cap,modulus_tail,need,ones,zeros,common,occupied,scope,capacity,need_ok):
  Tracked.codec_row_sweep_tracked_exact(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,~Unit,~(_ => Sweep.scalar),
    ~(_ => scalar_add),~(_ => scalar_scale),~(_ => scalar_zero),
    Unit{},rows,suffix,cap,modulus_tail,need,ones,zeros,common,occupied,scope,capacity,need_ok,{==},{==})

def wide_zero(~lower: Nat,~upper: Nat,+value: Digits.Number,zero: {Digits.is_zero(value) == True{} : Bool}) ->
  {Values.value(Digits.radix_at(upper,lower),value) == 0n : Nat}:
  match value:
    case Digits.NumberZero{}: {==}
    case Digits.NumberDigit{low,high}: Empty.absurd({Values.value(Digits.radix_at(upper,lower),value) == 0n : Nat},A.false_true(zero))

def Laws.codec_row_sweep_tracked_wide_at_exact(lower,upper,rows,suffix,cap,modulus_tail,need,ones,zeros,common,occupied,scope,capacity,need_ok):
  Tracked.codec_row_sweep_tracked_exact(~Digits.Number,
    ~a => b => Digits.add_factored(upper,lower,a,b),
    ~f => a => Digits.scale_at(Digits.radix_at(upper,lower),f,a),
    ~f => a => Digits.scale_weight_at(lower,upper,f,a),
    ~Digits.is_zero,~a => Digits.from_nat_at(Digits.radix_at(upper,lower),a),~Unit,~(_ => Values.value(Digits.radix_at(upper,lower))),
    ~_ => +a => +b => Add.factored_value(upper,lower,a,b),
    ~_ => +f => +a => Values.codec_digits_scale_exact(DigitProof.combined_quota(lower,upper),f,a),
    ~(_ => wide_zero(~lower,~upper)),
    Unit{},rows,suffix,cap,modulus_tail,need,ones,zeros,common,occupied,scope,capacity,need_ok,
    Values.codec_digits_lift_exact(DigitProof.combined_quota(lower,upper),0n),
    Values.codec_digits_lift_exact(DigitProof.combined_quota(lower,upper),1n))
