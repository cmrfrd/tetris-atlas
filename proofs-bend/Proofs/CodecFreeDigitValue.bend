import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecDigitsLaws.bend as Values
import ./CodecFreeArithmetic.bend as ArithmeticProof
import ./CodecFreeArithmeticLaws.bend as Arithmetic
import ./CodecFreeDigitNormal.bend as NormalProof
import ./CodecFreeDigitNormalLaws.bend as Normal
import ./CodecFreeDigitValueLaws.bend as Laws
import ./CodecRoofBandDigits.bend as BandProof
import ./CodecRoofBandDigitsLaws.bend as Band
import ./CodecRoofFactorBounds.bend as FactorProof
import ./CodecRoofFactorBoundsLaws.bend as Factor

def additive(radix: Normal.Radix,+a: Digits.Number,+b: Digits.Number) ->
  {Laws.value(radix,Digits.add(a,b)) == Nat.add(Laws.value(radix,a),Laws.value(radix,b)) : Nat}:
  Normal.Radix{+base,_,+same,_} = radix
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +sum = Digits.add(a,b)
  +observed = Nat.add(Values.value(base,a),Values.value(base,b))
  +target = Nat.add(Values.value(fixed,a),Values.value(fixed,b))
  Equal.trans(Nat,Values.value(base,sum),Values.value(fixed,sum),observed,
    Equal.cong(Nat,Nat,n => Values.value(n,sum),base,fixed,same),
    Equal.trans(Nat,Values.value(fixed,sum),target,observed,Band.codec_roof_native_add_value(a,b),
      Equal.cong(Nat,Nat,n => Nat.add(Values.value(n,a),Values.value(n,b)),fixed,base,Equal.sym(Nat,base,fixed,same))))

def scaled(radix: Normal.Radix,+factor: Nat,+n: Digits.Number) ->
  {Laws.value(radix,Digits.scale_weight(factor,n)) == Nat.mul(factor,Laws.value(radix,n)) : Nat}:
  Normal.Radix{+base,_,+same,_} = radix
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +product = Digits.scale_weight(factor,n)
  +observed = Nat.mul(factor,Values.value(base,n))
  +target = Nat.mul(factor,Values.value(fixed,n))
  Equal.trans(Nat,Values.value(base,product),Values.value(fixed,product),observed,
    Equal.cong(Nat,Nat,x => Values.value(x,product),base,fixed,same),
    Equal.trans(Nat,Values.value(fixed,product),target,observed,Factor.codec_roof_native_scale_value(factor,n),
      Equal.cong(Nat,Nat,x => Nat.mul(factor,Values.value(x,n)),fixed,base,Equal.sym(Nat,base,fixed,same))))

def add_values() -> Arithmetic.AddValues(~Normal.Radix,~Digits.Number,~Digits.add,~Laws.value):
  +radix => +a => +b => additive(radix,a,b)

def scale_values() -> Arithmetic.ScaleValues(~Normal.Radix,~Digits.Number,~Digits.scale_weight,~Laws.value):
  +radix => +f => +a => scaled(radix,f,a)

def seed(radix: Normal.Radix,+number: Digits.Number,+n: Nat,
  known: {Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),number) == n : Nat}) ->
  {Laws.value(radix,number) == n : Nat}:
  Normal.Radix{+base,_,same,_} = radix
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  Equal.trans(Nat,Values.value(base,number),Values.value(fixed,number),n,
    Equal.cong(Nat,Nat,b => Values.value(b,number),base,fixed,same),known)

def verified(+radix: Normal.Radix,+rows: Nat,+suffix: Nat,+modulus: Nat,+need: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32) ->
  {Laws.value(radix,Free.count(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,suffix,modulus,need,ones,zeros,common,occupied)) ==
    Free.count(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar,rows,suffix,modulus,need,ones,zeros,common,occupied) : Nat}:
  Arithmetic.codec_free_row_count_seeded_exact(~Normal.Radix,~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,~Laws.value,
    ~add_values(),~scale_values(),radix,rows,suffix,modulus,need,ones,zeros,common,occupied,seed(radix,Digits.from_nat(0n),0n,{==}),seed(radix,Digits.from_nat(1n),1n,{==}))

def Laws.codec_free_row_native_value(rows,suffix,modulus,need,ones,zeros,common,occupied):
  verified(Normal.native_radix(),rows,suffix,modulus,need,ones,zeros,common,occupied)
