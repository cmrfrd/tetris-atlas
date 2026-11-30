import Base
import ../Tetris/CodecDigits.bend as D
import ../Tetris/CodecRoofWeights.bend as W
import ./CodecRoofWeightsLaws.bend as S

# 140. Exact sparse spectrum merge at a factored radix

type Factors is Data:
  Quotas{upper: Nat,lower: Nat}

def base(factors: Factors) -> Nat:
  Quotas{upper,lower} = factors
  D.radix_at(upper,lower)

def MergeAt(+factors: Factors) -> Type:
  @+holes: Nat -> @+odd: Bool -> @+left: +List<W.Bin> -> @+right: +List<W.Bin> ->
  {S.total(base(factors),holes,odd,W.merge_at(left,right,base(factors))) ==
    Nat.add(S.total(base(factors),holes,odd,left),S.total(base(factors),holes,odd,right)) : Nat}

# Guarantees: the explicit-radix spectrum merge adds all coefficients exactly.
# Why it matters: carrying the factors as data keeps the chosen arithmetic exact through the merge recursion.
law codec_roof_weights_merge_factored_exact:
  for +factors: Factors
  MergeAt(factors)

# Guarantees: an explicit-radix spectrum merge is exact at the fixed 2^37 radix.
# Why it matters: a full sparse merge can use the codec's radix without expanding the radix during proof checking.
law codec_roof_weights_merge_at_fixed_radix:
  MergeAt(Quotas{D.upper_quota(),D.lower_quota()})
