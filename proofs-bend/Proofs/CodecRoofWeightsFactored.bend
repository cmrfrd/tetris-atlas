import Base
import ../Tetris/CodecDigits.bend as D
import ../Tetris/CodecRoofWeights.bend as W
import ./CodecRoofWeights.bend as P
import ./CodecRoofWeightsLaws.bend as S
import ./CodecDigitsLaws.bend as V
import ./CodecDigitsFactored.bend as Proof
import ./CodecDigitsFactoredLaws.bend as F
import ./CodecRoofWeightsFactoredLaws.bend as Laws

def checked(+factors: Laws.Factors,+a: D.Number,+b: D.Number) ->
  {V.value(Laws.base(factors),D.add_at(Laws.base(factors),a,b)) == Nat.add(V.value(Laws.base(factors),a),V.value(Laws.base(factors),b)) : Nat}:
  Laws.Quotas{upper,lower} = factors
  F.codec_digits_add_factored_exact(upper,lower)(a,b)

def Laws.codec_roof_weights_merge_factored_exact(factors):
  holes => odd => left => right =>
    S.codec_roof_weights_merge_mass(~Laws.Factors,~D.add_at,~V.value,~Laws.base,~checked,factors,holes,odd,left,right)

def Laws.codec_roof_weights_merge_at_fixed_radix():
  Laws.codec_roof_weights_merge_factored_exact(Laws.Quotas{D.upper_quota(),D.lower_quota()})
