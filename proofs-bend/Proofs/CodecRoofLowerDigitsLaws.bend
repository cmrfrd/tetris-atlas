import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecArrayAllLaws.bend as All
import ./CodecRoofBandDigitsLaws.bend as DigitsProof
import ./CodecRoofFactorBoundsLaws.bend as Factors
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix

# 269. Normalized digits in the native lower coefficient sweep

def Table(~base: Nat,table: Array<Digits.Number>) -> Data:
  All.All(~Digits.Number,~DigitsProof.Normal,base,table)

def Added(~base: Nat,~plus: Digits.Number -> Digits.Number -> Digits.Number) -> Type:
  @+left: Digits.Number -> @+right: Digits.Number ->
    DigitsProof.Normal(base,left) -> DigitsProof.Normal(base,right) ->
    DigitsProof.Normal(base,plus(left,right))

def Scaled(~base: Nat,~times: Nat -> Digits.Number -> Digits.Number) -> Type:
  @+factor: Nat -> @+value: Digits.Number ->
    {Nat.is_le(factor,1716n) == True{} : Bool} -> DigitsProof.Normal(base,value) ->
    DigitsProof.Normal(base,times(factor,value))

# Guarantees: the arithmetic-parameterized lower-row scatter preserves normalization of every coefficient, using the normalized arithmetic and weight bounds.
# Why it matters: a row only changes the addressed coefficient and the update can reuse the array invariant.
law codec_roof_lower_scatter_with_normal:
  for ~base: Nat
  for ~plus: Digits.Number -> Digits.Number -> Digits.Number
  for ~times: Nat -> Digits.Number -> Digits.Number
  for ~add: Added(~base,~plus)
  for ~scale: Scaled(~base,~times)
  for +terms: +List<Count.Term>
  for +index: Nat
  for +amount: Digits.Number
  for table: Array<Digits.Number>
  for +amount_ok: DigitsProof.Normal(base,amount)
  for factors: Factors.Weights(1716n,terms)
  for ready: Table(~base,table)
  Table(~base,Count.scatter_with(~plus,~times,terms,index,amount,table))

# Guarantees: each actual lower-row scatter preserves normalization of every coefficient, using the normalized arithmetic and weight bounds.
# Why it matters: a row only changes the addressed coefficient and the update can reuse the array invariant.
law codec_roof_lower_scatter_normal:
  for ~base: Nat
  for ~add: Added(~base,~Digits.add)
  for ~scale: Scaled(~base,~Digits.scale_weight)
  for +terms: +List<Count.Term>
  for +index: Nat
  for +amount: Digits.Number
  for table: Array<Digits.Number>
  for +amount_ok: DigitsProof.Normal(base,amount)
  for factors: Factors.Weights(1716n,terms)
  for ready: Table(~base,table)
  Table(~base,Count.scatter(terms,index,amount,table))

# Guarantees: the actual lower coefficient table for the supplied masks is normalized under the native arithmetic closure laws.
# Why it matters: the lower join can use the same invariant for every coefficient it reads, including zero coefficients.
law codec_roof_lower_coefficients_normal:
  for ~base: Nat
  for ~add: Added(~base,~Digits.add)
  for ~scale: Scaled(~base,~Digits.scale_weight)
  for +rows: Nat
  for +width: Nat
  for +area: Nat
  for +columns: +List<Count.Fixed>
  for +fits: {Nat.is_le(List.length(&2,Count.Fixed,columns),13n) == True{} : Bool}
  for one: DigitsProof.Normal(base,Digits.single(1n))
  Table(~base,Count.coefficients(rows,width,area,columns))

# Guarantees: every coefficient produced from a ten-column prefix mask has normalized digits if native addition preserves them.
# Why it matters: the actual radix, seed, and row scales discharge the other premises for the lower cache of the roof join.
law codec_roof_native_lower_coefficients_normal:
  for ~add: Added(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~Digits.add)
  for +rows: Nat
  for +area: Nat
  for +prefix: +List<Bool>
  Table(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Count.coefficients(rows,10n,area,Upper.masks(10n,prefix)))

def Cache(~base: Nat,value: Maybe<&1,Band.Cache>) -> Data:
  match value:
    case None{}: Unit
    case Some{Band.Cache{_,_,_,table}}: Table(~base,table)

# Guarantees: the production lower cache for every full-height column-major prefix contains normalized coefficients if native addition preserves normalization.
# Why it matters: the roof join can use the actual builder's digit invariant with no separate premise about its seed or row-weight bounds.
law codec_roof_prefix_lower_cache_normal:
  for ~add: Added(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~Digits.add)
  for +prefix: +List<Bool>
  for +cap: Nat
  Cache(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Band.build(Prefix.key(cap),12n,Upper.masks(10n,prefix)))

# Guarantees: the actual full-height prefix cache has normalized coefficients using native arithmetic.
# Why it matters: the masked count can use its lower cache without an addition premise.
law codec_roof_native_prefix_cache_normal:
  for +prefix: +List<Bool>
  for +cap: Nat
  Cache(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Band.build(Prefix.key(cap),12n,Upper.masks(10n,prefix)))
