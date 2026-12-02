import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Production
import ./CodecPublicPrefixLaws.bend as Prefix
import ./CodecWideSelectLaws.bend as Wide

# 414. Checked structural compile plan

def initial(+key: Catalog.Key) -> Sweep.Cursor:
  Sweep.Cursor{Residual.rules(key),Residual.initial(key)}

def size_at(+base: Nat,+key: Catalog.Key) -> Digits.Number:
  Production.mass_at(base,Catalog.width(key),initial(key))

# Guarantees: compilation of a valid key starts at the empty prefix and stores the weight computed by the native counter there.
# Why it matters: the public decoder reads the capacity of the same plan the rank and select walks use.
law codec_structural_compile_plan:
  for +base: Nat
  for +key: Catalog.Key
  for valid: {Catalog.valid(key) == True{} : Bool}
  {Production.compile_at(base,key) == Some{Production.WidePlan{initial(key),size_at(base,key)}} : Maybe<&2,Production.Codec<key>>}

# Guarantees: the stored root count is the exact structural capacity in at most eleven canonical digits.
# Why it matters: filters can subtract their exact exclusion counts from the capacity produced by the actual compiler.
law codec_structural_compile_capacity:
  for +base: Nat
  for +key: Catalog.Key
  for +valid: {Catalog.valid(key) == True{} : Bool}
  for +radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}
  Wide.Weight(base,11n,size_at(base,key),Prefix.Count(key,[],Catalog.width(key)))
