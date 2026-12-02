import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofSpectrum.bend as Spectrum
import ../Tetris/CodecRoofUpper.bend as Upper

# 426. Reusing the upper roof spectrum across lower masks

# Guarantees: equal upper masks give identical upper column options under every forced-row restriction.
# Why it matters: lower masks can change without changing any of the geometry scans.
law codec_roof_spectrum_same_schedule:
  for +first: +List<Count.Fixed>
  for +second: +List<Count.Fixed>
  for +ones: U32
  for +zeros: U32
  for +same: {Spectrum.same_upper(first,second) == True{} : Bool}
  {Bound.columns(first,ones,zeros) == Bound.columns(second,ones,zeros) : +List<+List<Upper.Byte>>}

# Guarantees: the row-correction decisions about which uniform penalties may be skipped are identical for equal upper masks.
# Why it matters: every subsequent lower-table evaluation can reuse the same correction tree.
law codec_roof_spectrum_same_known:
  for +first: +List<Count.Fixed>
  for +second: +List<Count.Fixed>
  for +same: {Spectrum.same_upper(first,second) == True{} : Bool}
  {Bound.known_rows(first,0,0) == Bound.known_rows(second,0,0) : Bound.Restriction}

# Guarantees: evaluating a prepared correction tree gives exactly the ordinary charged receipt for any matching upper mask.
# Why it matters: the sharing preserves the complete result including deferrals and avoids recounting upper geometry for each lower prefix.
law codec_roof_spectrum_rows_exact:
  for +rows: Nat
  for +first: +List<Count.Fixed>
  for +second: +List<Count.Fixed>
  for +base: Nat
  for +key: Catalog.Key
  for +cap: Nat
  for +fuel: Nat
  for +known: Bound.Restriction
  for +ones: U32
  for +zeros: U32
  for +used: Nat
  for +same: {Spectrum.same_upper(first,second) == True{} : Bool}
  {Spectrum.evaluate(Spectrum.prepare_rows(rows,first,cap,fuel,known,ones,zeros,used),base,key,second,fuel) ==
    Bound.correct_rows(~Bound.RowQuery,~Bound.charged_leaf,Bound.RowQuery{key,second,cap,fuel},base,rows,known,ones,zeros,used) : Upper.Receipt}

# Guarantees: querying a prepared plan with the same upper masks returns exactly that prefix's own native corrected count.
# Why it matters: a codec can reuse the plan with different lower constraints without changing its counted ID intervals.
law codec_roof_spectrum_read_exact:
  for +first: +List<Count.Fixed>
  for +second: +List<Count.Fixed>
  for +base: Nat
  for +key: Catalog.Key
  for +cap: Nat
  for +fuel: Nat
  for +same: {Spectrum.same_upper(first,second) == True{} : Bool}
  {Spectrum.read_fixed(base,Spectrum.prepare_fixed(key,cap,fuel,first),second) ==
    Bound.correct_rows(~Bound.RowQuery,~Bound.charged_leaf,Bound.RowQuery{key,second,cap,fuel},base,7n,
      Bound.known_rows(second,0,0),0,0,0n) : Upper.Receipt}

def key(cap: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}

def plan(+cap: Nat,prefix: +List<Bool>,fuel: Nat) -> Spectrum.Plan:
  Spectrum.prepare_fixed(key(cap),cap,fuel,Upper.masks(10n,prefix))

# Guarantees: fitting public prefixes with the same upper masks can share one plan and obtain the target's ordinary corrected count.
# Why it matters: the normal API binds the key, radix and fuel to the shared native geometry.
law codec_roof_spectrum_public_exact:
  for +quota: Nat
  for +cap: Nat
  for +first: +List<Bool>
  for +second: +List<Bool>
  for +fuel: Nat
  for first_fits: {Nat.is_le(List.length(&2,Bool,first),200n) == True{} : Bool}
  for +second_fits: {Nat.is_le(List.length(&2,Bool,second),200n) == True{} : Bool}
  for +same: {Spectrum.same_upper(Upper.masks(10n,first),Upper.masks(10n,second)) == True{} : Bool}
  {Spectrum.open(key(cap),first,fuel) == Some{plan(cap,first,fuel)} : Maybe<&2,Spectrum.Plan>} &
  {Spectrum.read_at(quota,plan(cap,first,fuel),second) == Bound.corrected_charged_at(quota,key(cap),second,fuel) : Upper.Receipt}

# Guarantees: the native reader rejects a change to an upper mask before evaluating the stored spectrum.
# Why it matters: the lower-table reweighting is confined to the geometry the plan actually counted.
law codec_roof_spectrum_reject_mismatch:
  for +base: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +first: +List<Count.Fixed>
  for +target: +List<Count.Fixed>
  for +tree: Spectrum.Tree
  for mismatch: {Spectrum.same_upper(first,target) == False{} : Bool}
  {Spectrum.read_fixed(base,Spectrum.Plan{key,fuel,first,tree},target) == Upper.Unsupported{} : Upper.Receipt}

# Guarantees: the exact masks used to build a plan always pass its upper-mask guard.
# Why it matters: a cold query can immediately read its freshly prepared spectrum.
law codec_roof_spectrum_same_self:
  for +fixed: +List<Count.Fixed>
  {Spectrum.same_upper(fixed,fixed) == True{} : Bool}
