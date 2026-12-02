import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweepWide.bend as Production
import ./CodecFreeNativeDigitsLaws.bend as DigitCount
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWordPopulationLaws.bend as Words

# 397. Canonical weights for live unrestricted catalog prefixes

def WeightAt(+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +rows = Nat.add(seen,1n+bottom)
      +remaining = Call.remaining(rows,bottom,suffix)
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      @_:{Call.tracks(rows,bottom,current,left,factors) == False{} : Bool} ->
        Wide.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,
          DigitCount.count(rows,bottom,suffix,key,Residual.Live{common,occupied,current,left,residue}),
          Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)))

# Guarantees: the executable wide-digit unrestricted branch returns an exact canonical eleven-limb weight when at most 291 bits remain.
# Why it matters: every prefix in the target 20-by-10 rectangle fits this limit.
law codec_row_sweep_native_untracked_weight:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  for fits: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),291n) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  WeightAt(seen,bottom,suffix,key,prefix,Native.reached(key,prefix))

def PublicAt(+base: Nat,+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +rows = Nat.add(seen,1n+bottom)
      +remaining = Call.remaining(rows,bottom,suffix)
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      @_:{Call.tracks(rows,bottom,current,left,factors) == False{} : Bool} ->
        Wide.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,
          Production.count_at(base,Residual.rules(key),remaining,Residual.Live{common,occupied,current,left,residue}),
          Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)))

# Guarantees: for an unrestricted live suffix of 48 through 291 bits, the public wide dispatch returns the exact canonical catalog weight.
# Why it matters: the public length guards select the wide-digit scan whose output was verified.
law codec_row_sweep_public_untracked_wide_weight:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  for fits: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),291n) == True{} : Bool}
  for long: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),47n) == False{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  PublicAt(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),seen,bottom,suffix,key,prefix,Native.reached(key,prefix))

# Guarantees: for an unrestricted live suffix of 5 through 47 bits, the public scalar-lift dispatch returns the exact canonical catalog weight.
# Why it matters: this covers the scalar fast path without requiring fixed-radix division to be expanded during checking.
law codec_row_sweep_public_untracked_scalar_weight:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  for after_short: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),4n) == False{} : Bool}
  for scalar: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),47n) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  PublicAt(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),seen,bottom,suffix,key,prefix,Native.reached(key,prefix))

# Guarantees: for an unrestricted live suffix of 5 through 291 bits, both public arithmetic routes return exact canonical catalog weights.
# Why it matters: callers need only the suffix bound, without supplying the scalar-versus-wide routing decision.
law codec_row_sweep_public_untracked_weight:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  for fits: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),291n) == True{} : Bool}
  for after_short: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),4n) == False{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  PublicAt(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),seen,bottom,suffix,key,prefix,Native.reached(key,prefix))

# Guarantees: at a valid typed live prefix that skips hole tracking, the public count returns the exact canonical catalog weight through 291 unread bits.
# Why it matters: one law covers the shortcut, scalar lift and wide sweep without a separate dispatch premise.
law codec_row_sweep_public_untracked_weight_through_limit:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  for fits: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),291n) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  PublicAt(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),seen,bottom,suffix,key,prefix,Native.reached(key,prefix))


# 401. Canonical catalog weights on the public scalar dispatch

def ScalarPrefixAt(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+remaining: Nat,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      Wide.Weight(base,11n,
        Production.count_at(base,Residual.rules(key),remaining,Residual.Live{common,occupied,current,left,residue}),
        Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)))

def ScalarAt(base: Nat,seen: Nat,+bottom: Nat,suffix: Nat,key: Catalog.Key,prefix: +List<Bool>,state: Residual.State) -> Type:
  ScalarPrefixAt(base,key,prefix,Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),state)

# Guarantees: every valid typed live prefix with 5 through 47 unread bits gives the exact canonical catalog weight.
# Why it matters: the scalar dispatch and its fixed-radix lift cover both outcomes of the hole-tracking decision.
law codec_row_sweep_public_scalar_weight:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  for after_short: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),4n) == False{} : Bool}
  for scalar: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),47n) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  ScalarAt(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),seen,bottom,suffix,key,prefix,Native.reached(key,prefix))
