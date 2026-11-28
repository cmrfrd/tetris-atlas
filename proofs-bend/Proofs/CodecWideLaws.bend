import Base
import ../Tetris/CodecWideCount.bend as W
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecWide.bend as Codec

# 31. Wide codec counts

# Guarantees: carrying from the low limb preserves the natural number.
# Why it matters: native limbs can represent counts beyond one native word.
law codec_wide_normalize_exact:
  for +quota: Nat
  for +high: Nat
  for +low: Nat
  {W.value_at(1n+quota, W.normalized_at(1n+quota, high, low)) ==
    W.value_at(1n+quota, W.Count{high, low}) : Nat}

# Guarantees: wide addition denotes natural-number addition at every positive radix.
# Why it matters: summing child counts preserves exact density.
law codec_wide_add_exact:
  for +quota: Nat
  for +a: W.Count
  for +b: W.Count
  {W.value_at(1n+quota, W.add_at(1n+quota, a, b)) ==
    Nat.add(W.value_at(1n+quota, a), W.value_at(1n+quota, b)) : Nat}

# Guarantees: wide scaling denotes natural-number multiplication.
# Why it matters: all equally weighted height groups can be summed with one scale.
law codec_wide_scale_exact:
  for +quota: Nat
  for +factor: Nat
  for +value: W.Count
  {W.value_at(1n+quota, W.scale_at(1n+quota, factor, value)) ==
    Nat.mul(factor, W.value_at(1n+quota, value)) : Nat}

# Guarantees: removing a smaller digit pair without borrowing restores the original amount when added back.
# Why it matters: select preserves the local ID when both limbs can subtract directly.
law codec_wide_difference_plain:
  for +quota: Nat
  for +high: Nat
  for +low: Nat
  for +other_high: Nat
  for +other_low: Nat
  for high_fits: {Nat.is_le(other_high, high) == True{} : Bool}
  for +low_fits: {Nat.is_le(other_low, low) == True{} : Bool}
  {Nat.add(W.value_at(1n+quota, W.difference_at(1n+quota, W.Count{high, low}, W.Count{other_high, other_low})),
    W.value_at(1n+quota, W.Count{other_high, other_low})) == W.value_at(1n+quota, W.Count{high, low}) : Nat}

# Guarantees: borrowing exactly one high-limb unit preserves all the low-limb value.
# Why it matters: local IDs can cross the radix boundary during select.
law codec_wide_difference_borrow:
  for +quota: Nat
  for +high: Nat
  for +low: Nat
  for +other_high: Nat
  for +other_low: Nat
  for high_fits: {Nat.is_le(1n+other_high, high) == True{} : Bool}
  for low_needs_borrow: {Nat.is_lt(low, other_low) == True{} : Bool}
  for low_canonical: {Nat.is_le(other_low, quota) == True{} : Bool}
  {Nat.add(W.value_at(1n+quota, W.difference_at(1n+quota, W.Count{high, low}, W.Count{other_high, other_low})),
    W.value_at(1n+quota, W.Count{other_high, other_low})) == W.value_at(1n+quota, W.Count{high, low}) : Nat}

def compiled(-key: Catalog.Key, result: Maybe<&2, Codec.Compiled<key>>) -> Bool:
  match result:
    case None{}: False{}
    case Some{codec}: True{}

# Guarantees: every valid zero-hole catalog key produces a wide codec.
# Why it matters: the constructor covers the catalog geometry without a 48-bit count guard.
law codec_wide_compile_geometry:
  for +columns: Nat
  for +playable: Nat
  for +rows: Nat
  for geometry: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, 0n}) == True{} : Bool}
  {compiled(Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, 0n},
    Codec.compile(Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, 0n})) == True{} : Bool}

# Guarantees: every supported zero-hole geometry has at most 32^14 possible height vectors.
# Why it matters: a uniform combinatorial bound is available before constructing any codec.
law codec_wide_height_vectors_bound:
  for +columns: Nat
  for +rows: Nat
  for width: {Nat.is_le(columns, 14n) == True{} : Bool}
  for height: {Nat.is_le(rows, 28n) == True{} : Bool}
  {Nat.is_le(Nat.pow(1n+rows, columns), Nat.pow(32n, 14n)) == True{} : Bool}

def low_limb(number: W.Count) -> Nat:
  W.Count{high, low} = number
  low

# Guarantees: normalization leaves a low limb strictly below the radix.
# Why it matters: a normalized arithmetic result has a canonical low digit.
law codec_wide_normalize_low_canonical:
  for +quota: Nat
  for high: Nat
  for +value: Nat
  {Nat.is_le(low_limb(W.normalized_at(1n+quota, high, value)), quota) == True{} : Bool}

# Guarantees: lifting a native natural preserves its numerical value.
# Why it matters: both zero-hole backends expose the same ID representation.
law codec_wide_from_native_exact:
  for +quota: Nat
  for +number: Nat
  {W.value_at(1n+quota, W.lift_at(1n+quota, number)) == number : Nat}

# Guarantees: converting a canonical count with a fitting high limb returns its exact value.
# Why it matters: selecting the native backend preserves the ID at the public boundary.
law codec_wide_to_native_exact:
  for +quota: Nat
  for +high: Nat
  for +low: Nat
  for high_ok: {Nat.is_lt(high, 256n) == True{} : Bool}
  for low_ok: {Nat.is_lt(low, 1n+quota) == True{} : Bool}
  {W.narrow_at(1n+quota, W.Count{high, low}) == Some{W.value_at(1n+quota, W.Count{high, low})} : Maybe<&2, Nat>}
