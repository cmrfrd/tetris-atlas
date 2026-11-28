import Base
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecMass.bend as M
import ../Tetris/CodecResidual.bend as R

# 28. Count-only memoized structural codec

# Guarantees: a typed count cache returns the exact scalar tree count for any rules, depth and state.
# Why it matters: a cache hit, miss, or mis-keyed entry cannot change branch mass.
law codec_mass_cached_exact:
  for +n: Nat
  for +rules: R.Rules
  for +state: R.State
  for +cache: M.Memo(n, rules)
  {M.count(n, rules, state, cache) == C.count(n, R.reference(n, rules, state)) : Nat}

# Guarantees: every word gets the same rank or rejection as it does in the scalar residual codec.
# Why it matters: the count-only representation preserves existing IDs.
law codec_mass_rank_exact:
  for +n: Nat
  for +rules: R.Rules
  for +state: R.State
  for +cache: M.Memo(n, rules)
  for +word: Word(n)
  {M.rank_into(n, rules, state, cache, word) == C.rank(n, R.reference(n, rules, state), word) : Maybe<&2, Nat>}

# Guarantees: every natural ID selects the same word or rejection as in the scalar residual codec.
# Why it matters: replacing the counted graph preserves decoding, including out-of-range behavior.
law codec_mass_select_exact:
  for +n: Nat
  for +rules: R.Rules
  for +state: R.State
  for +cache: M.Memo(n, rules)
  for +id: Nat
  {M.select_into(n, rules, state, cache, id) == C.select(n, R.reference(n, rules, state), id) : Maybe<&2, Word(n)>}

# Guarantees: a codec's published capacity equals the scalar residual count for its key.
# Why it matters: callers can allocate dense storage from the public capacity.
law codec_mass_capacity_exact:
  for +key: Catalog.Key
  for +codec: M.Codec<key>
  {M.size(key, codec) == C.count(Catalog.width(key), R.reference(Catalog.width(key), R.rules(key), R.initial(key))) : Nat}

# Guarantees: the public encoder returns the scalar residual rank for every board word at the key.
# Why it matters: callers using the compiled key get the same ID numbering.
law codec_mass_encode_exact:
  for +key: Catalog.Key
  for +codec: M.Codec<key>
  for +board: Catalog.Board(key)
  {M.encode(key, codec, board) == C.rank(Catalog.width(key), R.reference(Catalog.width(key), R.rules(key), R.initial(key)), board) :
    Maybe<&2, Nat>}

# Guarantees: the public decoder selects the scalar residual word for every natural ID at the key.
# Why it matters: both accepted IDs and rejections agree at the public boundary.
law codec_mass_decode_exact:
  for +key: Catalog.Key
  for +codec: M.Codec<key>
  for +id: Nat
  {M.decode(key, codec, id) == C.select(Catalog.width(key), R.reference(Catalog.width(key), R.rules(key), R.initial(key)), id) :
    Maybe<&2, Catalog.Board(key)>}
