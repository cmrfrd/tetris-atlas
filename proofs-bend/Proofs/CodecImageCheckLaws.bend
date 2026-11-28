import Base
import ../Tetris/CodecImageCheck.bend as V
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as R
import ../Tetris/BoardCodec.bend as C

# 30. Packed image replay

def mass(-key: Catalog.Key, verified: V.Verified<key>) -> Nat:
  V.Verified{table, root, count, used, visited, exact} = verified
  count

# Guarantees: a replay result has exactly the reference capacity for its full key.
# Why it matters: a verified root can size a dense board-ID array.
law codec_image_replayed_capacity_exact:
  for +key: Catalog.Key
  for image: V.Verified<key>
  {mass(key, image) == C.count(Catalog.width(key), R.reference(Catalog.width(key), R.rules(key), R.initial(key))) : Nat}
