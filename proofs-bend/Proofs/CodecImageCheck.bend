import Base
import ./CodecImageCheckLaws.bend as Laws
import ./CodecMass.bend as Reference
import ../Examples/CodecImageCheck.bend as Fixtures
import ../Tetris/CodecImageCheck.bend as V
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as R
import ../Tetris/BoardCodec.bend as C

def Laws.codec_image_replayed_capacity_exact(key, image):
  V.Verified{table, root, count, used, visited, exact} = image
  +n = Catalog.width(key)
  +rules = R.rules(key)
  +state = R.initial(key)
  Equal.trans(Nat, count, R.mass(n, rules, state), C.count(n, R.reference(n, rules, state)),
    exact, Reference.scalar_exact(n, rules, state))
