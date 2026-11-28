import Base
import ./CodecCatalog.bend as Example
import ../Proofs/CodecOptimizationLaws.bend as Laws
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecHoleFree.bend as H

def flat_three() -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{2n, 20n}, 3n, 0n}

# Equal leaves plus the counted-tree theorem imply equal rank and select
# for every board and every natural ID in these complete tiny domains.
law codec_holefree_matches_reference_fixtures:
  {Laws.same_leaves(4n, H.build(2n, 2n), C.build(~Catalog.Key, ~Catalog.structural, 4n, Example.flat(), [])) == True{} : Bool} &
  {Laws.same_leaves(6n, H.build(2n, 3n), C.build(~Catalog.Key, ~Catalog.structural, 6n, flat_three(), [])) == True{} : Bool}

def codec_holefree_matches_reference_fixtures():
  ({==}, {==})
