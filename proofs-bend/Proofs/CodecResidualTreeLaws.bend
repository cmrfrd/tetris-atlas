import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecWordPopulationLaws.bend as Words

# 314. Counted structural reference equivalence

# Guarantees: the streaming reference tree and catalog builder produce the same counted tree for every valid key.
# Why it matters: all prefix counts, the dense interval and the reference ID ordering are identical.
law codec_residual_catalog_tree_exact:
  for +key: Catalog.Key
  for valid: {Catalog.valid(key) == True{} : Bool}
  {Residual.reference(Catalog.width(key),Residual.rules(key),Residual.initial(key)) ==
    Codec.build(~Catalog.Key,~Catalog.structural,Catalog.width(key),key,[]) : Codec.Table<Catalog.width(key)>}

def reference_mass(+left: Nat,cursor: Sweep.Cursor) -> Nat:
  Sweep.Cursor{rules,state} = cursor
  Residual.mass(left,rules,state)

def reference_at(+left: Nat,cursor: Sweep.Cursor) -> Codec.Table<left>:
  Sweep.Cursor{rules,state} = cursor
  Residual.reference(left,rules,state)

# Guarantees: a fitting route gives the same complete counted subtree in the residual and catalog references.
# Why it matters: both child ordering and every leaf decision follow the original catalog along that route.
law codec_residual_catalog_prefix_tree:
  for +key: Catalog.Key
  for +route: Words.Route
  for +left: Nat
  for width: {Catalog.width(key) == Words.full_size(route,left) : Nat}
  for valid: {Catalog.valid(key) == True{} : Bool}
  {reference_at(left,Route.state(route,left,Sweep.Cursor{Residual.rules(key),Residual.initial(key)})) ==
    Route.subtree(route,left,Codec.build(~Catalog.Key,~Catalog.structural,Words.full_size(route,left),key,[])) : Codec.Table<left>}

# Guarantees: the structural subtree at every valid prefix has the count of the exact residual cursor after those same bits.
# Why it matters: matching the cursor's reference mass suffices to prove native prefix weights for the original structural catalog.
law codec_residual_catalog_prefix_mass:
  for +key: Catalog.Key
  for +route: Words.Route
  for +left: Nat
  for width: {Catalog.width(key) == Words.full_size(route,left) : Nat}
  for valid: {Catalog.valid(key) == True{} : Bool}
  {reference_mass(left,Route.state(route,left,Sweep.Cursor{Residual.rules(key),Residual.initial(key)})) ==
    Codec.count(left,Route.subtree(route,left,Codec.build(~Catalog.Key,~Catalog.structural,
      Words.full_size(route,left),key,[]))) : Nat}
