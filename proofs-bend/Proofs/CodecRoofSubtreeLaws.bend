import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecDifferenceLaws.bend as Difference
import ./CodecRoofStructuralCapacityLaws.bend as Population
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecWordPopulationLaws.bend as Words

# 287. Exact physical counts in the ordinary roof reference subtree

def requested(+query: Population.Query) -> +List<Bool>:
  Population.Query{prefix,_} = query
  prefix

def base(query: Population.Query,bits: +List<Bool>) -> Bool:
  Population.Query{_,cap} = query
  Catalog.structural(Population.key(cap),bits)

def removed(+query: Population.Query,+bits: +List<Bool>) -> Bool:
  Bool.and(base(query,bits),Population.excluded(query,bits))

def structural(+left: Nat,+route: Words.Route,+query: Population.Query) -> Nat:
  Codec.count(left,Codec.build(~Population.Query,~base,left,query,Words.seen(route)))

def retained(+left: Nat,+route: Words.Route,+query: Population.Query) -> Nat:
  Difference.kept(~Population.Query,~base,~Population.excluded,left,query,Words.seen(route))

# Guarantees: the ordinary removed subtree counts exactly the physical roof exclusions at the corresponding full-height prefix.
# Why it matters: the removed count from the physical prefix counter is the branch weight of the unmasked reference.
law codec_roof_subtree_removed_exact:
  for +left: Nat
  for +route: Words.Route
  for +query: Population.Query
  for +at: {Words.full_size(route,left) == 200n : Nat}
  for +same: {requested(query) == Interval.forward(route,[]) : +List<Bool>}
  {Population.cardinality(query) == Difference.removed(~Population.Query,~base,~Population.excluded,left,query,Words.seen(route)) : Nat}

# Guarantees: the structural subtree capacity is exactly its excluded physical count plus its retained dense capacity.
# Why it matters: subtracting the physical count gives the ordinary retained interval size for every supported prefix.
law codec_roof_subtree_partition:
  for +left: Nat
  for +route: Words.Route
  for +query: Population.Query
  for at: {Words.full_size(route,left) == 200n : Nat}
  for same: {requested(query) == Interval.forward(route,[]) : +List<Bool>}
  {structural(left,route,query) == Nat.add(Population.cardinality(query),retained(left,route,query)) : Nat}
