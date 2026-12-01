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

def hole_cap(query: Population.Query) -> Nat:
  Population.Query{_,cap} = query
  cap

def base(cap: Nat,bits: +List<Bool>) -> Bool:
  Catalog.structural(Population.key(cap),bits)

def exclude(cap: Nat,bits: +List<Bool>) -> Bool:
  Population.excluded(Population.Query{[],cap},bits)

def removed(+cap: Nat,+bits: +List<Bool>) -> Bool:
  Bool.and(base(cap,bits),exclude(cap,bits))

def structural(+left: Nat,+route: Words.Route,+query: Population.Query) -> Nat:
  Codec.count(left,Codec.build(~Nat,~base,left,hole_cap(query),Words.seen(route)))

def retained(+left: Nat,+route: Words.Route,+query: Population.Query) -> Nat:
  Difference.kept(~Nat,~base,~exclude,left,hole_cap(query),Words.seen(route))

def removed_at(+left: Nat,+route: Words.Route,+cap: Nat) -> Nat:
  Difference.removed(~Nat,~base,~exclude,left,cap,Words.seen(route))

# Guarantees: the ordinary removed subtree counts exactly the physical roof exclusions at the corresponding full-height prefix.
# Why it matters: the removed count from the physical prefix counter is the branch weight of the unmasked reference.
law codec_roof_subtree_removed_exact:
  for +left: Nat
  for +route: Words.Route
  for +query: Population.Query
  for +at: {Words.full_size(route,left) == 200n : Nat}
  for +same: {requested(query) == Interval.forward(route,[]) : +List<Bool>}
  {Population.cardinality(query) == removed_at(left,route,hole_cap(query)) : Nat}

# Guarantees: the structural subtree capacity is exactly its excluded physical count plus its retained dense capacity.
# Why it matters: subtracting the physical count gives the ordinary retained interval size for every supported prefix.
law codec_roof_subtree_partition:
  for +left: Nat
  for +route: Words.Route
  for +query: Population.Query
  for at: {Words.full_size(route,left) == 200n : Nat}
  for same: {requested(query) == Interval.forward(route,[]) : +List<Bool>}
  {structural(left,route,query) == Nat.add(Population.cardinality(query),retained(left,route,query)) : Nat}


def physical(+route: Words.Route,cap: Nat) -> Nat:
  Population.cardinality(Population.Query{Interval.forward(route,[]),cap})

# Guarantees: the physical pool partitions exactly into the two possible next bits.
# Why it matters: a deferred prefix count can be recovered from its child counts without skipping or counting any board twice.
law codec_roof_physical_child_partition:
  for +left: Nat
  for +route: Words.Route
  for +cap: Nat
  for +at: {Words.full_size(route,1n+left) == 200n : Nat}
  {physical(route,cap) ==
    Nat.add(physical(Words.Branch{False{},route},cap),physical(Words.Branch{True{},route},cap)) : Nat}
