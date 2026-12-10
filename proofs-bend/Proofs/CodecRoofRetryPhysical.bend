import Base
import ../Tetris/BoardCodec.bend as Codec
import ./Arithmetic.bend as A
import ./CodecRoofRetry.bend as RetryProof
import ./CodecRoofRetryLaws.bend as Retry
import ./CodecRoofRetryPhysicalLaws.bend as Laws
import ./CodecRoofStructuralCapacityLaws.bend as Population
import ./CodecRoofSubtree.bend as SubtreeProof
import ./CodecRoofSubtreeLaws.bend as Subtree
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecRoofWordRoute.bend as RouteProof
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecWide.bend as W
import ./CodecDifferenceLaws.bend as Difference
import ./CodecWordPopulationLaws.bend as Words

def leaf_bound(accepts: Bool) -> {Nat.is_le(Codec.size(accepts),1n) == True{} : Bool}:
  match accepts:
    case False{}: {==}
    case True{}: {==}

def built_bound(~D: Data,~rule: D -> +List<Bool> -> Bool,remaining: Nat,+context: D,+bits: +List<Bool>) ->
  {Nat.is_le(Codec.count(remaining,Codec.build(~D,~rule,remaining,context,bits)),Nat.pow(2n,remaining)) == True{} : Bool}:
  match remaining:
    case 0n: leaf_bound(rule(context,bits))
    case 1n++k:
      +zero : +List<Bool> = Con{False{},bits}
      +one : +List<Bool> = Con{True{},bits}
      +z = Codec.count(k,Codec.build(~D,~rule,k,context,zero))
      +o = Codec.count(k,Codec.build(~D,~rule,k,context,one))
      +limit = Nat.pow(2n,k)
      +sum = Nat.add(limit,limit)
      +count = Nat.add(z,o)
      A.le_right(count,sum,Nat.pow(2n,1n+k),Equal.cong(Nat,Nat,v => Nat.add(limit,v),limit,Nat.add(limit,0n),
        Equal.sym(Nat,Nat.add(limit,0n),limit,A.add_zero(limit))),
        A.le_trans(count,Nat.add(limit,o),sum,A.add_right(z,limit,o,built_bound(~D,~rule,k,context,zero)),
          A.add_left(limit,o,limit,built_bound(~D,~rule,k,context,one))))


def Laws.codec_roof_retry_routed_cardinality(cap,prefix):
  +route = Route.grow(prefix,Words.Root{})
  Equal.cong(+List<Bool>,Nat,bits => Population.cardinality(Population.Query{bits,cap}),
    Interval.forward(route,[]),prefix,Route.codec_roof_route_forward(prefix))

def span_width(+prefix: +List<Bool>,+remaining: Nat,at: Retry.AtWidth(200n,prefix,remaining)) ->
  {Words.full_size(Route.grow(prefix,Words.Root{}),remaining) == 200n : Nat}:
  Equal.trans(Nat,Words.full_size(Route.grow(prefix,Words.Root{}),remaining),
    Nat.add(List.length(&2,Bool,prefix),remaining),200n,Route.codec_roof_route_width(prefix,Words.Root{},remaining),at)

def exact_sum(+a: Nat,+b: Nat,+c: Nat,+x: Nat,+y: Nat,+z: Nat,
  parent: {a == x : Nat},zero: {b == y : Nat},one: {c == z : Nat},eq: {a == Nat.add(b,c) : Nat}) ->
  {x == Nat.add(y,z) : Nat}:
  Equal.trans(Nat,x,a,Nat.add(y,z),Equal.sym(Nat,a,x,parent),
    Equal.trans(Nat,a,Nat.add(b,c),Nat.add(y,z),eq,
      Equal.trans(Nat,Nat.add(b,c),Nat.add(y,c),Nat.add(y,z),
        Equal.cong(Nat,Nat,v => Nat.add(v,c),b,y,zero),Equal.cong(Nat,Nat,v => Nat.add(y,v),c,z,one))))

def branch_mass(+cap: Nat,+prefix: +List<Bool>,+bit: Bool) ->
  {Subtree.physical(Words.Branch{bit,Route.grow(prefix,Words.Root{})},cap) == Laws.mass(cap,Retry.child(prefix,bit)) : Nat}:
  +appended = Route.grow(Retry.child(prefix,bit),Words.Root{})
  +branch : Words.Route = Words.Branch{bit,Route.grow(prefix,Words.Root{})}
  Equal.cong(Words.Route,Nat,route => Subtree.physical(route,cap),branch,appended,
    Equal.sym(Words.Route,appended,branch,Route.codec_roof_route_appended_bit(prefix,Words.Root{},bit)))

def prefix_sum(+cap: Nat,+prefix: +List<Bool>,
  exact: {Laws.mass(cap,prefix) == Nat.add(Subtree.physical(Words.Branch{False{},Route.grow(prefix,Words.Root{})},cap),
    Subtree.physical(Words.Branch{True{},Route.grow(prefix,Words.Root{})},cap)) : Nat}) ->
  {Laws.mass(cap,prefix) == Nat.add(Laws.mass(cap,Retry.child(prefix,False{})),Laws.mass(cap,Retry.child(prefix,True{}))) : Nat}:
  +route = Route.grow(prefix,Words.Root{})
  +lo = Subtree.physical(Words.Branch{False{},route},cap)
  +hi = Subtree.physical(Words.Branch{True{},route},cap)
  exact_sum(Laws.mass(cap,prefix),lo,hi,Laws.mass(cap,prefix),Laws.mass(cap,Retry.child(prefix,False{})),
    Laws.mass(cap,Retry.child(prefix,True{})),{==},branch_mass(cap,prefix,False{}),branch_mass(cap,prefix,True{}),exact)

def route_contains(route: Words.Route,+remaining: Nat) ->
  {Nat.is_le(remaining,Words.full_size(route,remaining)) == True{} : Bool}:
  match route:
    case Words.Root{}: A.le_refl(remaining)
    case Words.Branch{_,+parent}:
      A.le_trans(remaining,1n+remaining,Words.full_size(parent,1n+remaining),
        A.le_step(remaining,remaining,A.le_refl(remaining)),route_contains(parent,1n+remaining))

def count_power_fit(+base: Nat,+mass: Nat,+remaining: Nat,+width: Nat,
  size: {Nat.is_le(remaining,width) == True{} : Bool},
  bound: {Nat.is_le(mass,Nat.pow(2n,remaining)) == True{} : Bool},
  capacity: {Nat.is_le(1n+Nat.pow(2n,width),Nat.pow(base,11n)) == True{} : Bool}) ->
  {Nat.is_le(1n+mass,Nat.pow(base,11n)) == True{} : Bool}:
  +limit = Nat.pow(2n,remaining)
  +total = Nat.pow(2n,width)
  A.le_trans(1n+mass,1n+total,Nat.pow(base,11n),
    A.le_trans(mass,limit,total,bound,W.pow_exponent(remaining,width,2n,size,{==})),capacity)

def measured_bound(~D: Data,~base: D -> +List<Bool> -> Bool,~excludes: D -> +List<Bool> -> Bool,
  +remaining: Nat,+data: D,+seen: +List<Bool>,+mass: Nat,
  exact: {mass == Difference.removed(~D,~base,~excludes,remaining,data,seen) : Nat}) ->
  {Nat.is_le(mass,Nat.pow(2n,remaining)) == True{} : Bool}:
  +taken = Difference.removed(~D,~base,~excludes,remaining,data,seen)
  A.le_left(taken,mass,Nat.pow(2n,remaining),Equal.sym(Nat,mass,taken,exact),
    built_bound(~D,~(+d => +bits => Bool.and(base(d,bits),excludes(d,bits))),remaining,data,seen))

def physical_bound(+query: Population.Query,+remaining: Nat,+route: Words.Route,
  at: {Words.full_size(route,remaining) == 200n : Nat},
  same: {Subtree.requested(query) == Interval.forward(route,[]) : +List<Bool>}) ->
  {Nat.is_le(Population.cardinality(query),Nat.pow(2n,remaining)) == True{} : Bool}:
  measured_bound(~Nat,~Subtree.base,~Subtree.exclude,remaining,Subtree.hole_cap(query),Words.seen(route),Population.cardinality(query),
    Subtree.codec_roof_subtree_removed_exact(remaining,route,query,at,same))

def count_fits(+base: Nat,+query: Population.Query,+remaining: Nat,+route: Words.Route,
  +at: {Words.full_size(route,remaining) == 200n : Nat},
  same: {Subtree.requested(query) == Interval.forward(route,[]) : +List<Bool>},
  capacity: {Nat.is_le(1n+Nat.pow(2n,200n),Nat.pow(base,11n)) == True{} : Bool}) ->
  {Nat.is_le(1n+Population.cardinality(query),Nat.pow(base,11n)) == True{} : Bool}:
  +full = Words.full_size(route,remaining)
  +size = A.le_right(remaining,full,200n,at,route_contains(route,remaining))
  count_power_fit(base,Population.cardinality(query),remaining,200n,size,physical_bound(query,remaining,route,at,same),capacity)

def Laws.codec_roof_retry_physical_partition(base,cap,prefix,remaining,at,capacity):
  +route = Route.grow(prefix,Words.Root{})
  +covered = span_width(prefix,1n+remaining,at)
  (prefix_sum(cap,prefix,Subtree.codec_roof_physical_child_partition(remaining,route,cap,covered)),
    count_fits(base,Population.Query{Interval.forward(route,[]),cap},1n+remaining,route,covered,{==},capacity))

def Laws.codec_roof_retry_physical(count,quota,cap,fuel,source,capacity,depth,prefix,remaining,at,enough):
  Retry.codec_roof_retry_from_source(~count,~(bits => Laws.mass(cap,bits)),~quota,~Population.key(cap),~fuel,~source,
    ~(+bits => +left => fits => Laws.codec_roof_retry_physical_partition(1n+quota,cap,bits,left,fits,capacity)),
    depth,prefix,remaining,at,enough)
