import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Production
import ./Arithmetic.bend as A
import ./CodecCatalogShortLaws.bend as Laws
import ./CodecDigitsLaws.bend as Values
import ./CodecMass.bend as Mass
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualReady.bend as Short
import ./CodecResidualResidue.bend as NativeProof
import ./CodecResidualResidueLaws.bend as Native
import ./CodecResidualTree.bend as TreeProof
import ./CodecResidualTreeLaws.bend as Tree
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecRoofWordRoute.bend as RouteProof
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecWide.bend as W
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWordPopulationLaws.bend as Words

def restore_rules(remaining: Nat,+rules: Residual.Rules,+state: Residual.State,prefix: +List<Bool>) ->
  {Dense.restrict(remaining,Sweep.Cursor{rules,state},prefix) ==
    Sweep.Cursor{rules,Columns.fields(Dense.restrict(remaining,Sweep.Cursor{rules,state},prefix))} : Sweep.Cursor}:
  match remaining prefix:
    case 0n _: {==}
    case 1n+k Nil{}: {==}
    case 1n++k Con{bit,tail}: restore_rules(k,rules,Residual.step(rules,k,state,bit),tail)

def route_width(+key: Catalog.Key,+prefix: +List<Bool>,+remaining: Nat,
  width: {Nat.add(List.length(&2,Bool,prefix),remaining) == Catalog.width(key) : Nat}) ->
  {Catalog.width(key) == Words.full_size(Route.grow(prefix,Words.Root{}),remaining) : Nat}:
  +sum = Nat.add(List.length(&2,Bool,prefix),remaining)
  +span = Words.full_size(Route.grow(prefix,Words.Root{}),remaining)
  Equal.sym(Nat,span,Catalog.width(key),Equal.trans(Nat,span,sum,Catalog.width(key),
    Route.codec_roof_route_width(prefix,Words.Root{},remaining),width))

def cursor_at(+key: Catalog.Key,+prefix: +List<Bool>,+remaining: Nat,
  +width: {Catalog.width(key) == Words.full_size(Route.grow(prefix,Words.Root{}),remaining) : Nat}) ->
  {Sweep.Cursor{Residual.rules(key),Native.reached(key,prefix)} ==
    Route.state(Route.grow(prefix,Words.Root{}),remaining,Sweep.Cursor{Residual.rules(key),Residual.initial(key)}) : Sweep.Cursor}:
  +route = Route.grow(prefix,Words.Root{})
  +rules = Residual.rules(key)
  +initial = Residual.initial(key)
  +root : Sweep.Cursor = Sweep.Cursor{rules,initial}
  +replayed = Dense.restrict(Catalog.width(key),root,prefix)
  +matched : Sweep.Cursor = Sweep.Cursor{rules,Native.reached(key,prefix)}
  +span = Words.full_size(route,remaining)
  +read = Interval.forward(route,[])
  +current = Route.state(route,remaining,root)
  Equal.trans(Sweep.Cursor,matched,replayed,current,
    Equal.sym(Sweep.Cursor,replayed,matched,restore_rules(Catalog.width(key),rules,initial,prefix)),
    Equal.trans(Sweep.Cursor,replayed,Dense.restrict(span,root,prefix),current,
      Equal.cong(Nat,Sweep.Cursor,n => Dense.restrict(n,root,prefix),Catalog.width(key),span,width),
      Equal.trans(Sweep.Cursor,Dense.restrict(span,root,prefix),Dense.restrict(span,root,read),current,
        Equal.cong(+List<Bool>,Sweep.Cursor,p => Dense.restrict(span,root,p),prefix,read,
          Equal.sym(+List<Bool>,read,prefix,Route.codec_roof_route_forward(prefix))),
        Route.codec_roof_native_route_cursor(remaining,route,root))))

def catalog_tree(+key: Catalog.Key,+prefix: +List<Bool>,+remaining: Nat,
  +width: {Catalog.width(key) == Words.full_size(Route.grow(prefix,Words.Root{}),remaining) : Nat},
  valid: {Catalog.valid(key) == True{} : Bool}) ->
  {Residual.reference(remaining,Residual.rules(key),Native.reached(key,prefix)) ==
    Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,Words.seen(Route.grow(prefix,Words.Root{}))) : Codec.Table<remaining>}:
  +route = Route.grow(prefix,Words.Root{})
  +rules = Residual.rules(key)
  +root : Sweep.Cursor = Sweep.Cursor{rules,Residual.initial(key)}
  +matched : Sweep.Cursor = Sweep.Cursor{rules,Native.reached(key,prefix)}
  +current = Route.state(route,remaining,root)
  +reference = Tree.reference_at(remaining,current)
  +subtree = Route.subtree(route,remaining,Codec.build(~Catalog.Key,~Catalog.structural,Words.full_size(route,remaining),key,[]))
  +target = Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,Words.seen(route))
  Equal.trans(Codec.Table<remaining>,Tree.reference_at(remaining,matched),reference,target,
    Equal.cong(Sweep.Cursor,Codec.Table<remaining>,Tree.reference_at(remaining),matched,current,
      cursor_at(key,prefix,remaining,width)),
    Equal.trans(Codec.Table<remaining>,reference,subtree,target,
      Tree.codec_residual_catalog_prefix_tree(key,route,remaining,width,valid),
      Route.codec_roof_route_reference_subtree(~Catalog.Key,~Catalog.structural,route,remaining,key)))

def Laws.codec_residual_catalog_raw_prefix_tree(key,prefix,remaining,valid,width):
  catalog_tree(key,prefix,remaining,route_width(key,prefix,remaining,width),valid)

def catalog_mass(+key: Catalog.Key,+prefix: +List<Bool>,+remaining: Nat,
  width: {Catalog.width(key) == Words.full_size(Route.grow(prefix,Words.Root{}),remaining) : Nat},
  valid: {Catalog.valid(key) == True{} : Bool}) ->
  {Residual.mass(remaining,Residual.rules(key),Native.reached(key,prefix)) ==
    Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,Words.seen(Route.grow(prefix,Words.Root{})))) : Nat}:
  +rules = Residual.rules(key)
  +state = Native.reached(key,prefix)
  +reference = Residual.reference(remaining,rules,state)
  +target = Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,Words.seen(Route.grow(prefix,Words.Root{})))
  Equal.trans(Nat,Residual.mass(remaining,rules,state),Codec.count(remaining,reference),Codec.count(remaining,target),
    Mass.scalar_exact(remaining,rules,state),
    Equal.cong(Codec.Table<remaining>,Nat,Codec.count(remaining),reference,target,catalog_tree(key,prefix,remaining,width,valid)))

def shortcut(+scalar_base: Nat,+remaining: Nat,+rules: Residual.Rules,state: Residual.State,
  short: {Nat.is_le(remaining,4n) == True{} : Bool}) ->
  {Digits.single(Residual.mass(remaining,rules,state)) == Production.count_at(scalar_base,rules,remaining,state) : Digits.Number}:
  match remaining state:
    case 0n Residual.Rejected{}: {==}
    case 1n+k Residual.Rejected{}: {==}
    case n Residual.Live{_,_,_,_,_}:
      Equal.cong(Bool,Digits.Number,b => Production.count_short(scalar_base,b,rules,n,state),True{},Nat.is_le(n,4n),
        Equal.sym(Bool,Nat.is_le(n,4n),True{},short))

def counted_shortcut(+scalar_base: Nat,+base: Nat,+remaining: Nat,+rules: Residual.Rules,+state: Residual.State,
  +short: {Nat.is_le(remaining,4n) == True{} : Bool},roomy: {Nat.is_lt(16n,base) == True{} : Bool}) ->
  Wide.Weight(base,11n,Production.count_at(scalar_base,rules,remaining,state),Residual.mass(remaining,rules,state)):
  +count = Residual.mass(remaining,rules,state)
  Short.move_number(base,11n,Digits.single(count),Production.count_at(scalar_base,rules,remaining,state),count,
    shortcut(scalar_base,remaining,rules,state,short),Short.scalar_weight(base,10n,count,Short.le_then_lt(count,16n,base,
      A.le_trans(count,Nat.pow(2n,remaining),16n,Short.mass_bound(remaining,rules,state),W.pow_exponent(remaining,4n,2n,short,{==})),roomy)))

def retarget(+base: Nat,+number: Digits.Number,+actual: Nat,+wanted: Nat,
  same: {actual == wanted : Nat},proof: Wide.Weight(base,11n,number,actual)) -> Wide.Weight(base,11n,number,wanted):
  (value,normal) = proof
  (Equal.trans(Nat,Values.value(base,number),actual,wanted,value,same),normal)

def Laws.codec_row_sweep_public_short_catalog_weight(scalar_base,base,key,prefix,remaining,valid,width,short,roomy):
  +rules = Residual.rules(key)
  +state = Native.reached(key,prefix)
  +saved = Words.seen(Route.grow(prefix,Words.Root{}))
  +target = Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved))
  retarget(base,Production.count_at(scalar_base,rules,remaining,state),Residual.mass(remaining,rules,state),target,
    catalog_mass(key,prefix,remaining,route_width(key,prefix,remaining,width),valid),
    counted_shortcut(scalar_base,base,remaining,rules,state,short,roomy))

def rejected_mass(remaining: Nat,rules: Residual.Rules) ->
  {0n == Residual.mass(remaining,rules,Residual.Rejected{}) : Nat}:
  match remaining:
    case 0n: {==}
    case 1n+k: {==}

def Laws.codec_row_sweep_public_rejected_catalog_weight(scalar_base,base,key,prefix,remaining,valid,width,rejected):
  +rules = Residual.rules(key)
  +state = Native.reached(key,prefix)
  +saved = Words.seen(Route.grow(prefix,Words.Root{}))
  +target = Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved))
  +reverse = Equal.sym(Residual.State,state,Residual.Rejected{},rejected)
  +before = Production.count_at(scalar_base,rules,remaining,Residual.Rejected{})
  +after = Production.count_at(scalar_base,rules,remaining,state)
  retarget(base,after,0n,target,
    Equal.trans(Nat,0n,Residual.mass(remaining,rules,Residual.Rejected{}),target,rejected_mass(remaining,rules),
      Equal.trans(Nat,Residual.mass(remaining,rules,Residual.Rejected{}),Residual.mass(remaining,rules,state),target,
        Equal.cong(Residual.State,Nat,s => Residual.mass(remaining,rules,s),Residual.Rejected{},state,reverse),
        catalog_mass(key,prefix,remaining,route_width(key,prefix,remaining,width),valid))),
    Short.move_number(base,11n,before,after,0n,
      Equal.cong(Residual.State,Digits.Number,Production.count_at(scalar_base,rules,remaining),Residual.Rejected{},state,reverse),
      ({==},{==})))
