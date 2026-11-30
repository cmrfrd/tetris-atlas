import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofInsertEffect.bend as EditProof
import ./CodecRoofInsertEffectLaws.bend as Edit
import ./CodecArrayMass.bend as ArrayProof
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecArrayUpdate.bend as U
import ./CodecRoofSpanInsertLaws.bend as Insert
import ./CodecRoofSpanWriteLaws.bend as Read
import ./CodecRoofSpanWrite.bend as Addr
import ./CodecRoofLayoutLaws.bend as Layout
import ./Arithmetic.bend as A
import ./CodecRoofLayerObservationLaws.bend as Laws

def written(~C: Data,~join: Merge.CoefficientJoin(),~measure: Laws.Measure(~C),~merge_add: Laws.JoinAdds(~C,~join,~measure),
  +context: C,+key: Merge.Key,+incoming: +List<Weights.Bin>,+prior: Merge.Slot,
  admitted: {Edit.may_write(key,prior) == True{} : Bool}) ->
  {Laws.slot_amount(~C,~measure,context,Edit.new_slot(~join,key,incoming,prior)) ==
    Nat.add(Laws.slot_amount(~C,~measure,context,prior),measure(context,key,incoming)) : Nat}:
  match prior:
    case Merge.Open{}: {==}
    case Merge.Used{+stored,+values,+size}:
      %Edit.codec_roof_merge_same_sound(key,stored,admitted) :
        {Laws.slot_amount(~C,~measure,context,Edit.new_slot(~join,key,incoming,Merge.Used{_,values,size})) ==
          Nat.add(Laws.slot_amount(~C,~measure,context,Merge.Used{_,values,size}),measure(context,key,incoming)) : Nat}
      merge_add(context,key,values,incoming)

def after_insert(~C: Data,~join: Merge.CoefficientJoin(),~measure: Laws.Measure(~C),~merge_add: Laws.JoinAdds(~C,~join,~measure),
  +context: C,+key: Merge.Key,+depth: Nat,+incoming: +List<Weights.Bin>,
  -before: Array<Merge.Slot>,result: Maybe<&1,Merge.Layer>,
  trace: Edit.Effect(~join,before,depth,key,incoming,result),view: U.Snapshot(Merge.Slot,before)) ->
  Laws.Added(~C,~measure,context,measure(context,key,incoming),before,result):
  match result:
    case None{}: Unit{}
    case Some{Merge.Layer{after,_,_}}:
      (+at,(+prior,(_,seen,admitted,change))) = trace
      +new = Edit.new_slot(~join,key,incoming,prior)
      +delta = measure(context,key,incoming)
      -expected = Array.set(Merge.Slot,before,at,new)
      Equal.trans(Nat,Laws.table_amount(~C,~measure,context,after),Laws.table_amount(~C,~measure,context,expected),
        Nat.add(Laws.table_amount(~C,~measure,context,before),delta),
        Equal.cong(Array<Merge.Slot>,Nat,slots => Laws.table_amount(~C,~measure,context,slots),after,expected,change),
        ArrayProof.native_delta(~Merge.Slot,~Laws.slot_amount(~C,~measure,context),before,at,new,prior,delta,
          seen,written(~C,~join,~measure,~merge_add,context,key,incoming,prior,admitted),view))

def insert_view(~C: Data,~join: Merge.CoefficientJoin(),~measure: Laws.Measure(~C),~merge_add: Laws.JoinAdds(~C,~join,~measure),
  +context: C,+key: Merge.Key,+depth: Nat,+incoming: +List<Weights.Bin>,
  +left: Nat,+at: U32,+allowance: Nat,-before: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  fits: Insert.Fits(depth,at),scope: {Nat.is_le(depth,31n) == True{} : Bool},snapshot: U.Snapshot(Merge.Slot,before)) ->
  Laws.Added(~C,~measure,context,measure(context,key,incoming),before,
    Merge.insert_with(~join,left,at,Merge.layout_limited(depth,allowance),key,incoming,Merge.Layer{before,sizes,span})):
  (+tree,+same) = snapshot
  %same : Laws.Added(~C,~measure,context,measure(context,key,incoming),_,
    Merge.insert_with(~join,left,at,Merge.layout_limited(depth,allowance),key,incoming,Merge.Layer{_,sizes,span}))
  after_insert(~C,~join,~measure,~merge_add,context,key,depth,incoming,U.build(Merge.Slot,tree),
    Merge.insert_with(~join,left,at,Merge.layout_limited(depth,allowance),key,incoming,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
    Edit.codec_roof_insert_effect(~join,left,depth,allowance,at,U.build(Merge.Slot,tree),sizes,span,key,incoming,scope,fits),
    (tree,{==}))

def Laws.codec_roof_insert_adds_observation(C,join,measure,merge_add,context,key,depth,incoming,left,at,allowance,before,sizes,span,fits,scope):
  insert_view(~C,~join,~measure,~merge_add,context,key,depth,incoming,left,at,allowance,before,sizes,span,fits,scope,U.snapshot(Merge.Slot,before))

def empty_slots(~C: Data,~measure: Laws.Measure(~C),+context: C,depth: Nat) ->
  {Laws.table_amount(~C,~measure,context,Array.new(Merge.Slot,depth,Merge.Open{})) == 0n : Nat}:
  match depth:
    case 0n: {==}
    case 1n+k:
      +same = empty_slots(~C,~measure,context,k)
      -half = Laws.table_amount(~C,~measure,context,Array.new(Merge.Slot,k,Merge.Open{}))
      %Equal.sym(Nat,half,0n,same) : {Nat.add(_,_) == 0n : Nat}
      {==}

def Laws.codec_roof_fresh_observation_zero(C,measure,context,plan):
  Merge.Layout{depth,_,_,_,_} = plan
  empty_slots(~C,~measure,context,depth)

def Laws.codec_roof_seed_observation_exact(C,measure,context,seed,plan):
  Merge.Layout{+depth,+capacity,+use_limit,+bin_limit,+mask} = plan
  +plan : Merge.Layout = Merge.Layout{depth,capacity,use_limit,bin_limit,mask}
  +at = Merge.seed_slot(plan,seed)
  +entry : Merge.Slot = Merge.Used{seed,Weights.seed(),1n}
  +amount = measure(context,seed,Weights.seed())
  -table = Array.new(Merge.Slot,depth,Merge.Open{})
  -prior = Laws.table_amount(~C,~measure,context,table)
  Equal.trans(Nat,Laws.layer_amount(~C,~measure,context,Merge.seeded_layer(plan,seed)),Nat.add(prior,amount),amount,
    ArrayMass.codec_array_set_adds_mass(~Merge.Slot,~Laws.slot_amount(~C,~measure,context),
      Array.new(Merge.Slot,depth,Merge.Open{}),at,entry,Merge.Open{},amount,Read.codec_roof_span_fresh_open(plan,at),{==}),
    Equal.cong(Nat,Nat,n => Nat.add(n,amount),prior,0n,empty_slots(~C,~measure,context,depth)))

def offer_delta(~C: Data,~join: Merge.CoefficientJoin(),~measure: Laws.Measure(~C),~merge_add: Laws.JoinAdds(~C,~join,~measure),
  +context: C,+key: Merge.Key,+depth: Nat,+allowance: Nat,+bins: +List<Weights.Bin>,
  table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Laws.Added(~C,~measure,context,measure(context,key,bins),table,
    Merge.offer_with(~join,Merge.layout_limited(depth,allowance),key,bins,
      Merge.Layer{table,sizes,span})):
  +plan = Merge.layout_limited(depth,allowance)
  +at = Merge.seed_slot(plan,key)
  Laws.codec_roof_insert_adds_observation(~C,~join,~measure,~merge_add,context,key,depth,bins,128n,at,allowance,table,sizes,span,
    Addr.natural_bound(depth,allowance,at,scope,Layout.codec_roof_merge_seed_in_range(depth,allowance,key,scope)),scope)

def placed_delta(~C: Data,~measure: Laws.Measure(~C),+context: C,+amount: Nat,
  -before: Array<Merge.Slot>,+fuel: Nat,+sizes: Merge.Sizes,+span: Merge.Span,result: Maybe<&1,Merge.Layer>,
  proof: Laws.Added(~C,~measure,context,amount,before,result)) ->
  Laws.MoreDelta(~C,~measure,context,amount,Merge.Layer{before,sizes,span},Merge.placed(fuel,sizes,result)):
  match result:
    case None{}: Unit{}
    case Some{Merge.Layer{_,_,_}}: proof

def shifted_nonempty(~C: Data,~join: Merge.CoefficientJoin(),~measure: Laws.Measure(~C),~merge_add: Laws.JoinAdds(~C,~join,~measure),
  +context: C,+key: Merge.Key,+depth: Nat,+allowance: Nat,+head: Weights.Bin,+rest: +List<Weights.Bin>,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,scope: {Nat.is_le(depth,31n) == True{} : Bool},
  view: U.Snapshot(Merge.Slot,table)) ->
  Laws.MoreDelta(~C,~measure,context,measure(context,key,Con{head,rest}),Merge.Layer{table,sizes,span},
    Merge.offer_shifted(~join,Con{head,rest},fuel,Merge.layout_limited(depth,allowance),key,
      Merge.Layer{table,sizes,span})):
  (+tree,+same) = view
  %same : Laws.MoreDelta(~C,~measure,context,measure(context,key,Con{head,rest}),Merge.Layer{_,sizes,span},
    Merge.offer_shifted(~join,Con{head,rest},fuel,Merge.layout_limited(depth,allowance),key,
      Merge.Layer{_,sizes,span}))
  placed_delta(~C,~measure,context,measure(context,key,Con{head,rest}),U.build(Merge.Slot,tree),fuel,sizes,span,
    Merge.offer_with(~join,Merge.layout_limited(depth,allowance),key,Con{head,rest},
      Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
    offer_delta(~C,~join,~measure,~merge_add,context,key,depth,allowance,Con{head,rest},U.build(Merge.Slot,tree),sizes,span,scope))

def shifted_zero(~C: Data,~measure: Laws.Measure(~C),~empty: Laws.EmptyZero(~C,~measure),+context: C,+key: Merge.Key,layer: Merge.Layer) ->
  {Laws.layer_amount(~C,~measure,context,layer) ==
    Nat.add(Laws.layer_amount(~C,~measure,context,layer),measure(context,key,[])) : Nat}:
  +amount = measure(context,key,[])
  +before = Laws.layer_amount(~C,~measure,context,layer)
  Equal.trans(Nat,before,Nat.add(before,0n),Nat.add(before,amount),
    Equal.sym(Nat,Nat.add(before,0n),before,A.add_zero(before)),
    Equal.cong(Nat,Nat,n => Nat.add(before,n),0n,amount,Equal.sym(Nat,amount,0n,empty(context,key))))

def shifted_delta(~C: Data,~join: Merge.CoefficientJoin(),~measure: Laws.Measure(~C),~merge_add: Laws.JoinAdds(~C,~join,~measure),
  ~empty: Laws.EmptyZero(~C,~measure),+context: C,+key: Merge.Key,+depth: Nat,+allowance: Nat,+bins: +List<Weights.Bin>,
  layer: Merge.Layer,+fuel: Nat,scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Laws.MoreDelta(~C,~measure,context,measure(context,key,bins),layer,
    Merge.offer_shifted(~join,bins,fuel,Merge.layout_limited(depth,allowance),key,layer)):
  match bins layer:
    case Nil{} _: shifted_zero(~C,~measure,~empty,context,key,layer)
    case Con{+head,+rest} Merge.Layer{table,+sizes,+span}:
      shifted_nonempty(~C,~join,~measure,~merge_add,context,key,depth,allowance,head,rest,table,sizes,span,fuel,scope,U.snapshot(Merge.Slot,table))

def Laws.codec_roof_advance_adds_observation(C,join,measure,merge_add,empty,project,context,depth,allowance,cap,shapes,border,cursor,column,byte,bins,layer,fuel,scope):
  Upper.Byte{_,cost,cells} = byte
  +key = project(Upper.with_column(cursor,column,byte))
  shifted_delta(~C,~join,~measure,~merge_add,~empty,context,key,depth,allowance,
    Weights.shift(bins,cost,Nat.is_eq(Nat.mod(cells,2n),1n),cap),layer,fuel,scope)
