import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as U
import ./CodecArrayMass.bend as ArrayProof
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecRoofSpanWrite.bend as Addr
import ./CodecRoofSpanWriteLaws.bend as Read
import ./CodecRoofLayoutLaws.bend as Layout
import ./CodecRoofInsertMass.bend as Proof
import ./CodecRoofInsertMassLaws.bend as Mass
import ./CodecRoofAdvanceMassLaws.bend as Laws

def offer_delta(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~base: Nat,~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +wanted: Merge.Key,+key: Merge.Key,+holes: Nat,+odd: Bool,+depth: Nat,+allowance: Nat,+bins: +List<Weights.Bin>,
  table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Mass.Added(~mass,wanted,holes,odd,Mass.increment(~mass,wanted,key,holes,odd,bins),table,
    Merge.offer_with(~(a => b => Weights.merge_with(~each,a,b,base)),Merge.layout_limited(depth,allowance),key,bins,
      Merge.Layer{table,sizes,span})):
  +plan = Merge.layout_limited(depth,allowance)
  +at = Merge.seed_slot(plan,key)
  Mass.codec_roof_insert_adds_mass(~each,~mass,~base,~sum,wanted,key,holes,odd,depth,bins,128n,at,allowance,table,sizes,span,
    Addr.natural_bound(depth,allowance,at,scope,Layout.codec_roof_merge_seed_in_range(depth,allowance,key,scope)),scope)

def placed_delta(~mass: Digits.Number -> Nat,+wanted: Merge.Key,+holes: Nat,+odd: Bool,+amount: Nat,
  -before: Array<Merge.Slot>,+fuel: Nat,+sizes: Merge.Sizes,+span: Merge.Span,result: Maybe<&1,Merge.Layer>,
  proof: Mass.Added(~mass,wanted,holes,odd,amount,before,result)) ->
  Laws.MoreDelta(~mass,wanted,holes,odd,amount,Merge.Layer{before,sizes,span},Merge.placed(fuel,sizes,result)):
  match result:
    case None{}: Unit{}
    case Some{Merge.Layer{_,_,_}}: proof

def shifted_nonempty(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~base: Nat,~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +wanted: Merge.Key,+key: Merge.Key,+holes: Nat,+odd: Bool,+depth: Nat,+allowance: Nat,+head: Weights.Bin,+rest: +List<Weights.Bin>,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,scope: {Nat.is_le(depth,31n) == True{} : Bool},
  view: U.Snapshot(Merge.Slot,table)) ->
  Laws.MoreDelta(~mass,wanted,holes,odd,Mass.increment(~mass,wanted,key,holes,odd,Con{head,rest}),Merge.Layer{table,sizes,span},
    Merge.offer_shifted(~(a => b => Weights.merge_with(~each,a,b,base)),Con{head,rest},fuel,Merge.layout_limited(depth,allowance),key,
      Merge.Layer{table,sizes,span})):
  (+tree,+same) = view
  %same : Laws.MoreDelta(~mass,wanted,holes,odd,Mass.increment(~mass,wanted,key,holes,odd,Con{head,rest}),Merge.Layer{_,sizes,span},
    Merge.offer_shifted(~(a => b => Weights.merge_with(~each,a,b,base)),Con{head,rest},fuel,Merge.layout_limited(depth,allowance),key,
      Merge.Layer{_,sizes,span}))
  placed_delta(~mass,wanted,holes,odd,Mass.increment(~mass,wanted,key,holes,odd,Con{head,rest}),U.build(Merge.Slot,tree),fuel,sizes,span,
    Merge.offer_with(~(a => b => Weights.merge_with(~each,a,b,base)),Merge.layout_limited(depth,allowance),key,Con{head,rest},
      Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
    offer_delta(~each,~mass,~base,~sum,wanted,key,holes,odd,depth,allowance,Con{head,rest},U.build(Merge.Slot,tree),sizes,span,scope))

def zero_amount(pick: Bool) -> {Bool.pick(Nat,pick,0n,0n) == 0n : Nat}:
  match pick:
    case False{}: {==}
    case True{}: {==}

def shifted_zero(~mass: Digits.Number -> Nat,+wanted: Merge.Key,+key: Merge.Key,+holes: Nat,+odd: Bool,layer: Merge.Layer) ->
  {Laws.layer_mass(~mass,wanted,holes,odd,layer) ==
    Nat.add(Laws.layer_mass(~mass,wanted,holes,odd,layer),Mass.increment(~mass,wanted,key,holes,odd,[])) : Nat}:
  +amount = Mass.increment(~mass,wanted,key,holes,odd,[])
  +before = Laws.layer_mass(~mass,wanted,holes,odd,layer)
  Equal.trans(Nat,before,Nat.add(before,0n),Nat.add(before,amount),
    Equal.sym(Nat,Nat.add(before,0n),before,A.add_zero(before)),
    Equal.cong(Nat,Nat,n => Nat.add(before,n),0n,amount,Equal.sym(Nat,amount,0n,zero_amount(Merge.same(wanted,key)))))

def shifted_delta(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~base: Nat,~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +wanted: Merge.Key,+key: Merge.Key,+holes: Nat,+odd: Bool,+depth: Nat,+allowance: Nat,+bins: +List<Weights.Bin>,
  layer: Merge.Layer,+fuel: Nat,scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Laws.MoreDelta(~mass,wanted,holes,odd,Mass.increment(~mass,wanted,key,holes,odd,bins),layer,
    Merge.offer_shifted(~(a => b => Weights.merge_with(~each,a,b,base)),bins,fuel,Merge.layout_limited(depth,allowance),key,layer)):
  match bins layer:
    case Nil{} _: shifted_zero(~mass,wanted,key,holes,odd,layer)
    case Con{+head,+rest} Merge.Layer{table,+sizes,+span}:
      shifted_nonempty(~each,~mass,~base,~sum,wanted,key,holes,odd,depth,allowance,head,rest,table,sizes,span,fuel,scope,U.snapshot(Merge.Slot,table))

def Laws.codec_roof_advance_adds_mass(each,mass,project,base,sum,wanted,holes,odd,depth,allowance,cap,shapes,border,cursor,column,byte,bins,layer,fuel,scope):
  Upper.Byte{_,cost,cells} = byte
  +key = project(Upper.with_column(cursor,column,byte))
  shifted_delta(~each,~mass,~base,~sum,wanted,key,holes,odd,depth,allowance,
    Weights.shift(bins,cost,Nat.is_eq(Nat.mod(cells,2n),1n),cap),layer,fuel,scope)

def empty_slots(~mass: Digits.Number -> Nat,+wanted: Merge.Key,+holes: Nat,+odd: Bool,depth: Nat) ->
  {ArrayMass.total(~Merge.Slot,~Mass.contribution(~mass,wanted,holes,odd),Array.new(Merge.Slot,depth,Merge.Open{})) == 0n : Nat}:
  match depth:
    case 0n: {==}
    case 1n+k:
      +same = empty_slots(~mass,wanted,holes,odd,k)
      -half = ArrayMass.total(~Merge.Slot,~Mass.contribution(~mass,wanted,holes,odd),Array.new(Merge.Slot,k,Merge.Open{}))
      %Equal.sym(Nat,half,0n,same) : {Nat.add(_,_) == 0n : Nat}
      {==}

def Laws.codec_roof_fresh_mass_zero(mass,wanted,holes,odd,plan):
  Merge.Layout{depth,_,_,_,_} = plan
  empty_slots(~mass,wanted,holes,odd,depth)

def Laws.codec_roof_seed_adds_mass(mass,wanted,seed,holes,odd,plan):
  Merge.Layout{+depth,+capacity,+limit,+allowance,+mask} = plan
  +plan : Merge.Layout = Merge.Layout{depth,capacity,limit,allowance,mask}
  +at = Merge.seed_slot(plan,seed)
  +new : Merge.Slot = Merge.Used{seed,Weights.seed(),1n}
  -table = Array.new(Merge.Slot,depth,Merge.Open{})
  +amount = Mass.increment(~mass,wanted,seed,holes,odd,Weights.seed())
  -prior = ArrayMass.total(~Merge.Slot,~Mass.contribution(~mass,wanted,holes,odd),table)
  -final = Laws.layer_mass(~mass,wanted,holes,odd,Merge.seeded_layer(plan,seed))
  Equal.trans(Nat,final,Nat.add(prior,amount),amount,
    ArrayMass.codec_array_set_adds_mass(~Merge.Slot,~Mass.contribution(~mass,wanted,holes,odd),
      Array.new(Merge.Slot,depth,Merge.Open{}),at,new,Merge.Open{},amount,Read.codec_roof_span_fresh_open(plan,at),{==}),
    Equal.cong(Nat,Nat,n => Nat.add(n,amount),prior,0n,empty_slots(~mass,wanted,holes,odd,depth)))
