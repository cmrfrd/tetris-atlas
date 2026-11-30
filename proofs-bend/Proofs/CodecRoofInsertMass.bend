import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofMerge.bend as KeyProof
import ./CodecRoofMergeLaws.bend as Key
import ./CodecRoofInsertEffectLaws.bend as Edit
import ./CodecRoofInsertEffect.bend as EditProof
import ./CodecRoofWeights.bend as WeightProof
import ./CodecRoofWeightsLaws.bend as Weight
import ./CodecArrayMass.bend as ArrayProof
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecArrayUpdate.bend as U
import ./CodecRoofSpanInsertLaws.bend as Insert
import ./CodecRoofInsertMassLaws.bend as Laws

def after_write(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~base: Nat,~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +wanted: Merge.Key,+key: Merge.Key,+holes: Nat,+odd: Bool,+old: +List<Weights.Bin>,+incoming: +List<Weights.Bin>,+size: Nat) ->
  {Laws.contribution(~mass,wanted,holes,odd,Edit.new_slot(~((a => b => Weights.merge_with(~each,a,b,base))),
      key,incoming,Merge.Used{key,old,size})) ==
    Nat.add(Laws.contribution(~mass,wanted,holes,odd,Merge.Used{key,old,size}),
      Bool.pick(Nat,Merge.same(wanted,key),Weight.total_mass(~(_ => mass),0n,holes,odd,incoming),0n)) : Nat}:
  +merged = Weights.merge_with(~each,old,incoming,base)
  +left = Weight.total_mass(~(_ => mass),0n,holes,odd,old)
  +right = Weight.total_mass(~(_ => mass),0n,holes,odd,incoming)
  +joined = Weight.total_mass(~(_ => mass),0n,holes,odd,merged)
  +same = Weight.codec_roof_weights_mass_congr(~(_ => mass),~(_ => mass),~0n,~base,~(_ => {==}),holes,odd,merged)
  +old_same = Weight.codec_roof_weights_mass_congr(~(_ => mass),~(_ => mass),~base,~0n,~(_ => {==}),holes,odd,old)
  +incoming_same = Weight.codec_roof_weights_mass_congr(~(_ => mass),~(_ => mass),~base,~0n,~(_ => {==}),holes,odd,incoming)
  +mid = Weight.total_mass(~(_ => mass),base,holes,odd,merged)
  +old_at_base = Weight.total_mass(~(_ => mass),base,holes,odd,old)
  +incoming_at_base = Weight.total_mass(~(_ => mass),base,holes,odd,incoming)
  WeightProof.gated_sum(Merge.same(wanted,key),left,right,joined,
    Equal.trans(Nat,joined,mid,Nat.add(left,right),same,
      Equal.trans(Nat,mid,Nat.add(old_at_base,incoming_at_base),Nat.add(left,right),
        Weight.codec_roof_weights_merge_mass(~each,~(_ => mass),~(_ => base),~(_ => sum),0n,holes,odd,old,incoming),
        Equal.trans(Nat,Nat.add(old_at_base,incoming_at_base),Nat.add(left,incoming_at_base),Nat.add(left,right),
          Equal.cong(Nat,Nat,n => Nat.add(n,incoming_at_base),old_at_base,left,old_same),
          Equal.cong(Nat,Nat,n => Nat.add(left,n),incoming_at_base,right,incoming_same)))))

def write_adds(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~base: Nat,~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +wanted: Merge.Key,+key: Merge.Key,+holes: Nat,+odd: Bool,+prior: Merge.Slot,+incoming: +List<Weights.Bin>,
  admitted: {Edit.may_write(key,prior) == True{} : Bool}) ->
  {Laws.contribution(~mass,wanted,holes,odd,Edit.new_slot(~((a => b => Weights.merge_with(~each,a,b,base))),key,incoming,prior)) ==
    Nat.add(Laws.contribution(~mass,wanted,holes,odd,prior),
      Bool.pick(Nat,Merge.same(wanted,key),Weight.total_mass(~(_ => mass),0n,holes,odd,incoming),0n)) : Nat}:
  match prior:
    case Merge.Open{}: {==}
    case Merge.Used{+stored,+old,+size}:
      %Key.codec_roof_merge_same_sound(key,stored,admitted) :
        {Laws.contribution(~mass,wanted,holes,odd,Edit.new_slot(~((a => b => Weights.merge_with(~each,a,b,base))),
            key,incoming,Merge.Used{_,old,size})) ==
          Nat.add(Laws.contribution(~mass,wanted,holes,odd,Merge.Used{_,old,size}),
            Bool.pick(Nat,Merge.same(wanted,key),Weight.total_mass(~(_ => mass),0n,holes,odd,incoming),0n)) : Nat}
      after_write(~each,~mass,~base,~sum,wanted,key,holes,odd,old,incoming,size)

def read_write_delta(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~base: Nat,~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +wanted: Merge.Key,+key: Merge.Key,+holes: Nat,+odd: Bool,+incoming: +List<Weights.Bin>,
  -before: Array<Merge.Slot>,+at: U32,+prior: Merge.Slot,
  seen: Edit.ReadAt(before,at,prior),admitted: {Edit.may_write(key,prior) == True{} : Bool},
  view: U.Snapshot(Merge.Slot,before)) ->
  {ArrayMass.total(~Merge.Slot,~Laws.contribution(~mass,wanted,holes,odd),
     Array.set(Merge.Slot,before,at,Edit.new_slot(~(a => b => Weights.merge_with(~each,a,b,base)),key,incoming,prior))) ==
    Nat.add(ArrayMass.total(~Merge.Slot,~Laws.contribution(~mass,wanted,holes,odd),before),Laws.increment(~mass,wanted,key,holes,odd,incoming)) : Nat}:
  ArrayProof.native_delta(~Merge.Slot,~Laws.contribution(~mass,wanted,holes,odd),before,at,
    Edit.new_slot(~(a => b => Weights.merge_with(~each,a,b,base)),key,incoming,prior),prior,Laws.increment(~mass,wanted,key,holes,odd,incoming),
    seen,write_adds(~each,~mass,~base,~sum,wanted,key,holes,odd,prior,incoming,admitted),view)

def after_insert(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~base: Nat,~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +wanted: Merge.Key,+key: Merge.Key,+holes: Nat,+odd: Bool,+depth: Nat,+incoming: +List<Weights.Bin>,
  -before: Array<Merge.Slot>,result: Maybe<&1,Merge.Layer>,
  trace: Edit.Effect(~(a => b => Weights.merge_with(~each,a,b,base)),before,depth,key,incoming,result),view: U.Snapshot(Merge.Slot,before)) ->
  Laws.Added(~mass,wanted,holes,odd,Laws.increment(~mass,wanted,key,holes,odd,incoming),before,result):
  match result:
    case None{}: Unit{}
    case Some{Merge.Layer{after,_,_}}:
      (+at,(+prior,(_,seen,admitted,change))) = trace
      +new = Edit.new_slot(~(a => b => Weights.merge_with(~each,a,b,base)),key,incoming,prior)
      +amount = Laws.increment(~mass,wanted,key,holes,odd,incoming)
      -expected = Array.set(Merge.Slot,before,at,new)
      Equal.trans(Nat,ArrayMass.total(~Merge.Slot,~Laws.contribution(~mass,wanted,holes,odd),after),
        ArrayMass.total(~Merge.Slot,~Laws.contribution(~mass,wanted,holes,odd),expected),
        Nat.add(ArrayMass.total(~Merge.Slot,~Laws.contribution(~mass,wanted,holes,odd),before),amount),
        Equal.cong(Array<Merge.Slot>,Nat,slots => ArrayMass.total(~Merge.Slot,~Laws.contribution(~mass,wanted,holes,odd),slots),
          after,expected,change),
        read_write_delta(~each,~mass,~base,~sum,wanted,key,holes,odd,incoming,before,at,prior,seen,admitted,view))

def insert_view(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~base: Nat,~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +wanted: Merge.Key,+key: Merge.Key,+holes: Nat,+odd: Bool,+depth: Nat,+incoming: +List<Weights.Bin>,
  +left: Nat,+at: U32,+allowance: Nat,-before: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  fits: Insert.Fits(depth,at),scope: {Nat.is_le(depth,31n) == True{} : Bool},snapshot: U.Snapshot(Merge.Slot,before)) ->
  Laws.Added(~mass,wanted,holes,odd,Laws.increment(~mass,wanted,key,holes,odd,incoming),before,
    Merge.insert_with(~(a => b => Weights.merge_with(~each,a,b,base)),left,at,Merge.layout_limited(depth,allowance),key,incoming,
      Merge.Layer{before,sizes,span})):
  (+tree,+same) = snapshot
  %same : Laws.Added(~mass,wanted,holes,odd,Laws.increment(~mass,wanted,key,holes,odd,incoming),_,
    Merge.insert_with(~(a => b => Weights.merge_with(~each,a,b,base)),left,at,Merge.layout_limited(depth,allowance),key,incoming,
      Merge.Layer{_,sizes,span}))
  after_insert(~each,~mass,~base,~sum,wanted,key,holes,odd,depth,incoming,U.build(Merge.Slot,tree),
    Merge.insert_with(~(a => b => Weights.merge_with(~each,a,b,base)),left,at,Merge.layout_limited(depth,allowance),key,incoming,
      Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
    Edit.codec_roof_insert_effect(~(a => b => Weights.merge_with(~each,a,b,base)),left,depth,allowance,at,
      U.build(Merge.Slot,tree),sizes,span,key,incoming,scope,fits),
    (tree,{==}))

def Laws.codec_roof_insert_adds_mass(each,mass,base,sum,wanted,key,holes,odd,depth,incoming,left,at,allowance,before,sizes,span,fits,scope):
  insert_view(~each,~mass,~base,~sum,wanted,key,holes,odd,depth,incoming,left,at,allowance,before,sizes,span,
    fits,scope,U.snapshot(Merge.Slot,before))
