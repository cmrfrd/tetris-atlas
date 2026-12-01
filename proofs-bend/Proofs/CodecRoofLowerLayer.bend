import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as View
import ./CodecArrayUpdateLaws.bend as ArrayModel
import ./CodecConvolution.bend as Conv
import ./CodecHistogramMaskedLaws.bend as Mask
import ./CodecRoofLowerScatter.bend as ScatterProof
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofLowerLayerLaws.bend as Laws

def empty_bin(+depth: Nat,+at: U32,+index: Nat,terms: +List<Count.Term>) ->
  {Scatter.count(depth,at,index,0n,terms) == 0n : Nat}:
  match terms:
    case Nil{}: {==}
    case Con{Count.Term{+cells,+weight},+rest}:
      +hit = Mask.same_address(depth,U32.from_nat(Nat.add(index,cells)),at)
      +tail = Scatter.count(depth,at,index,0n,rest)
      +head = Scatter.contribution(depth,at,index,cells,weight,0n)
      +skipped = Equal.trans(Nat,head,Bool.pick(Nat,hit,0n,0n),0n,
        Equal.cong(Nat,Nat,n => Bool.pick(Nat,hit,n,0n),Nat.mul(weight,0n),0n,Conv.mul_zero(weight)),ScatterProof.zero_choice(hit))
      Equal.trans(Nat,Nat.add(head,tail),tail,0n,
        Equal.cong(Nat,Nat,n => Nat.add(n,tail),head,0n,skipped),empty_bin(depth,at,index,rest))

def scatter_live(~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  +terms: +List<Count.Term>,+index: Nat,amount: Digits.Number,target: Array<Digits.Number>,
  +depth: Nat,+at: U32,+initial: Nat,+scope: {Nat.is_le(depth,31n) == True{} : Bool},+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  known: Scatter.Ready(~mass,depth,at,initial,target)) ->
  Scatter.Ready(~mass,depth,at,Nat.add(initial,Scatter.count(depth,at,index,mass(amount),terms)),
    Count.scatter_live(Digits.is_zero(amount),terms,index,amount,target)):
  match amount:
    case Digits.NumberZero{}:
      +delta = Scatter.count(depth,at,index,mass(Digits.NumberZero{}),terms)
      +empty = Scatter.count(depth,at,index,0n,terms)
      +right = Nat.add(initial,delta)
      +zero_delta = Equal.trans(Nat,delta,empty,0n,
        Equal.cong(Nat,Nat,n => Scatter.count(depth,at,index,n,terms),mass(Digits.NumberZero{}),0n,zero),
        empty_bin(depth,at,index,terms))
      ScatterProof.change_count(~mass,depth,at,initial,right,target,
        Equal.trans(Nat,initial,Nat.add(initial,0n),right,
          Equal.sym(Nat,Nat.add(initial,0n),initial,A.add_zero(initial)),
          Equal.cong(Nat,Nat,n => Nat.add(initial,n),0n,delta,Equal.sym(Nat,delta,0n,zero_delta))),known)
    case Digits.NumberDigit{low,high}:
      Scatter.codec_roof_lower_scatter_exact(~mass,~sum,~scale,terms,index,Digits.NumberDigit{low,high},target,depth,at,initial,scope,known)

def source_read(+tree: View.Tree<Digits.Number>,+index: Nat,
  receipt: View.ReadAt(Digits.Number,View.build(Digits.Number,tree),ArrayModel.extent(Digits.Number,View.build(Digits.Number,tree)),U32.from_nat(index))) ->
  {Array.get(Digits.Number,View.build(Digits.Number,tree),U32.from_nat(index)) ==
    (View.build(Digits.Number,tree),Laws.coefficient(tree,index)) : Array<Digits.Number> & Digits.Number}:
  (+actual,(read,model)) = receipt
  -table = View.build(Digits.Number,tree)
  +at = U32.from_nat(index)
  +expected = Laws.coefficient(tree,index)
  Equal.trans(Array<Digits.Number> & Digits.Number,Array.get(Digits.Number,table,at),(table,actual),(table,expected),read,
    Equal.cong(Digits.Number,Array<Digits.Number> & Digits.Number,n => (table,n),actual,expected,Equal.sym(Digits.Number,expected,actual,model)))

def advance(~mass: Digits.Number -> Nat,+terms: +List<Count.Term>,+left: Nat,+index: Nat,+tree: View.Tree<Digits.Number>,+depth: Nat,+at: U32,
  +initial: Nat,-target: Array<Digits.Number>,
  read: {Array.get(Digits.Number,View.build(Digits.Number,tree),U32.from_nat(index)) ==
    (View.build(Digits.Number,tree),Laws.coefficient(tree,index)) : Array<Digits.Number> & Digits.Number},
  proof: Scatter.Ready(~mass,depth,at,Nat.add(Nat.add(initial,Scatter.count(depth,at,index,mass(Laws.coefficient(tree,index)),terms)),
    Laws.count(~mass,depth,at,left,1n+index,tree,terms)),
    Count.layer(left,1n+index,terms,(View.build(Digits.Number,tree),
      Count.scatter_live(Digits.is_zero(Laws.coefficient(tree,index)),terms,index,Laws.coefficient(tree,index),target))))) ->
  Scatter.Ready(~mass,depth,at,Nat.add(initial,Laws.count(~mass,depth,at,1n+left,index,tree,terms)),
    Count.layer(1n+left,index,terms,(View.build(Digits.Number,tree),target))):
  +head = Scatter.count(depth,at,index,mass(Laws.coefficient(tree,index)),terms)
  +tail = Laws.count(~mass,depth,at,left,1n+index,tree,terms)
  -source = View.build(Digits.Number,tree)
  -after = Count.scatter_live(Digits.is_zero(Laws.coefficient(tree,index)),terms,index,Laws.coefficient(tree,index),target)
  %Equal.sym(Array<Digits.Number> & Digits.Number,Array.get(Digits.Number,source,U32.from_nat(index)),
    (source,Laws.coefficient(tree,index)),read) : Scatter.Ready(~mass,depth,at,Nat.add(initial,Nat.add(head,tail)),
    Count.layer(left,1n+index,terms,Count.transfer(terms,index,_,target)))
  ScatterProof.change_count(~mass,depth,at,Nat.add(Nat.add(initial,head),tail),Nat.add(initial,Nat.add(head,tail)),
    Count.layer(left,1n+index,terms,(source,after)),A.add_assoc(initial,head,tail),proof)

def layer_step(~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  +terms: +List<Count.Term>,+left: Nat,+index: Nat,+source: View.Tree<Digits.Number>,-target: Array<Digits.Number>,
  +depth: Nat,+at: U32,+initial: Nat,+scope: {Nat.is_le(depth,31n) == True{} : Bool},+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  known: Scatter.Ready(~mass,depth,at,initial,target),view: View.Snapshot(Digits.Number,target),
  resume: @table: Array<Digits.Number> -> @+prior: Nat -> Scatter.Ready(~mass,depth,at,prior,table) ->
    Scatter.Ready(~mass,depth,at,Nat.add(prior,Laws.count(~mass,depth,at,left,1n+index,source,terms)),
      Count.layer(left,1n+index,terms,(View.build(Digits.Number,source),table)))) ->
  Scatter.Ready(~mass,depth,at,Nat.add(initial,Laws.count(~mass,depth,at,1n+left,index,source,terms)),
    Count.layer(1n+left,index,terms,(View.build(Digits.Number,source),target))):
  (+tree,+same) = view
  +amount = Laws.coefficient(source,index)
  +next = Nat.add(initial,Scatter.count(depth,at,index,mass(amount),terms))
  +width = ArrayModel.extent(Digits.Number,View.build(Digits.Number,source))
  +read = source_read(source,index,View.native_read_at_known_size(Digits.Number,View.build(Digits.Number,source),width,
    U32.from_nat(index),View.size_matches(Digits.Number,View.build(Digits.Number,source))))
  %same : Scatter.Ready(~mass,depth,at,Nat.add(initial,Laws.count(~mass,depth,at,1n+left,index,source,terms)),
    Count.layer(1n+left,index,terms,(View.build(Digits.Number,source),_)))
  -copy = View.build(Digits.Number,tree)
  advance(~mass,terms,left,index,source,depth,at,initial,copy,read,
    resume(Count.scatter_live(Digits.is_zero(amount),terms,index,amount,View.build(Digits.Number,tree)),next,
      scatter_live(~mass,~sum,~scale,terms,index,amount,View.build(Digits.Number,tree),depth,at,initial,scope,zero,
        ScatterProof.transport(~mass,depth,at,initial,copy,target,same,known))))

def layered(~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  +terms: +List<Count.Term>,left: Nat,+index: Nat,+source: View.Tree<Digits.Number>,target: Array<Digits.Number>,
  +depth: Nat,+at: U32,+initial: Nat,+scope: {Nat.is_le(depth,31n) == True{} : Bool},+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  known: Scatter.Ready(~mass,depth,at,initial,target)) ->
  Scatter.Ready(~mass,depth,at,Nat.add(initial,Laws.count(~mass,depth,at,left,index,source,terms)),
    Count.layer(left,index,terms,(View.build(Digits.Number,source),target))):
  match left:
    case 0n: ScatterProof.unchanged(~mass,depth,at,initial,target,known)
    case 1n++k:
      layer_step(~mass,~sum,~scale,terms,k,index,source,target,depth,at,initial,scope,zero,known,View.snapshot(Digits.Number,target),
        table => prior => ready => layered(~mass,~sum,~scale,terms,k,1n+index,source,table,depth,at,prior,scope,zero,ready))

def through_match(~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  +terms: +List<Count.Term>,+left: Nat,+index: Nat,-source: Array<Digits.Number>,target: Array<Digits.Number>,
  +depth: Nat,+at: U32,+initial: Nat,+scope: {Nat.is_le(depth,31n) == True{} : Bool},+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  known: Scatter.Ready(~mass,depth,at,initial,target),+tree: View.Tree<Digits.Number>,same: {View.build(Digits.Number,tree) == source : Array<Digits.Number>}) ->
  Scatter.Ready(~mass,depth,at,Nat.add(initial,Laws.count(~mass,depth,at,left,index,tree,terms)),Count.layer(left,index,terms,(source,target))):
  %same : Scatter.Ready(~mass,depth,at,Nat.add(initial,Laws.count(~mass,depth,at,left,index,tree,terms)),Count.layer(left,index,terms,(_,target)))
  layered(~mass,~sum,~scale,terms,left,index,tree,target,depth,at,initial,scope,zero,known)

def represented(~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  +terms: +List<Count.Term>,+left: Nat,+index: Nat,-source: Array<Digits.Number>,target: Array<Digits.Number>,
  +depth: Nat,+at: U32,+initial: Nat,+scope: {Nat.is_le(depth,31n) == True{} : Bool},+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  known: Scatter.Ready(~mass,depth,at,initial,target),view: View.Snapshot(Digits.Number,source)) ->
  Laws.LayerView(~mass,terms,left,index,depth,at,initial,source,target):
  (+tree,+same) = view
  (tree,(same,through_match(~mass,~sum,~scale,terms,left,index,source,target,depth,at,initial,scope,zero,known,tree,same)))

def Laws.codec_roof_lower_layer_exact(mass,sum,scale,terms,left,index,source,target,depth,at,initial,scope,zero,known):
  represented(~mass,~sum,~scale,terms,left,index,source,target,depth,at,initial,scope,zero,known,View.snapshot(Digits.Number,source))
