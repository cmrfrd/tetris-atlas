import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecArrayAll.bend as ArrayProof
import ./CodecArrayAllLaws.bend as All
import ./CodecArrayUpdate.bend as View
import ./CodecArrayUpdateLaws.bend as ArrayModel
import ./CodecRoofBandDigitsLaws.bend as Normal
import ./CodecRoofFactorBounds.bend as FactorProof
import ./CodecRoofFactorBoundsLaws.bend as Factors
import ./CodecRoofLowerDigitsLaws.bend as Laws
import ./CodecRoofPrefixConsistency.bend as PrefixProof
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix
import ./CodecRoofStageBudget.bend as Width
import ./CodecRoofWeightedPolynomialLaws.bend as Prepared

def read(+tree: View.Tree<Digits.Number>,+at: U32) ->
  View.ReadAt(Digits.Number,View.build(Digits.Number,tree),ArrayModel.extent(Digits.Number,View.build(Digits.Number,tree)),at):
  View.native_read_at_known_size(Digits.Number,View.build(Digits.Number,tree),ArrayModel.extent(Digits.Number,View.build(Digits.Number,tree)),at,
    View.size_matches(Digits.Number,View.build(Digits.Number,tree)))

def write_read(~base: Nat,~plus: Digits.Number -> Digits.Number -> Digits.Number,~add: Laws.Added(~base,~plus),+at: U32,+amount: Digits.Number,+tree: View.Tree<Digits.Number>,
  found: View.ReadAt(Digits.Number,View.build(Digits.Number,tree),ArrayModel.extent(Digits.Number,View.build(Digits.Number,tree)),at),
  +prior: Laws.Table(~base,View.build(Digits.Number,tree)),valid: Normal.Normal(base,amount)) ->
  Laws.Table(~base,Sweep.add_mass(~Digits.Number,~plus,at,amount,View.build(Digits.Number,tree))):
  (+old,(+run,_)) = found
  -table = View.build(Digits.Number,tree)
  +value = plus(old,amount)
  fresh = add(old,amount,All.codec_array_all_read(~Digits.Number,~Laws.Digit(~base),View.build(Digits.Number,tree),0n,at,old,prior,run),valid)
  -updated = Array.set(Digits.Number,table,at,value)
  -actual = Sweep.add_mass(~Digits.Number,~plus,at,amount,table)
  same = Equal.cong(Array<Digits.Number> & Digits.Number,Array<Digits.Number>,Sweep.sum_at(~Digits.Number,~plus,at,amount),
    Array.get(Digits.Number,table,at),(table,old),run)
  ArrayProof.rewrite_table(~Digits.Number,~Laws.Digit(~base),0n,updated,actual,Equal.sym(Array<Digits.Number>,actual,updated,same),
    All.codec_array_all_set(~Digits.Number,~Laws.Digit(~base),View.build(Digits.Number,tree),0n,at,value,prior,fresh))

def scatter_step(~base: Nat,~plus: Digits.Number -> Digits.Number -> Digits.Number,~times: Nat -> Digits.Number -> Digits.Number,
  ~add: Laws.Added(~base,~plus),+index: Nat,+amount: Digits.Number,+value: Digits.Number,+at: U32,+rest: +List<Count.Term>,
  -table: Array<Digits.Number>,prior: Laws.Table(~base,table),valid: Normal.Normal(base,value),view: View.Snapshot(Digits.Number,table),
  resume: @target: Array<Digits.Number> -> Laws.Table(~base,target) ->
    Laws.Table(~base,Count.scatter_with(~plus,~times,rest,index,amount,target))) ->
  Laws.Table(~base,Count.scatter_with(~plus,~times,rest,index,amount,Sweep.add_mass(~Digits.Number,~plus,at,value,table))):
  (+tree,+same) = view
  %same : Laws.Table(~base,Count.scatter_with(~plus,~times,rest,index,amount,Sweep.add_mass(~Digits.Number,~plus,at,value,_)))
  resume(Sweep.add_mass(~Digits.Number,~plus,at,value,View.build(Digits.Number,tree)),
    write_read(~base,~plus,~add,at,value,tree,read(tree,at),
      ArrayProof.rewrite_table(~Digits.Number,~Laws.Digit(~base),0n,table,View.build(Digits.Number,tree),
        Equal.sym(Array<Digits.Number>,View.build(Digits.Number,tree),table,same),prior),valid))

def Laws.codec_roof_lower_scatter_with_normal(base,plus,times,add,scale,terms,index,amount,table,amount_ok,factors,ready):
  match terms:
    case Nil{}: ready
    case Con{Count.Term{_,0n},rest}:
      (_,tail) = factors
      Laws.codec_roof_lower_scatter_with_normal(~base,~plus,~times,~add,~scale,rest,index,amount,table,amount_ok,tail,ready)
    case Con{Count.Term{cells,1n++weight},rest}:
      (small,tail) = factors
      +at = U32.from_nat(Nat.add(index,cells))
      +value = times(1n+weight,amount)
      scatter_step(~base,~plus,~times,~add,index,amount,value,at,rest,table,ready,scale(1n+weight,amount,small,amount_ok),View.snapshot(Digits.Number,table),
        next => known => Laws.codec_roof_lower_scatter_with_normal(~base,~plus,~times,~add,~scale,rest,index,amount,next,amount_ok,tail,known))

def scatter_call(+terms: +List<Count.Term>,+index: Nat,+amount: Digits.Number,-table: Array<Digits.Number>) ->
  {Count.scatter(terms,index,amount,table) ==
    Count.scatter_with(~Digits.add,~Digits.scale_weight,terms,index,amount,table) : Array<Digits.Number>}:
  {==}

def Laws.codec_roof_lower_scatter_normal(base,add,scale,terms,index,amount,table,amount_ok,factors,ready):
  -actual = Count.scatter(terms,index,amount,table)
  -opened = Count.scatter_with(~Digits.add,~Digits.scale_weight,terms,index,amount,table)
  ArrayProof.rewrite_table(~Digits.Number,~Laws.Digit(~base),0n,opened,actual,
    Equal.sym(Array<Digits.Number>,actual,opened,scatter_call(terms,index,amount,table)),
    Laws.codec_roof_lower_scatter_with_normal(~base,~Digits.add,~Digits.scale_weight,~add,~scale,terms,index,amount,table,amount_ok,factors,ready))

def live(~base: Nat,~add: Laws.Added(~base,~Digits.add),~scale: Laws.Scaled(~base,~Digits.scale_weight),skip: Bool,
  +terms: +List<Count.Term>,+index: Nat,+amount: Digits.Number,table: Array<Digits.Number>,
  valid: Normal.Normal(base,amount),factors: Factors.Weights(1716n,terms),prior: Laws.Table(~base,table)) ->
  Laws.Table(~base,Count.scatter_live(skip,terms,index,amount,table)):
  match skip:
    case True{}: prior
    case False{}: Laws.codec_roof_lower_scatter_normal(~base,~add,~scale,terms,index,amount,table,valid,factors,prior)

def advance(~base: Nat,~add: Laws.Added(~base,~Digits.add),~scale: Laws.Scaled(~base,~Digits.scale_weight),
  +left: Nat,+index: Nat,+terms: +List<Count.Term>,+tree: View.Tree<Digits.Number>,-target: Array<Digits.Number>,
  read_ok: View.ReadAt(Digits.Number,View.build(Digits.Number,tree),ArrayModel.extent(Digits.Number,View.build(Digits.Number,tree)),U32.from_nat(index)),
  source_ok: Laws.Table(~base,View.build(Digits.Number,tree)),target_ok: Laws.Table(~base,target),factors: Factors.Weights(1716n,terms),
  view: View.Snapshot(Digits.Number,target),
  resume: @after: Array<Digits.Number> -> Laws.Table(~base,after) ->
    Laws.Table(~base,Count.layer(left,1n+index,terms,(View.build(Digits.Number,tree),after)))) ->
  Laws.Table(~base,Count.layer(1n+left,index,terms,(View.build(Digits.Number,tree),target))):
  (+amount,(+seen,_)) = read_ok
  (+target_tree,+same) = view
  -source = View.build(Digits.Number,tree)
  -copy = View.build(Digits.Number,target_tree)
  +at = U32.from_nat(index)
  +skip = Digits.is_zero(amount)
  %same : Laws.Table(~base,Count.layer(1n+left,index,terms,(source,_)))
  %Equal.sym(Array<Digits.Number> & Digits.Number,Array.get(Digits.Number,source,at),(source,amount),seen) :
    Laws.Table(~base,Count.layer(left,1n+index,terms,Count.transfer(terms,index,_,copy)))
  resume(Count.scatter_live(skip,terms,index,amount,View.build(Digits.Number,target_tree)),
    live(~base,~add,~scale,skip,terms,index,amount,View.build(Digits.Number,target_tree),
      All.codec_array_all_read(~Digits.Number,~Laws.Digit(~base),View.build(Digits.Number,tree),0n,at,amount,source_ok,seen),factors,
      ArrayProof.rewrite_table(~Digits.Number,~Laws.Digit(~base),0n,target,copy,Equal.sym(Array<Digits.Number>,copy,target,same),target_ok)))

def layer(~base: Nat,~add: Laws.Added(~base,~Digits.add),~scale: Laws.Scaled(~base,~Digits.scale_weight),
  left: Nat,+index: Nat,+terms: +List<Count.Term>,+tree: View.Tree<Digits.Number>,target: Array<Digits.Number>,
  +source_ok: Laws.Table(~base,View.build(Digits.Number,tree)),target_ok: Laws.Table(~base,target),+factors: Factors.Weights(1716n,terms)) ->
  Laws.Table(~base,Count.layer(left,index,terms,(View.build(Digits.Number,tree),target))):
  match left:
    case 0n: target_ok
    case 1n++k:
      advance(~base,~add,~scale,k,index,terms,tree,target,read(tree,U32.from_nat(index)),source_ok,target_ok,factors,View.snapshot(Digits.Number,target),
        after => ready => layer(~base,~add,~scale,k,1n+index,terms,tree,after,source_ok,ready,factors))

def zeroes(~base: Nat,+depth: Nat) ->
  Laws.Table(~base,Array.new(Digits.Number,depth,Digits.NumberZero{})):
  All.codec_array_all_uniform(~Digits.Number,~Laws.Digit(~base),depth,0n,Digits.NumberZero{},(0n,{==}))

def sweep_advance(~base: Nat,~add: Laws.Added(~base,~Digits.add),~scale: Laws.Scaled(~base,~Digits.scale_weight),
  +rows: Nat,+width: Nat,+slots: Nat,+columns: +List<Count.Fixed>,-source: Array<Digits.Number>,+terms: +List<Count.Term>,
  before: Laws.Table(~base,source),factors: Factors.Weights(1716n,terms),copied: View.Snapshot(Digits.Number,source),
  resume: @next: Array<Digits.Number> -> Laws.Table(~base,next) -> Laws.Table(~base,Count.sweep(rows,width,slots,columns,next))) ->
  Laws.Table(~base,Count.sweep(rows,width,slots,columns,Count.layer(slots,0n,terms,(source,Array.new(Digits.Number,Packed.slot_depth(slots),Digits.NumberZero{}))))):
  (+tree,+same) = copied
  +depth = Packed.slot_depth(slots)
  -copy = View.build(Digits.Number,tree)
  %same : Laws.Table(~base,Count.sweep(rows,width,slots,columns,Count.layer(slots,0n,terms,(_,Array.new(Digits.Number,depth,Digits.NumberZero{})))))
  resume(Count.layer(slots,0n,terms,(View.build(Digits.Number,tree),Array.new(Digits.Number,depth,Digits.NumberZero{}))),
    layer(~base,~add,~scale,slots,0n,terms,tree,Array.new(Digits.Number,depth,Digits.NumberZero{}),
      ArrayProof.rewrite_table(~Digits.Number,~Laws.Digit(~base),0n,source,copy,Equal.sym(Array<Digits.Number>,copy,source,same),before),
      zeroes(~base,depth),factors))

def sweep(~base: Nat,~add: Laws.Added(~base,~Digits.add),~scale: Laws.Scaled(~base,~Digits.scale_weight),
  rows: Nat,+width: Nat,+slots: Nat,+columns: +List<Count.Fixed>,source: Array<Digits.Number>,
  +fits: {Nat.is_le(List.length(&2,Count.Fixed,columns),13n) == True{} : Bool},before: Laws.Table(~base,source)) ->
  Laws.Table(~base,Count.sweep(rows,width,slots,columns,source)):
  match rows:
    case 0n: before
    case 1n++k:
      +terms = Count.factor(width,Count.row_at(columns,k))
      sweep_advance(~base,~add,~scale,k,width,slots,columns,source,terms,before,
        Factors.codec_roof_row_factor_weight_bounded(columns,k,width,fits),View.snapshot(Digits.Number,source),
        next => ready => sweep(~base,~add,~scale,k,width,slots,columns,next,fits,ready))

def Laws.codec_roof_lower_coefficients_normal(base,add,scale,rows,width,area,columns,fits,one):
  +slots : Nat = 1n+area
  +depth = Packed.slot_depth(slots)
  initial = Array.set(Digits.Number,Array.new(Digits.Number,depth,Digits.NumberZero{}),0,Digits.single(1n))
  sweep(~base,~add,~scale,rows,width,slots,columns,initial,fits,
    All.codec_array_all_set(~Digits.Number,~Laws.Digit(~base),Array.new(Digits.Number,depth,Digits.NumberZero{}),0n,0,Digits.single(1n),zeroes(~base,depth),one))

def mask_width(+prefix: +List<Bool>) -> {Nat.is_le(List.length(&2,Count.Fixed,Upper.masks(10n,prefix)),13n) == True{} : Bool}:
  +length = List.length(&2,Count.Fixed,Upper.masks(10n,prefix))
  A.le_left(10n,length,13n,Equal.sym(Nat,length,10n,Width.masks_length(10n,prefix)),{==})

def native_scale() -> Laws.Scaled(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~Digits.scale_weight):
  factor => value => small => ready => Factors.codec_roof_native_row_scale_normal(factor,value,small,ready)

def native_one() -> Normal.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.single(1n)):
  (1n,{==})

def Laws.codec_roof_native_lower_coefficients_normal(add,rows,area,prefix):
  Laws.codec_roof_lower_coefficients_normal(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~add,
    ~native_scale(),rows,10n,area,Upper.masks(10n,prefix),mask_width(prefix),native_one())

def carry_cache(~base: Nat,-observed: Maybe<&1,Band.Cache>,-prepared: Maybe<&1,Band.Cache>,
  same: {observed == prepared : Maybe<&1,Band.Cache>},valid: Laws.Cache(~base,prepared)) ->
  Laws.Cache(~base,observed):
  %Equal.sym(Maybe<&1,Band.Cache>,observed,prepared,same) : Laws.Cache(~base,_)
  valid

def prepared_digits(~base: Nat,+rows: Nat,+width: Nat,+cap: Nat,+fixed: +List<Count.Fixed>,
  normal: Laws.Table(~base,Count.coefficients(rows,width,Prepared.area(rows,width),fixed))) ->
  Laws.Cache(~base,Some{Prepared.prepared(rows,width,cap,fixed)}):
  normal

def Laws.codec_roof_prefix_lower_cache_normal(add,prefix,cap):
  +fixed = Upper.masks(10n,prefix)
  -actual = Band.build(Prefix.key(cap),12n,fixed)
  -ready : Maybe<&1,Band.Cache> = Some{Prepared.prepared(12n,10n,cap,fixed)}
  carry_cache(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),actual,ready,PrefixProof.prepared_cache(prefix,cap),
    prepared_digits(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),12n,10n,cap,fixed,
      Laws.codec_roof_native_lower_coefficients_normal(~add,12n,Prepared.area(12n,10n),prefix)))
