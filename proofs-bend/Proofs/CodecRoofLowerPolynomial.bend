import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as ArrayProof
import ./CodecArrayAddressLaws.bend as ArrayModel
import ./CodecArrayUpdate.bend as View
import ./CodecRoofLowerAddress.bend as AddressProof
import ./CodecRoofLowerAddressLaws.bend as Address
import ./CodecRoofLowerLayerLaws.bend as Layer
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofLowerSupportLaws.bend as Support
import ./CodecRoofLowerSweep.bend as NativeProof
import ./CodecRoofLowerSweepLaws.bend as Native
import ./CodecRoofRowFactor.bend as RowFactor
import ./CodecRoofPopulation.bend as PopulationProof
import ./CodecRoofPopulationLaws.bend as Population
import ./CodecRoofLowerPolynomialLaws.bend as Laws

def convolve_exact(~mass: Digits.Number -> Nat,+wanted: Nat,left: Nat,+index: Nat,
  +source: View.Tree<Digits.Number>,+before: Laws.Polynomial,+terms: +List<Count.Term>,
  agreement: Laws.Agrees(~mass,left,index,source,before)) ->
  {Address.layer_count(~mass,wanted,left,index,source,terms) == Laws.convolve(wanted,left,index,before,terms) : Nat}:
  match left:
    case 0n: {==}
    case 1n++k:
      (here,rest) = agreement
      +native = mass(Layer.coefficient(source,index))
      +model = Laws.coefficient(before,index)
      AddressProof.replace_pair(Address.count(wanted,index,native,terms),Address.layer_count(~mass,wanted,k,1n+index,source,terms),
        Address.count(wanted,index,model,terms),Laws.convolve(wanted,k,1n+index,before,terms),
        Equal.cong(Nat,Nat,n => Address.count(wanted,index,n,terms),native,model,here),
        convolve_exact(~mass,wanted,k,1n+index,source,before,terms,rest))

def measured(~mass: Digits.Number -> Nat,+depth: Nat,+wanted: Nat,-table: Array<Digits.Number>,+expected: Nat,
  proof: Scatter.Ready(~mass,depth,U32.from_nat(wanted),expected,table)) ->
  {Scatter.read(~mass,U32.from_nat(wanted),table) == expected : Nat}:
  (_,exact) = proof
  exact

def agree_seed(~mass: Digits.Number -> Nat,+depth: Nat,left: Nat,+index: Nat,+tree: View.Tree<Digits.Number>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+fits: {Nat.is_le(Nat.add(left,index),Bits.word_range(depth)) == True{} : Bool},
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},+one: {mass(Digits.single(1n)) == 1n : Nat},
  +same: {View.build(Digits.Number,tree) == Support.seed(depth) : Array<Digits.Number>}) ->
  Laws.Agrees(~mass,left,index,tree,Laws.EmptyBand{}):
  match left:
    case 0n: Unit{}
    case 1n++k:
      +range = Bits.word_range(depth)
      +amount = Support.empty_coefficient(index)
      (NativeProof.coefficient_read(~mass,tree,index,Support.seed(depth),amount,same,
        measured(~mass,depth,index,Support.seed(depth),amount,
          Support.codec_roof_lower_seed_exact(~mass,depth,index,scope,NativeProof.index_fits(index,k,range,fits),zero,one))),
        agree_seed(~mass,depth,k,1n+index,tree,scope,NativeProof.remaining_fits(index,k,range,fits),zero,one,same))

def tabulated(+slots: Nat,left: Nat,offset: Nat,+start: Nat,+before: Laws.Polynomial,+terms: +List<Count.Term>,
  fit: {Nat.is_le(1n+offset,left) == True{} : Bool}) ->
  {Laws.at(offset,Laws.row_coefficients(slots,left,start,before,terms)) ==
    Laws.convolve(Nat.add(start,offset),slots,0n,before,terms) : Nat}:
  match left offset:
    case 0n k: Empty.absurd({Laws.at(k,[]) == Laws.convolve(Nat.add(start,k),slots,0n,before,terms) : Nat},A.false_true(fit))
    case 1n+k 0n:
      Equal.cong(Nat,Nat,n => Laws.convolve(n,slots,0n,before,terms),start,Nat.add(start,0n),
        Equal.sym(Nat,Nat.add(start,0n),start,A.add_zero(start)))
    case 1n++k 1n++j:
      Equal.trans(Nat,Laws.at(j,Laws.row_coefficients(slots,k,1n+start,before,terms)),
        Laws.convolve(Nat.add(1n+start,j),slots,0n,before,terms),Laws.convolve(Nat.add(start,1n+j),slots,0n,before,terms),
        tabulated(slots,k,j,1n+start,before,terms,fit),
        Equal.cong(Nat,Nat,n => Laws.convolve(n,slots,0n,before,terms),Nat.add(1n+start,j),Nat.add(start,1n+j),
          Equal.sym(Nat,Nat.add(start,1n+j),1n+Nat.add(start,j),A.add_succ(start,j))))

def agree_row(~factor: Nat -> Count.Row -> +List<Count.Term>,~factor_exact: RowFactor.Exact(~factor),
  ~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  +depth: Nat,+slots: Nat,+limit: Nat,+width: Nat,+row: Count.Row,+source: View.Tree<Digits.Number>,+before: Laws.Polynomial,
  left: Nat,+index: Nat,+target: View.Tree<Digits.Number>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+fits: {Nat.is_le(Nat.add(left,index),slots) == True{} : Bool},
  +slots_fit: {Nat.is_le(slots,Bits.word_range(depth)) == True{} : Bool},
  +room: {Nat.is_le(Nat.add(limit,width),Bits.word_range(depth)) == True{} : Bool},+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  +supported: Address.SourceSupport(~mass,limit,slots,0n,source),+agrees: Laws.Agrees(~mass,slots,0n,source,before),
  +same: {View.build(Digits.Number,target) == Support.row_table(depth,slots,width,row,View.build(Digits.Number,source)) : Array<Digits.Number>}) ->
  Laws.Agrees(~mass,left,index,target,Laws.append_row(slots,before,factor(width,row))):
  match left:
    case 0n: Unit{}
    case 1n++k:
      +range = Bits.word_range(depth)
      +native_terms = Count.factor(width,row)
      +model_terms = factor(width,row)
      +old = Address.layer_count(~mass,index,slots,0n,source,native_terms)
      +part = Laws.convolve(index,slots,0n,before,native_terms)
      +expected = Laws.convolve(index,slots,0n,before,model_terms)
      +slot_fit = NativeProof.index_fits(index,k,slots,fits)
      +inside = A.le_trans(1n+index,slots,range,slot_fit,slots_fit)
      +final = Laws.coefficient(Laws.append_row(slots,before,model_terms),index)
      -table = Support.row_table(depth,slots,width,row,View.build(Digits.Number,source))
      +observation = NativeProof.coefficient_read(~mass,target,index,table,old,same,
        measured(~mass,depth,index,table,old,Support.codec_roof_lower_fresh_row_exact(~mass,~sum,~scale,
          depth,limit,slots,source,width,row,index,scope,inside,room,zero,supported)))
      (Equal.trans(Nat,mass(Layer.coefficient(target,index)),old,final,observation,
        Equal.trans(Nat,old,part,final,convolve_exact(~mass,index,slots,0n,source,before,native_terms,agrees),
          Equal.trans(Nat,part,expected,final,
            Equal.cong(+List<Count.Term>,Nat,terms => Laws.convolve(index,slots,0n,before,terms),
              native_terms,model_terms,factor_exact(width,row)),
            Equal.sym(Nat,final,expected,tabulated(slots,slots,index,0n,before,model_terms,slot_fit))))),
        agree_row(~factor,~factor_exact,~mass,~sum,~scale,depth,slots,limit,width,row,source,before,k,1n+index,target,scope,
          NativeProof.remaining_fits(index,k,slots,fits),slots_fit,room,zero,supported,agrees,same))

def apply_supported(~factor: Nat -> Count.Row -> +List<Count.Term>,~factor_exact: RowFactor.Exact(~factor),
  ~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  +rows: Nat,+width: Nat,+slots: Nat,+limit: Nat,+columns: +List<Count.Fixed>,+source: View.Tree<Digits.Number>,+before: Laws.Polynomial,
  +scope: {Nat.is_le(Packed.slot_depth(slots),31n) == True{} : Bool},
  +slots_fit: {Nat.is_le(slots,Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool},+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  +supported: Address.SourceSupport(~mass,limit,slots,0n,source),+agrees: Laws.Agrees(~mass,slots,0n,source,before),
  +room: {Nat.is_le(Nat.add(limit,width),Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool},
  remaining: {Nat.is_le(Nat.add(Nat.add(limit,width),Nat.mul(rows,width)),Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool},
  resume: @+tree: View.Tree<Digits.Number> -> ArrayModel.AtDepth(Digits.Number,Packed.slot_depth(slots),View.build(Digits.Number,tree)) ->
    Address.SourceSupport(~mass,Nat.add(limit,width),slots,0n,tree) ->
    Laws.Agrees(~mass,slots,0n,tree,Laws.append_row(slots,before,factor(width,Count.row_at(columns,rows)))) ->
    {Nat.is_le(Nat.add(Nat.add(limit,width),Nat.mul(rows,width)),Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool} ->
    Laws.Checked(~mass,slots,Nat.add(Nat.add(limit,width),Nat.mul(rows,width)),
      Laws.product(~factor,rows,width,slots,columns,Laws.append_row(slots,before,factor(width,Count.row_at(columns,rows)))),
      Count.sweep(rows,width,slots,columns,View.build(Digits.Number,tree))),
  ready: Native.Supported(~mass,slots,Nat.add(limit,width),
    Support.row_table(Packed.slot_depth(slots),slots,width,Count.row_at(columns,rows),View.build(Digits.Number,source)))) ->
  Laws.Checked(~mass,slots,Nat.add(Nat.add(limit,width),Nat.mul(rows,width)),
    Laws.product(~factor,1n+rows,width,slots,columns,before),Count.sweep(1n+rows,width,slots,columns,View.build(Digits.Number,source))):
  (+tree,(+same,(shape,support))) = ready
  +depth = Packed.slot_depth(slots)
  +row = Count.row_at(columns,rows)
  +limit_after = Nat.add(Nat.add(limit,width),Nat.mul(rows,width))
  +model = Laws.product(~factor,rows,width,slots,columns,Laws.append_row(slots,before,factor(width,row)))
  +interval = A.le_left(slots,Nat.add(slots,0n),slots,Equal.sym(Nat,Nat.add(slots,0n),slots,A.add_zero(slots)),A.le_refl(slots))
  -table = Support.row_table(depth,slots,width,row,View.build(Digits.Number,source))
  %same : Laws.Checked(~mass,slots,limit_after,model,Count.sweep(rows,width,slots,columns,_))
  resume(tree,ArrayProof.transport_depth(Digits.Number,depth,View.build(Digits.Number,tree),table,same,shape),support,
    agree_row(~factor,~factor_exact,~mass,~sum,~scale,depth,slots,limit,width,row,source,before,slots,0n,tree,scope,
      interval,slots_fit,room,zero,supported,agrees,same),remaining)

def continue_row(~factor: Nat -> Count.Row -> +List<Count.Term>,~factor_exact: RowFactor.Exact(~factor),
  ~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  +rows: Nat,+width: Nat,+slots: Nat,+limit: Nat,+columns: +List<Count.Fixed>,+source: View.Tree<Digits.Number>,+before: Laws.Polynomial,
  +scope: {Nat.is_le(Packed.slot_depth(slots),31n) == True{} : Bool},
  +slots_fit: {Nat.is_le(slots,Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool},+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  +supported: Address.SourceSupport(~mass,limit,slots,0n,source),+agrees: Laws.Agrees(~mass,slots,0n,source,before),
  budget: {Nat.is_le(Nat.add(limit,width),Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool} &
    {Nat.is_le(Nat.add(Nat.add(limit,width),Nat.mul(rows,width)),Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool},
  resume: @+tree: View.Tree<Digits.Number> -> ArrayModel.AtDepth(Digits.Number,Packed.slot_depth(slots),View.build(Digits.Number,tree)) ->
    Address.SourceSupport(~mass,Nat.add(limit,width),slots,0n,tree) ->
    Laws.Agrees(~mass,slots,0n,tree,Laws.append_row(slots,before,factor(width,Count.row_at(columns,rows)))) ->
    {Nat.is_le(Nat.add(Nat.add(limit,width),Nat.mul(rows,width)),Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool} ->
    Laws.Checked(~mass,slots,Nat.add(Nat.add(limit,width),Nat.mul(rows,width)),
      Laws.product(~factor,rows,width,slots,columns,Laws.append_row(slots,before,factor(width,Count.row_at(columns,rows)))),
      Count.sweep(rows,width,slots,columns,View.build(Digits.Number,tree)))) ->
  Laws.Checked(~mass,slots,Nat.add(Nat.add(limit,width),Nat.mul(rows,width)),
    Laws.product(~factor,1n+rows,width,slots,columns,before),Count.sweep(1n+rows,width,slots,columns,View.build(Digits.Number,source))):
  (+room,remaining) = budget
  +depth = Packed.slot_depth(slots)
  +row = Count.row_at(columns,rows)
  table = Support.row_table(depth,slots,width,row,View.build(Digits.Number,source))
  apply_supported(~factor,~factor_exact,~mass,~sum,~scale,rows,width,slots,limit,columns,source,before,scope,slots_fit,zero,
    supported,agrees,room,remaining,resume,NativeProof.row_supported(~mass,~sum,~scale,width,slots,limit,row,source,scope,slots_fit,room,zero,
      supported,View.snapshot(Digits.Number,table)))

def sweep(~factor: Nat -> Count.Row -> +List<Count.Term>,~factor_exact: RowFactor.Exact(~factor),
  ~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  rows: Nat,+width: Nat,+slots: Nat,+limit: Nat,+columns: +List<Count.Fixed>,+source: View.Tree<Digits.Number>,+before: Laws.Polynomial,
  +scope: {Nat.is_le(Packed.slot_depth(slots),31n) == True{} : Bool},
  +slots_fit: {Nat.is_le(slots,Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool},
  +room: {Nat.is_le(Nat.add(limit,Nat.mul(rows,width)),Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool},
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  shape: ArrayModel.AtDepth(Digits.Number,Packed.slot_depth(slots),View.build(Digits.Number,source)),
  +supported: Address.SourceSupport(~mass,limit,slots,0n,source),+agrees: Laws.Agrees(~mass,slots,0n,source,before)) ->
  Laws.Checked(~mass,slots,Nat.add(limit,Nat.mul(rows,width)),Laws.product(~factor,rows,width,slots,columns,before),
    Count.sweep(rows,width,slots,columns,View.build(Digits.Number,source))):
  match rows:
    case 0n:
      %Equal.sym(Nat,Nat.add(limit,0n),limit,A.add_zero(limit)) : Laws.Checked(~mass,slots,_,before,View.build(Digits.Number,source))
      (source,({==},(shape,(supported,agrees))))
    case 1n++k:
      +depth = Packed.slot_depth(slots)
      +next = Nat.add(limit,width)
      +model = Laws.append_row(slots,before,factor(width,Count.row_at(columns,k)))
      %A.add_assoc(limit,width,Nat.mul(k,width)) :
        Laws.Checked(~mass,slots,_,Laws.product(~factor,1n+k,width,slots,columns,before),Count.sweep(1n+k,width,slots,columns,View.build(Digits.Number,source)))
      continue_row(~factor,~factor_exact,~mass,~sum,~scale,k,width,slots,limit,columns,source,before,scope,slots_fit,zero,supported,agrees,
        NativeProof.row_budgets(limit,width,k,Bits.word_range(depth),room),
        tree => shape_next => support_next => agree_next => remaining =>
          sweep(~factor,~factor_exact,~mass,~sum,~scale,k,width,slots,next,columns,tree,model,scope,slots_fit,remaining,zero,
            shape_next,support_next,agree_next))

def seeded(~factor: Nat -> Count.Row -> +List<Count.Term>,~factor_exact: RowFactor.Exact(~factor),
  ~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  +rows: Nat,+width: Nat,+area: Nat,+columns: +List<Count.Fixed>,
  +scope: {Nat.is_le(Packed.slot_depth(1n+area),31n) == True{} : Bool},
  +slots_fit: {Nat.is_le(1n+area,Bits.word_range(Packed.slot_depth(1n+area))) == True{} : Bool},
  +room: {Nat.is_le(Nat.mul(rows,width),Bits.word_range(Packed.slot_depth(1n+area))) == True{} : Bool},
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},+one: {mass(Digits.single(1n)) == 1n : Nat},
  saved: View.Snapshot(Digits.Number,Support.seed(Packed.slot_depth(1n+area)))) ->
  Laws.Checked(~mass,1n+area,Nat.mul(rows,width),Laws.product(~factor,rows,width,1n+area,columns,Laws.EmptyBand{}),
    Count.coefficients(rows,width,area,columns)):
  (+source,+same) = saved
  +slots : Nat = 1n+area
  +depth = Packed.slot_depth(slots)
  +fit = A.le_left(slots,Nat.add(slots,0n),Bits.word_range(depth),Equal.sym(Nat,Nat.add(slots,0n),slots,A.add_zero(slots)),slots_fit)
  %same : Laws.Checked(~mass,slots,Nat.mul(rows,width),Laws.product(~factor,rows,width,slots,columns,Laws.EmptyBand{}),Count.sweep(rows,width,slots,columns,_))
  sweep(~factor,~factor_exact,~mass,~sum,~scale,rows,width,slots,0n,columns,source,Laws.EmptyBand{},scope,slots_fit,room,zero,
    ArrayProof.transport_depth(Digits.Number,depth,View.build(Digits.Number,source),Support.seed(depth),same,
      ArrayModel.codec_array_set_preserves_depth(~Digits.Number,depth,Support.zeroes(depth),0,Digits.single(1n),
        ArrayModel.codec_array_allocate_depth(Digits.Number,depth,Digits.NumberZero{}))),
    NativeProof.seed_support(~mass,depth,slots,0n,source,scope,fit,zero,one,same),
    agree_seed(~mass,depth,slots,0n,source,scope,fit,zero,one,same))

def Laws.codec_roof_lower_coefficients_polynomial(factor,factor_exact,mass,sum,scale,rows,width,area,columns,scope,slots_fit,room,zero,one):
  seeded(~factor,~factor_exact,~mass,~sum,~scale,rows,width,area,columns,scope,slots_fit,room,zero,one,
    View.snapshot(Digits.Number,Support.seed(Packed.slot_depth(1n+area))))

def matches_at(~mass: Digits.Number -> Nat,left: Nat,offset: Nat,+start: Nat,+tree: View.Tree<Digits.Number>,+model: Laws.Polynomial,
  fit: {Nat.is_le(1n+offset,left) == True{} : Bool},proof: Laws.Agrees(~mass,left,start,tree,model)) ->
  {mass(Layer.coefficient(tree,Nat.add(start,offset))) == Laws.coefficient(model,Nat.add(start,offset)) : Nat}:
  match left offset:
    case 0n k: Empty.absurd({mass(Layer.coefficient(tree,Nat.add(start,k))) == Laws.coefficient(model,Nat.add(start,k)) : Nat},A.false_true(fit))
    case 1n+k 0n:
      (here,_) = proof
      %Equal.sym(Nat,Nat.add(start,0n),start,A.add_zero(start)) :
        {mass(Layer.coefficient(tree,_)) == Laws.coefficient(model,_) : Nat}
      here
    case 1n++k 1n++j:
      (_,rest) = proof
      %Equal.sym(Nat,Nat.add(start,1n+j),1n+Nat.add(start,j),A.add_succ(start,j)) :
        {mass(Layer.coefficient(tree,_)) == Laws.coefficient(model,_) : Nat}
      matches_at(~mass,k,j,1n+start,tree,model,fit,rest)

def inspect(~mass: Digits.Number -> Nat,+slots: Nat,+limit: Nat,+model: Laws.Polynomial,+wanted: Nat,
  -table: Array<Digits.Number>,inside: {Nat.is_le(1n+wanted,slots) == True{} : Bool},
  checked: Laws.Checked(~mass,slots,limit,model,table)) ->
  {Scatter.read(~mass,U32.from_nat(wanted),table) == Laws.coefficient(model,wanted) : Nat}:
  (+tree,(same,(_,(_,proof)))) = checked
  -read = Scatter.read(~mass,U32.from_nat(wanted),table)
  +count = mass(Layer.coefficient(tree,wanted))
  Equal.trans(Nat,read,count,Laws.coefficient(model,wanted),
    Equal.sym(Nat,count,read,NativeProof.coefficient_read(~mass,tree,wanted,table,read,same,{==})),
    matches_at(~mass,slots,wanted,0n,tree,model,inside,proof))

def Laws.codec_roof_lower_coefficient_polynomial_at(factor,factor_exact,mass,sum,scale,rows,width,area,columns,wanted,scope,slots_fit,room,inside,zero,one):
  inspect(~mass,1n+area,Nat.mul(rows,width),Laws.product(~factor,rows,width,1n+area,columns,Laws.EmptyBand{}),wanted,
    Count.coefficients(rows,width,area,columns),inside,
    Laws.codec_roof_lower_coefficients_polynomial(~factor,~factor_exact,~mass,~sum,~scale,rows,width,area,columns,scope,slots_fit,room,zero,one))

def Laws.codec_roof_lower_population_polynomial_at(mass,sum,scale,rows,width,area,columns,wanted,scope,slots_fit,room,inside,zero,one):
  Laws.codec_roof_lower_coefficient_polynomial_at(~Population.population_factor,~(Population.codec_roof_count_population_factor_exact()),
    ~mass,~sum,~scale,rows,width,area,columns,wanted,scope,slots_fit,room,inside,zero,one)
