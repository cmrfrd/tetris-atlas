import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ./CodecRoofAssemblies.bend as AssemblyProof
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Query
import ./CodecRoofBandBudget.bend as BudgetProof
import ./CodecRoofBandBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./ParityResidue.bend as Residue
import ./CodecRoofWeightedPolynomialLaws.bend as Native
import ./CodecRoofJointBudgetLaws.bend as Laws

def past_self(index: Nat,extra: Nat) -> {Nat.is_le(1n+Nat.add(index,extra),index) == False{} : Bool}:
  match index:
    case 0n: {==}
    case 1n+k: past_self(k,extra)

def too_early(+index: Nat,+rows: Nat,+need: Nat,same: {Nat.add(1n+rows,index) == need : Nat}) ->
  {Nat.is_le(need,index) == False{} : Bool}:
  +a : Nat = 1n+Nat.add(index,rows)
  +b : Nat = 1n+Nat.add(rows,index)
  Equal.trans(Bool,Nat.is_le(need,index),Nat.is_le(b,index),False{},
    Equal.cong(Nat,Bool,n => Nat.is_le(n,index),need,b,Equal.sym(Nat,b,need,same)),
    Equal.trans(Bool,Nat.is_le(b,index),Nat.is_le(a,index),False{},
      Equal.cong(Nat,Bool,n => Nat.is_le(1n+n,index),Nat.add(rows,index),Nat.add(index,rows),A.add_comm(rows,index)),
      past_self(index,rows)))

def rejected_cell(+model: Polynomial.Polynomial,+index: Nat,+need: Nat,+cells: Nat,+modulus: Nat,
  earlier: {Nat.is_le(need,index) == False{} : Bool}) ->
  {Native.cell(model,index,need,cells,modulus) == 0n : Nat}:
  +residue = Nat.is_eq(Nat.mod(Nat.add(cells,index),modulus),0n)
  Equal.cong(Bool,Nat,b => Bool.pick(Nat,Bool.and(b,residue),Polynomial.coefficient(model,index),0n),
    Nat.is_le(need,index),False{},earlier)

def omit_prefix(+model: Polynomial.Polynomial,skip: Nat,+left: Nat,+index: Nat,+need: Nat,+cells: Nat,+modulus: Nat,
  +aligned: {Nat.add(skip,index) == need : Nat}) ->
  {Native.segment(model,Nat.add(skip,left),index,need,cells,modulus) ==
    Native.segment(model,left,need,need,cells,modulus) : Nat}:
  match skip:
    case 0n:
      Equal.cong(Nat,Nat,n => Native.segment(model,left,n,need,cells,modulus),index,need,aligned)
    case 1n++k:
      +a = Native.cell(model,index,need,cells,modulus)
      +b = Native.segment(model,Nat.add(k,left),1n+index,need,cells,modulus)
      +target = Native.segment(model,left,need,need,cells,modulus)
      +move = Equal.trans(Nat,Nat.add(k,1n+index),1n+Nat.add(k,index),need,A.add_succ(k,index),aligned)
      Query.sum_exact(a,b,0n,target,rejected_cell(model,index,need,cells,modulus,too_early(index,k,need,aligned)),
        omit_prefix(model,k,left,1n+index,need,cells,modulus,move))

def complete_segment(+model: Polynomial.Polynomial,+area: Nat,+need: Nat,+cells: Nat,+modulus: Nat,
  within: {Nat.is_le(need,area) == True{} : Bool}) ->
  {Native.segment(model,Nat.sub(area,need),need,need,cells,modulus) == Native.segment(model,area,0n,need,cells,modulus) : Nat}:
  +rest = Nat.sub(area,need)
  +a = Nat.add(need,rest)
  +full = Native.segment(model,a,0n,need,cells,modulus)
  +skip = Native.segment(model,rest,need,need,cells,modulus)
  Equal.trans(Nat,skip,full,Native.segment(model,area,0n,need,cells,modulus),
    Equal.sym(Nat,full,skip,omit_prefix(model,need,rest,0n,need,cells,modulus,A.add_zero(need))),
    Equal.cong(Nat,Nat,n => Native.segment(model,n,0n,need,cells,modulus),a,area,A.sub_partition(area,need,within)))

def choose_cell(guard: Bool,+accepted: Bool,+value: Nat) ->
  {Bool.pick(Nat,guard,Bool.pick(Nat,accepted,value,0n),0n) == Bool.pick(Nat,Bool.and(guard,accepted),value,0n) : Nat}:
  match guard:
    case False{}: {==}
    case True{}: {==}

def choose_sum(guard: Bool,+a: Nat,+b: Nat) ->
  {Bool.pick(Nat,guard,Nat.add(a,b),0n) == Nat.add(Bool.pick(Nat,guard,a,0n),Bool.pick(Nat,guard,b,0n)) : Nat}:
  match guard:
    case False{}: {==}
    case True{}: {==}

def full_cell(+model: Polynomial.Polynomial,+area: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat) ->
  {Bool.pick(Nat,Nat.is_le(holes,cap),Native.cell(model,index,Band.required_lower(area,cap,holes),cells,modulus),0n) ==
    Laws.selected(model,area,index,holes,cells,cap,modulus) : Nat}:
  +fit = Nat.is_le(holes,cap)
  +inside = Count.accept_segment(index,Band.required_lower(area,cap,holes),cells,modulus)
  +n = Polynomial.coefficient(model,index)
  +a = Budget.split_accept(area,holes,index,cells,cap,modulus)
  +b = Laws.accepts(area,holes,index,cells,cap,modulus)
  Equal.trans(Nat,Bool.pick(Nat,fit,Bool.pick(Nat,inside,n,0n),0n),Bool.pick(Nat,a,n,0n),Bool.pick(Nat,b,n,0n),
    choose_cell(fit,inside,n),Equal.cong(Bool,Nat,v => Bool.pick(Nat,v,n,0n),a,b,
      Budget.codec_roof_band_budget_exact(area,holes,index,cells,cap,modulus)))

def full_segment(+model: Polynomial.Polynomial,+area: Nat,left: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat) ->
  {Bool.pick(Nat,Nat.is_le(holes,cap),Native.segment(model,left,index,Band.required_lower(area,cap,holes),cells,modulus),0n) ==
    Laws.every(model,area,left,index,holes,cells,cap,modulus) : Nat}:
  match left:
    case 0n: full_cell(model,area,index,holes,cells,cap,modulus)
    case 1n++k:
      +need = Band.required_lower(area,cap,holes)
      +fit = Nat.is_le(holes,cap)
      +a = Native.cell(model,index,need,cells,modulus)
      +b = Native.segment(model,k,1n+index,need,cells,modulus)
      +head = Laws.selected(model,area,index,holes,cells,cap,modulus)
      +tail = Laws.every(model,area,k,1n+index,holes,cells,cap,modulus)
      Equal.trans(Nat,Bool.pick(Nat,fit,Nat.add(a,b),0n),Nat.add(Bool.pick(Nat,fit,a,0n),Bool.pick(Nat,fit,b,0n)),Nat.add(head,tail),
        choose_sum(fit,a,b),Query.sum_exact(Bool.pick(Nat,fit,a,0n),Bool.pick(Nat,fit,b,0n),head,tail,
          full_cell(model,area,index,holes,cells,cap,modulus),full_segment(model,area,k,1n+index,holes,cells,cap,modulus)))

def Laws.codec_roof_lower_full_budget_exact(model,area,cap,modulus,holes,cells):
  +need = Band.required_lower(area,cap,holes)
  +fits = Nat.is_le(holes,cap)
  +a = Native.segment(model,Nat.sub(area,need),need,need,cells,modulus)
  +b = Native.segment(model,area,0n,need,cells,modulus)
  Equal.trans(Nat,Native.lower(model,area,cap,modulus,holes,cells),Bool.pick(Nat,fits,b,0n),Laws.every(model,area,area,0n,holes,cells,cap,modulus),
    Equal.cong(Nat,Nat,n => Bool.pick(Nat,fits,n,0n),a,b,complete_segment(model,area,need,cells,modulus,A.sub_le(area,Nat.sub(cap,holes)))),
    full_segment(model,area,area,0n,holes,cells,cap,modulus))

def Laws.codec_roof_join_full_budget_sum(mass,model,area,cap,modulus,upper):
  match upper:
    case Nil{}: {==}
    case Con{Band.Upper{+holes,+cells,ways},+rest}:
      +n = mass(ways)
      +a = Native.lower(model,area,cap,modulus,holes,cells)
      +b = Laws.every(model,area,area,0n,holes,cells,cap,modulus)
      +c = Native.total(~mass,model,area,cap,modulus,rest)
      +d = Laws.total(~mass,model,area,cap,modulus,rest)
      Query.sum_exact(Nat.mul(n,a),c,Nat.mul(n,b),d,
        Equal.cong(Nat,Nat,v => Nat.mul(n,v),a,b,Laws.codec_roof_lower_full_budget_exact(model,area,cap,modulus,holes,cells)),
        Laws.codec_roof_join_full_budget_sum(~mass,model,area,cap,modulus,rest))

def Laws.codec_roof_pair_physical_budget(upper_area,lower_area,upper_cells,lower_cells,cap,upper_fits,lower_fits):
  +hi = Nat.sub(upper_area,upper_cells)
  +lo = Nat.sub(lower_area,lower_cells)
  +sum = Nat.add(hi,lo)
  +size = Nat.add(upper_cells,lower_cells)
  +gap = Nat.sub(Nat.add(upper_area,lower_area),size)
  +odd = Nat.mod(upper_cells,2n)
  +old = Nat.mod(Nat.add(odd,lower_cells),2n)
  +new = Nat.mod(size,2n)
  +intermediate = Bool.and(Nat.is_le(sum,cap),Nat.is_eq(old,0n))
  +real = Bool.and(Nat.is_le(gap,cap),Nat.is_eq(new,0n))
  Equal.trans(Bool,Budget.split_accept(lower_area,hi,lower_cells,odd,cap,2n),intermediate,real,
    Budget.codec_roof_band_budget_exact(lower_area,hi,lower_cells,odd,cap,2n),
    Equal.trans(Bool,intermediate,Bool.and(Nat.is_le(sum,cap),Nat.is_eq(new,0n)),real,
      Equal.cong(Nat,Bool,r => Bool.and(Nat.is_le(sum,cap),Nat.is_eq(r,0n)),old,new,Residue.add(upper_cells,lower_cells)),
      Equal.cong(Nat,Bool,h => Bool.and(Nat.is_le(h,cap),Nat.is_eq(new,0n)),sum,gap,
        Equal.sym(Nat,gap,sum,Budget.codec_roof_band_holes_add(upper_area,lower_area,upper_cells,lower_cells,upper_fits,lower_fits)))))

def full_receipt(~mass: Digits.Number -> Nat,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,+fuel: Nat,
  spectrum: Merge.Spectrum,-report: Merge.Report,
  proof: Native.Joined(~mass,model,area,cap,modulus,fuel,spectrum,report)) ->
  Laws.Receipt(~mass,model,area,cap,modulus,fuel,spectrum,report):
  match spectrum:
    case Merge.Cutoff{_,_}: proof
    case Merge.Closed{+upper,_,_}:
      (+value,(same,exact)) = proof
      +a = Native.total(~mass,model,area,cap,modulus,upper)
      +b = Laws.total(~mass,model,area,cap,modulus,upper)
      (value,(same,Equal.trans(Nat,mass(value),a,b,exact,Laws.codec_roof_join_full_budget_sum(~mass,model,area,cap,modulus,upper))))

def Laws.codec_roof_join_assembly_budget_receipt(mass,add,scale,deposit,combine,rows,width,cap,fixed,spectrum,fuel,scope,slots_fit,room,valid,zero,one):
  +area = Native.area(rows,width)
  +model = Assembly.assembled_model(rows,width,fixed)
  -report = Merge.join_count(spectrum,Native.prepared(rows,width,cap,fixed),fuel)
  full_receipt(~mass,model,area,cap,Native.modulus(width),fuel,spectrum,report,
    Assembly.codec_roof_join_assembly_buckets_exact(~mass,~add,~scale,~deposit,~combine,rows,width,cap,fixed,spectrum,fuel,
      scope,slots_fit,room,valid,zero,one))

def from_report(~digits: Digits.Number -> Nat,+expected: Nat,+receipt: Upper.Receipt,+work: Nat,+peak: Merge.Sizes,+report: Merge.Report,
  same: {report == Merge.Report{receipt,work,peak} : Merge.Report},
  known: Laws.ResultValue(~digits,expected,receipt)) ->
  Laws.ResultValue(~digits,expected,Bound.result(report)):
  %Equal.cong(Merge.Report,Upper.Receipt,Bound.result,Merge.Report{receipt,work,peak},report,
    Equal.sym(Merge.Report,report,Merge.Report{receipt,work,peak},same)) : Laws.ResultValue(~digits,expected,_)
  known

def counted(~digits: Digits.Number -> Nat,+expected: Nat,+fuel: Nat,spectrum: Merge.Spectrum,+report: Merge.Report,
  exact: Laws.Counted(~digits,expected,fuel,spectrum,report)) ->
  Laws.ResultValue(~digits,expected,Bound.result(report)):
  match spectrum:
    case Merge.Cutoff{+remaining,+peak}:
      from_report(~digits,expected,Upper.Deferred{},Nat.sub(fuel,remaining),peak,report,exact,Unit{})
    case Merge.Closed{_,+remaining,+peak}:
      (+number,(same,known)) = exact
      from_report(~digits,expected,Upper.Exact{number},Nat.sub(fuel,remaining),peak,report,same,known)
