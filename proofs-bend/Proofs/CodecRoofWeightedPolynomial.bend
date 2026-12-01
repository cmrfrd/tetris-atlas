import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as View
import ./CodecRoofBandSum.bend as SumProof
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofLowerPolynomial.bend as ProductProof
import ./CodecRoofLowerPolynomialLaws.bend as Product
import ./CodecRoofLowerSweep.bend as SweepProof
import ./CodecRoofPopulation.bend as PopulationProof
import ./CodecRoofPopulationLaws.bend as Population
import ./CodecRoofPhysicalRow.bend as PhysicalProof
import ./CodecRoofPhysicalRowLaws.bend as Physical
import ./CodecRoofWeightedPolynomialLaws.bend as Laws

def cell_exact(~mass: Digits.Number -> Nat,+tree: View.Tree<Digits.Number>,+model: Product.Polynomial,
  +index: Nat,+need: Nat,+cells: Nat,+modulus: Nat,
  proof: {mass(Sum.coefficient(tree,index)) == Product.coefficient(model,index) : Nat}) ->
  {Sum.cell(~mass,tree,index,need,cells,modulus) == Laws.cell(model,index,need,cells,modulus) : Nat}:
  Equal.cong(Nat,Nat,n => Bool.pick(Nat,Count.accept_segment(index,need,cells,modulus),n,0n),
    mass(Sum.coefficient(tree,index)),Product.coefficient(model,index),proof)

def segment_exact(~mass: Digits.Number -> Nat,+tree: View.Tree<Digits.Number>,+model: Product.Polynomial,
  left: Nat,+index: Nat,+need: Nat,+cells: Nat,+modulus: Nat,+slots: Nat,
  +fit: {Nat.is_le(1n+Nat.add(left,index),slots) == True{} : Bool},
  +agreement: Product.Agrees(~mass,slots,0n,tree,model)) ->
  {Sum.segment(~mass,tree,left,index,need,cells,modulus) ==
    Laws.segment(model,left,index,need,cells,modulus) : Nat}:
  match left:
    case 0n:
      cell_exact(~mass,tree,model,index,need,cells,modulus,ProductProof.matches_at(~mass,slots,index,0n,tree,model,fit,agreement))
    case 1n++k:
      +a = Sum.cell(~mass,tree,index,need,cells,modulus)
      +b = Sum.segment(~mass,tree,k,1n+index,need,cells,modulus)
      +c = Laws.cell(model,index,need,cells,modulus)
      +d = Laws.segment(model,k,1n+index,need,cells,modulus)
      +head = cell_exact(~mass,tree,model,index,need,cells,modulus,
        ProductProof.matches_at(~mass,slots,index,0n,tree,model,SweepProof.index_fits(index,1n+k,slots,fit),agreement))
      +tail = segment_exact(~mass,tree,model,k,1n+index,need,cells,modulus,slots,
        SweepProof.remaining_fits(index,1n+k,slots,fit),agreement)
      Equal.trans(Nat,Nat.add(a,b),Nat.add(c,b),Nat.add(c,d),
        Equal.cong(Nat,Nat,n => Nat.add(n,b),a,c,head),Equal.cong(Nat,Nat,n => Nat.add(c,n),b,d,tail))

def cutoff_fits(+area: Nat,+need: Nat,fit: {Nat.is_le(need,area) == True{} : Bool}) ->
  {Nat.is_le(1n+Nat.add(Nat.sub(area,need),need),1n+area) == True{} : Bool}:
  +left = Nat.sub(area,need)
  +aligned = Equal.trans(Nat,Nat.add(left,need),Nat.add(need,left),area,A.add_comm(left,need),A.sub_partition(area,need,fit))
  A.le_left(1n+area,1n+Nat.add(left,need),1n+area,
    Equal.sym(Nat,1n+Nat.add(left,need),1n+area,
      Equal.cong(Nat,Nat,n => 1n+n,Nat.add(left,need),area,aligned)),A.le_refl(1n+area))

def lower_exact(~mass: Digits.Number -> Nat,+tree: View.Tree<Digits.Number>,+model: Product.Polynomial,
  +area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+cells: Nat,
  agreement: Product.Agrees(~mass,1n+area,0n,tree,model)) ->
  {Sum.lower(~mass,Sum.Domain{area,cap,modulus,tree},holes,cells) == Laws.lower(model,area,cap,modulus,holes,cells) : Nat}:
  +need = Band.required_lower(area,cap,holes)
  +left = Nat.sub(area,need)
  Equal.cong(Nat,Nat,n => Bool.pick(Nat,Nat.is_le(holes,cap),n,0n),
    Sum.segment(~mass,tree,left,need,need,cells,modulus),
    Laws.segment(model,left,need,need,cells,modulus),
    segment_exact(~mass,tree,model,left,need,need,cells,modulus,1n+area,
      cutoff_fits(area,need,A.sub_le(area,Nat.sub(cap,holes))),agreement))

def total_exact(~mass: Digits.Number -> Nat,+tree: View.Tree<Digits.Number>,+model: Product.Polynomial,
  +area: Nat,+cap: Nat,+modulus: Nat,upper: +List<Band.Upper>,
  +agreement: Product.Agrees(~mass,1n+area,0n,tree,model)) ->
  {Sum.total(~mass,Sum.Domain{area,cap,modulus,tree},upper) == Laws.total(~mass,model,area,cap,modulus,upper) : Nat}:
  match upper:
    case Nil{}: {==}
    case Con{Band.Upper{+holes,+cells,+ways},+rest}:
      +domain : Sum.Domain = Sum.Domain{area,cap,modulus,tree}
      +weight = mass(ways)
      +a = Sum.lower(~mass,domain,holes,cells)
      +b = Sum.total(~mass,domain,rest)
      +c = Laws.lower(model,area,cap,modulus,holes,cells)
      +d = Laws.total(~mass,model,area,cap,modulus,rest)
      Equal.trans(Nat,Nat.add(Nat.mul(weight,a),b),Nat.add(Nat.mul(weight,c),b),Nat.add(Nat.mul(weight,c),d),
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(weight,n),b),a,c,lower_exact(~mass,tree,model,area,cap,modulus,holes,cells,agreement)),
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(weight,c),n),b,d,total_exact(~mass,tree,model,area,cap,modulus,rest,agreement)))

def lift_sum(~mass: Digits.Number -> Nat,~deposit: Sum.Deposit(~mass),~combine: Sum.Combine(~mass),
  +area: Nat,+cap: Nat,+modulus: Nat,+limit: Nat,+model: Product.Polynomial,-table: Array<Digits.Number>,
  +upper: +List<Band.Upper>,+prior: Digits.Number,+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  checked: Product.Checked(~mass,1n+area,limit,model,table)) ->
  Sum.Counted(~Band.Cache,~mass,Band.Cache{area,cap,modulus,table},Band.sum(upper,Band.Cache{area,cap,modulus,table},prior),
    Nat.add(mass(prior),Laws.total(~mass,model,area,cap,modulus,upper))):
  (+tree,(same,(_,(_,agreement)))) = checked
  +domain : Sum.Domain = Sum.Domain{area,cap,modulus,tree}
  -cache = Sum.cache(domain)
  +before = Nat.add(mass(prior),Sum.total(~mass,domain,upper))
  +after = Nat.add(mass(prior),Laws.total(~mass,model,area,cap,modulus,upper))
  %same : Sum.Counted(~Band.Cache,~mass,Band.Cache{area,cap,modulus,_},Band.sum(upper,Band.Cache{area,cap,modulus,_},prior),after)
  SumProof.adapt(~Band.Cache,~mass,cache,Band.sum(upper,cache,prior),Band.sum(upper,cache,prior),before,after,{==},
    Equal.cong(Nat,Nat,n => Nat.add(mass(prior),n),Sum.total(~mass,domain,upper),Laws.total(~mass,model,area,cap,modulus,upper),
      total_exact(~mass,tree,model,area,cap,modulus,upper,agreement)),
    Sum.codec_roof_band_sum_exact(~mass,~deposit,~combine,domain,upper,prior,zero))

def Laws.codec_roof_band_build_population_cache(width,height,maximum,cap,rows,fixed,valid):
  Equal.cong(Bool,Maybe<&1,Band.Cache>,pass => Band.prepare(pass,width,rows,cap,fixed),
    Laws.ready(width,height,maximum,cap,rows,fixed),True{},valid)

def Laws.codec_roof_band_sum_population_polynomial(mass,add,scale,deposit,combine,rows,width,cap,fixed,upper,prior,scope,slots_fit,room,zero,one):
  +area = Laws.area(rows,width)
  +product = Laws.lower_product(rows,width,fixed)
  lift_sum(~mass,~deposit,~combine,area,cap,Laws.modulus(width),Nat.mul(rows,width),product,Count.coefficients(rows,width,area,fixed),
    upper,prior,zero,
    Product.codec_roof_lower_coefficients_polynomial(~Population.population_factor,~(Population.codec_roof_count_population_factor_exact()),
      ~mass,~add,~scale,rows,width,area,fixed,scope,slots_fit,room,zero,one))

def closed_join(~mass: Digits.Number -> Nat,+model: Product.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,
  -cache: Band.Cache,+upper: +List<Band.Upper>,+remaining: Nat,+peak: Merge.Sizes,+fuel: Nat,
  zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  checked: Sum.Counted(~Band.Cache,~mass,cache,Band.sum(upper,cache,Digits.NumberZero{}),
    Nat.add(mass(Digits.NumberZero{}),Laws.total(~mass,model,area,cap,modulus,upper)))) ->
  Laws.Joined(~mass,model,area,cap,modulus,fuel,Merge.Closed{upper,remaining,peak},
    Merge.join_count(Merge.Closed{upper,remaining,peak},cache,fuel)):
  (+count,(same,exact)) = checked
  +spent = Nat.sub(fuel,remaining)
  +expected = Laws.total(~mass,model,area,cap,modulus,upper)
  (count,(Equal.cong(Band.Cache & Digits.Number,Merge.Report,result => Merge.finish_count(result,spent,peak),
    Band.sum(upper,cache,Digits.NumberZero{}),(cache,count),same),
    Equal.trans(Nat,mass(count),Nat.add(mass(Digits.NumberZero{}),expected),expected,exact,
      Equal.cong(Nat,Nat,n => Nat.add(n,expected),mass(Digits.NumberZero{}),0n,zero))))

def Laws.codec_roof_join_population_polynomial(mass,add,scale,deposit,combine,rows,width,cap,fixed,spectrum,fuel,scope,slots_fit,room,zero,one):
  match spectrum:
    case Merge.Cutoff{remaining,peak}: {==}
    case Merge.Closed{+upper,+remaining,+peak}:
      closed_join(~mass,Laws.lower_product(rows,width,fixed),Laws.area(rows,width),cap,Laws.modulus(width),
        Laws.prepared(rows,width,cap,fixed),upper,remaining,peak,fuel,zero,
        Laws.codec_roof_band_sum_population_polynomial(~mass,~add,~scale,~deposit,~combine,rows,width,cap,fixed,upper,Digits.NumberZero{},
          scope,slots_fit,room,zero,one))

def Laws.codec_roof_join_standard_population_polynomial(mass,add,scale,deposit,combine,cap,fixed,spectrum,fuel,zero,one):
  Laws.codec_roof_join_population_polynomial(~mass,~add,~scale,~deposit,~combine,12n,10n,cap,fixed,spectrum,fuel,
    {==},{==},{==},zero,one)

def joined_count(~mass: Digits.Number -> Nat,+a: Product.Polynomial,+b: Product.Polynomial,
  +area: Nat,+cap: Nat,+modulus: Nat,+fuel: Nat,spectrum: Merge.Spectrum,-report: Merge.Report,
  same: {a == b : Product.Polynomial},
  proof: Laws.Joined(~mass,a,area,cap,modulus,fuel,spectrum,report)) ->
  Laws.Joined(~mass,b,area,cap,modulus,fuel,spectrum,report):
  match spectrum:
    case Merge.Cutoff{_,_}: proof
    case Merge.Closed{+upper,_,_}:
      (+count,(receipt,exact)) = proof
      +old = Laws.total(~mass,a,area,cap,modulus,upper)
      +new = Laws.total(~mass,b,area,cap,modulus,upper)
      (count,(receipt,Equal.trans(Nat,mass(count),old,new,exact,
        Equal.cong(Product.Polynomial,Nat,p => Laws.total(~mass,p,area,cap,modulus,upper),a,b,same))))

def Laws.codec_roof_join_physical_rows(mass,add,scale,deposit,combine,rows,width,cap,fixed,spectrum,fuel,scope,slots_fit,room,valid,zero,one):
  +area = Laws.area(rows,width)
  +native = Laws.lower_product(rows,width,fixed)
  +physical = Laws.physical_lower(rows,width,fixed)
  -report = Merge.join_count(spectrum,Laws.prepared(rows,width,cap,fixed),fuel)
  joined_count(~mass,native,physical,area,cap,Laws.modulus(width),fuel,spectrum,report,
    Physical.codec_roof_physical_row_product(rows,width,1n+area,fixed,Product.EmptyBand{},valid),
    Laws.codec_roof_join_population_polynomial(~mass,~add,~scale,~deposit,~combine,rows,width,cap,fixed,spectrum,fuel,scope,slots_fit,room,zero,one))
