import Base
import ../Tetris/BoardCodec.bend as Board
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Query
import ./CodecRoofAssemblies.bend as AssemblyProof
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblyMembers.bend as LowerProof
import ./CodecRoofAssemblyMembersLaws.bend as Lower
import ./CodecRoofAssemblySweep.bend as SweepProof
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBoardPairsLaws.bend as Laws
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLayoutWeight.bend as LayoutProof
import ./CodecRoofLayoutWeightLaws.bend as Layouts
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperMembership.bend as UpperProof
import ./CodecRoofUpperMembershipLaws.bend as Upper
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofWeightedPolynomialLaws.bend as Join

def attached_length(+upper: Words.Layout(),+lower: +List<Assembly.Layout>) ->
  {List.length(&2,Laws.BandPair,Laws.attach(upper,lower)) == List.length(&2,Assembly.Layout,lower) : Nat}:
  match lower:
    case Nil{}: {==}
    case Con{_,+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Laws.BandPair,Laws.attach(upper,rest)),List.length(&2,Assembly.Layout,rest),
        attached_length(upper,rest))

def crossed_length(+upper: +List<Words.Layout()>,+lower: +List<Assembly.Layout>) ->
  {List.length(&2,Laws.BandPair,Laws.cross(upper,lower)) ==
    Nat.mul(List.length(&2,Words.Layout(),upper),List.length(&2,Assembly.Layout,lower)) : Nat}:
  match upper:
    case Nil{}: {==}
    case Con{+first,+rest}:
      +here = Laws.attach(first,lower)
      +more = Laws.cross(rest,lower)
      +left = List.length(&2,Laws.BandPair,here)
      +right = List.length(&2,Laws.BandPair,more)
      +count = List.length(&2,Assembly.Layout,lower)
      +tails = Nat.mul(List.length(&2,Words.Layout(),rest),count)
      Equal.trans(Nat,List.length(&2,Laws.BandPair,List.append(&2,Laws.BandPair,here,more)),Nat.add(left,right),Nat.add(count,tails),
        AssemblyProof.append_length(~Laws.BandPair,here,more),Query.sum_exact(left,right,count,tails,attached_length(first,lower),crossed_length(rest,lower)))

def bucket_gate(allowed: Bool,+bins: Assembly.Bins,+index: Nat) ->
  {List.length(&2,Assembly.Layout,Laws.include(allowed,Assembly.bucket(bins,index))) ==
    Bool.pick(Nat,allowed,Polynomial.coefficient(Assembly.sizes(bins),index),0n) : Nat}:
  match allowed:
    case False{}: {==}
    case True{}: AssemblyProof.bucket_length(bins,index)

def lower_length(+bins: Assembly.Bins,+area: Nat,left: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat) ->
  {List.length(&2,Assembly.Layout,Laws.lower(bins,area,left,index,holes,cells,cap,modulus)) ==
    Budget.every(Assembly.sizes(bins),area,left,index,holes,cells,cap,modulus) : Nat}:
  match left:
    case 0n: bucket_gate(Budget.accepts(area,holes,index,cells,cap,modulus),bins,index)
    case 1n++k:
      +allowed = Budget.accepts(area,holes,index,cells,cap,modulus)
      +here = Laws.include(allowed,Assembly.bucket(bins,index))
      +more = Laws.lower(bins,area,k,1n+index,holes,cells,cap,modulus)
      +a = List.length(&2,Assembly.Layout,here)
      +b = List.length(&2,Assembly.Layout,more)
      +own = Budget.selected(Assembly.sizes(bins),area,index,holes,cells,cap,modulus)
      +later = Budget.every(Assembly.sizes(bins),area,k,1n+index,holes,cells,cap,modulus)
      Equal.trans(Nat,List.length(&2,Assembly.Layout,List.append(&2,Assembly.Layout,here,more)),Nat.add(a,b),Nat.add(own,later),
        AssemblyProof.append_length(~Assembly.Layout,here,more),
        Query.sum_exact(a,b,own,later,bucket_gate(allowed,bins,index),lower_length(bins,area,k,1n+index,holes,cells,cap,modulus)))

def label_length(+prefix: +List<Bool>,+bins: Assembly.Bins,+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+odd: Bool) ->
  {List.length(&2,Laws.BandPair,Laws.label(prefix,bins,area,cap,modulus,holes,odd)) ==
    Nat.mul(Layouts.size(prefix,cap,holes,odd),Layouts.weight(Assembly.sizes(bins),area,cap,modulus,holes,odd)) : Nat}:
  +upper = Layouts.layouts(prefix,cap,holes,odd)
  +cells = Terms.parity(odd)
  +lower = Laws.lower(bins,area,area,0n,holes,cells,cap,modulus)
  +u = List.length(&2,Words.Layout(),upper)
  +l = List.length(&2,Assembly.Layout,lower)
  +expected = Budget.every(Assembly.sizes(bins),area,area,0n,holes,cells,cap,modulus)
  Equal.trans(Nat,List.length(&2,Laws.BandPair,Laws.cross(upper,lower)),Nat.mul(u,l),Nat.mul(u,expected),crossed_length(upper,lower),
    Equal.cong(Nat,Nat,n => Nat.mul(u,n),l,expected,lower_length(bins,area,area,0n,holes,cells,cap,modulus)))

def added_length(+prefix: +List<Bool>,+bins: Assembly.Bins,+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+odd: Bool,+prior: +List<Laws.BandPair>) ->
  {List.length(&2,Laws.BandPair,Laws.add_label(prefix,bins,area,cap,modulus,holes,odd,prior)) ==
    Layouts.add_layouts(prefix,Assembly.sizes(bins),area,cap,modulus,holes,odd,List.length(&2,Laws.BandPair,prior)) : Nat}:
  +pair = Laws.label(prefix,bins,area,cap,modulus,holes,odd)
  +a = List.length(&2,Laws.BandPair,pair)
  +b = List.length(&2,Laws.BandPair,prior)
  +term = Nat.mul(Layouts.size(prefix,cap,holes,odd),Layouts.weight(Assembly.sizes(bins),area,cap,modulus,holes,odd))
  Equal.trans(Nat,List.length(&2,Laws.BandPair,List.append(&2,Laws.BandPair,pair,prior)),Nat.add(a,b),Nat.add(term,b),
    AssemblyProof.append_length(~Laws.BandPair,pair,prior),
    Equal.cong(Nat,Nat,n => Nat.add(n,b),a,term,label_length(prefix,bins,area,cap,modulus,holes,odd)))

def labeled_length(+prefix: +List<Bool>,+bins: Assembly.Bins,+area: Nat,+cap: Nat,+modulus: Nat,count: Nat,+holes: Nat,+prior: +List<Laws.BandPair>) ->
  {List.length(&2,Laws.BandPair,Laws.labeled(prefix,bins,area,cap,modulus,count,holes,prior)) ==
    Layouts.layout_total(prefix,Assembly.sizes(bins),area,cap,modulus,count,holes,List.length(&2,Laws.BandPair,prior)) : Nat}:
  match count:
    case 0n: {==}
    case 1n++k:
      +even = Laws.add_label(prefix,bins,area,cap,modulus,holes,False{},prior)
      +both = Laws.add_label(prefix,bins,area,cap,modulus,holes,True{},even)
      +start = List.length(&2,Laws.BandPair,prior)
      +a = List.length(&2,Laws.BandPair,even)
      +b = List.length(&2,Laws.BandPair,both)
      +model = Assembly.sizes(bins)
      +even_total = Layouts.add_layouts(prefix,model,area,cap,modulus,holes,False{},start)
      +target = Layouts.add_layouts(prefix,model,area,cap,modulus,holes,True{},even_total)
      +same = Equal.trans(Nat,b,Layouts.add_layouts(prefix,model,area,cap,modulus,holes,True{},a),target,
        added_length(prefix,bins,area,cap,modulus,holes,True{},even),
        Equal.cong(Nat,Nat,n => Layouts.add_layouts(prefix,model,area,cap,modulus,holes,True{},n),a,even_total,
          added_length(prefix,bins,area,cap,modulus,holes,False{},prior)))
      Equal.trans(Nat,List.length(&2,Laws.BandPair,Laws.labeled(prefix,bins,area,cap,modulus,k,1n+holes,both)),
        Layouts.layout_total(prefix,model,area,cap,modulus,k,1n+holes,b),
        Layouts.layout_total(prefix,model,area,cap,modulus,k,1n+holes,target),
        labeled_length(prefix,bins,area,cap,modulus,k,1n+holes,both),
        Equal.cong(Nat,Nat,n => Layouts.layout_total(prefix,model,area,cap,modulus,k,1n+holes,n),b,target,same))

def Laws.codec_roof_paired_prefix_length(prefix,rows,width,cap,fixed):
  +area = Join.area(rows,width)
  +bins = Assembly.assemble(rows,width,1n+area,fixed,Assembly.Seed{})
  labeled_length(prefix,bins,area,cap,Join.modulus(width),1n+Terms.max_holes(cap),0n,[])

def append_copies(+target: Laws.BandPair,+left: +List<Laws.BandPair>,+right: +List<Laws.BandPair>) ->
  {Laws.copies(target,List.append(&2,Laws.BandPair,left,right)) == Nat.add(Laws.copies(target,left),Laws.copies(target,right)) : Nat}:
  match left:
    case Nil{}: {==}
    case Con{head,+rest}:
      +one = Bool.pick(Nat,Laws.same(target,head),1n,0n)
      +a = Laws.copies(target,rest)
      +b = Laws.copies(target,right)
      +joined = Laws.copies(target,List.append(&2,Laws.BandPair,rest,right))
      Equal.trans(Nat,Nat.add(one,joined),Nat.add(one,Nat.add(a,b)),Nat.add(Nat.add(one,a),b),
        Equal.cong(Nat,Nat,v => Nat.add(one,v),joined,Nat.add(a,b),append_copies(target,rest,right)),Equal.sym(Nat,Nat.add(Nat.add(one,a),b),Nat.add(one,Nat.add(a,b)),A.add_assoc(one,a,b)))

def add_attached(top: Bool,+bottom: Bool,+later: Nat) ->
  {Nat.add(Bool.pick(Nat,Bool.and(top,bottom),1n,0n),Bool.pick(Nat,top,later,0n)) ==
    Bool.pick(Nat,top,Nat.add(Board.size(bottom),later),0n) : Nat}:
  match top bottom:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def constant(flag: Bool) -> {Bool.pick(Nat,flag,0n,0n) == 0n : Nat}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def attached_copies(+top: Words.Layout(),+bottom: Assembly.Layout,+upper: Words.Layout(),+lower: +List<Assembly.Layout>) ->
  {Laws.copies(Laws.BandPair{bottom,top},Laws.attach(upper,lower)) ==
    Bool.pick(Nat,Upper.same_word(top,upper),Lower.multiplicity(bottom,lower),0n) : Nat}:
  match lower:
    case Nil{}:
      Equal.sym(Nat,Bool.pick(Nat,Upper.same_word(top,upper),0n,0n),0n,constant(Upper.same_word(top,upper)))
    case Con{+head,+rest}:
      +target : Laws.BandPair = Laws.BandPair{bottom,top}
      +same_top = Upper.same_word(top,upper)
      +same_row = Lower.same(bottom,head)
      +found = Bool.pick(Nat,Bool.and(same_top,same_row),1n,0n)
      +later = Lower.multiplicity(bottom,rest)
      +before = Laws.copies(target,Laws.attach(upper,rest))
      +after = Bool.pick(Nat,same_top,later,0n)
      Equal.trans(Nat,Nat.add(found,before),Nat.add(found,after),Bool.pick(Nat,same_top,Lower.multiplicity(bottom,Con{head,rest}),0n),
        Equal.cong(Nat,Nat,n => Nat.add(found,n),before,after,attached_copies(top,bottom,upper,rest)),add_attached(same_top,same_row,later))

def add_crossed(hit: Bool,+lower: Nat,+upper: Nat) ->
  {Nat.add(Bool.pick(Nat,hit,lower,0n),Nat.mul(upper,lower)) ==
    Nat.mul(Nat.add(Bool.pick(Nat,hit,1n,0n),upper),lower) : Nat}:
  match hit:
    case False{}: {==}
    case True{}: {==}

def Laws.codec_roof_crossed_pair_copies(upper,lower,top,bottom):
  match upper:
    case Nil{}: {==}
    case Con{+head,+rest}:
      +target : Laws.BandPair = Laws.BandPair{bottom,top}
      +first = Laws.attach(head,lower)
      +later = Laws.cross(rest,lower)
      +a = Laws.copies(target,first)
      +b = Laws.copies(target,later)
      +low = Lower.multiplicity(bottom,lower)
      +high = Upper.copies(top,rest)
      +gate = Upper.same_word(top,head)
      +c = Bool.pick(Nat,gate,low,0n)
      +d = Nat.mul(high,low)
      +total = Nat.mul(Upper.copies(top,Con{head,rest}),low)
      Equal.trans(Nat,Laws.copies(target,List.append(&2,Laws.BandPair,first,later)),Nat.add(a,b),total,append_copies(target,first,later),
        Equal.trans(Nat,Nat.add(a,b),Nat.add(c,d),total,
          Query.sum_exact(a,b,c,d,attached_copies(top,bottom,head,lower),Laws.codec_roof_crossed_pair_copies(rest,lower,top,bottom)),
          add_crossed(gate,low,high)))

def Laws.codec_roof_paired_prefix_receipt(mass,prefix,rows,width,cap,fixed,fuel,spectrum,report,weighted,native):
  +area = Join.area(rows,width)
  +modulus = Join.modulus(width)
  +lower = Assembly.assembled_model(rows,width,fixed)
  +length = List.length(&2,Laws.BandPair,Laws.all_pairs(prefix,rows,width,cap,fixed))
  +total = Layouts.layout_total(prefix,lower,area,cap,modulus,1n+Terms.max_holes(cap),0n,0n)
  %Equal.sym(Nat,length,total,Laws.codec_roof_paired_prefix_length(prefix,rows,width,cap,fixed)) : Layouts.Receipt(~mass,_,fuel,spectrum,report)
  Layouts.codec_roof_layout_receipt(~mass,prefix,lower,area,cap,modulus,fuel,spectrum,report,weighted,native)

def admitted_copies(pass: Bool,+layout: Assembly.Layout,+items: +List<Assembly.Layout>,+count: Nat,
  exact: {Lower.multiplicity(layout,items) == count : Nat}) ->
  {Lower.multiplicity(layout,Laws.include(pass,items)) == Bool.pick(Nat,pass,count,0n) : Nat}:
  match pass:
    case False{}: {==}
    case True{}: exact

def append_lower(+layout: Assembly.Layout,+front: +List<Assembly.Layout>,+tail: +List<Assembly.Layout>,+a: Nat,+b: Nat,
  here: {Lower.multiplicity(layout,front) == a : Nat},later: {Lower.multiplicity(layout,tail) == b : Nat}) ->
  {Lower.multiplicity(layout,List.append(&2,Assembly.Layout,front,tail)) == Nat.add(a,b) : Nat}:
  +left = Lower.multiplicity(layout,front)
  +right = Lower.multiplicity(layout,tail)
  Equal.trans(Nat,Lower.multiplicity(layout,List.append(&2,Assembly.Layout,front,tail)),Nat.add(left,right),Nat.add(a,b),
    LowerProof.added(layout,front,tail),Query.sum_exact(left,right,a,b,here,later))

def no_admitted_copies(+pass: Bool,+layout: Assembly.Layout,+items: +List<Assembly.Layout>,
  zero: {Lower.multiplicity(layout,items) == 0n : Nat}) ->
  {Lower.multiplicity(layout,Laws.include(pass,items)) == 0n : Nat}:
  Equal.trans(Nat,Lower.multiplicity(layout,Laws.include(pass,items)),Bool.pick(Nat,pass,0n,0n),0n,
    admitted_copies(pass,layout,items,0n,zero),constant(pass))

def no_lower(+bins: Assembly.Bins,+area: Nat,left: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat,+layout: Assembly.Layout,
  proof: Lower.NoSource(layout,1n+left,index,bins)) ->
  {Lower.multiplicity(layout,Laws.lower(bins,area,left,index,holes,cells,cap,modulus)) == 0n : Nat}:
  match left:
    case 0n:
      (head,_) = proof
      no_admitted_copies(Budget.accepts(area,holes,index,cells,cap,modulus),layout,Assembly.bucket(bins,index),head)
    case 1n++k:
      (head,rest) = proof
      +pass = Budget.accepts(area,holes,index,cells,cap,modulus)
      +items = Assembly.bucket(bins,index)
      +more = Laws.lower(bins,area,k,1n+index,holes,cells,cap,modulus)
      append_lower(layout,Laws.include(pass,items),more,0n,0n,no_admitted_copies(pass,layout,items,head),
        no_lower(bins,area,k,1n+index,holes,cells,cap,modulus,layout,rest))

def one_admitted_copy(pass: Bool,+layout: Assembly.Layout,+items: +List<Assembly.Layout>,
  one: {Lower.multiplicity(layout,items) == 1n : Nat}) ->
  {Lower.multiplicity(layout,Laws.include(pass,items)) == Board.size(pass) : Nat}:
  match pass:
    case False{}: {==}
    case True{}: one

def one_lower(+bins: Assembly.Bins,+area: Nat,left: Nat,offset: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat,+layout: Assembly.Layout,
  proof: Lower.OneSource(layout,1n+left,index,bins,offset)) ->
  {Lower.multiplicity(layout,Laws.lower(bins,area,left,index,holes,cells,cap,modulus)) ==
    Laws.lower_hit(area,holes,cells,cap,modulus,Some{Lower.location(offset,index)}) : Nat}:
  match left offset:
    case 0n 0n:
      (head,_) = proof
      one_admitted_copy(Budget.accepts(area,holes,index,cells,cap,modulus),layout,Assembly.bucket(bins,index),head)
    case 0n 1n+j:
      (_,absurd) = proof
      Empty.absurd({Lower.multiplicity(layout,Laws.lower(bins,area,0n,index,holes,cells,cap,modulus)) ==
        Laws.lower_hit(area,holes,cells,cap,modulus,Some{Lower.location(1n+j,index)}) : Nat},absurd)
    case 1n++k 0n:
      (head,rest) = proof
      +pass = Budget.accepts(area,holes,index,cells,cap,modulus)
      +items = Assembly.bucket(bins,index)
      +front = Laws.include(pass,items)
      +more = Laws.lower(bins,area,k,1n+index,holes,cells,cap,modulus)
      +n = Board.size(pass)
      Equal.trans(Nat,Lower.multiplicity(layout,List.append(&2,Assembly.Layout,front,more)),Nat.add(n,0n),n,
        append_lower(layout,front,more,n,0n,one_admitted_copy(pass,layout,items,head),
          no_lower(bins,area,k,1n+index,holes,cells,cap,modulus,layout,rest)),A.add_zero(n))
    case 1n++k 1n++j:
      (head,rest) = proof
      +pass = Budget.accepts(area,holes,index,cells,cap,modulus)
      +items = Assembly.bucket(bins,index)
      +more = Laws.lower(bins,area,k,1n+index,holes,cells,cap,modulus)
      +n = Laws.lower_hit(area,holes,cells,cap,modulus,Some{Lower.location(j,1n+index)})
      append_lower(layout,Laws.include(pass,items),more,0n,n,no_admitted_copies(pass,layout,items,head),
        one_lower(bins,area,k,j,1n+index,holes,cells,cap,modulus,layout,rest))

def observed_lower(+bins: Assembly.Bins,+area: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat,
  target: Sweep.Target,proof: Sweep.Occurrences(target,1n+area,bins)) ->
  Laws.LowerOccurrences(target,bins,area,holes,cells,cap,modulus):
  match target:
    case Sweep.Target{layout,None{}}: no_lower(bins,area,area,0n,holes,cells,cap,modulus,layout,proof)
    case Sweep.Target{+layout,Some{+population}}:
      +before = Lower.location(population,0n)
      +occurs = Lower.multiplicity(layout,Laws.lower(bins,area,area,0n,holes,cells,cap,modulus))
      Equal.trans(Nat,occurs,Laws.lower_hit(area,holes,cells,cap,modulus,Some{before}),
        Laws.lower_hit(area,holes,cells,cap,modulus,Some{population}),
        one_lower(bins,area,area,population,0n,holes,cells,cap,modulus,layout,proof),
        Equal.cong(Nat,Nat,n => Laws.lower_hit(area,holes,cells,cap,modulus,Some{n}),before,population,LowerProof.location_zero(population)))

def Laws.codec_roof_lower_completion_occurrences(rows,width,fixed,words,holes,cells,cap):
  +area = Join.area(rows,width)
  +bins = Assembly.assemble(rows,width,1n+area,fixed,Assembly.Seed{})
  observed_lower(bins,area,holes,cells,cap,Join.modulus(width),Sweep.inspected(rows,1n+area,width,fixed,words),
    Sweep.codec_roof_assembly_sweep_occurrences(rows,area,width,fixed,words))

def label_occurrences(+prefix: +List<Bool>,+top: Words.Layout(),target: Sweep.Target,+bins: Assembly.Bins,
  +area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+odd: Bool,
  exactly: Laws.LowerOccurrences(target,bins,area,holes,Terms.parity(odd),cap,modulus)) ->
  Laws.LabelOccurrences(prefix,top,target,bins,area,cap,modulus,holes,odd):
  match target:
    case Sweep.Target{+layout,+population}:
      +upper = Layouts.layouts(prefix,cap,holes,odd)
      +cells = Terms.parity(odd)
      +lower = Laws.lower(bins,area,area,0n,holes,cells,cap,modulus)
      +here = Laws.copies(Laws.BandPair{layout,top},Laws.cross(upper,lower))
      +high = Upper.copies(top,upper)
      +low = Lower.multiplicity(layout,lower)
      +expected = Laws.lower_hit(area,holes,cells,cap,modulus,population)
      Equal.trans(Nat,here,Nat.mul(high,low),Nat.mul(high,expected),Laws.codec_roof_crossed_pair_copies(upper,lower,top,layout),
        Equal.cong(Nat,Nat,n => Nat.mul(high,n),low,expected,exactly))

def Laws.codec_roof_labeled_pair_occurrences(prefix,top,rows,width,fixed,words,holes,odd,cap):
  +area = Join.area(rows,width)
  +bins = Assembly.assemble(rows,width,1n+area,fixed,Assembly.Seed{})
  label_occurrences(prefix,top,Sweep.inspected(rows,1n+area,width,fixed,words),bins,area,cap,Join.modulus(width),holes,odd,
    Laws.codec_roof_lower_completion_occurrences(rows,width,fixed,words,holes,Terms.parity(odd),cap))
