import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblyMembersLaws.bend as Lower
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLayoutWeightLaws.bend as Layouts
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperMembershipLaws.bend as Upper
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofWeightedPolynomialLaws.bend as Join

# 226. Explicit upper and lower completion pairs for a prefix

type BandPair is Data:
  BandPair{lower: Assembly.Layout,upper: Words.Layout()}

def attach(+upper: Words.Layout(),lower: +List<Assembly.Layout>) -> +List<BandPair>:
  match lower:
    case Nil{}: []
    case Con{head,rest}: Con{BandPair{head,upper},attach(upper,rest)}

def cross(upper: +List<Words.Layout()>,+lower: +List<Assembly.Layout>) -> +List<BandPair>:
  match upper:
    case Nil{}: []
    case Con{head,rest}: List.append(&2,BandPair,attach(head,lower),cross(rest,lower))

def same(wanted: BandPair,actual: BandPair) -> Bool:
  BandPair{lower,upper} = wanted
  BandPair{found_lower,found_upper} = actual
  Bool.and(Upper.same_word(upper,found_upper),Lower.same(lower,found_lower))

def copies(+target: BandPair,pairs: +List<BandPair>) -> Nat:
  match pairs:
    case Nil{}: 0n
    case Con{head,rest}: Nat.add(Bool.pick(Nat,same(target,head),1n,0n),copies(target,rest))

# Guarantees: each pair's multiplicity is the product of its two band multiplicities in the supplied lists.
# Why it matters: a one-copy witness in each band is sufficient for one physical completion in a bin's product.
law codec_roof_crossed_pair_copies:
  for +upper: +List<Words.Layout()>
  for +lower: +List<Assembly.Layout>
  for +top: Words.Layout()
  for +bottom: Assembly.Layout
  {copies(BandPair{bottom,top},cross(upper,lower)) ==
    Nat.mul(Upper.copies(top,upper),Lower.multiplicity(bottom,lower)) : Nat}

def include(allowed: Bool,bucket: +List<Assembly.Layout>) -> +List<Assembly.Layout>:
  match allowed:
    case False{}: []
    case True{}: bucket

def lower(+bins: Assembly.Bins,+area: Nat,left: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat) -> +List<Assembly.Layout>:
  match left:
    case 0n: include(Budget.accepts(area,holes,index,cells,cap,modulus),Assembly.bucket(bins,index))
    case 1n+k:
      List.append(&2,Assembly.Layout,include(Budget.accepts(area,holes,index,cells,cap,modulus),Assembly.bucket(bins,index)),
        lower(bins,area,k,1n+index,holes,cells,cap,modulus))

def lower_hit(+area: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat,population: Maybe<&2,Nat>) -> Nat:
  match population:
    case None{}: 0n
    case Some{index}: Board.size(Budget.accepts(area,holes,index,cells,cap,modulus))

def LowerOccurrences(target: Sweep.Target,+bins: Assembly.Bins,+area: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat) -> Data:
  Sweep.Target{layout,population} = target
  {Lower.multiplicity(layout,lower(bins,area,area,0n,holes,cells,cap,modulus)) ==
    lower_hit(area,holes,cells,cap,modulus,population) : Nat}

# Guarantees: filtering the complete lower sweep by one upper label keeps exactly one copy of an eligible inspected lower layout and otherwise zero.
# Why it matters: concatenating all admitted occupied-cell buckets cannot duplicate a lower board or include a layout that fails the joint budget.
law codec_roof_lower_completion_occurrences:
  for +rows: Nat
  for +width: Nat
  for +fixed: +List<Count.Fixed>
  for +words: Sweep.Rows(rows,fixed)
  for +holes: Nat
  for +cells: Nat
  for +cap: Nat
  LowerOccurrences(Sweep.inspected(rows,1n+Join.area(rows,width),width,fixed,words),
    Assembly.assemble(rows,width,1n+Join.area(rows,width),fixed,Assembly.Seed{}),
    Join.area(rows,width),holes,cells,cap,Join.modulus(width))

def label(+prefix: +List<Bool>,+bins: Assembly.Bins,+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+odd: Bool) -> +List<BandPair>:
  cross(Layouts.layouts(prefix,cap,holes,odd),lower(bins,area,area,0n,holes,Terms.parity(odd),cap,modulus))

def LabelOccurrences(+prefix: +List<Bool>,+top: Words.Layout(),target: Sweep.Target,+bins: Assembly.Bins,
  +area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+odd: Bool) -> Data:
  Sweep.Target{+layout,population} = target
  {copies(BandPair{layout,top},label(prefix,bins,area,cap,modulus,holes,odd)) ==
    Nat.mul(Upper.copies(top,Layouts.layouts(prefix,cap,holes,odd)),lower_hit(area,holes,Terms.parity(odd),cap,modulus,population)) : Nat}

# Guarantees: in one reserved label's product, a pair occurs as often as its upper word precisely when its inspected lower layout passes the joint budget.
# Why it matters: exact upper bin membership and lower row eligibility can be plugged into the same pointwise pair count.
law codec_roof_labeled_pair_occurrences:
  for +prefix: +List<Bool>
  for +top: Words.Layout()
  for +rows: Nat
  for +width: Nat
  for +fixed: +List<Count.Fixed>
  for +words: Sweep.Rows(rows,fixed)
  for +holes: Nat
  for +odd: Bool
  for +cap: Nat
  LabelOccurrences(prefix,top,Sweep.inspected(rows,1n+Join.area(rows,width),width,fixed,words),
    Assembly.assemble(rows,width,1n+Join.area(rows,width),fixed,Assembly.Seed{}),
    Join.area(rows,width),cap,Join.modulus(width),holes,odd)

def add_label(+prefix: +List<Bool>,+bins: Assembly.Bins,+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+odd: Bool,
  prior: +List<BandPair>) -> +List<BandPair>:
  List.append(&2,BandPair,label(prefix,bins,area,cap,modulus,holes,odd),prior)

def labeled(+prefix: +List<Bool>,+bins: Assembly.Bins,+area: Nat,+cap: Nat,+modulus: Nat,
  count: Nat,+holes: Nat,prior: +List<BandPair>) -> +List<BandPair>:
  match count:
    case 0n: prior
    case 1n++k:
      labeled(prefix,bins,area,cap,modulus,k,1n+holes,
        add_label(prefix,bins,area,cap,modulus,holes,True{},add_label(prefix,bins,area,cap,modulus,holes,False{},prior)))

def all_pairs(+prefix: +List<Bool>,+rows: Nat,+width: Nat,+cap: Nat,fixed: +List<Count.Fixed>) -> +List<BandPair>:
  +area = Join.area(rows,width)
  +bins = Assembly.assemble(rows,width,1n+area,fixed,Assembly.Seed{})
  labeled(prefix,bins,area,cap,Join.modulus(width),1n+Terms.max_holes(cap),0n,[])

# Guarantees: the exact weighted prefix sum is the length of the explicit list of upper and lower completion pairs.
# Why it matters: the count factors into physical choices and a pair budget without asking the native counter to enumerate complete boards.
law codec_roof_paired_prefix_length:
  for +prefix: +List<Bool>
  for +rows: Nat
  for +width: Nat
  for +cap: Nat
  for +fixed: +List<Count.Fixed>
  {List.length(&2,BandPair,all_pairs(prefix,rows,width,cap,fixed)) ==
    Layouts.layout_total(prefix,Assembly.assembled_model(rows,width,fixed),Join.area(rows,width),cap,Join.modulus(width),1n+Terms.max_holes(cap),0n,0n) : Nat}


# Guarantees: the completed native receipt has the paired prefix cardinality under the checked weighted-bin and native budget contracts.
# Why it matters: the production result can be connected to physical pairs without asking it to materialize any boards.
law codec_roof_paired_prefix_receipt:
  for ~mass: Digits.Number -> Nat
  for +prefix: +List<Bool>
  for +rows: Nat
  for +width: Nat
  for +cap: Nat
  for +fixed: +List<Count.Fixed>
  for +fuel: Nat
  for spectrum: Merge.Spectrum
  for -report: Merge.Report
  for weighted: Layouts.Agrees(~mass,prefix,Assembly.assembled_model(rows,width,fixed),Join.area(rows,width),cap,Join.modulus(width),spectrum)
  for native: Budget.Receipt(~mass,Assembly.assembled_model(rows,width,fixed),Join.area(rows,width),cap,Join.modulus(width),fuel,spectrum,report)
  Layouts.Receipt(~mass,List.length(&2,BandPair,all_pairs(prefix,rows,width,cap,fixed)),fuel,spectrum,report)
