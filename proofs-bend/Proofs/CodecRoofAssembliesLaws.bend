import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofMerge.bend as Merge
import ./Bits.bend as Bits
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofWeightedPolynomialLaws.bend as Join
import ../Tetris/CodecRoofCount.bend as Count
import ./BoardCodecLaws.bend as Tables
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofPhysicalRowLaws.bend as Row

# 195. Explicit lower-board assemblies by occupied-cell total

def BitRows() -> Data:
  +List<+List<Bool>>

def prefix(+bit: Bool,rows: BitRows()) -> BitRows():
  match rows:
    case Nil{}: []
    case Con{head,rest}: Con{Con{bit,head},prefix(bit,rest)}

def leaf(bit: Bool) -> BitRows():
  match bit:
    case False{}: []
    case True{}: Con{[],[]}

# Each branch extends a different bit prefix. An accepted leaf emits its row.
def words(n: Nat,table: Board.Table<n>) -> BitRows():
  match n table:
    case 0n Board.Table{_,accepts}: leaf(accepts)
    case 1n++k Board.Table{_,Board.Fork{zero,one}}:
      List.append(&2,+List<Bool>,prefix(False{},words(k,zero)),prefix(True{},words(k,one)))

# Guarantees: expanding a counted bit table into its accepted words yields exactly its recorded number of choices.
# Why it matters: actual row layouts can replace aggregate row weights in the reference enumeration.
law codec_roof_assembly_row_words_count:
  for +n: Nat
  for +table: Board.Table<n>
  for checked: Tables.Counted(n,table)
  {List.length(&2,+List<Bool>,words(n,table)) == Board.count(n,table) : Nat}

def same_word(a: +List<Bool>,b: +List<Bool>) -> Bool:
  match a b:
    case Nil{} Nil{}: True{}
    case Con{False{},left} Con{False{},right}: same_word(left,right)
    case Con{True{},left} Con{True{},right}: same_word(left,right)
    case _ _: False{}

def copies(+word: +List<Bool>,rows: BitRows()) -> Nat:
  match rows:
    case Nil{}: 0n
    case Con{head,rest}: Nat.add(Board.size(same_word(word,head)),copies(word,rest))

def bits(n: Nat,word: Word(n)) -> +List<Bool>:
  match n word:
    case 0n WNil{}: []
    case 1n+k WCon{head,rest}: Con{head,bits(k,rest)}

# Guarantees: each accepted row word appears exactly once and each rejected word appears zero times in the expanded table.
# Why it matters: counting materialized row lists counts distinct physical choices.
law codec_roof_assembly_row_word_copies:
  for +n: Nat
  for +table: Board.Table<n>
  for +word: Word(n)
  {copies(bits(n,word),words(n,table)) == Board.size(Board.accepted(n,table,word)) : Nat}

type Layout is Data:
  Ground{}
  RowLayout{word: +List<Bool>,before: Layout}

type Group is Data:
  Group{cells: Nat,rows: BitRows()}

def weight(group: Group) -> Count.Term:
  Group{cells,rows} = group
  Count.Term{cells,List.length(&2,+List<Bool>,rows)}

def weights(groups: +List<Group>) -> +List<Count.Term>:
  match groups:
    case Nil{}: []
    case Con{head,rest}: Con{weight(head),weights(rest)}

def eligible(accepts: Bool,rows: BitRows()) -> BitRows():
  match accepts:
    case False{}: []
    case True{}: rows

def group(+limit: Nat,+masks: +List<Row.Cell>,+picked: Nat) -> Group:
  +total = Nat.add(Row.forced_count(masks),picked)
  Group{total,eligible(Bool.and(Nat.is_lt(0n,total),Nat.is_lt(total,limit)),words(Row.width(masks),Row.table(masks,picked)))}

def row_groups(+limit: Nat,+masks: +List<Row.Cell>,spare: Nat,+picked: Nat,+prior: +List<Group>) -> +List<Group>:
  match spare:
    case 0n: Con{group(limit,masks,picked),prior}
    case 1n+k: row_groups(limit,masks,k,1n+picked,Con{group(limit,masks,picked),prior})

def options(+limit: Nat,+masks: +List<Row.Cell>) -> +List<Group>:
  row_groups(limit,masks,Row.free_count(masks),0n,[])

# Guarantees: the lists of actual rows have exactly the histogram weights at every population.
# Why it matters: no aggregate count is used to generate the physical row choices.
law codec_roof_assembly_row_groups_exact:
  for +limit: Nat
  for +masks: +List<Row.Cell>
  {weights(options(limit,masks)) == Row.factor(limit,masks) : +List<Count.Term>}

def attach(+row: +List<Bool>,layouts: +List<Layout>) -> +List<Layout>:
  match layouts:
    case Nil{}: []
    case Con{older,rest}: Con{RowLayout{row,older},attach(row,rest)}

def extend(options: BitRows(),+before: +List<Layout>) -> +List<Layout>:
  match options:
    case Nil{}: []
    case Con{row,rest}:
      List.append(&2,Layout,attach(row,before),extend(rest,before))

type Bins is Data:
  Seed{}
  Bins{layouts: +List<+List<Layout>>}

def at(index: Nat,lists: +List<+List<Layout>>) -> +List<Layout>:
  match index lists:
    case _ Nil{}: []
    case 0n Con{found,_}: found
    case 1n+k Con{_,rest}: at(k,rest)

def bucket(bins: Bins,index: Nat) -> +List<Layout>:
  match bins index:
    case Seed{} 0n: Con{Ground{},[]}
    case Seed{} 1n+k: []
    case Bins{lists} k: at(k,lists)

def pair_if(yes: Bool,rows: BitRows(),before: +List<Layout>) -> +List<Layout>:
  match yes:
    case False{}: []
    case True{}: extend(rows,before)

def finish_row(+wanted: Nat,+index: Nat,+before: +List<Layout>,groups: +List<Group>) -> +List<Layout>:
  match groups:
    case Nil{}: []
    case Con{Group{cells,rows},rest}:
      List.append(&2,Layout,pair_if(Nat.is_eq(Nat.add(index,cells),wanted),rows,before),
        finish_row(wanted,index,before,rest))

def combine(+wanted: Nat,left: Nat,+index: Nat,+before: Bins,+groups: +List<Group>) -> +List<Layout>:
  match left:
    case 0n: []
    case 1n+k:
      List.append(&2,Layout,finish_row(wanted,index,bucket(before,index),groups),
        combine(wanted,k,1n+index,before,groups))

def tabulate(+slots: Nat,left: Nat,+index: Nat,+before: Bins,+groups: +List<Group>) -> +List<+List<Layout>>:
  match left:
    case 0n: []
    case 1n+k: Con{combine(index,slots,0n,before,groups),tabulate(slots,k,1n+index,before,groups)}

def assemble(rows: Nat,+limit: Nat,+slots: Nat,+fixed: +List<Count.Fixed>,before: Bins) -> Bins:
  match rows:
    case 0n: before
    case 1n++k: assemble(k,limit,slots,fixed,Bins{tabulate(slots,slots,0n,before,options(limit,Row.constraints(k,fixed)))})

def lengths(lists: +List<+List<Layout>>) -> +List<Nat>:
  match lists:
    case Nil{}: []
    case Con{items,rest}: Con{List.length(&2,Layout,items),lengths(rest)}

def sizes(bins: Bins) -> Polynomial.Polynomial:
  match bins:
    case Seed{}: Polynomial.EmptyBand{}
    case Bins{lists}: Polynomial.Coefficients{lengths(lists)}

# Guarantees: every coefficient of the row polynomial counts the layouts in the corresponding explicit assembly bucket.
# Why it matters: this replaces grouped arithmetic by the Cartesian choices of actual physical rows from the empty band.
law codec_roof_assembly_coefficients_exact:
  for +rows: Nat
  for +limit: Nat
  for +slots: Nat
  for +fixed: +List<Count.Fixed>
  for +wanted: Nat
  {List.length(&2,Layout,bucket(assemble(rows,limit,slots,fixed,Seed{}),wanted)) ==
    Polynomial.coefficient(Row.product(rows,limit,slots,fixed,Polynomial.EmptyBand{}),wanted) : Nat}

def assembled_model(+rows: Nat,+width: Nat,+fixed: +List<Count.Fixed>) -> Polynomial.Polynomial:
  sizes(assemble(rows,width,1n+Join.area(rows,width),fixed,Seed{}))

# Guarantees: a completed production join uses the sizes of the explicit lower-board assembly buckets under the stated premises.
# Why it matters: the lower contribution to the receipt now has a reference implementation that builds actual layouts.
law codec_roof_join_assembly_buckets_exact:
  for ~mass: Digits.Number -> Nat
  for ~add: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for +rows: Nat
  for +width: Nat
  for +cap: Nat
  for +fixed: +List<Count.Fixed>
  for +spectrum: Merge.Spectrum
  for +fuel: Nat
  for +scope: {Nat.is_le(Packed.slot_depth(1n+Join.area(rows,width)),31n) == True{} : Bool}
  for +slots_fit: {Nat.is_le(1n+Join.area(rows,width),Bits.word_range(Packed.slot_depth(1n+Join.area(rows,width)))) == True{} : Bool}
  for +room: {Nat.is_le(Nat.mul(rows,width),Bits.word_range(Packed.slot_depth(1n+Join.area(rows,width)))) == True{} : Bool}
  for valid: Row.ValidRows(rows,fixed)
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Join.Joined(~mass,assembled_model(rows,width,fixed),Join.area(rows,width),cap,Join.modulus(width),fuel,spectrum,
    Merge.join_count(spectrum,Join.prepared(rows,width,cap,fixed),fuel))
