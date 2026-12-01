import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as NatProof
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBoardPairs.bend as PairsProof
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofLowerCarrierLaws.bend as Laws
import ./CodecRoofPhysicalRowLaws.bend as Row

def read_word(+width: Nat,+word: Word(width)) ->
  {Laws.read_word(width,Assembly.bits(width,word)) == word : Word(width)}:
  match width word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+bit,+rest}:
      Equal.cong(Word(k),Word(1n+k),tail => WCon{bit,tail},Laws.read_word(k,Assembly.bits(k,rest)),rest,read_word(k,rest))

def Laws.codec_roof_lower_carrier_restore(rows,width,grid):
  match rows grid:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+word,+tail}:
      +raw = Assembly.bits(width,word)
      +older = Laws.erase(k,width,tail)
      %Equal.sym(Word(width),Laws.read_word(width,raw),word,read_word(width,word)) :
        {Grid.Line{_,Laws.restore(k,width,older)} == Grid.Line{word,tail} : Grid.Grid(1n+k,width)}
      Equal.cong(Grid.Grid(k,width),Grid.Grid(1n+k,width),rest => Grid.Line{word,rest},
        Laws.restore(k,width,older),tail,Laws.codec_roof_lower_carrier_restore(k,width,tail))

def Laws.codec_roof_lower_carrier_erase(rows,width,raw,represented):
  (+grid,+same) = represented
  +encoded = Laws.erase(rows,width,grid)
  +before = Laws.restore(rows,width,raw)
  +after = Laws.restore(rows,width,encoded)
  +physical = Equal.cong(Assembly.Layout,Grid.Grid(rows,width),Laws.restore(rows,width),encoded,raw,same)
  +original = Laws.codec_roof_lower_carrier_restore(rows,width,grid)
  +recovered = Equal.trans(Grid.Grid(rows,width),before,after,grid,
    Equal.sym(Grid.Grid(rows,width),after,before,physical),original)
  Equal.trans(Assembly.Layout,Laws.erase(rows,width,before),encoded,raw,
    Equal.cong(Grid.Grid(rows,width),Assembly.Layout,Laws.erase(rows,width),before,grid,recovered),same)

def both(~E: Data,~T: Data,~P: @+env: E -> @+item: T -> Data,+env: E,items: +List<T>,+tail: +List<T>,
  left: Laws.All(~E,~T,~P,env,items),right: Laws.All(~E,~T,~P,env,tail)) ->
  Laws.All(~E,~T,~P,env,List.append(&2,T,items,tail)):
  match items:
    case Nil{}: right
    case Con{_,rest}:
      (head,later) = left
      (head,both(~E,~T,~P,env,rest,tail,later,right))

def Layouts(+size: Laws.Size,+raw: +List<Assembly.Layout>) -> Data:
  Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,size,raw)

def at(+rows: Nat,+width: Nat,items: +List<+List<Assembly.Layout>>,index: Nat,
  proof: Laws.All(~Laws.Size,~+List<Assembly.Layout>,~Layouts,Laws.Size{rows,width},items)) ->
  Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{rows,width},Assembly.at(index,items)):
  match items index:
    case Nil{} 0n: Unit{}
    case Nil{} 1n+k: Unit{}
    case Con{_,_} 0n:
      (head,_) = proof
      head
    case Con{_,rest} 1n+k:
      (_,tail) = proof
      at(rows,width,rest,k,tail)

def WordAt(+width: Nat,+raw: +List<Bool>) -> Data:
  Sigma<&2,&2,Word(width),word => {Assembly.bits(width,word) == raw : +List<Bool>}>

def prefix(+width: Nat,+bit: Bool,raw: Assembly.BitRows(),proof: Laws.All(~Nat,~+List<Bool>,~WordAt,width,raw)) ->
  Laws.All(~Nat,~+List<Bool>,~WordAt,1n+width,Assembly.prefix(bit,raw)):
  match raw:
    case Nil{}: Unit{}
    case Con{head,rest}:
      ((+word,same),tail) = proof
      ((WCon{bit,word},Equal.cong(+List<Bool>,+List<Bool>,bits => Con{bit,bits},Assembly.bits(width,word),head,same)),
        prefix(width,bit,rest,tail))

def leaf(accepted: Bool) -> Laws.All(~Nat,~+List<Bool>,~WordAt,0n,Assembly.leaf(accepted)):
  match accepted:
    case False{}: Unit{}
    case True{}: ((WNil{},{==}),Unit{})

def words(width: Nat,table: Board.Table<width>) ->
  Laws.All(~Nat,~+List<Bool>,~WordAt,width,Assembly.words(width,table)):
  match width table:
    case 0n Board.Table{_,accepted}: leaf(accepted)
    case 1n++k Board.Table{_,Board.Fork{+zero,+one}}:
      +left = Assembly.words(k,zero)
      +right = Assembly.words(k,one)
      both(~Nat,~+List<Bool>,~WordAt,1n+k,Assembly.prefix(False{},left),Assembly.prefix(True{},right),
        prefix(k,False{},left,words(k,zero)),prefix(k,True{},right,words(k,one)))

def eligible(+width: Nat,include: Bool,raw: Assembly.BitRows(),
  proof: Laws.All(~Nat,~+List<Bool>,~WordAt,width,raw)) ->
  Laws.All(~Nat,~+List<Bool>,~WordAt,width,Assembly.eligible(include,raw)):
  match include:
    case False{}: Unit{}
    case True{}: proof

def GroupAt(+width: Nat,+group: Assembly.Group) -> Data:
  Assembly.Group{_,raw} = group
  Laws.All(~Nat,~+List<Bool>,~WordAt,width,raw)

def group(+limit: Nat,+masks: +List<Row.Cell>,+picked: Nat) -> GroupAt(Row.width(masks),Assembly.group(limit,masks,picked)):
  +width = Row.width(masks)
  +total = Nat.add(Row.forced_count(masks),picked)
  +table = Row.table(masks,picked)
  eligible(width,Bool.and(Nat.is_lt(0n,total),Nat.is_lt(total,limit)),Assembly.words(width,table),words(width,table))

def groups(+limit: Nat,+masks: +List<Row.Cell>,spare: Nat,+picked: Nat,+prior: +List<Assembly.Group>,
  proof: Laws.All(~Nat,~Assembly.Group,~GroupAt,Row.width(masks),prior)) ->
  Laws.All(~Nat,~Assembly.Group,~GroupAt,Row.width(masks),Assembly.row_groups(limit,masks,spare,picked,prior)):
  match spare:
    case 0n: (group(limit,masks,picked),proof)
    case 1n+k: groups(limit,masks,k,1n+picked,Con{Assembly.group(limit,masks,picked),prior},(group(limit,masks,picked),proof))

def cons_grid(+rows: Nat,+width: Nat,+raw: +List<Bool>,+head: Assembly.Layout,
  word: WordAt(width,raw),known: Laws.Represented(rows,width,head)) -> Laws.Represented(1n+rows,width,Assembly.RowLayout{raw,head}):
  (+bits,exact) = word
  (+grid,same) = known
  +visible = Assembly.bits(width,bits)
  +hidden = Laws.erase(rows,width,grid)
  +agree = Equal.cong(+List<Bool>,Assembly.Layout,part => Assembly.RowLayout{part,hidden},visible,raw,exact)
  +back = Equal.cong(Assembly.Layout,Assembly.Layout,part => Assembly.RowLayout{raw,part},hidden,head,same)
  (Grid.Line{bits,grid},Equal.trans(Assembly.Layout,Assembly.RowLayout{visible,hidden},
    Assembly.RowLayout{raw,hidden},Assembly.RowLayout{raw,head},agree,back))

def attach(+rows: Nat,+width: Nat,+raw: +List<Bool>,older: +List<Assembly.Layout>,
  +word: WordAt(width,raw),proof: Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{rows,width},older)) ->
  Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{1n+rows,width},Assembly.attach(raw,older)):
  match older:
    case Nil{}: Unit{}
    case Con{head,rest}:
      (known,tail) = proof
      (cons_grid(rows,width,raw,head,word,known),attach(rows,width,raw,rest,word,tail))

def extend(+rows: Nat,+width: Nat,raw: Assembly.BitRows(),+older: +List<Assembly.Layout>,
  seen: Laws.All(~Nat,~+List<Bool>,~WordAt,width,raw),+known: Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{rows,width},older)) ->
  Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{1n+rows,width},Assembly.extend(raw,older)):
  match raw:
    case Nil{}: Unit{}
    case Con{+head,+rest}:
      (word,tail) = seen
      both(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{1n+rows,width},Assembly.attach(head,older),Assembly.extend(rest,older),
        attach(rows,width,head,older,word,known),extend(rows,width,rest,older,tail,known))

def keep(+rows: Nat,+width: Nat,include: Bool,+raw: Assembly.BitRows(),+older: +List<Assembly.Layout>,
  seen: Laws.All(~Nat,~+List<Bool>,~WordAt,width,raw),known: Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{rows,width},older)) ->
  Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{1n+rows,width},Assembly.pair_if(include,raw,older)):
  match include:
    case False{}: Unit{}
    case True{}: extend(rows,width,raw,older,seen,known)

def finish(+rows: Nat,+width: Nat,+wanted: Nat,+index: Nat,+older: +List<Assembly.Layout>,options: +List<Assembly.Group>,
  seen: Laws.All(~Nat,~Assembly.Group,~GroupAt,width,options),+known: Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{rows,width},older)) ->
  Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{1n+rows,width},Assembly.finish_row(wanted,index,older,options)):
  match options:
    case Nil{}: Unit{}
    case Con{Assembly.Group{cells,+raw},+rest}:
      (words,tail) = seen
      +same = Nat.is_eq(Nat.add(index,cells),wanted)
      both(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{1n+rows,width},Assembly.pair_if(same,raw,older),Assembly.finish_row(wanted,index,older,rest),
        keep(rows,width,same,raw,older,words,known),finish(rows,width,wanted,index,older,rest,tail,known))

def Buckets(+rows: Nat,+width: Nat,bins: Assembly.Bins) -> Data:
  match bins:
    case Assembly.Seed{}: {rows == 0n : Nat}
    case Assembly.Bins{items}: Laws.All(~Laws.Size,~+List<Assembly.Layout>,~Layouts,Laws.Size{rows,width},items)

def bucket(+rows: Nat,+width: Nat,bins: Assembly.Bins,index: Nat,proof: Buckets(rows,width,bins)) ->
  Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{rows,width},Assembly.bucket(bins,index)):
  match bins index:
    case Assembly.Seed{} 0n:
      %Equal.sym(Nat,rows,0n,proof) : Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{_,width},Con{Assembly.Ground{},[]})
      ((Unit{},{==}),Unit{})
    case Assembly.Seed{} 1n+k: Unit{}
    case Assembly.Bins{items} n: at(rows,width,items,n,proof)

def combine(+rows: Nat,+width: Nat,+wanted: Nat,left: Nat,+index: Nat,+before: Assembly.Bins,+options: +List<Assembly.Group>,
  +seen: Laws.All(~Nat,~Assembly.Group,~GroupAt,width,options),+known: Buckets(rows,width,before)) ->
  Laws.All(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{1n+rows,width},Assembly.combine(wanted,left,index,before,options)):
  match left:
    case 0n: Unit{}
    case 1n++k:
      +older = Assembly.bucket(before,index)
      both(~Laws.Size,~Assembly.Layout,~Laws.rectangle,Laws.Size{1n+rows,width},Assembly.finish_row(wanted,index,older,options),
        Assembly.combine(wanted,k,1n+index,before,options),
        finish(rows,width,wanted,index,older,options,seen,bucket(rows,width,before,index,known)),
        combine(rows,width,wanted,k,1n+index,before,options,seen,known))

def table(+rows: Nat,+width: Nat,+slots: Nat,left: Nat,+index: Nat,+before: Assembly.Bins,+options: +List<Assembly.Group>,
  +seen: Laws.All(~Nat,~Assembly.Group,~GroupAt,width,options),+known: Buckets(rows,width,before)) ->
  Buckets(1n+rows,width,Assembly.Bins{Assembly.tabulate(slots,left,index,before,options)}):
  match left:
    case 0n: Unit{}
    case 1n+k: (combine(rows,width,index,slots,0n,before,options,seen,known),table(rows,width,slots,k,1n+index,before,options,seen,known))

def mask_width(+row: Nat,fixed: +List<Count.Fixed>) ->
  {Row.width(Row.constraints(row,fixed)) == List.length(&2,Count.Fixed,fixed) : Nat}:
  match fixed:
    case Nil{}: {==}
    case Con{Count.Fixed{_,_},rest}:
      Equal.cong(Nat,Nat,n => 1n+n,Row.width(Row.constraints(row,rest)),List.length(&2,Count.Fixed,rest),mask_width(row,rest))

def options(+limit: Nat,+row: Nat,+fixed: +List<Count.Fixed>) ->
  Laws.All(~Nat,~Assembly.Group,~GroupAt,List.length(&2,Count.Fixed,fixed),Assembly.options(limit,Row.constraints(row,fixed))):
  +masks = Row.constraints(row,fixed)
  %mask_width(row,fixed) : Laws.All(~Nat,~Assembly.Group,~GroupAt,_,Assembly.options(limit,masks))
  groups(limit,masks,Row.free_count(masks),0n,[],Unit{})

def sweep(rows: Nat,+done: Nat,+limit: Nat,+slots: Nat,+fixed: +List<Count.Fixed>,+before: Assembly.Bins,
  known: Buckets(done,List.length(&2,Count.Fixed,fixed),before)) ->
  Buckets(Nat.add(rows,done),List.length(&2,Count.Fixed,fixed),Assembly.assemble(rows,limit,slots,fixed,before)):
  match rows:
    case 0n: known
    case 1n++k:
      +width = List.length(&2,Count.Fixed,fixed)
      +masks = Row.constraints(k,fixed)
      +choices = Assembly.options(limit,masks)
      +next : Assembly.Bins = Assembly.Bins{Assembly.tabulate(slots,slots,0n,before,choices)}
      %NatProof.add_succ(k,done) :
        Buckets(_,width,Assembly.assemble(k,limit,slots,fixed,next))
      sweep(k,1n+done,limit,slots,fixed,next,table(done,width,slots,slots,0n,before,choices,options(limit,k,fixed),known))

def assembled(+rows: Nat,+limit: Nat,+slots: Nat,+fixed: +List<Count.Fixed>) ->
  Buckets(rows,List.length(&2,Count.Fixed,fixed),Assembly.assemble(rows,limit,slots,fixed,Assembly.Seed{})):
  %NatProof.add_zero(rows) : Buckets(_,List.length(&2,Count.Fixed,fixed),Assembly.assemble(rows,limit,slots,fixed,Assembly.Seed{}))
  sweep(rows,0n,limit,slots,fixed,Assembly.Seed{},{==})

def Laws.codec_roof_lower_bucket_carrier(rows,limit,slots,fixed,index):
  +width = List.length(&2,Count.Fixed,fixed)
  +bins = Assembly.assemble(rows,limit,slots,fixed,Assembly.Seed{})
  bucket(rows,width,bins,index,assembled(rows,limit,slots,fixed))

def Known(size: Laws.Size,bins: Assembly.Bins) -> Data:
  Laws.Size{rows,width} = size
  Buckets(rows,width,bins)

def at_size(size: Laws.Size,+bins: Assembly.Bins,index: Nat,known: Known(size,bins)) ->
  Layouts(size,Assembly.bucket(bins,index)):
  Laws.Size{rows,width} = size
  bucket(rows,width,bins,index,known)

def filter_bucket(+size: Laws.Size,keep: Bool,+items: +List<Assembly.Layout>,proof: Layouts(size,items)) ->
  Layouts(size,Pairs.include(keep,items)):
  match keep:
    case False{}: Unit{}
    case True{}: proof

def budget_buckets(+size: Laws.Size,+bins: Assembly.Bins,+area: Nat,left: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat,
  +known: Known(size,bins)) -> Layouts(size,Pairs.lower(bins,area,left,index,holes,cells,cap,modulus)):
  match left:
    case 0n: filter_bucket(size,Budget.accepts(area,holes,index,cells,cap,modulus),Assembly.bucket(bins,index),at_size(size,bins,index,known))
    case 1n++k:
      +ok = Budget.accepts(area,holes,index,cells,cap,modulus)
      +items = Assembly.bucket(bins,index)
      both(~Laws.Size,~Assembly.Layout,~Laws.rectangle,size,Pairs.include(ok,items),Pairs.lower(bins,area,k,1n+index,holes,cells,cap,modulus),
        filter_bucket(size,ok,items,at_size(size,bins,index,known)),budget_buckets(size,bins,area,k,1n+index,holes,cells,cap,modulus,known))
