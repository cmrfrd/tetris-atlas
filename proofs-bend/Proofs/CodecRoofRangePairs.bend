import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Query
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBoardPairs.bend as PairProof
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofDot.bend as Dot
import ./CodecRoofLayoutWeightLaws.bend as Layouts
import ./CodecRoofRangePairsLaws.bend as Laws
import ./CodecRoofRangeReadoutLaws.bend as Readout
import ./CodecRoofRangeReadout.bend as ReadoutProof
import ./CodecRoofRangeWordsLaws.bend as UpperRange
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecWide.bend as Wide
import ./CodecRoofWeightedPolynomialLaws.bend as Join

def append_total(+column: Nat,+limit: Nat,first: +List<Pairs.BandPair>,+rest: +List<Pairs.BandPair>) ->
  {Laws.total(column,limit,List.append(&2,Pairs.BandPair,first,rest)) ==
    Nat.add(Laws.total(column,limit,first),Laws.total(column,limit,rest)) : Nat}:
  match first:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +item = Codec.size(Laws.admits(column,limit,head))
      +left = Laws.total(column,limit,tail)
      +right = Laws.total(column,limit,rest)
      +before = Laws.total(column,limit,List.append(&2,Pairs.BandPair,tail,rest))
      Equal.trans(Nat,Nat.add(item,before),Nat.add(item,Nat.add(left,right)),Nat.add(Nat.add(item,left),right),
        Equal.cong(Nat,Nat,Nat.add(item),before,Nat.add(left,right),append_total(column,limit,tail,rest)),
        Equal.sym(Nat,Nat.add(Nat.add(item,left),right),Nat.add(item,Nat.add(left,right)),A.add_assoc(item,left,right)))

def times_zero(n: Nat) -> {0n == Nat.mul(n,0n) : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: times_zero(k)

def times_one(n: Nat) -> {Nat.mul(n,1n) == n : Nat}:
  match n:
    case 0n: {==}
    case 1n++k: Equal.cong(Nat,Nat,x => 1n+x,Nat.mul(k,1n),k,times_one(k))

def attach_total(+column: Nat,+limit: Nat,+upper: Words.Layout(),lower: +List<Assembly.Layout>) ->
  {Laws.total(column,limit,Pairs.attach(upper,lower)) ==
    Nat.mul(Codec.size(UpperRange.admits(column,limit,upper)),List.length(&2,Assembly.Layout,lower)) : Nat}:
  match lower:
    case Nil{}: times_zero(Codec.size(UpperRange.admits(column,limit,upper)))
    case Con{_,+tail}:
      +hit = Codec.size(UpperRange.admits(column,limit,upper))
      +before = Laws.total(column,limit,Pairs.attach(upper,tail))
      +size = List.length(&2,Assembly.Layout,tail)
      +expected = Nat.mul(hit,size)
      Equal.trans(Nat,Nat.add(hit,before),Nat.add(hit,expected),Nat.mul(hit,1n+size),
        Equal.cong(Nat,Nat,Nat.add(hit),before,expected,attach_total(column,limit,upper,tail)),
        Equal.trans(Nat,Nat.add(hit,expected),Nat.add(Nat.mul(hit,1n),expected),Nat.mul(hit,1n+size),
          Equal.cong(Nat,Nat,n => Nat.add(n,expected),hit,Nat.mul(hit,1n),Equal.sym(Nat,Nat.mul(hit,1n),hit,times_one(hit))),
          Equal.sym(Nat,Nat.mul(hit,1n+size),Nat.add(Nat.mul(hit,1n),expected),Wide.mul_right_sum(hit,1n,size))))

def count_kept(keep: Bool,+head: Words.Layout(),+tail: +List<Words.Layout()>) ->
  {List.length(&2,Words.Layout(),List.filter.put(Words.Layout(),head,tail,keep)) ==
    Nat.add(Codec.size(keep),List.length(&2,Words.Layout(),tail)) : Nat}:
  match keep:
    case False{}: {==}
    case True{}: {==}

def cross_total(+column: Nat,+limit: Nat,upper: +List<Words.Layout()>,+lower: +List<Assembly.Layout>) ->
  {Laws.total(column,limit,Pairs.cross(upper,lower)) ==
    Nat.mul(List.length(&2,Words.Layout(),UpperRange.select(column,limit,upper)),List.length(&2,Assembly.Layout,lower)) : Nat}:
  match upper:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +first = Pairs.attach(head,lower)
      +later = Pairs.cross(tail,lower)
      +lo = Laws.total(column,limit,first)
      +hi = Laws.total(column,limit,later)
      +test = UpperRange.admits(column,limit,head)
      +kept = UpperRange.select(column,limit,tail)
      +x = Codec.size(test)
      +y = List.length(&2,Words.Layout(),kept)
      +n = List.length(&2,Assembly.Layout,lower)
      +count = List.length(&2,Words.Layout(),UpperRange.select(column,limit,upper))
      Equal.trans(Nat,Laws.total(column,limit,List.append(&2,Pairs.BandPair,first,later)),Nat.add(lo,hi),Nat.mul(count,n),
        append_total(column,limit,first,later),
        Equal.trans(Nat,Nat.add(lo,hi),Nat.add(Nat.mul(x,n),Nat.mul(y,n)),Nat.mul(count,n),
          Query.sum_exact(lo,hi,Nat.mul(x,n),Nat.mul(y,n),attach_total(column,limit,head,lower),cross_total(column,limit,tail,lower)),
          Equal.trans(Nat,Nat.add(Nat.mul(x,n),Nat.mul(y,n)),Nat.mul(Nat.add(x,y),n),Nat.mul(count,n),
            Equal.sym(Nat,Nat.mul(Nat.add(x,y),n),Nat.add(Nat.mul(x,n),Nat.mul(y,n)),Wide.mul_left_sum(x,y,n)),
            Equal.cong(Nat,Nat,k => Nat.mul(k,n),Nat.add(x,y),count,
              Equal.sym(Nat,count,Nat.add(x,y),count_kept(test,head,kept))))))

def label_total(+prefix: +List<Bool>,+bins: Assembly.Bins,+cap: Nat,+column: Nat,+limit: Nat,+holes: Nat,+odd: Bool) ->
  {Laws.total(column,limit,Pairs.label(prefix,bins,120n,cap,2n,holes,odd)) ==
    Nat.mul(Readout.count(Laws.scan(prefix,cap,column,limit,bins,Frontier.compile()),holes,odd),
      Readout.lower(Laws.scan(prefix,cap,column,limit,bins,Frontier.compile()),holes,odd)) : Nat}:
  +upper = Layouts.layouts(prefix,cap,holes,odd)
  +lower = Pairs.lower(bins,120n,120n,0n,holes,Terms.parity(odd),cap,2n)
  +size = List.length(&2,Assembly.Layout,lower)
  +chosen = List.length(&2,Words.Layout(),UpperRange.select(column,limit,upper))
  +scan = Laws.scan(prefix,cap,column,limit,bins,Frontier.compile())
  +weight = Readout.lower(scan,holes,odd)
  Equal.trans(Nat,Laws.total(column,limit,Pairs.cross(upper,lower)),Nat.mul(chosen,size),Nat.mul(Readout.count(scan,holes,odd),weight),
    cross_total(column,limit,upper,lower),
    Equal.cong(Nat,Nat,n => Nat.mul(chosen,n),size,weight,PairProof.lower_length(bins,120n,120n,0n,holes,Terms.parity(odd),cap,2n)))

def add_label_total(+prefix: +List<Bool>,+bins: Assembly.Bins,+cap: Nat,+column: Nat,+limit: Nat,+holes: Nat,+odd: Bool,
  +prior: +List<Pairs.BandPair>) ->
  {Laws.total(column,limit,Pairs.add_label(prefix,bins,120n,cap,2n,holes,odd,prior)) ==
    Nat.add(Nat.mul(Readout.count(Laws.scan(prefix,cap,column,limit,bins,Frontier.compile()),holes,odd),
      Readout.lower(Laws.scan(prefix,cap,column,limit,bins,Frontier.compile()),holes,odd)),Laws.total(column,limit,prior)) : Nat}:
  +label = Pairs.label(prefix,bins,120n,cap,2n,holes,odd)
  +scan = Laws.scan(prefix,cap,column,limit,bins,Frontier.compile())
  +amount = Laws.total(column,limit,label)
  +later = Laws.total(column,limit,prior)
  +term = Nat.mul(Readout.count(scan,holes,odd),Readout.lower(scan,holes,odd))
  Equal.trans(Nat,Laws.total(column,limit,List.append(&2,Pairs.BandPair,label,prior)),Nat.add(amount,later),Nat.add(term,later),
    append_total(column,limit,label,prior),
    Equal.cong(Nat,Nat,n => Nat.add(n,later),amount,term,label_total(prefix,bins,cap,column,limit,holes,odd)))

def labels_total(+prefix: +List<Bool>,+bins: Assembly.Bins,+cap: Nat,+column: Nat,+limit: Nat,
  remaining: Nat,+holes: Nat,+prior: +List<Pairs.BandPair>) ->
  {Laws.total(column,limit,Pairs.labeled(prefix,bins,120n,cap,2n,remaining,holes,prior)) ==
    Dot.readout(~Readout.FilteredScan,~Readout.count,~Readout.lower,Laws.scan(prefix,cap,column,limit,bins,Frontier.compile()),
      remaining,holes,Laws.total(column,limit,prior)) : Nat}:
  match remaining:
    case 0n: {==}
    case 1n++k:
      +scan = Laws.scan(prefix,cap,column,limit,bins,Frontier.compile())
      +even = Pairs.add_label(prefix,bins,120n,cap,2n,holes,False{},prior)
      +both = Pairs.add_label(prefix,bins,120n,cap,2n,holes,True{},even)
      +even_term = Nat.mul(Readout.count(scan,holes,False{}),Readout.lower(scan,holes,False{}))
      +odd_term = Nat.mul(Readout.count(scan,holes,True{}),Readout.lower(scan,holes,True{}))
      +even_count = Laws.total(column,limit,even)
      +both_count = Laws.total(column,limit,both)
      +start = Laws.total(column,limit,prior)
      +target = Nat.add(odd_term,Nat.add(even_term,start))
      +current = Dot.readout(~Readout.FilteredScan,~Readout.count,~Readout.lower,scan,k,1n+holes,both_count)
      +next = Dot.readout(~Readout.FilteredScan,~Readout.count,~Readout.lower,scan,k,1n+holes,target)
      +same = Equal.trans(Nat,both_count,Nat.add(odd_term,even_count),target,add_label_total(prefix,bins,cap,column,limit,holes,True{},even),
        Equal.cong(Nat,Nat,Nat.add(odd_term),even_count,Nat.add(even_term,start),add_label_total(prefix,bins,cap,column,limit,holes,False{},prior)))
      Equal.trans(Nat,Laws.total(column,limit,Pairs.labeled(prefix,bins,120n,cap,2n,k,1n+holes,both)),current,next,
        labels_total(prefix,bins,cap,column,limit,k,1n+holes,both),
        Equal.cong(Nat,Nat,prior => Dot.readout(~Readout.FilteredScan,~Readout.count,~Readout.lower,scan,k,1n+holes,prior),both_count,target,same))

def root_sum(+scan: Readout.FilteredScan,+size: Nat) ->
  {Dot.readout(~Readout.FilteredScan,~Readout.count,~Readout.lower,scan,size,0n,0n) == Readout.sum(scan,size) : Nat}:
  +n = Nat.add(size,0n)
  Equal.trans(Nat,Dot.readout(~Readout.FilteredScan,~Readout.count,~Readout.lower,scan,size,0n,0n),Readout.sum(scan,n),Readout.sum(scan,size),
    Dot.readout_exact(~Readout.FilteredScan,~Readout.count,~Readout.lower,scan,size,0n,0n,{==}),
    Equal.cong(Nat,Nat,Readout.sum(scan),n,size,A.add_zero(size)))

def labels_shape(+prefix: +List<Bool>,+rows: Nat,+width: Nat,+cap: Nat,+fixed: +List<Count.Fixed>) ->
  {Pairs.labeled(prefix,Assembly.assemble(rows,width,1n+Join.area(rows,width),fixed,Assembly.Seed{}),
      Join.area(rows,width),cap,Join.modulus(width),1n+Terms.max_holes(cap),0n,[]) ==
    Pairs.all_pairs(prefix,rows,width,cap,fixed) : +List<Pairs.BandPair>}:
  {==}

def model_shape(+prefix: +List<Bool>,+cap: Nat,+column: Nat,+limit: Nat) ->
  {Readout.sum(Laws.scan(prefix,cap,column,limit,Assembly.assemble(12n,10n,121n,Upper.masks(10n,prefix),Assembly.Seed{}),Frontier.compile()),
    1n+Terms.max_holes(cap)) == Laws.model(prefix,cap,column,limit) : Nat}:
  {==}

def Laws.codec_roof_range_pairs_exact(prefix,cap,column,limit):
  +bins = Assembly.assemble(12n,10n,121n,Upper.masks(10n,prefix),Assembly.Seed{})
  +size : Nat = 1n+Terms.max_holes(cap)
  +scan = Laws.scan(prefix,cap,column,limit,bins,Frontier.compile())
  %labels_shape(prefix,12n,10n,cap,Upper.masks(10n,prefix)) :
    {Laws.total(column,limit,_) == Laws.model(prefix,cap,column,limit) : Nat}
  %model_shape(prefix,cap,column,limit) :
    {Laws.total(column,limit,Pairs.labeled(prefix,
        Assembly.assemble(12n,10n,1n+Join.area(12n,10n),Upper.masks(10n,prefix),Assembly.Seed{}),
        Join.area(12n,10n),cap,Join.modulus(10n),1n+Terms.max_holes(cap),0n,[])) == _ : Nat}
  Equal.trans(Nat,Laws.total(column,limit,Pairs.labeled(prefix,bins,120n,cap,2n,size,0n,[])),
    Dot.readout(~Readout.FilteredScan,~Readout.count,~Readout.lower,scan,size,0n,0n),Readout.sum(scan,size),
    labels_total(prefix,bins,cap,column,limit,size,0n,[]),root_sum(scan,size))
