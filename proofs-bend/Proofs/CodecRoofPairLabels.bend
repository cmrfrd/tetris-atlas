import Base
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Query
import ./CodecRoofAssemblyChoices.bend as Choice
import ./CodecRoofBoardPairs.bend as PairProof
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofPairLabelsLaws.bend as Laws
import ./CodecRoofTermSelect.bend as Terms

def step(same: Bool,odd: Bool,+mass: Nat,+prior: Nat) ->
  {Nat.add(Bool.pick(Nat,Bool.and(same,Bool.not(Bool.xor(True{},odd))),mass,0n),
    Nat.add(Bool.pick(Nat,Bool.and(same,Bool.not(Bool.xor(False{},odd))),mass,0n),prior)) ==
    Nat.add(Bool.pick(Nat,same,mass,0n),prior) : Nat}:
  match same odd:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def sum(+wanted: Nat,+amount: Nat,count: Nat,+start: Nat,+prior: Nat) -> Nat:
  match count:
    case 0n: prior
    case 1n++k: sum(wanted,amount,k,1n+start,Nat.add(Bool.pick(Nat,Nat.is_eq(wanted,start),amount,0n),prior))

def prepend_both(+scan: Laws.PairScan,+holes: Nat,prior: +List<Pairs.BandPair>) -> +List<Pairs.BandPair>:
  List.append(&2,Pairs.BandPair,Laws.at(scan,holes,True{}),List.append(&2,Pairs.BandPair,Laws.at(scan,holes,False{}),prior))

def step_copies(+scan: Laws.PairScan,+target: Pairs.BandPair,+wanted: Nat,+parity: Bool,+amount: Nat,
  +holes: Nat,+prior: +List<Pairs.BandPair>,
  even_exact: Laws.At(scan,target,Laws.LabelWeight{wanted,parity,amount},holes,False{}),
  odd_exact: Laws.At(scan,target,Laws.LabelWeight{wanted,parity,amount},holes,True{})) ->
  {Pairs.copies(target,prepend_both(scan,holes,prior)) ==
    Nat.add(Bool.pick(Nat,Nat.is_eq(wanted,holes),amount,0n),Pairs.copies(target,prior)) : Nat}:
  +even = Laws.at(scan,holes,False{})
  +odd = Laws.at(scan,holes,True{})
  +rest = List.append(&2,Pairs.BandPair,even,prior)
  +after = Pairs.copies(target,prior)
  +a = Pairs.copies(target,even)
  +b = Pairs.copies(target,odd)
  +more = Pairs.copies(target,rest)
  +p = Laws.pick(holes,False{},Laws.LabelWeight{wanted,parity,amount})
  +q = Laws.pick(holes,True{},Laws.LabelWeight{wanted,parity,amount})
  +next = Nat.add(Bool.pick(Nat,Nat.is_eq(wanted,holes),amount,0n),after)
  +tail = Equal.trans(Nat,more,Nat.add(a,after),Nat.add(p,after),PairProof.append_copies(target,even,prior),
    Equal.cong(Nat,Nat,n => Nat.add(n,after),a,p,even_exact))
  Equal.trans(Nat,Pairs.copies(target,prepend_both(scan,holes,prior)),Nat.add(b,more),next,
    PairProof.append_copies(target,odd,rest),
    Equal.trans(Nat,Nat.add(b,more),Nat.add(q,Nat.add(p,after)),next,Query.sum_exact(b,more,q,Nat.add(p,after),odd_exact,tail),
      step(Nat.is_eq(wanted,holes),parity,amount,after)))

def collect_empty(scan: Laws.PairScan,start: Nat,prior: +List<Pairs.BandPair>) ->
  {Laws.collect(scan,0n,start,prior) == prior : +List<Pairs.BandPair>}:
  match scan:
    case Laws.PairScan{_,_,_,_,_}: {==}

def next_collect(+source: Laws.PairScan,+k: Nat,+start: Nat,+prior: +List<Pairs.BandPair>) ->
  {Laws.collect(source,1n+k,start,prior) == Laws.collect(source,k,1n+start,prepend_both(source,start,prior)) : +List<Pairs.BandPair>}:
  match source:
    case Laws.PairScan{_,_,_,_,_}: {==}

def scanned(+scan: Laws.PairScan,+target: Pairs.BandPair,+wanted: Nat,+parity: Bool,+amount: Nat,
  count: Nat,+start: Nat,+prior: +List<Pairs.BandPair>,proof: Laws.Exact(scan,target,Laws.LabelWeight{wanted,parity,amount},count,start)) ->
  {Pairs.copies(target,Laws.collect(scan,count,start,prior)) == sum(wanted,amount,count,start,Pairs.copies(target,prior)) : Nat}:
  match count:
    case 0n:
      Equal.cong(+List<Pairs.BandPair>,Nat,Pairs.copies(target),Laws.collect(scan,0n,start,prior),prior,collect_empty(scan,start,prior))
    case 1n++k:
      (even,(odd,rest)) = proof
      +more = prepend_both(scan,start,prior)
      +from = Laws.collect(scan,1n+k,start,prior)
      +later = Laws.collect(scan,k,1n+start,more)
      +pop = Pairs.copies(target,prior)
      +after = Pairs.copies(target,more)
      +expected = Nat.add(Bool.pick(Nat,Nat.is_eq(wanted,start),amount,0n),pop)
      Equal.trans(Nat,Pairs.copies(target,from),Pairs.copies(target,later),sum(wanted,amount,k,1n+start,expected),
        Equal.cong(+List<Pairs.BandPair>,Nat,Pairs.copies(target),from,later,next_collect(scan,k,start,prior)),
        Equal.trans(Nat,Pairs.copies(target,later),sum(wanted,amount,k,1n+start,after),sum(wanted,amount,k,1n+start,expected),
          scanned(scan,target,wanted,parity,amount,k,1n+start,more,rest),
          Equal.cong(Nat,Nat,n => sum(wanted,amount,k,1n+start,n),after,expected,step_copies(scan,target,wanted,parity,amount,start,prior,even,odd))))

def skip(+wanted: Nat,+start: Nat,+amount: Nat,+prior: Nat,apart: {Nat.is_eq(wanted,start) == False{} : Bool}) ->
  {Nat.add(Bool.pick(Nat,Nat.is_eq(wanted,start),amount,0n),prior) == prior : Nat}:
  Equal.cong(Bool,Nat,x => Nat.add(Bool.pick(Nat,x,amount,0n),prior),Nat.is_eq(wanted,start),False{},apart)

def after(+wanted: Nat,+amount: Nat,count: Nat,+start: Nat,+prior: Nat,+beyond: {Nat.is_lt(wanted,start) == True{} : Bool}) ->
  {sum(wanted,amount,count,start,prior) == prior : Nat}:
  match count:
    case 0n: {==}
    case 1n++k:
      +acc = Nat.add(Bool.pick(Nat,Nat.is_eq(wanted,start),amount,0n),prior)
      Equal.trans(Nat,sum(wanted,amount,k,1n+start,acc),acc,prior,after(wanted,amount,k,1n+start,acc,Choice.lt_step(wanted,start,beyond)),
        skip(wanted,start,amount,prior,Choice.forward_miss(wanted,start,beyond)))

def successor_lt(+a: Nat,+b: Nat,proof: {Nat.is_le(1n+a,b) == True{} : Bool}) -> {Nat.is_lt(a,b) == True{} : Bool}:
  match a b:
    case 0n 0n: proof
    case 0n 1n+k: {==}
    case 1n+k 0n: proof
    case 1n+k 1n+j: successor_lt(k,j,proof)

def before(+wanted: Nat,+amount: Nat,count: Nat,+start: Nat,+prior: Nat,+beyond: {Nat.is_le(Nat.add(count,start),wanted) == True{} : Bool}) ->
  {sum(wanted,amount,count,start,prior) == prior : Nat}:
  match count:
    case 0n: {==}
    case 1n++k:
      +upper = Nat.add(k,start)
      +edge = A.add_right(0n,k,start,A.zero_le(k))
      +strict = successor_lt(start,wanted,A.le_trans(1n+start,1n+upper,wanted,edge,beyond))
      +apart = Choice.reverse_miss(start,wanted,strict)
      +next = A.le_left(1n+upper,Nat.add(k,1n+start),wanted,Equal.sym(Nat,Nat.add(k,1n+start),1n+upper,A.add_succ(k,start)),beyond)
      +acc = Nat.add(Bool.pick(Nat,Nat.is_eq(wanted,start),amount,0n),prior)
      Equal.trans(Nat,sum(wanted,amount,k,1n+start,acc),acc,prior,before(wanted,amount,k,1n+start,acc,next),skip(wanted,start,amount,prior,apart))

def found(offset: Nat,+remain: Nat,+start: Nat,+wanted: Nat,+amount: Nat,+prior: Nat,
  +position: {Nat.add(offset,start) == wanted : Nat}) ->
  {sum(wanted,amount,1n+Nat.add(offset,remain),start,prior) == Nat.add(amount,prior) : Nat}:
  match offset:
    case 0n:
      +acc = Nat.add(Bool.pick(Nat,Nat.is_eq(wanted,start),amount,0n),prior)
      +later = Equal.trans(Bool,Nat.is_lt(wanted,1n+start),Nat.is_lt(start,1n+start),True{},
        Equal.cong(Nat,Bool,v => Nat.is_lt(v,1n+start),wanted,start,Equal.sym(Nat,start,wanted,position)),Choice.lt_next(start))
      +same = Equal.trans(Bool,Nat.is_eq(wanted,start),Nat.is_eq(wanted,wanted),True{},
        Equal.cong(Nat,Bool,v => Nat.is_eq(wanted,v),start,wanted,position),Terms.eq_refl(wanted))
      Equal.trans(Nat,sum(wanted,amount,remain,1n+start,acc),acc,Nat.add(amount,prior),after(wanted,amount,remain,1n+start,acc,later),
        Equal.cong(Bool,Nat,b => Nat.add(Bool.pick(Nat,b,amount,0n),prior),Nat.is_eq(wanted,start),True{},same))
    case 1n++k:
      +upper = Nat.add(k,start)
      +strict = Equal.trans(Bool,Nat.is_lt(start,wanted),Nat.is_lt(start,1n+upper),True{},
        Equal.cong(Nat,Bool,v => Nat.is_lt(start,v),wanted,1n+upper,Equal.sym(Nat,1n+upper,wanted,position)),
        A.le_lt(start,upper,A.add_right(0n,k,start,A.zero_le(k))))
      +at = Equal.trans(Nat,Nat.add(k,1n+start),1n+upper,wanted,A.add_succ(k,start),position)
      +acc = Nat.add(Bool.pick(Nat,Nat.is_eq(wanted,start),amount,0n),prior)
      Equal.trans(Nat,sum(wanted,amount,1n+Nat.add(k,remain),1n+start,acc),Nat.add(amount,acc),Nat.add(amount,prior),
        found(k,remain,1n+start,wanted,amount,acc,at),
        Equal.cong(Nat,Nat,n => Nat.add(amount,n),acc,prior,skip(wanted,start,amount,prior,Choice.reverse_miss(start,wanted,strict))))

def no_le(+n: Nat,+m: Nat,proof: {Nat.is_le(1n+m,n) == True{} : Bool}) -> {Nat.is_le(n,m) == False{} : Bool}:
  match n m:
    case 0n _: Empty.absurd({Nat.is_le(0n,m) == False{} : Bool},A.false_true(proof))
    case 1n+k 0n: {==}
    case 1n+k 1n+j: no_le(k,j,proof)

def closed(+wanted: Nat,+acc: Nat,+last: Nat,case_of: A.RowCut(wanted,1n+last)) ->
  {sum(wanted,acc,1n+last,0n,0n) == Bool.pick(Nat,Nat.is_le(wanted,last),acc,0n) : Nat}:
  match case_of:
    case Inl{+inside}:
      +left = Nat.sub(last,wanted)
      +split = Nat.add(wanted,left)
      +legal = A.lt_succ_le(wanted,1n+last,inside)
      +current = sum(wanted,acc,1n+last,0n,0n)
      +witness = sum(wanted,acc,1n+split,0n,0n)
      Equal.trans(Nat,current,witness,Bool.pick(Nat,Nat.is_le(wanted,last),acc,0n),
        Equal.cong(Nat,Nat,n => sum(wanted,acc,1n+n,0n,0n),last,split,Equal.sym(Nat,split,last,A.sub_partition(last,wanted,legal))),
        Equal.trans(Nat,witness,acc,Bool.pick(Nat,Nat.is_le(wanted,last),acc,0n),
          Equal.trans(Nat,witness,Nat.add(acc,0n),acc,found(wanted,left,0n,wanted,acc,0n,A.add_zero(wanted)),A.add_zero(acc)),
          Equal.cong(Bool,Nat,b => Bool.pick(Nat,b,acc,0n),True{},Nat.is_le(wanted,last),Equal.sym(Bool,Nat.is_le(wanted,last),True{},legal))))
    case Inr{+beyond}:
      +n : Nat = 1n+last
      Equal.trans(Nat,sum(wanted,acc,n,0n,0n),0n,Bool.pick(Nat,Nat.is_le(wanted,last),acc,0n),
        before(wanted,acc,n,0n,0n,A.le_left(n,Nat.add(n,0n),wanted,Equal.sym(Nat,Nat.add(n,0n),n,A.add_zero(n)),beyond)),
        Equal.cong(Bool,Nat,b => Bool.pick(Nat,b,acc,0n),False{},Nat.is_le(wanted,last),
          Equal.sym(Bool,Nat.is_le(wanted,last),False{},no_le(wanted,last,beyond))))

def Laws.codec_roof_reserved_pair_occurrences(scan,target,wanted,parity,amount,exact):
  +last = Laws.limit(scan)
  +count : Nat = 1n+last
  Equal.trans(Nat,Pairs.copies(target,Laws.collect(scan,count,0n,[])),sum(wanted,amount,count,0n,0n),
    Bool.pick(Nat,Nat.is_le(wanted,last),amount,0n),scanned(scan,target,wanted,parity,amount,count,0n,[],exact),
    closed(wanted,amount,last,A.cut(wanted,1n+last)))
