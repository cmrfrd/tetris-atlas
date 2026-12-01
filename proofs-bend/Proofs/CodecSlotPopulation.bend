import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecConvolution.bend as Conv
import ./CodecFactorOrder.bend as Factors
import ./CodecFiniteSum.bend as FiniteProof
import ./CodecFiniteSumLaws.bend as Finite
import ./CodecHistogramIndex.bend as Index
import ./CodecQuery.bend as Sum
import ./CodecQuotaRange.bend as RangeProof
import ./CodecQuotaRangeLaws.bend as Range
import ./CodecWide.bend as Math
import ./CodecSlotPopulationLaws.bend as Laws

def term(~C: Data,~weight: C -> Nat -> Nat,context: C,slot: Nat,source: Nat) -> Nat:
  +at = slot
  Nat.mul(weight(context,at),Free.flag(Nat.is_eq(source,at)))

def column_exact(~C: Data,~weight: C -> Nat -> Nat,+context: C,+slot: Nat,items: +List<Nat>) ->
  {Nat.mul(weight(context,slot),Laws.count(slot,items)) ==
    Finite.row(~Nat,~Nat,~C,~term(~C,~weight),items,slot,context) : Nat}:
  match items:
    case Nil{}: Conv.mul_zero(weight(context,slot))
    case Con{+head,+tail}:
      +value = weight(context,slot)
      +hit = Free.flag(Nat.is_eq(head,slot))
      +rest = Laws.count(slot,tail)
      +total = Finite.row(~Nat,~Nat,~C,~term(~C,~weight),tail,slot,context)
      Equal.trans(Nat,Nat.mul(value,Nat.add(hit,rest)),Nat.add(Nat.mul(value,hit),Nat.mul(value,rest)),
        Nat.add(Nat.mul(value,hit),total),Math.mul_right_sum(value,hit,rest),
        Equal.cong(Nat,Nat,k => Nat.add(Nat.mul(value,hit),k),Nat.mul(value,rest),total,column_exact(~C,~weight,context,slot,tail)))

def columns_exact(~C: Data,~weight: C -> Nat -> Nat,+context: C,+last: Nat,+first: Nat,+items: +List<Nat>) ->
  {Laws.dot(~C,~weight,Laws.coefficients(1n+last,first,items),first,context) ==
    Finite.rows(~Nat,~Nat,~C,~term(~C,~weight),Range.inclusive(last,first),items,context) : Nat}:
  match last:
    case 0n:
      Sum.sum_exact(Nat.mul(weight(context,first),Laws.count(first,items)),0n,
        Finite.row(~Nat,~Nat,~C,~term(~C,~weight),items,first,context),0n,column_exact(~C,~weight,context,first,items),{==})
    case 1n++k:
      +head = Nat.mul(weight(context,first),Laws.count(first,items))
      +next = Laws.dot(~C,~weight,Laws.coefficients(1n+k,1n+first,items),1n+first,context)
      +column = Finite.row(~Nat,~Nat,~C,~term(~C,~weight),items,first,context)
      +remaining = Finite.rows(~Nat,~Nat,~C,~term(~C,~weight),Range.inclusive(k,1n+first),items,context)
      Sum.sum_exact(head,next,column,remaining,column_exact(~C,~weight,context,first,items),columns_exact(~C,~weight,context,k,1n+first,items))

def symmetric(+a: Nat,+b: Nat) -> {Nat.is_eq(a,b) == Nat.is_eq(b,a) : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+_ 0n: {==}
    case 1n+a 1n+b: symmetric(a,b)

def indicator(~C: Data,~weight: C -> Nat -> Nat,+context: C,+source: Nat,+slot: Nat,
  +hit: Bool,receipt: {hit == Nat.is_eq(slot,source) : Bool}) ->
  {Nat.mul(weight(context,slot),Free.flag(hit)) == Bool.pick(Nat,hit,weight(context,source),0n) : Nat}:
  match hit:
    case False{}: Conv.mul_zero(weight(context,slot))
    case True{}:
      +value = weight(context,slot)
      Equal.trans(Nat,Nat.mul(value,1n),value,weight(context,source),Factors.mul_one(value),
        Equal.cong(Nat,Nat,i => weight(context,i),slot,source,
          Index.exact_nat(slot,source,Equal.sym(Bool,True{},Nat.is_eq(slot,source),receipt))))

def term_exact(~C: Data,~weight: C -> Nat -> Nat,+context: C,+source: Nat,+slot: Nat) ->
  {term(~C,~weight,context,slot,source) == Range.select(Range.Target{source,weight(context,source)},slot) : Nat}:
  +before = Nat.is_eq(source,slot)
  +hit = Nat.is_eq(slot,source)
  +value = weight(context,slot)
  Equal.trans(Nat,Nat.mul(value,Free.flag(before)),Nat.mul(value,Free.flag(hit)),Bool.pick(Nat,hit,weight(context,source),0n),
    Equal.cong(Bool,Nat,b => Nat.mul(value,Free.flag(b)),before,hit,symmetric(source,slot)),
    indicator(~C,~weight,context,source,slot,hit,{==}))

def selected(~C: Data,~weight: C -> Nat -> Nat,+context: C,+source: Nat,slots: +List<Nat>) ->
  {Finite.row(~Nat,~Nat,~C,~c => i => j => term(~C,~weight,c,j,i),slots,source,context) ==
    Finite.sum(~Nat,~Range.Target,~Range.select,slots,Range.Target{source,weight(context,source)}) : Nat}:
  match slots:
    case Nil{}: {==}
    case Con{+slot,+tail}:
      +target : Range.Target = Range.Target{source,weight(context,source)}
      Sum.sum_exact(term(~C,~weight,context,slot,source),
        Finite.row(~Nat,~Nat,~C,~c => i => j => term(~C,~weight,c,j,i),tail,source,context),
        Range.select(target,slot),Finite.sum(~Nat,~Range.Target,~Range.select,tail,target),
        term_exact(~C,~weight,context,source,slot),selected(~C,~weight,context,source,tail))

def choose(+last: Nat,+source: Nat,+value: Nat,fit: {Nat.is_le(source,last) == True{} : Bool}) ->
  {Finite.sum(~Nat,~Range.Target,~Range.select,Range.inclusive(last,0n),Range.Target{source,value}) == value : Nat}:
  +test = Nat.is_le(source,last)
  +sum = Finite.sum(~Nat,~Range.Target,~Range.select,Range.inclusive(last,0n),Range.Target{source,value})
  Equal.trans(Nat,sum,Bool.pick(Nat,test,value,0n),value,Range.codec_quota_range_select(last,0n,source,value),
    Equal.cong(Bool,Nat,b => Bool.pick(Nat,b,value,0n),test,True{},fit))

def sources_exact(~C: Data,~weight: C -> Nat -> Nat,+context: C,+last: Nat,+items: +List<Nat>,fits: Laws.InRange(1n+last,items)) ->
  {Finite.rows(~Nat,~Nat,~C,~c => i => j => term(~C,~weight,c,j,i),items,Range.inclusive(last,0n),context) ==
    Finite.sum(~Nat,~C,~weight,items,context) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{+head,+tail}:
      (fit,tails_fit) = fits
      +slots = Range.inclusive(last,0n)
      +value = weight(context,head)
      +direct = Finite.row(~Nat,~Nat,~C,~c => i => j => term(~C,~weight,c,j,i),slots,head,context)
      +selection = Finite.sum(~Nat,~Range.Target,~Range.select,slots,Range.Target{head,value})
      +rest = Finite.rows(~Nat,~Nat,~C,~c => i => j => term(~C,~weight,c,j,i),tail,slots,context)
      Sum.sum_exact(direct,rest,value,Finite.sum(~Nat,~C,~weight,tail,context),
        Equal.trans(Nat,direct,selection,value,selected(~C,~weight,context,head,slots),choose(last,head,value,fit)),
        sources_exact(~C,~weight,context,last,tail,tails_fit))

def Laws.codec_slot_population_dot_exact(C,weight,context,length,items,fits):
  match length items:
    case 0n Nil{}: {==}
    case 0n Con{_,_}:
      (impossible,_) = fits
      Empty.absurd({0n == Finite.sum(~Nat,~C,~weight,items,context) : Nat},A.false_true(impossible))
    case 1n++last _:
      +slots = Range.inclusive(last,0n)
      +by_slot = Finite.rows(~Nat,~Nat,~C,~term(~C,~weight),slots,items,context)
      +by_source = Finite.rows(~Nat,~Nat,~C,~c => i => j => term(~C,~weight,c,j,i),items,slots,context)
      +total = Finite.sum(~Nat,~C,~weight,items,context)
      Equal.trans(Nat,Laws.dot(~C,~weight,Laws.coefficients(1n+last,0n,items),0n,context),by_slot,total,
        columns_exact(~C,~weight,context,last,0n,items),
        Equal.trans(Nat,by_slot,by_source,total,
          Finite.codec_finite_sum_swap(~Nat,~Nat,~C,~term(~C,~weight),slots,items,context),
          sources_exact(~C,~weight,context,last,items,fits)))
