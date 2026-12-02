import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecBinomialLaws.bend as Binomial
import ./CodecFiniteSumLaws.bend as Sum
import ./CodecFreePhysicalLaws.bend as Laws
import ./CodecFreeRows.bend as FreeProof
import ./CodecFreeRowsLaws.bend as FreeLaws
import ./CodecQuery.bend as Eq
import ./CodecRowWordListLaws.bend as Words
import ./CodecWeightedPascal.bend as PascalProof
import ./CodecWeightedPascalLaws.bend as Pascal
import ./CodecWide.bend as Wide

def add_nothing(+saved: Nat) -> {saved == Nat.add(saved,0n) : Nat}:
  Equal.sym(Nat,Nat.add(saved,0n),saved,A.add_zero(saved))

def record_unit(+saved: Nat,+weight: Nat) ->
  {Nat.add(saved,weight) == Nat.add(saved,Nat.mul(1n,weight)) : Nat}:
  Equal.cong(Nat,Nat,Nat.add(saved),weight,Nat.add(weight,0n),add_nothing(weight))

def record_bin(+legal: Bool,+need: Nat,+residue: Nat,+weight: Nat,+bins: Free.Bins<Nat>) ->
  {Free.bin(~Nat,need,Free.record(legal,residue,weight,bins)) ==
    Nat.add(Free.bin(~Nat,need,bins),Nat.mul(Free.flag(Bool.and(legal,Laws.same_lane(need,residue))),weight)) : Nat}:
  match legal need residue bins:
    case False{} target _ before: add_nothing(Free.bin(~Nat,target,before))
    case True{} 0n 0n Free.Bins{a,_,_,_}: record_unit(a,weight)
    case True{} 0n 1n Free.Bins{a,_,_,_}: add_nothing(a)
    case True{} 0n 2n Free.Bins{a,_,_,_}: add_nothing(a)
    case True{} 0n 3n+_ Free.Bins{a,_,_,_}: add_nothing(a)
    case True{} 1n 0n Free.Bins{_,b,_,_}: add_nothing(b)
    case True{} 1n 1n Free.Bins{_,b,_,_}: record_unit(b,weight)
    case True{} 1n 2n Free.Bins{_,b,_,_}: add_nothing(b)
    case True{} 1n 3n+_ Free.Bins{_,b,_,_}: add_nothing(b)
    case True{} 2n 0n Free.Bins{_,_,c,_}: add_nothing(c)
    case True{} 2n 1n Free.Bins{_,_,c,_}: add_nothing(c)
    case True{} 2n 2n Free.Bins{_,_,c,_}: record_unit(c,weight)
    case True{} 2n 3n+_ Free.Bins{_,_,c,_}: add_nothing(c)
    case True{} 3n+_ 0n Free.Bins{_,_,_,d}: add_nothing(d)
    case True{} 3n+_ 1n Free.Bins{_,_,_,d}: add_nothing(d)
    case True{} 3n+_ 2n Free.Bins{_,_,_,d}: add_nothing(d)
    case True{} 3n+_ 3n+_ Free.Bins{_,_,_,d}: record_unit(d,weight)

def nonempty_bin(+width: Nat,+modulus: Nat,+need: Nat,+filled: Nat,+weight: Nat,+row: Free.Row,+bins: Free.Bins<Nat>) ->
  {Free.bin(~Nat,need,Free.nonempty(width,modulus,filled,weight,row,bins)) ==
    Nat.add(Free.bin(~Nat,need,bins),Nat.mul(Laws.choices(Laws.Query{width,modulus,need,row},filled),weight)) : Nat}:
  Free.Row{+zero,+one,+full,+occupied,above} = row
  +q : Laws.Query = Laws.Query{width,modulus,need,Free.Row{zero,one,full,occupied,above}}
  +r0 = Nat.mod(filled,modulus)
  +r1 = Nat.mod(1n+filled,modulus)
  +yes0 = Bool.and(zero,Free.allows_row(width,filled,full,occupied,True{}))
  +yes1 = Bool.and(one,Free.allows_row(width,1n+filled,full,occupied,True{}))
  +initial = Free.bin(~Nat,need,bins)
  +recorded = Free.record(yes0,r0,weight,bins)
  +mid = Free.bin(~Nat,need,recorded)
  +result = Free.bin(~Nat,need,Free.record(yes1,r1,weight,recorded))
  +s0 = Laws.allowed_score(width,modulus,need,zero,full,occupied,filled)
  +s1 = Laws.allowed_score(width,modulus,need,one,full,occupied,1n+filled)
  +a = Nat.mul(s0,weight)
  +b = Nat.mul(s1,weight)
  +total = Nat.add(initial,Nat.mul(Laws.choices(q,filled),weight))
  Equal.trans(Nat,result,Nat.add(mid,b),total,record_bin(yes1,need,r1,weight,recorded),
    Equal.trans(Nat,Nat.add(mid,b),Nat.add(Nat.add(initial,a),b),total,
      Equal.cong(Nat,Nat,n => Nat.add(n,b),mid,Nat.add(initial,a),record_bin(yes0,need,r0,weight,bins)),
      Equal.trans(Nat,Nat.add(Nat.add(initial,a),b),Nat.add(initial,Nat.add(a,b)),total,
        A.add_assoc(initial,a,b),Equal.cong(Nat,Nat,Nat.add(initial),Nat.add(a,b),Nat.mul(Nat.add(s0,s1),weight),
          Equal.sym(Nat,Nat.mul(Nat.add(s0,s1),weight),Nat.add(a,b),Wide.mul_left_sum(s0,s1,weight))))))

def exact_bin(+left: Nat,+picked: Nat,+width: Nat,+modulus: Nat,+need: Nat,+row: Free.Row,+bins: Free.Bins<Nat>) ->
  {Free.bin(~Nat,need,FreeLaws.exact_coefficients(left,picked,width,modulus,row,bins)) ==
    Nat.add(Free.bin(~Nat,need,bins),Pascal.grouped(~Laws.Query,~(q => filled => Laws.choices(q,filled)),left,picked,picked,Laws.Query{width,modulus,need,row})) : Nat}:
  match left:
    case 0n: nonempty_bin(width,modulus,need,picked,Binomial.choices(picked,0n),row,bins)
    case 1n++k:
      +weight = Binomial.choices(picked,1n+k)
      +query : Laws.Query = Laws.Query{width,modulus,need,row}
      +after = Free.nonempty(width,modulus,picked,weight,row,bins)
      +after_lane = Free.bin(~Nat,need,after)
      +prior = Free.bin(~Nat,need,bins)
      +entry = Nat.mul(Laws.choices(query,picked),weight)
      +tail = Pascal.grouped(~Laws.Query,~(q => filled => Laws.choices(q,filled)),k,1n+picked,1n+picked,query)
      +native = Free.bin(~Nat,need,FreeLaws.exact_coefficients(k,1n+picked,width,modulus,row,after))
      +expected = Nat.add(prior,Nat.add(entry,tail))
      Equal.trans(Nat,native,Nat.add(after_lane,tail),expected,exact_bin(k,1n+picked,width,modulus,need,row,after),
        Equal.trans(Nat,Nat.add(after_lane,tail),Nat.add(Nat.add(prior,entry),tail),expected,
          Equal.cong(Nat,Nat,n => Nat.add(n,tail),after_lane,Nat.add(prior,entry),nonempty_bin(width,modulus,need,picked,weight,row,bins)),
          A.add_assoc(prior,entry,tail)))

def zero_bin(need: Nat) -> {Free.bin(~Nat,need,Free.zero_bins(~Nat,0n)) == 0n : Nat}:
  match need:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n+k: {==}

def Laws.codec_free_row_physical_coefficients(suffix,modulus,need,row):
  +width = {1n+suffix : Nat}
  +query : Laws.Query = Laws.Query{width,modulus,need,row}
  +zero = Free.zero_bins(~Nat,0n)
  +native = Free.coefficients(suffix,0n,1n,width,modulus,row,zero)
  +reference = FreeLaws.exact_coefficients(suffix,0n,width,modulus,row,zero)
  +grouped = Pascal.grouped(~Laws.Query,~(q => filled => Laws.choices(q,filled)),suffix,0n,0n,query)
  +physical = Sum.sum(~Words.Bits(),~Pascal.Position<Laws.Query>,~Pascal.score(~Laws.Query,~(q => filled => Laws.choices(q,filled))),
    Words.words(suffix),Pascal.Position{suffix,0n,query})
  Equal.trans(Nat,Free.bin(~Nat,need,native),Free.bin(~Nat,need,reference),physical,
    Equal.cong(Free.Bins<Nat>,Nat,bins => Free.bin(~Nat,need,bins),native,reference,
      FreeLaws.codec_free_row_coefficients_exact(suffix,0n,width,modulus,row,zero)),
    Equal.trans(Nat,Free.bin(~Nat,need,reference),Nat.add(Free.bin(~Nat,need,zero),grouped),physical,
      exact_bin(suffix,0n,width,modulus,need,row,zero),
      Equal.trans(Nat,Nat.add(Free.bin(~Nat,need,zero),grouped),grouped,physical,
        Equal.cong(Nat,Nat,w => Nat.add(w,grouped),Free.bin(~Nat,need,zero),0n,zero_bin(need)),
        Pascal.codec_weighted_pascal_words(~Laws.Query,~(q => filled => Laws.choices(q,filled)),suffix,0n,query))))

def exact_lane(+value: Nat, fits: {Nat.is_le(value,3n) == True{} : Bool}) ->
  {Laws.lane(value) == value : Nat}:
  match value:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n+k: Empty.absurd({Laws.lane(4n+k) == 4n+k : Nat},A.false_true(fits))

def Laws.codec_free_row_physical_residue_lane(quota,need,occupied,fits,target):
  +residue = Nat.mod(occupied,1n+quota)
  +a = Laws.lane(need)
  +b = Laws.lane(residue)
  Equal.trans(Bool,Nat.is_eq(a,b),Nat.is_eq(need,b),Nat.is_eq(need,residue),
    Equal.cong(Nat,Bool,x => Nat.is_eq(x,b),a,need,exact_lane(need,A.le_trans(need,quota,3n,target,fits))),
    Equal.cong(Nat,Bool,Nat.is_eq(need),b,residue,
      exact_lane(residue,A.le_trans(residue,quota,3n,Wide.division_remainder_fits(quota,occupied),fits))))
