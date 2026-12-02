import Base
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecFactorOrder.bend as Factor
import ./CodecFiniteSum.bend as SumProof
import ./CodecFiniteSumLaws.bend as Sum
import ./CodecFreeConvolutionLaws.bend as Laws
import ./CodecFreePhysical.bend as RowProof
import ./CodecFreePhysicalLaws.bend as Physical
import ./CodecResidualResidue.bend as ResidueProof
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRowSweepPrefixResidue.bend as PrefixResidue
import ./CodecRowWordListLaws.bend as Words
import ./CodecWeightedPascalLaws.bend as Pascal
import ./CodecWide.bend as Wide

def trailing_zero(+a: Nat) -> {a == Nat.add(a,0n) : Nat}:
  Equal.sym(Nat,Nat.add(a,0n),a,A.add_zero(a))

def sum_two(+a: Nat,+b: Nat) -> {Nat.add(a,b) == Nat.add(a,Nat.add(b,0n)) : Nat}:
  Equal.cong(Nat,Nat,Nat.add(a),b,Nat.add(b,0n),trailing_zero(b))

def sum_four(+a: Nat,+b: Nat,+c: Nat,+d: Nat) ->
  {Nat.add(Nat.add(a,b),Nat.add(c,d)) == Nat.add(a,Nat.add(b,Nat.add(c,Nat.add(d,0n)))) : Nat}:
  +p = Nat.add(a,b)
  +q = Nat.add(c,d)
  +r = Nat.add(c,Nat.add(d,0n))
  Equal.trans(Nat,Nat.add(p,q),Nat.add(p,r),Nat.add(a,Nat.add(b,r)),
    Equal.cong(Nat,Nat,Nat.add(p),q,r,sum_two(c,d)),A.add_assoc(a,b,r))

def reject_target(+radix: Residue.Radix,+target: Nat,+source: Free.Bins<Nat>,+weights: Free.Bins<Nat>) -> Type:
  +modulus = {1n+Residue.quota(radix) : Nat}
  {Free.bin(~Nat,target,Free.convolve(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,modulus,source,weights,0n)) ==
    Sum.sum(~Nat,~Laws.Terms,~(inputs => lane => Laws.term(inputs,lane)),Laws.lanes(radix),Laws.Terms{modulus,target,source,weights}) : Nat}

def Laws.codec_free_convolve_residue_lanes(radix,target,source,weights,supported):
  match radix target source weights:
    case Residue.Mod1{} 0n Free.Bins{a,_,_,_} Free.Bins{w,_,_,_}:
      trailing_zero(Nat.mul(w,a))
    case Residue.Mod1{} 1n+k data bins:
      Empty.absurd(reject_target(Residue.Mod1{},1n+k,data,bins),A.false_true(supported))
    case Residue.Mod2{} 0n Free.Bins{a,b,_,_} Free.Bins{w,x,_,_}:
      sum_two(Nat.mul(w,a),Nat.mul(x,b))
    case Residue.Mod2{} 1n Free.Bins{a,b,_,_} Free.Bins{w,x,_,_}:
      sum_two(Nat.mul(x,a),Nat.mul(w,b))
    case Residue.Mod2{} 2n+k data bins:
      Empty.absurd(reject_target(Residue.Mod2{},2n+k,data,bins),A.false_true(supported))
    case Residue.Mod4{} 0n Free.Bins{a,b,c,d} Free.Bins{w,x,y,z}:
      sum_four(Nat.mul(w,a),Nat.mul(z,b),Nat.mul(y,c),Nat.mul(x,d))
    case Residue.Mod4{} 1n Free.Bins{a,b,c,d} Free.Bins{w,x,y,z}:
      sum_four(Nat.mul(x,a),Nat.mul(w,b),Nat.mul(z,c),Nat.mul(y,d))
    case Residue.Mod4{} 2n Free.Bins{a,b,c,d} Free.Bins{w,x,y,z}:
      sum_four(Nat.mul(y,a),Nat.mul(x,b),Nat.mul(w,c),Nat.mul(z,d))
    case Residue.Mod4{} 3n Free.Bins{a,b,c,d} Free.Bins{w,x,y,z}:
      sum_four(Nat.mul(z,a),Nat.mul(y,b),Nat.mul(x,c),Nat.mul(w,d))
    case Residue.Mod4{} 4n+k data bins:
      Empty.absurd(reject_target(Residue.Mod4{},4n+k,data,bins),A.false_true(supported))

def weights(+suffix: Nat,modulus: Nat,row: Free.Row) -> Free.Bins<Nat>:
  Free.coefficients(suffix,0n,1n,1n+suffix,modulus,row,Free.zero_bins(~Nat,0n))

def convolution_terms(terms: Laws.Rows) -> Laws.Terms:
  Laws.Rows{+suffix,+modulus,target,source,row} = terms
  Laws.Terms{modulus,target,source,weights(suffix,modulus,row)}

def coefficients(terms: Laws.Rows,prior: Nat) -> Nat:
  Laws.term(convolution_terms(terms),prior)

def physical_term(+terms: Laws.Rows,+prior: Nat) ->
  {coefficients(terms,prior) == Laws.labelled(terms,prior) : Nat}:
  Laws.Rows{+suffix,+modulus,+target,+source,+row} = terms
  +need = Laws.row_residue(modulus,target,prior)
  +query : Physical.Query = Physical.Query{1n+suffix,modulus,need,row}
  +count = Free.bin(~Nat,need,weights(suffix,modulus,row))
  +mass = Free.bin(~Nat,prior,source)
  +explicit = Sum.sum(~Words.Bits(),~Pascal.Position<Physical.Query>,
    ~Pascal.score(~Physical.Query,~(q => filled => Physical.choices(q,filled))),Words.words(suffix),Pascal.Position{suffix,0n,query})
  Equal.cong(Nat,Nat,m => Nat.mul(m,mass),count,explicit,
    Physical.codec_free_row_physical_coefficients(suffix,modulus,need,row))

def Laws.codec_free_advance_physical_lanes(radix,target,suffix,row,leading,source,supported):
  +modulus = {1n+Residue.quota(radix) : Nat}
  +start = Free.admit_leading(~Nat,~Sweep.scalar_add,leading,source,1n)
  +terms : Laws.Rows = Laws.Rows{suffix,modulus,target,start,row}
  +lanes = Laws.lanes(radix)
  +binned = convolution_terms(terms)
  +native = Free.bin(~Nat,target,Free.convolve(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,modulus,start,weights(suffix,modulus,row),0n))
  +model = Sum.sum(~Nat,~Laws.Terms,~(inputs => lane => Laws.term(inputs,lane)),lanes,binned)
  +mapped = Sum.sum(~Nat,~Laws.Rows,~coefficients,lanes,terms)
  +physical = Sum.sum(~Nat,~Laws.Rows,~(inputs => lane => Laws.labelled(inputs,lane)),lanes,terms)
  Equal.trans(Nat,native,model,physical,Laws.codec_free_convolve_residue_lanes(radix,target,start,weights(suffix,modulus,row),supported),
    Equal.trans(Nat,model,mapped,physical,
      Equal.sym(Nat,mapped,model,Sum.codec_finite_sum_context(~Nat,~Laws.Rows,~Laws.Terms,~convolution_terms,~(inputs => lane => Laws.term(inputs,lane)),lanes,terms)),
      Sum.codec_finite_sum_cong(~Nat,~Laws.Rows,~coefficients,~(inputs => lane => Laws.labelled(inputs,lane)),~physical_term,lanes,terms)))

def Laws.codec_free_convolve_row_selection(quota,target,prior,cells,width,target_ok,prior_ok):
  +base = {1n+quota : Nat}
  +offset = Nat.sub(Nat.add(base,target),prior)
  +other = Nat.sub(Nat.add(target,base),prior)
  +wanted = Nat.mod(offset,base)
  +raw = Nat.mod(cells,base)
  +sum = Nat.mod(Nat.add(cells,prior),base)
  +next = Nat.mod(Nat.add(prior,cells),base)
  +wrapped = Nat.mod(Nat.add(offset,prior),base)
  +offset_exact = Equal.cong(Nat,Nat,x => Nat.sub(x,prior),Nat.add(base,target),Nat.add(target,base),A.add_comm(base,target))
  +untwisted = Equal.trans(Nat,wrapped,Nat.mod(Nat.add(other,prior),base),target,
    Equal.cong(Nat,Nat,x => Nat.mod(Nat.add(x,prior),base),offset,other,offset_exact),
    Equal.trans(Nat,Nat.mod(Nat.add(other,prior),base),Nat.mod(target,base),target,
      PrefixResidue.subtract_shifted(quota,target,prior,prior_ok),Factor.packed_residue(quota,0n,target,target,target_ok,{==})))
  Equal.trans(Bool,Physical.same_lane(wanted,raw),Nat.is_eq(wanted,raw),Nat.is_eq(target,next),
    Physical.codec_free_row_physical_residue_lane(quota,wanted,cells,width,Wide.division_remainder_fits(quota,offset)),
    Equal.trans(Bool,Nat.is_eq(wanted,raw),Nat.is_eq(wrapped,sum),Nat.is_eq(target,next),
      PrefixResidue.shift_test(quota,offset,cells,prior),
      Equal.trans(Bool,Nat.is_eq(wrapped,sum),Nat.is_eq(target,sum),Nat.is_eq(target,next),
        Equal.cong(Nat,Bool,x => Nat.is_eq(x,sum),wrapped,target,untwisted),
        Equal.cong(Nat,Bool,Nat.is_eq(target),sum,next,
          Equal.cong(Nat,Nat,x => Nat.mod(x,base),Nat.add(cells,prior),Nat.add(prior,cells),A.add_comm(cells,prior))))))
