import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub
import ./CodecExclusionWalk.bend as Walk
import ./CodecScalarCorrection.bend as Scalar
import ./CodecWideRank.bend as RankProof
import ./CodecWideRankLaws.bend as Rank
import ./Arithmetic.bend as A
import ./BoardCodecLaws.bend as Table
import ./BoardCodec.bend as TableProof
import ./CodecExclusionReference.bend as Ref
import ./CodecWide.bend as Counts

def Fits(+count: Nat, earlier: Filter.Earlier) -> Data:
  match earlier:
    case Filter.Excluded{}: Unit
    case Filter.Before{skipped}: {Nat.is_le(skipped,count) == True{} : Bool}

def grow(+from: Nat,+to: Nat,+earlier: Filter.Earlier,
  upper: {Nat.is_le(from,to) == True{} : Bool}, fits: Fits(from,earlier)) ->
  Fits(to,earlier):
  match earlier:
    case Filter.Excluded{}: Unit{}
    case Filter.Before{skipped}: A.le_trans(skipped,from,to,fits,upper)

def prepend(+left: Nat,+right: Nat,+earlier: Filter.Earlier, fits: Fits(right,earlier)) ->
  Fits(Nat.add(left,right),Ref.offset(left,earlier)):
  match earlier:
    case Filter.Excluded{}: Unit{}
    case Filter.Before{skipped}: A.add_left(left,skipped,right,fits)

def before_fits(+n: Nat,+table: Codec.Table<n>,+word: Word(n),counted: Table.Counted(n,table)) ->
  Fits(Codec.count(n,table),Ref.reference(n,table,word)):
  match n table word:
    case 0n Codec.Table{total,False{}} WNil{}: A.zero_le(total)
    case 0n Codec.Table{_,True{}} WNil{}: Unit{}
    case 1n+k Codec.Table{+total,Codec.Fork{+zero,+one}} WCon{False{},+tail}:
      (exact,z,_) = counted
      +left = Codec.count(k,zero)
      +right = Codec.count(k,one)
      %Equal.sym(Nat,total,Nat.add(left,right),exact) : Fits(_,Ref.reference(k,zero,tail))
      grow(left,Nat.add(left,right),Ref.reference(k,zero,tail),Counts.le_append(left,right),before_fits(k,zero,tail,z))
    case 1n+k Codec.Table{+total,Codec.Fork{+zero,+one}} WCon{True{},+tail}:
      (exact,_,o) = counted
      +left = Codec.count(k,zero)
      +right = Codec.count(k,one)
      %Equal.sym(Nat,total,Nat.add(left,right),exact) :
        Fits(_,Ref.offset(left,Ref.reference(k,one,tail)))
      prepend(left,right,Ref.reference(k,one,tail),before_fits(k,one,tail,o))

def Correct(+base: Nat,+fuel: Nat,+actual: Maybe<&2,Digits.Number>,+kept: Maybe<&2,Nat>) -> Type:
  {Rank.value(base,actual) == kept : Maybe<&2,Nat>} & Rank.ValidRank(base,fuel,actual)

def finish_result(+base: Nat,+fuel: Nat,+id: Digits.Number,+skipped: Nat,+kept: Nat,
  same: {Nat.add(skipped,kept) == Values.value(base,id) : Nat},
  receipt: Scalar.ScalarCorrection(base,fuel,id,skipped)) ->
  Correct(base,fuel,Some{Filter.subtract_count_at(base,id,skipped)},Some{kept}):
  (diff,canon) = receipt
  +value = Values.value(base,id)
  +sum = Nat.add(skipped,kept)
  +corrected = Filter.subtract_count_at(base,id,skipped)
  (Equal.cong(Nat,Maybe<&2,Nat>,n => Some{n},Values.value(base,corrected),kept,
    Equal.trans(Nat,Values.value(base,corrected),Nat.sub(value,skipped),kept,diff,
      Equal.trans(Nat,Nat.sub(value,skipped),Nat.sub(sum,skipped),kept,
        Equal.cong(Nat,Nat,n => Nat.sub(n,skipped),value,sum,Equal.sym(Nat,sum,value,same)),
        TableProof.shifted_sub(skipped,kept)))),canon)

def result(+quota: Nat,+fuel: Nat,+id: Digits.Number,+skipped: Nat,+kept: Nat,
  valid: Sub.Valid(1n+quota,2n+fuel,id),
  fit: {Nat.is_le(1n+skipped,Nat.mul(1n+quota,1n+quota)) == True{} : Bool},
  +same: {Nat.add(skipped,kept) == Values.value(1n+quota,id) : Nat}) ->
  Correct(1n+quota,2n+fuel,Some{Filter.subtract_count_at(1n+quota,id,skipped)},Some{kept}):
  +base = {1n+quota : Nat}
  finish_result(base,2n+fuel,id,skipped,kept,same,
    Scalar.scalar_correction(quota,fuel,id,skipped,valid,fit,
      A.le_right(skipped,Nat.add(skipped,kept),Values.value(base,id),same,Counts.le_append(skipped,kept))))

def exact_correction(+quota: Nat,+fuel: Nat,+count: Nat,+rank: Maybe<&2,Digits.Number>,
  +earlier: Filter.Earlier,+kept: Maybe<&2,Nat>,
  valid: Rank.ValidRank(1n+quota,2n+fuel,rank), fits: Fits(count,earlier),
  bound: {Nat.is_le(1n+count,Nat.mul(1n+quota,1n+quota)) == True{} : Bool},
  relation: Walk.Ranks(Rank.value(1n+quota,rank),earlier,kept)) ->
  Correct(1n+quota,2n+fuel,Filter.apply_correction_at(earlier,1n+quota,_ => rank),kept):
  match rank earlier kept:
    case Some{id} Filter.Before{+skipped} Some{after}:
      result(quota,fuel,id,skipped,after,valid,
        A.le_trans(1n+skipped,1n+count,Nat.mul(1n+quota,1n+quota),fits,bound),relation)
    case _ Filter.Excluded{} None{}: ({==},Unit{})
    case None{} Filter.Before{_} None{}: ({==},Unit{})
    case Some{_} Filter.Before{_} None{}: Empty.absurd(Correct(1n+quota,2n+fuel,Filter.apply_correction_at(earlier,1n+quota,_ => rank),kept),relation)
    case Some{_} Filter.Excluded{} Some{_}: Empty.absurd(Correct(1n+quota,2n+fuel,Filter.apply_correction_at(earlier,1n+quota,_ => rank),kept),relation)
    case None{} Filter.Before{_} Some{_}: Empty.absurd(Correct(1n+quota,2n+fuel,Filter.apply_correction_at(earlier,1n+quota,_ => rank),kept),relation)
    case None{} Filter.Excluded{} Some{_}: Empty.absurd(Correct(1n+quota,2n+fuel,Filter.apply_correction_at(earlier,1n+quota,_ => rank),kept),relation)

def count_tree(~D: Data,~step: D -> Bool -> D,~accept: D -> Bool,+n: Nat,+state: D) ->
  Table.Counted(n,Ref.tree(~D,~step,~accept,n,state)):
  match n:
    case 0n: {==}
    case 1n++k:
      ({==},count_tree(~D,~step,~accept,k,step(state,False{})),
        count_tree(~D,~step,~accept,k,step(state,True{})))

def transport_bound(+n: Nat,+table: Codec.Table<n>,+word: Word(n),+count: Nat,
  +earlier: Filter.Earlier, counted: Table.Counted(n,table),
  count_exact: {Codec.count(n,table) == count : Nat},
  earlier_exact: {Ref.reference(n,table,word) == earlier : Filter.Earlier}) ->
  Fits(count,earlier):
  %count_exact : Fits(_,earlier)
  %earlier_exact : Fits(Codec.count(n,table),_)
  before_fits(n,table,word,counted)
