import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofBandDigits.bend as NormalProof
import ./CodecRoofBandDigitsLaws.bend as Normal
import ./CodecRoofBinDigitsLaws.bend as Laws

def kept(+base: Nat,keep: Bool,flip: Bool,+holes: Nat,+even: Digits.Number,+odd: Digits.Number,+rest: +List<Weights.Bin>,
  even_ok: Normal.Normal(base,even),odd_ok: Normal.Normal(base,odd),tail: Laws.Bins(base,rest)) ->
  Laws.Bins(base,Weights.prepend_if(keep,Weights.shift_one(flip,holes,even,odd),rest)):
  match keep flip:
    case False{} _: tail
    case True{} False{}: ((even_ok,odd_ok),tail)
    case True{} True{}: ((odd_ok,even_ok),tail)

def Laws.codec_roof_shifted_digits_normal(base,bins,extra,odd,cap,before):
  match bins:
    case Nil{}: Unit{}
    case Con{Weights.Bin{holes,+even,+uneven},+tail}:
      ((even_ok,odd_ok),known) = before
      +next = Nat.add(holes,extra)
      kept(base,Nat.is_le(next,cap),odd,next,even,uneven,Weights.shift(tail,extra,odd,cap),even_ok,odd_ok,
        Laws.codec_roof_shifted_digits_normal(base,tail,extra,odd,cap,known))

def both(~base: Nat,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~add: Laws.Each(~base,~each),
  +tag: Nat,+holes: Nat,left: Weights.Bin,right: Weights.Bin,a_ok: Laws.Bin(base,left),b_ok: Laws.Bin(base,right)) ->
  Laws.Bin(base,Weights.add_bin_with(~each,tag,holes,left,right)):
  Weights.Bin{_,a,b} = left
  Weights.Bin{_,c,d} = right
  (a_seen,b_seen) = a_ok
  (c_seen,d_seen) = b_ok
  (add(tag,a,c,a_seen,c_seen),add(tag,b,d,b_seen,d_seen))

def merge_head(~base: Nat,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~add: Laws.Each(~base,~each),
  order: Cmp,+tag: Nat,+holes: Nat,+left: Weights.Bin,+right: Weights.Bin,left_ok: Laws.Bin(base,left),right_ok: Laws.Bin(base,right),
  -take_left: Unit -> +List<Weights.Bin>,-take_both: Unit -> +List<Weights.Bin>,-take_right: Unit -> +List<Weights.Bin>,
  l: Unit -> Laws.Bins(base,take_left(Unit{})),b: Unit -> Laws.Bins(base,take_both(Unit{})),r: Unit -> Laws.Bins(base,take_right(Unit{}))) ->
  Laws.Bins(base,Weights.merge_head_with(~each,order,tag,holes,left,right,take_left,take_both,take_right)):
  match order:
    case LT{}: (left_ok,l(Unit{}))
    case EQ{}: (both(~base,~each,~add,tag,holes,left,right,left_ok,right_ok),b(Unit{}))
    case GT{}: (right_ok,r(Unit{}))

def Laws.codec_roof_merged_digits_normal(base,each,add,left,right,tag,left_ok,right_ok):
  match left right:
    case Nil{} Nil{}: Unit{}
    case Nil{} Con{_,_}: right_ok
    case Con{_,_} Nil{}: left_ok
    case Con{Weights.Bin{+h,+a,+b},+rest} Con{Weights.Bin{+k,+c,+d},+tail}:
      (+left_head,+left_tail) = left_ok
      (+right_head,+right_tail) = right_ok
      merge_head(~base,~each,~add,Nat.cmp(h,k),tag,h,Weights.Bin{h,a,b},Weights.Bin{k,c,d},left_head,right_head,
        _ => Weights.merge_with(~each,rest,right,tag),_ => Weights.merge_with(~each,rest,tail,tag),_ => Weights.merge_with(~each,left,tail,tag),
        _ => Laws.codec_roof_merged_digits_normal(~base,~each,~add,rest,right,tag,left_tail,(right_head,right_tail)),
        _ => Laws.codec_roof_merged_digits_normal(~base,~each,~add,rest,tail,tag,left_tail,right_tail),
        _ => Laws.codec_roof_merged_digits_normal(~base,~each,~add,left,tail,tag,(left_head,left_tail),right_tail))

def merge_call(+left: +List<Weights.Bin>,+right: +List<Weights.Bin>) ->
  {Weights.add(left,right) == Weights.merge_with(~Weights.native_add,left,right,0n) : +List<Weights.Bin>}:
  {==}

def Laws.codec_roof_native_bins_normal(base,add,left,right,left_ok,right_ok):
  %Equal.sym(+List<Weights.Bin>,Weights.add(left,right),Weights.merge_with(~Weights.native_add,left,right,0n),merge_call(left,right)) :
    Laws.Bins(base,_)
  Laws.codec_roof_merged_digits_normal(~base,~Weights.native_add,~add,left,right,0n,left_ok,right_ok)
