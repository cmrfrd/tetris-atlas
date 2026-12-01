import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofLowerDigits.bend as Lower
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

def EachAt(~radix: Nat,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number) -> Type:
  @+base: Nat -> @+same: {radix == base : Nat} -> @+tag: Nat -> @+left: Digits.Number -> @+right: Digits.Number ->
    Normal.Normal(base,left) -> Normal.Normal(base,right) -> Normal.Normal(base,each(tag,left,right))

def each_at(~radix: Nat,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~add: Laws.Each(~radix,~each)) ->
  EachAt(~radix,~each):
  base => same => tag => left => right => a => b =>
    Lower.at_base(radix,base,each(tag,left,right),same,add(tag,left,right,
      Lower.at_base(base,radix,left,Equal.sym(Nat,radix,base,same),a),
      Lower.at_base(base,radix,right,Equal.sym(Nat,radix,base,same),b)))

def both(~radix: Nat,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~add: EachAt(~radix,~each),
  +base: Nat,+same: {radix == base : Nat},  +tag: Nat,+holes: Nat,left: Weights.Bin,right: Weights.Bin,a_ok: Laws.Bin(base,left),b_ok: Laws.Bin(base,right)) ->
  Laws.Bin(base,Weights.add_bin_with(~each,tag,holes,left,right)):
  Weights.Bin{_,a,b} = left
  Weights.Bin{_,c,d} = right
  (a_seen,b_seen) = a_ok
  (c_seen,d_seen) = b_ok
  (add(base,same,tag,a,c,a_seen,c_seen),add(base,same,tag,b,d,b_seen,d_seen))

def merge_head(~radix: Nat,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~add: EachAt(~radix,~each),
  +base: Nat,+same: {radix == base : Nat},  order: Cmp,+tag: Nat,+holes: Nat,+left: Weights.Bin,+right: Weights.Bin,left_ok: Laws.Bin(base,left),right_ok: Laws.Bin(base,right),
  -take_left: Unit -> +List<Weights.Bin>,-take_both: Unit -> +List<Weights.Bin>,-take_right: Unit -> +List<Weights.Bin>,
  l: Unit -> Laws.Bins(base,take_left(Unit{})),b: Unit -> Laws.Bins(base,take_both(Unit{})),r: Unit -> Laws.Bins(base,take_right(Unit{}))) ->
  Laws.Bins(base,Weights.merge_head_with(~each,order,tag,holes,left,right,take_left,take_both,take_right)):
  match order:
    case LT{}: (left_ok,l(Unit{}))
    case EQ{}: (both(~radix,~each,~add,base,same,tag,holes,left,right,left_ok,right_ok),b(Unit{}))
    case GT{}: (right_ok,r(Unit{}))

def merge_at(~radix: Nat,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~add: EachAt(~radix,~each),
  +base: Nat,+same: {radix == base : Nat},+left: +List<Weights.Bin>,+right: +List<Weights.Bin>,+tag: Nat,
  left_ok: Laws.Bins(base,left),right_ok: Laws.Bins(base,right)) -> Laws.Bins(base,Weights.merge_with(~each,left,right,tag)):
  match left right:
    case Nil{} Nil{}: Unit{}
    case Nil{} Con{_,_}: right_ok
    case Con{_,_} Nil{}: left_ok
    case Con{Weights.Bin{+h,+a,+b},+rest} Con{Weights.Bin{+k,+c,+d},+tail}:
      (+left_head,+left_tail) = left_ok
      (+right_head,+right_tail) = right_ok
      merge_head(~radix,~each,~add,base,same,Nat.cmp(h,k),tag,h,Weights.Bin{h,a,b},Weights.Bin{k,c,d},left_head,right_head,
        _ => Weights.merge_with(~each,rest,right,tag),_ => Weights.merge_with(~each,rest,tail,tag),_ => Weights.merge_with(~each,left,tail,tag),
        _ => merge_at(~radix,~each,~add,base,same,rest,right,tag,left_tail,(right_head,right_tail)),
        _ => merge_at(~radix,~each,~add,base,same,rest,tail,tag,left_tail,right_tail),
        _ => merge_at(~radix,~each,~add,base,same,left,tail,tag,(left_head,left_tail),right_tail))

def Laws.codec_roof_merged_digits_normal(base,each,add,left,right,tag,left_ok,right_ok):
  merge_at(~base,~each,~each_at(~base,~each,~add),base,{==},left,right,tag,left_ok,right_ok)

def merge_call(+left: +List<Weights.Bin>,+right: +List<Weights.Bin>) ->
  {Weights.add(left,right) == Weights.merge_with(~Weights.native_add,left,right,0n) : +List<Weights.Bin>}:
  {==}

def native_at(~radix: Nat,~add: EachAt(~radix,~Weights.native_add),+base: Nat,+same: {radix == base : Nat},
  +left: +List<Weights.Bin>,+right: +List<Weights.Bin>,left_ok: Laws.Bins(base,left),right_ok: Laws.Bins(base,right)) ->
  Laws.Bins(base,Weights.add(left,right)):
  %Equal.sym(+List<Weights.Bin>,Weights.add(left,right),Weights.merge_with(~Weights.native_add,left,right,0n),merge_call(left,right)) :
    Laws.Bins(base,_)
  merge_at(~radix,~Weights.native_add,~add,base,same,left,right,0n,left_ok,right_ok)

def Laws.codec_roof_native_bins_normal(base,add,left,right,left_ok,right_ok):
  native_at(~base,~each_at(~base,~Weights.native_add,~add),base,{==},left,right,left_ok,right_ok)
