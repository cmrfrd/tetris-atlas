import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./BoardCodec.bend as Ref
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofDenseLaws.bend as Laws
import ./CodecWide.bend as O
import ./CodecWideRoute.bend as Route
import ./CodecWideSelect.bend as Select
import ./CodecWideSelectLaws.bend as Wide

def not_below(+quota: Nat, +whole: Digits.Number, +part: Digits.Number, +total: Nat, +count: Nat,
  whole_exact: {Values.value(1n+quota,whole) == total : Nat}, part_exact: {Values.value(1n+quota,part) == count : Nat},
  whole_ok: Sub.Valid(1n+quota,11n,whole), part_ok: Sub.Valid(1n+quota,11n,part),
  bound: {Nat.is_le(count,total) == True{} : Bool}) -> {Digits.lt(whole,part) == False{} : Bool}:
  +base : Nat = 1n+quota
  +compare = Equal.cong(Cmp,Bool,value => Cmp.is_lt(value),Digits.cmp(whole,part),
    Nat.cmp(Values.value(base,whole),Values.value(base,part)),
    Values.codec_digits_compare_exact(quota,11n,whole,part,whole_ok,part_ok))
  +a = Values.value(base,whole)
  +b = Values.value(base,part)
  +first = Equal.cong(Nat,Bool,n => Nat.is_lt(n,b),a,total,whole_exact)
  +second = Equal.cong(Nat,Bool,n => Nat.is_lt(total,n),b,count,part_exact)
  Equal.trans(Bool,Digits.lt(whole,part),Nat.is_lt(a,b),False{},compare,
    Equal.trans(Bool,Nat.is_lt(a,b),Nat.is_lt(total,b),False{},first,
      Equal.trans(Bool,Nat.is_lt(total,b),Nat.is_lt(total,count),False{},second,O.not_less(total,count,bound))))

def bound_order(+quota: Nat, +whole: Digits.Number, +part: Digits.Number, +total: Nat, +count: Nat,
  whole_ok: Wide.Weight(1n+quota,11n,whole,total), part_ok: Wide.Weight(1n+quota,11n,part,count),
  bound: {Nat.is_le(count,total) == True{} : Bool}) -> {Digits.lt(whole,part) == False{} : Bool}:
  (value,valid) = whole_ok
  (removed,canonical) = part_ok
  not_below(quota,whole,part,total,count,value,removed,valid,canonical,bound)

def finish_leftover(+base: Nat, +out: Digits.Number, +whole: Nat, +part: Nat, +count: Nat, +rest: Nat,
  total: {whole == Nat.add(count,rest) : Nat}, used: {part == count : Nat},
  shift: {Values.value(base,out) == Nat.sub(whole,part) : Nat} & Sub.Valid(base,11n,out)) ->
  Wide.Weight(base,11n,out,rest):
  (exact,canonical) = shift
  +a = Nat.sub(whole,part)
  +b = Nat.sub(Nat.add(count,rest),part)
  +c = Nat.sub(Nat.add(count,rest),count)
  +first = Equal.cong(Nat,Nat,n => Nat.sub(n,part),whole,Nat.add(count,rest),total)
  +second = Equal.cong(Nat,Nat,n => Nat.sub(Nat.add(count,rest),n),part,count,used)
  (Equal.trans(Nat,Values.value(base,out),a,rest,exact,
    Equal.trans(Nat,a,b,rest,first,Equal.trans(Nat,b,c,rest,second,Ref.shifted_sub(count,rest)))),canonical)

def leftover(+quota: Nat, +whole: Digits.Number, +part: Digits.Number, +count: Nat, +rest: Nat,
  +whole_ok: Wide.Weight(1n+quota,11n,whole,Nat.add(count,rest)), +part_ok: Wide.Weight(1n+quota,11n,part,count)) ->
  Wide.Weight(1n+quota,11n,Digits.subtract_at(1n+quota,whole,part,0n),rest):
  (+total,+valid) = whole_ok
  (+used,+fit) = part_ok
  +base : Nat = 1n+quota
  +a = Values.value(base,whole)
  +b = Values.value(base,part)
  +sum = Nat.add(count,rest)
  +fits = A.le_right(b,sum,a,Equal.sym(Nat,a,sum,total),
    A.le_left(count,b,sum,Equal.sym(Nat,b,count,used),O.le_append(count,rest)))
  finish_leftover(base,Digits.subtract_at(base,whole,part,0n),a,b,count,rest,total,used,
    Route.shifted_index(quota,11n,whole,part,valid,fit,O.not_less(a,b,fits)))

def commute_weight(+base: Nat, +value: Digits.Number, +a: Nat, +b: Nat,
  weight: Wide.Weight(base,11n,value,Nat.add(a,b))) -> Wide.Weight(base,11n,value,Nat.add(b,a)):
  %A.add_comm(a,b) : Wide.Weight(base,11n,value,_)
  weight

def Laws.codec_roof_dense_kept_exact(quota,all,loss,retained,removed,all_ok,loss_ok):
  leftover(quota,all,loss,removed,retained,commute_weight(1n+quota,all,retained,removed,all_ok),loss_ok)

def left_guard(+base: Nat, +all: Digits.Number, +loss: Digits.Number, +left: Digits.Number, +removed: Digits.Number,
  canonical: Sub.Valid(base,11n,removed), all_fit: {Digits.lt(all,left) == False{} : Bool},
  loss_fit: {Digits.lt(loss,removed) == False{} : Bool}, left_fit: {Digits.lt(left,removed) == False{} : Bool}) ->
  {Dense.split_allowed(base,all,loss,left,removed) == True{} : Bool}:
  %Equal.sym(Bool,Digits.valid_through_at(base,11n,removed),True{},canonical) :
    {Bool.and(_,Bool.and(Bool.not(Digits.lt(all,left)),Bool.and(Bool.not(Digits.lt(loss,removed)),Bool.not(Digits.lt(left,removed))))) == True{} : Bool}
  %Equal.sym(Bool,Digits.lt(all,left),False{},all_fit) :
    {Bool.and(Bool.not(_),Bool.and(Bool.not(Digits.lt(loss,removed)),Bool.not(Digits.lt(left,removed)))) == True{} : Bool}
  %Equal.sym(Bool,Digits.lt(loss,removed),False{},loss_fit) :
    {Bool.and(Bool.not(_),Bool.not(Digits.lt(left,removed))) == True{} : Bool}
  %Equal.sym(Bool,Digits.lt(left,removed),False{},left_fit) : {Bool.not(_) == True{} : Bool}
  {==}

def answer(+base: Nat, +all: Digits.Number, +loss: Digits.Number, +left: Digits.Number, +removed: Digits.Number,
  left_ok: {Dense.split_allowed(base,all,loss,left,removed) == True{} : Bool},
  right_ok: {Digits.lt(Digits.subtract_at(base,all,left,0n),Digits.subtract_at(base,loss,removed,0n)) == False{} : Bool}) ->
  {Dense.split_at(base,Dense.Mass{all,loss},left,Upper.Exact{removed}) ==
    Dense.Found{Dense.Fork{Dense.Mass{left,removed},
      Dense.Mass{Digits.subtract_at(base,all,left,0n),Digits.subtract_at(base,loss,removed,0n)}}} : Dense.Outcome<Dense.Fork>}:
  +z : Dense.Mass = Dense.Mass{left,removed}
  +r = Digits.subtract_at(base,all,left,0n)
  +d = Digits.subtract_at(base,loss,removed,0n)
  +o : Dense.Mass = Dense.Mass{r,d}
  +found : Dense.Outcome<Dense.Fork> = Dense.Found{Dense.Fork{z,o}}
  %Equal.sym(Bool,Dense.split_allowed(base,all,loss,left,removed),True{},left_ok) :
    {Dense.split_left(base,_,Dense.Mass{all,loss},z) == found : Dense.Outcome<Dense.Fork>}
  %Equal.sym(Bool,Digits.lt(r,d),False{},right_ok) : {Dense.split_right(Bool.not(_),z,o) == found : Dense.Outcome<Dense.Fork>}
  {==}

def canonical(+base: Nat, +value: Digits.Number, +count: Nat, weight: Wide.Weight(base,11n,value,count)) ->
  Sub.Valid(base,11n,value):
  (_,valid) = weight
  valid

def answer_checked(+quota: Nat, +all: Digits.Number, +loss: Digits.Number, +left: Digits.Number, +zero_loss: Digits.Number,
  +zero_kept: Nat, +zero_removed: Nat, +one_kept: Nat, +one_removed: Nat,
  +all_ok: Wide.Weight(1n+quota,11n,all,Nat.add(Nat.add(zero_kept,zero_removed),Nat.add(one_kept,one_removed))),
  +loss_ok: Wide.Weight(1n+quota,11n,loss,Nat.add(zero_removed,one_removed)),
  +left_ok: Wide.Weight(1n+quota,11n,left,Nat.add(zero_kept,zero_removed)),
  +zero_loss_ok: Wide.Weight(1n+quota,11n,zero_loss,zero_removed),
  +right_ok: Wide.Weight(1n+quota,11n,Digits.subtract_at(1n+quota,all,left,0n),Nat.add(one_kept,one_removed)),
  +right_loss_ok: Wide.Weight(1n+quota,11n,Digits.subtract_at(1n+quota,loss,zero_loss,0n),one_removed)) ->
  {Dense.split_at(1n+quota,Dense.Mass{all,loss},left,Upper.Exact{zero_loss}) ==
    Dense.Found{Dense.Fork{Dense.Mass{left,zero_loss},
      Dense.Mass{Digits.subtract_at(1n+quota,all,left,0n),Digits.subtract_at(1n+quota,loss,zero_loss,0n)}}} : Dense.Outcome<Dense.Fork>}
  & (Wide.Weight(1n+quota,11n,Digits.subtract_at(1n+quota,all,left,0n),Nat.add(one_kept,one_removed))
    & Wide.Weight(1n+quota,11n,Digits.subtract_at(1n+quota,loss,zero_loss,0n),one_removed)):
  +base : Nat = 1n+quota
  +z = Nat.add(zero_kept,zero_removed)
  +o = Nat.add(one_kept,one_removed)
  +d = Nat.add(zero_removed,one_removed)
  +lz = bound_order(quota,all,left,Nat.add(z,o),z,all_ok,left_ok,O.le_append(z,o))
  +dz = bound_order(quota,loss,zero_loss,d,zero_removed,loss_ok,zero_loss_ok,O.le_append(zero_removed,one_removed))
  +zw = bound_order(quota,left,zero_loss,z,zero_removed,left_ok,zero_loss_ok,O.le_right_term(zero_kept,zero_removed))
  +rw = bound_order(quota,Digits.subtract_at(base,all,left,0n),Digits.subtract_at(base,loss,zero_loss,0n),
    o,one_removed,right_ok,right_loss_ok,O.le_right_term(one_kept,one_removed))
  (answer(base,all,loss,left,zero_loss,left_guard(base,all,loss,left,zero_loss,canonical(base,zero_loss,zero_removed,zero_loss_ok),lz,dz,zw),rw),
    (right_ok,right_loss_ok))

def Laws.codec_roof_dense_split_exact(quota,all,loss,left,zero_loss,zero_kept,zero_removed,one_kept,one_removed,
  all_ok,loss_ok,left_ok,zero_loss_ok):
  answer_checked(quota,all,loss,left,zero_loss,zero_kept,zero_removed,one_kept,one_removed,all_ok,loss_ok,left_ok,zero_loss_ok,
    leftover(quota,all,left,Nat.add(zero_kept,zero_removed),Nat.add(one_kept,one_removed),all_ok,left_ok),
    leftover(quota,loss,zero_loss,zero_removed,one_removed,loss_ok,zero_loss_ok))
