import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecDigitAddition.bend as Add
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofCorrectionLaws.bend as Laws
import ./CodecRoofDense.bend as Difference
import ./CodecRoofDenseLaws.bend as Split
import ./CodecRoofDenseBudget.bend as BudgetProofs
import ./CodecRoofDenseBudgetLaws.bend as Budget
import ./CodecRoofUnion.bend as Union
import ./CodecRoofUnionLaws.bend as Ref
import ./CodecWide.bend as Order
import ./CodecWideSelectLaws.bend as Wide

def penalty(+quota: Nat,+whole: Digits.Number,+empty: Digits.Number,+full: Digits.Number,
  +kept: Nat,+miss: Nat,+filled: Nat,enough: {Nat.is_le(1n,quota) == True{} : Bool},
  total: Wide.Weight(1n+quota,11n,whole,Nat.add(kept,Nat.add(miss,filled))),
  left: Wide.Weight(1n+quota,11n,empty,miss), right: Wide.Weight(1n+quota,11n,full,filled)) ->
  Wide.Weight(1n+quota,11n,Digits.add_at(1n+quota,empty,full),Nat.add(miss,filled)):
  (all,whole_ok) = total
  (a,empty_ok) = left
  (b,full_ok) = right
  +base : Nat = 1n+quota
  +combined = Digits.add_at(base,empty,full)
  +charge = Values.value(base,combined)
  +p = Values.value(base,empty)
  +q = Values.value(base,full)
  +loss = Nat.add(miss,filled)
  +top = Values.value(base,whole)
  +sum = Equal.trans(Nat,charge,Nat.add(p,q),loss,Values.codec_digits_add_exact(quota,empty,full),
    Equal.trans(Nat,Nat.add(p,q),Nat.add(miss,q),loss,
      Equal.cong(Nat,Nat,z => Nat.add(z,q),p,miss,a),Equal.cong(Nat,Nat,z => Nat.add(miss,z),q,filled,b)))
  +limit = A.le_right(loss,Nat.add(kept,loss),top,Equal.sym(Nat,top,Nat.add(kept,loss),all),Order.le_right_term(kept,loss))
  (sum,Budget.codec_digits_budget_by_value(quota,11n,1n,combined,whole,
    Add.add_valid(quota,11n,empty,full,enough,empty_ok,full_ok),whole_ok,
    A.le_left(loss,charge,top,Equal.sym(Nat,charge,loss,sum),limit)))

def accepted(+base: Nat, cmp: Cmp, +whole: Digits.Number, +loss: Digits.Number,
  safe: {Cmp.is_lt(cmp) == False{} : Bool}) ->
  {Bound.exact_difference_at(base,cmp,whole,loss) == Upper.Exact{Digits.subtract_at(base,whole,loss,0n)} : Upper.Receipt}:
  match cmp:
    case LT{}: Empty.absurd({Upper.Unsupported{} == Upper.Exact{Digits.subtract_at(base,whole,loss,0n)} : Upper.Receipt},
      A.false_true(Equal.sym(Bool,True{},False{},safe)))
    case EQ{}: {==}
    case GT{}: {==}

def restore_total(+base: Nat,+number: Digits.Number,+whole: Nat,+kept: Nat,+empty: Nat,+full: Nat,
  partition: {whole == Nat.add(kept,Nat.add(empty,full)) : Nat}, exact: Wide.Weight(base,11n,number,whole)) ->
  Wide.Weight(base,11n,number,Nat.add(kept,Nat.add(empty,full))):
  %partition : Wide.Weight(base,11n,number,_)
  exact

def native_correct(+quota: Nat,+whole: Digits.Number,+empty: Digits.Number,+full: Digits.Number,
  +kept: Nat,+miss: Nat,+filled: Nat,
  +total: Wide.Weight(1n+quota,11n,whole,Nat.add(kept,Nat.add(miss,filled))),
  +loss: Wide.Weight(1n+quota,11n,Digits.add_at(1n+quota,empty,full),Nat.add(miss,filled))) ->
  {Bound.correct_at(1n+quota,Upper.Exact{whole},_ => Upper.Exact{empty},_ => Upper.Exact{full}) ==
    Upper.Exact{Digits.subtract_at(1n+quota,whole,Digits.add_at(1n+quota,empty,full),0n)} : Upper.Receipt} &
  Wide.Weight(1n+quota,11n,Digits.subtract_at(1n+quota,whole,Digits.add_at(1n+quota,empty,full),0n),kept):
  +base : Nat = 1n+quota
  +charge = Nat.add(miss,filled)
  +combined = Digits.add_at(base,empty,full)
  (accepted(base,Digits.cmp(whole,combined),whole,combined,
    Difference.bound_order(quota,whole,combined,Nat.add(kept,charge),charge,total,loss,Order.le_right_term(kept,charge))),
   Split.codec_roof_dense_kept_exact(quota,whole,combined,kept,charge,total,loss))

def Laws.codec_roof_row_correct_native(D,classify,weight,quota,items,whole,empty,full,enough,total,missing,filled):
  +base : Nat = 1n+quota
  +keep = Ref.class_mass(~D,~classify,~weight,Ref.Mixed{},items)
  +miss = Ref.class_mass(~D,~classify,~weight,Ref.Missing{},items)
  +fill = Ref.class_mass(~D,~classify,~weight,Ref.Filled{},items)
  +mass = restore_total(base,whole,Ref.total(~D,~weight,items),keep,miss,fill,Union.row_partition(~D,~classify,~weight,items),total)
  native_correct(quota,whole,empty,full,keep,miss,fill,mass,penalty(quota,whole,empty,full,keep,miss,fill,enough,mass,missing,filled))

def with_number(+base: Nat,+kept: Nat,
  +whole: Digits.Number,+empty: Digits.Number,+full: Digits.Number,+number: Digits.Number,
  known: {Bound.correct_at(base,Upper.Exact{whole},_ => Upper.Exact{empty},_ => Upper.Exact{full}) == Upper.Exact{number} : Upper.Receipt}
    & Wide.Weight(base,11n,number,kept)) ->
  Laws.Corrected(base,kept,Upper.Exact{whole},Upper.Exact{empty},Upper.Exact{full},
    Bound.correct_at(base,Upper.Exact{whole},_ => Upper.Exact{empty},_ => Upper.Exact{full})):
  (number,known)

def Laws.codec_roof_partitioned_correction(quota,kept,miss,fill,count,whole,empty,full,enough,partition,total,missing,filled):
  match whole empty full:
    case Upper.Deferred{} _ _: {==}
    case Upper.Unsupported{} _ _: {==}
    case Upper.Exact{_} Upper.Deferred{} _: {==}
    case Upper.Exact{_} Upper.Unsupported{} _: {==}
    case Upper.Exact{_} Upper.Exact{_} Upper.Deferred{}: {==}
    case Upper.Exact{_} Upper.Exact{_} Upper.Unsupported{}: {==}
    case Upper.Exact{+a} Upper.Exact{+b} Upper.Exact{+c}:
      +base : Nat = 1n+quota
      +number = Digits.subtract_at(base,a,Digits.add_at(base,b,c),0n)
      +mass = restore_total(base,a,count,kept,miss,fill,partition,total)
      with_number(base,kept,a,b,c,number,
        native_correct(quota,a,b,c,kept,miss,fill,mass,penalty(quota,a,b,c,kept,miss,fill,enough,mass,missing,filled)))

def Laws.codec_roof_row_correct_receipt(D,classify,weight,quota,items,whole,empty,full,enough,total,missing,filled):
  Laws.codec_roof_partitioned_correction(quota,Ref.class_mass(~D,~classify,~weight,Ref.Mixed{},items),
    Ref.class_mass(~D,~classify,~weight,Ref.Missing{},items),Ref.class_mass(~D,~classify,~weight,Ref.Filled{},items),
    Ref.total(~D,~weight,items),whole,empty,full,enough,Union.row_partition(~D,~classify,~weight,items),total,missing,filled)
