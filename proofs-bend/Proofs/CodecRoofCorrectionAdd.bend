import Base
import ./Arithmetic.bend as A
import ./CodecDifference.bend as Difference
import ./CodecRoofCorrectionAddLaws.bend as Laws
import ./CodecRoofRecursiveCorrection.bend as RecursiveProof
import ./CodecRoofRecursiveCorrectionLaws.bend as Recursive

def add_same(+a: Nat,+b: Nat,+x: Nat,+y: Nat,left: {a == x : Nat},right: {b == y : Nat}) ->
  {Nat.add(a,b) == Nat.add(x,y) : Nat}:
  %Equal.sym(Nat,a,x,left) : {Nat.add(_,b) == Nat.add(x,y) : Nat}
  Equal.cong(Nat,Nat,Nat.add(x),b,y,right)

def cancel_penalty(+left: Nat,+right: Nat,+first: Nat,+second: Nat,
  total: {Nat.add(left,first) == Nat.add(right,second) : Nat},
  same: {first == second : Nat}) -> {left == right : Nat}:
  A.cancel_left(second,left,right,
    Equal.trans(Nat,Nat.add(second,left),Nat.add(left,first),Nat.add(second,right),
      Equal.trans(Nat,Nat.add(second,left),Nat.add(left,second),Nat.add(left,first),A.add_comm(second,left),
        Equal.cong(Nat,Nat,Nat.add(left),second,first,Equal.sym(Nat,first,second,same))),
      Equal.trans(Nat,Nat.add(left,first),Nat.add(right,second),Nat.add(second,right),total,A.add_comm(right,second))))

def next(+all: Nat,+first: Nat,+second: Nat,+all_empty: Nat,+all_full: Nat,
  +first_empty: Nat,+second_empty: Nat,+first_full: Nat,+second_full: Nat,
  total_parts: {Nat.add(all,Nat.add(all_empty,all_full)) ==
    Nat.add(Nat.add(first,Nat.add(first_empty,first_full)),Nat.add(second,Nat.add(second_empty,second_full))) : Nat},
  empty_split: {all_empty == Nat.add(first_empty,second_empty) : Nat},
  full_split: {all_full == Nat.add(first_full,second_full) : Nat}) ->
  {all == Nat.add(first,second) : Nat}:
  +penalty = Nat.add(all_empty,all_full)
  +first_penalty = Nat.add(first_empty,first_full)
  +second_penalty = Nat.add(second_empty,second_full)
  +both = Nat.add(first,second)
  +penalties = Nat.add(first_penalty,second_penalty)
  +parts = Nat.add(Nat.add(first,first_penalty),Nat.add(second,second_penalty))
  cancel_penalty(all,both,penalty,penalties,
    Equal.trans(Nat,Nat.add(all,penalty),parts,Nat.add(both,penalties),total_parts,
      Difference.regroup(first,first_penalty,second,second_penalty)),
    Equal.trans(Nat,penalty,Nat.add(Nat.add(first_empty,second_empty),Nat.add(first_full,second_full)),penalties,
      add_same(all_empty,all_full,Nat.add(first_empty,second_empty),Nat.add(first_full,second_full),empty_split,full_split),
      Difference.regroup(first_empty,second_empty,first_full,second_full)))

def Laws.codec_roof_correction_split(D,count,partition,whole,first,second,leaves,rows,within):
  match rows:
    case 0n: leaves
    case 1n++k:
      +ones => +zeros =>
        +bit = U32.shln(1,k)
        +empty = U32.or(zeros,bit)
        +full = U32.or(ones,bit)
        +all = count(whole,1n+k,ones,zeros)
        +left = count(first,1n+k,ones,zeros)
        +right = count(second,1n+k,ones,zeros)
        +ae = count(whole,k,ones,empty)
        +af = count(whole,k,full,zeros)
        +le = count(first,k,ones,empty)
        +lf = count(first,k,full,zeros)
        +re = count(second,k,ones,empty)
        +rf = count(second,k,full,zeros)
        +prior = A.le_step(k,6n,within)
        +old = count(whole,k,ones,zeros)
        +old_left = count(first,k,ones,zeros)
        +old_right = count(second,k,ones,zeros)
        +new = Nat.add(all,Nat.add(ae,af))
        +new_left = Nat.add(left,Nat.add(le,lf))
        +new_right = Nat.add(right,Nat.add(re,rf))
        next(all,left,right,ae,af,le,re,lf,rf,
          Equal.trans(Nat,new,old,Nat.add(new_left,new_right),
            Equal.sym(Nat,old,new,partition(whole,k,ones,zeros,within)),
            Equal.trans(Nat,old,Nat.add(old_left,old_right),Nat.add(new_left,new_right),
              Laws.codec_roof_correction_split(~D,~count,~partition,~whole,~first,~second,~leaves,k,prior)(ones,zeros),
              add_same(old_left,old_right,new_left,new_right,
                partition(first,k,ones,zeros,within),partition(second,k,ones,zeros,within)))),
          Laws.codec_roof_correction_split(~D,~count,~partition,~whole,~first,~second,~leaves,k,prior)(ones,empty),
          Laws.codec_roof_correction_split(~D,~count,~partition,~whole,~first,~second,~leaves,k,prior)(full,zeros))
