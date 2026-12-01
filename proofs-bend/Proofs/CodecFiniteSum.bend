import Base
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Sum
import ./CodecWide.bend as Math
import ./CodecConvolution.bend as Conv
import ./CodecFiniteSumLaws.bend as Laws

def no_rows(~X: Data,~Y: Data,~C: Data,~weight: C -> X -> Y -> Nat,+columns: +List<Y>,+context: C) ->
  {0n == Laws.rows(~Y,~X,~C,~c => y => x => weight(c,x,y),columns,[],context) : Nat}:
  match columns:
    case Nil{}: {==}
    case Con{_,tail}: no_rows(~X,~Y,~C,~weight,tail,context)

def first_row(~X: Data,~Y: Data,~C: Data,~weight: C -> X -> Y -> Nat,+columns: +List<Y>,+x: X,+items: +List<X>,+context: C) ->
  {Laws.rows(~Y,~X,~C,~c => y => a => weight(c,a,y),columns,Con{x,items},context) ==
    Nat.add(Laws.row(~X,~Y,~C,~weight,columns,x,context),Laws.rows(~Y,~X,~C,~c => y => a => weight(c,a,y),columns,items,context)) : Nat}:
  match columns:
    case Nil{}: {==}
    case Con{+y,+tail}:
      +one = weight(context,x,y)
      +others = Laws.row(~Y,~X,~C,~c => y => a => weight(c,a,y),items,y,context)
      +later_one = Laws.row(~X,~Y,~C,~weight,tail,x,context)
      +later_others = Laws.rows(~Y,~X,~C,~c => y => a => weight(c,a,y),tail,items,context)
      +remainder = Laws.rows(~Y,~X,~C,~c => y => a => weight(c,a,y),tail,Con{x,items},context)
      +first = Nat.add(one,others)
      Equal.trans(Nat,Nat.add(first,remainder),Nat.add(first,Nat.add(later_one,later_others)),
        Nat.add(Nat.add(one,later_one),Nat.add(others,later_others)),
        Equal.cong(Nat,Nat,n => Nat.add(first,n),remainder,Nat.add(later_one,later_others),
          first_row(~X,~Y,~C,~weight,tail,x,items,context)),
        A.regroup(one,others,later_one,later_others))

def Laws.codec_finite_sum_swap(X,Y,C,weight,items,columns,context):
  match items:
    case Nil{}: no_rows(~X,~Y,~C,~weight,columns,context)
    case Con{+head,+tail}:
      +first = Laws.row(~X,~Y,~C,~weight,columns,head,context)
      +rest = Laws.rows(~X,~Y,~C,~weight,tail,columns,context)
      +transposed = Laws.rows(~Y,~X,~C,~c => y => x => weight(c,x,y),columns,tail,context)
      +mixed = Laws.rows(~Y,~X,~C,~c => y => x => weight(c,x,y),columns,Con{head,tail},context)
      Equal.trans(Nat,Nat.add(first,rest),Nat.add(first,transposed),mixed,
        Equal.cong(Nat,Nat,n => Nat.add(first,n),rest,transposed,Laws.codec_finite_sum_swap(~X,~Y,~C,~weight,tail,columns,context)),
        Equal.sym(Nat,mixed,Nat.add(first,transposed),first_row(~X,~Y,~C,~weight,columns,head,tail,context)))

def Laws.codec_finite_sum_cong(T,C,before,after,same,items,context):
  match items:
    case Nil{}: {==}
    case Con{+head,+tail}:
      Sum.sum_exact(before(context,head),Laws.sum(~T,~C,~before,tail,context),after(context,head),Laws.sum(~T,~C,~after,tail,context),
        same(context,head),Laws.codec_finite_sum_cong(~T,~C,~before,~after,~same,tail,context))

def Laws.codec_finite_sum_append(T,C,weight,a,b,context):
  match a:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +value = weight(context,head)
      +left = Laws.sum(~T,~C,~weight,tail,context)
      +right = Laws.sum(~T,~C,~weight,b,context)
      %Equal.sym(Nat,Nat.add(Nat.add(value,left),right),Nat.add(value,Nat.add(left,right)),A.add_assoc(value,left,right)) :
        {Nat.add(value,Laws.sum(~T,~C,~weight,List.append(&2,T,tail,b),context)) == _ : Nat}
      Equal.cong(Nat,Nat,n => Nat.add(value,n),Laws.sum(~T,~C,~weight,List.append(&2,T,tail,b),context),Nat.add(left,right),
        Laws.codec_finite_sum_append(~T,~C,~weight,tail,b,context))

def Laws.codec_finite_sum_factor(T,C,weight,factor,items,context):
  match items:
    case Nil{}: Equal.sym(Nat,Nat.mul(factor(context),0n),0n,Conv.mul_zero(factor(context)))
    case Con{+head,+tail}:
      +first = weight(context,head)
      +scale = factor(context)
      +plain = Laws.sum(~T,~C,~weight,tail,context)
      +scaled = Laws.sum(~T,~C,~c => item => Nat.mul(factor(c),weight(c,item)),tail,context)
      +next = Nat.add(Nat.mul(scale,first),Nat.mul(scale,plain))
      +whole = Nat.mul(scale,Nat.add(first,plain))
      Equal.trans(Nat,Nat.add(Nat.mul(scale,first),scaled),next,whole,
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(scale,first),n),scaled,Nat.mul(scale,plain),
          Laws.codec_finite_sum_factor(~T,~C,~weight,~factor,tail,context)),
        Equal.sym(Nat,whole,next,Math.mul_right_sum(scale,first,plain)))

def Laws.codec_finite_sum_context(T,C,R,view,weight,items,context):
  match items:
    case Nil{}: {==}
    case Con{+head,+tail}:
      Equal.cong(Nat,Nat,n => Nat.add(weight(view(context),head),n),
        Laws.sum(~T,~C,~c => item => weight(view(c),item),tail,context),Laws.sum(~T,~R,~weight,tail,view(context)),
        Laws.codec_finite_sum_context(~T,~C,~R,~view,~weight,tail,context))
