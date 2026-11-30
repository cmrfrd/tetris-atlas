import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecRoofBandDecision.bend as Band

def fold(~C: Data,~one: @+index: C -> @+bin: Weights.Bin -> Nat,+index: C,bins: +List<Weights.Bin>) -> Nat:
  match bins:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(one(index,head),fold(~C,~one,index,tail))

def join_heads(~C: Data,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~radix: C -> Nat,
  ~one: @+index: C -> @+bin: Weights.Bin -> Nat,
  ~same_label: @+index: C -> @+n: Nat -> @+a: Digits.Number -> @+b: Digits.Number -> @+c: Digits.Number -> @+d: Digits.Number ->
    {one(index,Weights.add_bin_with(~each,radix(index),n,Weights.Bin{n,a,b},Weights.Bin{n,c,d})) ==
      Nat.add(one(index,Weights.Bin{n,a,b}),one(index,Weights.Bin{n,c,d})) : Nat},
  +index: C,+n: Nat,+m: Nat,+a: Digits.Number,+b: Digits.Number,+c: Digits.Number,+d: Digits.Number,same: {n == m : Nat}) ->
  {one(index,Weights.add_bin_with(~each,radix(index),n,Weights.Bin{n,a,b},Weights.Bin{m,c,d})) ==
    Nat.add(one(index,Weights.Bin{n,a,b}),one(index,Weights.Bin{m,c,d})) : Nat}:
  +joined = one(index,Weights.add_bin_with(~each,radix(index),n,Weights.Bin{n,a,b},Weights.Bin{m,c,d}))
  +first = one(index,Weights.Bin{n,a,b})
  +second = one(index,Weights.Bin{n,c,d})
  +both = Nat.add(first,one(index,Weights.Bin{m,c,d}))
  Equal.trans(Nat,joined,Nat.add(first,second),both,same_label(index,n,a,b,c,d),
    Equal.cong(Nat,Nat,label => Nat.add(first,one(index,Weights.Bin{label,c,d})),n,m,same))

def merge_step(~C: Data,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~radix: C -> Nat,
  ~one: @+index: C -> @+bin: Weights.Bin -> Nat,
  ~same_label: @+index: C -> @+n: Nat -> @+a: Digits.Number -> @+b: Digits.Number -> @+c: Digits.Number -> @+d: Digits.Number ->
    {one(index,Weights.add_bin_with(~each,radix(index),n,Weights.Bin{n,a,b},Weights.Bin{n,c,d})) ==
      Nat.add(one(index,Weights.Bin{n,a,b}),one(index,Weights.Bin{n,c,d})) : Nat},
  +index: C, +order: Cmp,
  +n: Nat, +m: Nat, +x: Digits.Number, +y: Digits.Number, +u: Digits.Number, +v: Digits.Number,
  +ls: +List<Weights.Bin>, +rs: +List<Weights.Bin>,
  +take_l: +List<Weights.Bin>, +take_both: +List<Weights.Bin>, +take_r: +List<Weights.Bin>,
  +cmp: {Nat.cmp(n,m) == order : Cmp},
  l_ok: {fold(~C,~one,index, take_l) == Nat.add(fold(~C,~one,index, ls), fold(~C,~one,index, Con{Weights.Bin{m,u,v},rs})) : Nat},
  both_ok: {fold(~C,~one,index, take_both) == Nat.add(fold(~C,~one,index, ls), fold(~C,~one,index, rs)) : Nat},
  r_ok: {fold(~C,~one,index, take_r) == Nat.add(fold(~C,~one,index, Con{Weights.Bin{n,x,y},ls}), fold(~C,~one,index, rs)) : Nat}) ->
  {fold(~C,~one,index, Weights.merge_head_with(~each,order,radix(index), n, Weights.Bin{n,x,y}, Weights.Bin{m,u,v},
      _ => take_l, _ => take_both, _ => take_r)) ==
    Nat.add(fold(~C,~one,index, Con{Weights.Bin{n,x,y},ls}), fold(~C,~one,index, Con{Weights.Bin{m,u,v},rs})) : Nat}:
  match order:
    case LT{}:
      +a = one(index, Weights.Bin{n,x,y})
      +b = fold(~C,~one,index, ls)
      +c = fold(~C,~one,index, Con{Weights.Bin{m,u,v},rs})
      Equal.trans(Nat, Nat.add(a, fold(~C,~one,index,take_l)), Nat.add(a,Nat.add(b,c)), Nat.add(Nat.add(a,b),c),
        Equal.cong(Nat,Nat, n => Nat.add(a,n), fold(~C,~one,index,take_l), Nat.add(b,c), l_ok),
        Equal.sym(Nat, Nat.add(Nat.add(a,b),c), Nat.add(a,Nat.add(b,c)), A.add_assoc(a,b,c)))
    case GT{}:
      +a = fold(~C,~one,index, Con{Weights.Bin{n,x,y},ls})
      +b = one(index, Weights.Bin{m,u,v})
      +c = fold(~C,~one,index, rs)
      Equal.trans(Nat, Nat.add(b, fold(~C,~one,index,take_r)), Nat.add(b,Nat.add(a,c)), Nat.add(a,Nat.add(b,c)),
        Equal.cong(Nat,Nat, n => Nat.add(b,n), fold(~C,~one,index,take_r), Nat.add(a,c), r_ok),
        A.add_swap(b,a,c))
    case EQ{}:
      +same = Band.eq_nat_sound(n,m,Equal.cong(Cmp,Bool,order => Cmp.is_eq(order),Nat.cmp(n,m),EQ{},cmp))
      +a = one(index, Weights.Bin{n,x,y})
      +b = one(index, Weights.Bin{m,u,v})
      +c = fold(~C,~one,index, ls)
      +d = fold(~C,~one,index, rs)
      +joined = one(index, Weights.add_bin_with(~each,radix(index),n,Weights.Bin{n,x,y},Weights.Bin{m,u,v}))
      +tail = fold(~C,~one,index, take_both)
      Equal.trans(Nat, Nat.add(joined,tail), Nat.add(Nat.add(a,b),Nat.add(c,d)), Nat.add(Nat.add(a,c),Nat.add(b,d)),
        Equal.trans(Nat, Nat.add(joined,tail), Nat.add(joined,Nat.add(c,d)), Nat.add(Nat.add(a,b),Nat.add(c,d)),
          Equal.cong(Nat,Nat, n => Nat.add(joined,n), tail, Nat.add(c,d), both_ok),
          Equal.cong(Nat,Nat, n => Nat.add(n,Nat.add(c,d)), joined, Nat.add(a,b),
            join_heads(~C,~each,~radix,~one,~same_label,index,n,m,x,y,u,v,same))),
        A.regroup(a,b,c,d))

def merge_fold(~C: Data,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~radix: C -> Nat,
  ~one: @+index: C -> @+bin: Weights.Bin -> Nat,
  ~same_label: @+index: C -> @+n: Nat -> @+a: Digits.Number -> @+b: Digits.Number -> @+c: Digits.Number -> @+d: Digits.Number ->
    {one(index,Weights.add_bin_with(~each,radix(index),n,Weights.Bin{n,a,b},Weights.Bin{n,c,d})) ==
      Nat.add(one(index,Weights.Bin{n,a,b}),one(index,Weights.Bin{n,c,d})) : Nat},
  +index: C,+left: +List<Weights.Bin>,+right: +List<Weights.Bin>) ->
  {fold(~C,~one,index,Weights.merge_with(~each,left,right,radix(index))) ==
    Nat.add(fold(~C,~one,index,left),fold(~C,~one,index,right)) : Nat}:
  match left right:
    case Nil{} Nil{}: {==}
    case Nil{} Con{_,_}: {==}
    case Con{_,_} Nil{}: Equal.sym(Nat, Nat.add(fold(~C,~one,index,left),0n), fold(~C,~one,index,left),
      A.add_zero(fold(~C,~one,index,left)))
    case Con{Weights.Bin{+n,+a,+b},+ls} Con{Weights.Bin{+m,+c,+d},+rs}:
      merge_step(~C,~each,~radix,~one,~same_label,index,Nat.cmp(n,m), n, m, a, b, c, d, ls, rs,
        Weights.merge_with(~each,ls,right,radix(index)), Weights.merge_with(~each,ls,rs,radix(index)), Weights.merge_with(~each,left,rs,radix(index)), {==},
        merge_fold(~C,~each,~radix,~one,~same_label,index,ls,right),
        merge_fold(~C,~each,~radix,~one,~same_label,index,ls,rs),
        merge_fold(~C,~each,~radix,~one,~same_label,index,left,rs))
