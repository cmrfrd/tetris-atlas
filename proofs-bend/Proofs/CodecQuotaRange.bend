import Base
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Eq
import ./CodecFiniteSum.bend as FiniteProof
import ./CodecFiniteSumLaws.bend as Finite
import ./CodecQuotaRangeLaws.bend as Laws

def eq_self(n: Nat) -> {Nat.is_eq(n,n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: eq_self(k)

def later(+first: Nat,+left: Nat) -> {Nat.is_eq(first,Nat.add(first,1n+left)) == False{} : Bool}:
  match first:
    case 0n: {==}
    case 1n+k: later(k,left)

def eq_before(+at: Nat,+target: Nat,prior: {Nat.is_lt(target,at) == True{} : Bool}) ->
  {Nat.is_eq(at,target) == False{} : Bool}:
  match at target:
    case 0n 0n: Empty.absurd({True{} == False{} : Bool},A.false_true(prior))
    case 0n 1n+_: {==}
    case 1n+_ 0n: {==}
    case 1n+a 1n+t: eq_before(a,t,prior)

def lt_grows(+target: Nat,+at: Nat,prior: {Nat.is_lt(target,at) == True{} : Bool}) ->
  {Nat.is_lt(target,1n+at) == True{} : Bool}:
  match target at:
    case 0n _: {==}
    case 1n+_ 0n: Empty.absurd({Nat.is_lt(target,1n) == True{} : Bool},A.false_true(prior))
    case 1n+t 1n+a: lt_grows(t,a,prior)

def none_before(+left: Nat,+first: Nat,+target: Nat,+value: Nat,+prior: {Nat.is_lt(target,first) == True{} : Bool}) ->
  {Finite.sum(~Nat,~Laws.Target,~Laws.select,Laws.inclusive(left,first),Laws.Target{target,value}) == 0n : Nat}:
  match left:
    case 0n:
      %Equal.sym(Bool,Nat.is_eq(first,target),False{},eq_before(first,target,prior)) : {Nat.add(Bool.pick(Nat,_,value,0n),0n) == 0n : Nat}
      {==}
    case 1n++k:
      +rest = Finite.sum(~Nat,~Laws.Target,~Laws.select,Laws.inclusive(k,1n+first),Laws.Target{target,value})
      %Equal.sym(Bool,Nat.is_eq(first,target),False{},eq_before(first,target,prior)) : {Nat.add(Bool.pick(Nat,_,value,0n),rest) == 0n : Nat}
      none_before(k,1n+first,target,value,lt_grows(target,first,prior))

def Laws.codec_quota_range_select(left,first,offset,value):
  match left offset:
    case 0n 0n:
      %Equal.sym(Nat,Nat.add(first,0n),first,A.add_zero(first)) : {Nat.add(Bool.pick(Nat,Nat.is_eq(first,_),value,0n),0n) == value : Nat}
      %Equal.sym(Bool,Nat.is_eq(first,first),True{},eq_self(first)) : {Nat.add(Bool.pick(Nat,_,value,0n),0n) == value : Nat}
      A.add_zero(value)
    case 0n 1n+p:
      %Equal.sym(Bool,Nat.is_eq(first,Nat.add(first,1n+p)),False{},later(first,p)) :
        {Nat.add(Bool.pick(Nat,_,value,0n),0n) == 0n : Nat}
      {==}
    case 1n++k 0n:
      +tail = Laws.inclusive(k,1n+first)
      %Equal.sym(Nat,Nat.add(first,0n),first,A.add_zero(first)) :
        {Nat.add(Bool.pick(Nat,Nat.is_eq(first,_),value,0n),Finite.sum(~Nat,~Laws.Target,~Laws.select,tail,Laws.Target{_,value})) == value : Nat}
      +rest = Finite.sum(~Nat,~Laws.Target,~Laws.select,tail,Laws.Target{first,value})
      %Equal.sym(Bool,Nat.is_eq(first,first),True{},eq_self(first)) : {Nat.add(Bool.pick(Nat,_,value,0n),rest) == value : Nat}
      Equal.trans(Nat,Nat.add(value,rest),Nat.add(value,0n),value,
        Equal.cong(Nat,Nat,n => Nat.add(value,n),rest,0n,none_before(k,1n+first,first,value,A.le_lt(first,first,A.le_refl(first)))),
        A.add_zero(value))
    case 1n++k 1n++p:
      +tail = Laws.inclusive(k,1n+first)
      +wanted = Nat.add(first,1n+p)
      +rest = Finite.sum(~Nat,~Laws.Target,~Laws.select,tail,Laws.Target{wanted,value})
      +expected = Bool.pick(Nat,Nat.is_le(p,k),value,0n)
      %Equal.sym(Bool,Nat.is_eq(first,wanted),False{},later(first,p)) : {Nat.add(Bool.pick(Nat,_,value,0n),rest) == expected : Nat}
      %Equal.sym(Nat,wanted,Nat.add(1n+first,p),A.add_succ(first,p)) :
        {Finite.sum(~Nat,~Laws.Target,~Laws.select,tail,Laws.Target{_,value}) == expected : Nat}
      Laws.codec_quota_range_select(k,1n+first,p,value)
