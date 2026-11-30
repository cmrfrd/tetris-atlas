import Base
import ./Arithmetic.bend as A

def slot(+holes: Nat, odd: Bool) -> Nat:
  match odd:
    case False{}: Nat.mul(holes,2n)
    case True{}: 1n+Nat.mul(holes,2n)

def paired_match(+left: Nat,+right: Nat,+left_odd: Bool,+right_odd: Bool) ->
  {Nat.is_eq(slot(left,left_odd),slot(right,right_odd)) ==
    Bool.and(Nat.is_eq(left,right),Bool.not(Bool.xor(left_odd,right_odd))) : Bool}:
  match left right left_odd right_odd:
    case 0n 0n False{} False{}: {==}
    case 0n 0n True{} False{}: {==}
    case 0n 0n False{} True{}: {==}
    case 0n 0n True{} True{}: {==}
    case 0n 1n+k False{} False{}: {==}
    case 0n 1n+k False{} True{}: {==}
    case 0n 1n+k True{} False{}: {==}
    case 0n 1n+k True{} True{}: {==}
    case 1n+k 0n False{} False{}: {==}
    case 1n+k 0n False{} True{}: {==}
    case 1n+k 0n True{} False{}: {==}
    case 1n+k 0n True{} True{}: {==}
    case 1n++p 1n++q False{} False{}: paired_match(p,q,False{},False{})
    case 1n++p 1n++q False{} True{}: paired_match(p,q,False{},True{})
    case 1n++p 1n++q True{} False{}: paired_match(p,q,True{},False{})
    case 1n++p 1n++q True{} True{}: paired_match(p,q,True{},True{})

def double_sum(+value: Nat) -> {Nat.add(value, value) == Nat.double(value) : Nat}:
  match value:
    case 0n: {==}
    case 1n++k:
      Equal.trans(Nat, 1n+Nat.add(k, 1n+k), 2n+Nat.add(k, k), 2n+Nat.double(k),
        Equal.cong(Nat, Nat, n => 1n+n, Nat.add(k, 1n+k), 1n+Nat.add(k, k), A.add_succ(k, k)),
        Equal.cong(Nat, Nat, n => 2n+n, Nat.add(k, k), Nat.double(k), double_sum(k)))

def twice_sum(+value: Nat) -> {Nat.mul(2n,value) == Nat.add(value,value) : Nat}:
  Equal.cong(Nat,Nat,n => Nat.add(value,n),Nat.add(value,0n),value,A.add_zero(value))

def twice_scale(+value: Nat) -> {Nat.mul(2n,value) == Nat.double(value) : Nat}:
  Equal.trans(Nat,Nat.mul(2n,value),Nat.add(value,value),Nat.double(value),twice_sum(value),double_sum(value))

def twice_le(+a: Nat,+b: Nat,+within: {Nat.is_le(a,b) == True{} : Bool}) ->
  {Nat.is_le(Nat.mul(2n,a),Nat.mul(2n,b)) == True{} : Bool}:
  +left = Nat.add(a,a)
  +right = Nat.add(b,b)
  +both = A.le_trans(left,Nat.add(b,a),right,A.add_right(a,b,a,within),A.add_left(b,a,b,within))
  A.le_right(Nat.mul(2n,a),right,Nat.mul(2n,b),Equal.sym(Nat,Nat.mul(2n,b),right,twice_sum(b)),
    A.le_left(left,Nat.mul(2n,a),right,Equal.sym(Nat,Nat.mul(2n,a),left,twice_sum(a)),both))

def mul_two(+value: Nat) -> {Nat.mul(value,2n) == Nat.double(value) : Nat}:
  match value:
    case 0n: {==}
    case 1n++k:
      Equal.cong(Nat,Nat,n => 2n+n,Nat.mul(k,2n),Nat.double(k),mul_two(k))

def extent_step(+value: Nat) -> {Nat.mul(2n,1n+value) == 2n+Nat.mul(value,2n) : Nat}:
  Equal.trans(Nat,Nat.mul(2n,1n+value),2n+Nat.double(value),2n+Nat.mul(value,2n),twice_scale(1n+value),
    Equal.cong(Nat,Nat,n => 2n+n,Nat.double(value),Nat.mul(value,2n),
      Equal.sym(Nat,Nat.mul(value,2n),Nat.double(value),mul_two(value))))

def slot_fits(+holes: Nat,odd: Bool,+width: Nat,
  paired: {Nat.is_le(2n+Nat.mul(holes,2n),width) == True{} : Bool}) ->
  {Nat.is_le(1n+slot(holes,odd),width) == True{} : Bool}:
  match odd:
    case True{}: paired
    case False{}:
      +even : Nat = 1n+Nat.mul(holes,2n)
      A.le_trans(even,1n+even,width,A.le_step(even,even,A.le_refl(even)),paired)
