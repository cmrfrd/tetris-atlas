import Base

def parity(n: Nat) -> Bool:
  match n:
    case 0n: False{}
    case 1n+p: Bool.not(parity(p))

# A structural remainder modulo five, independent of Base's division kernel.
def mod_five(n: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n: 1n
    case 2n: 2n
    case 3n: 3n
    case 4n: 4n
    case 5n+p: mod_five(p)

def predecessor(n: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p: p

def cancel_left(+a: Nat, +b: Nat, +c: Nat, eq: {Nat.add(a, b) == Nat.add(a, c) : Nat}) -> {b == c : Nat}:
  match a:
    case 0n: eq
    case 1n+p:
      cancel_left(p, b, c, Equal.cong(Nat, Nat, value => predecessor(value), 1n+Nat.add(p, b), 1n+Nat.add(p, c), eq))

def add_zero(n: Nat) -> {Nat.add(n, 0n) == n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      %add_zero(p) : {1n+Nat.add(p, 0n) == 1n+_ : Nat}
      {==}

def add_succ(a: Nat, b: Nat) -> {Nat.add(a, 1n+b) == 1n+Nat.add(a, b) : Nat}:
  match a:
    case 0n: {==}
    case 1n+p:
      %add_succ(p, b) : {1n+Nat.add(p, 1n+b) == 1n+_ : Nat}
      {==}

def add_comm(+a: Nat, +b: Nat) -> {Nat.add(a, b) == Nat.add(b, a) : Nat}:
  match a:
    case 0n: Equal.sym(Nat, Nat.add(b, 0n), b, add_zero(b))
    case 1n+p:
      %Equal.sym(Nat, Nat.add(b, 1n+p), 1n+Nat.add(b, p), add_succ(b, p)) :
        {1n+Nat.add(p, b) == _ : Nat}
      Equal.cong(Nat, Nat, value => 1n+value, Nat.add(p, b), Nat.add(b, p), add_comm(p, b))

def add_assoc(a: Nat, +b: Nat, +c: Nat) ->
  {Nat.add(Nat.add(a, b), c) == Nat.add(a, Nat.add(b, c)) : Nat}:
  match a:
    case 0n: {==}
    case 1n+p:
      %add_assoc(p, b, c) :
        {1n+Nat.add(Nat.add(p, b), c) == 1n+_ : Nat}
      {==}

def max_assoc(+a: Nat, +b: Nat, +c: Nat) ->
  {Nat.max(Nat.max(a, b), c) == Nat.max(a, Nat.max(b, c)) : Nat}:
  match a b c:
    case 0n y z: {==}
    case 1n+x 0n z: {==}
    case 1n+x 1n+y 0n: {==}
    case 1n+x 1n+y 1n+z:
      Equal.cong(Nat, Nat, value => 1n+value,
        Nat.max(Nat.max(x, y), z), Nat.max(x, Nat.max(y, z)),
        max_assoc(x, y, z))

def add_swap(+a: Nat, +b: Nat, +c: Nat) ->
  {Nat.add(a, Nat.add(b, c)) == Nat.add(b, Nat.add(a, c)) : Nat}:
  match a:
    case 0n: {==}
    case 1n+p:
      %Equal.sym(Nat, Nat.add(b, 1n+Nat.add(p, c)), 1n+Nat.add(b, Nat.add(p, c)), add_succ(b, Nat.add(p, c))) :
        {1n+Nat.add(p, Nat.add(b, c)) == _ : Nat}
      Equal.cong(Nat, Nat, value => 1n+value,
        Nat.add(p, Nat.add(b, c)), Nat.add(b, Nat.add(p, c)), add_swap(p, b, c))

def add_left(+offset: Nat, +left: Nat, +right: Nat,
  bound: {Nat.is_le(left, right) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(offset, left), Nat.add(offset, right)) == True{} : Bool}:
  match offset:
    case 0n: bound
    case 1n+p: add_left(p, left, right, bound)

def cancel_le_left(+common: Nat, +left: Nat, +right: Nat,
  bound: {Nat.is_le(Nat.add(common,left),Nat.add(common,right)) == True{} : Bool}) ->
  {Nat.is_le(left,right) == True{} : Bool}:
  match common:
    case 0n: bound
    case 1n+k: cancel_le_left(k,left,right,bound)

def add_right(+left: Nat, +right: Nat, +offset: Nat,
  bound: {Nat.is_le(left, right) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(left, offset), Nat.add(right, offset)) == True{} : Bool}:
  %Equal.sym(Nat, Nat.add(left, offset), Nat.add(offset, left), add_comm(left, offset)) :
    {Nat.is_le(_, Nat.add(right, offset)) == True{} : Bool}
  %Equal.sym(Nat, Nat.add(right, offset), Nat.add(offset, right), add_comm(right, offset)) :
    {Nat.is_le(Nat.add(offset, left), _) == True{} : Bool}
  add_left(offset, left, right, bound)

def false_type(b: Bool) -> Type:
  match b:
    case False{}: Unit
    case True{}: Empty

def false_true(e: {False{} == True{} : Bool}) -> Empty:
  %e : false_type(_)
  Unit{}

def succ_ne_zero(+n: Nat,zero: {1n+n == 0n : Nat}) -> Empty:
  false_true(Equal.cong(Nat,Bool,k => Nat.is_eq(k,0n),1n+n,0n,zero))

def add_eq_zero(+a: Nat,+b: Nat,zero: {Nat.add(a,b) == 0n : Nat}) -> {a == 0n : Nat} & {b == 0n : Nat}:
  match a:
    case 0n: ({==},zero)
    case 1n+k: Empty.absurd({1n+k == 0n : Nat} & {b == 0n : Nat},succ_ne_zero(Nat.add(k,b),zero))

def left_of_add_eq_zero(+a: Nat,+b: Nat,zero: {Nat.add(a,b) == 0n : Nat}) -> {a == 0n : Nat}:
  Pair.fst({a == 0n : Nat},{b == 0n : Nat},add_eq_zero(a,b,zero))

def right_of_add_eq_zero(+a: Nat,+b: Nat,zero: {Nat.add(a,b) == 0n : Nat}) -> {b == 0n : Nat}:
  Pair.snd({a == 0n : Nat},{b == 0n : Nat},add_eq_zero(a,b,zero))

def zero_le(n: Nat) -> {Nat.is_le(0n, n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p: {==}

def le_step(+a: Nat, +b: Nat, proof: {Nat.is_le(a, b) == True{} : Bool}) ->
  {Nat.is_le(a, 1n+b) == True{} : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+p: {==}
    case 1n+p 0n: Empty.absurd({Nat.is_le(1n+p, 1n) == True{} : Bool}, false_true(proof))
    case 1n+p 1n+q: le_step(p, q, proof)

def le_trans(+a: Nat, +b: Nat, +c: Nat,
  ab: {Nat.is_le(a, b) == True{} : Bool}, bc: {Nat.is_le(b, c) == True{} : Bool}) ->
  {Nat.is_le(a, c) == True{} : Bool}:
  match a b c:
    case 0n _ k: zero_le(k)
    case 1n+p 0n k: Empty.absurd({Nat.is_le(1n+p, k) == True{} : Bool}, false_true(ab))
    case 1n+p 1n+q 0n: Empty.absurd({Nat.is_le(1n+p, 0n) == True{} : Bool}, false_true(bc))
    case 1n+p 1n+q 1n+r: le_trans(p, q, r, ab, bc)

def le_refl(n: Nat) -> {Nat.is_le(n, n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p: le_refl(p)

def lt_succ_le(+left: Nat, +right: Nat, less: {Nat.is_lt(left, right) == True{} : Bool}) ->
  {Nat.is_le(1n+left, right) == True{} : Bool}:
  match left right:
    case 0n 0n: less
    case 0n 1n+k: zero_le(k)
    case 1n+k 0n: less
    case 1n+k 1n+r: lt_succ_le(k, r, less)

def succ_le_lt(+a: Nat,+b: Nat,within: {Nat.is_le(1n+a,b) == True{} : Bool}) ->
  {Nat.is_lt(a,b) == True{} : Bool}:
  match a b:
    case 0n 0n: within
    case 0n 1n+k: {==}
    case 1n+k 0n: within
    case 1n+k 1n+j: succ_le_lt(k,j,within)

def sub_le(+a: Nat, +b: Nat) -> {Nat.is_le(Nat.sub(a, b), a) == True{} : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+p: {==}
    case 1n+p 0n: le_refl(1n+p)
    case 1n+p 1n+q: le_step(Nat.sub(p, q), p, sub_le(p, q))

# Subtracting an addend from a sum recovers the other addend.
def sub_zero(+n: Nat) -> {Nat.sub(n, 0n) == n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p: {==}

def subtract_added(+skip: Nat, +id: Nat) ->
  {Nat.sub(Nat.add(skip, id), id) == skip : Nat}:
  match id:
    case 0n:
      %Equal.sym(Nat, Nat.add(skip, 0n), skip, add_zero(skip)) :
        {Nat.sub(_, 0n) == skip : Nat}
      sub_zero(skip)
    case 1n+p:
      %Equal.sym(Nat, Nat.add(skip, 1n+p), 1n+Nat.add(skip, p), add_succ(skip, p)) :
        {Nat.sub(_, 1n+p) == skip : Nat}
      subtract_added(skip, p)

def sub_partition(+height: Nat, +shift: Nat, within: {Nat.is_le(shift, height) == True{} : Bool}) ->
  {Nat.add(shift, Nat.sub(height, shift)) == height : Nat}:
  match height shift:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({Nat.add(1n+k, 0n) == 0n : Nat}, false_true(within))
    case 1n+k 0n: {==}
    case 1n+k 1n+j:
      Equal.cong(Nat, Nat, n => 1n+n, Nat.add(j, Nat.sub(k, j)), k, sub_partition(k, j, within))

def positive_difference(+height: Nat, +shift: Nat, within: {Nat.is_le(1n+shift, height) == True{} : Bool}) ->
  {Nat.is_lt(0n, Nat.sub(height, shift)) == True{} : Bool}:
  match height shift:
    case 0n _: within
    case 1n+k 0n: {==}
    case 1n+k 1n+j: positive_difference(k, j, within)

def le_lt(+column: Nat, +limit: Nat, within: {Nat.is_le(column,limit) == True{} : Bool}) ->
  {Nat.is_lt(column,1n+limit) == True{} : Bool}:
  match column limit:
    case 0n _: {==}
    case 1n+p 0n: Empty.absurd({Nat.is_lt(1n+p,1n) == True{} : Bool}, false_true(within))
    case 1n+p 1n+q: le_lt(p,q,within)

def RowCut(+row: Nat, +height: Nat) -> Data:
  Either<&2, &2, {Nat.is_lt(row, height) == True{} : Bool},
    {Nat.is_le(height, row) == True{} : Bool}>

def cut(+row: Nat, +height: Nat) -> RowCut(row, height):
  match row height:
    case _ 0n: Inr{{==}}
    case 0n 1n+h: Inl{{==}}
    case 1n+r 1n+h: cut(r, h)

def le_left(+a: Nat, +b: Nat, +c: Nat, eq: {a == b : Nat}, proof: {Nat.is_le(a, c) == True{} : Bool}) ->
  {Nat.is_le(b, c) == True{} : Bool}:
  %eq : {Nat.is_le(_, c) == True{} : Bool}
  proof

def le_right(+a: Nat, +b: Nat, +c: Nat, eq: {b == c : Nat}, proof: {Nat.is_le(a, b) == True{} : Bool}) ->
  {Nat.is_le(a, c) == True{} : Bool}:
  %eq : {Nat.is_le(a, _) == True{} : Bool}
  proof

def le_sub(+b: Nat, +c: Nat, +a: Nat, proof: {Nat.is_le(Nat.add(a, b), c) == True{} : Bool}) ->
  {Nat.is_le(a, Nat.sub(c, b)) == True{} : Bool}:
  match b c:
    case 0n 0n: le_left(Nat.add(a, 0n), a, 0n, add_zero(a), proof)
    case 0n 1n+q: le_left(Nat.add(a, 0n), a, 1n+q, add_zero(a), proof)
    case 1n+p 0n:
      Empty.absurd({Nat.is_le(a, 0n) == True{} : Bool},
        false_true(le_left(Nat.add(a, 1n+p), 1n+Nat.add(a, p), 0n, add_succ(a, p), proof)))
    case 1n+p 1n+q:
      le_sub(p, q, a, le_left(Nat.add(a, 1n+p), 1n+Nat.add(a, p), 1n+q, add_succ(a, p), proof))

def and_false(value: Bool) -> {False{} == Bool.and(value,False{}) : Bool}:
  match value:
    case False{}: {==}
    case True{}: {==}

def min_threshold(+count: Nat,+left: Nat,+right: Nat) ->
  {Nat.is_le(count,Nat.min(left,right)) == Bool.and(Nat.is_le(count,left),Nat.is_le(count,right)) : Bool}:
  match count left right:
    case 0n left right:
      %Equal.sym(Bool,Nat.is_le(0n,Nat.min(left,right)),True{},zero_le(Nat.min(left,right))) :
        {_ == Bool.and(Nat.is_le(0n,left),Nat.is_le(0n,right)) : Bool}
      %Equal.sym(Bool,Nat.is_le(0n,left),True{},zero_le(left)) : {True{} == Bool.and(_,Nat.is_le(0n,right)) : Bool}
      Equal.sym(Bool,Nat.is_le(0n,right),True{},zero_le(right))
    case 1n+_ 0n _: {==}
    case 1n+_ 1n+_ 0n: and_false(Nat.is_le(count,left))
    case 1n+k 1n+a 1n+b: min_threshold(k,a,b)

def min_le_l(+a: Nat, +b: Nat) -> {Nat.is_le(Nat.min(a, b), a) == True{} : Bool}:
  match a b:
    case 0n _: {==}
    case 1n+p 0n: zero_le(1n+p)
    case 1n+p 1n+q: min_le_l(p, q)

def min_le_r(+a: Nat, +b: Nat) -> {Nat.is_le(Nat.min(a, b), b) == True{} : Bool}:
  match a b:
    case 0n k: zero_le(k)
    case 1n+p 0n: {==}
    case 1n+p 1n+q: min_le_r(p, q)

def min_lower(+k: Nat, +a: Nat, +b: Nat,
  ka: {Nat.is_le(k, a) == True{} : Bool}, kb: {Nat.is_le(k, b) == True{} : Bool}) ->
  {Nat.is_le(k, Nat.min(a, b)) == True{} : Bool}:
  match k a b:
    case 0n a b: zero_le(Nat.min(a, b))
    case 1n+p 0n b: Empty.absurd({Nat.is_le(1n+p, Nat.min(0n, b)) == True{} : Bool}, false_true(ka))
    case 1n+p 1n+a 0n: Empty.absurd({Nat.is_le(1n+p, Nat.min(1n+a, 0n)) == True{} : Bool}, false_true(kb))
    case 1n+p 1n+a 1n+b: min_lower(p, a, b, ka, kb)

def min_mono(+a: Nat, +b: Nat, +c: Nat, +d: Nat,
  ac: {Nat.is_le(a, c) == True{} : Bool}, bd: {Nat.is_le(b, d) == True{} : Bool}) ->
  {Nat.is_le(Nat.min(a, b), Nat.min(c, d)) == True{} : Bool}:
  min_lower(Nat.min(a, b), c, d,
    le_trans(Nat.min(a, b), a, c, min_le_l(a, b), ac),
    le_trans(Nat.min(a, b), b, d, min_le_r(a, b), bd))

def max_of_le(+a: Nat,+b: Nat,ordered: {Nat.is_le(a,b) == True{} : Bool}) -> {Nat.max(a,b) == b : Nat}:
  match a b:
    case 0n _: {==}
    case 1n+k 0n: Empty.absurd({1n+k == 0n : Nat},false_true(ordered))
    case 1n++x 1n++y: Equal.cong(Nat,Nat,n => 1n+n,Nat.max(x,y),y,max_of_le(x,y,ordered))

# Equal bounds determine a natural number exactly.
def le_antisymm(+a: Nat, +b: Nat,
  ab: {Nat.is_le(a, b) == True{} : Bool}, ba: {Nat.is_le(b, a) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+p: Empty.absurd({0n == 1n+p : Nat}, false_true(ba))
    case 1n+p 0n: Empty.absurd({1n+p == 0n : Nat}, false_true(ab))
    case 1n+p 1n+q: Equal.cong(Nat, Nat, value => 1n+value, p, q, le_antisymm(p, q, ab, ba))

def regroup(+a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {Nat.add(Nat.add(a, b), Nat.add(c, d)) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}:
  %Equal.sym(Nat, Nat.add(Nat.add(a, b), Nat.add(c, d)), Nat.add(a, Nat.add(b, Nat.add(c, d))),
    add_assoc(a, b, Nat.add(c, d))) : {_ == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(a, c), Nat.add(b, d)), Nat.add(a, Nat.add(c, Nat.add(b, d))),
    add_assoc(a, c, Nat.add(b, d))) : {Nat.add(a, Nat.add(b, Nat.add(c, d))) == _ : Nat}
  %add_swap(b, c, d) : {Nat.add(a, Nat.add(b, Nat.add(c, d))) == Nat.add(a, _) : Nat}
  {==}

def add_bounds(+a: Nat,+b: Nat,+c: Nat,+d: Nat,ab: {Nat.is_le(a,b) == True{} : Bool},cd: {Nat.is_le(c,d) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(a,c),Nat.add(b,d)) == True{} : Bool}:
  le_trans(Nat.add(a,c),Nat.add(b,c),Nat.add(b,d),add_right(a,b,c,ab),add_left(b,c,d,cd))

def add_equal(+a: Nat, +b: Nat, +c: Nat, +d: Nat, ab: {a == b : Nat}, cd: {c == d : Nat}) ->
  {Nat.add(a,c) == Nat.add(b,d) : Nat}:
  %ab : {Nat.add(a,c) == Nat.add(_,d) : Nat}
  Equal.cong(Nat,Nat,v => Nat.add(a,v),c,d,cd)

# Shared by first-loss coefficients and codec weights.
def mul_zero(n: Nat) -> {Nat.mul(n,0n) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: mul_zero(k)

def omit_zero_term(+total: Nat,+value: Nat,+extra: Nat,
  sum: {total == Nat.add(value,extra) : Nat},zero: {extra == 0n : Nat}) -> {total == value : Nat}:
  %Equal.sym(Nat,total,Nat.add(value,extra),sum) : {_ == value : Nat}
  %Equal.sym(Nat,extra,0n,zero) : {Nat.add(value,_) == value : Nat}
  add_zero(value)

def mul_sum(+a: Nat, +b: Nat, +w: Nat) ->
  {Nat.mul(Nat.add(a,b),w) == Nat.add(Nat.mul(a,w),Nat.mul(b,w)) : Nat}:
  match a:
    case 0n: {==}
    case 1n++k:
      %Equal.sym(Nat,Nat.mul(Nat.add(k,b),w),Nat.add(Nat.mul(k,w),Nat.mul(b,w)),mul_sum(k,b,w)) :
        {Nat.add(w,_) == Nat.add(Nat.add(w,Nat.mul(k,w)),Nat.mul(b,w)) : Nat}
      Equal.sym(Nat,Nat.add(Nat.add(w,Nat.mul(k,w)),Nat.mul(b,w)),
        Nat.add(w,Nat.add(Nat.mul(k,w),Nat.mul(b,w))),add_assoc(w,Nat.mul(k,w),Nat.mul(b,w)))

def mul_assoc(+a: Nat, +b: Nat, +c: Nat) -> {Nat.mul(Nat.mul(a, b), c) == Nat.mul(a, Nat.mul(b, c)) : Nat}:
  match a:
    case 0n: {==}
    case 1n+p:
      Equal.trans(Nat, Nat.mul(Nat.add(b, Nat.mul(p, b)), c), Nat.add(Nat.mul(b, c), Nat.mul(Nat.mul(p, b), c)),
        Nat.add(Nat.mul(b, c), Nat.mul(p, Nat.mul(b, c))), mul_sum(b, Nat.mul(p, b), c),
        Equal.cong(Nat, Nat, value => Nat.add(Nat.mul(b, c), value), Nat.mul(Nat.mul(p, b), c), Nat.mul(p, Nat.mul(b, c)), mul_assoc(p, b, c)))
