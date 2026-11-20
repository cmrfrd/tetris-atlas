import Base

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

def add_swap(+a: Nat, +b: Nat, +c: Nat) ->
  {Nat.add(a, Nat.add(b, c)) == Nat.add(b, Nat.add(a, c)) : Nat}:
  match a:
    case 0n: {==}
    case 1n+p:
      %Equal.sym(Nat, Nat.add(b, 1n+Nat.add(p, c)), 1n+Nat.add(b, Nat.add(p, c)), add_succ(b, Nat.add(p, c))) :
        {1n+Nat.add(p, Nat.add(b, c)) == _ : Nat}
      Equal.cong(Nat, Nat, value => 1n+value,
        Nat.add(p, Nat.add(b, c)), Nat.add(b, Nat.add(p, c)), add_swap(p, b, c))

def false_type(b: Bool) -> Type:
  match b:
    case False{}: Unit
    case True{}: Empty

def false_true(e: {False{} == True{} : Bool}) -> Empty:
  %e : false_type(_)
  Unit{}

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
