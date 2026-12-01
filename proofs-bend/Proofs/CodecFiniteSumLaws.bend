import Base

# 329. Swapping finite weighted enumerations

def sum(~T: Data,~C: Data,~weight: C -> T -> Nat,items: +List<T>,+context: C) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(weight(context,head),sum(~T,~C,~weight,tail,context))

def row(~X: Data,~Y: Data,~C: Data,~weight: C -> X -> Y -> Nat,columns: +List<Y>,+x: X,+context: C) -> Nat:
  match columns:
    case Nil{}: 0n
    case Con{y,tail}: Nat.add(weight(context,x,y),row(~X,~Y,~C,~weight,tail,x,context))

def rows(~X: Data,~Y: Data,~C: Data,~weight: C -> X -> Y -> Nat,items: +List<X>,+columns: +List<Y>,+context: C) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{x,tail}: Nat.add(row(~X,~Y,~C,~weight,columns,x,context),rows(~X,~Y,~C,~weight,tail,columns,context))

# Guarantees: two finite sums over fixed populations give the same result in either order.
# Why it matters: grouping by quotas can be exchanged with enumerating labelled row words.
law codec_finite_sum_swap:
  for ~X: Data
  for ~Y: Data
  for ~C: Data
  for ~weight: C -> X -> Y -> Nat
  for +items: +List<X>
  for +columns: +List<Y>
  for +context: C
  {rows(~X,~Y,~C,~weight,items,columns,context) ==
    rows(~Y,~X,~C,~c => y => x => weight(c,x,y),columns,items,context) : Nat}

# Guarantees: changing term weights by a pointwise equality preserves the exact finite sum.
# Why it matters: a per-row or per-group counting identity can be lifted without materializing an extra population.
law codec_finite_sum_cong:
  for ~T: Data
  for ~C: Data
  for ~before: C -> T -> Nat
  for ~after: C -> T -> Nat
  for ~same: @+context: C -> @+item: T -> {before(context,item) == after(context,item) : Nat}
  for +items: +List<T>
  for +context: C
  {sum(~T,~C,~before,items,context) == sum(~T,~C,~after,items,context) : Nat}

# Guarantees: the sum on an appended population is the sum of the two original populations.
# Why it matters: an explicit bit-word enumeration splits into two disjoint prefix cases.
law codec_finite_sum_append:
  for ~T: Data
  for ~C: Data
  for ~weight: C -> T -> Nat
  for +a: +List<T>
  for +b: +List<T>
  for +context: C
  {sum(~T,~C,~weight,List.append(&2,T,a,b),context) == Nat.add(sum(~T,~C,~weight,a,context),sum(~T,~C,~weight,b,context)) : Nat}

# Guarantees: a constant multiplier can be taken outside a finite sum.
# Why it matters: the constant transition score on a row group multiplies its physical cardinality.
law codec_finite_sum_factor:
  for ~T: Data
  for ~C: Data
  for ~weight: C -> T -> Nat
  for ~factor: C -> Nat
  for +items: +List<T>
  for +context: C
  {sum(~T,~C,~c => item => Nat.mul(factor(c),weight(c,item)),items,context) ==
    Nat.mul(factor(context),sum(~T,~C,~weight,items,context)) : Nat}

# Guarantees: projecting the context for every term is equivalent to projecting once for the whole sum.
# Why it matters: a physical row query may share its restriction with an existing counted tree.
law codec_finite_sum_context:
  for ~T: Data
  for ~C: Data
  for ~R: Data
  for ~view: C -> R
  for ~weight: R -> T -> Nat
  for +items: +List<T>
  for +context: C
  {sum(~T,~C,~c => item => weight(view(c),item),items,context) == sum(~T,~R,~weight,items,view(context)) : Nat}
