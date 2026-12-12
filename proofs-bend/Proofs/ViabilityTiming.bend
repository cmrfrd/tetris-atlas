# 18. Tetris as a controlled process
import Base
import ./ViabilityClasses.bend as V
import ../Tetris/Equality.bend as E

# At an intermediate cut, keep the exact set that can finish the bag
# into the requested refill target, or approximate it by whole classes.
# B can include a remaining mask. Keep the mask in g to avoid mixing
# different draw obligations. The two domains need not coincide.
def peers(~B: Data, ~mid: +List<B>, ~g: B -> Nat, ~tail: V.Bag(~B), ~m: V.Mode,
  +xs: +List<B>, +b: B) -> Bool:
  V.approve(~B,~mid,~g,~tail,~m,xs,g(b))

def via(~B: Data, ~mid: +List<B>, ~head: V.Bag(~B), ~test: V.Bag(~B), +xs: +List<B>, +b: B) -> Bool:
  head(V.select(~+List<B>,~B,~test,xs,mid),b)

# Lift any comparison that holds on the intermediate domain through
# the exact prefix. This requires no monotonicity of the class tests.
def lift(~B: Data, ~mid: +List<B>, ~head: V.Bag(~B), ~a: V.Bag(~B), ~b: V.Bag(~B),
  mono: V.Monotone(~B,~head),
  pass: @+xs: +List<B> -> @+ys: +List<B> -> V.Sub(~B,xs,ys) -> @+x: B -> @+hit: E.Member(B,x,mid) ->
    {a(xs,x) == True{} : Bool} -> {b(ys,x) == True{} : Bool}) ->
  V.Preserves(~B,~via(~B,~mid,~head,~a),~via(~B,~mid,~head,~b)):
  xs => ys => sub => mono(V.select(~+List<B>,~B,~a,xs,mid),V.select(~+List<B>,~B,~b,ys,mid),
    x => found => V.both(E.Member(B,x,mid),{a(xs,x) == True{} : Bool},
      E.Member(B,x,V.select(~+List<B>,~B,~b,ys,mid)),V.selected(~+List<B>,~B,~a,xs,mid,x,found),
      hit => yes =>
        +listed = hit
        V.keep(~+List<B>,~B,~b,ys,mid,x,listed,pass(xs,ys,sub,x,listed,yes))))

# Guarantees: removing the internal lower test can only add responses.
# Why it matters: an admitted board itself is among its tested peers.
law viability_cut_lower:
  for ~B: Data
  for ~mid: +List<B>
  for ~g: B -> Nat
  for ~head: V.Bag(~B)
  for ~tail: V.Bag(~B)
  for prefix: V.Monotone(~B,~head)
  for suffix: V.Monotone(~B,~tail)
  V.Preserves(~B,~via(~B,~mid,~head,~peers(~B,~mid,~g,~tail,~V.Lower{})),~via(~B,~mid,~head,~tail))
def viability_cut_lower(B,mid,g,head,tail,prefix,suffix):
  lift(~B,~mid,~head,~peers(~B,~mid,~g,~tail,~V.Lower{}),~tail,prefix,
    xs => ys => sub => x => hit => yes =>
      suffix(xs,ys,sub,x,V.lower_at(~B,~mid,~g,~tail,xs,g(x),yes,x,hit,{==})))

# Guarantees: removing the internal upper test can only remove responses.
# Why it matters: an actual successful board can witness its own class.
law viability_cut_upper:
  for ~B: Data
  for ~mid: +List<B>
  for ~g: B -> Nat
  for ~head: V.Bag(~B)
  for ~tail: V.Bag(~B)
  for prefix: V.Monotone(~B,~head)
  for suffix: V.Monotone(~B,~tail)
  V.Preserves(~B,~via(~B,~mid,~head,~tail),~via(~B,~mid,~head,~peers(~B,~mid,~g,~tail,~V.Upper{})))
def viability_cut_upper(B,mid,g,head,tail,prefix,suffix):
  lift(~B,~mid,~head,~tail,~peers(~B,~mid,~g,~tail,~V.Upper{}),prefix,
    xs => ys => sub => x => hit => yes =>
      V.introduce(~B,~mid,~g,~tail,~V.Upper{},ys,g(x),x,hit,{==},suffix(xs,ys,sub,x,yes)))

# Collapse an intermediate approximation inside a bag; compare the
# outer updates at equal numbers of whole bags, with the same features.
# Guarantees: working exactly between refills tightens both bounds at
# every round, including the common class-count stabilization bound.
law viability_refill_bounds:
  for ~B: Data
  for ~d: +List<B>
  for ~f: B -> Nat
  for ~ids: +List<Nat>
  for ~cover: V.Covers(~B,~d,~f,ids)
  for ~mid: +List<B>
  for ~g: B -> Nat
  for ~head: V.Bag(~B)
  for ~tail: V.Bag(~B)
  for ~prefix: V.Monotone(~B,~head)
  for ~suffix: V.Monotone(~B,~tail)
  for +n: Nat
  V.Sub(~B,
    V.region(~B,~d,~f,~via(~B,~mid,~head,~peers(~B,~mid,~g,~tail,~V.Lower{})),~V.Lower{},ids,n),
    V.region(~B,~d,~f,~via(~B,~mid,~head,~tail),~V.Lower{},ids,n)) &
  V.Sub(~B,
    V.region(~B,~d,~f,~via(~B,~mid,~head,~tail),~V.Upper{},ids,n),
    V.region(~B,~d,~f,~via(~B,~mid,~head,~peers(~B,~mid,~g,~tail,~V.Upper{})),~V.Upper{},ids,n))
def viability_refill_bounds(B,d,f,ids,cover,mid,g,head,tail,prefix,suffix,n):
  (V.viability_refine_lower(~B,~d,
    ~via(~B,~mid,~head,~peers(~B,~mid,~g,~tail,~V.Lower{})),~via(~B,~mid,~head,~tail),
    ~viability_cut_lower(~B,~mid,~g,~head,~tail,prefix,suffix),~f,~f,
    ~(a => b => x => y => same => same),~ids,~cover,ids,n),
   V.viability_refine_upper(~B,~d,
    ~via(~B,~mid,~head,~tail),~via(~B,~mid,~head,~peers(~B,~mid,~g,~tail,~V.Upper{})),
    ~viability_cut_upper(~B,~mid,~g,~head,~tail,prefix,suffix),~f,~f,
    ~(a => b => x => y => same => same),~ids,~cover,ids,n))
