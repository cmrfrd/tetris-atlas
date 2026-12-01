import Base
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Eq
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofUnion.bend as Union
import ./GameHistory.bend as Arithmetic

def Labels(~D: Data) -> Type:
  @+data: D -> @+holes: Nat -> @+odd: Bool -> Nat

def dot(~D: Data,~counts: Labels(~D),~weight: Labels(~D),+data: D,size: Nat) -> Nat:
  match size:
    case 0n: 0n
    case 1n++k:
      Nat.add(Nat.mul(counts(data,k,False{}),weight(data,k,False{})),
        Nat.add(Nat.mul(counts(data,k,True{}),weight(data,k,True{})),dot(~D,~counts,~weight,data,k)))

def dot_step(~D: Data,~a: Labels(~D),~b: Labels(~D),~weight: Labels(~D),+data: D,+k: Nat,even: {a(data,k,False{}) == b(data,k,False{}) : Nat},
  odd: {a(data,k,True{}) == b(data,k,True{}) : Nat},tail: {dot(~D,~a,~weight,data,k) == dot(~D,~b,~weight,data,k) : Nat}) ->
  {dot(~D,~a,~weight,data,1n+k) == dot(~D,~b,~weight,data,1n+k) : Nat}:
  +e = weight(data,k,False{})
  +o = weight(data,k,True{})
  Eq.sum_exact(Nat.mul(a(data,k,False{}),e),Nat.add(Nat.mul(a(data,k,True{}),o),dot(~D,~a,~weight,data,k)),
    Nat.mul(b(data,k,False{}),e),Nat.add(Nat.mul(b(data,k,True{}),o),dot(~D,~b,~weight,data,k)),
    Equal.cong(Nat,Nat,n => Nat.mul(n,e),a(data,k,False{}),b(data,k,False{}),even),
    Eq.sum_exact(Nat.mul(a(data,k,True{}),o),dot(~D,~a,~weight,data,k),Nat.mul(b(data,k,True{}),o),dot(~D,~b,~weight,data,k),
      Equal.cong(Nat,Nat,n => Nat.mul(n,o),a(data,k,True{}),b(data,k,True{}),odd),tail))

def congruent(~D: Data,~a: Labels(~D),~b: Labels(~D),~weight: Labels(~D),
  ~same: @+data: D -> @+holes: Nat -> @+odd: Bool -> {a(data,holes,odd) == b(data,holes,odd) : Nat},+data: D,size: Nat) ->
  {dot(~D,~a,~weight,data,size) == dot(~D,~b,~weight,data,size) : Nat}:
  match size:
    case 0n: {==}
    case 1n++k:
      dot_step(~D,~a,~b,~weight,data,k,same(data,k,False{}),same(data,k,True{}),congruent(~D,~a,~b,~weight,~same,data,k))

def regroup(+a: Nat,+b: Nat,+c: Nat,+x: Nat,+y: Nat,+z: Nat) ->
  {Nat.add(Nat.add(a,x),Nat.add(Nat.add(b,y),Nat.add(c,z))) == Nat.add(Nat.add(a,Nat.add(b,c)),Nat.add(x,Nat.add(y,z))) : Nat}:
  Equal.sym(Nat,Nat.add(Nat.add(a,Nat.add(b,c)),Nat.add(x,Nat.add(y,z))),Nat.add(Nat.add(a,x),Nat.add(Nat.add(b,y),Nat.add(c,z))),
    Union.regroup_three(a,b,c,x,y,z))

def add_dot(~D: Data,~a: Labels(~D),~b: Labels(~D),~weight: Labels(~D),+data: D,size: Nat) ->
  {dot(~D,~(data => h => p => Nat.add(a(data,h,p),b(data,h,p))),~weight,data,size) == Nat.add(dot(~D,~a,~weight,data,size),dot(~D,~b,~weight,data,size)) : Nat}:
  match size:
    case 0n: {==}
    case 1n++k:
      +x = a(data,k,False{})
      +y = a(data,k,True{})
      +d = b(data,k,False{})
      +e = b(data,k,True{})
      +even = weight(data,k,False{})
      +odd = weight(data,k,True{})
      +u = Nat.mul(x,even)
      +v = Nat.mul(y,odd)
      +s = Nat.mul(d,even)
      +t = Nat.mul(e,odd)
      +left = dot(~D,~a,~weight,data,k)
      +right = dot(~D,~b,~weight,data,k)
      +both = dot(~D,~(data => h => p => Nat.add(a(data,h,p),b(data,h,p))),~weight,data,k)
      +raw = dot(~D,~(data => h => p => Nat.add(a(data,h,p),b(data,h,p))),~weight,data,1n+k)
      +split = Nat.add(Nat.add(u,s),Nat.add(Nat.add(v,t),Nat.add(left,right)))
      Equal.trans(Nat,raw,split,Nat.add(dot(~D,~a,~weight,data,1n+k),dot(~D,~b,~weight,data,1n+k)),
        Eq.sum_exact(Nat.mul(Nat.add(x,d),even),Nat.add(Nat.mul(Nat.add(y,e),odd),both),Nat.add(u,s),Nat.add(Nat.add(v,t),Nat.add(left,right)),
          Arithmetic.mul_add(x,d,even),
          Eq.sum_exact(Nat.mul(Nat.add(y,e),odd),both,Nat.add(v,t),Nat.add(left,right),Arithmetic.mul_add(y,e,odd),add_dot(~D,~a,~b,~weight,data,k))),
        regroup(u,v,left,s,t,right))

def delta(+found: Nat,+actual: Bool,+wanted: Nat,+odd: Bool) -> Nat:
  Bin.indicator(True{},Nat.is_eq(found,wanted),odd,actual)

def picked(~D: Data,~weight: Labels(~D),+data: D,size: Nat,+hole: Nat,+odd: Bool) -> Nat:
  match size:
    case 0n: 0n
    case 1n++k:
      Nat.add(Nat.mul(delta(hole,odd,k,False{}),weight(data,k,False{})),
        Nat.add(Nat.mul(delta(hole,odd,k,True{}),weight(data,k,True{})),picked(~D,~weight,data,k,hole,odd)))

type Route<-found: Nat,-last: Nat> is Data:
  Here{same: {found == last : Nat}}
  Below{different: {Nat.is_eq(found,last) == False{} : Bool},
    previous: {Nat.is_lt(found,last) == True{} : Bool},next: {Nat.is_lt(found,1n+last) == True{} : Bool}}
  Above{different: {Nat.is_eq(found,last) == False{} : Bool},
    previous: {Nat.is_lt(found,last) == False{} : Bool},next: {Nat.is_lt(found,1n+last) == False{} : Bool}}

def step_route(+a: Nat,+b: Nat,path: Route<a,b>) -> Route<1n+a,1n+b>:
  match path:
    case Here{e}: Here{Equal.cong(Nat,Nat,n => 1n+n,a,b,e)}
    case Below{e,lower,wider}: Below{e,lower,wider}
    case Above{e,lower,wider}: Above{e,lower,wider}

def below_zero(n: Nat) -> {Nat.is_lt(n,0n) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+_: {==}

def route(+found: Nat,+last: Nat) -> Route<found,last>:
  match found last:
    case 0n 0n: Here{{==}}
    case 0n 1n+_: Below{{==},{==},{==}}
    case 1n+n 0n: Above{{==},{==},below_zero(n)}
    case 1n+a 1n+b: step_route(a,b,route(a,b))

def self_label(n: Nat) -> {Nat.is_eq(n,n) == True{} : Bool} & {Nat.is_lt(n,n) == False{} : Bool}:
  match n:
    case 0n: ({==},{==})
    case 1n++k: self_label(k)

def parity_case(~D: Data,~weight: Labels(~D),+data: D,+hole: Nat,odd: Bool,+prior: Nat) ->
  {Nat.add(Nat.mul(Bin.indicator(True{},True{},False{},odd),weight(data,hole,False{})),
      Nat.add(Nat.mul(Bin.indicator(True{},True{},True{},odd),weight(data,hole,True{})),prior)) == Nat.add(weight(data,hole,odd),prior) : Nat}:
  match odd:
    case False{}: Equal.cong(Nat,Nat,n => Nat.add(n,prior),Nat.add(weight(data,hole,False{}),0n),weight(data,hole,False{}),A.add_zero(weight(data,hole,False{})))
    case True{}: Equal.cong(Nat,Nat,n => Nat.add(n,prior),Nat.add(weight(data,hole,True{}),0n),weight(data,hole,True{}),A.add_zero(weight(data,hole,True{})))

def one_label(~D: Data,~weight: Labels(~D),+data: D,+hole: Nat,+odd: Bool,+prior: Nat,
  equal: {Nat.is_eq(hole,hole) == True{} : Bool}) ->
  {Nat.add(Nat.mul(delta(hole,odd,hole,False{}),weight(data,hole,False{})),
      Nat.add(Nat.mul(delta(hole,odd,hole,True{}),weight(data,hole,True{})),prior)) == Nat.add(weight(data,hole,odd),prior) : Nat}:
  %Equal.sym(Bool,Nat.is_eq(hole,hole),True{},equal) :
    {Nat.add(Nat.mul(Bin.indicator(True{},_,False{},odd),weight(data,hole,False{})),
      Nat.add(Nat.mul(Bin.indicator(True{},_,True{},odd),weight(data,hole,True{})),prior)) == Nat.add(weight(data,hole,odd),prior) : Nat}
  parity_case(~D,~weight,data,hole,odd,prior)

def out_label(~D: Data,~weight: Labels(~D),+data: D,+h: Nat,+p: Bool,+k: Nat,+prior: Nat,different: {Nat.is_eq(h,k) == False{} : Bool}) ->
  {Nat.add(Nat.mul(delta(h,p,k,False{}),weight(data,k,False{})),Nat.add(Nat.mul(delta(h,p,k,True{}),weight(data,k,True{})),prior)) == prior : Nat}:
  %Equal.sym(Bool,Nat.is_eq(h,k),False{},different) :
    {Nat.add(Nat.mul(Bin.indicator(True{},_,False{},p),weight(data,k,False{})),
      Nat.add(Nat.mul(Bin.indicator(True{},_,True{},p),weight(data,k,True{})),prior)) == prior : Nat}
  {==}

def point_empty(+value: Nat,hole: Nat) -> {0n == Bool.pick(Nat,Nat.is_lt(hole,0n),value,0n) : Nat}:
  match hole:
    case 0n: {==}
    case 1n+_: {==}

def keep_old(~D: Data,~weight: Labels(~D),+data: D,+hole: Nat,+odd: Bool,+k: Nat,+rest: Nat,+fit: Bool,different: {Nat.is_eq(hole,k) == False{} : Bool},
  before: {Nat.is_lt(hole,k) == fit : Bool},after: {Nat.is_lt(hole,1n+k) == fit : Bool},
  prior: {rest == Bool.pick(Nat,Nat.is_lt(hole,k),weight(data,hole,odd),0n) : Nat}) ->
  {Nat.add(Nat.mul(delta(hole,odd,k,False{}),weight(data,k,False{})),
    Nat.add(Nat.mul(delta(hole,odd,k,True{}),weight(data,k,True{})),rest)) == Bool.pick(Nat,Nat.is_lt(hole,1n+k),weight(data,hole,odd),0n) : Nat}:
  +tree = Nat.add(Nat.mul(delta(hole,odd,k,False{}),weight(data,k,False{})),Nat.add(Nat.mul(delta(hole,odd,k,True{}),weight(data,k,True{})),rest))
  Equal.trans(Nat,tree,rest,Bool.pick(Nat,Nat.is_lt(hole,1n+k),weight(data,hole,odd),0n),out_label(~D,~weight,data,hole,odd,k,rest,different),
    Equal.trans(Nat,rest,Bool.pick(Nat,Nat.is_lt(hole,k),weight(data,hole,odd),0n),Bool.pick(Nat,Nat.is_lt(hole,1n+k),weight(data,hole,odd),0n),prior,
      Equal.cong(Bool,Nat,ok => Bool.pick(Nat,ok,weight(data,hole,odd),0n),Nat.is_lt(hole,k),Nat.is_lt(hole,1n+k),
        Equal.trans(Bool,Nat.is_lt(hole,k),fit,Nat.is_lt(hole,1n+k),before,Equal.sym(Bool,Nat.is_lt(hole,1n+k),fit,after)))))

def at_point(~D: Data,~weight: Labels(~D),+data: D,+hole: Nat,+odd: Bool,
  prior: {picked(~D,~weight,data,hole,hole,odd) == Bool.pick(Nat,Nat.is_lt(hole,hole),weight(data,hole,odd),0n) : Nat}, known: {Nat.is_eq(hole,hole) == True{} : Bool} & {Nat.is_lt(hole,hole) == False{} : Bool}) ->
  {picked(~D,~weight,data,1n+hole,hole,odd) ==
    Bool.pick(Nat,Nat.is_lt(hole,1n+hole),weight(data,hole,odd),0n) : Nat}:
  (equal,below) = known
  +rest = picked(~D,~weight,data,hole,hole,odd)
  +need = weight(data,hole,odd)
  +zero = Equal.trans(Nat,rest,Bool.pick(Nat,Nat.is_lt(hole,hole),need,0n),0n,prior,
    Equal.cong(Bool,Nat,fit => Bool.pick(Nat,fit,need,0n),Nat.is_lt(hole,hole),False{},below))
  Equal.trans(Nat,picked(~D,~weight,data,1n+hole,hole,odd),Nat.add(need,rest),
    Bool.pick(Nat,Nat.is_lt(hole,1n+hole),need,0n),one_label(~D,~weight,data,hole,odd,rest,equal),
    Equal.trans(Nat,Nat.add(need,rest),need,Bool.pick(Nat,Nat.is_lt(hole,1n+hole),need,0n),
      Equal.trans(Nat,Nat.add(need,rest),Nat.add(need,0n),need,
        Equal.cong(Nat,Nat,n => Nat.add(need,n),rest,0n,zero),A.add_zero(need)),
      Equal.cong(Bool,Nat,fit => Bool.pick(Nat,fit,need,0n),True{},Nat.is_lt(hole,1n+hole),
        Equal.sym(Bool,Nat.is_lt(hole,1n+hole),True{},A.le_lt(hole,hole,A.le_refl(hole))))))
def move_point(~D: Data,~weight: Labels(~D),+data: D,hole: Nat,+odd: Bool,+k: Nat,equal: {hole == k : Nat}) ->
  @_: {picked(~D,~weight,data,k,hole,odd) == Bool.pick(Nat,Nat.is_lt(hole,k),weight(data,hole,odd),0n) : Nat} ->
    {picked(~D,~weight,data,1n+k,hole,odd) == Bool.pick(Nat,Nat.is_lt(hole,1n+k),weight(data,hole,odd),0n) : Nat}:
  %Equal.sym(Nat,hole,k,equal) :
    @_: {picked(~D,~weight,data,k,_,odd) == Bool.pick(Nat,Nat.is_lt(_,k),weight(data,_,odd),0n) : Nat} ->
      {picked(~D,~weight,data,1n+k,_,odd) == Bool.pick(Nat,Nat.is_lt(_,1n+k),weight(data,_,odd),0n) : Nat}
  candidate => at_point(~D,~weight,data,k,odd,candidate,self_label(k))

def hit_point(~D: Data,~weight: Labels(~D),+data: D,+hole: Nat,+odd: Bool,+k: Nat,equal: {hole == k : Nat},
  prior: {picked(~D,~weight,data,k,hole,odd) == Bool.pick(Nat,Nat.is_lt(hole,k),weight(data,hole,odd),0n) : Nat}) ->
  {picked(~D,~weight,data,1n+k,hole,odd) == Bool.pick(Nat,Nat.is_lt(hole,1n+k),weight(data,hole,odd),0n) : Nat}:
  move_point(~D,~weight,data,hole,odd,k,equal)(prior)

def point_step(~D: Data,~weight: Labels(~D),+data: D,+hole: Nat,+odd: Bool,+k: Nat,path: Route<hole,k>,
  prior: {picked(~D,~weight,data,k,hole,odd) == Bool.pick(Nat,Nat.is_lt(hole,k),weight(data,hole,odd),0n) : Nat}) ->
  {picked(~D,~weight,data,1n+k,hole,odd) == Bool.pick(Nat,Nat.is_lt(hole,1n+k),weight(data,hole,odd),0n) : Nat}:
  match path:
    case Below{different,before,after}: keep_old(~D,~weight,data,hole,odd,k,picked(~D,~weight,data,k,hole,odd),True{},different,before,after,prior)
    case Above{different,before,after}: keep_old(~D,~weight,data,hole,odd,k,picked(~D,~weight,data,k,hole,odd),False{},different,before,after,prior)
    case Here{equal}: hit_point(~D,~weight,data,hole,odd,k,equal,prior)

def point(~D: Data,~weight: Labels(~D),+data: D,size: Nat,+hole: Nat,+odd: Bool) ->
  {picked(~D,~weight,data,size,hole,odd) ==
    Bool.pick(Nat,Nat.is_lt(hole,size),weight(data,hole,odd),0n) : Nat}:
  match size:
    case 0n: point_empty(weight(data,hole,odd),hole)
    case 1n++k:
      point_step(~D,~weight,data,hole,odd,k,route(hole,k),point(~D,~weight,data,k,hole,odd))

def project(~S: Data,~D: Data,~view: @+source: S -> D,~counts: Labels(~D),~old: Labels(~S),~weight: Labels(~D),
  ~same: @+source: S -> @+h: Nat -> @+p: Bool -> {old(source,h,p) == weight(view(source),h,p) : Nat},+source: S,size: Nat) ->
  {dot(~S,~(e => h => p => counts(view(e),h,p)),~old,source,size) == dot(~D,~counts,~weight,view(source),size) : Nat}:
  match size:
    case 0n: {==}
    case 1n++k:
      +target = view(source)
      +a = counts(target,k,False{})
      +b = counts(target,k,True{})
      +e = weight(target,k,False{})
      +o = weight(target,k,True{})
      +x = old(source,k,False{})
      +y = old(source,k,True{})
      +before = dot(~S,~(data => h => p => counts(view(data),h,p)),~old,source,k)
      +after = dot(~D,~counts,~weight,target,k)
      Eq.sum_exact(Nat.mul(a,x),Nat.add(Nat.mul(b,y),before),Nat.mul(a,e),Nat.add(Nat.mul(b,o),after),
        Equal.cong(Nat,Nat,n => Nat.mul(a,n),x,e,same(source,k,False{})),
        Eq.sum_exact(Nat.mul(b,y),before,Nat.mul(b,o),after,
          Equal.cong(Nat,Nat,n => Nat.mul(b,n),y,o,same(source,k,True{})),
          project(~S,~D,~view,~counts,~old,~weight,~same,source,k)))

def readout(~D: Data,~counts: Labels(~D),~weight: Labels(~D),+data: D,remaining: Nat,+holes: Nat,prior: Nat) -> Nat:
  match remaining:
    case 0n: prior
    case 1n+k:
      readout(~D,~counts,~weight,data,k,1n+holes,
        Nat.add(Nat.mul(counts(data,holes,True{}),weight(data,holes,True{})),
          Nat.add(Nat.mul(counts(data,holes,False{}),weight(data,holes,False{})),prior)))

# Native paired readout walks labels upward and prepends odd, then even.
def readout_exact(~D: Data,~counts: Labels(~D),~weight: Labels(~D),+data: D,remaining: Nat,+holes: Nat,+prior: Nat,
  ready: {prior == dot(~D,~counts,~weight,data,holes) : Nat}) ->
  {readout(~D,~counts,~weight,data,remaining,holes,prior) == dot(~D,~counts,~weight,data,Nat.add(remaining,holes)) : Nat}:
  match remaining:
    case 0n: ready
    case 1n++k:
      +e = Nat.mul(counts(data,holes,False{}),weight(data,holes,False{}))
      +o = Nat.mul(counts(data,holes,True{}),weight(data,holes,True{}))
      +previous = dot(~D,~counts,~weight,data,holes)
      +advance = Nat.add(o,Nat.add(e,prior))
      +target = dot(~D,~counts,~weight,data,1n+holes)
      +same = Equal.trans(Nat,advance,Nat.add(o,Nat.add(e,previous)),target,
        Equal.cong(Nat,Nat,n => Nat.add(o,Nat.add(e,n)),prior,previous,ready),A.add_swap(o,e,previous))
      Equal.trans(Nat,readout(~D,~counts,~weight,data,remaining,holes,prior),dot(~D,~counts,~weight,data,Nat.add(k,1n+holes)),
        dot(~D,~counts,~weight,data,1n+Nat.add(k,holes)),
        readout_exact(~D,~counts,~weight,data,k,1n+holes,advance,same),
        Equal.cong(Nat,Nat,n => dot(~D,~counts,~weight,data,n),Nat.add(k,1n+holes),1n+Nat.add(k,holes),A.add_succ(k,holes)))
