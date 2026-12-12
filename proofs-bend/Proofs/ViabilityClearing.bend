# 03. Seven-row viability through clearing and loss
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Occupancy.bend as O
import ./Arithmetic.bend as A
import ./Algebra.bend as Alg
import ./Bits.bend as Bits
import ./WordEquality.bend as Words
import ./Height.bend as Height
import ./Limits.bend as Limits
import ./Occupancy.bend as Occupancy
import ./FilterIndex.bend as Index
import ./Support.bend as Support

def fits(b: G.Board) -> Bool:
  Nat.is_le(G.height(O.rows(b)),7n)

def accepts(out: G.Outcome) -> Bool:
  match out:
    case G.Invalid{}: False{}
    case G.TopOut{}: False{}
    case G.Played{G.State{b,m},count}: fits(b)

def finish(+b: G.Board,m: U32) -> Bool:
  +mask = G.full_rows(b)
  accepts(G.finish(m,G.clear(4n,mask,b,0n,U32.is_zero(mask))))

# Compare the first unequal bit, if any. Thus one call to the pointwise
# agreement premise suffices, including when it is an affine function.
def ext(+n: Nat,+a: Word(n),+b: Word(n),
  same: @+i: Nat -> {C.bit(n,a,i) == C.bit(n,b,i) : Bool}) ->
  {a == b : Word(n)}:
  match n a b:
    case 0n WNil{} WNil{}: {==}
    case 1n++k WCon{False{},+x} WCon{False{},+y}:
      Words.cons(k,False{},x,y,ext(k,x,y,+i => same(1n+i)))
    case 1n++k WCon{True{},+x} WCon{True{},+y}:
      Words.cons(k,True{},x,y,ext(k,x,y,+i => same(1n+i)))
    case 1n++k WCon{False{},+x} WCon{True{},+y}:
      Empty.absurd({WCon{False{},x} == WCon{True{},y} : Word(1n+k)},A.false_true(same(0n)))
    case 1n++k WCon{True{},+x} WCon{False{},+y}:
      Empty.absurd({WCon{True{},x} == WCon{False{},y} : Word(1n+k)},
        A.false_true(Equal.sym(Bool,True{},False{},same(0n))))

def same_cells(+a: U32,+b: U32,
  same: @+i: Nat -> {C.cell(a,i) == C.cell(b,i) : Bool}) ->
  {a == b : U32}:
  match a b:
    case U32{+x} U32{+y}: Words.u32(x,y,ext(32n,x,y,same))

def upper(w: U32) -> U32:
  U32.shrn(w,7n)

def read_upper(+w: U32,+i: Nat) ->
  {C.cell(upper(w),i) == C.cell(w,7n+i) : Bool}:
  %A.add_comm(i,7n) : {C.cell(upper(w),i) == C.cell(w,_) : Bool}
  Index.shrn_cell_index(w,7n,i)

def same_upper(+a: U32,+b: U32,
  agree: @+i: Nat -> {C.cell(a,7n+i) == C.cell(b,7n+i) : Bool}) ->
  {upper(a) == upper(b) : U32}:
  same_cells(upper(a),upper(b),+i =>
    Equal.trans(Bool,C.cell(upper(a),i),C.cell(a,7n+i),C.cell(upper(b),i),read_upper(a,i),
      Equal.trans(Bool,C.cell(a,7n+i),C.cell(b,7n+i),C.cell(upper(b),i),agree(i),
        Equal.sym(Bool,C.cell(upper(b),i),C.cell(b,7n+i),read_upper(b,i)))))

# A splice can read only the old row and its immediate successor.
# Shift each selector separately so the padding stays zero in both.
def splice(+w: U32,+keep: U32) -> U32:
  U32.or(U32.and(w,upper(keep)),U32.and(U32.shr(w),upper(U32.not(keep))))

def projected(+w: U32,+keep: U32) ->
  {upper(G.collapse_col(w,keep)) == splice(upper(w),keep) : U32}:
  +l = U32.and(w,keep)
  +r = U32.and(U32.shr(w),U32.not(keep))
  %Equal.sym(U32,upper(U32.or(l,r)),U32.or(upper(l),upper(r)),Bits.u32_shrn_or(7n,l,r)) :
    {_ == splice(upper(w),keep) : U32}
  %Alg.u32_shrn_and(7n,w,keep) :
    {U32.or(upper(l),upper(r)) == U32.or(_,U32.and(U32.shr(upper(w)),upper(U32.not(keep)))) : U32}
  %Alg.u32_shrn_and(7n,U32.shr(w),U32.not(keep)) :
    {U32.or(upper(l),upper(r)) == U32.or(upper(l),_) : U32}
  {==}

def step(+b: G.Board,+row: Nat) ->
  {upper(O.rows(G.collapse(b,U32.sub(U32.shln(1,row),1)))) ==
   splice(upper(O.rows(b)),U32.sub(U32.shln(1,row),1)) : U32}:
  +keep = U32.sub(U32.shln(1,row),1)
  Equal.trans(U32,upper(O.rows(G.collapse(b,keep))),upper(G.collapse_col(O.rows(b),keep)),
    splice(upper(O.rows(b)),keep),
    Equal.cong(U32,U32,upper,O.rows(G.collapse(b,keep)),G.collapse_col(O.rows(b),keep),Occupancy.collapsed(b,row)),
    projected(O.rows(b),keep))

# The clear schedule depends only on the mask. This projection follows
# the engine even if the mask is arbitrary or the fuel runs out.
def remaining(fuel: Nat,+mask: U32,w: U32,done: Bool) -> U32:
  match fuel done:
    case 0n _: w
    case 1n+n True{}: w
    case 1n+n False{}:
      +keep = U32.sub(U32.shln(1,U32.ctz(mask)),1)
      +next = G.collapse_col(mask,keep)
      remaining(n,next,splice(w,keep),U32.is_zero(next))

def clear_upper(+fuel: Nat,+mask: U32,+b: G.Board,+count: Nat,+done: Bool) ->
  {upper(O.rows(O.result(G.clear(fuel,mask,b,count,done)))) ==
   remaining(fuel,mask,upper(O.rows(b)),done) : U32}:
  match fuel done:
    case 0n _: {==}
    case 1n+n True{}: {==}
    case 1n++n False{}:
      +row = U32.ctz(mask)
      +keep = U32.sub(U32.shln(1,row),1)
      +next = G.collapse_col(mask,keep)
      +after = G.collapse(b,keep)
      %step(b,row) : {upper(O.rows(O.result(G.clear(n,next,after,1n+count,U32.is_zero(next))))) ==
        remaining(n,next,_,U32.is_zero(next)) : U32}
      clear_upper(n,next,after,1n+count,U32.is_zero(next))

def splice_zero(+keep: U32) -> {splice(0,keep) == 0 : U32}:
  %Equal.sym(U32,U32.and(0,upper(keep)),0,Alg.u32_and_zero(upper(keep))) :
    {U32.or(_,U32.and(U32.shr(0),upper(U32.not(keep)))) == 0 : U32}
  %Equal.sym(U32,U32.and(0,upper(U32.not(keep))),0,Alg.u32_and_zero(upper(U32.not(keep)))) :
    {U32.or(0,_) == 0 : U32}
  {==}

def remaining_zero(+fuel: Nat,+mask: U32,+done: Bool) ->
  {remaining(fuel,mask,0,done) == 0 : U32}:
  match fuel done:
    case 0n _: {==}
    case 1n+n True{}: {==}
    case 1n++n False{}:
      +keep = U32.sub(U32.shln(1,U32.ctz(mask)),1)
      +next = G.collapse_col(mask,keep)
      %Equal.sym(U32,splice(0,keep),0,splice_zero(keep)) :
        {remaining(n,next,_,U32.is_zero(next)) == 0 : U32}
      remaining_zero(n,next,U32.is_zero(next))

def low_upper(+w: U32,+low: {Nat.is_le(G.height(w),7n) == True{} : Bool}) ->
  {upper(w) == 0 : U32}:
  same_cells(upper(w),0,+i =>
    Equal.trans(Bool,C.cell(upper(w),i),C.cell(w,7n+i),C.cell(0,i),read_upper(w,i),
      Equal.trans(Bool,C.cell(w,7n+i),False{},C.cell(0,i),
        Support.column_bit_false(w,7n+i,A.le_trans(G.height(w),7n,7n+i,low,A.zero_le(i))),
        Equal.sym(Bool,C.cell(0,i),False{},Support.column_bit_false(0,i,A.zero_le(i))))))

def empty_above(+h: Nat,+k: Nat) ->
  {Nat.is_le(h,k) == Nat.is_le(Nat.sub(h,k),0n) : Bool}:
  match h k:
    case 0n 0n: {==}
    case 0n 1n+p: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+q: empty_above(p,q)

def passes(w: U32) -> Bool:
  Nat.is_le(G.height(w),0n)

def fits_upper(+b: G.Board) -> {fits(b) == passes(upper(O.rows(b))) : Bool}:
  +w = O.rows(b)
  %Equal.sym(Nat,G.height(upper(w)),Nat.sub(G.height(w),7n),Height.shrn(7n,w)) :
    {fits(b) == Nat.is_le(_,0n) : Bool}
  empty_above(G.height(w),7n)

# The engine tests physical loss after clearing. A board below this
# diagnostic cap is necessarily below the physical ceiling too.
def ceiling(+b: G.Board) ->
  {Nat.is_le(G.height(O.rows(b)),20n) == Bool.not(G.is_lost(b)) : Bool}:
  match b:
    case G.Board{a,b,c,d,e,f,g,h,i,j}: Limits.ceiling(O.rows(G.Board{a,b,c,d,e,f,g,h,i,j}))

def accepted_if(+b: G.Board,m: U32,count: Nat,+lost: Bool,+small: Bool,
  exact: {Nat.is_le(G.height(O.rows(b)),20n) == Bool.not(lost) : Bool},
  +test: {fits(b) == small : Bool}) ->
  {accepts(G.finish_if(b,m,count,lost)) == fits(b) : Bool}:
  match lost small:
    case False{} _: {==}
    case True{} False{}: Equal.sym(Bool,fits(b),False{},test)
    case True{} True{}:
      %Equal.sym(Bool,fits(b),True{},test) : {False{} == _ : Bool}
      %exact : {_ == True{} : Bool}
      A.le_trans(G.height(O.rows(b)),7n,20n,test,{==})

def accepted(+m: U32,out: G.Board & Nat) ->
  {accepts(G.finish(m,out)) == passes(upper(O.rows(O.result(out)))) : Bool}:
  match out:
    case (+b,+count):
      Equal.trans(Bool,accepts(G.finish(m,(b,count))),fits(b),passes(upper(O.rows(b))),
        accepted_if(b,m,count,G.is_lost(b),fits(b),ceiling(b),{==}),fits_upper(b))

def decision(+mask: U32,w: U32) -> Bool:
  passes(remaining(4n,mask,w,U32.is_zero(mask)))

def exact(+b: G.Board,+m: U32) ->
  {finish(b,m) == decision(G.full_rows(b),upper(O.rows(b))) : Bool}:
  +mask = G.full_rows(b)
  %clear_upper(4n,mask,b,0n,U32.is_zero(mask)) : {finish(b,m) == passes(_) : Bool}
  accepted(m,G.clear(4n,mask,b,0n,U32.is_zero(mask)))

# Guarantees: a placed board within seven rows stays accepted after clearing and loss testing.
law finish_low:
  for +b: G.Board
  for +m: U32
  for low: {fits(b) == True{} : Bool}
  {finish(b,m) == True{} : Bool}
def finish_low(b,m,low):
  +mask = G.full_rows(b)
  %Equal.sym(Bool,finish(b,m),decision(mask,upper(O.rows(b))),exact(b,m)) : {_ == True{} : Bool}
  %Equal.sym(U32,upper(O.rows(b)),0,low_upper(O.rows(b),low)) : {decision(mask,_) == True{} : Bool}
  %Equal.sym(U32,remaining(4n,mask,0,U32.is_zero(mask)),0,remaining_zero(4n,mask,U32.is_zero(mask))) :
    {passes(_) == True{} : Bool}
  {==}

# Guarantees: the full-row mask and occupancy above row seven determine post-clear acceptance.
# This includes boards with gaps and clears rescuing overflow.
law finish_same:
  for +a: G.Board
  for +b: G.Board
  for +m: U32
  for same: {G.full_rows(a) == G.full_rows(b) : U32}
  for agree: @+i: Nat -> {C.cell(O.rows(a),7n+i) == C.cell(O.rows(b),7n+i) : Bool}
  {finish(a,m) == finish(b,m) : Bool}
def finish_same(a,b,m,same,agree):
  %Equal.sym(Bool,finish(b,m),decision(G.full_rows(b),upper(O.rows(b))),exact(b,m)) :
    {finish(a,m) == _ : Bool}
  %same : {finish(a,m) == decision(_,upper(O.rows(b))) : Bool}
  %same_upper(O.rows(a),O.rows(b),agree) : {finish(a,m) == decision(G.full_rows(a),_) : Bool}
  exact(a,m)
