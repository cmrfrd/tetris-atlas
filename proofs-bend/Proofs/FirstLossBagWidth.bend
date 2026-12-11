import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/State.bend as State
import ../Tetris/FastPlay.bend as Fast
import ./FastPlay.bend as Bits
import ./BagHistory.bend as H
import ./Count.bend as Count
import ./Arithmetic.bend as A
import ./FullClear.bend as Clear
import ./BagCount.bend as Draw

# Cardinality is tracked in two independent representations. The named draws
# give the number of branches. The physical bits rule out an early refill.
def named(pieces: +List<G.Piece>, +mask: U32) -> Nat:
  match pieces:
    case Nil{}: 0n
    case Con{p,rest}: Nat.add(C.weight(H.presence(mask,p)),named(rest,mask))

def hits(pieces: +List<G.Piece>, +chosen: G.Piece) -> Nat:
  match pieces:
    case Nil{}: 0n
    case Con{p,rest}: Nat.add(C.weight(H.same_piece(chosen,p)),hits(rest,chosen))

def hit_once(p: G.Piece) -> {hits(G.pieces(),p) == 1n : Nat}:
  match p:
    case G.O{}: {==}
    case G.I{}: {==}
    case G.S{}: {==}
    case G.Z{}: {==}
    case G.T{}: {==}
    case G.L{}: {==}
    case G.J{}: {==}

def remove_named(+pieces: +List<G.Piece>, +mask: U32, +chosen: G.Piece, +end: U32,
  +yes: {H.presence(mask,chosen) == True{} : Bool}, +step: {end == U32.and(mask,U32.not(G.piece_mask(chosen))) : U32}) ->
  {Nat.add(hits(pieces,chosen),named(pieces,end)) == named(pieces,mask) : Nat}:
  match pieces:
    case Nil{}: {==}
    case Con{+p,+rest}:
      +bit = C.weight(H.same_piece(chosen,p))
      +surv = C.weight(H.presence(end,p))
      +hs = hits(rest,chosen)
      +ns = named(rest,end)
      Equal.trans(Nat,Nat.add(Nat.add(bit,hs),Nat.add(surv,ns)),Nat.add(Nat.add(bit,surv),Nat.add(hs,ns)),named(Con{p,rest},mask),
        A.regroup(bit,hs,surv,ns),
        A.add_equal(Nat.add(bit,surv),C.weight(H.presence(mask,p)),Nat.add(hs,ns),named(rest,mask),
          H.aggregate(H.same_piece(chosen,p),H.presence(mask,p),H.presence(end,p),0n,H.presence(end,p),
            H.transition(mask,end,chosen,p,yes,step),{==}),remove_named(rest,mask,chosen,end,yes,step)))

def BagWidth(n: Nat, +mask: U32) -> Data:
  match n:
    case 0n: {mask == 0 : U32}
    case 1n++k:
      Sigma<&2,&2,{U32.is_zero(mask) == False{} : Bool},_ => Sigma<&2,&2,{named(G.pieces(),mask) == 1n+k : Nat},_ => {C.column_count(mask) == 1n+k : Nat}>>

def nonempty(+n: Nat, +m: U32, flag: Bool, observed: {U32.is_zero(m) == flag : Bool},
  size: {C.column_count(m) == 1n+n : Nat}) -> {flag == False{} : Bool}:
  match flag:
    case False{}: {==}
    case True{}:
      +z = Clear.zero_true(m,observed)
      Empty.absurd({True{} == False{} : Bool},Clear.succ_zero(n,
        Equal.trans(Nat,1n+n,C.column_count(m),0n,Equal.sym(Nat,C.column_count(m),1n+n,size),
          Equal.cong(U32,Nat,C.column_count,m,0,z))))

def width_from_counts(+n: Nat, +m: U32, names: {named(G.pieces(),m) == n : Nat}, +size: {C.column_count(m) == n : Nat}) -> BagWidth(n,m):
  match n:
    case 0n: Clear.count_zero(m,size)
    case 1n++k: (nonempty(k,m,U32.is_zero(m),{==},size),names,size)

def removed_width(+n: Nat, +m: U32, +p: G.Piece, +yes: {H.presence(m,p) == True{} : Bool},
  names: {named(G.pieces(),m) == 1n+n : Nat}, size: {C.column_count(m) == 1n+n : Nat}) ->
  BagWidth(n,U32.and(m,U32.not(G.piece_mask(p)))):
  +end = U32.and(m,U32.not(G.piece_mask(p)))
  width_from_counts(n,end,
    Equal.cong(Nat,Nat,A.predecessor,1n+named(G.pieces(),end),1n+n,
      Equal.trans(Nat,1n+named(G.pieces(),end),Nat.add(hits(G.pieces(),p),named(G.pieces(),end)),1n+n,
        Equal.cong(Nat,Nat,t => Nat.add(t,named(G.pieces(),end)),1n,hits(G.pieces(),p),Equal.sym(Nat,hits(G.pieces(),p),1n,hit_once(p))),
        Equal.trans(Nat,Nat.add(hits(G.pieces(),p),named(G.pieces(),end)),named(G.pieces(),m),1n+n,remove_named(G.pieces(),m,p,end,yes,{==}),names))),
    Equal.cong(Nat,Nat,A.predecessor,1n+C.column_count(end),1n+n,
      Equal.trans(Nat,1n+C.column_count(end),C.column_count(m),1n+n,Draw.remove_one(p,m,yes),size)))

# The seven named draws count exactly the set bits in an engine-valid mask.
# This connects the arithmetic invariant to the physical seven-bit contract.
def present(+w: Word(32n), +piece: G.Piece) ->
  {Fast.bit(32n,Fast.piece_bit(piece),w) == H.presence(U32{w},piece) : Bool}:
  match piece:
    case G.O{}: Bits.allowed_same(w,0n,{==})
    case G.I{}: Bits.allowed_same(w,1n,{==})
    case G.S{}: Bits.allowed_same(w,2n,{==})
    case G.Z{}: Bits.allowed_same(w,3n,{==})
    case G.T{}: Bits.allowed_same(w,4n,{==})
    case G.L{}: Bits.allowed_same(w,5n,{==})
    case G.J{}: Bits.allowed_same(w,6n,{==})

def bits(pieces: +List<G.Piece>, +w: Word(32n)) -> Nat:
  match pieces:
    case Nil{}: 0n
    case Con{p,ps}: Nat.add(C.weight(Fast.bit(32n,Fast.piece_bit(p),w)),bits(ps,w))

def named_bits(pieces: +List<G.Piece>, +w: Word(32n)) ->
  {bits(pieces,w) == named(pieces,U32{w}) : Nat}:
  match pieces:
    case Nil{}: {==}
    case Con{+p,+ps}:
      A.add_equal(C.weight(Fast.bit(32n,Fast.piece_bit(p),w)),C.weight(H.presence(U32{w},p)),
        bits(ps,w),named(ps,U32{w}),Equal.cong(Bool,Nat,C.weight,Fast.bit(32n,Fast.piece_bit(p),w),
          H.presence(U32{w},p),present(w,p)),named_bits(ps,w))

def low(mask: U32) -> Bool:
  U32{WCon{b,w}} = mask
  b

def low_count(n: Nat, +mask: U32) -> Nat:
  match n:
    case 0n: 0n
    case 1n+k: Nat.add(C.weight(low(mask)),low_count(k,U32.shr(mask)))

def high(n: Nat, mask: U32) -> U32:
  match n:
    case 0n: mask
    case 1n+k: high(k,U32.shr(mask))

def split(+mask: U32) ->
  {Nat.add(C.weight(low(mask)),C.column_count(U32.shr(mask))) == C.column_count(mask) : Nat}:
  match mask:
    case U32{WCon{False{},+w}}: Count.count_pad(31n,w)
    case U32{WCon{True{},+w}}:
      Equal.cong(Nat,Nat,x => 1n+x,C.column_count(U32.shr(U32{WCon{True{},w}})),C.count(31n,w),Count.count_pad(31n,w))

def all_bits(n: Nat, +mask: U32, valid: {high(n,mask) == 0 : U32}) ->
  {low_count(n,mask) == C.column_count(mask) : Nat}:
  match n:
    case 0n:
      %Equal.sym(U32,mask,0,valid) : {0n == C.column_count(_) : Nat}
      {==}
    case 1n++k:
      %Equal.sym(Nat,low_count(k,U32.shr(mask)),C.column_count(U32.shr(mask)),all_bits(k,U32.shr(mask),valid)) :
        {Nat.add(C.weight(low(mask)),_) == C.column_count(mask) : Nat}
      split(mask)

def order(+w: Word(32n)) -> {bits(G.pieces(),w) == low_count(7n,U32{w}) : Nat}:
  match w:
    case WCon{a,WCon{b,WCon{c,WCon{d,WCon{e,WCon{f,WCon{g,rest}}}}}}}: {==}

def valid_width(+mask: U32, valid: State.BagValid(mask)) -> BagWidth(C.column_count(mask),mask):
  match mask:
    case U32{+w}:
      +m = {U32{w} : U32}
      width_from_counts(C.column_count(m),m,
        Equal.trans(Nat,named(G.pieces(),m),bits(G.pieces(),w),C.column_count(m),
          Equal.sym(Nat,bits(G.pieces(),w),named(G.pieces(),m),named_bits(G.pieces(),w)),
          Equal.trans(Nat,bits(G.pieces(),w),low_count(7n,m),C.column_count(m),order(w),all_bits(7n,m,valid))),{==})
