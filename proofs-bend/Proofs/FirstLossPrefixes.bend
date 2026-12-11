import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as State
import ../Tetris/Cells.bend as C
import ./BagHistory.bend as H
import ./BagCount.bend as Count
import ./FirstLossBagWidth.bend as Width
import ./Arithmetic.bend as A
import ../Tetris/BagPrefixes.bend as R

# Count input words independently of placement. Each accepted draw keeps its
# own branch even when different orders lead to the same bag later.
def after_draw(draw: Maybe<&2,G.Turn>, child: U32 -> Nat) -> Nat:
  match draw:
    case None{}: 0n
    case Some{G.Turn{board,mask,p}}: child(mask)

def words(turns: Nat, pieces: +List<G.Piece>, +mask: U32) -> Nat:
  match turns pieces:
    case 0n _: 1n
    case 1n+n Nil{}: 0n
    case 1n++n Con{+p,+rest}:
      Nat.add(after_draw(G.draw(G.State{G.empty(),mask},p),m => words(n,G.pieces(),m)),words(1n+n,rest,mask))

def effective(+mask: U32) -> U32:
  G.refill(mask,U32.is_zero(mask))

def reveal(+mask: U32, +p: G.Piece) ->
  {G.draw(G.State{G.empty(),mask},p) == G.draw_if(G.empty(),effective(mask),p,H.presence(effective(mask),p)) : Maybe<&2,G.Turn>}:
  +m = effective(mask)
  %Equal.sym(Bool,U32.is_zero(m),False{},Count.refill_nonempty(mask,U32.is_zero(mask),{==})) :
    {G.draw_if(G.empty(),m,p,U32.is_ne(U32.and(G.refill(m,_),G.piece_mask(p)),0)) == G.draw_if(G.empty(),m,p,H.presence(m,p)) : Maybe<&2,G.Turn>}
  {==}

# Each allowed draw has the same number of input continuations. Exhaustion
# is handled by the recursive call at width zero, so this holds across bags.
def branch(+n: Nat, +k: Nat, +m: U32, +p: G.Piece, +allowed: Bool,
  yes: {H.presence(m,p) == allowed : Bool},
  child: Width.BagWidth(k,U32.and(m,U32.not(G.piece_mask(p)))) ->
    {words(n,G.pieces(),U32.and(m,U32.not(G.piece_mask(p)))) == R.prefix_count(n,k) : Nat},
  names: {Width.named(G.pieces(),m) == 1n+k : Nat}, size: {C.column_count(m) == 1n+k : Nat}) ->
  {after_draw(G.draw_if(G.empty(),m,p,allowed),x => words(n,G.pieces(),x)) == Nat.mul(C.weight(allowed),R.prefix_count(n,k)) : Nat}:
  match allowed:
    case False{}: {==}
    case True{}:
      Equal.trans(Nat,words(n,G.pieces(),U32.and(m,U32.not(G.piece_mask(p)))),R.prefix_count(n,k),
        Nat.mul(C.weight(True{}),R.prefix_count(n,k)),child(Width.removed_width(k,m,p,yes,names,size)),
        Equal.sym(Nat,Nat.add(R.prefix_count(n,k),0n),R.prefix_count(n,k),A.add_zero(R.prefix_count(n,k))))

def remaining(width: Nat) -> Nat:
  match width:
    case 0n: 6n
    case 1n+k: k

def effective_width(+k: Nat, +m: U32, width: Width.BagWidth(k,m)) ->
  {Width.named(G.pieces(),effective(m)) == 1n+remaining(k) : Nat} &
  {C.column_count(effective(m)) == 1n+remaining(k) : Nat}:
  match k:
    case 0n:
      %Equal.sym(U32,m,0,width) : {Width.named(G.pieces(),effective(_)) == 7n : Nat} & {C.column_count(effective(_)) == 7n : Nat}
      ({==},{==})
    case 1n++n:
      (+nz,names,size) = width
      %Equal.sym(Bool,U32.is_zero(m),False{},nz) :
        {Width.named(G.pieces(),G.refill(m,_)) == 1n+n : Nat} & {C.column_count(G.refill(m,_)) == 1n+n : Nat}
      (names,size)

def names_of(+k: Nat, +m: U32, facts: {Width.named(G.pieces(),effective(m)) == 1n+remaining(k) : Nat} &
  {C.column_count(effective(m)) == 1n+remaining(k) : Nat}) -> {Width.named(G.pieces(),effective(m)) == 1n+remaining(k) : Nat}:
  (names,size) = facts
  names

def size_of(+k: Nat, +m: U32, facts: {Width.named(G.pieces(),effective(m)) == 1n+remaining(k) : Nat} &
  {C.column_count(effective(m)) == 1n+remaining(k) : Nat}) -> {C.column_count(effective(m)) == 1n+remaining(k) : Nat}:
  (names,size) = facts
  size

# Partial sums allow induction on the horizon and on the remaining choices
# at the same horizon. At the next depth the list resets to all seven pieces.
def target(n: Nat, pieces: +List<G.Piece>, mask: U32, width: Nat) -> Nat:
  match n:
    case 0n: 1n
    case 1n+k: Nat.mul(Width.named(pieces,effective(mask)),R.prefix_count(k,remaining(width)))

def full_target(n: Nat, +width: Nat, +mask: U32, valid: Width.BagWidth(width,mask)) ->
  {target(n,G.pieces(),mask,width) == R.prefix_count(n,width) : Nat}:
  match n width:
    case 0n _: {==}
    case 1n++i 0n:
      %Equal.sym(U32,mask,0,valid) : {target(1n+i,G.pieces(),_,0n) == R.prefix_count(1n+i,0n) : Nat}
      {==}
    case 1n++i 1n++k:
      +names = names_of(1n+k,mask,effective_width(1n+k,mask,valid))
      Equal.cong(Nat,Nat,x => Nat.mul(x,R.prefix_count(i,k)),Width.named(G.pieces(),effective(mask)),1n+k,names)

def row(n: Nat, pieces: +List<G.Piece>, +width: Nat, +mask: U32, +valid: Width.BagWidth(width,mask)) ->
  {words(n,pieces,mask) == target(n,pieces,mask,width) : Nat}:
  match n pieces:
    case 0n _: {==}
    case 1n+n Nil{}: {==}
    case 1n++n Con{+p,+rest}:
      +k = remaining(width)
      +names = names_of(width,mask,effective_width(width,mask,valid))
      +size = size_of(width,mask,effective_width(width,mask,valid))
      +m = effective(mask)
      +end = U32.and(m,U32.not(G.piece_mask(p)))
      +w = R.prefix_count(n,k)
      +g = C.weight(H.presence(m,p))
      +q = Width.named(rest,m)
      +draw = G.draw(G.State{G.empty(),mask},p)
      +raw = G.draw_if(G.empty(),m,p,H.presence(m,p))
      +term = after_draw(draw,x => words(n,G.pieces(),x))
      +scaled = Nat.add(Nat.mul(g,w),Nat.mul(q,w))
      Equal.trans(Nat,words(1n+n,Con{p,rest},mask),scaled,Nat.mul(Nat.add(g,q),w),
        A.add_equal(term,Nat.mul(g,w),words(1n+n,rest,mask),Nat.mul(q,w),
          Equal.trans(Nat,term,after_draw(raw,x => words(n,G.pieces(),x)),Nat.mul(g,w),
            Equal.cong(Maybe<&2,G.Turn>,Nat,d => after_draw(d,x => words(n,G.pieces(),x)),draw,raw,reveal(mask,p)),
            branch(n,k,m,p,H.presence(m,p),{==},
              +child => Equal.trans(Nat,words(n,G.pieces(),end),target(n,G.pieces(),end,k),w,
                row(n,G.pieces(),k,end,child),full_target(n,k,end,child)),names,size)),
          row(1n+n,rest,width,mask,valid)),
        Equal.sym(Nat,Nat.mul(Nat.add(g,q),w),scaled,A.mul_sum(g,q,w)))

def exact(+n: Nat, +width: Nat, +mask: U32, +valid: Width.BagWidth(width,mask)) ->
  {words(n,G.pieces(),mask) == R.prefix_count(n,width) : Nat}:
  Equal.trans(Nat,words(n,G.pieces(),mask),target(n,G.pieces(),mask,width),R.prefix_count(n,width),
    row(n,G.pieces(),width,mask,valid),full_target(n,width,mask,valid))

# Guarantees: traversing every legal input word from a full or exhausted bag
# counts precisely the denominator used by FirstLossSeries at every horizon.
law first_loss_prefix_count:
  for +n: Nat
  {words(n,G.pieces(),127) == R.prefix_count(n,7n) : Nat} &
  {words(n,G.pieces(),0) == R.prefix_count(n,0n) : Nat}
def first_loss_prefix_count(n):
  (exact(n,7n,127,({==},{==},{==})),exact(n,0n,0,{==}))

# Guarantees: for every engine-valid mask, including every partial bag and
# every number of refills, the exact coefficient denominator counts all legal
# input words. The policy and any earlier top-out do not restrict these words.
law first_loss_valid_mask_prefix_count:
  for +n: Nat
  for +mask: U32
  for valid: State.BagValid(mask)
  {words(n,G.pieces(),mask) == R.prefix_count(n,C.column_count(mask)) : Nat}
def first_loss_valid_mask_prefix_count(n,mask,valid):
  exact(n,C.column_count(mask),mask,Width.valid_width(mask,valid))
