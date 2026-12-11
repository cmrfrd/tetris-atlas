# 18. Counting complete orders under the fixed policy
# The number of possible input suffixes depends only on the bag mask. Successful
# play preserves the post-reveal mask. Both failure and survival therefore
# contribute the same number of suffixes when every complete order weighs one.
import Base
import ./Arithmetic.bend as A
import ./Cycles.bend as Cycles
import ./FirstLossSeries.bend as S
import ./BagLossSeries.bend as B
import ./MaskHistory.bend as Mask
import ./BagHistory.bend as H
import ./BagCount.bend as Count
import ./FullClear.bend as Clear
import ../Tetris/Cells.bend as Cells
import ../Tetris/State.bend as R
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V

def selected(allowed: Bool, w: Nat) -> Nat:
  match allowed:
    case False{}: 0n
    case True{}: w

def ways(+mask: U32, +p: G.Piece, w: Nat) -> Nat:
  selected(H.presence(mask,p),w)

# Cardinality is tracked in two independent representations. The named draws
# give the number of branches. The physical bits rule out an early refill.
def named(pieces: +List<G.Piece>, +mask: U32) -> Nat:
  match pieces:
    case Nil{}: 0n
    case Con{p,rest}: Nat.add(Cells.weight(H.presence(mask,p)),named(rest,mask))

def selected_scale(allowed: Bool, +w: Nat) ->
  {selected(allowed,w) == Nat.mul(Cells.weight(allowed),w) : Nat}:
  match allowed:
    case False{}: {==}
    case True{}: Equal.sym(Nat,Nat.add(w,0n),w,A.add_zero(w))

def collect(~f: G.Piece -> Nat, ~mask: U32, ~w: Nat, ~each: @+p: G.Piece -> {f(p) == ways(mask,p,w) : Nat},
  pieces: +List<G.Piece>) -> {S.sum_terms(~f,pieces) == Nat.mul(named(pieces,mask),w) : Nat}:
  match pieces:
    case Nil{}: {==}
    case Con{+p,+rest}:
      +g = Cells.weight(H.presence(mask,p))
      +tail = named(rest,mask)
      Equal.trans(Nat,S.sum_terms(~f,Con{p,rest}),Nat.add(Nat.mul(g,w),Nat.mul(tail,w)),Nat.mul(Nat.add(g,tail),w),
        S.add_equal(f(p),Nat.mul(g,w),S.sum_terms(~f,rest),Nat.mul(tail,w),
          Equal.trans(Nat,f(p),ways(mask,p,w),Nat.mul(g,w),each(p),selected_scale(H.presence(mask,p),w)),
          collect(~f,~mask,~w,~each,rest)),Equal.sym(Nat,Nat.mul(Nat.add(g,tail),w),Nat.add(Nat.mul(g,w),Nat.mul(tail,w)),S.mul_sum(g,tail,w)))

def hits(pieces: +List<G.Piece>, +chosen: G.Piece) -> Nat:
  match pieces:
    case Nil{}: 0n
    case Con{p,rest}: Nat.add(Cells.weight(H.same_piece(chosen,p)),hits(rest,chosen))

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
      +bit = Cells.weight(H.same_piece(chosen,p))
      +surv = Cells.weight(H.presence(end,p))
      +hs = hits(rest,chosen)
      +ns = named(rest,end)
      Equal.trans(Nat,Nat.add(Nat.add(bit,hs),Nat.add(surv,ns)),Nat.add(Nat.add(bit,surv),Nat.add(hs,ns)),named(Con{p,rest},mask),
        A.regroup(bit,hs,surv,ns),
        S.add_equal(Nat.add(bit,surv),Cells.weight(H.presence(mask,p)),Nat.add(hs,ns),named(rest,mask),
          H.aggregate(H.same_piece(chosen,p),H.presence(mask,p),H.presence(end,p),0n,H.presence(end,p),
            H.transition(mask,end,chosen,p,yes,step),{==}),remove_named(rest,mask,chosen,end,yes,step)))

def BagWidth(n: Nat, +mask: U32) -> Data:
  match n:
    case 0n: {mask == 0 : U32}
    case 1n++k:
      Sigma<&2,&2,{U32.is_zero(mask) == False{} : Bool},_ => Sigma<&2,&2,{named(G.pieces(),mask) == 1n+k : Nat},_ => {Cells.column_count(mask) == 1n+k : Nat}>>

def nonempty(+n: Nat, +m: U32, flag: Bool, observed: {U32.is_zero(m) == flag : Bool},
  size: {Cells.column_count(m) == 1n+n : Nat}) -> {flag == False{} : Bool}:
  match flag:
    case False{}: {==}
    case True{}:
      +z = Clear.zero_true(m,observed)
      Empty.absurd({True{} == False{} : Bool},S.impossible_zero(n,
        Equal.trans(Nat,1n+n,Cells.column_count(m),0n,Equal.sym(Nat,Cells.column_count(m),1n+n,size),
          Equal.cong(U32,Nat,Cells.column_count,m,0,z))))

def width_from_counts(+n: Nat, +m: U32, names: {named(G.pieces(),m) == n : Nat}, +size: {Cells.column_count(m) == n : Nat}) -> BagWidth(n,m):
  match n:
    case 0n: Clear.count_zero(m,size)
    case 1n++k: (nonempty(k,m,U32.is_zero(m),{==},size),names,size)

def removed_width(+n: Nat, +m: U32, +p: G.Piece, +yes: {H.presence(m,p) == True{} : Bool},
  names: {named(G.pieces(),m) == 1n+n : Nat}, size: {Cells.column_count(m) == 1n+n : Nat}) ->
  BagWidth(n,U32.and(m,U32.not(G.piece_mask(p)))):
  +end = U32.and(m,U32.not(G.piece_mask(p)))
  width_from_counts(n,end,
    Equal.cong(Nat,Nat,A.predecessor,1n+named(G.pieces(),end),1n+n,
      Equal.trans(Nat,1n+named(G.pieces(),end),Nat.add(hits(G.pieces(),p),named(G.pieces(),end)),1n+n,
        Equal.cong(Nat,Nat,t => Nat.add(t,named(G.pieces(),end)),1n,hits(G.pieces(),p),Equal.sym(Nat,hits(G.pieces(),p),1n,hit_once(p))),
        Equal.trans(Nat,Nat.add(hits(G.pieces(),p),named(G.pieces(),end)),named(G.pieces(),m),1n+n,remove_named(G.pieces(),m,p,end,yes,{==}),names))),
    Equal.cong(Nat,Nat,A.predecessor,1n+Cells.column_count(end),1n+n,
      Equal.trans(Nat,1n+Cells.column_count(end),Cells.column_count(m),1n+n,Count.remove_one(p,m,yes),size)))

def MoveMass(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +n: Nat, +ctx: D, +x: G.State) -> Data:
  {S.bag_order_sum(~D,~choose,~(c => y => 1n),n,1n,ctx,x) == B.completions(n) : Nat}

def align_width(+n: Nat, +a: U32, +b: U32, eq: {a == b : U32}, width: BagWidth(n,b)) -> BagWidth(n,a):
  %Equal.sym(U32,a,b,eq) : BagWidth(n,_)
  width

def played_mass(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~n: Nat, ~ctx: D, ~mask: U32,
  ~onward: @+y: G.State -> BagWidth(n,R.state_bag(y)) -> MoveMass(~D,~choose,n,ctx,y),
  +out: G.Outcome, kept: R.PlayMask(mask,out), valid: BagWidth(n,mask)) ->
  {S.loss_branch(Nat.mul(1n,B.completions(n)),y => S.bag_order_sum(~D,~choose,~(c => z => 1n),n,1n,ctx,y),Some{out}) == B.completions(n) : Nat}:
  match out:
    case G.Invalid{}: A.add_zero(B.completions(n))
    case G.TopOut{}: A.add_zero(B.completions(n))
    case G.Played{G.State{+board,+bag},lines}:
      onward(G.State{board,bag},align_width(n,bag,mask,kept,valid))

def chosen_mass(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~n: Nat, ~ctx: D,
  ~onward: @+y: G.State -> BagWidth(n,R.state_bag(y)) -> MoveMass(~D,~choose,n,ctx,y),
  +turn: G.Turn, +move: P.AtlasMove, valid: BagWidth(n,R.turn_bag(turn))) ->
  {S.loss_branch(Nat.mul(1n,B.completions(n)),y => S.bag_order_sum(~D,~choose,~(c => z => 1n),n,1n,ctx,y),Some{P.play_move(turn,move)}) == B.completions(n) : Nat}:
  match move:
    case P.AtlasMove{+r,+col}:
      played_mass(~D,~choose,~n,~ctx,~R.turn_bag(turn),~onward,G.play(turn,r,col),Mask.play(turn,r,col),valid)

def raw_mass(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~n: Nat, ~ctx: D,
  ~onward: @+y: G.State -> BagWidth(n,R.state_bag(y)) -> MoveMass(~D,~choose,n,ctx,y),
  +board: G.Board, +mask: U32, +p: G.Piece, +flag: Bool, aligned: {H.presence(mask,p) == flag : Bool},
  +names: {named(G.pieces(),mask) == 1n+n : Nat}, +size: {Cells.column_count(mask) == 1n+n : Nat}) ->
  {S.loss_branch(Nat.mul(1n,B.completions(n)),y => S.bag_order_sum(~D,~choose,~(c => z => 1n),n,1n,ctx,y),
    V.step(~D,~choose,ctx,G.draw_if(board,mask,p,flag))) == selected(flag,B.completions(n)) : Nat}:
  match flag:
    case False{}: {==}
    case True{}:
      chosen_mass(~D,~choose,~n,~ctx,~onward,G.Turn{board,U32.and(mask,U32.not(G.piece_mask(p))),p},
        choose(ctx,G.Turn{board,U32.and(mask,U32.not(G.piece_mask(p))),p}),removed_width(n,mask,p,aligned,names,size))

def raw_draw(+board: G.Board, +mask: U32, +p: G.Piece, +nonzero: {U32.is_zero(mask) == False{} : Bool}) ->
  {G.draw(G.State{board,mask},p) == G.draw_if(board,mask,p,H.presence(mask,p)) : Maybe<&2,G.Turn>}:
  %Equal.sym(Bool,U32.is_zero(mask),False{},nonzero) :
    {R.draw_flags(board,mask,p,_) == G.draw_if(board,mask,p,H.presence(mask,p)) : Maybe<&2,G.Turn>}
  %Equal.sym(Bool,U32.is_zero(mask),False{},nonzero) :
    {G.draw_if(board,mask,p,U32.is_ne(U32.and(G.refill(mask,_),G.piece_mask(p)),0)) == G.draw_if(board,mask,p,H.presence(mask,p)) : Maybe<&2,G.Turn>}
  {==}

def step_mass(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~n: Nat, ~ctx: D,
  ~onward: @+y: G.State -> BagWidth(n,R.state_bag(y)) -> MoveMass(~D,~choose,n,ctx,y),
  +board: G.Board, +mask: U32, +p: G.Piece, +width: BagWidth(1n+n,mask)) ->
  {S.loss_branch(Nat.mul(1n,B.completions(n)),y => S.bag_order_sum(~D,~choose,~(c => z => 1n),n,1n,ctx,y),
    V.step(~D,~choose,ctx,G.draw(G.State{board,mask},p))) == ways(mask,p,B.completions(n)) : Nat}:
  (nonzero,names,size) = width
  %Equal.sym(Maybe<&2,G.Turn>,G.draw(G.State{board,mask},p),G.draw_if(board,mask,p,H.presence(mask,p)),raw_draw(board,mask,p,nonzero)) :
    {S.loss_branch(Nat.mul(1n,B.completions(n)),y => S.bag_order_sum(~D,~choose,~(c => z => 1n),n,1n,ctx,y),V.step(~D,~choose,ctx,_)) == ways(mask,p,B.completions(n)) : Nat}
  raw_mass(~D,~choose,~n,~ctx,~onward,board,mask,p,H.presence(mask,p),{==},names,size)

def names_at(+n: Nat, +mask: U32, width: BagWidth(1n+n,mask)) -> {named(G.pieces(),mask) == 1n+n : Nat}:
  (nonzero,names,size) = width
  names

def suffix_mass(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +n: Nat, +ctx: D, +x: G.State,
  +width: BagWidth(n,R.state_bag(x))) -> MoveMass(~D,~choose,n,ctx,x):
  match n x:
    case 0n _: {==}
    case 1n++k G.State{+board,+mask}:
      +w = B.completions(k)
      Equal.trans(Nat,S.bag_order_sum(~D,~choose,~(c => y => 1n),1n+k,1n,ctx,G.State{board,mask}),Nat.mul(named(G.pieces(),mask),w),
        B.completions(1n+k),
        collect(~(p => S.loss_branch(Nat.mul(1n,w),y => S.bag_order_sum(~D,~choose,~(c => z => 1n),k,1n,ctx,y),
          V.step(~D,~choose,ctx,G.draw(G.State{board,mask},p)))),~mask,~w,
          ~(p => step_mass(~D,~choose,~k,~ctx,~(y => good => suffix_mass(~D,~choose,k,ctx,y,good)),board,mask,p,width)),G.pieces()),
        Equal.cong(Nat,Nat,m => Nat.mul(m,w),named(G.pieces(),mask),1n+k,names_at(k,mask,width)))

# Both masks give identical first draws. Keep the suffix width symbolic while
# transporting the fold to avoid expanding the policy's entire decision tree.
# Guarantees: the total count of failed and surviving orders on any fresh board is the completion count. The full-mask proof below instantiates k=6.
law bag_loss_complete_mass:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~k: Nat
  for +ctx: D
  for +board: G.Board
  for width: BagWidth(1n+k,127)
  {S.bag_order_sum(~D,~choose,~(c => y => 1n),1n+k,1n,ctx,G.State{board,0}) == B.completions(1n+k) : Nat}
def bag_loss_complete_mass(D,choose,k,ctx,board,width):
  suffix_mass(~D,~choose,1n+k,ctx,G.State{board,127},width)

# Guarantees: the full mask satisfies the proved width invariant and its exact integer denominator is 5,040.
law bag_loss_standard_width:
  BagWidth(7n,127) & {B.completions(7n) == 5040n : Nat}
def bag_loss_standard_width():
  (({==},{==},{==}),{==})

# Multiply a prefix denominator by its remaining legal completions. 'gap'
# counts the draws after the prefix. Advancing the prefix by one step removes
# the same factor from both representations, so the product stays constant.
# Guarantees: at every legal depth, clearing the piece denominator to the full bag denominator gives exactly the factorial weight in the decomposition.
law bag_loss_common_denominator:
  for +turns: Nat
  for +gap: Nat
  {Nat.mul(S.prefix_count(turns,Nat.add(turns,gap)),B.completions(gap)) == B.completions(Nat.add(turns,gap)) : Nat}
def bag_loss_common_denominator(turns,gap):
  match turns:
    case 0n: A.add_zero(B.completions(gap))
    case 1n++n:
      +left = Nat.add(1n,Nat.add(n,gap))
      +count = S.prefix_count(n,Nat.add(n,gap))
      +suffix = B.completions(gap)
      Equal.trans(Nat,Nat.mul(Nat.mul(left,count),suffix),Nat.mul(left,Nat.mul(count,suffix)),B.completions(left),
        Cycles.mul_assoc(left,count,suffix),Equal.cong(Nat,Nat,value => Nat.mul(left,value),
          Nat.mul(count,suffix),B.completions(Nat.add(n,gap)),bag_loss_common_denominator(n,gap)))
