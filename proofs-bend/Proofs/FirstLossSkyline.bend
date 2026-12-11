import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ../Tetris/Occupancy.bend as O
import ../Tetris/State.bend as State
import ./BagFamily.bend as Family
import ./BagFamilyLaws.bend as FamilyLaws
import ./BoardHeight.bend as H
import ./Frame.bend as Frame
import ./Limits.bend as Limits
import ./Merge.bend as Merge

# Column heights in physical order, including raw overflow above row twenty.
def skyline(board: G.Board) -> +List<Nat>:
  H.heights(C.columns(board))

def head(values: +List<Nat>) -> Nat:
  match values:
    case Nil{}: 0n
    case Con{x,xs}: x

def tail(values: +List<Nat>) -> +List<Nat>:
  match values:
    case Nil{}: []
    case Con{x,xs}: xs

def drop(columns: +List<Nat>, n: Nat) -> +List<Nat>:
  match columns n:
    case Nil{} _: []
    case Con{x,xs} 0n: Con{x,xs}
    case Con{x,xs} 1n+k: drop(xs,k)

# A read at the right wall pads the uncovered columns with zero.
def four(+columns: +List<Nat>) -> +List<Nat>:
  +b = tail(columns)
  +c = tail(b)
  [head(columns),head(b),head(c),head(tail(c))]

def window_heights(window: G.Window4) -> +List<Nat>:
  G.Window4{a,b,c,d} = window
  [G.height(a),G.height(b),G.height(c),G.height(d)]

def read(+col: Nat, +board: G.Board) ->
  {window_heights(G.read_window(col,board)) == four(drop(skyline(board),col)) : +List<Nat>}:
  match col board:
    case 0n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 1n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 2n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 3n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 4n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 5n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 6n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 7n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 8n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 9n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 10n+k G.Board{a,b,c,d,e,f,g,h,i,j}: {==}

def fields(+x: G.Window4, +y: G.Window4, +same: {window_heights(x) == window_heights(y) : +List<Nat>}) ->
  FamilyLaws.SameHeights(x,y):
  match x y:
    case G.Window4{+a,+b,+c,+d} G.Window4{+e,+f,+g,+h}:
      +left = window_heights(G.Window4{a,b,c,d})
      +right = window_heights(G.Window4{e,f,g,h})
      (Equal.cong(+List<Nat>,Nat,head,left,right,same),
       Equal.cong(+List<Nat>,Nat,xs => head(tail(xs)),left,right,same),
       Equal.cong(+List<Nat>,Nat,xs => head(tail(tail(xs))),left,right,same),
       Equal.cong(+List<Nat>,Nat,xs => head(tail(tail(tail(xs)))),left,right,same))

def same_landing(+a: G.Board, +b: G.Board, +s: G.Shape, +col: Nat,
  same: {skyline(a) == skyline(b) : +List<Nat>}) ->
  {P.landing_shift(G.read_window(col,a),s) == P.landing_shift(G.read_window(col,b),s) : Nat}:
  +left = G.read_window(col,a)
  +right = G.read_window(col,b)
  Family.landing_equal(left,right,s,fields(left,right,
    Equal.trans(+List<Nat>,window_heights(left),four(drop(skyline(a),col)),window_heights(right),read(col,a),
      Equal.trans(+List<Nat>,four(drop(skyline(a),col)),four(drop(skyline(b),col)),window_heights(right),
        Equal.cong(+List<Nat>,+List<Nat>,xs => four(drop(xs,col)),skyline(a),skyline(b),same),
        Equal.sym(+List<Nat>,window_heights(right),four(drop(skyline(b),col)),read(col,b))))))

# Adding a common landed sprite takes a columnwise maximum of the two skylines.
def maxima(left: +List<Nat>, right: +List<Nat>) -> +List<Nat>:
  match left right:
    case Con{a,as_} Con{b,bs}: Con{Nat.max(a,b),maxima(as_,bs)}
    case _ _: []

def union_columns(+pairs: +List<C.ColumnPair>) ->
  {H.heights(C.unions(pairs)) == maxima(H.heights(C.lefts(pairs)),H.heights(C.rights(pairs))) : +List<Nat>}:
  match pairs:
    case Nil{}: {==}
    case Con{C.ColumnPair{+a,+b},+rest}:
      %H.column_or(a,b) : {Con{G.height(U32.or(a,b)),H.heights(C.unions(rest))} ==
        Con{_,maxima(H.heights(C.lefts(rest)),H.heights(C.rights(rest)))} : +List<Nat>}
      Equal.cong(+List<Nat>,+List<Nat>,xs => Con{G.height(U32.or(a,b)),xs},H.heights(C.unions(rest)),
        maxima(H.heights(C.lefts(rest)),H.heights(C.rights(rest))),union_columns(rest))

def union(+a: G.Board, +b: G.Board) ->
  {skyline(P.or_board(a,b)) == maxima(skyline(a),skyline(b)) : +List<Nat>}:
  match a b:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y}:
      union_columns(C.boards(G.Board{a,b,c,d,e,f,g,h,i,j},G.Board{p,q,r,s,t,u,v,w,x,y}))

def merged(+a: G.Board, +s: G.Shape, +col: Nat) ->
  {skyline(G.merge(a,s,col)) == maxima(skyline(a),skyline(P.sprite(a,s,col))) : +List<Nat>}:
  Equal.trans(+List<Nat>,skyline(G.merge(a,s,col)),skyline(P.or_board(a,P.sprite(a,s,col))),
    maxima(skyline(a),skyline(P.sprite(a,s,col))),
    Equal.cong(G.Board,+List<Nat>,skyline,G.merge(a,s,col),P.or_board(a,P.sprite(a,s,col)),Merge.actual(a,s,col)),
    union(a,P.sprite(a,s,col)))

# Guarantees: the complete pre-clear skyline factors through the parent skyline for every shape and column.
law skyline_same_merge:
  for +a: G.Board
  for +b: G.Board
  for +s: G.Shape
  for +col: Nat
  for +same: {skyline(a) == skyline(b) : +List<Nat>}
  {skyline(G.merge(a,s,col)) == skyline(G.merge(b,s,col)) : +List<Nat>}
def skyline_same_merge(a,b,s,col,same):
  %Equal.sym(+List<Nat>,skyline(G.merge(a,s,col)),maxima(skyline(a),skyline(P.sprite(a,s,col))),merged(a,s,col)) :
    {_ == skyline(G.merge(b,s,col)) : +List<Nat>}
  %Equal.sym(+List<Nat>,skyline(a),skyline(b),same) :
    {maxima(_,skyline(P.sprite(a,s,col))) == skyline(G.merge(b,s,col)) : +List<Nat>}
  %Equal.sym(Nat,P.landing_shift(G.read_window(col,a),s),P.landing_shift(G.read_window(col,b),s),same_landing(a,b,s,col,same)) :
    {maxima(skyline(b),skyline(P.sprite_board(s,col,_))) == skyline(G.merge(b,s,col)) : +List<Nat>}
  Equal.sym(+List<Nat>,skyline(G.merge(b,s,col)),maxima(skyline(b),skyline(P.sprite(b,s,col))),merged(b,s,col))

def peak(+profile: +List<Nat>) -> Nat:
  H.max_fold(tail(profile),head(profile))

def occupied_height(+board: G.Board) -> {G.height(O.rows(board)) == peak(skyline(board)) : Nat}:
  match board:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}: H.fold_or([b,c,d,e,f,g,h,i,j],a)

def ceiling(+board: G.Board) -> {Nat.is_le(peak(skyline(board)),20n) == Bool.not(G.is_lost(board)) : Bool}:
  match board:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      +x = {G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %occupied_height(x) : {Nat.is_le(_,20n) == Bool.not(G.is_lost(x)) : Bool}
      Limits.ceiling(O.rows(x))

def cancel_not(+a: Bool, +b: Bool, same: {Bool.not(a) == Bool.not(b) : Bool}) -> {a == b : Bool}:
  match a b:
    case True{} True{}: {==}
    case False{} False{}: {==}
    case True{} False{}: Equal.sym(Bool,False{},True{},same)
    case False{} True{}: Equal.sym(Bool,True{},False{},same)

def same_loss(+a: G.Board, +b: G.Board, same: {skyline(a) == skyline(b) : +List<Nat>}) ->
  {G.is_lost(a) == G.is_lost(b) : Bool}:
  cancel_not(G.is_lost(a),G.is_lost(b),
    Equal.trans(Bool,Bool.not(G.is_lost(a)),Nat.is_le(peak(skyline(a)),20n),Bool.not(G.is_lost(b)),
      Equal.sym(Bool,Nat.is_le(peak(skyline(a)),20n),Bool.not(G.is_lost(a)),ceiling(a)),
      Equal.trans(Bool,Nat.is_le(peak(skyline(a)),20n),Nat.is_le(peak(skyline(b)),20n),Bool.not(G.is_lost(b)),
        Equal.cong(+List<Nat>,Bool,xs => Nat.is_le(peak(xs),20n),skyline(a),skyline(b),same),ceiling(b))))

type Observation is Data:
  SkylineInvalid{}
  SkylineTopOut{}
  SkylinePlayed{columns: +List<Nat>, remaining: U32, lines: Nat}

def observe(outcome: G.Outcome) -> Observation:
  match outcome:
    case G.Invalid{}: SkylineInvalid{}
    case G.TopOut{}: SkylineTopOut{}
    case G.Played{G.State{board,remaining},lines}: SkylinePlayed{skyline(board),remaining,lines}

def finish_same(+lost: Bool, +a: G.Board, +b: G.Board, +mask: U32, +n: Nat, same: {skyline(a) == skyline(b) : +List<Nat>}) ->
  {observe(G.finish_if(a,mask,n,lost)) == observe(G.finish_if(b,mask,n,lost)) : Observation}:
  match lost:
    case True{}: {==}
    case False{}: Equal.cong(+List<Nat>,Observation,xs => SkylinePlayed{xs,mask,n},skyline(a),skyline(b),same)

def finish(+a: G.Board, +b: G.Board, +mask: U32, +n: Nat, +same: {skyline(a) == skyline(b) : +List<Nat>}) ->
  {observe(G.finish(mask,(a,n))) == observe(G.finish(mask,(b,n))) : Observation}:
  %same_loss(a,b,same) : {observe(G.finish_if(a,mask,n,G.is_lost(a))) == observe(G.finish_if(b,mask,n,_)) : Observation}
  finish_same(G.is_lost(a),a,b,mask,n,same)

# Guarantees: on a common fitting move with no full row on either merged board,
# both games top out together or both advance with identical heights, bag and clear count.
law skyline_no_clear_play:
  for +a: G.Board
  for +b: G.Board
  for +mask: U32
  for +piece: G.Piece
  for +rot: G.Rotation
  for +col: Nat
  for +same: {skyline(a) == skyline(b) : +List<Nat>}
  for +fits: {Nat.is_le(col,Nat.sub(10n,P.shape_width(G.shape(piece,rot)))) == True{} : Bool}
  for dry_a: {U32.is_zero(G.full_rows(G.merge(a,G.shape(piece,rot),col))) == True{} : Bool}
  for dry_b: {U32.is_zero(G.full_rows(G.merge(b,G.shape(piece,rot),col))) == True{} : Bool}
  {observe(G.play(G.Turn{a,mask,piece},rot,col)) == observe(G.play(G.Turn{b,mask,piece},rot,col)) : Observation}
def skyline_no_clear_play(a,b,mask,piece,rot,col,same,fits,dry_a,dry_b):
  +s = G.shape(piece,rot)
  +left = G.merge(a,s,col)
  +right = G.merge(b,s,col)
  %Equal.sym(G.Outcome,G.play(G.Turn{a,mask,piece},rot,col),G.finish(mask,(left,0n)),
    Frame.play_no_clear(a,mask,piece,rot,col,fits,dry_a)) :
    {observe(_) == observe(G.play(G.Turn{b,mask,piece},rot,col)) : Observation}
  %Equal.sym(G.Outcome,G.play(G.Turn{b,mask,piece},rot,col),G.finish(mask,(right,0n)),
    Frame.play_no_clear(b,mask,piece,rot,col,fits,dry_b)) :
    {observe(G.finish(mask,(left,0n))) == observe(_) : Observation}
  finish(left,right,mask,0n,skyline_same_merge(a,b,s,col,same))
