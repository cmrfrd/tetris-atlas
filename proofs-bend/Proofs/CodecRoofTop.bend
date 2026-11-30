import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofBandLaws.bend as Band
import ./CodecRoofBoard.bend as BoardProof
import ./CodecRoofBoardLaws.bend as Board
import ./CodecRoofTopLaws.bend as Laws
import ./CodecRoofWindowLaws.bend as Window
import ./Height.bend as Height

def same_height(+left: U32, +right: U32, left_tall: {Nat.is_le(17n, Game.height(left)) == True{} : Bool},
  right_tall: {Nat.is_le(17n, Game.height(right)) == True{} : Bool}, same: {U32.shrn(left, 12n) == U32.shrn(right, 12n) : U32}) ->
  {Game.height(left) == Game.height(right) : Nat}:
  +lh = Game.height(left)
  +rh = Game.height(right)
  +l = Nat.sub(lh, 12n)
  +r = Nat.sub(rh, 12n)
  +l_top = Game.height(U32.shrn(left, 12n))
  +r_top = Game.height(U32.shrn(right, 12n))
  +left_part = A.sub_partition(lh, 12n, A.le_trans(12n, 17n, lh, {==}, left_tall))
  +right_part = A.sub_partition(rh, 12n, A.le_trans(12n, 17n, rh, {==}, right_tall))
  +joined = Equal.trans(Nat, l, l_top, r, Equal.sym(Nat, l_top, l, Height.shrn(12n, left)),
    Equal.trans(Nat, l_top, r_top, r,
      Equal.cong(U32, Nat, column => Game.height(column), U32.shrn(left, 12n), U32.shrn(right, 12n), same), Height.shrn(12n, right)))
  Equal.trans(Nat, lh, 12n+l, rh, Equal.sym(Nat, 12n+l, lh, left_part),
    Equal.trans(Nat, 12n+l, 12n+r, rh, Equal.cong(Nat, Nat, n => 12n+n, l, r, joined), right_part))

def trim(+column: U32, +extra: Nat) ->
  {U32.shrn(U32.shrn(column, 12n), extra) == U32.shrn(column, Nat.add(extra, 12n)) : U32}:
  match extra:
    case 0n: {==}
    case 1n+k:
      Equal.cong(U32, U32, bits => U32.shr(bits), U32.shrn(U32.shrn(column, 12n), k), U32.shrn(column, Nat.add(k, 12n)), trim(column, k))

def small_cut(+height: Nat, tall: {Nat.is_le(17n, height) == True{} : Bool}) ->
  {Nat.add(Nat.sub(height, 17n), 12n) == Nat.sub(height, 5n) : Nat}:
  +extra = Nat.sub(height, 17n)
  Equal.trans(Nat, Nat.add(extra, 12n), 12n+extra, Nat.sub(height, 5n), A.add_comm(extra, 12n),
    Equal.cong(Nat, Nat, n => Nat.sub(n, 5n), 17n+extra, height, A.sub_partition(height, 17n, tall)))

def deeper(+column: U32, tall: {Nat.is_le(17n, Game.height(column)) == True{} : Bool}) ->
  {U32.shrn(U32.shrn(column, 12n), Nat.sub(Game.height(column), 17n)) == U32.shrn(column, Band.cut(column)) : U32}:
  +height = Game.height(column)
  +extra = Nat.sub(height, 17n)
  Equal.trans(U32, U32.shrn(U32.shrn(column, 12n), extra), U32.shrn(column, Nat.add(extra, 12n)), U32.shrn(column, Band.cut(column)),
    trim(column, extra), Equal.cong(Nat, U32, n => U32.shrn(column, n), Nat.add(extra, 12n), Band.cut(column), small_cut(height, tall)))

def summary(+left: U32, +right: U32, same: Laws.TopSame<left, right>) -> Window.ColumnSame<left, right>:
  Laws.SameTop{+lt, +rt, +bits} = same
  +heights = same_height(left, right, lt, rt, bits)
  +lh = Game.height(left)
  +rh = Game.height(right)
  +ld = Nat.sub(lh, 17n)
  +rd = Nat.sub(rh, 17n)
  +l = U32.shrn(left, Band.cut(left))
  +r = U32.shrn(right, Band.cut(right))
  +la = U32.shrn(U32.shrn(left, 12n), ld)
  +ra = U32.shrn(U32.shrn(right, 12n), rd)
  +rb = U32.shrn(U32.shrn(right, 12n), ld)
  +top = Equal.trans(U32, l, la, r, Equal.sym(U32, la, l, deeper(left, lt)),
    Equal.trans(U32, la, rb, r, Equal.cong(U32, U32, v => U32.shrn(v, ld), U32.shrn(left, 12n), U32.shrn(right, 12n), bits),
      Equal.trans(U32, rb, ra, r,
        Equal.cong(Nat, U32, h => U32.shrn(U32.shrn(right, 12n), Nat.sub(h, 17n)), lh, rh, heights), deeper(right, rt))))
  Window.Same{heights, Equal.trans(U32, l, r, U32.shrn(right, Band.cut(left)), top,
    Equal.cong(Nat, U32, h => U32.shrn(right, Nat.sub(h, 5n)), rh, lh, Equal.sym(Nat, lh, rh, heights)))}

def as_five(+left: Game.Board, +right: Game.Board, same: Laws.TopBoard<left, right>) -> Board.BoardSame<left, right>:
  match left right:
    case Game.Board{a,b,c,d,e,f,g,h,i,j} Game.Board{p,q,r,s,t,u,v,w,x,y}:
      Laws.SameRoof{aa,bb,cc,dd,ee,ff,gg,hh,ii,jj} = same
      Board.SameBoard{summary(a,p,aa), summary(b,q,bb), summary(c,r,cc), summary(d,s,dd), summary(e,t,ee),
        summary(f,u,ff), summary(g,v,gg), summary(h,w,hh), summary(i,x,ii), summary(j,y,jj)}

def Laws.codec_roof_top_eight_board(left, right, live, same):
  Board.codec_roof_five_cell_board(left, right, live, as_five(left, right, same))
