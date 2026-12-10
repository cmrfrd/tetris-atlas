import Base
import ../Tetris/Game.bend as Game
import ./Height.bend as Height

# Small upper-band lemmas shared by the board-wide and fit-only roof proofs.

def remaining_height(+left: U32, +right: U32,
  same: {U32.shrn(left,12n) == U32.shrn(right,12n) : U32}) ->
  {Nat.sub(Game.height(left),12n) == Nat.sub(Game.height(right),12n) : Nat}:
  +l = Nat.sub(Game.height(left),12n)
  +r = Nat.sub(Game.height(right),12n)
  +left_top = U32.shrn(left,12n)
  +right_top = U32.shrn(right,12n)
  +lt = Game.height(left_top)
  +rt = Game.height(right_top)
  Equal.trans(Nat,l,lt,r,Equal.sym(Nat,lt,l,Height.shrn(12n,left)),
    Equal.trans(Nat,lt,rt,r,Equal.cong(U32,Nat,bits => Game.height(bits),left_top,right_top,same),Height.shrn(12n,right)))

def trim(+column: U32, +extra: Nat) ->
  {U32.shrn(U32.shrn(column,12n),extra) == U32.shrn(column,Nat.add(extra,12n)) : U32}:
  match extra:
    case 0n: {==}
    case 1n+k:
      Equal.cong(U32,U32,bits => U32.shr(bits),U32.shrn(U32.shrn(column,12n),k),
        U32.shrn(column,Nat.add(k,12n)),trim(column,k))

def keep_upper(column: U32) -> U32:
  U32.shln(U32.shrn(column,12n),12n)

def same_upper(+column: U32) ->
  {U32.shrn(column,12n) == U32.shrn(keep_upper(column),12n) : U32}:
  match column:
    case U32{WCon{_, WCon{_, WCon{_, WCon{_, WCon{_, WCon{_, WCon{_, WCon{_, WCon{_, WCon{_, WCon{_, WCon{_, WCon{b12, WCon{b13, WCon{b14, WCon{b15, WCon{b16, WCon{b17, WCon{b18, WCon{b19, WCon{b20, WCon{b21, WCon{b22, WCon{b23, WCon{b24, WCon{b25, WCon{b26, WCon{b27, WCon{b28, WCon{b29, WCon{b30, WCon{b31, WNil{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}: {==}
