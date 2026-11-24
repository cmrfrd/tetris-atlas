import Base
import ../Tetris/Game.bend as G

type ColumnPair is Data:
  ColumnPair{left: U32, right: U32}

def lefts(pairs: +List<ColumnPair>) -> +List<U32>:
  match pairs:
    case Nil{}: []
    case Con{ColumnPair{left,right},tail}: Con{left,lefts(tail)}

def rights(pairs: +List<ColumnPair>) -> +List<U32>:
  match pairs:
    case Nil{}: []
    case Con{ColumnPair{left,right},tail}: Con{right,rights(tail)}

def unions(pairs: +List<ColumnPair>) -> +List<U32>:
  match pairs:
    case Nil{}: []
    case Con{ColumnPair{left,right},tail}: Con{U32.or(left,right),unions(tail)}

def boards(before: G.Board, added: G.Board) -> +List<ColumnPair>:
  G.Board{a,b,c,d,e,f,g,h,i,j} = before
  G.Board{p,q,r,s,t,u,v,w,x,y} = added
  [ColumnPair{a,p},ColumnPair{b,q},ColumnPair{c,r},ColumnPair{d,s},ColumnPair{e,t},
   ColumnPair{f,u},ColumnPair{g,v},ColumnPair{h,w},ColumnPair{i,x},ColumnPair{j,y}]
