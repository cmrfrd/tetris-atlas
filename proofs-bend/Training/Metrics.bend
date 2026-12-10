# Optional aggregates over replay positions in an optimizer batch.
import Base
import ../Tetris/Game.bend as Game

type Totals is Data:
  Totals{value: F32, entropy: F32, target: F32, heights: Nat, peak: Nat, holes: Nat, bumpiness: Nat}

type Surface is Data:
  Surface{height: Nat, previous: Nat, holes: Nat, bumpiness: Nat}

def empty() -> Totals:
  Totals{0.0,0.0,0.0,0n,0n,0n,0n}

def start(enabled: Bool) -> Maybe<&2,Totals>:
  match enabled:
    case False{}: None{}
    case True{}: Some{empty()}

def column(+bits: U32, surface: Surface) -> Surface:
  Surface{height,+previous,holes,bumpiness} = surface
  +top = Game.height(bits)
  difference = Nat.add(Nat.sub(top,previous),Nat.sub(previous,top))
  Surface{Nat.max(height,top),top,Nat.add(holes,Nat.sub(top,U32.popcount(bits))),Nat.add(bumpiness,difference)}

def surface(board: Game.Board) -> Surface:
  Game.Board{+a,b,c,d,e,f,g,h,i,j} = board
  first = column(e,column(d,column(c,column(b,column(a,Surface{0n,Game.height(a),0n,0n})))))
  column(j,column(i,column(h,column(g,column(f,first)))))

def add(values: Totals, board: Surface, prediction: F32, entropy: F32, target: F32) -> Totals:
  Totals{total_value,total_entropy,total_target,heights,peak,holes,bumpiness} = values
  Surface{+height,previous,board_holes,roughness} = board
  Totals{F32.add(total_value,prediction),F32.add(total_entropy,entropy),F32.add(total_target,target),
    Nat.add(heights,height),Nat.max(peak,height),Nat.add(holes,board_holes),Nat.add(bumpiness,roughness)}

# H(p) uses the same stable softplus tail as the per-sample cross-entropy.
def record(previous: Maybe<&2,Totals>, turn: Game.Turn, +prediction: F32, logit: F32,
  positive: F32, tail: F32, target: F32) -> Maybe<&2,Totals>:
  match previous:
    case None{}: None{}
    case Some{totals}:
      Game.Turn{board,remaining,piece} = turn
      entropy = F32.add(F32.sub(positive,F32.mul(logit,prediction)),tail)
      Some{add(totals,surface(board),prediction,entropy,target)}
