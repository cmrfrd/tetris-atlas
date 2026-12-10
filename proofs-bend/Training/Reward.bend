# Quality is measured on the settled, cleared board before the next draw.
import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Moves

type Objective is Data:
  Survival{}
  Quality{}

type BoardRisk is Data:
  BoardRisk{height: Nat, hole_depth: Nat}

def discount() -> F32:
  0.99

def quality_weight() -> F32:
  0.05

def drop_budget() -> Nat:
  20n

def board_with_full_headroom() -> Nat:
  16n

def hole_depth(n: Nat, +mask: U32, +height: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p:
      +y = U32.ctz(mask)
      Nat.add(Nat.sub(height,y),hole_depth(p,U32.and(mask,U32.sub(mask,1)),height))

def column_risk(+column: U32, risk: BoardRisk) -> BoardRisk:
  BoardRisk{height,depth} = risk
  +top = Game.height(column)
  +holes = U32.and(U32.not(column),U32.sub(U32.shln(1,top),1))
  BoardRisk{Nat.max(height,top),Nat.add(depth,hole_depth(U32.popcount(holes),holes,top))}

def board_risk(board: Game.Board) -> BoardRisk:
  Game.Board{a,b,c,d,e,f,g,h,i,j} = board
  first = column_risk(e,column_risk(d,column_risk(c,column_risk(b,column_risk(a,BoardRisk{0n,0n})))))
  column_risk(j,column_risk(i,column_risk(h,column_risk(g,column_risk(f,first)))))

def survives(outcome: Game.Outcome) -> Nat:
  match outcome:
    case Game.Played{next,lines}: 1n
    case _: 0n

def count_fitting(moves: +List<Policy.AtlasMove>, +turn: Game.Turn) -> Nat:
  match moves:
    case Nil{}: 0n
    case Con{move,tail}: Nat.add(survives(Policy.play_move(turn,move)),count_fitting(tail,turn))

def fitting_fraction(+turn: Game.Turn, +moves: +List<Policy.AtlasMove>) -> F32:
  F32.div(F32.from_nat(count_fitting(moves,turn)),F32.from_nat(List.length(&2,Policy.AtlasMove,moves)))

def draw_options(drawn: Maybe<&2,Game.Turn>) -> F32:
  match drawn:
    case None{}: 1.0
    case Some{Game.Turn{+board,+remaining,+piece}}:
      fitting_fraction(Game.Turn{board,remaining,piece},Moves.actions(piece))

def worst_options(pieces: +List<Game.Piece>, +state: Game.State) -> F32:
  match pieces:
    case Nil{}: 1.0
    case Con{piece,rest}:
      F32.min(draw_options(Game.draw(state,piece)),worst_options(rest,state))

def options(has_room: Bool, state: Game.State) -> F32:
  match has_room:
    # Every representative fits when there is room above all columns for a four-cell drop.
    case True{}: 1.0
    case False{}: worst_options(Game.pieces(),state)

def score_risk(state: Game.State, risk: BoardRisk) -> F32:
  BoardRisk{+height,depth} = risk
  headroom = F32.div(F32.from_nat(Nat.sub(drop_budget(),height)),F32.from_nat(drop_budget()))
  open_holes = F32.div(F32.from_nat(drop_budget()),F32.from_nat(Nat.add(drop_budget(),depth)))
  flexibility = options(Nat.is_le(height,board_with_full_headroom()),state)
  F32.add(F32.add(F32.mul(0.4,headroom),F32.mul(0.4,open_holes)),F32.mul(0.2,flexibility))

def quality(state: Game.State) -> F32:
  Game.State{+board,remaining} = state
  score_risk(Game.State{board,remaining},board_risk(board))

def shaped(quality: F32) -> F32:
  F32.add(F32.sub(1.0,quality_weight()),F32.mul(quality_weight(),quality))

def placement(objective: Objective, state: Game.State) -> F32:
  match objective:
    case Survival{}: 1.0
    case Quality{}: shaped(quality(state))

def backup(reward: F32, value: F32) -> F32:
  F32.add(F32.mul(F32.sub(1.0,discount()),reward),F32.mul(discount(),value))
