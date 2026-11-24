import Base
import ../Tetris/Game.bend as Game
import ./Policy.bend as Policy

def append(left: +List<Game.State>, +right: +List<Game.State>) -> +List<Game.State>:
  match left:
    case Nil{}: right
    case Con{head, tail}: Con{head, append(tail, right)}

def Into(+nodes: +List<Game.State>, outcome: Game.Outcome) -> Data:
  match outcome:
    case Game.Invalid{}: Empty
    case Game.TopOut{}: Empty
    case Game.Played{state, lines}: Policy.Member(state, nodes)

def Reply(+turn: Game.Turn, +nodes: +List<Game.State>) -> Data:
  Sigma<&2, &2, Policy.AtlasMove, move => Into(nodes, Policy.play_move(turn, move))>

# The unchanged obligations for the remaining draws travel with the reply.
def Guarded(+turn: Game.Turn, +nodes: +List<Game.State>, +rest: Bool) -> Data:
  Sigma<&2, &2, {rest == True{} : Bool}, _ => Reply(turn, nodes)>

def merged(chunks: +List<+List<Game.State>>) -> +List<Game.State>:
  match chunks:
    case Nil{}: Nil{}
    case Con{first, later}: append(first, merged(later))

def PartReply(+turn: Game.Turn, chunks: +List<+List<Game.State>>, +rest: Bool) -> Data:
  match chunks:
    case Nil{}: Empty
    case Con{first, later}: Either<&2, &2, Guarded(turn, first, rest), PartReply(turn, later, rest)>

type DrawLayer is Data:
  DrawLayer{turn: Game.Turn, baseline: +List<Game.State>, added: +List<Game.State>}

def BaselineReplies(draws: +List<DrawLayer>) -> Data:
  match draws:
    case Nil{}: Unit
    case Con{DrawLayer{turn, baseline, added}, rest}:
      Sigma<&2, &2, Reply(turn, baseline), _ => BaselineReplies(rest)>

def ExpandedReplies(draws: +List<DrawLayer>) -> Data:
  match draws:
    case Nil{}: Unit
    case Con{DrawLayer{turn, baseline, added}, rest}:
      Sigma<&2, &2, Reply(turn, append(baseline, added)), _ => ExpandedReplies(rest)>

# One draw must use an added child. All other draws may use either child layer.
def AddedReply(draws: +List<DrawLayer>) -> Data:
  match draws:
    case Nil{}: Empty
    case Con{DrawLayer{+turn, +baseline, +added}, +rest}:
      Either<&2, &2,
        Sigma<&2, &2, Reply(turn, added), _ => ExpandedReplies(rest)>,
        Sigma<&2, &2, Reply(turn, append(baseline, added)), _ => AddedReply(rest)>>

def ReusedReplies(+draws: +List<DrawLayer>) -> Data:
  Either<&2, &2, BaselineReplies(draws), AddedReply(draws)>
