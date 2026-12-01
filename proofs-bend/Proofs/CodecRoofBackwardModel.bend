import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecRoofTerminalBin.bend as Bin

def stage_shapes(stage: Upper.Stage) -> +List<Game.Shape>:
  Upper.Stage{_,shapes} = stage
  shapes

def admit(blocked: Bool,descend: Unit -> Nat) -> Nat:
  match blocked:
    case True{}: 0n
    case False{}: descend(Unit{})

def count(~C: Data,~project: Upper.Cursor -> Merge.Key,~represent: C -> Upper.Byte -> U32,
  +stages: +List<Upper.Stage>,options: +List<Upper.Byte>,+mode: C,+query: Bin.Bin,+key: Merge.Key,+holes: Nat,+odd: Bool) -> Nat:
  match stages options:
    case Nil{} _: Bin.score(query,key,holes,odd)
    case Con{_,_} Nil{}: 0n
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+byte,rest}:
      Upper.Byte{_,+cost,+cells} = byte
      +cursor = Merge.cursor(key)
      +column = represent(mode,byte)
      +charge = Nat.add(holes,cost)
      +blocked = Frontier.possible(Upper.with_window(cursor,column),shapes)
      +flipped = Bool.xor(Nat.is_eq(Nat.mod(cells,2n),1n),odd)
      Nat.add(admit(blocked,_ => Bool.pick(Nat,Nat.is_le(charge,Bin.cap(query)),
        count(~C,~project,~represent,tail,Upper.head_options(tail),mode,query,project(Upper.with_column(cursor,column,byte)),charge,flipped),0n)),
        count(~C,~project,~represent,Con{Upper.Stage{all,shapes},tail},rest,mode,query,key,holes,odd))

def score(~C: Data,~project: Upper.Cursor -> Merge.Key,~represent: C -> Upper.Byte -> U32,+mode: C,+stages: +List<Upper.Stage>) -> @+query: Bin.Bin -> @+key: Merge.Key -> @+holes: Nat -> @+odd: Bool -> Nat:
  query => key => holes => odd => count(~C,~project,~represent,stages,Upper.head_options(stages),mode,query,key,holes,odd)

def fixed_options(~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +stages: +List<Upper.Stage>,options: +List<Upper.Byte>,+bin: Bin.Bin,+key: Merge.Key,+holes: Nat,+odd: Bool) -> Nat:
  count(~Unit,~project,~(_ => represent),stages,options,Unit{},bin,key,holes,odd)

def fixed_score(~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,+stages: +List<Upper.Stage>) ->
  @+query: Bin.Bin -> @+key: Merge.Key -> @+holes: Nat -> @+odd: Bool -> Nat:
  query => key => holes => odd => fixed_options(~project,~represent,stages,Upper.head_options(stages),query,key,holes,odd)
