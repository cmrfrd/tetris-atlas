import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBackwardModel.bend as Direct
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofDirectSelectorLaws.bend as Laws

def compare(~C: Data,~project: Upper.Cursor -> Merge.Key,~select: C -> Upper.Byte -> U32,~mode: C,
  ~fixed: Upper.Byte -> U32,~agrees: @+byte: Upper.Byte -> {fixed(byte) == select(mode,byte) : U32},
  +stages: +List<Upper.Stage>,options: +List<Upper.Byte>,+query: Bin.Bin,+key: Merge.Key,+holes: Nat,+odd: Bool) ->
  {Direct.fixed_options(~project,~fixed,stages,options,query,key,holes,odd) ==
    Direct.count(~C,~project,~select,stages,options,mode,query,key,holes,odd) : Nat}:
  match stages options:
    case Nil{} _: {==}
    case Con{_,_} Nil{}: {==}
    case Con{Upper.Stage{_,+shapes},+tail} Con{Upper.Byte{+raw,+cost,+cells},+rest}:
      +byte : Upper.Byte = Upper.Byte{raw,cost,cells}
      +cursor = Merge.cursor(key)
      +before = fixed(byte)
      +after = select(mode,byte)
      +charge = Nat.add(holes,cost)
      +allowed = Nat.is_le(charge,Bin.cap(query))
      +flipped = Bool.xor(Nat.is_eq(Nat.mod(cells,2n),1n),odd)
      +later = Upper.head_options(tail)
      +next = project(Upper.with_column(cursor,after,byte))
      +old = Direct.fixed_options(~project,~fixed,tail,later,query,next,charge,flipped)
      +new = Direct.count(~C,~project,~select,tail,later,mode,query,next,charge,flipped)
      +gate = Frontier.possible(Upper.with_window(cursor,after),shapes)
      +left = Direct.admit(Frontier.possible(Upper.with_window(cursor,before),shapes),_ =>
        Bool.pick(Nat,allowed,Direct.fixed_options(~project,~fixed,tail,later,query,project(Upper.with_column(cursor,before,byte)),charge,flipped),0n))
      +aligned = Direct.admit(gate,_ => Bool.pick(Nat,allowed,old,0n))
      +right = Direct.admit(gate,_ => Bool.pick(Nat,allowed,new,0n))
      +same_column = Equal.cong(U32,Nat,column =>
        Direct.admit(Frontier.possible(Upper.with_window(cursor,column),shapes),_ =>
          Bool.pick(Nat,allowed,Direct.fixed_options(~project,~fixed,tail,later,query,project(Upper.with_column(cursor,column,byte)),charge,flipped),0n)),
        before,after,agrees(byte))
      +same_choice = Equal.trans(Nat,left,aligned,right,same_column,
        Equal.cong(Nat,Nat,n => Direct.admit(gate,_ => Bool.pick(Nat,allowed,n,0n)),old,new,
          compare(~C,~project,~select,~mode,~fixed,~agrees,tail,later,query,next,charge,flipped)))
      +a = Direct.fixed_options(~project,~fixed,stages,rest,query,key,holes,odd)
      +b = Direct.count(~C,~project,~select,stages,rest,mode,query,key,holes,odd)
      Equal.trans(Nat,Nat.add(left,a),Nat.add(right,a),Nat.add(right,b),
        Equal.cong(Nat,Nat,n => Nat.add(n,a),left,right,same_choice),
        Equal.cong(Nat,Nat,n => Nat.add(right,n),a,b,compare(~C,~project,~select,~mode,~fixed,~agrees,stages,rest,query,key,holes,odd)))

def Laws.codec_roof_direct_selectors_agree(C,project,select,mode,fixed,agrees,stages,query,key,holes,odd):
  compare(~C,~project,~select,~mode,~fixed,~agrees,stages,Upper.head_options(stages),query,key,holes,odd)
