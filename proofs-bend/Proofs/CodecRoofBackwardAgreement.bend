import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBackward.bend as FoldProof
import ./CodecRoofBackwardLaws.bend as Fold
import ./CodecRoofBackwardModel.bend as Direct
import ./CodecRoofChoiceMassLaws.bend as Choice
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofStageScoreLaws.bend as Stage
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofBackwardAgreementLaws.bend as Laws

def partial(~project: Upper.Cursor -> Merge.Key,~chosen: Upper.Byte -> U32,
  +schedule: +List<Upper.Stage>,options: +List<Upper.Byte>,+query: Bin.Bin,+key: Merge.Key,+holes: Nat,+odd: Bool) -> Nat:
  match schedule:
    case Nil{}: Bin.score(query,key,holes,odd)
    case Con{Upper.Stage{_,shapes},tail}:
      Stage.raw_score(~Bin.Bin,~Fold.score(~project,~chosen,tail),~project,~chosen,options,
        Choice.Source{query,Bin.cap(query),Merge.cursor(key),shapes},holes,odd)

def all_options(~project: Upper.Cursor -> Merge.Key,~chosen: Upper.Byte -> U32,
  schedule: +List<Upper.Stage>,+query: Bin.Bin,+key: Merge.Key,+holes: Nat,+odd: Bool) ->
  {Fold.score(~project,~chosen,schedule)(query,key,holes,odd) ==
    partial(~project,~chosen,schedule,Upper.head_options(schedule),query,key,holes,odd) : Nat}:
  match schedule:
    case Nil{}: {==}
    case Con{Upper.Stage{_,_},_}: {==}

def gate_agrees(~project: Upper.Cursor -> Merge.Key,~score: Label.Score(~Bin.Bin),
  blocked: Bool,+column: U32,+byte: Upper.Byte,+source: Choice.Source<Bin.Bin>,+holes: Nat,+odd: Bool) ->
  {Stage.gate(~Bin.Bin,~score,~project,blocked,column,byte,source,holes,odd) ==
    Direct.admit(blocked,_ => Stage.open_score(~Bin.Bin,~score,~project,column,byte,source,holes,odd)) : Nat}:
  match blocked:
    case True{}: {==}
    case False{}: {==}

def compare(~C: Data,~project: Upper.Cursor -> Merge.Key,~represent: C -> Upper.Byte -> U32,
  ~mode: C,~chosen: Upper.Byte -> U32,~same: @+byte: Upper.Byte -> {chosen(byte) == represent(mode,byte) : U32},
  +schedule: +List<Upper.Stage>,options: +List<Upper.Byte>,+query: Bin.Bin,+key: Merge.Key,+holes: Nat,+odd: Bool) ->
  {partial(~project,~chosen,schedule,options,query,key,holes,odd) ==
    Direct.count(~C,~project,~represent,schedule,options,mode,query,key,holes,odd) : Nat}:
  match schedule options:
    case Nil{} _: {==}
    case Con{Upper.Stage{_,_},_} Nil{}: {==}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{Upper.Byte{+raw,+cost,+cells},+rest}:
      +byte : Upper.Byte = Upper.Byte{raw,cost,cells}
      +source : Choice.Source<Bin.Bin> = Choice.Source{query,Bin.cap(query),Merge.cursor(key),shapes}
      +column = represent(mode,byte)
      +blocked = Choice.blocked(~Bin.Bin,source,column)
      +next = project(Upper.with_column(Merge.cursor(key),column,byte))
      +charge = Nat.add(holes,cost)
      +flipped = Bool.xor(Nat.is_eq(Nat.mod(cells,2n),1n),odd)
      +inside = Nat.is_le(charge,Bin.cap(query))
      +old = Stage.byte_score(~Bin.Bin,~Fold.score(~project,~chosen,tail),~project,~chosen,byte,source,holes,odd)
      +aligned = Stage.gate(~Bin.Bin,~Fold.score(~project,~chosen,tail),~project,blocked,column,byte,source,holes,odd)
      +left = Fold.score(~project,~chosen,tail)(query,next,charge,flipped)
      +middle = partial(~project,~chosen,tail,Upper.head_options(tail),query,next,charge,flipped)
      +right = Direct.count(~C,~project,~represent,tail,Upper.head_options(tail),mode,query,next,charge,flipped)
      +before = Direct.admit(blocked,_ => Bool.pick(Nat,inside,left,0n))
      +after = Direct.admit(blocked,_ => Bool.pick(Nat,inside,right,0n))
      +same_column = Equal.cong(U32,Nat,col =>
        Stage.gate(~Bin.Bin,~Fold.score(~project,~chosen,tail),~project,Choice.blocked(~Bin.Bin,source,col),col,byte,source,holes,odd),
        chosen(byte),column,same(byte))
      +same_tail = Equal.trans(Nat,left,middle,right,all_options(~project,~chosen,tail,query,next,charge,flipped),
        compare(~C,~project,~represent,~mode,~chosen,~same,tail,Upper.head_options(tail),query,next,charge,flipped))
      +same_byte = Equal.trans(Nat,old,aligned,after,same_column,
        Equal.trans(Nat,aligned,before,after,
          gate_agrees(~project,~Fold.score(~project,~chosen,tail),blocked,column,byte,source,holes,odd),
          Equal.cong(Nat,Nat,n => Direct.admit(blocked,_ => Bool.pick(Nat,inside,n,0n)),left,right,same_tail)))
      +remaining = partial(~project,~chosen,schedule,rest,query,key,holes,odd)
      +new_remaining = Direct.count(~C,~project,~represent,schedule,rest,mode,query,key,holes,odd)
      Equal.trans(Nat,Nat.add(old,remaining),Nat.add(after,remaining),Nat.add(after,new_remaining),
        Equal.cong(Nat,Nat,n => Nat.add(n,remaining),old,after,same_byte),
        Equal.cong(Nat,Nat,n => Nat.add(after,n),remaining,new_remaining,
          compare(~C,~project,~represent,~mode,~chosen,~same,schedule,rest,query,key,holes,odd)))

def Laws.codec_roof_backward_model_agrees(C,project,represent,mode,chosen,same,schedule,query,key,holes,odd):
  +options = Upper.head_options(schedule)
  Equal.trans(Nat,Fold.score(~project,~chosen,schedule)(query,key,holes,odd),
    partial(~project,~chosen,schedule,options,query,key,holes,odd),
    Direct.score(~C,~project,~represent,mode,schedule)(query,key,holes,odd),
    all_options(~project,~chosen,schedule,query,key,holes,odd),
    compare(~C,~project,~represent,~mode,~chosen,~same,schedule,options,query,key,holes,odd))
