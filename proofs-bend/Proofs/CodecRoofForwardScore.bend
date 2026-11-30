import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofBackward.bend as BackwardProof
import ./CodecRoofBackwardLaws.bend as Backward
import ./CodecRoofChoiceMassLaws.bend as Choice
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofMerge.bend as MergeProof
import ./CodecRoofMergeLaws.bend as Geometry
import ./CodecRoofStageScoreLaws.bend as Stage
import ./CodecRoofTerminalObservation.bend as Bin
import ./CodecRoofUpper.bend as UpperProof
import ./CodecRoofUpperLaws.bend as UpperRules
import ./CodecRoofWeightedLaws.bend as Weight
import ./CodecRoofForwardScoreLaws.bend as Laws

def parity_cell(bit: Bool) -> {Laws.bit(Bool.pick(Nat,bit,1n,0n)) == bit : Bool}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def canonical(value: Nat) -> {Nat.mod(value,2n) == Bool.pick(Nat,Laws.bit(value),1n,0n) : Nat}:
  match value:
    case 0n: {==}
    case 1n: {==}
    case 2n++k:
      +low = Nat.mod(k,2n)
      +remainder = Nat.mod(2n+k,2n)
      +as_cell = Bool.pick(Nat,Laws.bit(k),1n,0n)
      Equal.trans(Nat,remainder,low,Bool.pick(Nat,Laws.bit(2n+k),1n,0n),UpperProof.parity_pair(k),
        Equal.trans(Nat,low,as_cell,Bool.pick(Nat,Laws.bit(2n+k),1n,0n),canonical(k),
          Equal.cong(Nat,Nat,n => Bool.pick(Nat,Nat.is_eq(n,1n),1n,0n),low,remainder,
            Equal.sym(Nat,remainder,low,UpperProof.parity_pair(k)))))

def parity_mod(+value: Nat) -> {Laws.bit(Nat.mod(value,2n)) == Laws.bit(value) : Bool}:
  +chosen = Laws.bit(value)
  +cell = Bool.pick(Nat,chosen,1n,0n)
  Equal.trans(Bool,Laws.bit(Nat.mod(value,2n)),Laws.bit(cell),chosen,
    Equal.cong(Nat,Bool,Laws.bit,Nat.mod(value,2n),cell,canonical(value)),parity_cell(chosen))

def next_parity(+before: Nat,+extra: Nat) ->
  {Laws.bit(Nat.mod(Nat.add(before,extra),2n)) == Bool.xor(Laws.bit(extra),Laws.bit(before)) : Bool}:
  +sum = Nat.add(before,extra)
  +modded = Nat.mod(Nat.add(Nat.mod(before,2n),extra),2n)
  +added = Nat.mod(Nat.add(Bool.pick(Nat,Laws.bit(before),1n,0n),extra),2n)
  +target = Bool.xor(Laws.bit(extra),Laws.bit(before))
  Equal.trans(Bool,Laws.bit(Nat.mod(sum,2n)),Laws.bit(sum),target,parity_mod(sum),
    Equal.trans(Bool,Laws.bit(sum),Nat.is_eq(modded,1n),target,
      Equal.cong(Nat,Bool,n => Nat.is_eq(n,1n),Nat.mod(sum,2n),modded,
        Equal.sym(Nat,modded,Nat.mod(sum,2n),UpperRules.codec_roof_upper_parity_step(before,extra))),
      Equal.trans(Bool,Nat.is_eq(modded,1n),Nat.is_eq(added,1n),target,
        Equal.cong(Nat,Bool,n => Nat.is_eq(Nat.mod(Nat.add(n,extra),2n),1n),Nat.mod(before,2n),Bool.pick(Nat,Laws.bit(before),1n,0n),canonical(before)),
        Geometry.codec_roof_merge_parity_exact(extra,Laws.bit(before)))))

def on_cap(~mode: Forward.Columns,+query: Bin.Bin,stages: +List<Upper.Stage>,+cursor: Upper.Cursor,
  inside: {Nat.is_le(Forward.holes(cursor),Backward.cap(query)) == True{} : Bool}) ->
  {Laws.at(~mode,query,stages,cursor) == Laws.code(~mode,query,stages,cursor) : Nat}:
  match stages:
    case Con{_,_}: {==}
    case Nil{}:
      +count = Laws.code(~mode,query,[],cursor)
      Equal.cong(Bool,Nat,allowed => Bool.pick(Nat,allowed,count,0n),Nat.is_le(Forward.holes(cursor),Backward.cap(query)),True{},inside)

def and_false(flag: Bool) -> {Bool.and(flag,False{}) == False{} : Bool}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def full_terminal_denied(+cursor: Upper.Cursor,+cap: Nat,+border: Frontier.Border,
  over: {Nat.is_le(Forward.holes(cursor),cap) == False{} : Bool}) ->
  {Upper.terminal(cursor,cap,border) == False{} : Bool}:
  Upper.Cursor{+tail,+runs,+common,+occupied,+holes,_} = cursor
  +rows = Bool.and(U32.is_zero(common),U32.is_eq(occupied,255))
  +allows = Bool.and(Frontier.separated(runs),Bool.not(Upper.at_wall(tail,border)))
  %Equal.sym(Bool,Nat.is_le(holes,cap),False{},over) : {Bool.and(rows,Bool.and(_,allows)) == False{} : Bool}
  and_false(rows)

def terminal_cases(~mode: Forward.Columns,fit: Bool,+query: Bin.Bin,+cursor: Upper.Cursor,
  +known: {Nat.is_le(Forward.holes(cursor),Backward.cap(query)) == fit : Bool}) ->
  {Bool.pick(Nat,fit,Laws.code(~mode,query,[],cursor),0n) == Laws.selected(query,cursor) : Nat}:
  match fit query cursor:
    case False{} Bin.Bin{+cap,+border,+wanted,+odd} Upper.Cursor{_,_,_,_,+holes,+cells}:
      +gate = Upper.terminal(cursor,cap,border)
      Equal.cong(Bool,Nat,pass => Bin.indicator(pass,Nat.is_eq(holes,wanted),odd,Laws.bit(cells)),False{},gate,
        Equal.sym(Bool,gate,False{},full_terminal_denied(cursor,cap,border,known)))
    case True{} Bin.Bin{+cap,+border,+wanted,+odd} Upper.Cursor{_,_,_,_,+holes,+cells}:
      Equal.cong(Bool,Nat,pass => Bin.indicator(pass,Nat.is_eq(holes,wanted),odd,Laws.bit(cells)),
        Upper.terminal(Merge.cursor(Merge.key(cursor)),cap,border),Upper.terminal(cursor,cap,border),
        Geometry.codec_roof_merge_terminal_exact(cursor,holes,cells,cap,border,known))

def Laws.codec_roof_cursor_terminal_score(mode,query,cursor):
  terminal_cases(~mode,Nat.is_le(Forward.holes(cursor),Backward.cap(query)),query,cursor,{==})

def from_source(+query: Bin.Bin,+before: Upper.Cursor,+shapes: +List<Game.Shape>) -> Choice.Source<Bin.Bin>:
  Choice.Source{query,Backward.cap(query),Merge.cursor(Merge.key(before)),shapes}

def if_fits(+fit: Bool,+source: Nat,+target: Nat,
  same: {fit == True{} : Bool} -> {source == target : Nat}) ->
  {Bool.pick(Nat,fit,source,0n) == Bool.pick(Nat,fit,target,0n) : Nat}:
  match fit:
    case False{}: {==}
    case True{}: same({==})

def open_exact(~mode: Forward.Columns,+query: Bin.Bin,+tail: +List<Upper.Stage>,before: Upper.Cursor,+shapes: +List<Game.Shape>,byte: Upper.Byte) ->
  {Stage.open_score(~Bin.Bin,~Backward.score(~Merge.key,~Forward.column(mode),tail),~Merge.key,
      Forward.column(mode,byte),byte,from_source(query,before,shapes),Forward.holes(before),Laws.parity(before)) ==
    Bool.pick(Nat,Nat.is_le(Forward.holes(Upper.with_column(before,Forward.column(mode,byte),byte)),Backward.cap(query)),
      Laws.at(~mode,query,tail,Upper.with_column(before,Forward.column(mode,byte),byte)),0n) : Nat}:
  match before byte:
    case Upper.Cursor{Upper.Tail{+a,+b,+c},+runs,+common,+occupied,+holes,+cells} Upper.Byte{+bits,+cost,+added}:
      +column = Forward.column(mode,byte)
      +next = Upper.with_column(before,column,byte)
      +reduced = Merge.key(Upper.with_column(Merge.cursor(Merge.key(before)),column,byte))
      +full = Merge.key(next)
      +charge = Nat.add(holes,cost)
      +jumps = Bool.xor(Laws.bit(added),Laws.bit(cells))
      +parity = Laws.parity(next)
      +limit = Backward.cap(query)
      +earlier = Backward.score(~Merge.key,~Forward.column(mode),tail)(query,reduced,charge,jumps)
      if_fits(Nat.is_le(charge,limit),earlier,Laws.at(~mode,query,tail,next),fit =>
        Equal.trans(Nat,earlier,Backward.score(~Merge.key,~Forward.column(mode),tail)(query,full,charge,jumps),Laws.at(~mode,query,tail,next),
          Equal.cong(Merge.Key,Nat,key => Backward.score(~Merge.key,~Forward.column(mode),tail)(query,key,charge,jumps),
            reduced,full,Geometry.codec_roof_merge_column_exact(before,column,byte)),
          Equal.trans(Nat,Backward.score(~Merge.key,~Forward.column(mode),tail)(query,full,charge,jumps),
            Laws.code(~mode,query,tail,next),Laws.at(~mode,query,tail,next),
            Equal.cong(Bool,Nat,odd => Backward.score(~Merge.key,~Forward.column(mode),tail)(query,full,charge,odd),jumps,parity,
              Equal.sym(Bool,parity,jumps,next_parity(cells,added))),
            Equal.sym(Nat,Laws.at(~mode,query,tail,next),Laws.code(~mode,query,tail,next),on_cap(~mode,query,tail,next,fit)))))

def score_gate(~mode: Forward.Columns,blocked: Bool,+query: Bin.Bin,+tail: +List<Upper.Stage>,
  +before: Upper.Cursor,+shapes: +List<Game.Shape>,+byte: Upper.Byte) ->
  {Stage.gate(~Bin.Bin,~Backward.score(~Merge.key,~Forward.column(mode),tail),~Merge.key,
      blocked,Forward.column(mode,byte),byte,from_source(query,before,shapes),Forward.holes(before),Laws.parity(before)) ==
    Bool.pick(Nat,blocked,0n,Stage.open_score(~Bin.Bin,~Backward.score(~Merge.key,~Forward.column(mode),tail),~Merge.key,
      Forward.column(mode,byte),byte,from_source(query,before,shapes),Forward.holes(before),Laws.parity(before))) : Nat}:
  match blocked:
    case True{}: {==}
    case False{}: {==}

def include_count(~value: @+cursor: Upper.Cursor -> Nat,denied: Bool,fit: Bool,+child: Upper.Cursor,+rest: +List<Upper.Cursor>) ->
  {Nat.add(Bool.pick(Nat,denied,0n,Bool.pick(Nat,fit,value(child),0n)),Laws.sum(~value,rest)) ==
    Laws.sum(~value,Forward.include(Bool.or(denied,Bool.not(fit)),child,rest)) : Nat}:
  match denied fit:
    case True{} _: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

def one_choice(~mode: Forward.Columns,+query: Bin.Bin,+tail: +List<Upper.Stage>,+before: Upper.Cursor,+shapes: +List<Game.Shape>,
  +byte: Upper.Byte,+rest: +List<Upper.Cursor>) ->
  {Nat.add(Stage.byte_score(~Bin.Bin,~Backward.score(~Merge.key,~Forward.column(mode),tail),~Merge.key,~Forward.column(mode),byte,
      from_source(query,before,shapes),Forward.holes(before),Laws.parity(before)),Laws.sum(~Laws.at(~mode,query,tail),rest)) ==
    Laws.sum(~Laws.at(~mode,query,tail),Forward.include(
      Forward.blocked(Backward.cap(query),Frontier.possible(Upper.with_window(before,Forward.column(mode,byte)),shapes),
        Upper.with_column(before,Forward.column(mode,byte),byte)),Upper.with_column(before,Forward.column(mode,byte),byte),rest)) : Nat}:
  +column = Forward.column(mode,byte)
  +source = from_source(query,before,shapes)
  +pending = Stage.byte_score(~Bin.Bin,~Backward.score(~Merge.key,~Forward.column(mode),tail),~Merge.key,~Forward.column(mode),byte,
    source,Forward.holes(before),Laws.parity(before))
  +prior = Stage.open_score(~Bin.Bin,~Backward.score(~Merge.key,~Forward.column(mode),tail),~Merge.key,column,byte,source,Forward.holes(before),Laws.parity(before))
  +compressed = Choice.blocked(~Bin.Bin,source,column)
  +denied = Frontier.possible(Upper.with_window(before,column),shapes)
  +child = Upper.with_column(before,column,byte)
  +allowed = Nat.is_le(Forward.holes(child),Backward.cap(query))
  +later = Bool.pick(Nat,allowed,Laws.at(~mode,query,tail,child),0n)
  +more = Laws.sum(~Laws.at(~mode,query,tail),rest)
  +result = Laws.sum(~Laws.at(~mode,query,tail),Forward.include(Forward.blocked(Backward.cap(query),denied,child),child,rest))
  +one = Bool.pick(Nat,compressed,0n,prior)
  +two = Bool.pick(Nat,denied,0n,prior)
  +three = Bool.pick(Nat,denied,0n,later)
  Equal.trans(Nat,Nat.add(pending,more),Nat.add(one,more),result,
    Equal.cong(Nat,Nat,n => Nat.add(n,more),pending,one,score_gate(~mode,compressed,query,tail,before,shapes,byte)),
    Equal.trans(Nat,Nat.add(one,more),Nat.add(two,more),result,
      Equal.cong(Bool,Nat,b => Nat.add(Bool.pick(Nat,b,0n,prior),more),compressed,denied,
        Equal.cong(Game.Window4,Bool,window => Frontier.possible(window,shapes),
          Upper.with_window(Merge.cursor(Merge.key(before)),column),Upper.with_window(before,column),Geometry.codec_roof_merge_window_exact(before,column))),
      Equal.trans(Nat,Nat.add(two,more),Nat.add(three,more),result,
        Equal.cong(Nat,Nat,n => Nat.add(Bool.pick(Nat,denied,0n,n),more),prior,later,open_exact(~mode,query,tail,before,shapes,byte)),
        include_count(~Laws.at(~mode,query,tail),denied,allowed,child,rest))))

def compare_options(~mode: Forward.Columns,+query: Bin.Bin,+tail: +List<Upper.Stage>,
  +before: Upper.Cursor,+shapes: +List<Game.Shape>,raw: +List<Upper.Byte>) ->
  {Stage.raw_score(~Bin.Bin,~Backward.score(~Merge.key,~Forward.column(mode),tail),~Merge.key,~Forward.column(mode),raw,
      from_source(query,before,shapes),Forward.holes(before),Laws.parity(before)) ==
    Laws.sum(~Laws.at(~mode,query,tail),Forward.extend(mode,raw,shapes,before,Backward.cap(query))) : Nat}:
  match raw:
    case Nil{}: {==}
    case Con{+head,+rest}:
      +source = from_source(query,before,shapes)
      +first = Stage.byte_score(~Bin.Bin,~Backward.score(~Merge.key,~Forward.column(mode),tail),~Merge.key,~Forward.column(mode),head,
        source,Forward.holes(before),Laws.parity(before))
      +later = Stage.raw_score(~Bin.Bin,~Backward.score(~Merge.key,~Forward.column(mode),tail),~Merge.key,~Forward.column(mode),rest,
        source,Forward.holes(before),Laws.parity(before))
      +more = Forward.extend(mode,rest,shapes,before,Backward.cap(query))
      +amount = Laws.sum(~Laws.at(~mode,query,tail),more)
      Equal.trans(Nat,Nat.add(first,later),Nat.add(first,amount),
        Laws.sum(~Laws.at(~mode,query,tail),Forward.extend(mode,raw,shapes,before,Backward.cap(query))),
        Equal.cong(Nat,Nat,n => Nat.add(first,n),later,amount,compare_options(~mode,query,tail,before,shapes,rest)),
        one_choice(~mode,query,tail,before,shapes,head,more))

def append_sum(~value: @+cursor: Upper.Cursor -> Nat,left: +List<Upper.Cursor>,+right: +List<Upper.Cursor>) ->
  {Laws.sum(~value,List.append(&2,Upper.Cursor,left,right)) == Nat.add(Laws.sum(~value,left),Laws.sum(~value,right)) : Nat}:
  match left:
    case Nil{}: {==}
    case Con{+head,+rest}:
      +first = value(head)
      +a = Laws.sum(~value,rest)
      +b = Laws.sum(~value,right)
      Equal.trans(Nat,Laws.sum(~value,List.append(&2,Upper.Cursor,left,right)),Nat.add(first,Nat.add(a,b)),Nat.add(Nat.add(first,a),b),
        Equal.cong(Nat,Nat,n => Nat.add(first,n),Laws.sum(~value,List.append(&2,Upper.Cursor,rest,right)),Nat.add(a,b),append_sum(~value,rest,right)),
        Equal.sym(Nat,Nat.add(Nat.add(first,a),b),Nat.add(first,Nat.add(a,b)),A.add_assoc(first,a,b)))

def Laws.codec_roof_backward_forward_step(mode,query,stage,tail,states):
  match stage states:
    case Upper.Stage{_,_} Nil{}: {==}
    case Upper.Stage{+raw,+shapes} Con{+head,+rest}:
      +cap = Backward.cap(query)
      +stages : +List<Upper.Stage> = Con{stage,tail}
      +source = Laws.at(~mode,query,stages,head)
      +others = Laws.sum(~Laws.at(~mode,query,stages),rest)
      +children = Forward.extend(mode,raw,shapes,head,cap)
      +remaining = Forward.advance(mode,rest,stage,cap)
      +first = Laws.sum(~Laws.at(~mode,query,tail),children)
      +second = Laws.sum(~Laws.at(~mode,query,tail),remaining)
      +total = Laws.sum(~Laws.at(~mode,query,tail),List.append(&2,Upper.Cursor,children,remaining))
      Equal.trans(Nat,Nat.add(source,others),Nat.add(first,others),total,
        Equal.cong(Nat,Nat,n => Nat.add(n,others),source,first,compare_options(~mode,query,tail,head,shapes,raw)),
        Equal.trans(Nat,Nat.add(first,others),Nat.add(first,second),total,
          Equal.cong(Nat,Nat,n => Nat.add(first,n),others,second,Laws.codec_roof_backward_forward_step(~mode,query,stage,tail,rest)),
          Equal.sym(Nat,total,Nat.add(first,second),append_sum(~Laws.at(~mode,query,tail),children,remaining))))

def finish_sum(~mode: Forward.Columns,+query: Bin.Bin,states: +List<Upper.Cursor>) ->
  {Laws.sum(~Laws.at(~mode,query,[]),states) == Laws.sum(~Laws.selected(query),states) : Nat}:
  match states:
    case Nil{}: {==}
    case Con{+head,+rest}:
      +first = Laws.at(~mode,query,[],head)
      +second = Laws.selected(query,head)
      +prior = Laws.sum(~Laws.at(~mode,query,[]),rest)
      +final = Laws.sum(~Laws.selected(query),rest)
      Equal.trans(Nat,Nat.add(first,prior),Nat.add(second,prior),Nat.add(second,final),
        Equal.cong(Nat,Nat,n => Nat.add(n,prior),first,second,Laws.codec_roof_cursor_terminal_score(~mode,query,head)),
        Equal.cong(Nat,Nat,n => Nat.add(second,n),prior,final,finish_sum(~mode,query,rest)))

def Laws.codec_roof_backward_forward_exact(mode,query,stages,states):
  match stages:
    case Nil{}: finish_sum(~mode,query,states)
    case Con{+stage,+tail}:
      +cap = Backward.cap(query)
      +next = Forward.advance(mode,states,stage,cap)
      Equal.trans(Nat,Laws.sum(~Laws.at(~mode,query,stages),states),Laws.sum(~Laws.at(~mode,query,tail),next),
        Laws.sum(~Laws.selected(query),Forward.forward(mode,tail,next,cap)),
        Laws.codec_roof_backward_forward_step(~mode,query,stage,tail,states),
        Laws.codec_roof_backward_forward_exact(~mode,query,tail,next))
