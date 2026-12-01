import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofClass.bend as Class
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofBackwardModel.bend as Backward
import ./CodecRoofDirectSelector.bend as AgreeProof
import ./CodecRoofDirectSelectorLaws.bend as Agree
import ./CodecRoofForwardSelector.bend as SelectorProof
import ./CodecRoofForwardSelectorLaws.bend as Selector
import ./CodecRoofForwardProjection.bend as Projection
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofForwardScore.bend as Parity
import ./CodecRoofMerge.bend as GeometryProof
import ./CodecRoofMergeLaws.bend as Geometry
import ./CodecRoofRelaxedBinsLaws.bend as Laws
import ./CodecRoofRelaxedPopulation.bend as PopulationProof
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRepresentative.bend as RepProof
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofRowPartitionLaws.bend as Row
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofSchedulerScore.bend as SchedulerProof
import ./CodecRoofSchedulerScoreLaws.bend as Scheduler
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./ParityResidue.bend as Residue

def equal_wall(+largest: Nat,+a: U32,+b: U32,+c: U32,+catalog: +List<Game.Piece>,
  enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  {Upper.at_wall(Upper.Tail{a,b,c},Rep.border(Frontier.assemble(catalog))) ==
    Upper.at_wall(Upper.Tail{Class.representative_at(1n+largest,a),Class.representative_at(1n+largest,b),Class.representative_at(1n+largest,c)},
      Rep.border(Frontier.assemble(catalog))) : Bool}:
  +count : Nat = 1n+largest
  +border = Rep.border(Frontier.assemble(catalog))
  +raw : Game.Window4 = Game.Window4{0,a,b,c}
  %RepProof.empty_column(count) : {Frontier.wall(raw,border) ==
    Frontier.wall(Game.Window4{_,Class.representative_at(count,a),Class.representative_at(count,b),Class.representative_at(count,c)},border) : Bool}
  RepProof.wall_exact(largest,raw,catalog,enough)

def same_roof(+largest: Nat,+border: Frontier.Border,+cursor: Upper.Cursor,wall: Laws.Wall<border>,enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  {Geometry.roof_only(cursor,border) == Geometry.roof_only(Rep.reduce(1n+largest,cursor),border) : Bool}:
  Upper.Cursor{Upper.Tail{+a,+b,+c},runs,_,_,_,_} = cursor
  Laws.Wall{catalog,equal} = wall
  %equal : {Geometry.roof_only(cursor,_) == Geometry.roof_only(Rep.reduce(1n+largest,cursor),_) : Bool}
  Equal.cong(Bool,Bool,edge => Bool.and(Frontier.separated(runs),Bool.not(edge)),
    Upper.at_wall(Upper.Tail{a,b,c},Rep.border(Frontier.assemble(catalog))),
    Upper.at_wall(Upper.Tail{Class.representative_at(1n+largest,a),Class.representative_at(1n+largest,b),Class.representative_at(1n+largest,c)},Rep.border(Frontier.assemble(catalog))),
    equal_wall(largest,a,b,c,catalog,enough))

def key_at(+count: Nat,+cursor: Upper.Cursor) -> Merge.Key:
  Merge.relaxed_key(Rep.reduce(count,cursor))

def guarded_score(accepted: Bool,+same: Bool,+wanted: Bool,+odd: Bool) ->
  {Bin.indicator(accepted,same,wanted,odd) == Bool.pick(Nat,accepted,Bin.indicator(True{},same,wanted,odd),0n) : Nat}:
  match accepted:
    case False{}: {==}
    case True{}: {==}

def cells_of(cursor: Upper.Cursor) -> Nat:
  Upper.Cursor{_,_,_,_,_,cells} = cursor
  cells

def terminal(+largest: Nat,+bin: Bin.Bin,+cursor: Upper.Cursor,wall: Laws.Wall<Bin.border(bin)>,enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  {Bin.score(bin,key_at(1n+largest,cursor),Forward.holes(cursor),Residue.bit(cells_of(cursor))) ==
    Bool.pick(Nat,Geometry.roof_only(cursor,Bin.border(bin)),Relaxed.weight(Relaxed.Label{bin},cursor),0n) : Nat}:
  Bin.Bin{+cap,+border,+wanted,+odd} = bin
  Upper.Cursor{_,_,_,_,+holes,+cells} = cursor
  +reduced = Rep.reduce(1n+largest,cursor)
  +same = Nat.is_eq(holes,wanted)
  +parity = Residue.bit(cells)
  +raw = Geometry.roof_only(cursor,border)
  +compiled = Upper.terminal(Merge.cursor(key_at(1n+largest,cursor)),cap,border)
  +match_roof = Equal.trans(Bool,raw,Geometry.roof_only(reduced,border),compiled,same_roof(largest,border,cursor,wall,enough),
    Equal.sym(Bool,compiled,Geometry.roof_only(reduced,border),Geometry.codec_roof_relaxed_terminal_exact(reduced,cap,border)))
  Equal.trans(Nat,Bin.indicator(compiled,same,odd,parity),Bin.indicator(raw,same,odd,parity),
    Bool.pick(Nat,raw,Bin.indicator(True{},same,odd,parity),0n),
    Equal.cong(Bool,Nat,flag => Bin.indicator(flag,same,odd,parity),compiled,raw,Equal.sym(Bool,raw,compiled,match_roof)),
    guarded_score(raw,same,odd,parity))

def HasWord(+cursor: Upper.Cursor,+border: Frontier.Border,reverse: +List<U32>) -> Data:
  match reverse:
    case Nil{}: {Geometry.roof_only(cursor,border) == False{} : Bool}
    case Con{_,_}: Unit

def record_mass(accepted: Bool,+head: U32,+tail: +List<U32>,+value: Nat,+rest: +List<Row.Entry>) ->
  {Relaxed.mass(Relaxed.record(accepted,Con{head,tail},value,rest)) ==
    Nat.add(Bool.pick(Nat,accepted,value,0n),Relaxed.mass(rest)) : Nat}:
  match accepted:
    case False{}: {==}
    case True{}: {==}

def reverse_mass(+accepted: Bool,scanned: +List<U32>,+head: U32,+tail: +List<U32>,+value: Nat,+rest: +List<Row.Entry>) ->
  {Relaxed.mass(Relaxed.record(accepted,List.reverse.go(&2,U32,scanned,Con{head,tail}),value,rest)) ==
    Nat.add(Bool.pick(Nat,accepted,value,0n),Relaxed.mass(rest)) : Nat}:
  match scanned:
    case Nil{}: record_mass(accepted,head,tail,value,rest)
    case Con{first,later}: reverse_mass(accepted,later,first,Con{head,tail},value,rest)

def finished(+cursor: Upper.Cursor,+bin: Bin.Bin,reverse: +List<U32>,+rest: +List<Row.Entry>,
  allowed: HasWord(cursor,Bin.border(bin),reverse)) ->
  {Relaxed.mass(Relaxed.enumerate([],[],cursor,reverse,Relaxed.Label{bin},rest)) ==
    Nat.add(Bool.pick(Nat,Geometry.roof_only(cursor,Bin.border(bin)),Relaxed.weight(Relaxed.Label{bin},cursor),0n),Relaxed.mass(rest)) : Nat}:
  match reverse:
    case Nil{}:
      %Equal.sym(Bool,Geometry.roof_only(cursor,Bin.border(bin)),False{},allowed) :
        {Relaxed.mass(Relaxed.record(_,[],Relaxed.weight(Relaxed.Label{bin},cursor),rest)) ==
          Nat.add(Bool.pick(Nat,_,Relaxed.weight(Relaxed.Label{bin},cursor),0n),Relaxed.mass(rest)) : Nat}
      {==}
    case Con{head,tail}:
      reverse_mass(Geometry.roof_only(cursor,Bin.border(bin)),tail,head,[],Relaxed.weight(Relaxed.Label{bin},cursor),rest)

def backward(+count: Nat,+stages: +List<Upper.Stage>,options: +List<Upper.Byte>,+bin: Bin.Bin,+key: Merge.Key,+holes: Nat,+odd: Bool) -> Nat:
  Backward.count(~Forward.Columns,~Merge.relaxed_key,~Forward.column,stages,options,Forward.Representatives{count},bin,key,holes,odd)

def score(+count: Nat,+stages: +List<Upper.Stage>,+options: +List<Upper.Byte>,+bin: Bin.Bin,+cursor: Upper.Cursor) -> Nat:
  backward(count,stages,options,bin,key_at(count,cursor),Forward.holes(cursor),Residue.bit(cells_of(cursor)))

def step_key(+count: Nat,+cursor: Upper.Cursor,+byte: Upper.Byte) ->
  {Merge.relaxed_key(Upper.with_column(Merge.cursor(key_at(count,cursor)),Groups.representative_at(count,byte),byte)) == key_at(count,Upper.join(cursor,byte)) : Merge.Key}:
  +reduced = Rep.reduce(count,cursor)
  +column = Groups.representative_at(count,byte)
  +left = Merge.relaxed_key(Upper.with_column(Merge.cursor(key_at(count,cursor)),column,byte))
  +middle = Upper.with_column(reduced,column,byte)
  +right = Rep.reduce(count,Upper.join(cursor,byte))
  Equal.trans(Merge.Key,left,Merge.relaxed_key(middle),Merge.relaxed_key(right),
    Geometry.codec_roof_relaxed_step_exact(reduced,column,byte),
    Equal.cong(Upper.Cursor,Merge.Key,Merge.relaxed_key,middle,right,Rep.codec_roof_representative_step(count,cursor,byte)))

def denied_matches(+largest: Nat,+cursor: Upper.Cursor,+byte: Upper.Byte,+shapes: +List<Game.Shape>,+gate: Projection.Gate<shapes>,+enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  {Frontier.possible(Upper.with_window(Merge.cursor(key_at(1n+largest,cursor)),Groups.representative_at(1n+largest,byte)),shapes) ==
    Frontier.possible(Upper.window(cursor,byte),shapes) : Bool}:
  +reduced = Rep.reduce(1n+largest,cursor)
  +column = Groups.representative_at(1n+largest,byte)
  +before = Frontier.possible(Upper.window(cursor,byte),shapes)
  +after = Frontier.possible(Upper.with_window(reduced,column),shapes)
  Equal.trans(Bool,Frontier.possible(Upper.with_window(Merge.cursor(key_at(1n+largest,cursor)),column),shapes),after,before,
    Equal.cong(Game.Window4,Bool,win => Frontier.possible(win,shapes),Upper.with_window(Merge.cursor(key_at(1n+largest,cursor)),column),
      Upper.with_window(reduced,column),Geometry.codec_roof_relaxed_window_exact(reduced,column)),
    Equal.sym(Bool,before,after,
      Rep.codec_roof_representative_gate(1n+largest,cursor,byte,shapes,Projection.gate_exact(largest,shapes,gate,enough))))

def byte_cells(byte: Upper.Byte) -> Nat:
  Upper.Byte{_,_,cells} = byte
  cells

def projected_child(+count: Nat,+stages: +List<Upper.Stage>,+bin: Bin.Bin,+cursor: Upper.Cursor,+byte: Upper.Byte) -> Nat:
  backward(count,stages,Upper.head_options(stages),bin,
    Merge.relaxed_key(Upper.with_column(Merge.cursor(key_at(count,cursor)),Groups.representative_at(count,byte),byte)),
    Nat.add(Forward.holes(cursor),Upper.byte_cost(byte)),Bool.xor(Residue.bit(byte_cells(byte)),Residue.bit(cells_of(cursor))))

def join_holes(cursor: Upper.Cursor,byte: Upper.Byte) ->
  {Nat.add(Forward.holes(cursor),Upper.byte_cost(byte)) == Forward.holes(Upper.join(cursor,byte)) : Nat}:
  match cursor byte:
    case Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_} Upper.Byte{_,_,_}: {==}

def join_parity(cursor: Upper.Cursor,byte: Upper.Byte) ->
  {Residue.bit(cells_of(Upper.join(cursor,byte))) == Bool.xor(Residue.bit(byte_cells(byte)),Residue.bit(cells_of(cursor))) : Bool}:
  match cursor byte:
    case Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,cells} Upper.Byte{_,_,occupied}:
      Parity.next_parity(cells,occupied)

def transport_child(+count: Nat,+stages: +List<Upper.Stage>,+bin: Bin.Bin,+source: Merge.Key,+target: Merge.Key,
  +from_holes: Nat,+to_holes: Nat,+from_odd: Bool,+to_odd: Bool,
  key_ok: {source == target : Merge.Key},holes_ok: {from_holes == to_holes : Nat},odd_ok: {to_odd == from_odd : Bool}) ->
  {backward(count,stages,Upper.head_options(stages),bin,source,from_holes,from_odd) ==
    backward(count,stages,Upper.head_options(stages),bin,target,to_holes,to_odd) : Nat}:
  +choices = Upper.head_options(stages)
  %key_ok : {backward(count,stages,choices,bin,source,from_holes,from_odd) ==
    backward(count,stages,choices,bin,_,to_holes,to_odd) : Nat}
  %holes_ok : {backward(count,stages,choices,bin,source,from_holes,from_odd) ==
    backward(count,stages,choices,bin,source,_,to_odd) : Nat}
  Equal.cong(Bool,Nat,odd => backward(count,stages,choices,bin,source,from_holes,odd),
    from_odd,to_odd,Equal.sym(Bool,to_odd,from_odd,odd_ok))

def child_matches(+count: Nat,+stages: +List<Upper.Stage>,+bin: Bin.Bin,+cursor: Upper.Cursor,+byte: Upper.Byte) ->
  {projected_child(count,stages,bin,cursor,byte) == score(count,stages,Upper.head_options(stages),bin,Upper.join(cursor,byte)) : Nat}:
  +next = Upper.join(cursor,byte)
  transport_child(count,stages,bin,Merge.relaxed_key(Upper.with_column(Merge.cursor(key_at(count,cursor)),Groups.representative_at(count,byte),byte)),key_at(count,next),
    Nat.add(Forward.holes(cursor),Upper.byte_cost(byte)),Forward.holes(next),
    Bool.xor(Residue.bit(byte_cells(byte)),Residue.bit(cells_of(cursor))),Residue.bit(cells_of(next)),
    step_key(count,cursor,byte),join_holes(cursor,byte),join_parity(cursor,byte))

def visit_mass(denied: Bool,fit: Bool,+part: Nat,+rest: +List<Row.Entry>,-walk: +List<Row.Entry> -> +List<Row.Entry>,
  known: {Relaxed.mass(walk(rest)) == Nat.add(part,Relaxed.mass(rest)) : Nat}) ->
  {Relaxed.mass(Relaxed.visit(Bool.or(denied,Bool.not(fit)),rest,walk)) ==
    Nat.add(Backward.admit(denied,_ => Bool.pick(Nat,fit,part,0n)),Relaxed.mass(rest)) : Nat}:
  match denied fit:
    case True{} _: {==}
    case False{} False{}: {==}
    case False{} True{}: known

def guarded_equal(+raw: Bool,+reduced: Bool,+fit: Bool,+body: Nat,+native: Nat,
  guard: {reduced == raw : Bool},step: {native == body : Nat}) ->
  {Backward.admit(raw,_ => Bool.pick(Nat,fit,body,0n)) == Backward.admit(reduced,_ => Bool.pick(Nat,fit,native,0n)) : Nat}:
  +left = Backward.admit(raw,_ => Bool.pick(Nat,fit,body,0n))
  +middle = Backward.admit(reduced,_ => Bool.pick(Nat,fit,body,0n))
  +right = Backward.admit(reduced,_ => Bool.pick(Nat,fit,native,0n))
  Equal.trans(Nat,left,middle,right,
    Equal.cong(Bool,Nat,blocked => Backward.admit(blocked,_ => Bool.pick(Nat,fit,body,0n)),raw,reduced,Equal.sym(Bool,reduced,raw,guard)),
    Equal.cong(Nat,Nat,rank => Backward.admit(reduced,_ => Bool.pick(Nat,fit,rank,0n)),body,native,Equal.sym(Nat,native,body,step)))

def relate(+largest: Nat,+bin: Bin.Bin,+stages: +List<Upper.Stage>,options: +List<Upper.Byte>,+cursor: Upper.Cursor,
  +reversed: +List<U32>,+rest: +List<Row.Entry>,+wall: Laws.Wall<Bin.border(bin)>,+gates: Projection.Gates(stages),
  +allowed: HasWord(cursor,Bin.border(bin),reversed),+enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  {Relaxed.mass(Relaxed.enumerate(stages,options,cursor,reversed,Relaxed.Label{bin},rest)) ==
    Nat.add(score(1n+largest,stages,options,bin,cursor),Relaxed.mass(rest)) : Nat}:
  match stages options:
    case Nil{} _:
      +ready = Geometry.roof_only(cursor,Bin.border(bin))
      +weight = Relaxed.weight(Relaxed.Label{bin},cursor)
      +selected = Bool.pick(Nat,ready,weight,0n)
      +suffix = Relaxed.mass(rest)
      Equal.trans(Nat,Relaxed.mass(Relaxed.enumerate(stages,options,cursor,reversed,Relaxed.Label{bin},rest)),
        Nat.add(selected,suffix),Nat.add(score(1n+largest,stages,options,bin,cursor),suffix),finished(cursor,bin,reversed,rest,allowed),
        Equal.cong(Nat,Nat,value => Nat.add(value,suffix),selected,score(1n+largest,stages,options,bin,cursor),
          Equal.sym(Nat,score(1n+largest,stages,options,bin,cursor),selected,terminal(largest,bin,cursor,wall,enough))))
    case Con{Upper.Stage{_,_},_} Nil{}: {==}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{Upper.Byte{+bits,+cost,+cells},+later}:
      (+gate,+later_gates) = gates
      +byte : Upper.Byte = Upper.Byte{bits,cost,cells}
      +next = Upper.join(cursor,byte)
      +child = Upper.head_options(tail)
      +raw = Frontier.possible(Upper.window(cursor,byte),shapes)
      +reduced = Frontier.possible(Upper.with_window(Merge.cursor(key_at(1n+largest,cursor)),Groups.representative_at(1n+largest,byte)),shapes)
      +fit = Nat.is_le(Nat.add(Forward.holes(cursor),cost),Bin.cap(bin))
      +physical_part = score(1n+largest,tail,child,bin,next)
      +native_part = projected_child(1n+largest,tail,bin,cursor,byte)
      +physical = Backward.admit(raw,_ => Bool.pick(Nat,fit,physical_part,0n))
      +native = Backward.admit(reduced,_ => Bool.pick(Nat,fit,native_part,0n))
      +source : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      +path : +List<U32> = Con{bits,reversed}
      +later_mass = score(1n+largest,source,later,bin,cursor)
      +finish_mass = Relaxed.mass(rest)
      +siblings = Relaxed.enumerate(source,later,cursor,reversed,Relaxed.Label{bin},rest)
      +remaining = Relaxed.mass(siblings)
      -descend : +List<Row.Entry> -> +List<Row.Entry> =
        suffix => Relaxed.enumerate(tail,child,next,path,Relaxed.Label{bin},suffix)
      +one = Relaxed.mass(Relaxed.enumerate(stages,options,cursor,reversed,Relaxed.Label{bin},rest))
      +two = Nat.add(physical,remaining)
      +three = Nat.add(native,remaining)
      +four = Nat.add(native,Nat.add(later_mass,finish_mass))
      +five = Nat.add(Nat.add(native,later_mass),finish_mass)
      Equal.trans(Nat,one,two,five,
        visit_mass(raw,fit,physical_part,siblings,descend,relate(largest,bin,tail,child,next,path,siblings,wall,later_gates,Unit{},enough)),
        Equal.trans(Nat,two,three,five,
          Equal.cong(Nat,Nat,n => Nat.add(n,remaining),physical,native,
            guarded_equal(raw,reduced,fit,physical_part,native_part,denied_matches(largest,cursor,byte,shapes,gate,enough),child_matches(1n+largest,tail,bin,cursor,byte))),
          Equal.trans(Nat,three,four,five,
            Equal.cong(Nat,Nat,n => Nat.add(native,n),remaining,Nat.add(later_mass,finish_mass),
              relate(largest,bin,source,later,cursor,reversed,rest,wall,gates,allowed,enough)),
            Equal.sym(Nat,five,four,A.add_assoc(native,later_mass,finish_mass)))))


def at_start(+largest: Nat,+bin: Bin.Bin,+schedule: +List<Upper.Stage>,+wall: Laws.Wall<Bin.border(bin)>,+gates: Projection.Gates(schedule),
  enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  {Laws.physical(bin,schedule) == Backward.score(~Forward.Columns,~Merge.relaxed_key,~Forward.column,Forward.Representatives{1n+largest},schedule)(bin,Merge.relaxed_key(Upper.initial()),0n,False{}) : Nat}:
  +size : Nat = 1n+largest
  +seed = Upper.initial()
  +options = Upper.head_options(schedule)
  +count = score(size,schedule,options,bin,seed)
  +query = Laws.physical(bin,schedule)
  +packed = Backward.score(~Forward.Columns,~Merge.relaxed_key,~Forward.column,Forward.Representatives{size},schedule)(bin,Merge.relaxed_key(seed),0n,False{})
  Equal.trans(Nat,query,Nat.add(count,0n),packed,relate(largest,bin,schedule,options,seed,[],[],wall,gates,{==},enough),
    Equal.trans(Nat,Nat.add(count,0n),count,packed,A.add_zero(count),
      Equal.cong(Upper.Cursor,Nat,cursor => backward(size,schedule,options,bin,Merge.relaxed_key(cursor),0n,False{}),
        Rep.reduce(size,seed),seed,Rep.codec_roof_representative_initial(size))))

def Laws.codec_roof_relaxed_compiled_geometry(options,catalog):
  +plan = Frontier.assemble(catalog)
  (Laws.Wall{catalog,{==}},Projection.align(options,Rep.checks(plan),Projection.compiled(catalog)))

def Laws.codec_roof_relaxed_bin_words(schedule,bin,ready):
  (wall,gates) = ready
  +initial = Merge.relaxed_key(Upper.initial())
  +packed = Backward.fixed_score(~Merge.relaxed_key,~Groups.representative,schedule)(bin,initial,0n,False{})
  +reference = Backward.score(~Forward.Columns,~Merge.relaxed_key,~Forward.column,Forward.Representatives{33n},schedule)(bin,initial,0n,False{})
  +physical = Laws.physical(bin,schedule)
  Equal.trans(Nat,packed,reference,physical,
    Agree.codec_roof_direct_selectors_agree(~Forward.Columns,~Merge.relaxed_key,~Forward.column,~Forward.Representatives{33n},~Groups.representative,
      ~(byte => Selector.codec_roof_backward_native_selector(byte)),schedule,bin,initial,0n,False{}),
    Equal.sym(Nat,physical,reference,at_start(32n,bin,schedule,wall,gates,{==})))

def bin_transport(~mass: Digits.Number -> Nat,+holes: Nat,+odd: Bool,-count: Nat,-physical: Nat,-spectrum: Merge.Spectrum,
  equal: {count == physical : Nat},measured: Sparse.BinMass(~mass,holes,odd,count,spectrum)) ->
  Sparse.BinMass(~mass,holes,odd,physical,spectrum):
  %equal : Sparse.BinMass(~mass,holes,odd,_,spectrum)
  measured

def Laws.codec_roof_native_masked_physical_bin(mass,sum,merge_sum,depth,allowance,cap,border,holes,odd,fixed,ones,zeros,plans,fuel,ready,width,scope,within,zero,unit):
  +options = Bound.columns(fixed,ones,zeros)
  +schedule = Upper.stages(options,plans)
  +bin : Bin.Bin = Bin.Bin{cap,border,holes,odd}
  +count = Backward.fixed_score(~Merge.relaxed_key,~Groups.representative,schedule)(bin,Merge.relaxed_key(Upper.initial()),0n,False{})
  +physical = Laws.physical(bin,schedule)
  +spectrum = Merge.begin(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),~Merge.relaxed_key,options,
    Merge.layout_limited(depth,allowance),cap,fuel,Frontier.Plan{plans,border})
  bin_transport(~mass,holes,odd,count,physical,spectrum,Laws.codec_roof_relaxed_bin_words(schedule,bin,ready),
    Scheduler.codec_roof_native_masked_score(~mass,~sum,~merge_sum,depth,allowance,cap,border,holes,odd,fixed,ones,zeros,plans,fuel,width,scope,within,zero,unit))
