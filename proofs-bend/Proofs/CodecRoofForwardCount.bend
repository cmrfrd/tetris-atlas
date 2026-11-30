import Base
import ./CodecRoofForwardModel.bend as Model
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofRawCount.bend as RawProof
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofForwardCountLaws.bend as Laws

def and_false(flag: Bool) -> {Bool.and(flag,False{}) == False{} : Bool}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def over_cap_leaf(+query: Raw.Query,+cursor: Upper.Cursor,
  over: {Nat.is_le(Model.holes(cursor),Laws.cap(query)) == False{} : Bool}) ->
  {Raw.leaf(query,cursor) == 0n : Nat}:
  Raw.Query{+depth,+read,+cap,+border} = query
  Upper.Cursor{+tail,+runs,+common,+occupied,+holes,_} = cursor
  +rows = Bool.and(U32.is_zero(common),U32.is_eq(occupied,255))
  +allows = Bool.and(Frontier.separated(runs),Bool.not(Upper.at_wall(tail,border)))
  +write = Upper.bucket_of(cursor)
  +accepted = Upper.terminal(cursor,cap,border)
  Equal.cong(Bool,Nat,pass => Raw.leaf_amount(pass,depth,write,read),accepted,False{},
    %Equal.sym(Bool,Nat.is_le(holes,cap),False{},over) :
      {Bool.and(rows,Bool.and(_,allows)) == False{} : Bool}
    and_false(rows))

def nondecreasing(+holes: Nat,+extra: Nat) -> {Nat.is_le(holes,Nat.add(holes,extra)) == True{} : Bool}:
  %A.add_zero(holes) : {Nat.is_le(_,Nat.add(holes,extra)) == True{} : Bool}
  A.add_left(holes,0n,extra,A.zero_le(extra))

def reject_extended(+holes: Nat,+extra: Nat,+cap: Nat,fit: Bool,
  seen: {Nat.is_le(Nat.add(holes,extra),cap) == fit : Bool},
  over: {Nat.is_le(holes,cap) == False{} : Bool}) -> {fit == False{} : Bool}:
  match fit:
    case False{}: {==}
    case True{}: Empty.absurd({True{} == False{} : Bool},
      A.false_true(Equal.trans(Bool,False{},Nat.is_le(holes,cap),True{},
        Equal.sym(Bool,Nat.is_le(holes,cap),False{},over),
        A.le_trans(holes,Nat.add(holes,extra),cap,nondecreasing(holes,extra),seen))))

def child_over(+cursor: Upper.Cursor,+byte: Upper.Byte,+cap: Nat,
  over: {Nat.is_le(Model.holes(cursor),cap) == False{} : Bool}) ->
  {Nat.is_le(Model.holes(Upper.join(cursor,byte)),cap) == False{} : Bool}:
  Upper.Cursor{Upper.Tail{_,_,_},_,_,_,+holes,_} = cursor
  Upper.Byte{_,+extra,_} = byte
  reject_extended(holes,extra,cap,Nat.is_le(Nat.add(holes,extra),cap),{==},over)

def denied_branch(blocked: Bool,-value: Nat,zero: {value == 0n : Nat}) ->
  {Raw.branch(blocked,_ => value) == 0n : Nat}:
  match blocked:
    case True{}: {==}
    case False{}: zero

def Laws.codec_roof_over_cap_has_no_completions(schedule,options,cursor,query,spent):
  match schedule options:
    case Nil{} _: over_cap_leaf(query,cursor,spent)
    case Con{_,_} Nil{}: {==}
    case Con{Upper.Stage{_,+shapes},+suffix} Con{+first,+rest}:
      +next_options = Upper.head_options(suffix)
      +child = Upper.join(cursor,first)
      +blocked = Frontier.possible(Upper.window(cursor,first),shapes)
      +left = Raw.recurrence(suffix,next_options,child,query)
      +right = Raw.recurrence(schedule,rest,cursor,query)
      %Equal.sym(Nat,Raw.branch(blocked,_ => left),0n,denied_branch(blocked,left,
        Laws.codec_roof_over_cap_has_no_completions(suffix,next_options,child,query,child_over(cursor,first,Laws.cap(query),spent)))) :
        {Nat.add(_,right) == 0n : Nat}
      Laws.codec_roof_over_cap_has_no_completions(schedule,rest,cursor,query,spent)

def amount_append(+schedule: +List<Upper.Stage>,+left: +List<Upper.Cursor>,+right: +List<Upper.Cursor>,+query: Raw.Query) ->
  {Laws.amount(schedule,List.append(&2,Upper.Cursor,left,right),query) ==
    Nat.add(Laws.amount(schedule,left,query),Laws.amount(schedule,right,query)) : Nat}:
  match left:
    case Nil{}: {==}
    case Con{+first,+rest}:
      +head = Raw.recurrence(schedule,Upper.head_options(schedule),first,query)
      +a = Laws.amount(schedule,rest,query)
      +b = Laws.amount(schedule,right,query)
      Equal.trans(Nat,Laws.amount(schedule,List.append(&2,Upper.Cursor,left,right),query),
        Nat.add(head,Nat.add(a,b)),Nat.add(Nat.add(head,a),b),
        Equal.cong(Nat,Nat,n => Nat.add(head,n),Laws.amount(schedule,List.append(&2,Upper.Cursor,rest,right),query),
          Nat.add(a,b),amount_append(schedule,rest,right,query)),
        Equal.sym(Nat,Nat.add(Nat.add(head,a),b),Nat.add(head,Nat.add(a,b)),A.add_assoc(head,a,b)))

def include_amount(blocked: Bool,fit: Bool,+suffix: +List<Upper.Stage>,+child: Upper.Cursor,+states: +List<Upper.Cursor>,+query: Raw.Query,
  ready: {Nat.is_le(Model.holes(child),Laws.cap(query)) == fit : Bool}) ->
  {Laws.amount(suffix,Model.include(Bool.or(blocked,Bool.not(fit)),child,states),query) ==
    Nat.add(Raw.branch(blocked,_ => Raw.recurrence(suffix,Upper.head_options(suffix),child,query)),
      Laws.amount(suffix,states,query)) : Nat}:
  match blocked fit:
    case True{} _: {==}
    case False{} True{}: {==}
    case False{} False{}:
      +next = Upper.head_options(suffix)
      +left = Raw.recurrence(suffix,next,child,query)
      +rest = Laws.amount(suffix,states,query)
      Equal.cong(Nat,Nat,n => Nat.add(n,rest),0n,left,
        Equal.sym(Nat,left,0n,Laws.codec_roof_over_cap_has_no_completions(suffix,next,child,query,ready)))

def stage_shapes(stage: Upper.Stage) -> +List<Game.Shape>:
  Upper.Stage{_,shapes} = stage
  shapes

def extend_amount(+options: +List<Upper.Byte>,+stage: Upper.Stage,+suffix: +List<Upper.Stage>,+before: Upper.Cursor,+query: Raw.Query) ->
  {Laws.amount(suffix,Model.extend(Model.Physical{},options,stage_shapes(stage),before,Laws.cap(query)),query) ==
    Raw.recurrence(Con{stage,suffix},options,before,query) : Nat}:
  match options stage:
    case Nil{} Upper.Stage{_,_}: {==}
    case Con{+head,+tail} Upper.Stage{+bytes,+shapes}:
      +blocked = Frontier.possible(Upper.window(before,head),shapes)
      +child = Upper.join(before,head)
      +rest = Model.extend(Model.Physical{},tail,shapes,before,Laws.cap(query))
      +left = Raw.branch(blocked,_ => Raw.recurrence(suffix,Upper.head_options(suffix),child,query))
      Equal.trans(Nat,Laws.amount(suffix,Model.extend(Model.Physical{},options,shapes,before,Laws.cap(query)),query),
        Nat.add(left,Laws.amount(suffix,rest,query)),Raw.recurrence(Con{stage,suffix},options,before,query),
        include_amount(blocked,Nat.is_le(Model.holes(child),Laws.cap(query)),suffix,child,rest,query,{==}),
        Equal.cong(Nat,Nat,n => Nat.add(left,n),Laws.amount(suffix,rest,query),Raw.recurrence(Con{stage,suffix},tail,before,query),
          extend_amount(tail,stage,suffix,before,query)))

def Laws.codec_roof_forward_step_count_exact(states,stage,suffix,query):
  match states stage:
    case Nil{} _: {==}
    case Con{+first,+rest} Upper.Stage{+bytes,+shapes}:
      +children = Model.extend(Model.Physical{},bytes,shapes,first,Laws.cap(query))
      +other = Model.advance(Model.Physical{},rest,stage,Laws.cap(query))
      +a = Laws.amount(suffix,children,query)
      +b = Laws.amount(suffix,other,query)
      +head = Raw.recurrence(Con{stage,suffix},bytes,first,query)
      +tail = Laws.amount(Con{stage,suffix},rest,query)
      +whole = Laws.amount(suffix,List.append(&2,Upper.Cursor,children,other),query)
      Equal.trans(Nat,Nat.add(head,tail),Nat.add(a,b),whole,
        Equal.trans(Nat,Nat.add(head,tail),Nat.add(a,tail),Nat.add(a,b),
          Equal.cong(Nat,Nat,n => Nat.add(n,tail),head,a,Equal.sym(Nat,a,head,extend_amount(bytes,stage,suffix,first,query))),
          Equal.cong(Nat,Nat,n => Nat.add(a,n),tail,b,Laws.codec_roof_forward_step_count_exact(rest,stage,suffix,query))),
        Equal.sym(Nat,whole,Nat.add(a,b),amount_append(suffix,children,other,query)))

def Laws.codec_roof_forward_word_count_exact(schedule,states,query):
  match schedule:
    case Nil{}: {==}
    case Con{+stage,+suffix}:
      +next = Model.advance(Model.Physical{},states,stage,Laws.cap(query))
      Equal.trans(Nat,Laws.amount(schedule,states,query),Laws.amount(suffix,next,query),
        Laws.amount([],Model.forward(Model.Physical{},suffix,next,Laws.cap(query)),query),
        Laws.codec_roof_forward_step_count_exact(states,stage,suffix,query),
        Laws.codec_roof_forward_word_count_exact(suffix,next,query))

def Laws.codec_roof_forward_histogram_exact(schedule,query,scope):
  +start : +List<Upper.Cursor> = [Upper.initial()]
  +raw = Raw.recurrence(schedule,Upper.head_options(schedule),Upper.initial(),query)
  +finished = Laws.amount([],Model.forward(Model.Physical{},schedule,start,Laws.cap(query)),query)
  +exact = Equal.trans(Nat,raw,Laws.amount(schedule,start,query),finished,
    Equal.sym(Nat,Nat.add(raw,0n),raw,A.add_zero(raw)),
    Laws.codec_roof_forward_word_count_exact(schedule,start,query))
  %exact : Raw.Ready(query,_,Raw.run(query,schedule,Upper.head_options(schedule),Upper.initial(),Array.new(Nat,Raw.depth(query),0n)))
  Raw.codec_roof_raw_histogram_exact(schedule,query,scope)
