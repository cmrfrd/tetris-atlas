import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofForwardCount.bend as ForwardProof
import ./CodecRoofForwardCountLaws.bend as Forward
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofRepresentative.bend as RepProof
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofForwardProjectionLaws.bend as Laws

type Gate<-shapes: +List<Game.Shape>> is Data:
  EmptyGate{matches: {[] == shapes : +List<Game.Shape>}}
  OriginGate{origin: Nat,catalog: +List<Game.Piece>,matches: {Frontier.pieces(origin,catalog) == shapes : +List<Game.Shape>}}

def gate_exact(+largest: Nat,+shapes: +List<Game.Shape>,gate: Gate<shapes>,
  enough: {Nat.is_le(32n,largest) == True{} : Bool}) -> Rep.Exact(1n+largest,shapes):
  match gate:
    case EmptyGate{same}:
      %same : Rep.Exact(1n+largest,_)
      _ => {==}
    case OriginGate{origin,catalog,same}:
      %same : Rep.Exact(1n+largest,_)
      RepProof.piece_checks(largest,origin,catalog,enough)

def Gates(+stages: +List<Upper.Stage>) -> Data:
  match stages:
    case Nil{}: Unit
    case Con{Upper.Stage{_,shapes},tail}: Sigma<&2,&2,Gate<shapes>,_ => Gates(tail)>

def Compiled(+shapes: +List<+List<Game.Shape>>) -> Data:
  match shapes:
    case Nil{}: Unit
    case Con{head,tail}: Sigma<&2,&2,Gate<head>,_ => Compiled(tail)>

def compiled(+catalog: +List<Game.Piece>) -> Compiled(Rep.checks(Frontier.assemble(catalog))):
  (EmptyGate{{==}},(EmptyGate{{==}},(EmptyGate{{==}},(OriginGate{0n,catalog,{==}},(OriginGate{1n,catalog,{==}},
    (OriginGate{2n,catalog,{==}},(OriginGate{3n,catalog,{==}},(OriginGate{4n,catalog,{==}},
    (OriginGate{5n,catalog,{==}},(OriginGate{6n,catalog,{==}},Unit{}))))))))))

def align(+options: +List<+List<Upper.Byte>>,+checks: +List<+List<Game.Shape>>,known: Compiled(checks)) ->
  Gates(Upper.stages(options,checks)):
  match options checks:
    case Nil{} _: Unit{}
    case Con{_,_} Nil{}: Unit{}
    case Con{_,+rest} Con{_,+later}:
      (head,tail) = known
      (head,align(rest,later,tail))

def holes_project(+count: Nat,+state: Upper.Cursor) ->
  {Forward.holes(Rep.reduce(count,state)) == Forward.holes(state) : Nat}:
  Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_} = state
  {==}

def bucket_project(+count: Nat,+state: Upper.Cursor) ->
  {Upper.bucket_of(Rep.reduce(count,state)) == Upper.bucket_of(state) : U32}:
  Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_} = state
  {==}

def include_project(+count: Nat,blocked: Bool,+child: Upper.Cursor,+tail: +List<Upper.Cursor>) ->
  {Laws.project(count,Forward.include(blocked,child,tail)) ==
    Forward.include(blocked,Rep.reduce(count,child),Laws.project(count,tail)) : +List<Upper.Cursor>}:
  match blocked:
    case True{}: {==}
    case False{}: {==}

def append_project(+count: Nat,+left: +List<Upper.Cursor>,+right: +List<Upper.Cursor>) ->
  {Laws.project(count,List.append(&2,Upper.Cursor,left,right)) ==
    List.append(&2,Upper.Cursor,Laws.project(count,left),Laws.project(count,right)) : +List<Upper.Cursor>}:
  match left:
    case Nil{}: {==}
    case Con{+head,+rest}:
      %append_project(count,rest,right) :
        {Con{Rep.reduce(count,head),Laws.project(count,List.append(&2,Upper.Cursor,rest,right))} ==
          Con{Rep.reduce(count,head),_} : +List<Upper.Cursor>}
      {==}

def blocked_project(+count: Nat,+cap: Nat,+raw_gate: Bool,+rep_gate: Bool,+raw: Upper.Cursor,+rep: Upper.Cursor,
  gate: {raw_gate == rep_gate : Bool},step: {rep == Rep.reduce(count,raw) : Upper.Cursor}) ->
  {Forward.blocked(cap,raw_gate,raw) == Forward.blocked(cap,rep_gate,rep) : Bool}:
  %gate : {Forward.blocked(cap,raw_gate,raw) == Forward.blocked(cap,_,rep) : Bool}
  %Equal.sym(Upper.Cursor,rep,Rep.reduce(count,raw),step) :
    {Forward.blocked(cap,raw_gate,raw) == Forward.blocked(cap,raw_gate,_) : Bool}
  %Equal.sym(Nat,Forward.holes(Rep.reduce(count,raw)),Forward.holes(raw),holes_project(count,raw)) :
    {Forward.blocked(cap,raw_gate,raw) == Bool.or(raw_gate,Bool.not(Nat.is_le(_,cap))) : Bool}
  {==}

def extend_project(+bytes: +List<Upper.Byte>,+largest: Nat,+shapes: +List<Game.Shape>,+before: Upper.Cursor,+cap: Nat,
  +gate: Gate<shapes>,+enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  {Laws.project(1n+largest,Forward.extend(Forward.Physical{},bytes,shapes,before,cap)) ==
    Forward.extend(Forward.Representatives{1n+largest},bytes,shapes,Rep.reduce(1n+largest,before),cap) : +List<Upper.Cursor>}:
  match bytes:
    case Nil{}: {==}
    case Con{+byte,+rest}:
      +count : Nat = 1n+largest
      +reduced = Rep.reduce(count,before)
      +col = Groups.representative_at(count,byte)
      +child = Upper.join(before,byte)
      +child_rep = Upper.with_column(reduced,col,byte)
      +raw_gate = Frontier.possible(Upper.window(before,byte),shapes)
      +rep_gate = Frontier.possible(Upper.with_window(reduced,col),shapes)
      +raw_denied = Forward.blocked(cap,raw_gate,child)
      +rep_denied = Forward.blocked(cap,rep_gate,child_rep)
      +tail = Forward.extend(Forward.Physical{},rest,shapes,before,cap)
      +mapped = Forward.extend(Forward.Representatives{count},rest,shapes,reduced,cap)
      +step = Rep.codec_roof_representative_step(count,before,byte)
      %blocked_project(count,cap,raw_gate,rep_gate,child,child_rep,
        Rep.codec_roof_representative_gate(count,before,byte,shapes,gate_exact(largest,shapes,gate,enough)),step) :
        {Laws.project(count,Forward.include(raw_denied,child,tail)) ==
          Forward.include(_,child_rep,mapped) : +List<Upper.Cursor>}
      %Equal.sym(Upper.Cursor,child_rep,Rep.reduce(count,child),step) :
        {Laws.project(count,Forward.include(raw_denied,child,tail)) ==
          Forward.include(raw_denied,_,mapped) : +List<Upper.Cursor>}
      %extend_project(rest,largest,shapes,before,cap,gate,enough) :
        {Laws.project(count,Forward.include(raw_denied,child,tail)) ==
          Forward.include(raw_denied,Rep.reduce(count,child),_) : +List<Upper.Cursor>}
      include_project(count,raw_denied,child,tail)

def advance_project(+states: +List<Upper.Cursor>,+largest: Nat,+stage: Upper.Stage,+cap: Nat,
  +gate: Gate<ForwardProof.stage_shapes(stage)>,+enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  {Laws.project(1n+largest,Forward.advance(Forward.Physical{},states,stage,cap)) ==
    Forward.advance(Forward.Representatives{1n+largest},Laws.project(1n+largest,states),stage,cap) : +List<Upper.Cursor>}:
  match states stage:
    case Nil{} _: {==}
    case Con{+head,+tail} Upper.Stage{+bytes,+shapes}:
      +count : Nat = 1n+largest
      +children = Forward.extend(Forward.Physical{},bytes,shapes,head,cap)
      +others = Forward.advance(Forward.Physical{},tail,stage,cap)
      %extend_project(bytes,largest,shapes,head,cap,gate,enough) :
        {Laws.project(count,List.append(&2,Upper.Cursor,children,others)) ==
          List.append(&2,Upper.Cursor,_,Forward.advance(Forward.Representatives{count},Laws.project(count,tail),stage,cap)) : +List<Upper.Cursor>}
      %advance_project(tail,largest,stage,cap,gate,enough) :
        {Laws.project(count,List.append(&2,Upper.Cursor,children,others)) ==
          List.append(&2,Upper.Cursor,Laws.project(count,children),_) : +List<Upper.Cursor>}
      append_project(count,children,others)

def schedule_project(+stages: +List<Upper.Stage>,+largest: Nat,+states: +List<Upper.Cursor>,+cap: Nat,
  proven: Gates(stages),+enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  {Laws.project(1n+largest,Forward.forward(Forward.Physical{},stages,states,cap)) ==
    Forward.forward(Forward.Representatives{1n+largest},stages,Laws.project(1n+largest,states),cap) : +List<Upper.Cursor>}:
  match stages:
    case Nil{}: {==}
    case Con{Upper.Stage{+bytes,+shapes},+rest}:
      (gate,later) = proven
      +count : Nat = 1n+largest
      +stage : Upper.Stage = Upper.Stage{bytes,shapes}
      +next = Forward.advance(Forward.Physical{},states,stage,cap)
      +reduced = Forward.advance(Forward.Representatives{count},Laws.project(count,states),stage,cap)
      Equal.trans(+List<Upper.Cursor>,Laws.project(count,Forward.forward(Forward.Physical{},rest,next,cap)),
        Forward.forward(Forward.Representatives{count},rest,Laws.project(count,next),cap),
        Forward.forward(Forward.Representatives{count},rest,reduced,cap),
        schedule_project(rest,largest,next,cap,later,enough),
        Equal.cong(+List<Upper.Cursor>,+List<Upper.Cursor>,front => Forward.forward(Forward.Representatives{count},rest,front,cap),
          Laws.project(count,next),reduced,advance_project(states,largest,stage,cap,gate,enough)))

def Laws.codec_roof_forward_representatives_exact(largest,options,catalog,states,cap,enough):
  schedule_project(Laws.stages(options,catalog),largest,states,cap,
    align(options,Rep.checks(Frontier.assemble(catalog)),compiled(catalog)),enough)

def leaf_project(+largest: Nat,+state: Upper.Cursor,+cap: Nat,+depth: Nat,+read: U32,+catalog: +List<Game.Piece>,
  enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  {Raw.leaf(Laws.query(depth,read,cap,catalog),state) ==
    Raw.leaf(Laws.query(depth,read,cap,catalog),Rep.reduce(1n+largest,state)) : Nat}:
  +reduced = Rep.reduce(1n+largest,state)
  +border = Rep.border(Frontier.assemble(catalog))
  %Rep.codec_roof_representative_terminal(largest,state,cap,catalog,enough) :
    {Raw.leaf(Laws.query(depth,read,cap,catalog),state) == Raw.leaf_amount(_,depth,Upper.bucket_of(reduced),read) : Nat}
  %Equal.sym(U32,Upper.bucket_of(reduced),Upper.bucket_of(state),bucket_project(1n+largest,state)) :
    {Raw.leaf(Laws.query(depth,read,cap,catalog),state) ==
      Raw.leaf_amount(Upper.terminal(state,cap,border),depth,_,read) : Nat}
  {==}

def sum_project(+states: +List<Upper.Cursor>,+largest: Nat,+cap: Nat,+depth: Nat,+read: U32,+catalog: +List<Game.Piece>,
  +enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  {Forward.amount([],states,Laws.query(depth,read,cap,catalog)) ==
    Forward.amount([],Laws.project(1n+largest,states),Laws.query(depth,read,cap,catalog)) : Nat}:
  match states:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +query = Laws.query(depth,read,cap,catalog)
      +rest = Forward.amount([],tail,query)
      +mapped = Forward.amount([],Laws.project(1n+largest,tail),query)
      %leaf_project(largest,head,cap,depth,read,catalog,enough) :
        {Forward.amount([],states,query) == Nat.add(_,mapped) : Nat}
      %sum_project(tail,largest,cap,depth,read,catalog,enough) :
        {Nat.add(Raw.leaf(query,head),rest) == Nat.add(Raw.leaf(query,head),_) : Nat}
      {==}

def Laws.codec_roof_representative_histogram_exact(largest,options,catalog,cap,depth,read,enough,scope):
  +count : Nat = 1n+largest
  +schedule = Laws.stages(options,catalog)
  +query = Laws.query(depth,read,cap,catalog)
  +seed : +List<Upper.Cursor> = [Upper.initial()]
  +raw = Forward.forward(Forward.Physical{},schedule,seed,cap)
  +mapped = Forward.forward(Forward.Representatives{count},schedule,Laws.project(count,seed),cap)
  %Rep.codec_roof_representative_initial(count) :
    Raw.Ready(query,Forward.amount([],Forward.forward(Forward.Representatives{count},schedule,[_],cap),query),
      Raw.run(query,schedule,Upper.head_options(schedule),Upper.initial(),Array.new(Nat,depth,0n)))
  %Equal.trans(Nat,Forward.amount([],raw,query),Forward.amount([],Laws.project(count,raw),query),Forward.amount([],mapped,query),
    sum_project(raw,largest,cap,depth,read,catalog,enough),
    Equal.cong(+List<Upper.Cursor>,Nat,states => Forward.amount([],states,query),Laws.project(count,raw),mapped,
      Laws.codec_roof_forward_representatives_exact(largest,options,catalog,seed,cap,enough))) :
    Raw.Ready(query,_,Raw.run(query,schedule,Upper.head_options(schedule),Upper.initial(),Array.new(Nat,depth,0n)))
  Forward.codec_roof_forward_histogram_exact(schedule,query,scope)

def Laws.codec_roof_prefix_representative_histogram(prefix,cap,depth,read,scope):
  Laws.codec_roof_representative_histogram_exact(32n,Laws.prefix_bytes(prefix),Game.pieces(),cap,depth,read,{==},scope)
