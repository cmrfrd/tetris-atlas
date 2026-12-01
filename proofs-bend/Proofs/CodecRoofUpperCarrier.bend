import Base
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Equality.bend as NativeEq
import ../Tetris/Game.bend as Game
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofLayoutWeightLaws.bend as Weighted
import ./CodecRoofLowerCarrier.bend as LowerProof
import ./CodecRoofLowerCarrierLaws.bend as Lower
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofStageBudget.bend as Width
import ./CodecRoofUpperCarrierLaws.bend as Laws
import ./CodecRoofUpperWordsLaws.bend as Words
import ./Equality.bend as Eq

def extended(word: Word(8n)) -> U32:
  U32{Grid.fit(32n,8n,word)}

def trimmed(bits: U32) -> Word(8n):
  U32{word} = bits
  Grid.fit(8n,32n,word)

def fits(+bits: U32) -> Bool:
  NativeEq.column_same(extended(trimmed(bits)),bits)

def ByteFit(+bits: U32) -> Data:
  Sigma<&2,&2,Word(8n),word => {extended(word) == bits : U32}>

def choice_fit(+unused: Unit,+byte: Upper.Byte) -> Data:
  Upper.Byte{bits,_,_} = byte
  ByteFit(bits)

def Choices(options: +List<Upper.Byte>) -> Data:
  Lower.All(~Unit,~Upper.Byte,~choice_fit,Unit{},options)

def stage_fit(+unused: Unit,+stage: Upper.Stage) -> Data:
  Upper.Stage{options,_} = stage
  Choices(options)

def Stages(stages: +List<Upper.Stage>) -> Data:
  Lower.All(~Unit,~Upper.Stage,~stage_fit,Unit{},stages)

def checked(left: Nat) -> Bool:
  match left:
    case 0n: True{}
    case 1n++k: Bool.and(fits(U32.from_nat(16n+k)),checked(k))

def keep(include: Bool,+bits: U32,+tail: +List<Upper.Byte>,same: {fits(bits) == True{} : Bool},rest: Choices(tail)) ->
  Choices(Upper.keep_byte(include,bits,tail)):
  match include:
    case False{}: rest
    case True{}: ((trimmed(bits),Eq.column_sound(extended(trimmed(bits)),bits,same)),rest)

def options(left: Nat,+yes: U32,+no: U32,+proof: {checked(left) == True{} : Bool}) ->
  Choices(Upper.options(left,yes,no)):
  match left:
    case 0n: Unit{}
    case 1n++k:
      +bits = U32.from_nat(16n+k)
      keep(Upper.matches(bits,yes,no),bits,Upper.options(k,yes,no),
        Eq.and_left(fits(bits),checked(k),proof),options(k,yes,no,Eq.and_right(fits(bits),checked(k),proof)))

def stage_options(masks: +List<Count.Fixed>,plans: +List<+List<Game.Shape>>,
  +safe: {checked(240n) == True{} : Bool}) -> Stages(Upper.stages(Upper.columns(masks),plans)):
  match masks plans:
    case Nil{} _: Unit{}
    case Con{Count.Fixed{_,_},_} Nil{}: Unit{}
    case Con{Count.Fixed{ones,zeros},rest} Con{_,tail}:
      (options(240n,U32.shrn(ones,12n),U32.shrn(zeros,12n),safe),stage_options(rest,tail,safe))

def head_options(stages: +List<Upper.Stage>,proof: Stages(stages)) -> Choices(Upper.head_options(stages)):
  match stages:
    case Nil{}: Unit{}
    case Con{Upper.Stage{_,_},_}:
      (head,_) = proof
      head

def Carriers(+width: Nat,raw: +List<Words.Layout()>) -> Data:
  Lower.All(~Nat,~Words.Layout(),~Laws.Represented,width,raw)

def attach(+width: Nat,+bits: U32,+raw: Words.Layout(),word: ByteFit(bits),proof: Laws.Represented(width,raw)) ->
  Laws.Represented(1n+width,Con{bits,raw}):
  (+column,+same) = word
  (+grid,+exact) = proof
  +packed = extended(column)
  +rest = Grid.native_columns(width,8n,grid)
  (Grid.Line{column,grid},Equal.trans(Words.Layout(),Con{packed,rest},Con{bits,rest},Con{bits,raw},
    Equal.cong(U32,Words.Layout(),head => Con{head,rest},packed,bits,same),
    Equal.cong(Words.Layout(),Words.Layout(),tail => Con{bits,tail},rest,raw,exact)))

def columns(+width: Nat,+bits: U32,layouts: +List<Words.Layout()>,+word: ByteFit(bits),proof: Carriers(width,layouts)) ->
  Carriers(1n+width,Words.columns(bits,layouts)):
  match layouts:
    case Nil{}: Unit{}
    case Con{head,tail}:
      (found,rest) = proof
      (attach(width,bits,head,word,found),columns(width,bits,tail,word,rest))

def stop(accepted: Bool) -> Carriers(0n,Words.finish(accepted)):
  match accepted:
    case False{}: Unit{}
    case True{}: ((Unit{},{==}),Unit{})

# Defer the proof of an open continuation whenever the frontier blocks it.
def open_branch(+width: Nat,byte: Upper.Byte,blocked: Bool,descend: Unit -> +List<Words.Layout()>,
  word: choice_fit(Unit{},byte),resume: Unit -> Carriers(width,descend(Unit{}))) ->
  Carriers(1n+width,Words.open_branch(blocked,_ => Words.prefix(byte,descend(Unit{})))):
  match byte blocked:
    case Upper.Byte{_,_,_} True{}: Unit{}
    case Upper.Byte{bits,_,_} False{}: columns(width,bits,descend(Unit{}),word,resume(Unit{}))

def enumeration(schedule: +List<Upper.Stage>,options: +List<Upper.Byte>,+cursor: Upper.Cursor,+query: Raw.Query,
  known: Stages(schedule),chosen: Choices(options)) ->
  Carriers(List.length(&2,Upper.Stage,schedule),Words.enumerate(schedule,options,cursor,query)):
  match schedule options:
    case Nil{} _: stop(Words.accepts(query,cursor))
    case Con{_,_} Nil{}: Unit{}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+head,+rest}:
      (whole,+later) = known
      (word,more) = chosen
      +width = List.length(&2,Upper.Stage,tail)
      +blocked = Frontier.possible(Upper.window(cursor,head),shapes)
      +remaining = Upper.head_options(tail)
      +next = Upper.join(cursor,head)
      +same_stage : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      LowerProof.both(~Nat,~Words.Layout(),~Laws.Represented,1n+width,
        Words.open_branch(blocked,_ => Words.prefix(head,Words.enumerate(tail,remaining,next,query))),Words.enumerate(same_stage,rest,cursor,query),
        open_branch(width,head,blocked,_ => Words.enumerate(tail,remaining,next,query),word, _ => enumeration(tail,remaining,next,query,later,head_options(tail,later))),
        enumeration(same_stage,rest,cursor,query,(whole,later),more))

def stage_length(columns: +List<+List<Upper.Byte>>,plans: +List<+List<Game.Shape>>) ->
  {List.length(&2,Upper.Stage,Upper.stages(columns,plans)) ==
    Nat.min(List.length(&2,+List<Upper.Byte>,columns),List.length(&2,+List<Game.Shape>,plans)) : Nat}:
  match columns plans:
    case Nil{} _: {==}
    case Con{_,_} Nil{}: {==}
    case Con{_,+rest} Con{_,+tail}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Upper.Stage,Upper.stages(rest,tail)),
        Nat.min(List.length(&2,+List<Upper.Byte>,rest),List.length(&2,+List<Game.Shape>,tail)),stage_length(rest,tail))

def plan_length(+prefix: +List<Bool>,+plans: +List<+List<Game.Shape>>,
  count: {List.length(&2,+List<Game.Shape>,plans) == 10n : Nat}) ->
  {List.length(&2,Upper.Stage,Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)) == 10n : Nat}:
  +masks = Upper.masks(10n,prefix)
  +cols = Upper.columns(masks)
  +n = List.length(&2,+List<Upper.Byte>,cols)
  +len = List.length(&2,+List<Game.Shape>,plans)
  +physical = Equal.trans(Nat,n,List.length(&2,Count.Fixed,masks),10n,Width.columns_length(masks),Width.masks_length(10n,prefix))
  Equal.trans(Nat,List.length(&2,Upper.Stage,Upper.stages(cols,plans)),Nat.min(n,len),10n,stage_length(cols,plans),
    Equal.trans(Nat,Nat.min(n,len),Nat.min(10n,len),10n,Equal.cong(Nat,Nat,k => Nat.min(k,len),n,10n,physical),
      Equal.cong(Nat,Nat,k => Nat.min(10n,k),len,10n,count)))

def layers(plan: Frontier.Plan) -> +List<+List<Game.Shape>>:
  Frontier.Plan{registered,_} = plan
  registered

def from_plan(+prefix: +List<Bool>,+cap: Nat,+read: U32,plan: Frontier.Plan,
  +known: {List.length(&2,+List<Game.Shape>,layers(plan)) == 10n : Nat}) ->
  Carriers(10n,Words.from_prefix(prefix,cap,read,plan)):
  Frontier.Plan{+registered,+border} = plan
  +masks = Upper.masks(10n,prefix)
  +stages = Upper.stages(Upper.columns(masks),registered)
  +query = Words.prefix_query(cap,read,Frontier.Plan{registered,border})
  +choices = Upper.head_options(stages)
  +safe = stage_options(masks,registered,{==})
  %plan_length(prefix,registered,known) : Carriers(_,Words.enumerate(stages,choices,Upper.initial(),query))
  enumeration(stages,choices,Upper.initial(),query,safe,head_options(stages,safe))

def Laws.codec_roof_upper_layout_carriers(prefix,cap,holes,odd):
  from_plan(prefix,cap,Weighted.address(holes,odd),Frontier.compile(),{==})
