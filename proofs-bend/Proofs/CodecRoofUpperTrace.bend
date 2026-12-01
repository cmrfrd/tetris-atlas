import Base
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofByteBound.bend as ByteProof
import ./CodecRoofByteBoundLaws.bend as Byte
import ./CodecRoofLayout.bend as Layout
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofStageBudget.bend as Budget
import ./CodecRoofUpper.bend as CursorProof
import ./CodecRoofUpperLaws.bend as Cursor
import ./CodecRoofUpperMembership.bend as MemberProof
import ./CodecRoofUpperMembershipLaws.bend as Members
import ./CodecRoofUpperOptions.bend as OptionProof
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperWordsLaws.bend as Words
import ./Equality.bend as Eq
import ./CodecRoofUpperTraceLaws.bend as Laws

def observe_branch(blocked: Bool,+query: Raw.Query,-next: Unit -> Maybe<&2,Upper.Cursor>,-replay: Unit -> Bool,
  agree: Unit -> {replay(Unit{}) == Laws.observed(query,next(Unit{})) : Bool}) ->
  {Members.branch(blocked,replay) == Laws.observed(query,Laws.open_after(blocked,next)) : Bool}:
  match blocked:
    case True{}: {==}
    case False{}: agree(Unit{})

def observe_choice(same: Bool,+blocked: Bool,+query: Raw.Query,-here: Unit -> Maybe<&2,Upper.Cursor>,-later: Unit -> Maybe<&2,Upper.Cursor>,
  -first: Unit -> Bool,-rest: Unit -> Bool,
  hit: Unit -> {first(Unit{}) == Laws.observed(query,here(Unit{})) : Bool},
  miss: Unit -> {rest(Unit{}) == Laws.observed(query,later(Unit{})) : Bool}) ->
  {Members.pick(same,_ => Members.branch(blocked,first),rest) ==
    Laws.observed(query,Laws.choose(same,_ => Laws.open_after(blocked,here),later)) : Bool}:
  match same:
    case False{}: miss(Unit{})
    case True{}: observe_branch(blocked,query,here,first,hit)

def Laws.codec_roof_upper_trace_replay(stages,choices,cursor,query,layout):
  match stages choices layout:
    case Nil{} _ Nil{}: {==}
    case Nil{} _ Con{_,_}: {==}
    case Con{_,_} _ Nil{}: {==}
    case Con{_,_} Nil{} Con{_,_}: {==}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+byte,+more} Con{+wanted,+rest}:
      +next = Upper.head_options(tail)
      +after = Upper.join(cursor,byte)
      +same : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      +target : Words.Layout() = Con{wanted,rest}
      observe_choice(Nat.is_eq(U32.to_nat(wanted),Members.code(byte)),Frontier.possible(Upper.window(cursor,byte),shapes),query,
        _ => Laws.follow(tail,next,after,rest),_ => Laws.follow(same,more,cursor,target),
        _ => Members.replay(tail,next,after,query,rest),_ => Members.replay(same,more,cursor,query,target),
        _ => Laws.codec_roof_upper_trace_replay(tail,next,after,query,rest),
        _ => Laws.codec_roof_upper_trace_replay(same,more,cursor,query,target))

def Ready(stages: +List<Upper.Stage>,choices: +List<Upper.Byte>) -> Data:
  match stages:
    case Nil{}: Unit
    case Con{_,+tail}: Sigma<&2,&2,Options.Accurate(choices),_ =>
      Sigma<&2,&2,{Upper.bytes_bounded(choices) == True{} : Bool},_ => Ready(tail,Upper.head_options(tail))>>

def prefix_ready(fixed: +List<Count.Fixed>,plans: +List<+List<Game.Shape>>) ->
  Ready(Upper.stages(Upper.columns(fixed),plans),Upper.head_options(Upper.stages(Upper.columns(fixed),plans))):
  match fixed plans:
    case Nil{} _: Unit{}
    case Con{Count.Fixed{_,_},_} Nil{}: Unit{}
    case Con{Count.Fixed{ones,zeros},rest} Con{_,tail}:
      +yes = U32.shrn(ones,12n)
      +no = U32.shrn(zeros,12n)
      (Options.codec_roof_upper_options_physical_metrics(yes,no),
        (Byte.codec_roof_upper_options_bounded(yes,no),prefix_ready(rest,tail)))

def stays_bounded(+cursor: Upper.Cursor,+byte: Upper.Byte,+limit: Nat,
  spent: {Nat.is_le(Cursor.spent(cursor),limit) == True{} : Bool},
  cost: {Nat.is_le(Upper.byte_cost(byte),7n) == True{} : Bool}) ->
  {Nat.is_le(Cursor.spent(Upper.join(cursor,byte)),Nat.add(limit,7n)) == True{} : Bool}:
  +used = Cursor.spent(cursor)
  +price = Upper.byte_cost(byte)
  +next = Cursor.spent(Upper.join(cursor,byte))
  +sum = Nat.add(used,price)
  +middle = Nat.add(limit,price)
  +maximum = Nat.add(limit,7n)
  A.le_left(sum,next,maximum,Equal.sym(Nat,next,sum,CursorProof.with_column_spent(cursor,Upper.physical(byte),byte)),
    A.le_trans(sum,middle,maximum,A.add_right(used,limit,price,spent),A.add_left(limit,price,7n,cost)))

def carry_label(+cursor: Upper.Cursor,+before: Options.Metrics,+after: Options.Metrics,same: {after == before : Options.Metrics},
  known: Options.Labeled(cursor,before)) -> Options.Labeled(cursor,after):
  %Equal.sym(Options.Metrics,after,before,same) : Options.Labeled(cursor,_)
  known

def physical_only(+bits: U32,+holes: Nat,+cells: Nat,metrics: Options.Metrics) ->
  {Options.measure_byte(Upper.Byte{bits,0n,0n},metrics) == Options.measure_byte(Upper.Byte{bits,holes,cells},metrics) : Options.Metrics}:
  match metrics:
    case Options.Metrics{_,_}: {==}

def equivalent_byte(+cursor: Upper.Cursor,+metrics: Options.Metrics,byte: Upper.Byte,+target: U32,
  accepted: {Nat.is_eq(U32.to_nat(target),Members.code(byte)) == True{} : Bool},
  known: Options.Labeled(cursor,metrics),physical: Options.Accurate(Con{byte,[]})) ->
  Options.Labeled(Upper.join(cursor,byte),Options.measure_byte(Upper.Byte{target,0n,0n},metrics)):
  match byte:
    case Upper.Byte{+bits,+holes,+cells}:
      +expected = OptionProof.nat_equal(U32.to_nat(target),U32.to_nat(bits),accepted)
      +same = Layout.native_value_injective(target,bits,expected)
      +before = Options.measure_byte(Upper.Byte{bits,holes,cells},metrics)
      +after = Options.measure_byte(Upper.Byte{target,0n,0n},metrics)
      +next = Upper.join(cursor,Upper.Byte{bits,holes,cells})
      +change = Equal.cong(U32,Options.Metrics,v => Options.measure_byte(Upper.Byte{v,0n,0n},metrics),target,bits,same)
      carry_label(next,before,after,Equal.trans(Options.Metrics,after,Options.measure_byte(Upper.Byte{bits,0n,0n},metrics),before,change,physical_only(bits,holes,cells,metrics)),
        OptionProof.advance_label(cursor,metrics,Upper.Byte{bits,holes,cells},known,physical))

def measured_here(blocked: Bool,-replay: Unit -> Maybe<&2,Upper.Cursor>,+metrics: Options.Metrics,
  child: Unit -> Laws.Measured(replay(Unit{}),metrics)) ->
  Laws.Measured(Laws.open_after(blocked,replay),metrics):
  match blocked:
    case True{}: Unit{}
    case False{}: child(Unit{})

def choose_measured(same: Bool,+blocked: Bool,-here: Unit -> Maybe<&2,Upper.Cursor>,-there: Unit -> Maybe<&2,Upper.Cursor>,
  +metrics: Options.Metrics,first: {same == True{} : Bool} -> Laws.Measured(here(Unit{}),metrics),
  later: Unit -> Laws.Measured(there(Unit{}),metrics)) ->
  Laws.Measured(Laws.choose(same,_ => Laws.open_after(blocked,here),there),metrics):
  match same:
    case False{}: later(Unit{})
    case True{}: measured_here(blocked,here,metrics,_ => first({==}))

def terminal(+cursor: Upper.Cursor,+limit: Nat,+metrics: Options.Metrics,known: Options.Labeled(cursor,metrics),
  spent: {Nat.is_le(Cursor.spent(cursor),limit) == True{} : Bool},fits: Budget.Fits(limit,[])) ->
  Laws.Measured(Some{cursor},metrics):
  +room = A.le_left(Nat.add(limit,0n),limit,70n,A.add_zero(limit),fits)
  (known,A.le_trans(Cursor.spent(cursor),limit,70n,spent,room))

def step(+all: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+tail: +List<Upper.Stage>,byte: Upper.Byte,+more: +List<Upper.Byte>,
  +cursor: Upper.Cursor,+wanted: U32,+rest: Words.Layout(),+prior: Options.Metrics,+limit: Nat,
  +known: Options.Labeled(cursor,prior),+spent: {Nat.is_le(Cursor.spent(cursor),limit) == True{} : Bool},
  +fit: Budget.Fits(limit,Con{Upper.Stage{all,shapes},tail}),ready: Ready(Con{Upper.Stage{all,shapes},tail},Con{byte,more}),
  here: Ready(tail,Upper.head_options(tail)) ->
    Options.Labeled(Upper.join(cursor,byte),Options.measure_byte(Upper.Byte{wanted,0n,0n},prior)) ->
    {Nat.is_le(Cursor.spent(Upper.join(cursor,byte)),Nat.add(limit,7n)) == True{} : Bool} ->
    Budget.Fits(Nat.add(limit,7n),tail) ->
    Laws.Measured(Laws.follow(tail,Upper.head_options(tail),Upper.join(cursor,byte),rest),
      Laws.measure(rest,Options.measure_byte(Upper.Byte{wanted,0n,0n},prior))),
  later: Ready(Con{Upper.Stage{all,shapes},tail},more) -> Options.Labeled(cursor,prior) ->
    {Nat.is_le(Cursor.spent(cursor),limit) == True{} : Bool} -> Budget.Fits(limit,Con{Upper.Stage{all,shapes},tail}) ->
    Laws.Measured(Laws.follow(Con{Upper.Stage{all,shapes},tail},more,cursor,Con{wanted,rest}),Laws.measure(Con{wanted,rest},prior))) ->
  Laws.Measured(Laws.follow(Con{Upper.Stage{all,shapes},tail},Con{byte,more},cursor,Con{wanted,rest}),Laws.measure(Con{wanted,rest},prior)):
  match byte:
    case Upper.Byte{+bits,+holes,+cells}:
      ((physical,(cost,more_metrics)),(+bounded,+next)) = ready
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      +stage : Upper.Stage = Upper.Stage{all,shapes}
      +head_cost = Nat.is_le(holes,7n)
      +rest_cost = Upper.bytes_bounded(more)
      +wanted_metrics = Laws.measure(Con{wanted,rest},prior)
      choose_measured(Nat.is_eq(U32.to_nat(wanted),U32.to_nat(bits)),Frontier.possible(Upper.window(cursor,head),shapes),
        _ => Laws.follow(tail,Upper.head_options(tail),Upper.join(cursor,head),rest),
        _ => Laws.follow(Con{stage,tail},more,cursor,Con{wanted,rest}),wanted_metrics,
        equal => here(next,equivalent_byte(cursor,prior,head,wanted,equal,known,(physical,(cost,Unit{}))),
          stays_bounded(cursor,head,limit,spent,Eq.and_left(head_cost,rest_cost,bounded)),
          Budget.after_charge(limit,stage,tail,fit)),
        _ => later((more_metrics,(Eq.and_right(head_cost,rest_cost,bounded),next)),known,spent,fit))

def measured(+stages: +List<Upper.Stage>,+choices: +List<Upper.Byte>,+cursor: Upper.Cursor,+layout: Words.Layout(),+prior: Options.Metrics,
  +limit: Nat,known: Options.Labeled(cursor,prior),spent: {Nat.is_le(Cursor.spent(cursor),limit) == True{} : Bool},
  fit: Budget.Fits(limit,stages),ready: Ready(stages,choices)) ->
  Laws.Measured(Laws.follow(stages,choices,cursor,layout),Laws.measure(layout,prior)):
  match stages choices layout:
    case Nil{} _ Nil{}: terminal(cursor,limit,prior,known,spent,fit)
    case Nil{} _ Con{_,_}: Unit{}
    case Con{_,_} _ Nil{}: Unit{}
    case Con{_,_} Nil{} Con{_,_}: Unit{}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+byte,+more} Con{+wanted,+rest}:
      step(all,shapes,tail,byte,more,cursor,wanted,rest,prior,limit,known,spent,fit,ready,
        next => labeled => used => available =>
          measured(tail,Upper.head_options(tail),Upper.join(cursor,byte),rest,Options.measure_byte(Upper.Byte{wanted,0n,0n},prior),
            Nat.add(limit,7n),labeled,used,available,next),
        next => labeled => used => available =>
          measured(Con{Upper.Stage{all,shapes},tail},more,cursor,Con{wanted,rest},prior,limit,labeled,used,available,next))

def Laws.codec_roof_prefix_upper_trace_metrics(prefix,plan,layout):
  match plan:
    case Frontier.Plan{+layers,_}:
      +fixed = Upper.masks(10n,prefix)
      +stages = Upper.stages(Upper.columns(fixed),layers)
      measured(stages,Upper.head_options(stages),Upper.initial(),layout,Options.Metrics{0n,0n},0n,
        ({==},{==}),{==},Budget.prefix_budget(prefix,layers),prefix_ready(fixed,layers))
