import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecPacked.bend as NatBound
import ./CodecRoofChargeLimit.bend as LimitProof
import ./CodecRoofChargeLimitLaws.bend as Limit
import ./CodecRoofStageBudget.bend as Budget
import ./CodecRoofScheduleBytes.bend as BytesProof
import ./CodecRoofScheduleBytesLaws.bend as Bytes
import ./Equality.bend as Logic
import ./CodecRoofPrefix.bend as PrefixProof
import ./CodecRoofPrefixLaws.bend as Prefix
import ./CodecRoofRangeMasksLaws.bend as Laws
import ./CodecRoofRelaxedMasks.bend as MasksProof
import ./CodecRoofRelaxedMasksLaws.bend as Masks
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row

def pick_left(+head: +List<Upper.Byte>,+tail: +List<+List<Upper.Byte>>,
  ready: {Laws.available(Con{head,tail}) == True{} : Bool}) -> {Upper.nonempty(head) == True{} : Bool}:
  match head:
    case Nil{}: ready
    case Con{_,_}: {==}

def pick_right(head: +List<Upper.Byte>,+tail: +List<+List<Upper.Byte>>,
  ready: {Laws.available(Con{head,tail}) == True{} : Bool}) -> {Laws.available(tail) == True{} : Bool}:
  match head:
    case Nil{}: Empty.absurd({Laws.available(tail) == True{} : Bool},A.false_true(ready))
    case Con{_,_}: ready

def join_ready(head: +List<Upper.Byte>,+tail: +List<+List<Upper.Byte>>,
  head_ready: {Upper.nonempty(head) == True{} : Bool},tail_ready: {Laws.available(tail) == True{} : Bool}) ->
  {Laws.available(Con{head,tail}) == True{} : Bool}:
  match head:
    case Nil{}: head_ready
    case Con{_,_}: tail_ready

def below_ready(+limit: Nat,choices: +List<Upper.Byte>,ready: {Upper.nonempty(Range.below(limit,choices)) == True{} : Bool}) ->
  {Upper.nonempty(choices) == True{} : Bool}:
  match choices:
    case Nil{}: ready
    case Con{_,_}: {==}

def Laws.codec_roof_range_availability(column,limit,schedule,available_after):
  match column schedule:
    case _ Nil{}: {==}
    case 0n Con{+head,+tail}:
      +narrowed = Range.below(limit,head)
      join_ready(head,tail,below_ready(limit,head,pick_left(narrowed,tail,available_after)),pick_right(narrowed,tail,available_after))
    case 1n+k Con{+head,+tail}:
      +narrowed = Range.narrow(k,limit,tail)
      join_ready(head,tail,pick_left(head,narrowed,available_after),
        Laws.codec_roof_range_availability(k,limit,tail,pick_right(head,narrowed,available_after)))

def commute_cons(+limit: Nat,+ones: U32,+zeros: U32,+head: Upper.Byte,+tail: +List<Upper.Byte>,
  range_ok: Bool,row_ok: Bool,
  in_range: {Range.accepts(limit,head) == range_ok : Bool},in_rows: {Prefix.follows(ones,zeros,head) == row_ok : Bool},
  same: {Range.below(limit,Prefix.refine(ones,zeros,tail)) == Prefix.refine(ones,zeros,Range.below(limit,tail)) : +List<Upper.Byte>}) ->
  {Range.below(limit,List.filter.put(Upper.Byte,head,Prefix.refine(ones,zeros,tail),row_ok)) ==
    Prefix.refine(ones,zeros,List.filter.put(Upper.Byte,head,Range.below(limit,tail),range_ok)) : +List<Upper.Byte>}:
  match range_ok row_ok:
    case False{} False{}: same
    case False{} True{}:
      %Equal.sym(Bool,Range.accepts(limit,head),False{},in_range) :
        {List.filter.put(Upper.Byte,head,Range.below(limit,Prefix.refine(ones,zeros,tail)),_) ==
          Prefix.refine(ones,zeros,Range.below(limit,tail)) : +List<Upper.Byte>}
      same
    case True{} False{}:
      %Equal.sym(Bool,Prefix.follows(ones,zeros,head),False{},in_rows) :
        {Range.below(limit,Prefix.refine(ones,zeros,tail)) ==
          List.filter.put(Upper.Byte,head,Prefix.refine(ones,zeros,Range.below(limit,tail)),_) : +List<Upper.Byte>}
      same
    case True{} True{}:
      %Equal.sym(Bool,Range.accepts(limit,head),True{},in_range) :
        {List.filter.put(Upper.Byte,head,Range.below(limit,Prefix.refine(ones,zeros,tail)),_) ==
          Prefix.refine(ones,zeros,Con{head,Range.below(limit,tail)}) : +List<Upper.Byte>}
      %Equal.sym(Bool,Prefix.follows(ones,zeros,head),True{},in_rows) :
        {Con{head,Range.below(limit,Prefix.refine(ones,zeros,tail))} ==
          List.filter.put(Upper.Byte,head,Prefix.refine(ones,zeros,Range.below(limit,tail)),_) : +List<Upper.Byte>}
      Equal.cong(+List<Upper.Byte>,+List<Upper.Byte>,rest => Con{head,rest},
        Range.below(limit,Prefix.refine(ones,zeros,tail)),Prefix.refine(ones,zeros,Range.below(limit,tail)),same)

def commute_choices(+limit: Nat,+ones: U32,+zeros: U32,choices: +List<Upper.Byte>) ->
  {Range.below(limit,Prefix.refine(ones,zeros,choices)) == Prefix.refine(ones,zeros,Range.below(limit,choices)) : +List<Upper.Byte>}:
  match choices:
    case Nil{}: {==}
    case Con{+head,+tail}:
      commute_cons(limit,ones,zeros,head,tail,Range.accepts(limit,head),Prefix.follows(ones,zeros,head),{==},{==},
        commute_choices(limit,ones,zeros,tail))

def commute_columns(column: Nat,+limit: Nat,+ones: U32,+zeros: U32,schedule: +List<+List<Upper.Byte>>) ->
  {Range.narrow(column,limit,Prefix.refine_board(ones,zeros,schedule)) ==
    Prefix.refine_board(ones,zeros,Range.narrow(column,limit,schedule)) : +List<+List<Upper.Byte>>}:
  match column schedule:
    case _ Nil{}: {==}
    case 0n Con{+head,+tail}:
      Equal.cong(+List<Upper.Byte>,+List<+List<Upper.Byte>>,kept => Con{kept,Prefix.refine_board(ones,zeros,tail)},
        Range.below(limit,Prefix.refine(ones,zeros,head)),Prefix.refine(ones,zeros,Range.below(limit,head)),
        commute_choices(limit,ones,zeros,head))
    case 1n+k Con{head,+tail}:
      Equal.cong(+List<+List<Upper.Byte>>,+List<+List<Upper.Byte>>,kept => Con{Prefix.refine(ones,zeros,head),kept},
        Range.narrow(k,limit,Prefix.refine_board(ones,zeros,tail)),Prefix.refine_board(ones,zeros,Range.narrow(k,limit,tail)),
        commute_columns(k,limit,ones,zeros,tail))

def Laws.codec_roof_range_forced_mass(fixed,shapes,query,column,limit,ones,zeros):
  +plain = Range.narrow(column,limit,Upper.columns(fixed))
  +source = Range.narrow(column,limit,Bound.columns(fixed,ones,zeros))
  +after_rows = Range.narrow(column,limit,Prefix.refine_board(ones,zeros,Upper.columns(fixed)))
  +refined = Prefix.refine_board(ones,zeros,plain)
  +prepared = Upper.stages(plain,shapes)
  +physical = Relaxed.from_stages(query,prepared)
  +masked = Masks.stages(ones,zeros,prepared)
  +filtered = Masks.select(ones,zeros,physical)
  +weighted = Row.count(0n,ones,zeros,physical)
  +rewrite_schedule = Equal.trans(+List<+List<Upper.Byte>>,source,after_rows,refined,
    Equal.cong(+List<+List<Upper.Byte>>,+List<+List<Upper.Byte>>,options => Range.narrow(column,limit,options),
      Bound.columns(fixed,ones,zeros),Prefix.refine_board(ones,zeros,Upper.columns(fixed)),
      Prefix.codec_roof_prefix_row_schedule_refined(fixed,ones,zeros)),
    commute_columns(column,limit,ones,zeros,Upper.columns(fixed)))
  Equal.trans(Nat,Relaxed.mass(Relaxed.from_stages(query,Upper.stages(source,shapes))),
    Relaxed.mass(Relaxed.from_stages(query,masked)),weighted,
    Equal.cong(+List<Upper.Stage>,Nat,stages => Relaxed.mass(Relaxed.from_stages(query,stages)),
      Upper.stages(source,shapes),masked,
      Equal.trans(+List<Upper.Stage>,Upper.stages(source,shapes),Upper.stages(refined,shapes),masked,
        Equal.cong(+List<+List<Upper.Byte>>,+List<Upper.Stage>,options => Upper.stages(options,shapes),source,refined,rewrite_schedule),
        MasksProof.compiled_stages(ones,zeros,plain,shapes))),
    Equal.trans(Nat,Relaxed.mass(Relaxed.from_stages(query,masked)),Relaxed.mass(filtered),weighted,
      Equal.cong(+List<Row.Entry>,Nat,Relaxed.mass,Relaxed.from_stages(query,masked),filtered,
        MasksProof.filtered_start(ones,zeros,prepared,query)),MasksProof.select_mass(ones,zeros,physical)))

def bounded_head(pass: Bool,+head: Upper.Byte,+tail: +List<Upper.Byte>,
  valid: {Nat.is_le(Upper.byte_cost(head),7n) == True{} : Bool},rest: {Upper.bytes_bounded(tail) == True{} : Bool}) ->
  {Upper.bytes_bounded(List.filter.put(Upper.Byte,head,tail,pass)) == True{} : Bool}:
  match pass:
    case False{}: rest
    case True{}:
      %Equal.sym(Bool,Nat.is_le(Upper.byte_cost(head),7n),True{},valid) : {Bool.and(_,Upper.bytes_bounded(tail)) == True{} : Bool}
      rest

def below_bounded(+limit: Nat,options: +List<Upper.Byte>,+valid: {Upper.bytes_bounded(options) == True{} : Bool}) ->
  {Upper.bytes_bounded(Range.below(limit,options)) == True{} : Bool}:
  match options:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +fits = Nat.is_le(Upper.byte_cost(head),7n)
      +rest = Upper.bytes_bounded(tail)
      bounded_head(Range.accepts(limit,head),head,Range.below(limit,tail),Logic.and_left(fits,rest,valid),
        below_bounded(limit,tail,Logic.and_right(fits,rest,valid)))

def keep_short(pass: Bool,head: Upper.Byte,+before: Nat,+tail: +List<Upper.Byte>,
  fit: {Nat.is_le(List.length(&2,Upper.Byte,tail),before) == True{} : Bool}) ->
  {Nat.is_le(List.length(&2,Upper.Byte,List.filter.put(Upper.Byte,head,tail,pass)),1n+before) == True{} : Bool}:
  match pass:
    case False{}: A.le_step(List.length(&2,Upper.Byte,tail),before,fit)
    case True{}: fit

def below_short(+limit: Nat,options: +List<Upper.Byte>) ->
  {Nat.is_le(List.length(&2,Upper.Byte,Range.below(limit,options)),List.length(&2,Upper.Byte,options)) == True{} : Bool}:
  match options:
    case Nil{}: {==}
    case Con{+head,+tail}:
      keep_short(Range.accepts(limit,head),head,List.length(&2,Upper.Byte,tail),Range.below(limit,tail),below_short(limit,tail))

def length_same(column: Nat,+limit: Nat,schedule: +List<+List<Upper.Byte>>) ->
  {List.length(&2,+List<Upper.Byte>,Range.narrow(column,limit,schedule)) == List.length(&2,+List<Upper.Byte>,schedule) : Nat}:
  match column schedule:
    case _ Nil{}: {==}
    case 0n Con{_,_}: {==}
    case 1n+k Con{_,+tail}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,+List<Upper.Byte>,Range.narrow(k,limit,tail)),
        List.length(&2,+List<Upper.Byte>,tail),length_same(k,limit,tail))

def attach(+choices: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+tail: +List<Upper.Stage>,
  byte_fit: {Upper.bytes_bounded(choices) == True{} : Bool},
  choice_fit: {Nat.is_le(List.length(&2,Upper.Byte,choices),240n) == True{} : Bool},
  prior: Budget.StageFit(tail) & Limit.StagesFit(240n,tail)) ->
  Budget.StageFit(Con{Upper.Stage{choices,shapes},tail}) & Limit.StagesFit(240n,Con{Upper.Stage{choices,shapes},tail}):
  (bytes,length) = prior
  ((byte_fit,bytes),(choice_fit,length))

def preserved(column: Nat,+limit: Nat,schedule: +List<+List<Upper.Byte>>,+plans: +List<+List<Game.Shape>>,
  bytes: Budget.StageFit(Upper.stages(schedule,plans)),sizes: Limit.StagesFit(240n,Upper.stages(schedule,plans))) ->
  Budget.StageFit(Upper.stages(Range.narrow(column,limit,schedule),plans)) &
    Limit.StagesFit(240n,Upper.stages(Range.narrow(column,limit,schedule),plans)):
  match column schedule plans:
    case _ Nil{} _: (Unit{},Unit{})
    case _ Con{_,_} Nil{}: (Unit{},Unit{})
    case 0n Con{+head,+rest} Con{_,_}:
      (fits,tail_fit) = bytes
      (short,tail_short) = sizes
      ((below_bounded(limit,head,fits),tail_fit),
        (A.le_trans(List.length(&2,Upper.Byte,Range.below(limit,head)),List.length(&2,Upper.Byte,head),240n,below_short(limit,head),short),tail_short))
    case 1n++k Con{+head,+rest} Con{+shapes,+later}:
      (fits,tail_fit) = bytes
      (short,tail_short) = sizes
      attach(head,shapes,Upper.stages(Range.narrow(k,limit,rest),later),fits,short,
        preserved(k,limit,rest,later,tail_fit,tail_short))

def Laws.codec_roof_range_scheduler_bounds(prefix,ones,zeros,column,limit,plans):
  +fixed = Upper.masks(10n,prefix)
  +plain = Bound.columns(fixed,ones,zeros)
  +narrowed = Range.narrow(column,limit,plain)
  +stages = Upper.stages(narrowed,plans)
  +width = List.length(&2,+List<Upper.Byte>,narrowed)
  +width_plain = List.length(&2,+List<Upper.Byte>,plain)
  +fixed_len = List.length(&2,Count.Fixed,fixed)
  +same = Equal.trans(Nat,width,width_plain,10n,length_same(column,limit,plain),
    Equal.trans(Nat,width_plain,fixed_len,10n,Budget.masked_columns_length(ones,zeros,fixed),Budget.masks_length(10n,prefix)))
  +room = A.le_right(List.length(&2,Upper.Stage,stages),width,10n,same,Budget.stages_bounded(narrowed,plans))
  (NatBound.mul_right(List.length(&2,Upper.Stage,stages),10n,7n,room),
    preserved(column,limit,plain,plans,Bytes.codec_roof_masked_schedule_bytes_bounded(fixed,ones,zeros,plans),
      Limit.codec_roof_masked_stage_option_limit(fixed,ones,zeros,plans)))
