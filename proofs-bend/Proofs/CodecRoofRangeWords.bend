import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ../Tetris/Game.bend as Game
import ./CodecRoofRangeWordsLaws.bend as Laws
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofUpperWords.bend as Proof
import ./CodecRoofUpperWordsLaws.bend as Words

def select_append_head(keep: Bool,+column: Nat,+limit: Nat,+head: Words.Layout(),+later: +List<Words.Layout()>,+rest: +List<Words.Layout()>,
  same: {Laws.select(column,limit,List.append(&2,Words.Layout(),later,rest)) ==
    List.append(&2,Words.Layout(),Laws.select(column,limit,later),Laws.select(column,limit,rest)) : +List<Words.Layout()>}) ->
  {List.filter.put(Words.Layout(),head,Laws.select(column,limit,List.append(&2,Words.Layout(),later,rest)),keep) ==
    List.append(&2,Words.Layout(),List.filter.put(Words.Layout(),head,Laws.select(column,limit,later),keep),
      Laws.select(column,limit,rest)) : +List<Words.Layout()>}:
  match keep:
    case False{}: same
    case True{}:
      Equal.cong(+List<Words.Layout()>,+List<Words.Layout()>,tail => Con{head,tail},
        Laws.select(column,limit,List.append(&2,Words.Layout(),later,rest)),
        List.append(&2,Words.Layout(),Laws.select(column,limit,later),Laws.select(column,limit,rest)),same)

def select_append(+column: Nat,+limit: Nat,first: +List<Words.Layout()>,+rest: +List<Words.Layout()>) ->
  {Laws.select(column,limit,List.append(&2,Words.Layout(),first,rest)) ==
    List.append(&2,Words.Layout(),Laws.select(column,limit,first),Laws.select(column,limit,rest)) : +List<Words.Layout()>}:
  match first:
    case Nil{}: {==}
    case Con{+head,+later}:
      select_append_head(Laws.admits(column,limit,head),column,limit,head,later,rest,select_append(column,limit,later,rest))

def finish(+column: Nat,+limit: Nat,passes: Bool) ->
  {Words.finish(passes) == Laws.select(column,limit,Words.finish(passes)) : +List<Words.Layout()>}:
  match column passes:
    case _ False{}: {==}
    case 0n True{}: {==}
    case 1n+_ True{}: {==}

def select_current_gate(+bits: U32,+limit: Nat,layouts: +List<Words.Layout()>,keep: Bool,+checked: {Nat.is_lt(U32.to_nat(bits),limit) == keep : Bool}) ->
  {Laws.select(0n,limit,Words.columns(bits,layouts)) ==
    Words.open_branch(Bool.not(keep),_ => Words.columns(bits,layouts)) : +List<Words.Layout()>}:
  match layouts keep:
    case Nil{} False{}: {==}
    case Nil{} True{}: {==}
    case Con{+head,+tail} False{}:
      %Equal.sym(Bool,Nat.is_lt(U32.to_nat(bits),limit),False{},checked) :
        {List.filter.put(Words.Layout(),Con{bits,head},Laws.select(0n,limit,Words.columns(bits,tail)),_) == [] : +List<Words.Layout()>}
      select_current_gate(bits,limit,tail,False{},checked)
    case Con{+head,+tail} True{}:
      %Equal.sym(Bool,Nat.is_lt(U32.to_nat(bits),limit),True{},checked) :
        {List.filter.put(Words.Layout(),Con{bits,head},Laws.select(0n,limit,Words.columns(bits,tail)),_) ==
          Words.columns(bits,Con{head,tail}) : +List<Words.Layout()>}
      Equal.cong(+List<Words.Layout()>,+List<Words.Layout()>,rest => Con{Con{bits,head},rest},
        Laws.select(0n,limit,Words.columns(bits,tail)),Words.columns(bits,tail),select_current_gate(bits,limit,tail,True{},checked))

def select_later_head(+column: Nat,+limit: Nat,+bits: U32,+head: Words.Layout(),+tail: +List<Words.Layout()>,keep: Bool,
  same: {Laws.select(1n+column,limit,Words.columns(bits,tail)) ==
    Words.columns(bits,Laws.select(column,limit,tail)) : +List<Words.Layout()>}) ->
  {List.filter.put(Words.Layout(),Con{bits,head},Laws.select(1n+column,limit,Words.columns(bits,tail)),keep) ==
    Words.columns(bits,List.filter.put(Words.Layout(),head,Laws.select(column,limit,tail),keep)) : +List<Words.Layout()>}:
  match keep:
    case False{}: same
    case True{}:
      Equal.cong(+List<Words.Layout()>,+List<Words.Layout()>,rest => Con{Con{bits,head},rest},
        Laws.select(1n+column,limit,Words.columns(bits,tail)),Words.columns(bits,Laws.select(column,limit,tail)),same)

def select_later(+column: Nat,+limit: Nat,+bits: U32,layouts: +List<Words.Layout()>) ->
  {Laws.select(1n+column,limit,Words.columns(bits,layouts)) ==
    Words.columns(bits,Laws.select(column,limit,layouts)) : +List<Words.Layout()>}:
  match layouts:
    case Nil{}: {==}
    case Con{+head,+tail}:
      select_later_head(column,limit,bits,head,tail,Laws.admits(column,limit,head),select_later(column,limit,bits,tail))

def Laws.codec_roof_range_compiled_stages(column,limit,choices,plans):
  match column choices plans:
    case _ Nil{} _: {==}
    case _ Con{_,_} Nil{}: {==}
    case 0n Con{_,_} Con{_,_}: {==}
    case 1n+k Con{head,+tail} Con{shapes,+more}:
      Equal.cong(+List<Upper.Stage>,+List<Upper.Stage>,rest => Con{Upper.Stage{head,shapes},rest},
        Upper.stages(Range.narrow(k,limit,tail),more),Laws.stages(k,limit,Upper.stages(tail,more)),
        Laws.codec_roof_range_compiled_stages(k,limit,tail,more))

def append_same(+first: +List<Words.Layout()>,+rest: +List<Words.Layout()>,+a: +List<Words.Layout()>,+b: +List<Words.Layout()>,
  chosen: {first == a : +List<Words.Layout()>},later: {rest == b : +List<Words.Layout()>}) ->
  {List.append(&2,Words.Layout(),first,rest) == List.append(&2,Words.Layout(),a,b) : +List<Words.Layout()>}:
  Equal.trans(+List<Words.Layout()>,List.append(&2,Words.Layout(),first,rest),List.append(&2,Words.Layout(),a,rest),List.append(&2,Words.Layout(),a,b),
    Equal.cong(+List<Words.Layout()>,+List<Words.Layout()>,items => List.append(&2,Words.Layout(),items,rest),first,a,chosen),
    Equal.cong(+List<Words.Layout()>,+List<Words.Layout()>,List.append(&2,Words.Layout(),a),rest,b,later))

def first_blocked(allowed: Bool,+bits: U32,+words: +List<Words.Layout()>) ->
  {Words.open_branch(Bool.or(Bool.not(allowed),True{}),_ => Words.columns(bits,words)) == [] : +List<Words.Layout()>}:
  match allowed:
    case False{}: {==}
    case True{}: {==}

def first_open(allowed: Bool,+bits: U32,+limit: Nat,+words: +List<Words.Layout()>,
  checked: {Nat.is_lt(U32.to_nat(bits),limit) == allowed : Bool}) ->
  {Words.open_branch(Bool.or(Bool.not(allowed),False{}),_ => Words.columns(bits,words)) ==
    Laws.select(0n,limit,Words.columns(bits,words)) : +List<Words.Layout()>}:
  match allowed:
    case False{}:
      Equal.sym(+List<Words.Layout()>,Laws.select(0n,limit,Words.columns(bits,words)),[],
        select_current_gate(bits,limit,words,False{},checked))
    case True{}:
      Equal.sym(+List<Words.Layout()>,Laws.select(0n,limit,Words.columns(bits,words)),Words.columns(bits,words),
        select_current_gate(bits,limit,words,True{},checked))

def first_branch(blocked: Bool,+limit: Nat,+bits: U32,+words: +List<Words.Layout()>) ->
  {Words.open_branch(Bool.or(Bool.not(Nat.is_lt(U32.to_nat(bits),limit)),blocked),_ => Words.columns(bits,words)) ==
    Laws.select(0n,limit,Words.open_branch(blocked,_ => Words.columns(bits,words))) : +List<Words.Layout()>}:
  match blocked:
    case True{}:
      first_blocked(Nat.is_lt(U32.to_nat(bits),limit),bits,words)
    case False{}:
      first_open(Nat.is_lt(U32.to_nat(bits),limit),bits,limit,words,{==})

def later_branch(blocked: Bool,+column: Nat,+limit: Nat,+bits: U32,+words: +List<Words.Layout()>,+restricted: +List<Words.Layout()>,
  same: {restricted == Laws.select(column,limit,words) : +List<Words.Layout()>}) ->
  {Words.open_branch(blocked,_ => Words.columns(bits,restricted)) ==
    Laws.select(1n+column,limit,Words.open_branch(blocked,_ => Words.columns(bits,words))) : +List<Words.Layout()>}:
  match blocked:
    case True{}: {==}
    case False{}:
      Equal.trans(+List<Words.Layout()>,Words.columns(bits,restricted),Words.columns(bits,Laws.select(column,limit,words)),
        Laws.select(1n+column,limit,Words.columns(bits,words)),
        Equal.cong(+List<Words.Layout()>,+List<Words.Layout()>,Words.columns(bits),restricted,Laws.select(column,limit,words),same),
        Equal.sym(+List<Words.Layout()>,Laws.select(1n+column,limit,Words.columns(bits,words)),
          Words.columns(bits,Laws.select(column,limit,words)),select_later(column,limit,bits,words)))

def first_step(allowed: Bool,+byte: Upper.Byte,+options: +List<Upper.Byte>,+active: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +tail: +List<Upper.Stage>,+cursor: Upper.Cursor,+query: Raw.Query) ->
  {Words.enumerate(Con{Upper.Stage{active,shapes},tail},List.filter.put(Upper.Byte,byte,options,allowed),cursor,query) ==
    List.append(&2,Words.Layout(),
      Words.open_branch(Bool.or(Bool.not(allowed),Frontier.possible(Upper.window(cursor,byte),shapes)),
        _ => Words.prefix(byte,Words.enumerate(tail,Upper.head_options(tail),Upper.join(cursor,byte),query))),
      Words.enumerate(Con{Upper.Stage{active,shapes},tail},options,cursor,query)) : +List<Words.Layout()>}:
  match allowed:
    case False{}: {==}
    case True{}: {==}

def options_stages(column: Nat,+limit: Nat,schedule: +List<Upper.Stage>) ->
  {Laws.options(column,limit,Upper.head_options(schedule)) == Upper.head_options(Laws.stages(column,limit,schedule)) : +List<Upper.Byte>}:
  match column schedule:
    case 0n Nil{}: {==}
    case 1n+_ Nil{}: {==}
    case 0n Con{Upper.Stage{_,_},_}: {==}
    case 1n+_ Con{Upper.Stage{_,_},_}: {==}

def Laws.codec_roof_range_upper_words(column,limit,schedule,active,cursor,query):
  match column schedule active:
    case 0n Nil{} _: finish(0n,limit,Words.accepts(query,cursor))
    case 1n+k Nil{} _: finish(1n+k,limit,Words.accepts(query,cursor))
    case 0n Con{Upper.Stage{_,_},_} Nil{}: {==}
    case 1n+_ Con{Upper.Stage{_,_},_} Nil{}: {==}
    case 0n Con{Upper.Stage{+choices,+shapes},+tail} Con{Upper.Byte{+bits,+holes,+cells},+rest}:
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      +source : +List<Upper.Stage> = Con{Upper.Stage{choices,shapes},tail}
      +narrow : +List<Upper.Stage> = Con{Upper.Stage{Range.below(limit,choices),shapes},tail}
      +blocked = Frontier.possible(Upper.window(cursor,head),shapes)
      +next = Upper.join(cursor,head)
      +children = Words.enumerate(tail,Upper.head_options(tail),next,query)
      +branch = Words.open_branch(blocked,_ => Words.columns(bits,children))
      +siblings = Words.enumerate(source,rest,cursor,query)
      +first = Words.open_branch(Bool.or(Bool.not(Range.accepts(limit,head)),blocked),_ => Words.columns(bits,children))
      +later = Words.enumerate(narrow,Range.below(limit,rest),cursor,query)
      +separate = List.append(&2,Words.Layout(),Laws.select(0n,limit,branch),Laws.select(0n,limit,siblings))
      Equal.trans(+List<Words.Layout()>,Words.enumerate(narrow,Range.below(limit,Con{head,rest}),cursor,query),
        List.append(&2,Words.Layout(),first,later),Laws.select(0n,limit,List.append(&2,Words.Layout(),branch,siblings)),
        first_step(Range.accepts(limit,head),head,Range.below(limit,rest),Range.below(limit,choices),shapes,tail,cursor,query),
        Equal.trans(+List<Words.Layout()>,List.append(&2,Words.Layout(),first,later),separate,Laws.select(0n,limit,List.append(&2,Words.Layout(),branch,siblings)),
          append_same(first,later,Laws.select(0n,limit,branch),Laws.select(0n,limit,siblings),
            first_branch(blocked,limit,bits,children),Laws.codec_roof_range_upper_words(0n,limit,source,rest,cursor,query)),
          Equal.sym(+List<Words.Layout()>,Laws.select(0n,limit,List.append(&2,Words.Layout(),branch,siblings)),separate,select_append(0n,limit,branch,siblings))))
    case 1n++k Con{Upper.Stage{+choices,+shapes},+tail} Con{Upper.Byte{+bits,+holes,+cells},+rest}:
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      +source : +List<Upper.Stage> = Con{Upper.Stage{choices,shapes},tail}
      +narrow = Laws.stages(k,limit,tail)
      +blocked = Frontier.possible(Upper.window(cursor,head),shapes)
      +next = Upper.join(cursor,head)
      +active = Upper.head_options(tail)
      +children = Words.enumerate(tail,active,next,query)
      +restricted = Words.enumerate(narrow,Upper.head_options(narrow),next,query)
      +branch = Words.open_branch(blocked,_ => Words.columns(bits,children))
      +siblings = Words.enumerate(source,rest,cursor,query)
      +first = Words.open_branch(blocked,_ => Words.columns(bits,restricted))
      +later = Words.enumerate(Con{Upper.Stage{choices,shapes},narrow},rest,cursor,query)
      +separate = List.append(&2,Words.Layout(),Laws.select(1n+k,limit,branch),Laws.select(1n+k,limit,siblings))
      Equal.trans(+List<Words.Layout()>,List.append(&2,Words.Layout(),first,later),separate,Laws.select(1n+k,limit,List.append(&2,Words.Layout(),branch,siblings)),
        append_same(first,later,Laws.select(1n+k,limit,branch),Laws.select(1n+k,limit,siblings),
          later_branch(blocked,k,limit,bits,children,restricted,
            Equal.trans(+List<Words.Layout()>,restricted,Words.enumerate(narrow,Laws.options(k,limit,active),next,query),Laws.select(k,limit,children),
              Equal.cong(+List<Upper.Byte>,+List<Words.Layout()>,option => Words.enumerate(narrow,option,next,query),
                Upper.head_options(narrow),Laws.options(k,limit,active),
                Equal.sym(+List<Upper.Byte>,Laws.options(k,limit,active),Upper.head_options(narrow),options_stages(k,limit,tail))),
              Laws.codec_roof_range_upper_words(k,limit,tail,active,next,query))),
          Laws.codec_roof_range_upper_words(1n+k,limit,source,rest,cursor,query)),
        Equal.sym(+List<Words.Layout()>,Laws.select(1n+k,limit,List.append(&2,Words.Layout(),branch,siblings)),separate,select_append(1n+k,limit,branch,siblings)))

def Laws.codec_roof_range_scheduled_words(column,limit,choices,plans,cursor,query):
  +before = Upper.stages(choices,plans)
  +after = Laws.stages(column,limit,before)
  +live = Upper.stages(Range.narrow(column,limit,choices),plans)
  +option = Laws.options(column,limit,Upper.head_options(before))
  +chosen = Laws.select(column,limit,Laws.layouts(before,cursor,query))
  Equal.trans(+List<Words.Layout()>,Laws.layouts(live,cursor,query),Laws.layouts(after,cursor,query),chosen,
    Equal.cong(+List<Upper.Stage>,+List<Words.Layout()>,stages => Laws.layouts(stages,cursor,query),live,after,
      Laws.codec_roof_range_compiled_stages(column,limit,choices,plans)),
    Equal.trans(+List<Words.Layout()>,Laws.layouts(after,cursor,query),Words.enumerate(after,option,cursor,query),chosen,
      Equal.cong(+List<Upper.Byte>,+List<Words.Layout()>,active => Words.enumerate(after,active,cursor,query),
        Upper.head_options(after),option,
        Equal.sym(+List<Upper.Byte>,option,Upper.head_options(after),options_stages(column,limit,before))),
      Laws.codec_roof_range_upper_words(column,limit,before,Upper.head_options(before),cursor,query)))
