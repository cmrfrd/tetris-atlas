import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Query
import ./Equality.bend as Eq
import ./CodecRoofLayout.bend as Layout
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofUpperOptions.bend as OptionProof
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperWords.bend as WordProof
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofUpperMembershipLaws.bend as Laws

def count_append(+layout: Words.Layout(),+a: +List<Words.Layout()>,+b: +List<Words.Layout()>) ->
  {Laws.copies(layout,List.append(&2,Words.Layout(),a,b)) == Nat.add(Laws.copies(layout,a),Laws.copies(layout,b)) : Nat}:
  match a:
    case Nil{}: {==}
    case Con{+first,+tail}:
      +hit = Bool.pick(Nat,Laws.same_word(layout,first),1n,0n)
      +rest = Laws.copies(layout,tail)
      +more = Laws.copies(layout,b)
      Equal.trans(Nat,Nat.add(hit,Laws.copies(layout,List.append(&2,Words.Layout(),tail,b))),Nat.add(hit,Nat.add(rest,more)),Nat.add(Nat.add(hit,rest),more),
        Equal.cong(Nat,Nat,n => Nat.add(hit,n),Laws.copies(layout,List.append(&2,Words.Layout(),tail,b)),Nat.add(rest,more),count_append(layout,tail,b)),
        Equal.sym(Nat,Nat.add(Nat.add(hit,rest),more),Nat.add(hit,Nat.add(rest,more)),A.add_assoc(hit,rest,more)))

def zero_pick(gate: Bool) -> {Bool.pick(Nat,gate,0n,0n) == 0n : Nat}:
  match gate:
    case False{}: {==}
    case True{}: {==}

def guarded_sum(gate: Bool,+a: Nat,+b: Nat) ->
  {Nat.add(Bool.pick(Nat,gate,a,0n),Bool.pick(Nat,gate,b,0n)) == Bool.pick(Nat,gate,Nat.add(a,b),0n) : Nat}:
  match gate:
    case False{}: {==}
    case True{}: {==}

def guarded_bit(gate: Bool,+same: Bool) ->
  {Bool.pick(Nat,Bool.and(gate,same),1n,0n) == Bool.pick(Nat,gate,Bool.pick(Nat,same,1n,0n),0n) : Nat}:
  match gate:
    case False{}: {==}
    case True{}: {==}

def columns_count(+wanted: U32,+rest: Words.Layout(),+head: U32,+layouts: +List<Words.Layout()>) ->
  {Laws.copies(Con{wanted,rest},Words.columns(head,layouts)) ==
    Bool.pick(Nat,Nat.is_eq(U32.to_nat(wanted),U32.to_nat(head)),Laws.copies(rest,layouts),0n) : Nat}:
  match layouts:
    case Nil{}: Equal.sym(Nat,Bool.pick(Nat,Nat.is_eq(U32.to_nat(wanted),U32.to_nat(head)),0n,0n),0n,
      zero_pick(Nat.is_eq(U32.to_nat(wanted),U32.to_nat(head))))
    case Con{+layout,+tail}:
      +eq = Nat.is_eq(U32.to_nat(wanted),U32.to_nat(head))
      +same = Laws.same_word(rest,layout)
      +one = Bool.pick(Nat,same,1n,0n)
      +others = Laws.copies(rest,tail)
      +actual = Laws.copies(Con{wanted,rest},Words.columns(head,tail))
      +first = Bool.pick(Nat,Bool.and(eq,same),1n,0n)
      +a = Bool.pick(Nat,eq,one,0n)
      +b = Bool.pick(Nat,eq,others,0n)
      Equal.trans(Nat,Nat.add(first,actual),Nat.add(a,b),Bool.pick(Nat,eq,Nat.add(one,others),0n),
        Query.sum_exact(first,actual,a,b,guarded_bit(eq,same),columns_count(wanted,rest,head,tail)),guarded_sum(eq,one,others))

def no_empty(+head: U32,layouts: +List<Words.Layout()>) -> {Laws.copies([],Words.columns(head,layouts)) == 0n : Nat}:
  match layouts:
    case Nil{}: {==}
    case Con{_,tail}: no_empty(head,tail)

def no_empty_branch(blocked: Bool,byte: Upper.Byte,descend: Unit -> +List<Words.Layout()>) ->
  {Laws.copies([],Words.open_branch(blocked,_ => Words.prefix(byte,descend(Unit{})))) == 0n : Nat}:
  match blocked byte:
    case True{} _: {==}
    case False{} Upper.Byte{bits,_,_}: no_empty(bits,descend(Unit{}))

def no_empty_layout(+stage: Upper.Stage,+tail: +List<Upper.Stage>,choices: +List<Upper.Byte>,+cursor: Upper.Cursor,+query: Raw.Query) ->
  {Laws.copies([],Words.enumerate(Con{stage,tail},choices,cursor,query)) == 0n : Nat}:
  match stage choices:
    case _ Nil{}: {==}
    case Upper.Stage{+all,+shapes} Con{+head,+rest}:
      +steps : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      +after = Upper.join(cursor,head)
      +blocked = Frontier.possible(Upper.window(cursor,head),shapes)
      +a = Words.open_branch(blocked,_ => Words.prefix(head,Words.enumerate(tail,Upper.head_options(tail),after,query)))
      +b = Words.enumerate(steps,rest,cursor,query)
      +p = Laws.copies([],a)
      +q = Laws.copies([],b)
      Equal.trans(Nat,Laws.copies([],List.append(&2,Words.Layout(),a,b)),Nat.add(p,q),0n,count_append([],a,b),
        Query.sum_exact(p,q,0n,0n,no_empty_branch(blocked,head,_ => Words.enumerate(tail,Upper.head_options(tail),after,query)),
          no_empty_layout(Upper.Stage{all,shapes},tail,rest,cursor,query)))

def test_blocked(same: Bool,-amount: Unit -> Nat) -> {0n == Laws.test(same,True{},amount) : Nat}:
  match same:
    case False{}: {==}
    case True{}: {==}

def test_open(same: Bool,+before: Nat,-amount: Unit -> Nat,exact: {before == amount(Unit{}) : Nat}) ->
  {Bool.pick(Nat,same,before,0n) == Laws.test(same,False{},amount) : Nat}:
  match same:
    case False{}: {==}
    case True{}: exact

def leaf_no(pass: Bool,+first: U32,+rest: Words.Layout()) ->
  {Laws.copies(Con{first,rest},Words.finish(pass)) == 0n : Nat}:
  match pass:
    case False{}: {==}
    case True{}: {==}

def leaf_empty(pass: Bool) -> {Laws.copies([],Words.finish(pass)) == Bool.pick(Nat,pass,1n,0n) : Nat}:
  match pass:
    case False{}: {==}
    case True{}: {==}

def leaf_yes(query: Raw.Query,+cursor: Upper.Cursor) -> {Laws.copies([],Words.finish(Words.accepts(query,cursor))) == Raw.leaf(query,cursor) : Nat}:
  match query:
    case Raw.Query{depth,read,cap,border}:
      leaf_empty(Words.accepts(Raw.Query{depth,read,cap,border},cursor))

def branch_count(blocked: Bool,+byte: Upper.Byte,+wanted: U32,+rest: Words.Layout(),child: Unit -> +List<Words.Layout()>,
  -amount: Unit -> Nat,proof: Unit -> {Laws.copies(rest,child(Unit{})) == amount(Unit{}) : Nat}) ->
  {Laws.copies(Con{wanted,rest},Words.open_branch(blocked,_ => Words.prefix(byte,child(Unit{})))) ==
    Laws.test(Nat.is_eq(U32.to_nat(wanted),Laws.code(byte)),blocked,amount) : Nat}:
  match blocked byte:
    case True{} Upper.Byte{+bits,_,_}: test_blocked(Nat.is_eq(U32.to_nat(wanted),U32.to_nat(bits)),amount)
    case False{} Upper.Byte{+bits,_,_}:
      +matches = Nat.is_eq(U32.to_nat(wanted),U32.to_nat(bits))
      +words = child(Unit{})
      +current = Laws.copies(rest,words)
      Equal.trans(Nat,Laws.copies(Con{wanted,rest},Words.columns(bits,words)),Bool.pick(Nat,matches,current,0n),
        Laws.test(matches,False{},amount),columns_count(wanted,rest,bits,words),
        test_open(matches,current,amount,proof(Unit{})))

def Laws.codec_roof_upper_word_occurrences(stages,choices,cursor,query,layout):
  match stages choices layout:
    case Nil{} _ Nil{}: leaf_yes(query,cursor)
    case Nil{} _ Con{first,rest}: leaf_no(Words.accepts(query,cursor),first,rest)
    case Con{stage,tail} _ Nil{}: no_empty_layout(stage,tail,choices,cursor,query)
    case Con{_,_} Nil{} Con{_,_}: {==}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+byte,+more} Con{+wanted,+rest}:
      +same : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      +target : Words.Layout() = Con{wanted,rest}
      +next = Upper.join(cursor,byte)
      +opts = Upper.head_options(tail)
      +blocked = Frontier.possible(Upper.window(cursor,byte),shapes)
      +eq = Nat.is_eq(U32.to_nat(wanted),Laws.code(byte))
      +a = Words.open_branch(blocked,_ => Words.prefix(byte,Words.enumerate(tail,opts,next,query)))
      +b = Words.enumerate(same,more,cursor,query)
      +left = Laws.copies(target,a)
      +right = Laws.copies(target,b)
      +head = Laws.test(eq,blocked,_ => Laws.tally(tail,opts,next,query,rest))
      +r = Laws.tally(same,more,cursor,query,target)
      Equal.trans(Nat,Laws.copies(target,List.append(&2,Words.Layout(),a,b)),Nat.add(left,right),Nat.add(head,r),
        count_append(target,a,b),Query.sum_exact(left,right,head,r,
          branch_count(blocked,byte,wanted,rest,_ => Words.enumerate(tail,opts,next,query),_ => Laws.tally(tail,opts,next,query,rest),
            _ => Laws.codec_roof_upper_word_occurrences(tail,opts,next,query,rest)),
          Laws.codec_roof_upper_word_occurrences(same,more,cursor,query,target)))

def test_miss_case(same: Bool,blocked: Bool,-child: Unit -> Nat,+rest: Nat,+tail_copies: Nat,
  absent: {Nat.add(Bool.pick(Nat,same,1n,0n),tail_copies) == 0n : Nat},
  beyond: {tail_copies == 0n : Nat} -> {rest == 0n : Nat}) ->
  {Nat.add(Laws.test(same,blocked,child),rest) == 0n : Nat}:
  match same:
    case False{}: beyond(absent)
    case True{}:
      +contradiction = Equal.cong(Nat,Bool,q => Nat.is_lt(0n,q),1n+tail_copies,0n,absent)
      Empty.absurd({Nat.add(Laws.test(True{},blocked,child),rest) == 0n : Nat},
        A.false_true(Equal.sym(Bool,True{},False{},contradiction)))

def no_code_step(+all: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+tail: +List<Upper.Stage>,byte: Upper.Byte,+more: +List<Upper.Byte>,
  +cursor: Upper.Cursor,+query: Raw.Query,+wanted: U32,+rest: Words.Layout(),
  absent: {Options.copies(U32.to_nat(wanted),Con{byte,more}) == 0n : Nat},
  beyond: {Options.copies(U32.to_nat(wanted),more) == 0n : Nat} ->
    {Laws.tally(Con{Upper.Stage{all,shapes},tail},more,cursor,query,Con{wanted,rest}) == 0n : Nat}) ->
  {Laws.tally(Con{Upper.Stage{all,shapes},tail},Con{byte,more},cursor,query,Con{wanted,rest}) == 0n : Nat}:
  match byte:
    case Upper.Byte{+bits,+holes,+cells}:
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      test_miss_case(Nat.is_eq(U32.to_nat(wanted),U32.to_nat(bits)),Frontier.possible(Upper.window(cursor,head),shapes),
        _ => Laws.tally(tail,Upper.head_options(tail),Upper.join(cursor,head),query,rest),
        Laws.tally(Con{Upper.Stage{all,shapes},tail},more,cursor,query,Con{wanted,rest}),Options.copies(U32.to_nat(wanted),more),absent,beyond)

def tally_no_code(+stage: Upper.Stage,+tail: +List<Upper.Stage>,choices: +List<Upper.Byte>,+cursor: Upper.Cursor,+query: Raw.Query,
  +wanted: U32,+rest: Words.Layout(),
  absent: {Options.copies(U32.to_nat(wanted),choices) == 0n : Nat}) ->
  {Laws.tally(Con{stage,tail},choices,cursor,query,Con{wanted,rest}) == 0n : Nat}:
  match stage choices:
    case _ Nil{}: {==}
    case Upper.Stage{+all,+shapes} Con{+byte,+more}:
      no_code_step(all,shapes,tail,byte,more,cursor,query,wanted,rest,absent,
        none => tally_no_code(Upper.Stage{all,shapes},tail,more,cursor,query,wanted,rest,none))

def at_most_zero(n: Nat,within: {Nat.is_le(n,0n) == True{} : Bool}) -> {n == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: Empty.absurd({1n+k == 0n : Nat},A.false_true(within))

def pick_branch(blocked: Bool,-count: Unit -> Nat,-accept: Unit -> Bool,
  same: {count(Unit{}) == Bool.pick(Nat,accept(Unit{}),1n,0n) : Nat}) ->
  {Laws.test(True{},blocked,count) == Bool.pick(Nat,Laws.branch(blocked,accept),1n,0n) : Nat}:
  match blocked:
    case False{}: same
    case True{}: {==}

def single_step(same: Bool,+blocked: Bool,child_count: Unit -> Nat,child_replay: Unit -> Bool,
  +tail_count: Nat,+tail_replay: Bool,+tail_copies: Nat,
  bound: {Nat.is_le(Nat.add(Bool.pick(Nat,same,1n,0n),tail_copies),1n) == True{} : Bool},
  first: {child_count(Unit{}) == Bool.pick(Nat,child_replay(Unit{}),1n,0n) : Nat},
  zero: {tail_copies == 0n : Nat} -> {tail_count == 0n : Nat},
  next: {Nat.is_le(tail_copies,1n) == True{} : Bool} -> {tail_count == Bool.pick(Nat,tail_replay,1n,0n) : Nat}) ->
  {Nat.add(Laws.test(same,blocked,child_count),tail_count) ==
    Bool.pick(Nat,Laws.pick(same,_ => Laws.branch(blocked,child_replay),_ => tail_replay),1n,0n) : Nat}:
  match same:
    case False{}: next(bound)
    case True{}:
      +head = Laws.test(True{},blocked,child_count)
      +done = Bool.pick(Nat,Laws.branch(blocked,child_replay),1n,0n)
      Equal.trans(Nat,Nat.add(head,tail_count),Nat.add(done,0n),done,
        Query.sum_exact(head,tail_count,done,0n,pick_branch(blocked,child_count,child_replay,first),zero(at_most_zero(tail_copies,bound))),
        A.add_zero(done))

def step_replay(+all: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+tail: +List<Upper.Stage>,byte: Upper.Byte,+more: +List<Upper.Byte>,
  +cursor: Upper.Cursor,+query: Raw.Query,+wanted: U32,+rest: Words.Layout(),
  unique: Laws.Unique(Con{Upper.Stage{all,shapes},tail},Con{byte,more},Con{wanted,rest}),
  here: Laws.Unique(tail,Upper.head_options(tail),rest) ->
    {Laws.tally(tail,Upper.head_options(tail),Upper.join(cursor,byte),query,rest) ==
      Bool.pick(Nat,Laws.replay(tail,Upper.head_options(tail),Upper.join(cursor,byte),query,rest),1n,0n) : Nat},
  later: Laws.Unique(Con{Upper.Stage{all,shapes},tail},more,Con{wanted,rest}) ->
    {Laws.tally(Con{Upper.Stage{all,shapes},tail},more,cursor,query,Con{wanted,rest}) ==
      Bool.pick(Nat,Laws.replay(Con{Upper.Stage{all,shapes},tail},more,cursor,query,Con{wanted,rest}),1n,0n) : Nat}) ->
  {Laws.tally(Con{Upper.Stage{all,shapes},tail},Con{byte,more},cursor,query,Con{wanted,rest}) ==
    Bool.pick(Nat,Laws.replay(Con{Upper.Stage{all,shapes},tail},Con{byte,more},cursor,query,Con{wanted,rest}),1n,0n) : Nat}:
  match byte:
    case Upper.Byte{+bits,+holes,+cells}:
      (bound,+tail_unique) = unique
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      +stage : Upper.Stage = Upper.Stage{all,shapes}
      +target : Words.Layout() = Con{wanted,rest}
      +start = Upper.join(cursor,head)
      +next = Upper.head_options(tail)
      single_step(Nat.is_eq(U32.to_nat(wanted),U32.to_nat(bits)),Frontier.possible(Upper.window(cursor,head),shapes),
        _ => Laws.tally(tail,next,start,query,rest),_ => Laws.replay(tail,next,start,query,rest),
        Laws.tally(Con{stage,tail},more,cursor,query,target),Laws.replay(Con{stage,tail},more,cursor,query,target),
        Options.copies(U32.to_nat(wanted),more),bound,here(tail_unique),
        none => tally_no_code(stage,tail,more,cursor,query,wanted,rest,none),
        fits => later((fits,tail_unique)))

def at_leaf(query: Raw.Query,+cursor: Upper.Cursor) -> {Raw.leaf(query,cursor) == Bool.pick(Nat,Words.accepts(query,cursor),1n,0n) : Nat}:
  match query:
    case Raw.Query{_,_,_,_}: {==}

def single_replay(+stages: +List<Upper.Stage>,+choices: +List<Upper.Byte>,+cursor: Upper.Cursor,+query: Raw.Query,+layout: Words.Layout(),
  unique: Laws.Unique(stages,choices,layout)) ->
  {Laws.tally(stages,choices,cursor,query,layout) == Bool.pick(Nat,Laws.replay(stages,choices,cursor,query,layout),1n,0n) : Nat}:
  match stages choices layout:
    case Nil{} _ Nil{}: at_leaf(query,cursor)
    case Nil{} _ Con{_,_}: {==}
    case Con{_,_} _ Nil{}: {==}
    case Con{_,_} Nil{} Con{_,_}: {==}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+byte,+more} Con{+wanted,+rest}:
      step_replay(all,shapes,tail,byte,more,cursor,query,wanted,rest,unique,
        proof => single_replay(tail,Upper.head_options(tail),Upper.join(cursor,byte),query,rest,proof),
        proof => single_replay(Con{Upper.Stage{all,shapes},tail},more,cursor,query,Con{wanted,rest},proof))

def Range(+floor: Nat,+code: Nat) -> Data:
  Either<&2,&2,{Nat.is_lt(code,floor) == True{} : Bool},Sigma<&2,&2,Nat,n => {Nat.add(floor,n) == code : Nat}>>

def lift_range(+floor: Nat,+code: Nat,range: Range(floor,code)) -> Range(1n+floor,1n+code):
  match range:
    case Inl{below}: Inl{below}
    case Inr{(+offset,exact)}:
      Inr{(offset,Equal.cong(Nat,Nat,n => 1n+n,Nat.add(floor,offset),code,exact))}

def range(floor: Nat,code: Nat) -> Range(floor,code):
  match floor code:
    case 0n n: Inr{(n,{==})}
    case 1n+k 0n: Inl{{==}}
    case 1n++k 1n++n: lift_range(k,n,range(k,n))

def limited_flag(flag: Bool) -> {Nat.is_le(Bool.pick(Nat,flag,1n,0n),1n) == True{} : Bool}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def unique_native(+code: Nat,+yes: U32,+no: U32,position: Range(16n,code)) ->
  {Nat.is_le(Options.copies(code,Upper.options(240n,yes,no)),1n) == True{} : Bool}:
  match position:
    case Inl{below}:
      +actual = Options.copies(code,Upper.options(240n,yes,no))
      +none = Options.codec_roof_upper_option_below_range(240n,code,yes,no,{==},below)
      A.le_left(0n,actual,1n,Equal.sym(Nat,actual,0n,none),{==})
    case Inr{(+offset,exact)}:
      +wanted : Nat = 16n+offset
      +cases = Upper.options(240n,yes,no)
      +actual = Options.copies(code,cases)
      +candidate = Options.copies(wanted,cases)
      +selected = Options.selected(240n,offset,yes,no)
      +gap = Bool.and(Nat.is_lt(offset,240n),Upper.matches(U32.from_nat(wanted),yes,no))
      +known = Equal.trans(Nat,selected,candidate,actual,
        Equal.sym(Nat,candidate,selected,Options.codec_roof_upper_option_copies(240n,offset,yes,no,{==})),
        Equal.cong(Nat,Nat,n => Options.copies(n,cases),wanted,code,exact))
      A.le_left(selected,actual,1n,known,limited_flag(gap))

def scheduled_unique(fixed: +List<Count.Fixed>,plans: +List<+List<Game.Shape>>,layout: Words.Layout()) ->
  Laws.Unique(Upper.stages(Upper.columns(fixed),plans),Upper.head_options(Upper.stages(Upper.columns(fixed),plans)),layout):
  match fixed plans layout:
    case Nil{} _ _: Unit{}
    case Con{Count.Fixed{_,_},_} Nil{} _: Unit{}
    case Con{Count.Fixed{_,_},_} Con{_,_} Nil{}: Unit{}
    case Con{Count.Fixed{ones,zeros},rest} Con{_,tail} Con{first,later}:
      +code = U32.to_nat(first)
      (unique_native(code,U32.shrn(ones,12n),U32.shrn(zeros,12n),range(16n,code)),scheduled_unique(rest,tail,later))

def Laws.codec_roof_prefix_upper_word_once(prefix,cap,read,plan,layout):
  match plan:
    case Frontier.Plan{+layers,+border}:
      +fixed = Upper.masks(10n,prefix)
      +stages = Upper.stages(Upper.columns(fixed),layers)
      +query = Words.prefix_query(cap,read,Frontier.Plan{layers,border})
      +cursor = Upper.initial()
      +choices = Upper.head_options(stages)
      Equal.trans(Nat,Laws.copies(layout,Words.enumerate(stages,choices,cursor,query)),Laws.tally(stages,choices,cursor,query,layout),
        Bool.pick(Nat,Laws.replay(stages,choices,cursor,query,layout),1n,0n),
        Laws.codec_roof_upper_word_occurrences(stages,choices,cursor,query,layout),
        single_replay(stages,choices,cursor,query,layout,scheduled_unique(fixed,layers,layout)))

def Laws.codec_roof_upper_word_equality_sound(left,right,observed):
  match left right:
    case Nil{} Nil{}: {==}
    case Nil{} Con{head,tail}:
      Empty.absurd({[] == Con{head,tail} : Words.Layout()},A.false_true(observed))
    case Con{head,tail} Nil{}:
      Empty.absurd({Con{head,tail} == [] : Words.Layout()},A.false_true(observed))
    case Con{+a,+rest} Con{+b,+tail}:
      +eq = Nat.is_eq(U32.to_nat(a),U32.to_nat(b))
      +same = Laws.same_word(rest,tail)
      +actual = Layout.native_value_injective(a,b,OptionProof.nat_equal(U32.to_nat(a),U32.to_nat(b),Eq.and_left(eq,same,observed)))
      Equal.trans(Words.Layout(),Con{a,rest},Con{b,rest},Con{b,tail},
        Equal.cong(U32,Words.Layout(),v => Con{v,rest},a,b,actual),
        Equal.cong(Words.Layout(),Words.Layout(),v => Con{b,v},rest,tail,
          Laws.codec_roof_upper_word_equality_sound(rest,tail,Eq.and_right(eq,same,observed))))

def Laws.codec_roof_upper_word_equality_self(layout):
  match layout:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +eq = Nat.is_eq(U32.to_nat(head),U32.to_nat(head))
      +same = Laws.same_word(tail,tail)
      Equal.trans(Bool,Bool.and(eq,same),same,True{},
        Equal.cong(Bool,Bool,v => Bool.and(v,same),eq,True{},Layout.self_equal(U32.to_nat(head))),
        Laws.codec_roof_upper_word_equality_self(tail))
