import Base
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofUpperOptions.bend as OptionsProof
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofUpperLaws.bend as Cursor
import ./CodecRoofCorrectionRows.bend as TerminalProof
import ./CodecRoofCorrectionRowsLaws.bend as Terminal
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofMergeLaws.bend as Geometry
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as Address
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./WordEquality.bend as WordEq

import ./CodecRoofCorrectionCountLaws.bend as Laws

def fit_low(n: Nat,cut: Nat,+word: Word(n)) ->
  {Grid.fit(n,cut,Grid.fit(cut,n,word)) == Address.low(cut,n,word) : Word(n)}:
  match n cut word:
    case 0n 0n WNil{}: {==}
    case 0n 1n+_ WNil{}: {==}
    case 1n+n 0n _:
      {==}
    case 1n++n 1n++k WCon{+head,+tail}:
      Equal.cong(Word(n),Word(1n+n),more => WCon{head,more},
        Grid.fit(n,k,Grid.fit(k,n,tail)),Address.low(k,n,tail),fit_low(n,k,tail))

def raw_bits(bits: U32) -> Word(32n):
  U32{word} = bits
  word

def preserves(+depth: Nat,bits: U32,fit: {Nat.is_lt(U32.to_nat(bits),Bits.word_range(depth)) == True{} : Bool}) ->
  {U32{Grid.fit(32n,depth,Grid.fit(depth,32n,raw_bits(bits)))} == bits : U32}:
  match bits:
    case U32{+word}:
      WordEq.u32(Grid.fit(32n,depth,Grid.fit(depth,32n,word)),word,
        Equal.trans(Word(32n),Grid.fit(32n,depth,Grid.fit(depth,32n,word)),Address.low(depth,32n,word),word,
          fit_low(32n,depth,word),Address.keeps_word(depth,32n,word,fit)))

def InBand(+depth: Nat,columns: +List<U32>) -> Data:
  match columns:
    case Nil{}: Unit
    case Con{head,tail}: Sigma<&2,&2,{Nat.is_lt(U32.to_nat(head),Bits.word_range(depth)) == True{} : Bool},_ => InBand(depth,tail)>

def exact_columns(+depth: Nat,columns: +List<U32>,fit: InBand(depth,columns)) ->
  {Grid.native_columns(List.length(&2,U32,columns),depth,Grid.low_columns(depth,columns)) == columns : +List<U32>}:
  match columns:
    case Nil{}: {==}
    case Con{U32{+word},+tail}:
      (head,rest) = fit
      +from : U32 = U32{Grid.fit(32n,depth,Grid.fit(depth,32n,word))}
      +to : U32 = U32{word}
      +built = Grid.native_columns(List.length(&2,U32,tail),depth,Grid.low_columns(depth,tail))
      Equal.trans(+List<U32>,Con{from,built},Con{to,built},Con{to,tail},
        Equal.cong(U32,+List<U32>,bit => Con{bit,built},from,to,preserves(depth,to,head)),
        Equal.cong(+List<U32>,+List<U32>,more => Con{to,more},built,tail,exact_columns(depth,tail,rest)))

def packed_terminal(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,word: +List<Upper.Byte>,
  +fits: InBand(8n,Upper.codes(word))) ->
  {Row.count(7n,0,0,Relaxed.record(Geometry.roof_only(Cursor.append_word(word,Upper.initial()),border),Upper.codes(word),
    Relaxed.weight(Relaxed.Query{model,cap,border},Cursor.append_word(word,Upper.initial())),[])) ==
    Bool.pick(Nat,Upper.terminal(Cursor.append_word(word,Upper.initial()),cap,border),
      Relaxed.weight(Relaxed.Query{model,cap,border},Cursor.append_word(word,Upper.initial())),0n) : Nat}:
  match word:
    case Nil{}: {==}
    case Con{Upper.Byte{+bits,+holes,+cells},+tail}:
      +bytes : +List<Upper.Byte> = Con{Upper.Byte{bits,holes,cells},tail}
      +layout = Upper.codes(bytes)
      +others = List.length(&2,U32,Upper.codes(tail))
      +packed = Grid.low_columns(8n,layout)
      +back = Grid.native_columns(1n+others,8n,packed)
      Terminal.codec_roof_corrected_terminal_weight(others,packed,bytes,cap,border,model,
        Equal.sym(+List<U32>,back,layout,exact_columns(8n,layout,fits)))

def keep_fit(passes: Bool,+bits: U32,+tail: +List<Upper.Byte>,
  fit: {Nat.is_lt(U32.to_nat(bits),Bits.word_range(8n)) == True{} : Bool},rest: InBand(8n,Upper.codes(tail))) ->
  InBand(8n,Upper.codes(Upper.keep_byte(passes,bits,tail))):
  match passes:
    case False{}: rest
    case True{}: (fit,rest)

def options_fit(left: Nat,+yes: U32,+no: U32,+bound: {Nat.is_le(left,240n) == True{} : Bool}) ->
  InBand(8n,Upper.codes(Upper.options(left,yes,no))):
  match left:
    case 0n: Unit{}
    case 1n++k:
      +bits = U32.from_nat(16n+k)
      +short = A.le_trans(k,1n+k,240n,A.le_step(k,k,A.le_refl(k)),bound)
      keep_fit(Upper.matches(bits,yes,no),bits,Upper.options(k,yes,no),
        A.le_lt(U32.to_nat(bits),255n,A.le_left(16n+k,U32.to_nat(bits),255n,
          Equal.sym(Nat,U32.to_nat(bits),16n+k,OptionsProof.pack_exact(k,bound)),A.add_left(16n,k,239n,bound))),
        options_fit(k,yes,no,short))

def StageFit(stages: +List<Upper.Stage>) -> Data:
  match stages:
    case Nil{}: Unit
    case Con{Upper.Stage{options,_},tail}:
      Sigma<&2,&2,InBand(8n,Upper.codes(options)),_ => StageFit(tail)>

def stage_fit(+fixed: +List<Count.Fixed>,plans: +List<+List<Game.Shape>>) ->
  StageFit(Upper.stages(Upper.columns(fixed),plans)):
  match fixed plans:
    case Nil{} _: Unit{}
    case Con{_,_} Nil{}: Unit{}
    case Con{Count.Fixed{yes,no},rest} Con{_,tail}:
      (options_fit(240n,U32.shrn(yes,12n),U32.shrn(no,12n),{==}),stage_fit(rest,tail))

def rest_fit(+stage: Upper.Stage,+tail: +List<Upper.Stage>,fit: StageFit(Con{stage,tail})) -> StageFit(tail):
  match stage:
    case Upper.Stage{_,_}:
      (_,rest) = fit
      rest

def first_fit(stages: +List<Upper.Stage>,fit: StageFit(stages)) ->
  InBand(8n,Upper.codes(Upper.head_options(stages))):
  match stages:
    case Nil{}: Unit{}
    case Con{Upper.Stage{_,_},_}:
      (head,_) = fit
      head

def reverse_fit(word: +List<Upper.Byte>,+suffix: +List<Upper.Byte>,fit: InBand(8n,Upper.codes(word)),known: InBand(8n,Upper.codes(suffix))) ->
  InBand(8n,Upper.codes(List.reverse.go(&2,Upper.Byte,word,suffix))):
  match word:
    case Nil{}: known
    case Con{Upper.Byte{+bits,+holes,+cells},tail}:
      (head,rest) = fit
      reverse_fit(tail,Con{Upper.Byte{bits,holes,cells},suffix},rest,(head,known))

def reverse_codes(word: +List<Upper.Byte>,+suffix: +List<Upper.Byte>) ->
  {Upper.codes(List.reverse.go(&2,Upper.Byte,word,suffix)) ==
    List.reverse.go(&2,U32,Upper.codes(word),Upper.codes(suffix)) : +List<U32>}:
  match word:
    case Nil{}: {==}
    case Con{Upper.Byte{+bits,+holes,+cells},tail}: reverse_codes(tail,Con{Upper.Byte{bits,holes,cells},suffix})

def replay(reverse: +List<Upper.Byte>) -> Upper.Cursor:
  match reverse:
    case Nil{}: Upper.initial()
    case Con{head,tail}: Upper.join(replay(tail),head)

def replay_result(+reverse: +List<Upper.Byte>,+after: +List<Upper.Byte>) -> Upper.Cursor:
  Cursor.append_word(List.reverse.go(&2,Upper.Byte,reverse,after),Upper.initial())

def replay_codes(reverse: +List<Upper.Byte>,+after: +List<Upper.Byte>) ->
  {replay_result(reverse,after) == Cursor.append_word(after,replay(reverse)) : Upper.Cursor}:
  match reverse:
    case Nil{}: {==}
    case Con{+head,+tail}: replay_codes(tail,Con{head,after})

def corrected_leaf(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+cursor: Upper.Cursor,+columns: +List<U32>) -> Nat:
  Row.count(7n,0,0,Relaxed.record(Geometry.roof_only(cursor,border),columns,
    Relaxed.weight(Relaxed.Query{model,cap,border},cursor),[]))

def leaf(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+trail: +List<Upper.Byte>,
  +prefix_fit: InBand(8n,Upper.codes(trail))) ->
  {corrected_leaf(model,cap,border,replay(trail),List.reverse(&2,U32,Upper.codes(trail))) ==
    Laws.weighted_leaf(model,cap,border,replay(trail)) : Nat}:
  +word = List.reverse(&2,Upper.Byte,trail)
  +cursor = replay(trail)
  +compared = Cursor.append_word(word,Upper.initial())
  +cols = List.reverse(&2,U32,Upper.codes(trail))
  +codes = Upper.codes(word)
  +term = corrected_leaf(model,cap,border,cursor,codes)
  +full = corrected_leaf(model,cap,border,compared,codes)
  +goal = Laws.weighted_leaf(model,cap,border,cursor)
  +rotated = Equal.trans(Upper.Cursor,compared,Cursor.append_word([],cursor),cursor,replay_codes(trail,[]),{==})
  Equal.trans(Nat,corrected_leaf(model,cap,border,cursor,cols),term,goal,
    Equal.cong(+List<U32>,Nat,columns => corrected_leaf(model,cap,border,cursor,columns),cols,codes,
      Equal.sym(+List<U32>,codes,cols,reverse_codes(trail,[]))),
    Equal.trans(Nat,term,full,goal,
      Equal.cong(Upper.Cursor,Nat,seen => corrected_leaf(model,cap,border,seen,codes),cursor,compared,
        Equal.sym(Upper.Cursor,compared,cursor,rotated)),
      Equal.trans(Nat,full,Laws.weighted_leaf(model,cap,border,compared),goal,
        packed_terminal(model,cap,border,word,reverse_fit(trail,[],prefix_fit,Unit{})),
        Equal.cong(Upper.Cursor,Nat,seen => Laws.weighted_leaf(model,cap,border,seen),compared,cursor,rotated))))

def record_count(passes: Bool,layout: +List<U32>,+amount: Nat,+prior: +List<Row.Entry>) ->
  {Row.count(7n,0,0,Relaxed.record(passes,layout,amount,prior)) ==
    Nat.add(Row.count(7n,0,0,Relaxed.record(passes,layout,amount,[])),Row.count(7n,0,0,prior)) : Nat}:
  match passes layout:
    case False{} _: {==}
    case True{} Nil{}: {==}
    case True{} Con{+head,+tail}:
      +weight = Row.contribution(7n,0,0,Row.Entry{head,tail,amount})
      Equal.cong(Nat,Nat,n => Nat.add(n,Row.count(7n,0,0,prior)),weight,Nat.add(weight,0n),Equal.sym(Nat,Nat.add(weight,0n),weight,A.add_zero(weight)))

def visit_weight(blocked: Bool,+weight: Nat,+rest: +List<Row.Entry>,-descend: +List<Row.Entry> -> +List<Row.Entry>,
  checked: {Row.count(7n,0,0,descend(rest)) == Nat.add(weight,Row.count(7n,0,0,rest)) : Nat}) ->
  {Row.count(7n,0,0,Relaxed.visit(blocked,rest,descend)) ==
    Nat.add(Raw.branch(blocked,_ => weight),Row.count(7n,0,0,rest)) : Nat}:
  match blocked:
    case True{}: {==}
    case False{}: checked

def visit_sum(+blocked: Bool,+left: Nat,+right: Nat,+siblings: +List<Row.Entry>,+prior: +List<Row.Entry>,
  -descend: +List<Row.Entry> -> +List<Row.Entry>,
  checked: {Row.count(7n,0,0,descend(siblings)) == Nat.add(left,Row.count(7n,0,0,siblings)) : Nat},
  suffix: {Row.count(7n,0,0,siblings) == Nat.add(right,Row.count(7n,0,0,prior)) : Nat}) ->
  {Row.count(7n,0,0,Relaxed.visit(blocked,siblings,descend)) ==
    Nat.add(Nat.add(Raw.branch(blocked,_ => left),right),Row.count(7n,0,0,prior)) : Nat}:
  +part = Raw.branch(blocked,_ => left)
  +tail = Row.count(7n,0,0,prior)
  +amount = Row.count(7n,0,0,siblings)
  Equal.trans(Nat,Row.count(7n,0,0,Relaxed.visit(blocked,siblings,descend)),Nat.add(part,amount),Nat.add(Nat.add(part,right),tail),
    visit_weight(blocked,left,siblings,descend,checked),
    Equal.trans(Nat,Nat.add(part,amount),Nat.add(part,Nat.add(right,tail)),Nat.add(Nat.add(part,right),tail),
      Equal.cong(Nat,Nat,Nat.add(part),amount,Nat.add(right,tail),suffix),
      Equal.sym(Nat,Nat.add(Nat.add(part,right),tail),Nat.add(part,Nat.add(right,tail)),A.add_assoc(part,right,tail))))

def sum_schedule(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stages: +List<Upper.Stage>,
  +options: +List<Upper.Byte>,+trail: +List<Upper.Byte>,+prior: +List<Row.Entry>,
  +stages_fit: StageFit(stages),+bytes_fit: InBand(8n,Upper.codes(options)),+trail_fit: InBand(8n,Upper.codes(trail))) ->
  {Row.count(7n,0,0,Relaxed.enumerate(stages,options,replay(trail),Upper.codes(trail),Relaxed.Query{model,cap,border},prior)) ==
    Nat.add(Laws.weighted(model,cap,border,stages,options,replay(trail)),Row.count(7n,0,0,prior)) : Nat}:
  match stages options:
    case Nil{} _:
      +cursor = replay(trail)
      +columns = List.reverse(&2,U32,Upper.codes(trail))
      +amount = Relaxed.weight(Relaxed.Query{model,cap,border},cursor)
      +open = Geometry.roof_only(cursor,border)
      +observed = Row.count(7n,0,0,Relaxed.record(open,columns,amount,prior))
      +first = corrected_leaf(model,cap,border,cursor,columns)
      +suffix = Row.count(7n,0,0,prior)
      Equal.trans(Nat,observed,Nat.add(first,suffix),Nat.add(Laws.weighted_leaf(model,cap,border,cursor),suffix),
        record_count(open,columns,amount,prior),
        Equal.cong(Nat,Nat,n => Nat.add(n,suffix),first,Laws.weighted_leaf(model,cap,border,cursor),leaf(model,cap,border,trail,trail_fit)))
    case Con{_,_} Nil{}: {==}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{Upper.Byte{+bits,+holes,+cells},+later}:
      (+head_fit,+later_fit) = bytes_fit
      +children_fit = rest_fit(Upper.Stage{all,shapes},tail,stages_fit)
      +byte : Upper.Byte = Upper.Byte{bits,holes,cells}
      +full : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      +path : +List<Upper.Byte> = Con{byte,trail}
      +children = Upper.head_options(tail)
      +cursor = replay(trail)
      +next = Upper.join(cursor,byte)
      +query : Relaxed.Query = Relaxed.Query{model,cap,border}
      +siblings = Relaxed.enumerate(full,later,cursor,Upper.codes(trail),query,prior)
      -descend : +List<Row.Entry> -> +List<Row.Entry> = rest => Relaxed.enumerate(tail,children,next,Upper.codes(path),query,rest)
      visit_sum(Frontier.possible(Upper.window(cursor,byte),shapes),
        Laws.weighted(model,cap,border,tail,children,next),Laws.weighted(model,cap,border,full,later,cursor),siblings,prior,descend,
        sum_schedule(model,cap,border,tail,children,path,siblings,children_fit,first_fit(tail,children_fit),(head_fit,trail_fit)),
        sum_schedule(model,cap,border,full,later,trail,prior,stages_fit,later_fit,trail_fit))

def initial_sum(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stages: +List<Upper.Stage>,+ready: StageFit(stages)) ->
  {Row.count(7n,0,0,Relaxed.from_stages(Relaxed.Query{model,cap,border},stages)) ==
    Laws.weighted(model,cap,border,stages,Upper.head_options(stages),Upper.initial()) : Nat}:
  +count = Laws.weighted(model,cap,border,stages,Upper.head_options(stages),Upper.initial())
  Equal.trans(Nat,Row.count(7n,0,0,Relaxed.from_stages(Relaxed.Query{model,cap,border},stages)),Nat.add(count,0n),count,
    sum_schedule(model,cap,border,stages,Upper.head_options(stages),[],[],ready,first_fit(stages,ready),Unit{}),A.add_zero(count))

def Laws.codec_roof_corrected_schedule_exact(model,cap,plan,fixed):
  match plan:
    case Frontier.Plan{+plans,+border}:
      initial_sum(model,cap,border,Upper.stages(Upper.columns(fixed),plans),stage_fit(fixed,plans))
