import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecArrayUpdate.bend as U
import ./CodecRoofTerminalMass.bend as Proof
import ./CodecRoofGroupMass.bend as GroupProof
import ./CodecRoofTerminalScore.bend as ScoreProof
import ./CodecRoofTerminalScoreLaws.bend as Score
import ./CodecRoofTerminalMassLaws.bend as Terminal
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofGroups.bend as Grouping
import ./CodecRoofGroupsLaws.bend as G
import ./CodecRoofTerminalChoiceMassLaws.bend as Laws

def total_adjust(~mass: Digits.Number -> Nat,+depth: Nat,+read: U32,-a: Nat,-b: Nat,-run: Merge.Metered,
  equal: {a == b : Nat},known: Terminal.NativeTotal(~mass,depth,read,a,run)) -> Terminal.NativeTotal(~mass,depth,read,b,run):
  %equal : Terminal.NativeTotal(~mass,depth,read,_,run)
  known

def add_zero(~mass: Digits.Number -> Nat,+depth: Nat,+read: U32,+amount: Nat,-run: Merge.Metered,
  known: Terminal.NativeTotal(~mass,depth,read,amount,run)) -> Terminal.NativeTotal(~mass,depth,read,Nat.add(amount,0n),run):
  total_adjust(~mass,depth,read,amount,Nat.add(amount,0n),run,Equal.sym(Nat,Nat.add(amount,0n),amount,A.add_zero(amount)),known)

def then_histogram(~mass: Digits.Number -> Nat,+depth: Nat,+read: U32,+initial: Nat,+head: Nat,+tail: Nat,
  -table: Array<Digits.Number>, step: Array<Digits.Number> -> Merge.Metered, -rest: Merge.Metered -> Merge.Metered,
  initial_ok: Terminal.HistogramTotal(~mass,depth,read,initial,table),view: U.Snapshot(Digits.Number,table),
  check_step: @start: Array<Digits.Number> -> Terminal.HistogramTotal(~mass,depth,read,initial,start) ->
    Terminal.NativeTotal(~mass,depth,read,Nat.add(initial,head),step(start)),
  check_rest: @next: Merge.Metered -> Terminal.NativeTotal(~mass,depth,read,Nat.add(initial,head),next) ->
    Terminal.NativeTotal(~mass,depth,read,Nat.add(Nat.add(initial,head),tail),rest(next))) ->
  Terminal.NativeTotal(~mass,depth,read,Nat.add(initial,Nat.add(head,tail)),rest(step(table))):
  (+tree,+same) = view
  %same : Terminal.NativeTotal(~mass,depth,read,Nat.add(initial,Nat.add(head,tail)),rest(step(_)))
  total_adjust(~mass,depth,read,Nat.add(Nat.add(initial,head),tail),Nat.add(initial,Nat.add(head,tail)),
    rest(step(U.build(Digits.Number,tree))),A.add_assoc(initial,head,tail),
    check_rest(step(U.build(Digits.Number,tree)),
      check_step(U.build(Digits.Number,tree),Proof.known_on_tree(~mass,depth,read,initial,table,tree,same,initial_ok))))

def count_byte(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: Laws.Pass,+cursor: Upper.Cursor,+column: U32,+byte: Upper.Byte,+bins: +List<Weights.Bin>,+fuel: Nat,+limit: Nat,+initial: Nat,
  table: Array<Digits.Number>,valid: Laws.Domain(pass),bin_bound: Bounds.HolesAtMost(limit,bins),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},small: G.Small(7n,byte),
  known: Terminal.HistogramTotal(~mass,Laws.depth(pass),Laws.index(pass),initial,table)) ->
  Terminal.NativeTotal(~mass,Laws.depth(pass),Laws.index(pass),Nat.add(initial,Laws.byte_amount(~mass,~project,pass,cursor,column,byte,bins)),
    Merge.advance(~join,~project,Laws.step(pass),cursor,column,byte,bins,fuel,Merge.Last{table})):
  Laws.Pass{+layout,+shapes,+cap,+border,+wanted,+odd,+read} = pass
  Upper.Byte{_,+cost,+cells} = byte
  (read_fit,index_exact) = valid
  +key = project(Upper.with_column(cursor,column,byte))
  +shifted = Weights.shift(bins,cost,Nat.is_eq(Nat.mod(cells,2n),1n),cap)
  +native = Terminal.native_amount(~mass,~project,Laws.step(pass),cursor,column,byte,bins,wanted,odd)
  +weighted = Laws.byte_amount(~mass,~project,pass,cursor,column,byte,bins)
  -run = Merge.advance(~join,~project,Laws.step(pass),cursor,column,byte,bins,fuel,Merge.Last{table})
  total_adjust(~mass,Laws.depth(pass),read,Nat.add(initial,native),Nat.add(initial,weighted),run,
    Equal.cong(Nat,Nat,n => Nat.add(initial,n),native,weighted,
      Equal.sym(Nat,weighted,native,Score.codec_roof_terminal_bin_observation(~mass,key,cap,border,wanted,odd,shifted))),
    Terminal.codec_roof_bounded_terminal_byte_total(~join,~mass,~project,~sum,layout,shapes,cap,border,cursor,column,byte,bins,fuel,limit,
      wanted,odd,read,initial,table,read_fit,index_exact,bin_bound,upper,small,known))

def count_bytes(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: Laws.Pass,+cursor: Upper.Cursor,+column: U32,+raw: +List<Upper.Byte>,+bins: +List<Weights.Bin>,+limit: Nat,+initial: Nat,run: Merge.Metered,
  +valid: Laws.Domain(pass),+bin_bound: Bounds.HolesAtMost(limit,bins),
  +upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},+small: G.BytesFit(7n,raw),
  known: Terminal.NativeTotal(~mass,Laws.depth(pass),Laws.index(pass),initial,run)) ->
  Terminal.NativeTotal(~mass,Laws.depth(pass),Laws.index(pass),Nat.add(initial,Laws.bytes_amount(~mass,~project,pass,cursor,column,raw,bins)),
    Merge.expand_bytes(~join,~project,raw,Laws.step(pass),cursor,column,bins,run)):
  match raw run:
    case _ Merge.Full{_,_}: Unit{}
    case _ Merge.FuelOut{_}: Unit{}
    case _ Merge.Running{_,Merge.More{_}}:
      Empty.absurd(Terminal.NativeTotal(~mass,Laws.depth(pass),Laws.index(pass),Nat.add(initial,Laws.bytes_amount(~mass,~project,pass,cursor,column,raw,bins)),
        Merge.expand_bytes(~join,~project,raw,Laws.step(pass),cursor,column,bins,run)),known)
    case Nil{} Merge.Running{0n,Merge.Last{_}}: add_zero(~mass,Laws.depth(pass),Laws.index(pass),initial,run,known)
    case Nil{} Merge.Running{1n+_,Merge.Last{_}}: add_zero(~mass,Laws.depth(pass),Laws.index(pass),initial,run,known)
    case Con{_,_} Merge.Running{0n,Merge.Last{_}}: Unit{}
    case Con{+byte,+rest} Merge.Running{1n++fuel,Merge.Last{table}}:
      (first,remaining) = small
      +head = Laws.byte_amount(~mass,~project,pass,cursor,column,byte,bins)
      +tail = Laws.bytes_amount(~mass,~project,pass,cursor,column,rest,bins)
      then_histogram(~mass,Laws.depth(pass),Laws.index(pass),initial,head,tail,table,
        start => Merge.advance(~join,~project,Laws.step(pass),cursor,column,byte,bins,fuel,Merge.Last{start}),
        next => Merge.expand_bytes(~join,~project,rest,Laws.step(pass),cursor,column,bins,next),
        known,U.snapshot(Digits.Number,table),
        start => good => count_byte(~join,~mass,~project,~sum,pass,cursor,column,byte,bins,fuel,limit,initial,start,valid,bin_bound,upper,first,good),
        next => good => count_bytes(~join,~mass,~project,~sum,pass,cursor,column,rest,bins,limit,Nat.add(initial,head),next,
          valid,bin_bound,upper,remaining,good))

def skip_count(~mass: Digits.Number -> Nat,fits: Bool,+depth: Nat,+read: U32,+fuel: Nat,+charge: Nat,+initial: Nat,
  table: Array<Digits.Number>,known: Terminal.HistogramTotal(~mass,depth,read,initial,table)) ->
  Terminal.NativeTotal(~mass,depth,read,Nat.add(initial,0n),Merge.skip(fits,fuel,charge,Merge.Last{table})):
  match fits:
    case True{}:
      add_zero(~mass,depth,read,initial,Merge.Running{Nat.sub(fuel,charge),Merge.Last{table}},known)
    case False{}: Unit{}

def count_choice(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  blocked: Bool,+pass: Laws.Pass,+cursor: Upper.Cursor,+column: U32,+charge: Nat,+raw: +List<Upper.Byte>,+bins: +List<Weights.Bin>,
  +limit: Nat,+fuel: Nat,+initial: Nat,table: Array<Digits.Number>,valid: Laws.Domain(pass),bin_bound: Bounds.HolesAtMost(limit,bins),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},small: G.BytesFit(7n,raw),
  known: Terminal.HistogramTotal(~mass,Laws.depth(pass),Laws.index(pass),initial,table)) ->
  Terminal.NativeTotal(~mass,Laws.depth(pass),Laws.index(pass),Nat.add(initial,Laws.amount_choice(~mass,~project,blocked,pass,cursor,column,raw,bins)),
    Merge.check_choice(~join,~project,blocked,Groups.Choice{column,charge,raw},Laws.step(pass),cursor,bins,fuel,Merge.Last{table})):
  match blocked:
    case True{}: skip_count(~mass,Nat.is_le(charge,fuel),Laws.depth(pass),Laws.index(pass),fuel,charge,initial,table,known)
    case False{}:
      count_bytes(~join,~mass,~project,~sum,pass,cursor,column,raw,bins,limit,initial,Merge.Running{fuel,Merge.Last{table}},
        valid,bin_bound,upper,small,known)

def Laws.codec_roof_terminal_grouped_choice_mass(join,mass,project,sum,pass,cursor,options,bins,limit,initial,run,valid,bin_bound,upper,small,known):
  match pass options run:
    case _ _ Merge.Full{_,_}: Unit{}
    case _ _ Merge.FuelOut{_}: Unit{}
    case _ _ Merge.Running{_,Merge.More{_}}:
      Empty.absurd(Terminal.NativeTotal(~mass,Laws.depth(pass),Laws.index(pass),Nat.add(initial,Laws.amount_groups(~mass,~project,pass,cursor,options,bins)),
        Merge.expand(~join,~project,options,Laws.step(pass),cursor,bins,run)),known)
    case _ Nil{} Merge.Running{_,Merge.Last{_}}:
      add_zero(~mass,Laws.depth(pass),Laws.index(pass),initial,run,known)
    case Laws.Pass{+layout,+shapes,+cap,+border,+wanted,+odd,+read} Con{Groups.Choice{+column,+charge,+raw},+rest} Merge.Running{+fuel,Merge.Last{table}}:
      (first,remaining) = small
      +blocked = Frontier.possible(Upper.with_window(cursor,column),shapes)
      +head = Laws.amount_choice(~mass,~project,blocked,pass,cursor,column,raw,bins)
      +tail = Laws.amount_groups(~mass,~project,pass,cursor,rest,bins)
      then_histogram(~mass,Laws.depth(pass),read,initial,head,tail,table,
        start => Merge.check_choice(~join,~project,blocked,Groups.Choice{column,charge,raw},Laws.step(pass),cursor,bins,fuel,Merge.Last{start}),
        next => Merge.expand(~join,~project,rest,Laws.step(pass),cursor,bins,next),
        known,U.snapshot(Digits.Number,table),
        start => good => count_choice(~join,~mass,~project,~sum,blocked,pass,cursor,column,charge,raw,bins,limit,fuel,initial,start,
          valid,bin_bound,upper,first,good),
        next => good => Laws.codec_roof_terminal_grouped_choice_mass(~join,~mass,~project,~sum,pass,cursor,rest,bins,limit,Nat.add(initial,head),next,
          valid,bin_bound,upper,remaining,good))
