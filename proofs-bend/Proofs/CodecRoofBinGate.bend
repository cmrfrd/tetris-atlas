import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofBinGateLaws.bend as Laws
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofLayout.bend as Layout
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofTraceRoll.bend as RollProof
import ./CodecRoofTraceRollLaws.bend as Roll
import ./CodecRoofUpperLaws.bend as Cursor
import ./CodecRoofUpperMembershipLaws.bend as Members
import ./CodecRoofUpperOptions.bend as OptionsProof
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperPhysicalBin.bend as PhysicalProof
import ./CodecRoofUpperPhysicalBinLaws.bend as Physical
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words
import ./ParityResidue.bend as Residue

def byte_bits(byte: Upper.Byte) -> U32:
  Upper.Byte{bits,_,_} = byte
  bits

def read_join(byte: Upper.Byte,cursor: Upper.Cursor) ->
  {Laws.read(Upper.join(cursor,byte)) == Laws.advance(byte_bits(byte),Laws.read(cursor)) : Laws.Masks}:
  match byte cursor:
    case Upper.Byte{_,_,_} Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_}: {==}

def transfer_read(+cursor: Upper.Cursor,+byte: Upper.Byte,+wanted: U32,+rest: Words.Layout(),
  +result: Maybe<&2,Upper.Cursor>,hit: {Nat.is_eq(U32.to_nat(wanted),Members.code(byte)) == True{} : Bool},
  proof: Laws.mask_match(result,Laws.scan(rest,Laws.read(Upper.join(cursor,byte))))) ->
  Laws.mask_match(result,Laws.scan(rest,Laws.advance(wanted,Laws.read(cursor)))):
  match byte:
    case Upper.Byte{+bits,+holes,+cells}:
      +actual : Upper.Byte = Upper.Byte{bits,holes,cells}
      +prior = Laws.read(cursor)
      +joined = Laws.read(Upper.join(cursor,actual))
      +from = Laws.advance(bits,prior)
      +to = Laws.advance(wanted,prior)
      +code = Layout.native_value_injective(wanted,bits,OptionsProof.nat_equal(U32.to_nat(wanted),U32.to_nat(bits),hit))
      +exact = Equal.trans(Laws.Masks,joined,from,to,read_join(actual,cursor),
        Equal.cong(U32,Laws.Masks,value => Laws.advance(value,prior),bits,wanted,Equal.sym(U32,wanted,bits,code)))
      %exact : Laws.mask_match(result,Laws.scan(rest,_))
      proof

def observe_open(blocked: Bool,+masks: Laws.Masks,-child: Unit -> Maybe<&2,Upper.Cursor>,
  valid: Unit -> Laws.mask_match(child(Unit{}),masks)) -> Laws.mask_match(Trace.open_after(blocked,child),masks):
  match blocked:
    case True{}: Unit{}
    case False{}: valid(Unit{})

def observe_choice(hit: Bool,+blocked: Bool,+cursor: Upper.Cursor,+byte: Upper.Byte,+wanted: U32,+rest: Words.Layout(),
  first: Unit -> Maybe<&2,Upper.Cursor>,-later: Unit -> Maybe<&2,Upper.Cursor>,
  code: {hit == True{} : Bool} -> {Nat.is_eq(U32.to_nat(wanted),Members.code(byte)) == True{} : Bool},
  left: Unit -> Laws.mask_match(first(Unit{}),Laws.scan(rest,Laws.read(Upper.join(cursor,byte)))),
  right: Unit -> Laws.mask_match(later(Unit{}),Laws.scan(Con{wanted,rest},Laws.read(cursor)))) ->
  Laws.mask_match(Trace.choose(hit,_ => Trace.open_after(blocked,first),later),Laws.scan(Con{wanted,rest},Laws.read(cursor))):
  match hit:
    case False{}: right(Unit{})
    case True{}: observe_open(blocked,Laws.scan(rest,Laws.advance(wanted,Laws.read(cursor))),first,
      _ => transfer_read(cursor,byte,wanted,rest,first(Unit{}),code({==}),left(Unit{})))

def replay_masks(+stages: +List<Upper.Stage>,choices: +List<Upper.Byte>,+cursor: Upper.Cursor,+layout: Words.Layout()) ->
  Laws.mask_match(Trace.follow(stages,choices,cursor,layout),Laws.scan(layout,Laws.read(cursor))):
  match stages choices layout:
    case Nil{} _ Nil{}: {==}
    case Nil{} _ Con{_,_}: Unit{}
    case Con{_,_} _ Nil{}: Unit{}
    case Con{_,_} Nil{} Con{_,_}: Unit{}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+byte,+more} Con{+wanted,+rest}:
      +next = Upper.head_options(tail)
      +joined = Upper.join(cursor,byte)
      +current : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      +target : Words.Layout() = Con{wanted,rest}
      observe_choice(Nat.is_eq(U32.to_nat(wanted),Members.code(byte)),Frontier.possible(Upper.window(cursor,byte),shapes),
        cursor,byte,wanted,rest,_ => Trace.follow(tail,next,joined,rest),_ => Trace.follow(current,more,cursor,target),
        same => same,_ => replay_masks(tail,next,joined,rest),_ => replay_masks(current,more,cursor,target))

def Laws.codec_roof_upper_trace_row_masks(prefix,plan,layout):
  +stages = Words.prefix_schedule(prefix,plan)
  replay_masks(stages,Upper.head_options(stages),Upper.initial(),layout)


def terminal_gate(+rows: Bool,+within: Bool,separated: Bool,blocked: Bool) ->
  {Bool.and(rows,Bool.and(within,Bool.and(separated,Bool.not(blocked)))) ==
    Bool.and(Bool.and(Bool.not(blocked),separated),Bool.and(rows,within)) : Bool}:
  match rows within separated blocked:
    case False{} _ False{} False{}: {==}
    case False{} _ True{} False{}: {==}
    case False{} _ _ True{}: {==}
    case True{} False{} False{} False{}: {==}
    case True{} False{} True{} False{}: {==}
    case True{} True{} False{} False{}: {==}
    case True{} True{} True{} False{}: {==}
    case True{} False{} _ True{}: {==}
    case True{} True{} False{} True{}: {==}
    case True{} True{} True{} True{}: {==}

def geometric_gate(+cursor: Upper.Cursor,blocked: Bool) ->
  {Roll.ceiling_pass(Trace.open_after(blocked,_ => Some{cursor})) ==
    Bool.and(Bool.not(blocked),Frontier.separated(Roll.runs(cursor))) : Bool}:
  match blocked:
    case False{}: {==}
    case True{}: {==}

def cursor_terminal(+cursor: Upper.Cursor,+cap: Nat,+border: Frontier.Border) ->
  {Upper.terminal(cursor,cap,border) ==
    Bool.and(Laws.geometry(border,Some{cursor}),Bool.and(Laws.complete(Laws.read(cursor)),Nat.is_le(Cursor.spent(cursor),cap))) : Bool}:
  match cursor:
    case Upper.Cursor{+tail,+runs,+common,+occupied,+holes,+cells}:
      +actual : Upper.Cursor = Upper.Cursor{tail,runs,common,occupied,holes,cells}
      +rows = Bool.and(U32.is_zero(common),U32.is_eq(occupied,255))
      +within = Nat.is_le(holes,cap)
      +separated = Frontier.separated(runs)
      +blocked = Upper.at_wall(tail,border)
      +on = Bool.and(Bool.not(blocked),separated)
      +seen = Laws.geometry(border,Some{actual})
      +valid = Bool.and(rows,within)
      Equal.trans(Bool,Upper.terminal(actual,cap,border),Bool.and(on,valid),Bool.and(seen,valid),
        terminal_gate(rows,within,separated,blocked),
        Equal.cong(Bool,Bool,v => Bool.and(v,valid),on,seen,Equal.sym(Bool,seen,on,geometric_gate(actual,blocked))))

def physical_gate(+bin: Bin.Bin,+metrics: Options.Metrics,+rows: Laws.Masks,result: Maybe<&2,Upper.Cursor>,
  matched: Laws.mask_match(result,rows),measured: Trace.Measured(result,metrics)) ->
  {Physical.selected(bin,metrics,result) == Laws.accepted(bin,metrics,Laws.complete(rows),Laws.geometry(Bin.border(bin),result)) : Nat}:
  match bin metrics result:
    case Bin.Bin{_,_,_,_} Options.Metrics{_,_} None{}: {==}
    case Bin.Bin{+cap,+border,+wanted,+expected} Options.Metrics{+holes,+cells} Some{+cursor}:
      ((exact,_),_) = measured
      +front = Laws.geometry(border,Some{cursor})
      +n = Nat.is_eq(holes,wanted)
      +odd = Residue.bit(cells)
      +native = Upper.terminal(cursor,cap,border)
      +using_cursor = Bool.and(front,Bool.and(Laws.complete(Laws.read(cursor)),Nat.is_le(Cursor.spent(cursor),cap)))
      +using_board = Bool.and(front,Bool.and(Laws.complete(rows),Nat.is_le(holes,cap)))
      +masks = Laws.read(cursor)
      +gate = Equal.trans(Bool,native,using_cursor,using_board,cursor_terminal(cursor,cap,border),
        Equal.trans(Bool,using_cursor,Bool.and(front,Bool.and(Laws.complete(rows),Nat.is_le(Cursor.spent(cursor),cap))),using_board,
          Equal.cong(Laws.Masks,Bool,m => Bool.and(front,Bool.and(Laws.complete(m),Nat.is_le(Cursor.spent(cursor),cap))),masks,rows,matched),
          Equal.cong(Nat,Bool,h => Bool.and(front,Bool.and(Laws.complete(rows),Nat.is_le(h,cap))),Cursor.spent(cursor),holes,exact)))
      Equal.cong(Bool,Nat,b => Bin.indicator(b,n,expected,odd),native,using_board,gate)

def Laws.codec_roof_upper_bin_physical_gates(prefix,cap,holes,odd,plan,layout,geometric,capped):
  +bin = Physical.bin(cap,holes,odd,plan)
  +metrics = Trace.measure(layout,Options.Metrics{0n,0n})
  +result = Physical.trace(prefix,plan,layout)
  +masks = Laws.scan(layout,Laws.Masks{255,0})
  +observed = Members.copies(layout,Words.from_prefix(prefix,cap,U32.from_nat(Bucket.slot(holes,odd)),plan))
  +saved = Physical.selected(bin,metrics,result)
  +wanted = Laws.accepted(bin,metrics,Laws.rows(layout),Laws.geometry(Bin.border(bin),result))
  Equal.trans(Nat,observed,saved,wanted,Physical.codec_roof_prefix_upper_physical_bin_occurrences(prefix,cap,holes,odd,plan,layout,geometric,capped),
    physical_gate(bin,metrics,masks,result,Laws.codec_roof_upper_trace_row_masks(prefix,plan,layout),
      Trace.codec_roof_prefix_upper_trace_metrics(prefix,plan,layout)))
