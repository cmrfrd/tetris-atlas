import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecPacked.bend as Pack
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofEmitMass.bend as EmitProof
import ./CodecRoofEmitMassLaws.bend as Value
import ./CodecRoofWeightsLaws.bend as Spectrum
import ./CodecRoofSpanWrite.bend as Read
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecArrayAddress.bend as AP
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecRoofEmit.bend as ShapeProof
import ./CodecHistogram.bend as HistogramProof
import ./CodecHistogramLaws.bend as Histogram
import ./CodecRoofEmitBounds.bend as Bounded
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./Equality.bend as Logic
import ./CodecRoofTerminalMassLaws.bend as Laws

def no_deposit(~mass: Digits.Number -> Nat,+read: U32,-table: Array<Digits.Number>,+old: Digits.Number,seen: Emit.Read(table,read,old)) ->
  {Laws.histogram_mass(~mass,read,table) == Nat.add(mass(old),0n) : Nat}:
  +before = mass(old)
  Equal.trans(Nat,Laws.histogram_mass(~mass,read,table),before,Nat.add(before,0n),
    Equal.cong(Array<Digits.Number> & Digits.Number,Nat,pair => mass(Read.value(Digits.Number,pair)),
      Array.get(Digits.Number,table,read),(table,old),seen),
    Equal.sym(Nat,Nat.add(before,0n),before,A.add_zero(before)))

def terminal_mass(~add: Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  accept: Bool,+wanted: Nat,+odd: Bool,+bins: +List<Weights.Bin>,+holes: Nat,+flip: Bool,+cap: Nat,
  +depth: Nat,+read: U32,+old: Digits.Number,table: Array<Digits.Number>,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  exact: {U32.to_nat(read) == Emit.slot(wanted,odd) : Nat},
  admitted: Emit.Admitted(depth,Weights.shift(bins,holes,flip,cap)),shape: Addr.AtDepth(Digits.Number,depth,table),seen: Emit.Read(table,read,old)) ->
  {Laws.histogram_mass(~mass,read,Merge.terminal(~add,accept,bins,holes,flip,cap,table)) ==
    Nat.add(mass(old),Laws.terminal_amount(~mass,accept,wanted,odd,bins,holes,flip,cap)) : Nat}:
  match accept:
    case False{}: no_deposit(~mass,read,table,old,seen)
    case True{}:
      Value.codec_roof_emit_bucket_additive(~add,~mass,~sum,Weights.shift(bins,holes,flip,cap),table,
        depth,read,wanted,odd,old,scope,read_fit,exact,admitted,shape,seen)

def shape_then(~add: Digits.Number -> Digits.Number -> Digits.Number,
  +depth: Nat,+holes: Nat,+even: Digits.Number,+odd: Digits.Number,+rest: +List<Weights.Bin>,-table: Array<Digits.Number>,
  view: U.Snapshot(Digits.Number,table),shape: Addr.AtDepth(Digits.Number,depth,table),
  resume: @next: Array<Digits.Number> -> Addr.AtDepth(Digits.Number,depth,next) ->
    Addr.AtDepth(Digits.Number,depth,Weights.emit_with(~add,rest,next))) ->
  Addr.AtDepth(Digits.Number,depth,Weights.emit_with(~add,rest,Weights.deposit_pair(~add,holes,even,odd,table))):
  (+tree,+same) = view
  %same : Addr.AtDepth(Digits.Number,depth,Weights.emit_with(~add,rest,Weights.deposit_pair(~add,holes,even,odd,_)))
  resume(Weights.deposit_pair(~add,holes,even,odd,U.build(Digits.Number,tree)),
    ShapeProof.shape_pair(~add,depth,tree,holes,even,odd,
      AP.transport_depth(Digits.Number,depth,U.build(Digits.Number,tree),table,same,shape)))

def emit_shape(~add: Digits.Number -> Digits.Number -> Digits.Number,
  +depth: Nat,bins: +List<Weights.Bin>,table: Array<Digits.Number>,shape: Addr.AtDepth(Digits.Number,depth,table)) ->
  Addr.AtDepth(Digits.Number,depth,Weights.emit_with(~add,bins,table)):
  match bins:
    case Nil{}: shape
    case Con{Weights.Bin{+holes,+even,+odd},+rest}:
      shape_then(~add,depth,holes,even,odd,rest,table,U.snapshot(Digits.Number,table),shape,
        after => valid => emit_shape(~add,depth,rest,after,valid))

def terminal_shape(~add: Digits.Number -> Digits.Number -> Digits.Number,accept: Bool,+depth: Nat,bins: +List<Weights.Bin>,holes: Nat,flip: Bool,cap: Nat,
  table: Array<Digits.Number>,shape: Addr.AtDepth(Digits.Number,depth,table)) ->
  Addr.AtDepth(Digits.Number,depth,Merge.terminal(~add,accept,bins,holes,flip,cap,table)):
  match accept:
    case False{}: shape
    case True{}: emit_shape(~add,depth,Weights.shift(bins,holes,flip,cap),table,shape)

def known_value(~mass: Digits.Number -> Nat,+depth: Nat,+read: U32,+amount: Nat,
  -table: Array<Digits.Number>,+value: Digits.Number,evidence: Laws.HistogramTotal(~mass,depth,read,amount,table),
  actual: Emit.Read(table,read,value)) -> {mass(value) == amount : Nat}:
  (_,receipt) = evidence
  Equal.trans(Nat,mass(value),Laws.histogram_mass(~mass,read,table),amount,
    Equal.cong(Array<Digits.Number> & Digits.Number,Nat,pair => mass(Read.value(Digits.Number,pair)),
      (table,value),Array.get(Digits.Number,table,read),
      Equal.sym(Array<Digits.Number> & Digits.Number,Array.get(Digits.Number,table,read),(table,value),actual)),receipt)

def transfer_total(~add: Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +accept: Bool,+wanted: Nat,+odd: Bool,+bins: +List<Weights.Bin>,+holes: Nat,+flip: Bool,+cap: Nat,
  +depth: Nat,+read: U32,+initial: Nat,+tree: U.Tree<Digits.Number>,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  exact: {U32.to_nat(read) == Emit.slot(wanted,odd) : Nat},
  admitted: Emit.Admitted(depth,Weights.shift(bins,holes,flip,cap)),
  +known: Laws.HistogramTotal(~mass,depth,read,initial,U.build(Digits.Number,tree)),
  observed: U.ReadAt(Digits.Number,U.build(Digits.Number,tree),Update.extent(Digits.Number,U.build(Digits.Number,tree)),read)) ->
  Laws.HistogramTotal(~mass,depth,read,Nat.add(initial,Laws.terminal_amount(~mass,accept,wanted,odd,bins,holes,flip,cap)),
    Merge.terminal(~add,accept,bins,holes,flip,cap,U.build(Digits.Number,tree))):
  (+shape,+receipt) = known
  (+old,(+seen,_)) = observed
  +delta = Laws.terminal_amount(~mass,accept,wanted,odd,bins,holes,flip,cap)
  -table = U.build(Digits.Number,tree)
  (terminal_shape(~add,accept,depth,bins,holes,flip,cap,U.build(Digits.Number,tree),shape),
    Equal.trans(Nat,Laws.histogram_mass(~mass,read,Merge.terminal(~add,accept,bins,holes,flip,cap,table)),
      Nat.add(mass(old),delta),Nat.add(initial,delta),
      terminal_mass(~add,~mass,~sum,accept,wanted,odd,bins,holes,flip,cap,depth,read,old,U.build(Digits.Number,tree),
        scope,read_fit,exact,admitted,shape,seen),
      Equal.cong(Nat,Nat,n => Nat.add(n,delta),mass(old),initial,known_value(~mass,depth,read,initial,table,old,(shape,receipt),seen))))

def known_on_tree(~mass: Digits.Number -> Nat,+depth: Nat,+read: U32,+amount: Nat,
  -table: Array<Digits.Number>,+tree: U.Tree<Digits.Number>,same: {U.build(Digits.Number,tree) == table : Array<Digits.Number>},
  known: Laws.HistogramTotal(~mass,depth,read,amount,table)) -> Laws.HistogramTotal(~mass,depth,read,amount,U.build(Digits.Number,tree)):
  %Equal.sym(Array<Digits.Number>,U.build(Digits.Number,tree),table,same) : Laws.HistogramTotal(~mass,depth,read,amount,_)
  known

def terminal_snapshot(~add: Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +accept: Bool,+wanted: Nat,+odd: Bool,+bins: +List<Weights.Bin>,+holes: Nat,+flip: Bool,+cap: Nat,
  +depth: Nat,+read: U32,+initial: Nat,-table: Array<Digits.Number>,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  exact: {U32.to_nat(read) == Emit.slot(wanted,odd) : Nat},
  admitted: Emit.Admitted(depth,Weights.shift(bins,holes,flip,cap)),
  known: Laws.HistogramTotal(~mass,depth,read,initial,table),view: U.Snapshot(Digits.Number,table)) ->
  Laws.HistogramTotal(~mass,depth,read,Nat.add(initial,Laws.terminal_amount(~mass,accept,wanted,odd,bins,holes,flip,cap)),
    Merge.terminal(~add,accept,bins,holes,flip,cap,table)):
  (+tree,+same) = view
  +width = Update.extent(Digits.Number,U.build(Digits.Number,tree))
  %same : Laws.HistogramTotal(~mass,depth,read,Nat.add(initial,Laws.terminal_amount(~mass,accept,wanted,odd,bins,holes,flip,cap)),
    Merge.terminal(~add,accept,bins,holes,flip,cap,_))
  transfer_total(~add,~mass,~sum,accept,wanted,odd,bins,holes,flip,cap,depth,read,initial,tree,scope,read_fit,exact,admitted,
    known_on_tree(~mass,depth,read,initial,table,tree,same,known),
    U.native_read_at_known_size(Digits.Number,U.build(Digits.Number,tree),width,read,U.size_matches(Digits.Number,U.build(Digits.Number,tree))))

def Laws.codec_roof_terminal_bucket_total(add,mass,sum,accept,wanted,odd,bins,holes,flip,cap,depth,read,initial,table,scope,read_fit,exact,admitted,known):
  terminal_snapshot(~add,~mass,~sum,accept,wanted,odd,bins,holes,flip,cap,depth,read,initial,table,
    scope,read_fit,exact,admitted,known,U.snapshot(Digits.Number,table))

def terminal_admitted(step: Merge.ScanStep,byte: Upper.Byte,bins: +List<Weights.Bin>,+depth: Nat) -> Data:
  Merge.Step{_,_,cap,_} = step
  Upper.Byte{_,holes,cells} = byte
  Emit.Admitted(depth,Weights.shift(bins,holes,Nat.is_eq(Nat.mod(cells,2n),1n),cap))

def on_terminal_byte(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,
  ~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +step: Merge.ScanStep,+cursor: Upper.Cursor,+column: U32,+byte: Upper.Byte,+bins: +List<Weights.Bin>,+fuel: Nat,
  +wanted: Nat,+odd: Bool,+depth: Nat,+read: U32,+initial: Nat,table: Array<Digits.Number>,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  exact: {U32.to_nat(read) == Emit.slot(wanted,odd) : Nat},
  admitted: terminal_admitted(step,byte,bins,depth),
  known: Laws.HistogramTotal(~mass,depth,read,initial,table)) ->
  Laws.NativeTotal(~mass,depth,read,Nat.add(initial,Laws.native_amount(~mass,~project,step,cursor,column,byte,bins,wanted,odd)),
    Merge.advance(~join,~project,step,cursor,column,byte,bins,fuel,Merge.Last{table})):
  Merge.Step{_,_,+cap,+border} = step
  Upper.Byte{_,+holes,+cells} = byte
  +key = project(Upper.with_column(cursor,column,byte))
  +accept = Upper.terminal(Merge.cursor(key),cap,border)
  Laws.codec_roof_terminal_bucket_total(~Digits.add,~mass,~sum,accept,wanted,odd,bins,holes,Nat.is_eq(Nat.mod(cells,2n),1n),cap,depth,read,initial,table,
    scope,read_fit,exact,admitted,known)

def Laws.codec_roof_terminal_histogram_seed(mass,depth,read):
  -table = Array.new(Digits.Number,depth,Digits.NumberZero{})
  (Addr.codec_array_allocate_depth(Digits.Number,depth,Digits.NumberZero{}),
    Equal.cong(Array<Digits.Number> & Digits.Number,Nat,pair => mass(Read.value(Digits.Number,pair)),
      Array.get(Digits.Number,table,read),(table,Digits.NumberZero{}),
      Histogram.codec_histogram_uniform_read(Digits.Number,depth,Digits.NumberZero{},read)))

def depth_scope(+cap: Nat) -> {Nat.is_le(Laws.native_depth(cap),31n) == True{} : Bool}:
  +depth = Laws.native_depth(cap)
  +slots = Upper.spectrum_slots(cap)
  A.le_trans(depth,8n,31n,
    Logic.and_left(Nat.is_le(depth,8n),Nat.is_le(slots,Bits.word_range(depth)),Bounds.codec_roof_histogram_allocation(cap)),{==})

def Laws.codec_roof_bounded_terminal_byte_total(join,mass,project,sum,plan,shapes,cap,border,cursor,column,byte,bins,fuel,limit,wanted,odd,read,initial,table,read_fit,exact,bounded_bin,bounded_total,byte_cost,known):
  Upper.Byte{_,+holes,+cells} = byte
  +flip = Nat.is_eq(Nat.mod(cells,2n),1n)
  on_terminal_byte(~join,~mass,~project,~sum,Merge.Step{plan,shapes,cap,border},cursor,column,byte,bins,fuel,
    wanted,odd,Laws.native_depth(cap),read,initial,table,depth_scope(cap),read_fit,exact,
    Bounds.codec_roof_shift_emit_admitted(bins,limit,holes,flip,cap,
      A.le_trans(Nat.add(limit,holes),Nat.add(limit,7n),70n,A.add_left(limit,holes,7n,byte_cost),bounded_total),bounded_bin),known)
