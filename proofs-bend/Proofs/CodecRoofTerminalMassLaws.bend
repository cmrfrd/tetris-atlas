import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecPacked.bend as Pack
import ../Tetris/Game.bend as Game
import ./Bits.bend as Bits
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofWeightsLaws.bend as Spectrum
import ./CodecRoofSpanWrite.bend as Read
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecRoofEmitBoundsLaws.bend as Bounds

# 144. Exact terminal histogram totals through native byte transfers

def histogram_mass(~mass: Digits.Number -> Nat,+index: U32,table: Array<Digits.Number>) -> Nat:
  mass(Read.value(Digits.Number,Array.get(Digits.Number,table,index)))

def terminal_amount(~mass: Digits.Number -> Nat,accept: Bool,
  +wanted: Nat,+odd: Bool,bins: +List<Weights.Bin>,+holes: Nat,+flip: Bool,+cap: Nat) -> Nat:
  match accept:
    case False{}: 0n
    case True{}: Spectrum.total_mass(~(_ => mass),0n,wanted,odd,Weights.shift(bins,holes,flip,cap))

def HistogramTotal(~mass: Digits.Number -> Nat,+depth: Nat,+read: U32,+amount: Nat,table: Array<Digits.Number>) -> Data:
  Sigma<&2,&2,Addr.AtDepth(Digits.Number,depth,table),_ => {histogram_mass(~mass,read,table) == amount : Nat}>

def NativeTotal(~mass: Digits.Number -> Nat,+depth: Nat,+read: U32,+amount: Nat,run: Merge.Metered) -> Data:
  match run:
    case Merge.Running{_,Merge.Last{table}}: HistogramTotal(~mass,depth,read,amount,table)
    case Merge.Running{_,Merge.More{_}}: Empty
    case _: Unit

def native_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  step: Merge.ScanStep,+cursor: Upper.Cursor,+column: U32,+byte: Upper.Byte,bins: +List<Weights.Bin>,+wanted: Nat,+odd: Bool) -> Nat:
  Merge.Step{_,_,+cap,+border} = step
  Upper.Byte{_,holes,cells} = byte
  +key = project(Upper.with_column(cursor,column,byte))
  terminal_amount(~mass,Upper.terminal(Merge.cursor(key),cap,border),wanted,odd,bins,holes,Nat.is_eq(Nat.mod(cells,2n),1n),cap)

def native_depth(cap: Nat) -> Nat:
  Pack.slot_depth(Upper.spectrum_slots(cap))

# Guarantees: a terminal update preserves the histogram depth and adds its exact contribution to the observed bin.
# Why it matters: subsequent terminal updates can reuse both the count and the physical array bound.
law codec_roof_terminal_bucket_total:
  for ~add: Digits.Number -> Digits.Number -> Digits.Number
  for ~mass: Digits.Number -> Nat
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +accept: Bool
  for +wanted: Nat
  for +odd: Bool
  for +bins: +List<Weights.Bin>
  for +holes: Nat
  for +flip: Bool
  for +cap: Nat
  for +depth: Nat
  for +read: U32
  for +initial: Nat
  for table: Array<Digits.Number>
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool}
  for exact: {U32.to_nat(read) == Emit.slot(wanted,odd) : Nat}
  for admitted: Emit.Admitted(depth,Weights.shift(bins,holes,flip,cap))
  for known: HistogramTotal(~mass,depth,read,initial,table)
  HistogramTotal(~mass,depth,read,Nat.add(initial,terminal_amount(~mass,accept,wanted,odd,bins,holes,flip,cap)),
    Merge.terminal(~add,accept,bins,holes,flip,cap,table))

# Guarantees: the production terminal allocation observes a zero digit at every index.
# Why it matters: the final stage starts with an exact read and a certified depth.
law codec_roof_terminal_histogram_seed:
  for ~mass: Digits.Number -> Nat
  for +depth: Nat
  for +read: U32
  HistogramTotal(~mass,depth,read,mass(Digits.NumberZero{}),Array.new(Digits.Number,depth,Digits.NumberZero{}))

# Guarantees: a bounded native terminal byte adds its exact guarded coefficient to the observed bin.
# Why it matters: the final scan uses the native gate, hole/parity shift, and radix-add operation with the existing geometric bounds.
law codec_roof_bounded_terminal_byte_total:
  for ~join: Merge.CoefficientJoin()
  for ~mass: Digits.Number -> Nat
  for ~project: Upper.Cursor -> Merge.Key
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +plan: Merge.Layout
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +cursor: Upper.Cursor
  for +column: U32
  for +byte: Upper.Byte
  for +bins: +List<Weights.Bin>
  for +fuel: Nat
  for +limit: Nat
  for +wanted: Nat
  for +odd: Bool
  for +read: U32
  for +initial: Nat
  for table: Array<Digits.Number>
  for read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(native_depth(cap))) == True{} : Bool}
  for exact: {U32.to_nat(read) == Emit.slot(wanted,odd) : Nat}
  for bounded_bin: Bounds.HolesAtMost(limit,bins)
  for bounded_total: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool}
  for byte_cost: {Nat.is_le(Upper.byte_cost(byte),7n) == True{} : Bool}
  for known: HistogramTotal(~mass,native_depth(cap),read,initial,table)
  NativeTotal(~mass,native_depth(cap),read,Nat.add(initial,native_amount(~mass,~project,
    Merge.Step{plan,shapes,cap,border},cursor,column,byte,bins,wanted,odd)),
    Merge.advance(~join,~project,Merge.Step{plan,shapes,cap,border},cursor,column,byte,bins,fuel,Merge.Last{table}))
