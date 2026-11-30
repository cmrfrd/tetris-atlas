import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecRoofTerminalMassLaws.bend as T
import ./CodecRoofTerminalChoiceMassLaws.bend as C
import ./CodecRoofLayerSupportLaws.bend as S
import ./CodecRoofGroupsLaws.bend as G
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofSpanObservation.bend as Span
import ./CodecRoofTerminalObservation.bend as Observation
import ./CodecRoofLabelScoreLaws.bend as Label

# 146. Exact terminal counts through the full native source span

def slot_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +pass: C.Pass,+options: +List<Groups.Choice>,slot: Merge.Slot) -> Nat:
  Span.observed_slot(~Observation.Bin,~Label.measure(~Observation.Bin,~mass,~Observation.score),~project,C.bin(pass),C.source_pass(pass,options),slot)

def walk_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +pass: C.Pass,+options: +List<Groups.Choice>,left: Nat,+at: U32,take: Array<Merge.Slot> & Merge.Slot) -> Nat:
  Span.observed_walk(~Observation.Bin,~Label.measure(~Observation.Bin,~mass,~Observation.score),~project,C.bin(pass),C.source_pass(pass,options),left,at,take)

def span_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +pass: C.Pass,options: +List<Groups.Choice>,span: Merge.Span,table: Array<Merge.Slot>) -> Nat:
  Span.observed_span(~Observation.Bin,~Label.measure(~Observation.Bin,~mass,~Observation.score),~project,C.bin(pass),C.source_pass(pass,options),span,table)

def layer_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +pass: C.Pass,options: +List<Groups.Choice>,source: Merge.Layer) -> Nat:
  Span.observed_layer(~Observation.Bin,~Label.measure(~Observation.Bin,~mass,~Observation.score),~project,C.bin(pass),C.source_pass(pass,options),source)

# Guarantees: each completed terminal scan preserves the histogram depth and adds the exact guarded sum across its source span.
# Why it matters: the final native layer traverses the real source table and deposits each valid coefficient at its certified index.
law codec_roof_terminal_scan_mass:
  for ~join: Merge.CoefficientJoin()
  for ~mass: Digits.Number -> Nat
  for ~project: Upper.Cursor -> Merge.Key
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +plan: Merge.Layout
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +raw: +List<Upper.Byte>
  for +wanted: Nat
  for +odd: Bool
  for +read: U32
  for +fuel: Nat
  for +limit: Nat
  for +initial: Nat
  for source: Merge.Layer
  for table: Array<Digits.Number>
  for valid: C.Domain(C.Pass{plan,shapes,cap,border,wanted,odd,read})
  for support: S.LayerSupport(limit,source)
  for upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool}
  for fit: G.BytesFit(7n,raw)
  for known: T.HistogramTotal(~mass,T.native_depth(cap),read,initial,table)
  T.NativeTotal(~mass,T.native_depth(cap),read,
    Nat.add(initial,layer_amount(~mass,~project,C.Pass{plan,shapes,cap,border,wanted,odd,read},Groups.choices(~Groups.representative,raw),source)),
    Merge.scan_layer(~join,~project,plan,raw,shapes,cap,border,source,fuel,Merge.Last{table}))

# Guarantees: an allowed hole/parity label chooses an exact, in-range native terminal read.
# Why it matters: the terminal scan can read every reserved label using the same index the finisher reads.
law codec_roof_terminal_label_in_range:
  for +plan: Merge.Layout
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +holes: Nat
  for +odd: Bool
  for +geometric: {Nat.is_le(holes,70n) == True{} : Bool}
  for +capped: {Nat.is_le(holes,cap) == True{} : Bool}
  C.Domain(C.Pass{plan,shapes,cap,border,holes,odd,U32.from_nat(Emit.slot(holes,odd))})
