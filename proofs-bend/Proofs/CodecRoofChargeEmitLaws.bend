import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./Bits.bend as Bits
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofGroupsLaws.bend as Original
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofTerminalMassLaws.bend as Terminal

# 293. Native emission of grouped roof charges

# Guarantees: scaling coefficients leaves every hole label within its original bound.
# Why it matters: multiplicities can use the existing terminal address proof.
law codec_roof_scale_holes_bounded:
  for ~scale: Nat -> Digits.Number -> Digits.Number
  for +ways: Nat
  for +limit: Nat
  for +bins: +List<Weights.Bin>
  for prior: Bounds.HolesAtMost(limit,bins)
  Bounds.HolesAtMost(limit,Weights.scale_bins(~scale,ways,bins))

def charged_amount(~C: Data,~measure: Observe.Measure(~C),+context: C,+cap: Nat,+cursor: Upper.Cursor,+column: U32,+ways: Nat,
  charge: Groups.Charge,bins: +List<Weights.Bin>) -> Nat:
  Groups.Charge{ceiling,cost,odd} = charge
  measure(context,Merge.relaxed_step(cursor,column,ceiling),
    Weights.shift(Weights.scale_bins(~Digits.scale_weight,ways,bins),cost,odd,cap))

# Guarantees: a running charged emission adds its scaled, capped observation to the native destination layer.
# Why it matters: the proof applies to the actual hash-table update, including collisions, empty weights and cutoffs.
law codec_roof_emit_charge_adds_observation:
  for ~C: Data
  for ~measure: Observe.Measure(~C)
  for ~merge_add: Observe.JoinAdds(~C,~Weights.add,~measure)
  for ~empty: Observe.EmptyZero(~C,~measure)
  for +context: C
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +shapes: +List<Game.Shape>
  for +border: Frontier.Border
  for +cursor: Upper.Cursor
  for +column: U32
  for +ways: Nat
  for +charge: Groups.Charge
  for +bins: +List<Weights.Bin>
  for layer: Merge.Layer
  for +fuel: Nat
  for fits: Bool
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  Observe.MoreDelta(~C,~measure,context,charged_amount(~C,~measure,context,cap,cursor,column,ways,charge,bins),layer,
    Merge.emit_charge(fits,ways,charge,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},
      cursor,column,bins,fuel,Merge.More{layer}))

def charge_amount(~mass: Digits.Number -> Nat,+cap: Nat,+border: Frontier.Border,+before: Upper.Cursor,+column: U32,+ways: Nat,
  charge: Groups.Charge,+bins: +List<Weights.Bin>,+wanted: Nat,+odd: Bool) -> Nat:
  Groups.Charge{ceiling,cost,flip} = charge
  +key = Merge.relaxed_step(before,column,ceiling)
  Terminal.terminal_amount(~mass,Upper.terminal(Merge.cursor(key),cap,border),wanted,odd,
    Weights.scale_bins(~Digits.scale_weight,ways,bins),cost,flip,cap)

def shifted_charge(+cap: Nat,+ways: Nat,charge: Groups.Charge,bins: +List<Weights.Bin>) -> +List<Weights.Bin>:
  Groups.Charge{_,cost,odd} = charge
  Weights.shift(Weights.scale_bins(~Digits.scale_weight,ways,bins),cost,odd,cap)

# Guarantees: a completed terminal charge adds the exact scaled amount to the requested histogram bin and preserves the array depth.
# Why it matters: both native emission targets now use checked additive updates with multiplicity.
law codec_roof_emit_charge_terminal_total:
  for ~mass: Digits.Number -> Nat
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +plan: Merge.Layout
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +before: Upper.Cursor
  for +column: U32
  for +ways: Nat
  for +charge: Groups.Charge
  for +bins: +List<Weights.Bin>
  for +fuel: Nat
  for +depth: Nat
  for +wanted: Nat
  for +odd: Bool
  for +read: U32
  for +initial: Nat
  for table: Array<Digits.Number>
  for fits: Bool
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool}
  for exact: {U32.to_nat(read) == Emit.slot(wanted,odd) : Nat}
  for admitted: Emit.Admitted(depth,shifted_charge(cap,ways,charge,bins))
  for known: Terminal.HistogramTotal(~mass,depth,read,initial,table)
  Terminal.NativeTotal(~mass,depth,read,Nat.add(initial,charge_amount(~mass,cap,border,before,column,ways,charge,bins,wanted,odd)),
    Merge.emit_charge(fits,ways,charge,Merge.Step{plan,shapes,cap,border},before,column,bins,fuel,Merge.Last{table}))

def ChargeFits(charge: Groups.Charge,limit: Nat) -> Data:
  Groups.Charge{_,cost,_} = charge
  {Nat.is_le(Nat.add(limit,cost),70n) == True{} : Bool}

# Guarantees: the geometric hole bound supplies the native address premise for a grouped terminal update.
# Why it matters: scaling changes the amounts at the same bounded hole and parity addresses.
law codec_roof_bounded_terminal_charge_total:
  for ~mass: Digits.Number -> Nat
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +plan: Merge.Layout
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +before: Upper.Cursor
  for +column: U32
  for +ways: Nat
  for +charge: Groups.Charge
  for +bins: +List<Weights.Bin>
  for +fuel: Nat
  for +limit: Nat
  for +wanted: Nat
  for +odd: Bool
  for +read: U32
  for +initial: Nat
  for table: Array<Digits.Number>
  for fits: Bool
  for read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(Terminal.native_depth(cap))) == True{} : Bool}
  for exact: {U32.to_nat(read) == Emit.slot(wanted,odd) : Nat}
  for prior: Bounds.HolesAtMost(limit,bins)
  for limit_ok: ChargeFits(charge,limit)
  for known: Terminal.HistogramTotal(~mass,Terminal.native_depth(cap),read,initial,table)
  Terminal.NativeTotal(~mass,Terminal.native_depth(cap),read,Nat.add(initial,charge_amount(~mass,cap,border,before,column,ways,charge,bins,wanted,odd)),
    Merge.emit_charge(fits,ways,charge,Merge.Step{plan,shapes,cap,border},before,column,bins,fuel,Merge.Last{table}))

def ChargeCost(+limit: Nat,charge: Groups.Charge) -> Data:
  Groups.Charge{_,cost,_} = charge
  {Nat.is_le(cost,limit) == True{} : Bool}

def ChargesFit(+limit: Nat,charges: +List<Groups.Counted>) -> Data:
  match charges:
    case Nil{}: Unit
    case Con{Groups.Counted{charge,_},rest}: Sigma<&2,&2,ChargeCost(limit,charge),_ => ChargesFit(limit,rest)>

def OptionsFit(+limit: Nat,options: +List<Groups.ChargedChoice>) -> Data:
  match options:
    case Nil{}: Unit
    case Con{Groups.ChargedChoice{_,_,charges},rest}: Sigma<&2,&2,ChargesFit(limit,charges),_ => OptionsFit(limit,rest)>

# Guarantees: preparing a representative column's counted charges preserves the hole cost bound of every original byte.
# Why it matters: each terminal charge can use the same seven-hole increment bound as the plain scan.
law codec_roof_charged_options_bound_holes:
  for +limit: Nat
  for +options: +List<Groups.Choice>
  for ready: Original.GroupsFit(limit,options)
  OptionsFit(limit,Groups.charged_choices(options))
