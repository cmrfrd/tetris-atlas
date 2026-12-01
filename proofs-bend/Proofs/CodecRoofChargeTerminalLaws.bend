import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofChargeExpandLaws.bend as Expand
import ./CodecRoofChargeReferenceLaws.bend as Reference
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofGroupsLaws.bend as Original
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofTerminalChoiceMassLaws.bend as Term
import ./CodecRoofTerminalMassLaws.bend as Total
import ./CodecRoofLayerSupportLaws.bend as Support
import ./CodecRoofTerminalSpanMassLaws.bend as Plain

# 297. Exact terminal choice expansion with counted roof charges

def expand_pass(pass: Term.Pass) -> Expand.Pass:
  Term.Pass{+layout,shapes,cap,border,_,_,_} = pass
  Expand.Pass{Merge.plan_depth(layout),Term.allowed_bins(layout),cap,shapes,border}

# Guarantees: a completed native charged terminal expansion adds the exact original-byte sum to the selected histogram bin.
# Why it matters: neither repeated charges nor exhausted work can give a spurious exact terminal count.
law codec_roof_charged_terminal_expansion:
  for ~mass: Digits.Number -> Nat
  for ~scales: Reference.ExactScale(~mass)
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +pass: Term.Pass
  for +source: Upper.Cursor
  for +options: +List<Groups.Choice>
  for +bins: +List<Weights.Bin>
  for +limit: Nat
  for +initial: Nat
  for run: Merge.Metered
  for +valid: Term.Domain(pass)
  for +bin_bound: Bounds.HolesAtMost(limit,bins)
  for +upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool}
  for small: Original.GroupsFit(7n,options)
  for known: Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),initial,run)
  Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,Term.amount_groups(~mass,~Merge.relaxed_key,pass,source,options,bins)),
    Merge.expand_charged(Groups.charged_choices(options),Term.step(pass),source,bins,run))

# Guarantees: a completed charged terminal scan adds the exact guarded original-byte sum across the occupied span.
# Why it matters: the actual histogram read stays exact at each reserved label under the same support bounds as the plain scan.
law codec_roof_charged_terminal_scan:
  for ~mass: Digits.Number -> Nat
  for ~scales: Reference.ExactScale(~mass)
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
  for valid: Term.Domain(Term.Pass{plan,shapes,cap,border,wanted,odd,read})
  for support: Support.LayerSupport(limit,source)
  for upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool}
  for fit: Original.BytesFit(7n,raw)
  for known: Total.HistogramTotal(~mass,Total.native_depth(cap),read,initial,table)
  Total.NativeTotal(~mass,Total.native_depth(cap),read,
    Nat.add(initial,Plain.layer_amount(~mass,~Merge.relaxed_key,Term.Pass{plan,shapes,cap,border,wanted,odd,read},Groups.choices(~Groups.representative,raw),source)),
    Merge.scan_charged(plan,raw,shapes,cap,border,source,fuel,Merge.Last{table}))
