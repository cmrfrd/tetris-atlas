import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as U
import ./CodecArrayAll.bend as AllProof
import ./CodecArrayAllLaws.bend as All
import ./CodecRoofChargeEmit.bend as EmitProof
import ./CodecRoofChargeEmitLaws.bend as Emit
import ./CodecRoofChargeExpandLaws.bend as Expand
import ./CodecRoofChargeReference.bend as ReferenceProof
import ./CodecRoofChargeReferenceLaws.bend as Reference
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofTerminalChoiceMass.bend as TermProof
import ./CodecRoofTerminalChoiceMassLaws.bend as Term
import ./CodecRoofTerminalMassLaws.bend as Total
import ./CodecRoofTerminalScore.bend as ScoreProof
import ./CodecRoofTerminalScoreLaws.bend as Score
import ./CodecRoofLayerSupportLaws.bend as Support
import ./CodecRoofScanSupport.bend as Scan
import ./CodecRoofGroupsLaws.bend as Original
import ./CodecRoofTerminalSpanMass.bend as PlainProof
import ./CodecRoofTerminalSpanMassLaws.bend as Plain
import ./CodecRoofChargeTerminalLaws.bend as Laws

def head_amount(~mass: Digits.Number -> Nat,+pass: Term.Pass,+source: Upper.Cursor,+column: U32,
  +ways: Nat,+charge: Groups.Charge,+bins: +List<Weights.Bin>) -> Nat:
  Expand.amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Bin.score),Term.bin(pass),Laws.expand_pass(pass),source,column,ways,charge,bins)

def charge_amounts(~mass: Digits.Number -> Nat,+pass: Term.Pass,+source: Upper.Cursor,+column: U32,
  +bins: +List<Weights.Bin>,+charges: +List<Groups.Counted>) -> Nat:
  Expand.charges_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Bin.score),Term.bin(pass),Laws.expand_pass(pass),source,column,bins,charges)

def choice_amount(~mass: Digits.Number -> Nat,blocked: Bool,+pass: Term.Pass,+source: Upper.Cursor,+column: U32,
  +bins: +List<Weights.Bin>,+charges: +List<Groups.Counted>) -> Nat:
  Expand.choice_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Bin.score),blocked,Term.bin(pass),Laws.expand_pass(pass),source,column,bins,charges)

def options_amount(~mass: Digits.Number -> Nat,+pass: Term.Pass,+source: Upper.Cursor,+bins: +List<Weights.Bin>,
  +options: +List<Groups.ChargedChoice>) -> Nat:
  Expand.groups_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Bin.score),Term.bin(pass),Laws.expand_pass(pass),source,bins,options)

def count_head(~mass: Digits.Number -> Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: Term.Pass,+source: Upper.Cursor,+column: U32,+ways: Nat,+charge: Groups.Charge,+bins: +List<Weights.Bin>,
  +limit: Nat,+initial: Nat,+fuel: Nat,table: Array<Digits.Number>,
  valid: Term.Domain(pass),bin_bound: Bounds.HolesAtMost(limit,bins),upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},
  small: Emit.ChargeCost(7n,charge),known: Total.HistogramTotal(~mass,Term.depth(pass),Term.index(pass),initial,table)) ->
  Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,head_amount(~mass,pass,source,column,ways,charge,bins)),
    Merge.emit_charge(Nat.is_le(ways,fuel),ways,charge,Term.step(pass),source,column,bins,fuel,Merge.Last{table})):
  Term.Pass{+layout,+shapes,+cap,+border,+wanted,+odd,+read} = pass
  Groups.Charge{+ceiling,+cost,+flip} = charge
  (in_range,exact) = valid
  +key = Merge.relaxed_step(source,column,ceiling)
  +native = Emit.charge_amount(~mass,cap,border,source,column,ways,charge,bins,wanted,odd)
  +model = head_amount(~mass,pass,source,column,ways,charge,bins)
  +shifted = Emit.shifted_charge(cap,ways,charge,bins)
  +fits = Nat.is_le(ways,fuel)
  TermProof.total_adjust(~mass,Term.depth(pass),read,Nat.add(initial,native),Nat.add(initial,model),
    Merge.emit_charge(fits,ways,charge,Term.step(pass),source,column,bins,fuel,Merge.Last{table}),
    Equal.cong(Nat,Nat,n => Nat.add(initial,n),native,model,
      Equal.sym(Nat,model,native,Score.codec_roof_terminal_bin_observation(~mass,key,cap,border,wanted,odd,shifted))),
    Emit.codec_roof_bounded_terminal_charge_total(~mass,~sum,layout,shapes,cap,border,source,column,ways,charge,bins,fuel,limit,
      wanted,odd,read,initial,table,fits,in_range,exact,bin_bound,
      A.le_trans(Nat.add(limit,cost),Nat.add(limit,7n),70n,A.add_left(limit,cost,7n,small),upper),known))

def charge_loop(~mass: Digits.Number -> Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: Term.Pass,+source: Upper.Cursor,+column: U32,+bins: +List<Weights.Bin>,+charges: +List<Groups.Counted>,
  +limit: Nat,+initial: Nat,run: Merge.Metered,+valid: Term.Domain(pass),+bin_bound: Bounds.HolesAtMost(limit,bins),
  +upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},+small: Emit.ChargesFit(7n,charges),
  known: Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),initial,run)) ->
  Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,charge_amounts(~mass,pass,source,column,bins,charges)),
    Merge.expand_charges(charges,Term.step(pass),source,column,bins,run)):
  match charges run:
    case Nil{} _: TermProof.add_zero(~mass,Term.depth(pass),Term.index(pass),initial,run,known)
    case _ Merge.Full{_,_}: Unit{}
    case _ Merge.FuelOut{_}: Unit{}
    case _ Merge.Running{_,Merge.More{_}}:
      Empty.absurd(Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,charge_amounts(~mass,pass,source,column,bins,charges)),
        Merge.expand_charges(charges,Term.step(pass),source,column,bins,run)),known)
    case Con{Groups.Counted{+charge,+ways},+rest} Merge.Running{+fuel,Merge.Last{table}}:
      (first,later) = small
      +head = head_amount(~mass,pass,source,column,ways,charge,bins)
      +tail = charge_amounts(~mass,pass,source,column,bins,rest)
      TermProof.then_histogram(~mass,Term.depth(pass),Term.index(pass),initial,head,tail,table,
        start => Merge.emit_charge(Nat.is_le(ways,fuel),ways,charge,Term.step(pass),source,column,bins,fuel,Merge.Last{start}),
        next => Merge.expand_charges(rest,Term.step(pass),source,column,bins,next),known,U.snapshot(Digits.Number,table),
        start => proof => count_head(~mass,~sum,pass,source,column,ways,charge,bins,limit,initial,fuel,start,valid,bin_bound,upper,first,proof),
        next => proof => charge_loop(~mass,~sum,pass,source,column,bins,rest,limit,Nat.add(initial,head),next,valid,bin_bound,upper,later,proof))

def count_choice(~mass: Digits.Number -> Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  blocked: Bool,+pass: Term.Pass,+source: Upper.Cursor,+column: U32,+bins: +List<Weights.Bin>,+charges: +List<Groups.Counted>,
  +ways: Nat,+limit: Nat,+initial: Nat,+fuel: Nat,table: Array<Digits.Number>,
  valid: Term.Domain(pass),bin_bound: Bounds.HolesAtMost(limit,bins),upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},
  small: Emit.ChargesFit(7n,charges),known: Total.HistogramTotal(~mass,Term.depth(pass),Term.index(pass),initial,table)) ->
  Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,choice_amount(~mass,blocked,pass,source,column,bins,charges)),
    Merge.charged_choice(blocked,Groups.ChargedChoice{column,ways,charges},Term.step(pass),source,bins,fuel,Merge.Last{table})):
  match blocked:
    case True{}: TermProof.skip_count(~mass,Nat.is_le(ways,fuel),Term.depth(pass),Term.index(pass),fuel,ways,initial,table,known)
    case False{}: charge_loop(~mass,~sum,pass,source,column,bins,charges,limit,initial,Merge.Running{fuel,Merge.Last{table}},
      valid,bin_bound,upper,small,known)

def option_loop(~mass: Digits.Number -> Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: Term.Pass,+source: Upper.Cursor,+bins: +List<Weights.Bin>,+options: +List<Groups.ChargedChoice>,
  +limit: Nat,+initial: Nat,run: Merge.Metered,+valid: Term.Domain(pass),+bin_bound: Bounds.HolesAtMost(limit,bins),
  +upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},+small: Emit.OptionsFit(7n,options),
  known: Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),initial,run)) ->
  Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,options_amount(~mass,pass,source,bins,options)),
    Merge.expand_charged(options,Term.step(pass),source,bins,run)):
  match pass options run:
    case _ Nil{} _: TermProof.add_zero(~mass,Term.depth(pass),Term.index(pass),initial,run,known)
    case _ _ Merge.Full{_,_}: Unit{}
    case _ _ Merge.FuelOut{_}: Unit{}
    case _ _ Merge.Running{_,Merge.More{_}}:
      Empty.absurd(Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,options_amount(~mass,pass,source,bins,options)),
        Merge.expand_charged(options,Term.step(pass),source,bins,run)),known)
    case Term.Pass{_,_,_,_,_,_,_} Con{Groups.ChargedChoice{+column,+ways,+charges},+rest} Merge.Running{+fuel,Merge.Last{table}}:
      (first,later) = small
      +blocked = Expand.denied(Laws.expand_pass(pass),source,column)
      +head = choice_amount(~mass,blocked,pass,source,column,bins,charges)
      +tail = options_amount(~mass,pass,source,bins,rest)
      TermProof.then_histogram(~mass,Term.depth(pass),Term.index(pass),initial,head,tail,table,
        start => Merge.charged_choice(blocked,Groups.ChargedChoice{column,ways,charges},Term.step(pass),source,bins,fuel,Merge.Last{start}),
        next => Merge.expand_charged(rest,Term.step(pass),source,bins,next),known,U.snapshot(Digits.Number,table),
        start => proof => count_choice(~mass,~sum,blocked,pass,source,column,bins,charges,ways,limit,initial,fuel,start,valid,bin_bound,upper,first,proof),
        next => proof => option_loop(~mass,~sum,pass,source,bins,rest,limit,Nat.add(initial,head),next,valid,bin_bound,upper,later,proof))

def Laws.codec_roof_charged_terminal_expansion(mass,scales,sum,pass,source,options,bins,limit,initial,run,valid,bin_bound,upper,small,known):
  Term.Pass{_,_,_,_,_,_,_} = pass
  +packed = Groups.charged_choices(options)
  +charged = options_amount(~mass,pass,source,bins,packed)
  +plain = Term.amount_groups(~mass,~Merge.relaxed_key,pass,source,options,bins)
  TermProof.total_adjust(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,charged),Nat.add(initial,plain),
    Merge.expand_charged(packed,Term.step(pass),source,bins,run),
    Equal.cong(Nat,Nat,n => Nat.add(initial,n),charged,plain,
      Reference.codec_roof_charged_options_exact(~Bin.Bin,~mass,~Bin.score,~scales,Term.bin(pass),Laws.expand_pass(pass),source,bins,options)),
    option_loop(~mass,~sum,pass,source,bins,packed,limit,initial,run,valid,bin_bound,upper,
      Emit.codec_roof_charged_options_bound_holes(7n,options,small),known))

def visit(pass: Term.Pass,options: +List<Groups.Choice>,slot: Merge.Slot,run: Merge.Metered) -> Merge.Metered:
  Merge.charged_slot(slot,Groups.charged_choices(options),Term.step(pass),run)

def walk(pass: Term.Pass,options: +List<Groups.Choice>,left: Nat,at: U32,run: Merge.Metered,take: Array<Merge.Slot> & Merge.Slot) -> Merge.Metered:
  Merge.traverse_by(~+List<Groups.ChargedChoice>,~Merge.charged_slot,left,at,Groups.charged_choices(options),Term.step(pass),run,take)

def slot_total(~mass: Digits.Number -> Nat,~scales: Reference.ExactScale(~mass),
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: Term.Pass,+options: +List<Groups.Choice>,+slot: Merge.Slot,+limit: Nat,+initial: Nat,run: Merge.Metered,
  valid: Term.Domain(pass),bounds: Support.slot_support(limit,slot),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},fit: Original.GroupsFit(7n,options),
  known: Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),initial,run)) ->
  Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,Plain.slot_amount(~mass,~Merge.relaxed_key,pass,options,slot)),
    visit(pass,options,slot,run)):
  match pass slot:
    case Term.Pass{_,_,_,_,_,_,_} Merge.Open{}: TermProof.add_zero(~mass,Term.depth(pass),Term.index(pass),initial,run,known)
    case Term.Pass{_,_,_,_,_,_,_} Merge.Used{stored,bins,_}:
      Laws.codec_roof_charged_terminal_expansion(~mass,~scales,~sum,pass,Merge.cursor(stored),options,bins,limit,initial,run,
        valid,bounds,upper,fit,known)

def with_source(~mass: Digits.Number -> Nat,~scales: Reference.ExactScale(~mass),
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: Term.Pass,+options: +List<Groups.Choice>,+slot: Merge.Slot,+left: Nat,+next: U32,+limit: Nat,+fuel: Nat,+initial: Nat,
  -source: Array<Merge.Slot>,-table: Array<Digits.Number>,
  valid: Term.Domain(pass),source_ok: All.All(~Merge.Slot,~Support.slot_support,limit,source),slot_ok: Support.slot_support(limit,slot),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},fit: Original.GroupsFit(7n,options),
  known: Total.HistogramTotal(~mass,Term.depth(pass),Term.index(pass),initial,table),
  source_copy: U.Snapshot(Merge.Slot,source),target_copy: U.Snapshot(Digits.Number,table),
  resume: @seen: Array<Merge.Slot> & Merge.Slot -> @run: Merge.Metered -> Scan.TakeSupport(limit,seen) ->
    Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,Plain.slot_amount(~mass,~Merge.relaxed_key,pass,options,slot)),run) ->
    Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),
      Nat.add(Nat.add(initial,Plain.slot_amount(~mass,~Merge.relaxed_key,pass,options,slot)),Plain.walk_amount(~mass,~Merge.relaxed_key,pass,options,left,next,seen)),
      walk(pass,options,left,next,run,seen))) ->
  Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),
    Nat.add(initial,Nat.add(Plain.slot_amount(~mass,~Merge.relaxed_key,pass,options,slot),Plain.walk_amount(~mass,~Merge.relaxed_key,pass,options,left,next,Array.get(Merge.Slot,source,next)))),
    walk(pass,options,left,next,
      visit(pass,options,slot,Merge.Running{fuel,Merge.Last{table}}),Array.get(Merge.Slot,source,next))):
  (+tree,+rebuild) = source_copy
  %rebuild : Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),
    Nat.add(initial,Nat.add(Plain.slot_amount(~mass,~Merge.relaxed_key,pass,options,slot),Plain.walk_amount(~mass,~Merge.relaxed_key,pass,options,left,next,Array.get(Merge.Slot,_,next)))),
    walk(pass,options,left,next,
      visit(pass,options,slot,Merge.Running{fuel,Merge.Last{table}}),Array.get(Merge.Slot,_,next)))
  +head = Plain.slot_amount(~mass,~Merge.relaxed_key,pass,options,slot)
  +tail = Plain.walk_amount(~mass,~Merge.relaxed_key,pass,options,left,next,Array.get(Merge.Slot,U.build(Merge.Slot,tree),next))
  TermProof.then_histogram(~mass,Term.depth(pass),Term.index(pass),initial,head,tail,table,
    start => visit(pass,options,slot,Merge.Running{fuel,Merge.Last{start}}),
    run => walk(pass,options,left,next,run,Array.get(Merge.Slot,U.build(Merge.Slot,tree),next)),
    known,target_copy,
    start => good => slot_total(~mass,~scales,~sum,pass,options,slot,limit,initial,Merge.Running{fuel,Merge.Last{start}},
      valid,slot_ok,upper,fit,good),
    later => good => resume(Array.get(Merge.Slot,U.build(Merge.Slot,tree),next),later,
      PlainProof.table_ready(limit,tree,next,AllProof.rewrite_table(~Merge.Slot,~Support.slot_support,limit,source,U.build(Merge.Slot,tree),
        Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),source,rebuild),source_ok)),good))

def count_walk(~mass: Digits.Number -> Nat,~scales: Reference.ExactScale(~mass),
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: Term.Pass,+options: +List<Groups.Choice>,+left: Nat,+at: U32,+limit: Nat,+initial: Nat,run: Merge.Metered,take: Array<Merge.Slot> & Merge.Slot,
  +valid: Term.Domain(pass),+support: Scan.TakeSupport(limit,take),
  +upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},+fit: Original.GroupsFit(7n,options),
  known: Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),initial,run)) ->
  Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,Plain.walk_amount(~mass,~Merge.relaxed_key,pass,options,left,at,take)),
    walk(pass,options,left,at,run,take)):
  match left run take:
    case _ Merge.Full{_,_} _: Unit{}
    case _ Merge.FuelOut{_} _: Unit{}
    case _ Merge.Running{_,Merge.More{_}} _:
      Empty.absurd(Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,Plain.walk_amount(~mass,~Merge.relaxed_key,pass,options,left,at,take)),
        walk(pass,options,left,at,run,take)),known)
    case 0n Merge.Running{_,Merge.Last{_}} Tuple{_,+slot}:
      (_,bound) = support
      slot_total(~mass,~scales,~sum,pass,options,slot,limit,initial,run,valid,bound,upper,fit,known)
    case 1n++k Merge.Running{+fuel,Merge.Last{table}} Tuple{source,+slot}:
      (table_ok,slot_ok) = support
      +next = U32.add(at,1)
      +head = Plain.slot_amount(~mass,~Merge.relaxed_key,pass,options,slot)
      with_source(~mass,~scales,~sum,pass,options,slot,k,next,limit,fuel,initial,source,table,
        valid,table_ok,slot_ok,upper,fit,known,U.snapshot(Merge.Slot,source),U.snapshot(Digits.Number,table),
        seen => later => ready => good => count_walk(~mass,~scales,~sum,pass,options,k,next,limit,Nat.add(initial,head),later,seen,
          valid,ready,upper,fit,good))

def first_read(~mass: Digits.Number -> Nat,~scales: Reference.ExactScale(~mass),
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: Term.Pass,+options: +List<Groups.Choice>,+left: Nat,+at: U32,+limit: Nat,+initial: Nat,
  -source: Array<Merge.Slot>,run: Merge.Metered,valid: Term.Domain(pass),support: All.All(~Merge.Slot,~Support.slot_support,limit,source),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},fit: Original.GroupsFit(7n,options),
  known: Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),initial,run),view: U.Snapshot(Merge.Slot,source)) ->
  Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,Plain.walk_amount(~mass,~Merge.relaxed_key,pass,options,left,at,Array.get(Merge.Slot,source,at))),
    walk(pass,options,left,at,run,Array.get(Merge.Slot,source,at))):
  (+tree,+same) = view
  %same : Total.NativeTotal(~mass,Term.depth(pass),Term.index(pass),Nat.add(initial,Plain.walk_amount(~mass,~Merge.relaxed_key,pass,options,left,at,Array.get(Merge.Slot,_,at))),
    walk(pass,options,left,at,run,Array.get(Merge.Slot,_,at)))
  count_walk(~mass,~scales,~sum,pass,options,left,at,limit,initial,run,Array.get(Merge.Slot,U.build(Merge.Slot,tree),at),
    valid,PlainProof.table_ready(limit,tree,at,AllProof.rewrite_table(~Merge.Slot,~Support.slot_support,limit,source,U.build(Merge.Slot,tree),
      Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),source,same),support)),upper,fit,known)

def Laws.codec_roof_charged_terminal_scan(mass,scales,sum,plan,shapes,cap,border,raw,wanted,odd,read,fuel,limit,initial,source,table,valid,support,upper,fit,known):
  match source:
    case Merge.Layer{_,_,Merge.NoneUsed{}}:
      TermProof.add_zero(~mass,Total.native_depth(cap),read,initial,Merge.Running{fuel,Merge.Last{table}},known)
    case Merge.Layer{array,_,Merge.Covered{+first,last}}:
      +pass : Term.Pass = Term.Pass{plan,shapes,cap,border,wanted,odd,read}
      first_read(~mass,~scales,~sum,pass,Groups.choices(~Groups.representative,raw),Nat.sub(last,first),U32.from_nat(first),limit,initial,array,
        Merge.Running{fuel,Merge.Last{table}},valid,support,upper,Original.codec_roof_groups_bound_holes(~Groups.representative,raw,7n,fit),
        known,U.snapshot(Merge.Slot,array))
