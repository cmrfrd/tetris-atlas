import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecArrayAll.bend as AllProof
import ./CodecArrayAllLaws.bend as All
import ./CodecRoofTerminalMassLaws.bend as T
import ./CodecRoofTerminalChoiceMass.bend as Choice
import ./CodecRoofTerminalChoiceMassLaws.bend as C
import ./CodecRoofScanSupport.bend as Scan
import ./CodecRoofLayerSupportLaws.bend as S
import ./CodecRoofGroups.bend as Grouping
import ./CodecRoofGroupsLaws.bend as G
import ./CodecRoofTerms.bend as TermsProof
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofEmitBounds.bend as Bounds
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecArrayAddress.bend as Address
import ./CodecArrayAddressLaws.bend as Addr
import ./Bits.bend as Bits
import ./CodecRoofTerminalSpanMassLaws.bend as Laws

def slot_total(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: C.Pass,+options: +List<Groups.Choice>,+slot: Merge.Slot,+limit: Nat,+initial: Nat,run: Merge.Metered,
  valid: C.Domain(pass),bounds: S.slot_support(limit,slot),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},fit: G.GroupsFit(7n,options),
  known: T.NativeTotal(~mass,C.depth(pass),C.index(pass),initial,run)) ->
  T.NativeTotal(~mass,C.depth(pass),C.index(pass),Nat.add(initial,Laws.slot_amount(~mass,~project,pass,options,slot)),
    Merge.from_slot(~join,~project,slot,options,C.step(pass),run)):
  match pass slot:
    case C.Pass{_,_,_,_,_,_,_} Merge.Open{}: Choice.add_zero(~mass,C.depth(pass),C.index(pass),initial,run,known)
    case C.Pass{_,_,_,_,_,_,_} Merge.Used{stored,bins,_}:
      C.codec_roof_terminal_grouped_choice_mass(~join,~mass,~project,~sum,pass,Merge.cursor(stored),options,bins,limit,initial,run,
        valid,bounds,upper,fit,known)

def table_ready(+limit: Nat,+tree: U.Tree<Merge.Slot>,+at: U32,
  known: All.All(~Merge.Slot,~S.slot_support,limit,U.build(Merge.Slot,tree))) ->
  Scan.TakeSupport(limit,Array.get(Merge.Slot,U.build(Merge.Slot,tree),at)):
  +width = Update.extent(Merge.Slot,U.build(Merge.Slot,tree))
  Scan.read_pair(limit,tree,at,known,U.native_read_at_known_size(Merge.Slot,U.build(Merge.Slot,tree),width,at,U.size_matches(Merge.Slot,U.build(Merge.Slot,tree))))

def with_source(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: C.Pass,+options: +List<Groups.Choice>,+slot: Merge.Slot,+left: Nat,+next: U32,+limit: Nat,+fuel: Nat,+initial: Nat,
  -source: Array<Merge.Slot>,-table: Array<Digits.Number>,
  valid: C.Domain(pass),source_ok: All.All(~Merge.Slot,~S.slot_support,limit,source),slot_ok: S.slot_support(limit,slot),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},fit: G.GroupsFit(7n,options),
  known: T.HistogramTotal(~mass,C.depth(pass),C.index(pass),initial,table),
  source_copy: U.Snapshot(Merge.Slot,source),target_copy: U.Snapshot(Digits.Number,table),
  resume: @seen: Array<Merge.Slot> & Merge.Slot -> @run: Merge.Metered -> Scan.TakeSupport(limit,seen) ->
    T.NativeTotal(~mass,C.depth(pass),C.index(pass),Nat.add(initial,Laws.slot_amount(~mass,~project,pass,options,slot)),run) ->
    T.NativeTotal(~mass,C.depth(pass),C.index(pass),
      Nat.add(Nat.add(initial,Laws.slot_amount(~mass,~project,pass,options,slot)),Laws.walk_amount(~mass,~project,pass,options,left,next,seen)),
      Merge.traverse(~join,~project,left,next,options,C.step(pass),run,seen))) ->
  T.NativeTotal(~mass,C.depth(pass),C.index(pass),
    Nat.add(initial,Nat.add(Laws.slot_amount(~mass,~project,pass,options,slot),Laws.walk_amount(~mass,~project,pass,options,left,next,Array.get(Merge.Slot,source,next)))),
    Merge.traverse(~join,~project,left,next,options,C.step(pass),
      Merge.from_slot(~join,~project,slot,options,C.step(pass),Merge.Running{fuel,Merge.Last{table}}),Array.get(Merge.Slot,source,next))):
  (+tree,+rebuild) = source_copy
  %rebuild : T.NativeTotal(~mass,C.depth(pass),C.index(pass),
    Nat.add(initial,Nat.add(Laws.slot_amount(~mass,~project,pass,options,slot),Laws.walk_amount(~mass,~project,pass,options,left,next,Array.get(Merge.Slot,_,next)))),
    Merge.traverse(~join,~project,left,next,options,C.step(pass),
      Merge.from_slot(~join,~project,slot,options,C.step(pass),Merge.Running{fuel,Merge.Last{table}}),Array.get(Merge.Slot,_,next)))
  +head = Laws.slot_amount(~mass,~project,pass,options,slot)
  +tail = Laws.walk_amount(~mass,~project,pass,options,left,next,Array.get(Merge.Slot,U.build(Merge.Slot,tree),next))
  Choice.then_histogram(~mass,C.depth(pass),C.index(pass),initial,head,tail,table,
    start => Merge.from_slot(~join,~project,slot,options,C.step(pass),Merge.Running{fuel,Merge.Last{start}}),
    run => Merge.traverse(~join,~project,left,next,options,C.step(pass),run,Array.get(Merge.Slot,U.build(Merge.Slot,tree),next)),
    known,target_copy,
    start => good => slot_total(~join,~mass,~project,~sum,pass,options,slot,limit,initial,Merge.Running{fuel,Merge.Last{start}},
      valid,slot_ok,upper,fit,good),
    later => good => resume(Array.get(Merge.Slot,U.build(Merge.Slot,tree),next),later,
      table_ready(limit,tree,next,AllProof.rewrite_table(~Merge.Slot,~S.slot_support,limit,source,U.build(Merge.Slot,tree),
        Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),source,rebuild),source_ok)),good))

def count_walk(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: C.Pass,+options: +List<Groups.Choice>,+left: Nat,+at: U32,+limit: Nat,+initial: Nat,run: Merge.Metered,take: Array<Merge.Slot> & Merge.Slot,
  +valid: C.Domain(pass),+support: Scan.TakeSupport(limit,take),
  +upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},+fit: G.GroupsFit(7n,options),
  known: T.NativeTotal(~mass,C.depth(pass),C.index(pass),initial,run)) ->
  T.NativeTotal(~mass,C.depth(pass),C.index(pass),Nat.add(initial,Laws.walk_amount(~mass,~project,pass,options,left,at,take)),
    Merge.traverse(~join,~project,left,at,options,C.step(pass),run,take)):
  match left run take:
    case _ Merge.Full{_,_} _: Unit{}
    case _ Merge.FuelOut{_} _: Unit{}
    case _ Merge.Running{_,Merge.More{_}} _:
      Empty.absurd(T.NativeTotal(~mass,C.depth(pass),C.index(pass),Nat.add(initial,Laws.walk_amount(~mass,~project,pass,options,left,at,take)),
        Merge.traverse(~join,~project,left,at,options,C.step(pass),run,take)),known)
    case 0n Merge.Running{_,Merge.Last{_}} Tuple{_,+slot}:
      (_,bound) = support
      slot_total(~join,~mass,~project,~sum,pass,options,slot,limit,initial,run,valid,bound,upper,fit,known)
    case 1n++k Merge.Running{+fuel,Merge.Last{table}} Tuple{source,+slot}:
      (table_ok,slot_ok) = support
      +next = U32.add(at,1)
      +head = Laws.slot_amount(~mass,~project,pass,options,slot)
      with_source(~join,~mass,~project,~sum,pass,options,slot,k,next,limit,fuel,initial,source,table,
        valid,table_ok,slot_ok,upper,fit,known,U.snapshot(Merge.Slot,source),U.snapshot(Digits.Number,table),
        seen => later => ready => good => count_walk(~join,~mass,~project,~sum,pass,options,k,next,limit,Nat.add(initial,head),later,seen,
          valid,ready,upper,fit,good))

def first_read(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: C.Pass,+options: +List<Groups.Choice>,+left: Nat,+at: U32,+limit: Nat,+initial: Nat,
  -source: Array<Merge.Slot>,run: Merge.Metered,valid: C.Domain(pass),support: All.All(~Merge.Slot,~S.slot_support,limit,source),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},fit: G.GroupsFit(7n,options),
  known: T.NativeTotal(~mass,C.depth(pass),C.index(pass),initial,run),view: U.Snapshot(Merge.Slot,source)) ->
  T.NativeTotal(~mass,C.depth(pass),C.index(pass),Nat.add(initial,Laws.walk_amount(~mass,~project,pass,options,left,at,Array.get(Merge.Slot,source,at))),
    Merge.traverse(~join,~project,left,at,options,C.step(pass),run,Array.get(Merge.Slot,source,at))):
  (+tree,+same) = view
  %same : T.NativeTotal(~mass,C.depth(pass),C.index(pass),Nat.add(initial,Laws.walk_amount(~mass,~project,pass,options,left,at,Array.get(Merge.Slot,_,at))),
    Merge.traverse(~join,~project,left,at,options,C.step(pass),run,Array.get(Merge.Slot,_,at)))
  count_walk(~join,~mass,~project,~sum,pass,options,left,at,limit,initial,run,Array.get(Merge.Slot,U.build(Merge.Slot,tree),at),
    valid,table_ready(limit,tree,at,AllProof.rewrite_table(~Merge.Slot,~S.slot_support,limit,source,U.build(Merge.Slot,tree),
      Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),source,same),support)),upper,fit,known)

def count_span(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: C.Pass,+options: +List<Groups.Choice>,span: Merge.Span,+limit: Nat,+initial: Nat,
  source: Array<Merge.Slot>,run: Merge.Metered,valid: C.Domain(pass),support: All.All(~Merge.Slot,~S.slot_support,limit,source),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},fit: G.GroupsFit(7n,options),known: T.NativeTotal(~mass,C.depth(pass),C.index(pass),initial,run)) ->
  T.NativeTotal(~mass,C.depth(pass),C.index(pass),Nat.add(initial,Laws.span_amount(~mass,~project,pass,options,span,source)),
    Merge.scan_span(~join,~project,span,options,C.step(pass),source,run)):
  match span:
    case Merge.NoneUsed{}: Choice.add_zero(~mass,C.depth(pass),C.index(pass),initial,run,known)
    case Merge.Covered{+first,last}:
      first_read(~join,~mass,~project,~sum,pass,options,Nat.sub(last,first),U32.from_nat(first),limit,initial,source,run,
        valid,support,upper,fit,known,U.snapshot(Merge.Slot,source))

def Laws.codec_roof_terminal_scan_mass(join,mass,project,sum,plan,shapes,cap,border,raw,wanted,odd,read,fuel,limit,initial,source,table,valid,support,upper,fit,known):
  Merge.Layer{array,_,span} = source
  +pass : C.Pass = C.Pass{plan,shapes,cap,border,wanted,odd,read}
  count_span(~join,~mass,~project,~sum,pass,Groups.choices(~Groups.representative,raw),span,limit,initial,array,Merge.Running{fuel,Merge.Last{table}},
    valid,support,upper,G.codec_roof_groups_bound_holes(~Groups.representative,raw,7n,fit),known)

def label_domain(+plan: Merge.Layout,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,+holes: Nat,+odd: Bool,
  geometric: {Nat.is_le(holes,70n) == True{} : Bool},capped: {Nat.is_le(holes,cap) == True{} : Bool},
  routed: {U32.to_nat(U32.from_nat(Emit.slot(holes,odd))) == Emit.slot(holes,odd) : Nat} &
    {Addr.native_route(Terms.depth(cap),U32.from_nat(Emit.slot(holes,odd))) == Emit.slot(holes,odd) : Nat}) ->
  C.Domain(C.Pass{plan,shapes,cap,border,holes,odd,U32.from_nat(Emit.slot(holes,odd))}):
  (+exact,_) = routed
  +slot = Emit.slot(holes,odd)
  +width = Bits.word_range(T.native_depth(cap))
  +raw = U32.to_nat(U32.from_nat(slot))
  +fit = TermsProof.slot_fits(cap,holes,odd,Bounds.shifted_bin_fits(holes,cap,geometric,capped))
  (Equal.trans(Bool,Nat.is_lt(raw,width),Nat.is_lt(slot,width),True{},
      Equal.cong(Nat,Bool,n => Nat.is_lt(n,width),raw,slot,exact),Address.successor_le_lt(slot,width,fit)),
    exact)

def Laws.codec_roof_terminal_label_in_range(plan,shapes,cap,border,holes,odd,geometric,capped):
  label_domain(plan,shapes,cap,border,holes,odd,geometric,capped,Terms.codec_roof_terminal_index_exact(cap,holes,odd,geometric,capped))
