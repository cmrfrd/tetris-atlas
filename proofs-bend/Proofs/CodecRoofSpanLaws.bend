import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofWeights.bend as Weights

# 115. Exact occupied-span scans

def scan(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, count: Nat, +at: U32,
  options: +List<Groups.Choice>, step: Merge.ScanStep, state: Merge.Metered, table: Array<Merge.Slot>) -> Merge.Metered:
  Merge.traverse(~join,~project,count,at,options,step,state,Array.get(Merge.Slot,table,at))

def Reads(-table: Array<Merge.Slot>, +address: U32, entries: +List<Merge.Slot>) -> Type:
  match entries:
    case Nil{}: Unit
    case Con{head,tail}:
      {Array.get(Merge.Slot,table,address) == (table,head) : Array<Merge.Slot> & Merge.Slot} &
      Reads(table,U32.add(address,1),tail)

# The reference state fold retains the same early cutoff as the native walk.

def fold(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, entries: +List<Merge.Slot>,
  +options: +List<Groups.Choice>, +step: Merge.ScanStep, state: Merge.Metered) -> Merge.Metered:
  match entries state:
    case Nil{} _: state
    case _ Merge.Full{_,_}: state
    case _ Merge.FuelOut{_}: state
    case Con{head,tail} _:
      fold(~join,~project,tail,options,step,Merge.from_slot(~join,~project,head,options,step,state))

def OpenReads(-table: Array<Merge.Slot>, +at: U32, count: Nat) -> Type:
  match count:
    case 0n: Unit
    case 1n+k:
      {Array.get(Merge.Slot,table,at) == (table,Merge.Open{}) : Array<Merge.Slot> & Merge.Slot} &
      OpenReads(table,U32.add(at,1),k)

def advance(count: Nat, at: U32) -> U32:
  match count:
    case 0n: at
    case 1n+k: advance(k,U32.add(at,1))

# Guarantees: the native merge scan follows the same ordered slot fold and stops at the same cutoff when reads return the given entries.
# Why it matters: the conditional bridge exposes the exact order of native work without assigning any weight to an empty slot.
law codec_roof_native_scan_reads:
  for ~join: Merge.CoefficientJoin()
  for ~project: Upper.Cursor -> Merge.Key
  for +tail: +List<Merge.Slot>
  for +head: Merge.Slot
  for +address: U32
  for +options: +List<Groups.Choice>
  for +step: Merge.ScanStep
  for state: Merge.Metered
  for -table: Array<Merge.Slot>
  for reads: Reads(table,address,Con{head,tail})
  {scan(~join,~project,List.length(&2,Merge.Slot,tail),address,options,step,state,table) == fold(~join,~project,Con{head,tail},options,step,state) : Merge.Metered}

# Guarantees: a native merge scan can skip the given number of leading open slots without changing its outcome or remaining work.
# Why it matters: the span may start at the first occupied address even under a tight transition cap.
law codec_roof_native_scan_skip_prefix:
  for ~join: Merge.CoefficientJoin()
  for ~project: Upper.Cursor -> Merge.Key
  for +prefix: Nat
  for +left: Nat
  for +at: U32
  for +options: +List<Groups.Choice>
  for +step: Merge.ScanStep
  for state: Merge.Metered
  for -table: Array<Merge.Slot>
  for reads: OpenReads(table,at,prefix)
  {scan(~join,~project,Nat.add(prefix,left),at,options,step,state,table) ==
    scan(~join,~project,left,advance(prefix,at),options,step,state,table) : Merge.Metered}

# Guarantees: a native merge scan of only open slots leaves its initial state intact.
# Why it matters: the empty tail of a layer can be dropped after any preceding work or cutoff.
law codec_roof_native_empty_scan:
  for ~join: Merge.CoefficientJoin()
  for ~project: Upper.Cursor -> Merge.Key
  for +left: Nat
  for +at: U32
  for +options: +List<Groups.Choice>
  for +step: Merge.ScanStep
  for state: Merge.Metered
  for -table: Array<Merge.Slot>
  for reads: OpenReads(table,at,1n+left)
  {scan(~join,~project,left,at,options,step,state,table) == state : Merge.Metered}

# Guarantees: a native merge scan can omit trailing open slots without changing its outcome or remaining work.
# Why it matters: the span may end at the last occupied address with no changes to the visited order.
law codec_roof_native_scan_skip_suffix:
  for ~join: Merge.CoefficientJoin()
  for ~project: Upper.Cursor -> Merge.Key
  for +tail: +List<Merge.Slot>
  for +head: Merge.Slot
  for +after: Nat
  for +at: U32
  for +options: +List<Groups.Choice>
  for +step: Merge.ScanStep
  for state: Merge.Metered
  for -table: Array<Merge.Slot>
  for reads: Reads(table,at,Con{head,tail})
  for padding: OpenReads(table,advance(1n+List.length(&2,Merge.Slot,tail),at),after)
  {scan(~join,~project,Nat.add(List.length(&2,Merge.Slot,tail),after),at,options,step,state,table) ==
    scan(~join,~project,List.length(&2,Merge.Slot,tail),at,options,step,state,table) : Merge.Metered}

def Contains(span: Merge.Span, +address: Nat) -> Type:
  match span:
    case Merge.NoneUsed{}: Empty
    case Merge.Covered{first,last}:
      {Nat.is_le(first,address) == True{} : Bool} & {Nat.is_le(address,last) == True{} : Bool}

def Within(span: Merge.Span, +last_slot: Nat) -> Data:
  match span:
    case Merge.NoneUsed{}: Unit
    case Merge.Covered{first,last}:
      Sigma<&2,&2,{Nat.is_le(first,last) == True{} : Bool}, _ => {Nat.is_le(last,last_slot) == True{} : Bool}>

# Guarantees: including a new slot covers it, keeps all covered addresses, and respects the table limit.
# Why it matters: inserting an empty slot cannot invalidate the span of any previous write.
law codec_roof_span_write_bounds:
  for +address: Nat
  for +span: Merge.Span
  for +last_slot: Nat
  for address_ok: {Nat.is_le(address,last_slot) == True{} : Bool}
  for within: Within(span,last_slot)
  Contains(Merge.include_slot(address,span),address) &
  Within(Merge.include_slot(address,span),last_slot) &
  (@+previous: Nat -> Contains(span,previous) -> Contains(Merge.include_slot(address,span),previous))

def written(saved: Maybe<&1,Merge.Layer>) -> Maybe<&2,Merge.Span>:
  match saved:
    case None{}: None{}
    case Some{Merge.Layer{_,_,span}}: Some{span}

def write_if(allowed: Bool, span: Merge.Span) -> Maybe<&2,Merge.Span>:
  match allowed:
    case True{}: Some{span}
    case False{}: None{}

# Guarantees: a new occupied slot updates the span to include its actual converted address, and a refused write has no layer.
# Why it matters: this ties the range invariant to the production insertion and capacity checks.
law codec_roof_span_place_exact:
  for table: Array<Merge.Slot>
  for +address: U32
  for +used: Nat
  for +bins: Nat
  for limit: Nat
  for bin_limit: Nat
  for key: Merge.Key
  for +weights: +List<Weights.Bin>
  for +span: Merge.Span
  {written(Merge.place(table,address,used,bins,limit,bin_limit,key,weights,span)) ==
    write_if(Bool.and(Nat.is_lt(used,limit),Nat.is_le(Nat.add(bins,List.length(&2,Weights.Bin,weights)),bin_limit)),
      Merge.include_slot(U32.to_nat(address),span)) : Maybe<&2,Merge.Span>}

# Guarantees: replacing coefficients at an existing slot keeps the same span when successful.
# Why it matters: only new occupied slots affect layer endpoints.
law codec_roof_span_replace_exact:
  for table: Array<Merge.Slot>
  for address: U32
  for used: Nat
  for +bins: Nat
  for bin_limit: Nat
  for key: Merge.Key
  for +weights: +List<Weights.Bin>
  for +span: Merge.Span
  {written(Merge.replace_weights(address,table,used,bins,bin_limit,key,weights,span)) ==
    write_if(Nat.is_le(Nat.add(bins,List.length(&2,Weights.Bin,weights)),bin_limit),span) : Maybe<&2,Merge.Span>}

# Guarantees: for the given native read witnesses, the occupied-span scan equals the full scan, including its cutoff state and fuel.
# Why it matters: the fast path visits exactly the same live slots in the same order.
law codec_roof_span_scan_exact:
  for ~join: Merge.CoefficientJoin()
  for ~project: Upper.Cursor -> Merge.Key
  for +before: Nat
  for +after: Nat
  for +head: Merge.Slot
  for +tail: +List<Merge.Slot>
  for +options: +List<Groups.Choice>
  for +step: Merge.ScanStep
  for state: Merge.Metered
  for -table: Array<Merge.Slot>
  for leading: OpenReads(table,0,before)
  for interior: Reads(table,advance(before,0),Con{head,tail})
  for trailing: OpenReads(table,advance(1n+List.length(&2,Merge.Slot,tail),advance(before,0)),after)
  {scan(~join,~project,Nat.add(before,Nat.add(List.length(&2,Merge.Slot,tail),after)),0,options,step,state,table) ==
    Merge.scan_span(~join,~project,Merge.Covered{before,Nat.add(List.length(&2,Merge.Slot,tail),before)},options,step,table,state) : Merge.Metered}

# Guarantees: the empty-span path agrees with the full native scan on an all-open layer.
# Why it matters: a layer with no work consumes no fuel and preserves the target.
law codec_roof_span_empty_exact:
  for ~join: Merge.CoefficientJoin()
  for ~project: Upper.Cursor -> Merge.Key
  for +left: Nat
  for +options: +List<Groups.Choice>
  for +step: Merge.ScanStep
  for state: Merge.Metered
  for -table: Array<Merge.Slot>
  for reads: OpenReads(table,0,1n+left)
  {scan(~join,~project,left,0,options,step,state,table) ==
    Merge.scan_span(~join,~project,Merge.NoneUsed{},options,step,table,state) : Merge.Metered}

def table(layer: Merge.Layer) -> Array<Merge.Slot>:
  Merge.Layer{slots,_,_} = layer
  slots

# Guarantees: consecutive native reads from a fresh merge layer are all open.
# Why it matters: the empty-span invariant holds on actual production initialization.
law codec_roof_span_fresh_reads:
  for +layout: Merge.Layout
  for +count: Nat
  for +start: U32
  OpenReads(table(Merge.fresh(layout)),start,count)
