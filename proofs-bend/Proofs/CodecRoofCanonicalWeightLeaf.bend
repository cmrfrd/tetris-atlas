import Base
import ./CodecRoofCorrectionCount.bend as ScheduleProof
import ./CodecRoofCorrectionCountLaws.bend as Schedule
import ./CodecRoofCanonicalWeightLaws.bend as Laws
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as Address
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofDot.bend as Dot
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofRelaxedBudget.bend as Coefficient
import ./CodecRoofUpper.bend as UpperProof
import ./CodecRoofEmitBounds.bend as Emit
import ./CodecRoofEmitBoundsLaws.bend as EmitLaws
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofLabelRead.bend as LabelProof
import ./CodecRoofLabelReadLaws.bend as Label
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofTerminalBin.bend as Bin
import ./Equality.bend as Logic
import ./ParityResidue.bend as Residue

def geometric(+cap: Nat,+h: Nat,within: {Nat.is_le(h,Nat.min(70n,cap)) == True{} : Bool}) ->
  {Nat.is_le(h,70n) == True{} : Bool}:
  A.le_trans(h,Nat.min(70n,cap),70n,within,A.min_le_l(70n,cap))

def allowed(+cap: Nat,+h: Nat,within: {Nat.is_le(h,Nat.min(70n,cap)) == True{} : Bool}) ->
  {Nat.is_le(h,cap) == True{} : Bool}:
  A.le_trans(h,Nat.min(70n,cap),cap,within,A.min_le_r(70n,cap))

def label_read(+cap: Nat,+border: Frontier.Border,+h: Nat,+p: Bool,+cursor: Upper.Cursor,
  within: {Nat.is_le(Forward.holes(cursor),70n) == True{} : Bool},
  +reserved: {Nat.is_le(h,Nat.min(70n,cap)) == True{} : Bool}) ->
  {Raw.leaf(Laws.query(cap,border,h,p),cursor) == Bin.selected(Bin.Bin{cap,border,h,p},cursor) : Nat}:
  +slots = Upper.spectrum_slots(cap)
  +depth = Packed.slot_depth(slots)
  +bound = Bits.word_range(depth)
  +small = Nat.is_le(depth,8n)
  +roomy = Nat.is_le(slots,bound)
  +allocation = EmitLaws.codec_roof_histogram_allocation(cap)
  +scope = A.le_trans(depth,8n,31n,Logic.and_left(small,roomy,allocation),{==})
  +room = Logic.and_right(small,roomy,allocation)
  +slot = Bucket.slot(h,p)
  +fits = Bucket.slot_fits(h,p,bound,Emit.shifted_bin_fits(h,cap,geometric(cap,h,reserved),allowed(cap,h,reserved)))
  +read = U32.from_nat(Bucket.slot(h,p))
  +address = Bits.u32_from_nat_exact(slot,A.le_trans(1n+slot,bound,Bits.word_range(32n),fits,
    Address.range_monotone(depth,32n,A.le_step(depth,31n,scope))))
  +read_fit = Equal.trans(Bool,Nat.is_lt(U32.to_nat(read),bound),Nat.is_lt(slot,bound),True{},
    Equal.cong(Nat,Bool,n => Nat.is_lt(n,bound),U32.to_nat(read),slot,address),Address.successor_le_lt(slot,bound,fits))
  Label.codec_roof_cursor_label_read_exact(Bin.Bin{cap,border,h,p},depth,read,cursor,scope,room,read_fit,address,within)

def keep(ok: Bool,value: Nat) -> Nat:
  Bool.pick(Nat,ok,value,0n)

def keep_zero(ok: Bool) -> {keep(ok,0n) == 0n : Nat}:
  match ok:
    case True{}: {==}
    case False{}: {==}

def keep_products(ok: Bool,+e: Nat,+o: Nat,+we: Nat,+wo: Nat,+tail: Nat) ->
  {Nat.add(Nat.mul(keep(ok,e),we),Nat.add(Nat.mul(keep(ok,o),wo),keep(ok,tail))) ==
    keep(ok,Nat.add(Nat.mul(e,we),Nat.add(Nat.mul(o,wo),tail))) : Nat}:
  match ok:
    case True{}: {==}
    case False{}: {==}

def keep_dot(~D: Data,~labels: Dot.Labels(~D),~weight: Dot.Labels(~D),~gate: @+value: D -> Bool,+data: D,size: Nat) ->
  {Dot.dot(~D,~(entry => h => p => keep(gate(entry),labels(entry,h,p))),~weight,data,size) ==
    keep(gate(data),Dot.dot(~D,~labels,~weight,data,size)) : Nat}:
  match size:
    case 0n: Equal.sym(Nat,keep(gate(data),0n),0n,keep_zero(gate(data)))
    case 1n++k:
      +e = labels(data,k,False{})
      +o = labels(data,k,True{})
      +we = weight(data,k,False{})
      +wo = weight(data,k,True{})
      +a = Nat.mul(keep(gate(data),e),we)
      +b = Nat.mul(keep(gate(data),o),wo)
      +tail = Dot.dot(~D,~labels,~weight,data,k)
      +before = Dot.dot(~D,~(entry => h => p => keep(gate(entry),labels(entry,h,p))),~weight,data,k)
      +after = keep(gate(data),tail)
      Equal.trans(Nat,Nat.add(a,Nat.add(b,before)),Nat.add(a,Nat.add(b,after)),
        keep(gate(data),Dot.dot(~D,~labels,~weight,data,1n+k)),
        Equal.cong(Nat,Nat,n => Nat.add(a,Nat.add(b,n)),before,after,keep_dot(~D,~labels,~weight,~gate,data,k)),
        keep_products(gate(data),e,o,we,wo,tail))

def gate_label(accepted: Bool,+same: Bool,+wanted: Bool,+actual: Bool) ->
  {Bin.indicator(accepted,same,wanted,actual) == keep(accepted,Bin.indicator(True{},same,wanted,actual)) : Nat}:
  match accepted:
    case True{}: {==}
    case False{}: {==}

def accept(+leaf: Laws.Leaf) -> Bool:
  Laws.Leaf{_,cap,border,cursor} = leaf
  Upper.terminal(cursor,cap,border)

def holes(leaf: Laws.Leaf) -> Nat:
  Laws.Leaf{_,_,_,cursor} = leaf
  Forward.holes(cursor)

def odd(leaf: Laws.Leaf) -> Bool:
  Laws.Leaf{_,_,_,Upper.Cursor{_,_,_,_,_,cells}} = leaf
  Residue.bit(cells)

def picked(+leaf: Laws.Leaf,+h: Nat,+p: Bool) -> Nat:
  Dot.delta(holes(leaf),odd(leaf),h,p)

def picked_dot(+leaf: Laws.Leaf,size: Nat) ->
  {Dot.dot(~Laws.Leaf,~picked,~Laws.weight,leaf,size) == Dot.picked(~Laws.Leaf,~Laws.weight,leaf,size,holes(leaf),odd(leaf)) : Nat}:
  match size:
    case 0n: {==}
    case 1n++k:
      +e = Nat.mul(picked(leaf,k,False{}),Laws.weight(leaf,k,False{}))
      +o = Nat.mul(picked(leaf,k,True{}),Laws.weight(leaf,k,True{}))
      Equal.cong(Nat,Nat,n => Nat.add(e,Nat.add(o,n)),Dot.dot(~Laws.Leaf,~picked,~Laws.weight,leaf,k),
        Dot.picked(~Laws.Leaf,~Laws.weight,leaf,k,holes(leaf),odd(leaf)),picked_dot(leaf,k))

def selected_delta(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+h: Nat,+p: Bool,cursor: Upper.Cursor) ->
  {Bin.selected(Bin.Bin{cap,border,h,p},cursor) ==
    keep(Upper.terminal(cursor,cap,border),Dot.delta(Forward.holes(cursor),odd(Laws.Leaf{model,cap,border,cursor}),h,p)) : Nat}:
  match cursor:
    case Upper.Cursor{_,_,_,_,+cost,+cells}: gate_label(Upper.terminal(cursor,cap,border),Nat.is_eq(cost,h),p,Residue.bit(cells))

def leaf_limit(leaf: Laws.Leaf) -> Nat:
  Laws.Leaf{_,cap,_,_} = leaf
  Nat.min(70n,cap)

def leaf_label(leaf: Laws.Leaf,+h: Nat,+p: Bool,
  valid: {Nat.is_le(holes(leaf),70n) == True{} : Bool},
  reserved: {Nat.is_le(h,leaf_limit(leaf)) == True{} : Bool}) ->
  {Laws.label(leaf,h,p) == keep(accept(leaf),picked(leaf,h,p)) : Nat}:
  match leaf:
    case Laws.Leaf{+model,+cap,+border,+cursor}:
      +seen = Bin.selected(Bin.Bin{cap,border,h,p},cursor)
      Equal.trans(Nat,Laws.label(leaf,h,p),seen,keep(accept(leaf),picked(leaf,h,p)),
        label_read(cap,border,h,p,cursor,valid,reserved),selected_delta(model,cap,border,h,p,cursor))

def admitted_bin(+leaf: Laws.Leaf,+h: Nat,+p: Bool) -> Nat:
  keep(accept(leaf),picked(leaf,h,p))

def bounded_dot(+leaf: Laws.Leaf,size: Nat,+valid: {Nat.is_le(holes(leaf),70n) == True{} : Bool},
  +within: {Nat.is_le(size,1n+leaf_limit(leaf)) == True{} : Bool}) ->
  {Dot.dot(~Laws.Leaf,~Laws.label,~Laws.weight,leaf,size) == Dot.dot(~Laws.Leaf,~admitted_bin,~Laws.weight,leaf,size) : Nat}:
  match size:
    case 0n: {==}
    case 1n++k:
      Dot.dot_step(~Laws.Leaf,~Laws.label,~admitted_bin,~Laws.weight,leaf,k,leaf_label(leaf,k,False{},valid,within),leaf_label(leaf,k,True{},valid,within),
        bounded_dot(leaf,k,valid,A.le_trans(k,1n+k,1n+leaf_limit(leaf),A.le_step(k,k,A.le_refl(k)),within)))

def valid_label(+cap: Nat,+border: Frontier.Border,+cursor: Upper.Cursor,
  ok: {Upper.terminal(cursor,cap,border) == True{} : Bool}) ->
  {Nat.is_le(Forward.holes(cursor),cap) == True{} : Bool}:
  match cursor:
    case Upper.Cursor{_,_,_,_,_,_}: UpperProof.terminal_within(cursor,cap,border,ok)

def point_gate(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,cursor: Upper.Cursor,
  accepted: Bool,known: {Upper.terminal(cursor,cap,border) == accepted : Bool},
  valid: {Nat.is_le(Forward.holes(cursor),70n) == True{} : Bool}) ->
  {keep(accepted,Bool.pick(Nat,Nat.is_lt(Forward.holes(cursor),1n+Nat.min(70n,cap)),
    Laws.weight(Laws.Leaf{model,cap,border,cursor},Forward.holes(cursor),odd(Laws.Leaf{model,cap,border,cursor})),0n)) ==
    keep(accepted,Relaxed.weight(Relaxed.Query{model,cap,border},cursor)) : Nat}:
  match cursor accepted:
    case _ False{}: {==}
    case Upper.Cursor{_,_,_,_,+cost,+cells} True{}:
      +limit = Nat.min(70n,cap)
      +cut = Nat.is_lt(cost,1n+limit)
      +parity = Bool.pick(Nat,Residue.bit(cells),1n,0n)
      +with_parity = Budget.every(model,120n,120n,0n,cost,parity,cap,2n)
      +with_cells = Budget.every(model,120n,120n,0n,cost,cells,cap,2n)
      +fit = A.le_lt(cost,limit,A.min_lower(cost,70n,cap,valid,valid_label(cap,border,cursor,known)))
      Equal.trans(Nat,keep(cut,with_parity),with_parity,with_cells,
        Equal.cong(Bool,Nat,b => keep(b,with_parity),cut,True{},fit),
        Equal.sym(Nat,with_cells,with_parity,Coefficient.parity_total(model,120n,120n,0n,cost,cells,cap)))

def canonical_leaf(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+cursor: Upper.Cursor,
  +valid: {Nat.is_le(Forward.holes(cursor),70n) == True{} : Bool}) ->
  {Dot.dot(~Laws.Leaf,~Laws.label,~Laws.weight,Laws.Leaf{model,cap,border,cursor},1n+Nat.min(70n,cap)) ==
    Schedule.weighted_leaf(model,cap,border,cursor) : Nat}:
  +leaf : Laws.Leaf = Laws.Leaf{model,cap,border,cursor}
  +limit = Nat.min(70n,cap)
  +size : Nat = 1n+limit
  +gate = accept(leaf)
  +part = Dot.dot(~Laws.Leaf,~picked,~Laws.weight,leaf,size)
  +chosen = Dot.picked(~Laws.Leaf,~Laws.weight,leaf,size,holes(leaf),odd(leaf))
  +find = Bool.pick(Nat,Nat.is_lt(holes(leaf),size),Laws.weight(leaf,holes(leaf),odd(leaf)),0n)
  +gated = Dot.dot(~Laws.Leaf,~admitted_bin,~Laws.weight,leaf,size)
  +target = Schedule.weighted_leaf(model,cap,border,cursor)
  Equal.trans(Nat,Dot.dot(~Laws.Leaf,~Laws.label,~Laws.weight,leaf,size),gated,target,
    bounded_dot(leaf,size,valid,A.le_refl(size)),
    Equal.trans(Nat,gated,keep(gate,part),target,keep_dot(~Laws.Leaf,~picked,~Laws.weight,~accept,leaf,size),
      Equal.trans(Nat,keep(gate,part),keep(gate,find),target,
        Equal.cong(Nat,Nat,n => keep(gate,n),part,find,Equal.trans(Nat,part,chosen,find,picked_dot(leaf,size),
          Dot.point(~Laws.Leaf,~Laws.weight,leaf,size,holes(leaf),odd(leaf)))),
        point_gate(model,cap,border,cursor,gate,{==},valid))))
