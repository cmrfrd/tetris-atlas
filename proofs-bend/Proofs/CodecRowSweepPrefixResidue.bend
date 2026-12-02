import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ./Arithmetic.bend as A
import ./CodecFactorOrder.bend as Factor
import ./CodecFactorOrderLaws.bend as Order
import ./CodecHistogramIndex.bend as Match
import ./CodecRowSweepResidue.bend as ResidueProof
import ./CodecRowSweepResidueLaws.bend as Residue
import ./CodecRowSweepWordPopulationLaws.bend as Population
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepWordsLaws.bend as Layout
import ./CodecWide.bend as Math
import ./CodecRowSweepPrefixResidueLaws.bend as Laws

def recover_remainder(+quota: Nat,+value: Nat,+shift: Nat) ->
  {Nat.mod(value,1n+quota) == Order.rewind(shift,quota,Nat.mod(Nat.add(value,shift),1n+quota)) : Nat}:
  +total = Nat.add(value,shift)
  +base = {1n+quota : Nat}
  Equal.trans(Nat,Nat.mod(value,base),Nat.mod(Nat.sub(total,shift),base),Order.rewind(shift,quota,Nat.mod(total,base)),
    Equal.cong(Nat,Nat,k => Nat.mod(k,base),value,Nat.sub(total,shift),
      Equal.sym(Nat,Nat.sub(total,shift),value,A.subtract_added(value,shift))),
    Factor.walk_back(shift,total,quota,Math.le_right_term(value,shift)))

def shift_equal(+quota: Nat,+a: Nat,+b: Nat,+shift: Nat,
  same: {Nat.mod(a,1n+quota) == Nat.mod(b,1n+quota) : Nat}) ->
  {Nat.mod(Nat.add(a,shift),1n+quota) == Nat.mod(Nat.add(b,shift),1n+quota) : Nat}:
  +base = {1n+quota : Nat}
  +x = Nat.mod(a,base)
  +y = Nat.mod(b,base)
  +first = Nat.mod(Nat.add(a,shift),base)
  +last = Nat.mod(Nat.add(b,shift),base)
  +a_rem = Nat.mod(Nat.add(x,shift),base)
  +b_rem = Nat.mod(Nat.add(y,shift),base)
  Equal.trans(Nat,first,a_rem,last,ResidueProof.remainder_add(quota,a,shift),
    Equal.trans(Nat,a_rem,b_rem,last,Equal.cong(Nat,Nat,k => Nat.mod(Nat.add(k,shift),base),x,y,same),
      Equal.sym(Nat,last,b_rem,ResidueProof.remainder_add(quota,b,shift))))

def cancel_shift(+quota: Nat,+a: Nat,+b: Nat,+shift: Nat,
  same: {Nat.mod(Nat.add(a,shift),1n+quota) == Nat.mod(Nat.add(b,shift),1n+quota) : Nat}) ->
  {Nat.mod(a,1n+quota) == Nat.mod(b,1n+quota) : Nat}:
  +base = {1n+quota : Nat}
  +x = Nat.mod(Nat.add(a,shift),base)
  +y = Nat.mod(Nat.add(b,shift),base)
  +first = Order.rewind(shift,quota,x)
  +last = Order.rewind(shift,quota,y)
  Equal.trans(Nat,Nat.mod(a,base),first,Nat.mod(b,base),recover_remainder(quota,a,shift),
    Equal.trans(Nat,first,last,Nat.mod(b,base),Equal.cong(Nat,Nat,k => Order.rewind(shift,quota,k),x,y,same),
      Equal.sym(Nat,Nat.mod(b,base),last,recover_remainder(quota,b,shift))))

def shift_test(+quota: Nat,+a: Nat,+b: Nat,+shift: Nat) ->
  {Nat.is_eq(Nat.mod(a,1n+quota),Nat.mod(b,1n+quota)) ==
    Nat.is_eq(Nat.mod(Nat.add(a,shift),1n+quota),Nat.mod(Nat.add(b,shift),1n+quota)) : Bool}:
  +base = {1n+quota : Nat}
  +a0 = Nat.mod(a,base)
  +b0 = Nat.mod(b,base)
  +a1 = Nat.mod(Nat.add(a,shift),base)
  +b1 = Nat.mod(Nat.add(b,shift),base)
  Match.agrees_both(Nat.is_eq(a0,b0),Nat.is_eq(a1,b1),
    known => Match.match_nat(a1,b1,shift_equal(quota,a,b,shift,Match.exact_nat(a0,b0,known))),
    known => Match.match_nat(a0,b0,cancel_shift(quota,a,b,shift,Match.exact_nat(a1,b1,known))))

def reassociate(+restored: Nat,+unread: Nat,+prefix: Nat) ->
  {Nat.add(Nat.add(restored,unread),prefix) == Nat.add(Nat.add(prefix,unread),restored) : Nat}:
  +tail = Nat.add(unread,prefix)
  +sum = Nat.add(prefix,unread)
  Equal.trans(Nat,Nat.add(Nat.add(restored,unread),prefix),Nat.add(restored,tail),Nat.add(sum,restored),
    A.add_assoc(restored,unread,prefix),
    Equal.trans(Nat,Nat.add(restored,tail),Nat.add(restored,sum),Nat.add(sum,restored),
      Equal.cong(Nat,Nat,x => Nat.add(restored,x),tail,sum,A.add_comm(unread,prefix)),A.add_comm(restored,sum)))

def subtract_shifted(+quota: Nat,+restored: Nat,+prefix: Nat,within: {Nat.is_le(prefix,quota) == True{} : Bool}) ->
  {Nat.mod(Nat.add(Nat.sub(Nat.add(restored,1n+quota),prefix),prefix),1n+quota) == Nat.mod(restored,1n+quota) : Nat}:
  +base = {1n+quota : Nat}
  +full = Nat.add(restored,base)
  +debit = Nat.sub(full,prefix)
  +split = A.sub_partition(full,prefix,A.le_trans(prefix,base,full,A.le_step(prefix,quota,within),Math.le_right_term(restored,base)))
  +actual = Nat.add(debit,prefix)
  +packed = Nat.add(Nat.mul(1n,base),restored)
  +equal = Equal.trans(Nat,actual,Nat.add(prefix,debit),full,A.add_comm(debit,prefix),split)
  +as_multiple = Equal.trans(Nat,full,Nat.add(base,restored),packed,A.add_comm(restored,base),
    Equal.cong(Nat,Nat,k => Nat.add(k,restored),base,Nat.mul(1n,base),Equal.sym(Nat,Nat.mul(1n,base),base,A.add_zero(base))))
  Equal.trans(Nat,Nat.mod(actual,base),Nat.mod(packed,base),Nat.mod(restored,base),
    Equal.cong(Nat,Nat,k => Nat.mod(k,base),actual,packed,Equal.trans(Nat,actual,full,packed,equal,as_multiple)),
    ResidueProof.plus_multiple(quota,1n,restored))

def corrected_test(+quota: Nat,+restored: Nat,+prefix: Nat,+unread: Nat,within: {Nat.is_le(prefix,quota) == True{} : Bool}) ->
  {Nat.is_eq(Nat.mod(Nat.add(restored,unread),1n+quota),Nat.mod(Nat.sub(Nat.add(restored,1n+quota),prefix),1n+quota)) ==
    Nat.is_eq(Nat.mod(Nat.add(prefix,unread),1n+quota),0n) : Bool}:
  +base = {1n+quota : Nat}
  +a = Nat.add(restored,unread)
  +b = Nat.sub(Nat.add(restored,base),prefix)
  +a1 = Nat.mod(Nat.add(a,prefix),base)
  +b1 = Nat.mod(Nat.add(b,prefix),base)
  +sum = Nat.add(prefix,unread)
  +a2 = Nat.mod(Nat.add(sum,restored),base)
  +b2 = Nat.mod(restored,base)
  +first = Nat.is_eq(Nat.mod(a,base),Nat.mod(b,base))
  +shifted = Nat.is_eq(a1,b1)
  +before_cancel = Nat.is_eq(a2,b2)
  +target = Nat.is_eq(Nat.mod(sum,base),0n)
  Equal.trans(Bool,first,shifted,target,shift_test(quota,a,b,prefix),
    Equal.trans(Bool,shifted,before_cancel,target,
      Equal.trans(Bool,shifted,Nat.is_eq(a2,b1),before_cancel,
        Equal.cong(Nat,Bool,k => Nat.is_eq(k,b1),a1,a2,
          Equal.cong(Nat,Nat,k => Nat.mod(k,base),Nat.add(a,prefix),Nat.add(sum,restored),reassociate(restored,unread,prefix))),
        Equal.cong(Nat,Bool,k => Nat.is_eq(a2,k),b1,b2,subtract_shifted(quota,restored,prefix,within))),
      Equal.sym(Bool,target,before_cancel,shift_test(quota,sum,0n,restored))))

def from_total(+quota: Nat,+restored: Nat,+prefix: Nat,+consumed: Nat,+unread: Nat,
  known: {prefix == Nat.mod(consumed,1n+quota) : Nat}) ->
  {Nat.is_eq(Nat.mod(Nat.add(restored,unread),1n+quota),Nat.mod(Nat.sub(Nat.add(restored,1n+quota),prefix),1n+quota)) ==
    Nat.is_eq(Nat.mod(Nat.add(consumed,unread),1n+quota),0n) : Bool}:
  +base = {1n+quota : Nat}
  +canonical = Nat.mod(consumed,base)
  +rest = Nat.mod(Nat.add(restored,unread),base)
  +actual = Nat.is_eq(rest,Nat.mod(Nat.sub(Nat.add(restored,base),prefix),base))
  +state = Nat.is_eq(rest,Nat.mod(Nat.sub(Nat.add(restored,base),canonical),base))
  +result = Nat.is_eq(Nat.mod(Nat.add(consumed,unread),base),0n)
  +middle = Nat.is_eq(Nat.mod(Nat.add(canonical,unread),base),0n)
  Equal.trans(Bool,actual,state,result,Equal.cong(Nat,Bool,k => Nat.is_eq(rest,Nat.mod(Nat.sub(Nat.add(restored,base),k),base)),prefix,canonical,known),
    Equal.trans(Bool,state,middle,result,corrected_test(quota,restored,canonical,unread,Math.division_remainder_fits(quota,consumed)),
      Equal.cong(Nat,Bool,k => Nat.is_eq(k,0n),Nat.mod(Nat.add(canonical,unread),base),Nat.mod(Nat.add(consumed,unread),base),
        Equal.sym(Nat,Nat.mod(Nat.add(consumed,unread),base),Nat.mod(Nat.add(canonical,unread),base),ResidueProof.remainder_add(quota,consumed,unread)))))

def Laws.codec_row_sweep_prefix_residue_exact(rows,suffix,quota,open,common,occupied,current,left,residue,consumed,unread,known):
  from_total(quota,Cells.column_count(current),U32.to_nat(residue),consumed,unread,known)

def context_modulus(+quota: Nat,prefix: Factored.Prefix) -> {Residue.modulus(Trace.factor_context(quota,prefix)) == 1n+quota : Nat}:
  match prefix:
    case Factored.TailFactors{_,_,_,_,_,_,_,_,_}: {==}

def Laws.codec_row_sweep_prefix_word_residue_gate(rows,suffix,quota,open,common,occupied,current,left,residue,consumed,unread,word,
  inside,known,split):
  +base = {1n+quota : Nat}
  +prefix = Factored.prefix_factors(rows,base,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
  +ctx = Trace.factor_context(quota,prefix)
  +need = Laws.need(prefix)
  +actual_base = Residue.modulus(ctx)
  +result = Replay.replay(suffix,ctx,Layout.decode(rows,1n+suffix,word),0n)
  +ok = Residue.succeeded(suffix,result)
  +count = Residue.catalog_cells(rows,1n+suffix,word)
  +restored = Nat.add(Cells.column_count(current),unread)
  +word_gate = Bool.and(ok,Nat.is_eq(Nat.mod(count,actual_base),need))
  +fixed = Bool.and(ok,Nat.is_eq(Nat.mod(count,base),need))
  +split_gate = Nat.is_eq(Nat.mod(restored,base),need)
  +whole_gate = Nat.is_eq(Nat.mod(Nat.add(consumed,unread),base),0n)
  Equal.trans(Bool,Population.accepted(rows,suffix,ctx,need,word),word_gate,Bool.and(ok,whole_gate),
    Residue.codec_row_sweep_catalog_residue_gate(rows,suffix,ctx,need,word,inside),
    Equal.trans(Bool,word_gate,fixed,Bool.and(ok,whole_gate),
      Equal.cong(Nat,Bool,m => Bool.and(ok,Nat.is_eq(Nat.mod(count,m),need)),actual_base,base,context_modulus(quota,prefix)),
      Equal.trans(Bool,fixed,Bool.and(ok,split_gate),Bool.and(ok,whole_gate),
        Equal.cong(Nat,Bool,k => Bool.and(ok,Nat.is_eq(Nat.mod(k,base),need)),count,restored,split),
        Equal.cong(Bool,Bool,b => Bool.and(ok,b),split_gate,whole_gate,
          Laws.codec_row_sweep_prefix_residue_exact(rows,suffix,quota,open,common,occupied,current,left,residue,consumed,unread,known)))))
