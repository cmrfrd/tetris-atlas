import Base
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./Equality.bend as Logic
import ./CodecFiniteSum.bend as FiniteProof
import ./CodecFiniteSumLaws.bend as Finite
import ./CodecHistogramIndex.bend as Match
import ./CodecPacked.bend as PackedProof
import ./CodecPackedLaws.bend as Packed
import ./CodecQuery.bend as Sum
import ./CodecQuotaRange.bend as RangeProof
import ./CodecQuotaRangeLaws.bend as Range
import ./CodecWide.bend as Wide
import ./CodecSlotPopulationLaws.bend as Slots
import ./CodecRowSweep.bend as BoundsProof
import ./CodecRowSweepLaws.bend as Bounds
import ./CodecRowSweepGroups.bend as GroupsProof
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepHistory.bend as HistoryProof
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepProjection.bend as ProjectionProof
import ./CodecRowSweepProjectionLaws.bend as Projection
import ./CodecRowSweepScanLaws.bend as Scan
import ./CodecRowSweepTrackedLaws.bend as Tracked
import ./CodecRowSweepAcceptanceLaws.bend as Laws

type Lane is Data:
  Lane{modulus_tail: Nat,need: Nat}

def matches(lane: Lane,ordinal: Nat,slot: Nat) -> Nat:
  Lane{modulus_tail,need} = lane
  Free.flag(Nat.is_eq(slot,Bounds.finish_index(need,1n+modulus_tail,ordinal)))

def by_residue(lane: Lane,slot: Nat) -> Nat:
  Lane{modulus_tail,need} = lane
  Free.flag(Nat.is_eq(Nat.mod(slot,1n+modulus_tail),need))

def coefficient_at(+length: Nat,+first: Nat,+skip: Nat,+items: +List<Nat>,
  within: {Nat.is_le(1n+skip,length) == True{} : Bool}) ->
  {Tracked.value(Slots.coefficients(length,first,items),skip) == Slots.count(Nat.add(first,skip),items) : Nat}:
  match length skip:
    case 0n _:
      Empty.absurd({Tracked.value([],skip) == Slots.count(Nat.add(first,skip),items) : Nat},A.false_true(within))
    case 1n+k 0n:
      Equal.cong(Nat,Nat,i => Slots.count(i,items),first,Nat.add(first,0n),Equal.sym(Nat,Nat.add(first,0n),first,A.add_zero(first)))
    case 1n++k 1n++q:
      +wanted = Nat.add(first,1n+q)
      +next = Nat.add(1n+first,q)
      Equal.trans(Nat,Tracked.value(Slots.coefficients(k,1n+first,items),q),Slots.count(next,items),Slots.count(wanted,items),
        coefficient_at(k,1n+first,q,items,within),
        Equal.cong(Nat,Nat,i => Slots.count(i,items),next,wanted,Equal.sym(Nat,wanted,next,A.add_succ(first,q))))

def count_as_row(+modulus_tail: Nat,+need: Nat,+ordinal: Nat,items: +List<Nat>) ->
  {Slots.count(Bounds.finish_index(need,1n+modulus_tail,ordinal),items) ==
    Finite.row(~Nat,~Nat,~Lane,~matches,items,ordinal,Lane{modulus_tail,need}) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{head,+tail}:
      +leading = matches(Lane{modulus_tail,need},ordinal,head)
      Equal.cong(Nat,Nat,k => Nat.add(leading,k),Slots.count(Bounds.finish_index(need,1n+modulus_tail,ordinal),tail),
        Finite.row(~Nat,~Nat,~Lane,~matches,tail,ordinal,Lane{modulus_tail,need}),count_as_row(modulus_tail,need,ordinal,tail))

def in_range(+n: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,+ordinal: Nat,
  want: {Nat.is_le(need,modulus_tail) == True{} : Bool},bound: {Nat.is_le(ordinal,Bounds.finish_last(n,cap)) == True{} : Bool}) ->
  {Nat.is_le(1n+Bounds.finish_index(need,1n+modulus_tail,ordinal),Scan.sized(n,cap,modulus_tail)) == True{} : Bool}:
  +base = {1n+modulus_tail : Nat}
  +index = Bounds.finish_index(need,base,ordinal)
  Pair.snd({Nat.divmod(index,base) == (ordinal,need) : Nat & Nat},
    {Nat.is_le(1n+index,Scan.sized(n,cap,modulus_tail)) == True{} : Bool},
    Bounds.codec_row_sweep_finish_index_bounded(n,cap,modulus_tail,need,ordinal,want,bound))

def gather_head(+n: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,+ordinal: Nat,+items: +List<Nat>,
  want: {Nat.is_le(need,modulus_tail) == True{} : Bool},bound: {Nat.is_le(ordinal,Bounds.finish_last(n,cap)) == True{} : Bool}) ->
  {Tracked.value(Slots.coefficients(Scan.sized(n,cap,modulus_tail),0n,items),Bounds.finish_index(need,1n+modulus_tail,ordinal)) ==
    Finite.row(~Nat,~Nat,~Lane,~matches,items,ordinal,Lane{modulus_tail,need}) : Nat}:
  +slot = Bounds.finish_index(need,1n+modulus_tail,ordinal)
  Equal.trans(Nat,Tracked.value(Slots.coefficients(Scan.sized(n,cap,modulus_tail),0n,items),slot),Slots.count(slot,items),
    Finite.row(~Nat,~Nat,~Lane,~matches,items,ordinal,Lane{modulus_tail,need}),
    coefficient_at(Scan.sized(n,cap,modulus_tail),0n,slot,items,in_range(n,cap,modulus_tail,need,ordinal,want,bound)),
    count_as_row(modulus_tail,need,ordinal,items))

def gather(+left: Nat,+ordinal: Nat,+n: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,+items: +List<Nat>,
  +want: {Nat.is_le(need,modulus_tail) == True{} : Bool},
  +within: {Nat.is_le(Nat.add(ordinal,left),Bounds.finish_last(n,cap)) == True{} : Bool}) ->
  {Tracked.lane(left,ordinal,1n+modulus_tail,need,Slots.coefficients(Scan.sized(n,cap,modulus_tail),0n,items)) ==
    Finite.rows(~Nat,~Nat,~Lane,~matches,Range.inclusive(left,ordinal),items,Lane{modulus_tail,need}) : Nat}:
  match left:
    case 0n:
      +head = Tracked.value(Slots.coefficients(Scan.sized(n,cap,modulus_tail),0n,items),Bounds.finish_index(need,1n+modulus_tail,ordinal))
      +row = Finite.row(~Nat,~Nat,~Lane,~matches,items,ordinal,Lane{modulus_tail,need})
      Equal.trans(Nat,head,row,Nat.add(row,0n),
        gather_head(n,cap,modulus_tail,need,ordinal,items,want,GroupsProof.opening_fits(0n,ordinal,0n,Bounds.finish_last(n,cap),within)),
        Equal.sym(Nat,Nat.add(row,0n),row,A.add_zero(row)))
    case 1n++k:
      +limit = Bounds.finish_last(n,cap)
      +head = Tracked.value(Slots.coefficients(Scan.sized(n,cap,modulus_tail),0n,items),Bounds.finish_index(need,1n+modulus_tail,ordinal))
      +row = Finite.row(~Nat,~Nat,~Lane,~matches,items,ordinal,Lane{modulus_tail,need})
      +head_exact = gather_head(n,cap,modulus_tail,need,ordinal,items,want,GroupsProof.opening_fits(1n+k,ordinal,0n,limit,within))
      +tail = Tracked.lane(k,1n+ordinal,1n+modulus_tail,need,Slots.coefficients(Scan.sized(n,cap,modulus_tail),0n,items))
      +more = Finite.rows(~Nat,~Nat,~Lane,~matches,Range.inclusive(k,1n+ordinal),items,Lane{modulus_tail,need})
      Sum.sum_exact(head,tail,row,more,head_exact,
        gather(k,1n+ordinal,n,cap,modulus_tail,need,items,want,GroupsProof.next_opening_fits(k,ordinal,0n,limit,within)))

def pair_hits(+need: Nat,+ordinal: Nat,parts: Nat & Nat) -> Bool:
  (+q,+r) = parts
  Bool.and(Nat.is_eq(r,need),Nat.is_eq(ordinal,q))

def pair_self(+need: Nat,+ordinal: Nat) -> {pair_hits(need,ordinal,(ordinal,need)) == True{} : Bool}:
  %Equal.sym(Bool,Nat.is_eq(need,need),True{},RangeProof.eq_self(need)) :
    {Bool.and(_,Nat.is_eq(ordinal,ordinal)) == True{} : Bool}
  RangeProof.eq_self(ordinal)

def hit_implies_pair(+modulus_tail: Nat,+need: Nat,+ordinal: Nat,+slot: Nat,
  want: {Nat.is_le(need,modulus_tail) == True{} : Bool},
  yes: {Nat.is_eq(slot,Bounds.finish_index(need,1n+modulus_tail,ordinal)) == True{} : Bool}) ->
  {pair_hits(need,ordinal,Nat.divmod(slot,1n+modulus_tail)) == True{} : Bool}:
  +base = {1n+modulus_tail : Nat}
  +index = Bounds.finish_index(need,base,ordinal)
  -parts = Nat.divmod(slot,base)
  -middle = Nat.divmod(index,base)
  Equal.trans(Bool,pair_hits(need,ordinal,parts),pair_hits(need,ordinal,middle),True{},
    Equal.cong(Nat,Bool,i => pair_hits(need,ordinal,Nat.divmod(i,base)),slot,index,Match.exact_nat(slot,index,yes)),
    Equal.trans(Bool,pair_hits(need,ordinal,middle),pair_hits(need,ordinal,(ordinal,need)),True{},
      Equal.cong(Nat & Nat,Bool,p => pair_hits(need,ordinal,p),middle,(ordinal,need),
        Packed.codec_packed_links_exact(modulus_tail,need,ordinal,want)),pair_self(need,ordinal)))

def pair_exact(+need: Nat,+ordinal: Nat,parts: Nat & Nat,+yes: {pair_hits(need,ordinal,parts) == True{} : Bool}) ->
  {parts == (ordinal,need) : Nat & Nat}:
  (+q,+r) = parts
  +first = Nat.is_eq(r,need)
  +second = Nat.is_eq(ordinal,q)
  +remainder = Match.exact_nat(r,need,Logic.and_left(first,second,yes))
  +quo = Match.exact_nat(ordinal,q,Logic.and_right(first,second,yes))
  Equal.trans(Nat & Nat,(q,r),(q,need),(ordinal,need),
    Equal.cong(Nat,Nat & Nat,k => (q,k),r,need,remainder),
    Equal.cong(Nat,Nat & Nat,k => (k,need),q,ordinal,Equal.sym(Nat,ordinal,q,quo)))

def pair_implies_hit(+modulus_tail: Nat,+need: Nat,+ordinal: Nat,+slot: Nat,
  yes: {pair_hits(need,ordinal,Nat.divmod(slot,1n+modulus_tail)) == True{} : Bool}) ->
  {Nat.is_eq(slot,Bounds.finish_index(need,1n+modulus_tail,ordinal)) == True{} : Bool}:
  +base = {1n+modulus_tail : Nat}
  -parts = Nat.divmod(slot,base)
  +packed = Wide.collapse(base,Nat.divmod(slot,base))
  +index = Bounds.finish_index(need,base,ordinal)
  Match.match_nat(slot,index,Equal.trans(Nat,slot,packed,index,
    Equal.sym(Nat,packed,slot,Wide.division_exact(modulus_tail,slot)),
    Equal.cong(Nat & Nat,Nat,p => Wide.collapse(base,p),parts,(ordinal,need),pair_exact(need,ordinal,Nat.divmod(slot,base),yes))))

def select_gate(+rem: Bool,+quo: Bool) ->
  {Free.flag(Bool.and(rem,quo)) == Bool.pick(Nat,quo,Free.flag(rem),0n) : Nat}:
  match rem quo:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def pair_selection(+need: Nat,+ordinal: Nat,parts: Nat & Nat) ->
  {Free.flag(pair_hits(need,ordinal,parts)) ==
    Range.select(Range.Target{Nat.div.go(parts),Free.flag(Nat.is_eq(Nat.mod.go(parts),need))},ordinal) : Nat}:
  (+q,r) = parts
  select_gate(Nat.is_eq(r,need),Nat.is_eq(ordinal,q))

def selection(+modulus_tail: Nat,+need: Nat,+ordinal: Nat,+slot: Nat,
  +want: {Nat.is_le(need,modulus_tail) == True{} : Bool}) ->
  {matches(Lane{modulus_tail,need},ordinal,slot) ==
    Range.select(Range.Target{Nat.div(slot,1n+modulus_tail),by_residue(Lane{modulus_tail,need},slot)},ordinal) : Nat}:
  +base = {1n+modulus_tail : Nat}
  +direct = Nat.is_eq(slot,Bounds.finish_index(need,base,ordinal))
  +by_pair = pair_hits(need,ordinal,Nat.divmod(slot,base))
  Equal.trans(Nat,Free.flag(direct),Free.flag(by_pair),
    Range.select(Range.Target{Nat.div(slot,base),by_residue(Lane{modulus_tail,need},slot)},ordinal),
    Equal.cong(Bool,Nat,Free.flag,direct,by_pair,Match.agrees_both(direct,by_pair,
      yes => hit_implies_pair(modulus_tail,need,ordinal,slot,want,yes),
      yes => pair_implies_hit(modulus_tail,need,ordinal,slot,yes))),
    pair_selection(need,ordinal,Nat.divmod(slot,base)))

def selected(+modulus_tail: Nat,+need: Nat,+slot: Nat,ordinals: +List<Nat>,
  +want: {Nat.is_le(need,modulus_tail) == True{} : Bool}) ->
  {Finite.row(~Nat,~Nat,~Lane,~q => i => j => matches(q,j,i),ordinals,slot,Lane{modulus_tail,need}) ==
    Finite.sum(~Nat,~Range.Target,~Range.select,ordinals,Range.Target{Nat.div(slot,1n+modulus_tail),by_residue(Lane{modulus_tail,need},slot)}) : Nat}:
  match ordinals:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +q : Lane = Lane{modulus_tail,need}
      +target : Range.Target = Range.Target{Nat.div(slot,1n+modulus_tail),by_residue(q,slot)}
      Sum.sum_exact(matches(q,head,slot),Finite.row(~Nat,~Nat,~Lane,~q => i => j => matches(q,j,i),tail,slot,q),
        Range.select(target,head),Finite.sum(~Nat,~Range.Target,~Range.select,tail,target),
        selection(modulus_tail,need,head,slot,want),selected(modulus_tail,need,slot,tail,want))

def choose_zero(gate: Bool) -> {Bool.pick(Nat,gate,0n,0n) == 0n : Nat}:
  match gate:
    case False{}: {==}
    case True{}: {==}

def select_value(+n: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,+slot: Nat,+hit: Bool,
  within: {Nat.is_le(1n+slot,Scan.sized(n,cap,modulus_tail)) == True{} : Bool},
  receipt: {Nat.is_eq(Nat.mod(slot,1n+modulus_tail),need) == hit : Bool}) ->
  {Bool.pick(Nat,Nat.is_le(Nat.div(slot,1n+modulus_tail),Bounds.finish_last(n,cap)),Free.flag(hit),0n) == Free.flag(hit) : Nat}:
  match hit:
    case False{}: choose_zero(Nat.is_le(Nat.div(slot,1n+modulus_tail),Bounds.finish_last(n,cap)))
    case True{}:
      +base = {1n+modulus_tail : Nat}
      +remainder = Nat.mod(slot,base)
      +quo = Nat.div(slot,base)
      +in_lane = Nat.is_le(quo,Bounds.finish_last(n,cap))
      bound = Pair.fst({in_lane == True{} : Bool},{Bounds.finish_index(need,base,quo) == slot : Nat},
        Bounds.codec_row_sweep_finish_index_complete(n,cap,modulus_tail,need,slot,within,Match.exact_nat(remainder,need,receipt)))
      Equal.cong(Bool,Nat,b => Bool.pick(Nat,b,1n,0n),in_lane,True{},bound)

def contribution(+n: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,+slot: Nat,
  want: {Nat.is_le(need,modulus_tail) == True{} : Bool},
  within: {Nat.is_le(1n+slot,Scan.sized(n,cap,modulus_tail)) == True{} : Bool}) ->
  {Finite.row(~Nat,~Nat,~Lane,~q => i => j => matches(q,j,i),Range.inclusive(Bounds.finish_last(n,cap),0n),slot,Lane{modulus_tail,need}) ==
    by_residue(Lane{modulus_tail,need},slot) : Nat}:
  +last = Bounds.finish_last(n,cap)
  +ordinals = Range.inclusive(last,0n)
  +q : Lane = Lane{modulus_tail,need}
  +quo = Nat.div(slot,1n+modulus_tail)
  +choice = Nat.is_eq(Nat.mod(slot,1n+modulus_tail),need)
  +value = by_residue(q,slot)
  +sum = Finite.sum(~Nat,~Range.Target,~Range.select,ordinals,Range.Target{quo,value})
  +pick = Bool.pick(Nat,Nat.is_le(quo,last),value,0n)
  Equal.trans(Nat,Finite.row(~Nat,~Nat,~Lane,~q => i => j => matches(q,j,i),ordinals,slot,q),sum,value,
    selected(modulus_tail,need,slot,ordinals,want),
    Equal.trans(Nat,sum,pick,value,Range.codec_quota_range_select(last,0n,quo,value),select_value(n,cap,modulus_tail,need,slot,choice,within,{==})))

def direct_counts(+n: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,+items: +List<Nat>,
  +want: {Nat.is_le(need,modulus_tail) == True{} : Bool},fit: Slots.InRange(Scan.sized(n,cap,modulus_tail),items)) ->
  {Finite.rows(~Nat,~Nat,~Lane,~q => i => j => matches(q,j,i),items,Range.inclusive(Bounds.finish_last(n,cap),0n),Lane{modulus_tail,need}) ==
    Finite.sum(~Nat,~Lane,~by_residue,items,Lane{modulus_tail,need}) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{+head,+tail}:
      (within,rest) = fit
      +q : Lane = Lane{modulus_tail,need}
      +ordinals = Range.inclusive(Bounds.finish_last(n,cap),0n)
      Sum.sum_exact(Finite.row(~Nat,~Nat,~Lane,~q => i => j => matches(q,j,i),ordinals,head,q),
        Finite.rows(~Nat,~Nat,~Lane,~q => i => j => matches(q,j,i),tail,ordinals,q),
        by_residue(q,head),Finite.sum(~Nat,~Lane,~by_residue,tail,q),
        contribution(n,cap,modulus_tail,need,head,want,within),direct_counts(n,cap,modulus_tail,need,tail,want,rest))

def sweep_residue(state: Sweep.State) -> Nat:
  Sweep.State{_,_,_,r} = state
  r

def recover_group(+holes: Nat,+r: Nat,parts: Nat & Nat) ->
  {sweep_residue(Sweep.recover_group(holes,r,parts)) == r : Nat}:
  (a,b) = parts
  {==}

def recover_holes(+r: Nat,parts: Nat & Nat) -> {sweep_residue(Sweep.recover_holes(r,parts)) == r : Nat}:
  (+group,holes) = parts
  recover_group(holes,r,Nat.divmod(group,2n))

def recovered(+cap: Nat,parts: Nat & Nat) -> {sweep_residue(Sweep.recover(cap,parts)) == Nat.mod.go(parts) : Nat}:
  (+upper,r) = parts
  recover_holes(r,Nat.divmod(upper,1n+cap))

def projected(-n: Nat,+partial: History.Partial<n>) ->
  {sweep_residue(History.project(n,partial)) == Laws.residue(n,partial) : Nat}:
  History.Partial{_,_,_,_} = partial
  {==}

def physical_residue(+n: Nat,+cap: Nat,+modulus_tail: Nat,+partial: History.Partial<n>,
  same: {Groups.source_state(cap,modulus_tail,History.index(n,cap,modulus_tail,partial)) == History.project(n,partial) : Sweep.State}) ->
  {Nat.mod(History.index(n,cap,modulus_tail,partial),1n+modulus_tail) == Laws.residue(n,partial) : Nat}:
  +slot = History.index(n,cap,modulus_tail,partial)
  +tag = Nat.mod(slot,1n+modulus_tail)
  +decoded = sweep_residue(Groups.source_state(cap,modulus_tail,slot))
  +original = sweep_residue(History.project(n,partial))
  +want = Laws.residue(n,partial)
  Equal.trans(Nat,tag,decoded,want,Equal.sym(Nat,decoded,tag,recovered(cap,Nat.divmod(slot,1n+modulus_tail))),
    Equal.trans(Nat,decoded,original,want,
      Equal.cong(Sweep.State,Nat,sweep_residue,Groups.source_state(cap,modulus_tail,slot),History.project(n,partial),same),
      projected(n,partial)))

def physical_weights(+n: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,+items: +List<History.Partial<n>>,
  fit: History.AllFit(n,cap,modulus_tail,items)) ->
  {Finite.sum(~Nat,~Lane,~by_residue,Projection.indices(n,cap,modulus_tail,items),Lane{modulus_tail,need}) ==
    Laws.accepted(n,need,items) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{+head,+tail}:
      ((same,_),rest) = fit
      +slot = History.index(n,cap,modulus_tail,head)
      +bit = Free.flag(Nat.is_eq(Laws.residue(n,head),need))
      +q : Lane = Lane{modulus_tail,need}
      Sum.sum_exact(by_residue(q,slot),Finite.sum(~Nat,~Lane,~by_residue,Projection.indices(n,cap,modulus_tail,tail),q),
        bit,Laws.accepted(n,need,tail),
        Equal.cong(Nat,Nat,k => Free.flag(Nat.is_eq(k,need)),Nat.mod(slot,1n+modulus_tail),Laws.residue(n,head),
          physical_residue(n,cap,modulus_tail,head,same)),
        physical_weights(n,cap,modulus_tail,need,tail,rest))

def Laws.codec_row_sweep_residue_acceptance(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied,need_ok):
  +items = History.run(rows,n,cap,modulus_tail,ones,zeros,common,occupied,History.seed(n))
  +fit = History.codec_row_sweep_history_run_fits(rows,n,cap,modulus_tail,ones,zeros,common,occupied)
  +slots = Projection.indices(n,cap,modulus_tail,items)
  +last = Bounds.finish_last(n,cap)
  +q : Lane = Lane{modulus_tail,need}
  +ordinals = Range.inclusive(last,0n)
  +gathered = Finite.rows(~Nat,~Nat,~Lane,~matches,ordinals,slots,q)
  +scattered = Finite.rows(~Nat,~Nat,~Lane,~q => i => j => matches(q,j,i),slots,ordinals,q)
  +weighted = Finite.sum(~Nat,~Lane,~by_residue,slots,q)
  +accepted = Laws.accepted(n,need,items)
  Equal.trans(Nat,Projection.physical_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied),gathered,accepted,
    gather(last,0n,n,cap,modulus_tail,need,slots,need_ok,A.le_refl(last)),
    Equal.trans(Nat,gathered,scattered,accepted,
      Finite.codec_finite_sum_swap(~Nat,~Nat,~Lane,~matches,ordinals,slots,q),
      Equal.trans(Nat,scattered,weighted,accepted,
        direct_counts(n,cap,modulus_tail,need,slots,need_ok,ProjectionProof.fitted(n,cap,modulus_tail,items,fit)),
        physical_weights(n,cap,modulus_tail,need,items,fit))))
